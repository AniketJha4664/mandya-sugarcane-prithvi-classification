"""Extract 6-band x 6-timestamp (32x32) Sentinel-2 chips for Prithvi-EO-2.0-600M-TL.

Builds 6 bi-monthly cloud-free composites (June 2025 – May 2026) using
COPERNICUS/S2_SR_HARMONIZED masked by Cloud Score+ (cs_cdf >= 0.60) over bands
['B2', 'B3', 'B4', 'B8A', 'B11', 'B12'] scaled to 0-10000 int16.

Uses ee.data.computePixels with 16 concurrent workers, exponential backoff,
per-chip disk caching for resume support, temporal cloud-gap interpolation,
and saves compressed output to data/processed/prithvi_chips.npz with
(lat, lon, year, doy) metadata.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
from pyproj import Transformer
from tqdm import tqdm

from gee_common import (
    KARNATAKA_BOUNDS,
    METRIC_CRS,
    PROCESSED_DIR,
    build_s2_cloud_masked_collection,
    init_gee,
    load_master_gt,
    retry_with_backoff,
)

PRITHVI_BANDS = ["B2", "B3", "B4", "B8A", "B11", "B12"]
BIMONTHLY_WINDOWS = [
    ("2025-06-01", "2025-08-01"),
    ("2025-08-01", "2025-10-01"),
    ("2025-10-01", "2025-12-01"),
    ("2025-12-01", "2026-02-01"),
    ("2026-02-01", "2026-04-01"),
    ("2026-04-01", "2026-06-01"),
]
CHIP_SIZE = 32
DEFAULT_SCALE_M = 10
DEFAULT_WORKERS = 16
CS_CDF_THRESHOLD = 0.60


def compute_window_metadata() -> tuple[np.ndarray, np.ndarray]:
    """Return midpoint (year, doy) arrays of shape (6,) for the 6 bi-monthly windows."""
    years: list[int] = []
    doys: list[int] = []
    for start_s, end_s in BIMONTHLY_WINDOWS:
        d0 = date.fromisoformat(start_s)
        d1 = date.fromisoformat(end_s)
        d_mid = d0 + (d1 - d0) / 2
        years.append(d_mid.year)
        doys.append(int(d_mid.timetuple().tm_yday))
    return np.array(years, dtype=np.int32), np.array(doys, dtype=np.int32)


def build_prithvi_stack(roi: ee.Geometry) -> ee.Image:
    """Build a 36-band (6 timestamps x 6 bands) int16 composite image."""
    images: list[ee.Image] = []
    for t_idx, (w_start, w_end) in enumerate(BIMONTHLY_WINDOWS):
        masked_col = build_s2_cloud_masked_collection(
            start_date=w_start,
            end_date=w_end,
            roi=roi,
            cs_threshold=CS_CDF_THRESHOLD,
            bands=PRITHVI_BANDS,
        )
        # Ensure exact band schema even if a region/window has 0 clear observations
        empty_masked = (
            ee.Image.constant([0.0] * len(PRITHVI_BANDS))
            .selfMask()
            .toFloat()
            .rename(PRITHVI_BANDS)
        )
        median_img = (
            ee.ImageCollection.fromImages([empty_masked])
            .merge(masked_col)
            .median()
            .select(PRITHVI_BANDS)
        )
        # Sentinel -1 marks cloud gaps before temporal filling; valid pixels clamped to [0, 10000]
        quantized = (
            median_img.round()
            .clamp(0, 10000)
            .unmask(-1)
            .toInt16()
            .rename([f"t{t_idx}_{b}" for b in PRITHVI_BANDS])
        )
        images.append(quantized)

    return ee.Image.cat(images)


def fill_cloud_gaps(chip: np.ndarray) -> tuple[np.ndarray, int]:
    """Temporally interpolate -1 cloud-gap sentinels along T=6 and clamp to [0, 10000].

    Input/output shape: (6_bands, 6_timestamps, 32, 32), dtype int16.
    """
    missing_mask = chip < 0
    n_missing = int(missing_mask.sum())
    if n_missing == 0:
        return chip, 0

    filled = chip.astype(np.float32)
    n_bands, n_steps, height, width = filled.shape
    t_axis = np.arange(n_steps, dtype=np.float32)

    for b in range(n_bands):
        band_slice = filled[b]
        band_valid_vals = band_slice[band_slice >= 0]
        band_fallback = float(np.median(band_valid_vals)) if band_valid_vals.size > 0 else 0.0

        # Identify spatial pixels needing interpolation in this band
        pixel_missing = (band_slice < 0).any(axis=0)
        ys, xs = np.where(pixel_missing)
        for y, x in zip(ys, xs):
            col = band_slice[:, y, x]
            vm = col >= 0
            if vm.sum() == 0:
                band_slice[:, y, x] = band_fallback
            else:
                band_slice[:, y, x] = np.interp(t_axis, t_axis[vm], col[vm])

    return np.clip(np.rint(filled), 0, 10000).astype(np.int16), n_missing


def download_single_chip(
    sample_id: int,
    cx_utm: float,
    cy_utm: float,
    stacked_img: ee.Image,
    scale_m: int,
    cache_path: Path,
) -> tuple[int, np.ndarray, int]:
    """Fetch one 32x32x36 chip via computePixels (or load from cache) and return (id, chip, imputed)."""
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(PRITHVI_BANDS), len(BIMONTHLY_WINDOWS), CHIP_SIZE, CHIP_SIZE):
            if cached.dtype == np.int16 and (cached >= 0).all() and (cached <= 10000).all():
                return sample_id, cached, 0

    half_extent = (CHIP_SIZE * float(scale_m)) / 2.0
    request = {
        "expression": stacked_img,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": CHIP_SIZE, "height": CHIP_SIZE},
            "affineTransform": {
                "scaleX": float(scale_m),
                "shearX": 0.0,
                "translateX": float(cx_utm - half_extent),
                "shearY": 0.0,
                "scaleY": -float(scale_m),
                "translateY": float(cy_utm + half_extent),
            },
            "crsCode": METRIC_CRS,
        },
    }

    def _fetch() -> np.ndarray:
        raw_arr = ee.data.computePixels(request)
        chip = np.empty(
            (len(PRITHVI_BANDS), len(BIMONTHLY_WINDOWS), CHIP_SIZE, CHIP_SIZE),
            dtype=np.int16,
        )
        for t_idx in range(len(BIMONTHLY_WINDOWS)):
            for b_idx, band in enumerate(PRITHVI_BANDS):
                chip[b_idx, t_idx] = raw_arr[f"t{t_idx}_{band}"]
        return chip

    chip = retry_with_backoff(
        _fetch, max_retries=5, base_delay=2.0, label=f"chip sample_id={sample_id}"
    )
    chip, n_imputed = fill_cloud_gaps(chip)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npy")
    np.save(tmp_path, chip)
    tmp_path.replace(cache_path)
    return sample_id, chip, n_imputed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 32x32x6x6 Sentinel-2 chips for Prithvi-EO-2.0-600M-TL."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on 20 stratified polygons and verify shapes and zero NaNs.",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=DEFAULT_SCALE_M,
        choices=[10, 30],
        help="Pixel resolution in meters: 10 (320m patch) or 30 (960m patch). Default: 10.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="ThreadPoolExecutor worker count (default: 16).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output .npz path.",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep per-chip .npy cache directory after packing .npz.",
    )
    parser.add_argument(
        "--master-gt",
        type=Path,
        default=None,
        help="Optional explicit master GT GeoPackage path.",
    )
    parser.add_argument(
        "--existing-chips",
        type=Path,
        default=None,
        help="Optional existing .npz (e.g. prithvi_chips.npz) to reuse matching sample_ids.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional explicit cache directory for per-chip .npy files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_id = init_gee()
    print(f"Initialized GEE High-Volume Endpoint (project={project_id})")

    if args.master_gt is not None:
        gdf = gpd.read_file(args.master_gt, layer="ground_truth")
    else:
        gdf = load_master_gt(dry_run=args.dry_run)
    gdf = gdf.sort_values("sample_id").reset_index(drop=True)
    n_samples = len(gdf)
    print(f"Loaded {n_samples} polygons (dry_run={args.dry_run}, scale={args.scale}m)")

    transformer = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    cx_utm, cy_utm = transformer.transform(
        gdf["lon"].to_numpy(dtype=np.float64),
        gdf["lat"].to_numpy(dtype=np.float64),
    )

    roi = ee.Geometry.Rectangle(list(KARNATAKA_BOUNDS))
    stacked_img = build_prithvi_stack(roi)

    if args.output is not None:
        out_path = args.output
    elif args.dry_run:
        out_path = PROCESSED_DIR / "prithvi_chips_dryrun.npz"
    else:
        out_path = PROCESSED_DIR / "prithvi_chips.npz"

    if args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        cache_dir = PROCESSED_DIR / (
            "_ckpt_prithvi_dryrun" if args.dry_run else "_ckpt_prithvi"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = gdf["sample_id"].to_numpy(dtype=np.int64)
    id_to_pos = {int(sid): idx for idx, sid in enumerate(sample_ids)}
    chips_tensor = np.empty(
        (n_samples, len(PRITHVI_BANDS), len(BIMONTHLY_WINDOWS), CHIP_SIZE, CHIP_SIZE),
        dtype=np.int16,
    )

    reused_sids: set[int] = set()
    if args.existing_chips is not None and args.existing_chips.exists() and not args.dry_run:
        with np.load(args.existing_chips) as old_npz:
            old_sids = old_npz["sample_id"].astype(np.int64)
            old_chips = old_npz["chips"]
            for old_idx, sid in enumerate(old_sids):
                sid_int = int(sid)
                if sid_int in id_to_pos:
                    chips_tensor[id_to_pos[sid_int]] = old_chips[old_idx]
                    reused_sids.add(sid_int)
        print(
            f"Incremental mode: reused {len(reused_sids)} chips from {args.existing_chips.name}; "
            f"downloading {n_samples - len(reused_sids)} new chips.",
            flush=True,
        )

    total_imputed_pixels = 0
    # Submit in spatial order so nearby polygons share hot GEE tile caches,
    # while writing into chips_tensor in sample_id order.
    block_xy = gdf["spatial_block"].str.split("_", expand=True).astype(int)
    submit_order = [
        i
        for i in (
            gdf.assign(_bx=block_xy[0], _by=block_xy[1])
            .sort_values(["district", "_bx", "_by", "sample_id"])
            .index.to_numpy()
        )
        if int(sample_ids[i]) not in reused_sids
    ]

    if submit_order:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    download_single_chip,
                    int(sample_ids[i]),
                    float(cx_utm[i]),
                    float(cy_utm[i]),
                    stacked_img,
                    args.scale,
                    cache_dir / f"chip_{int(sample_ids[i]):05d}.npy",
                )
                for i in submit_order
            ]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Prithvi chips",
                mininterval=5.0,
            ):
                sid, chip, imputed = fut.result()
                chips_tensor[id_to_pos[sid]] = chip
                total_imputed_pixels += imputed

    new_elements = len(submit_order) * chips_tensor[0].size if submit_order else 0
    imputed_pct = 100.0 * total_imputed_pixels / new_elements if new_elements else 0.0
    print(
        f"Completed {n_samples} chips (reused={len(reused_sids)}, downloaded={len(submit_order)}) | "
        f"imputed new cloud-gap elements: {total_imputed_pixels}/{new_elements} ({imputed_pct:.3f}%)"
    )

    years, doys = compute_window_metadata()
    lats = gdf["lat"].to_numpy(dtype=np.float32)
    lons = gdf["lon"].to_numpy(dtype=np.float32)
    location_coords = np.stack([lats, lons], axis=1).astype(np.float32)
    temporal_one = np.stack([years, doys], axis=1).astype(np.float32)
    temporal_coords = np.broadcast_to(
        temporal_one[None, :, :], (n_samples, len(BIMONTHLY_WINDOWS), 2)
    ).copy()

    # Verification assertions
    expected_shape = (n_samples, 6, 6, 32, 32)
    assert chips_tensor.shape == expected_shape, (
        f"Unexpected tensor shape {chips_tensor.shape} != {expected_shape}"
    )
    assert not np.isnan(chips_tensor).any(), "Found NaNs in chips_tensor!"
    assert int(chips_tensor.min()) >= 0 and int(chips_tensor.max()) <= 10000, (
        f"Values out of [0, 10000]: min={chips_tensor.min()}, max={chips_tensor.max()}"
    )
    assert np.isfinite(location_coords).all(), "Non-finite lat/lon metadata!"
    assert np.isfinite(temporal_coords).all(), "Non-finite year/doy metadata!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_suffix(".tmp.npz")
    save_kwargs: dict[str, object] = dict(
        chips=chips_tensor,
        sample_id=sample_ids,
        lat=lats,
        lon=lons,
        year=years,
        doy=doys,
        location_coords=location_coords,
        temporal_coords=temporal_coords,
        crop_label=gdf["crop_label"].to_numpy(dtype=str),
        is_sugarcane=gdf["is_sugarcane"].to_numpy(dtype=np.int64),
        fold_id=gdf["fold_id"].to_numpy(dtype=np.int64),
        district=gdf["district"].to_numpy(dtype=str),
        band_names=np.array(PRITHVI_BANDS, dtype=str),
        window_starts=np.array([w[0] for w in BIMONTHLY_WINDOWS], dtype=str),
        window_ends=np.array([w[1] for w in BIMONTHLY_WINDOWS], dtype=str),
        scale_m=np.int32(args.scale),
    )
    if "split" in gdf.columns:
        save_kwargs["split"] = gdf["split"].to_numpy(dtype=str)
    np.savez_compressed(tmp_npz, **save_kwargs)
    tmp_npz.replace(out_path)

    # Read-back verification
    with np.load(out_path) as data:
        loaded_chips = data["chips"]
        assert loaded_chips.shape == expected_shape
        assert loaded_chips.dtype == np.int16
        assert not np.isnan(loaded_chips).any()
        assert int(loaded_chips.min()) >= 0 and int(loaded_chips.max()) <= 10000
        print(
            f"Saved & verified {out_path} | chips={loaded_chips.shape} {loaded_chips.dtype} "
            f"| min={loaded_chips.min()} max={loaded_chips.max()} "
            f"| location_coords={data['location_coords'].shape} "
            f"| temporal_coords={data['temporal_coords'].shape}"
        )

    if not args.keep_cache:
        for p in cache_dir.glob("*.npy"):
            p.unlink()
        try:
            cache_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
