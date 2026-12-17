"""Extract Sentinel-1 and Sentinel-2 15-day time series and phenology stats from GEE.

Covers June 2025 – May 2026 (24 x 15-day median composites) for all polygons in
data/processed/master_gt.gpkg:
- Sentinel-1 (COPERNICUS/S1_GRD, IW, DESCENDING): dB -> linear power, 3x3 focal
  median speckle filter, RVI = 4*VH/(VV+VH), BR = VH/VV.
- Sentinel-2 (COPERNICUS/S2_SR_HARMONIZED + Cloud Score+ cs_cdf >= 0.60):
  NDVI, EVI, SAVI.
- Processes polygons in spatially compact batches of 250 polygons with
  per-batch parquet checkpoints (resume-safe) and parallel sub-requests with
  exponential backoff retries.
- Locally interpolates cloud gaps linearly, applies Savitzky-Golay smoothing
  (window_length=5, polyorder=2), and computes phenology summary stats
  (min, max, mean, std, amplitude, AUC, peak DOY) saved to
  data/processed/gt_timeseries.parquet.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import tqdm

from gee_common import (
    PROCESSED_DIR,
    init_gee,
    load_master_gt,
    retry_with_backoff,
)

START_DATE = date(2025, 6, 1)
END_DATE = date(2026, 6, 1)
N_STEPS = 24
STEP_DAYS = 15

S1_INDICES = ["RVI", "BR"]
S2_INDICES = ["NDVI", "EVI", "SAVI"]
ALL_INDICES = S1_INDICES + S2_INDICES

BATCH_SIZE = 250
S1_SUB_BATCH_SIZE = 125
S2_SUB_BATCH_SIZE = 25
S1_ORBIT_PASS = "DESCENDING"
CS_CDF_THRESHOLD = 0.60


def build_time_windows() -> list[tuple[int, str, str, int, float]]:
    """Build 24 x 15-day windows from 2025-06-01 through 2026-06-01.

    Returns list of (t_idx, start_iso, end_iso, mid_doy, mid_elapsed_days).
    """
    windows: list[tuple[int, str, str, int, float]] = []
    for t in range(N_STEPS):
        w_start = START_DATE + timedelta(days=t * STEP_DAYS)
        w_end = (
            END_DATE
            if t == N_STEPS - 1
            else START_DATE + timedelta(days=(t + 1) * STEP_DAYS)
        )
        w_mid = w_start + (w_end - w_start) / 2
        mid_doy = int(w_mid.timetuple().tm_yday)
        mid_elapsed = (w_mid - START_DATE).total_seconds() / 86400.0
        windows.append((t, w_start.isoformat(), w_end.isoformat(), mid_doy, mid_elapsed))
    return windows


def _add_s1_indices(img: ee.Image) -> ee.Image:
    """Convert S1 VV/VH dB to linear power, apply 3x3 focal median, compute RVI and BR."""
    linear = ee.Image(10.0).pow(img.select(["VV", "VH"]).divide(10.0))
    filtered = linear.focalMedian(radius=1, kernelType="square", units="pixels")
    vv = filtered.select("VV")
    vh = filtered.select("VH")
    total = vv.add(vh)
    rvi = vh.multiply(4.0).divide(total).updateMask(total.gt(1e-6)).rename("RVI")
    br = vh.divide(vv).updateMask(vv.gt(1e-6)).clamp(0.0, 10.0).rename("BR")
    return ee.Image.cat([rvi, br]).copyProperties(img, ["system:time_start"])


def _add_s2_indices(img: ee.Image) -> ee.Image:
    """Compute NDVI, EVI, and SAVI from reflectance-scaled S2_SR_HARMONIZED bands."""
    scaled = img.select(["B2", "B4", "B8"]).multiply(0.0001)
    blue = scaled.select("B2")
    red = scaled.select("B4")
    nir = scaled.select("B8")

    valid_refl = blue.gte(0.0).And(red.gte(0.0)).And(nir.gte(0.0))
    nir = nir.updateMask(valid_refl)
    red = red.updateMask(valid_refl)
    blue = blue.updateMask(valid_refl)

    ndvi_den = nir.add(red)
    ndvi = (
        nir.subtract(red)
        .divide(ndvi_den)
        .updateMask(ndvi_den.gt(1e-6))
        .clamp(-1.0, 1.0)
        .rename("NDVI")
    )

    evi_den = nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0)
    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(evi_den)
        .updateMask(evi_den.abs().gt(1e-4))
        .clamp(-1.0, 2.0)
        .rename("EVI")
    )

    savi = (
        nir.subtract(red)
        .multiply(1.5)
        .divide(nir.add(red).add(0.5))
        .clamp(-1.0, 1.5)
        .rename("SAVI")
    )
    return ee.Image.cat([ndvi, evi, savi]).copyProperties(img, ["system:time_start"])


def _safe_median_composite(
    col: ee.ImageCollection, band_names: list[str], renamed_bands: list[str]
) -> ee.Image:
    """Compute median composite while preserving exact band schema even if col is empty."""
    empty_masked = (
        ee.Image.constant([0.0] * len(band_names))
        .selfMask()
        .toFloat()
        .rename(band_names)
    )
    merged = ee.ImageCollection.fromImages([empty_masked]).merge(col.select(band_names))
    return merged.median().toFloat().rename(renamed_bands)


def _gdf_to_fc(gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    """Convert a GeoDataFrame slice into an Earth Engine FeatureCollection."""
    features = [
        ee.Feature(
            ee.Geometry(row.geometry.__geo_interface__),
            {"sample_id": int(row["sample_id"])},
        )
        for _, row in gdf.iterrows()
    ]
    return ee.FeatureCollection(features)


def build_s1_image(
    windows: list[tuple[int, str, str, int, float]], bounds: ee.Geometry | ee.FeatureCollection
) -> tuple[ee.Image, list[str]]:
    """Build 48-band S1 24 x 15-day composite image (RVI, BR) scoped to bounds."""
    s1_base = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(bounds)
        .filterDate(START_DATE.isoformat(), END_DATE.isoformat())
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", S1_ORBIT_PASS))
        .map(_add_s1_indices)
    )
    imgs: list[ee.Image] = []
    bands: list[str] = []
    for t_idx, w_start, w_end, _, _ in windows:
        names = [f"{b}_t{t_idx:02d}" for b in S1_INDICES]
        imgs.append(_safe_median_composite(s1_base.filterDate(w_start, w_end), S1_INDICES, names))
        bands.extend(names)
    return ee.Image.cat(imgs).toFloat(), bands


def build_s2_image(
    windows: list[tuple[int, str, str, int, float]], bounds: ee.Geometry | ee.FeatureCollection
) -> tuple[ee.Image, list[str]]:
    """Build S2 15-day composite image (NDVI, EVI, SAVI) scoped to bounds & window span."""
    span_start = windows[0][1]
    span_end = windows[-1][2]
    s2_raw = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(bounds)
        .filterDate(span_start, span_end)
    )
    cs_raw = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(bounds)
        .filterDate(span_start, span_end)
    )
    s2_base = s2_raw.linkCollection(cs_raw, ["cs_cdf"]).map(
        lambda img: _add_s2_indices(img.updateMask(img.select("cs_cdf").gte(CS_CDF_THRESHOLD)))
    )
    imgs: list[ee.Image] = []
    bands: list[str] = []
    for t_idx, w_start, w_end, _, _ in windows:
        names = [f"{b}_t{t_idx:02d}" for b in S2_INDICES]
        imgs.append(_safe_median_composite(s2_base.filterDate(w_start, w_end), S2_INDICES, names))
        bands.extend(names)
    return ee.Image.cat(imgs).toFloat(), bands


def _extract_subchunk(
    sensor: str,
    batch_idx: int,
    sub_idx: int,
    sub_gdf: gpd.GeoDataFrame,
    windows_slice: list[tuple[int, str, str, int, float]],
) -> tuple[str, int, pd.DataFrame]:
    """Extract S1 or S2 polygon means for a compact spatial sub-chunk with retries."""
    def _run() -> pd.DataFrame:
        fc = _gdf_to_fc(sub_gdf)
        if sensor == "S1":
            img, band_order = build_s1_image(windows_slice, fc)
            tile_scale = 2
        else:
            img, band_order = build_s2_image(windows_slice, fc)
            tile_scale = 4

        reduced = img.reduceRegions(
            collection=fc,
            reducer=ee.Reducer.mean(),
            scale=10,
            tileScale=tile_scale,
        )
        info = reduced.getInfo()
        records: list[dict[str, object]] = []
        for feat in info["features"]:
            props = feat["properties"]
            rec: dict[str, object] = {"sample_id": int(props["sample_id"])}
            for b in band_order:
                val = props.get(b)
                rec[b] = float(val) if val is not None else np.nan
            records.append(rec)
        return pd.DataFrame(records)

    df_sub = retry_with_backoff(
        _run,
        max_retries=5,
        base_delay=3.0,
        label=f"{sensor} batch={batch_idx:03d} sub={sub_idx:02d} (n={len(sub_gdf)})",
    )
    return sensor, batch_idx, df_sub


def interpolate_and_smooth(
    raw_df: pd.DataFrame, windows: list[tuple[int, str, str, int, float]]
) -> pd.DataFrame:
    """Linearly interpolate cloud gaps, apply Savitzky-Golay smoothing, and add stats."""
    x_steps = np.arange(N_STEPS, dtype=np.float64)
    mid_doys = np.array([w[3] for w in windows], dtype=np.int32)
    mid_days = np.array([w[4] for w in windows], dtype=np.float64)

    out_cols: dict[str, np.ndarray] = {
        "sample_id": raw_df["sample_id"].to_numpy(dtype=np.int64)
    }

    for idx_name in ALL_INDICES:
        col_names = [f"{idx_name}_t{t:02d}" for t in range(N_STEPS)]
        mat = raw_df[col_names].to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(mat)
        valid_counts = valid_mask.sum(axis=1)
        out_cols[f"{idx_name}_valid_steps"] = valid_counts.astype(np.int32)

        col_medians = np.nanmedian(mat, axis=0)
        col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)

        filled = mat.copy()
        zero_valid_rows = 0
        for i in range(mat.shape[0]):
            vm = valid_mask[i]
            if vm.all():
                continue
            if vm.sum() == 0:
                filled[i] = col_medians
                zero_valid_rows += 1
            else:
                filled[i] = np.interp(x_steps, x_steps[vm], mat[i, vm])

        if zero_valid_rows > 0:
            print(
                f"Warning: {zero_valid_rows} polygons had 0 raw valid steps for {idx_name}; "
                "used global step median fallback.",
                flush=True,
            )

        smoothed = savgol_filter(
            filled, window_length=5, polyorder=2, axis=1, mode="interp"
        )

        for t in range(N_STEPS):
            out_cols[f"{idx_name}_t{t:02d}"] = smoothed[:, t].astype(np.float32)

        vmin = smoothed.min(axis=1)
        vmax = smoothed.max(axis=1)
        vmean = smoothed.mean(axis=1)
        vstd = smoothed.std(axis=1, ddof=0)
        vamp = vmax - vmin
        vauc = np.trapezoid(smoothed, x=mid_days, axis=1)
        peak_idx = np.argmax(smoothed, axis=1)
        peak_doy = mid_doys[peak_idx]

        out_cols[f"{idx_name}_min"] = vmin.astype(np.float32)
        out_cols[f"{idx_name}_max"] = vmax.astype(np.float32)
        out_cols[f"{idx_name}_mean"] = vmean.astype(np.float32)
        out_cols[f"{idx_name}_std"] = vstd.astype(np.float32)
        out_cols[f"{idx_name}_amplitude"] = vamp.astype(np.float32)
        out_cols[f"{idx_name}_auc"] = vauc.astype(np.float32)
        out_cols[f"{idx_name}_peak_doy"] = peak_doy.astype(np.int32)

    return pd.DataFrame(out_cols)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract S1 + S2 time series via GEE.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on 20 stratified polygons and verify outputs without touching full output.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of concurrent GEE sub-chunk requests (default: 12).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Polygons per checkpoint batch (default: 250).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output parquet path.",
    )
    parser.add_argument(
        "--master-gt",
        type=Path,
        default=None,
        help="Optional explicit master GT GeoPackage path (e.g. data/processed/master_gt_v2.gpkg).",
    )
    parser.add_argument(
        "--existing-ts",
        type=Path,
        default=None,
        help="Optional existing smoothed parquet (e.g. data/processed/gt_timeseries.parquet) for incremental extraction.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Optional explicit checkpoint directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_id = init_gee()
    print(f"Initialized GEE High-Volume Endpoint (project={project_id})", flush=True)

    if args.master_gt is not None:
        gdf = gpd.read_file(args.master_gt, layer="ground_truth")
    else:
        gdf = load_master_gt(dry_run=args.dry_run)

    existing_smooth_df: pd.DataFrame | None = None
    extract_gdf = gdf
    if args.existing_ts is not None and args.existing_ts.exists() and not args.dry_run:
        existing_df = pd.read_parquet(args.existing_ts)
        reused_ids = set(existing_df["sample_id"].astype(int).tolist()) & set(
            gdf["sample_id"].astype(int).tolist()
        )
        extract_gdf = gdf[~gdf["sample_id"].isin(reused_ids)].copy()
        # Retain sample_id + all extracted feature columns (refresh metadata from master GT below)
        feature_cols_exist = [
            c
            for c in existing_df.columns
            if c == "sample_id"
            or any(c.startswith(f"{idx}_") for idx in ALL_INDICES)
        ]
        existing_smooth_df = existing_df.loc[
            existing_df["sample_id"].isin(reused_ids), feature_cols_exist
        ].copy()
        print(
            f"Incremental mode: reusing {len(existing_smooth_df)} rows from {args.existing_ts.name}; "
            f"extracting {len(extract_gdf)} new polygons.",
            flush=True,
        )

    # Sort numerically by UTM block (bx, by) so batches & sub-chunks are spatially compact
    block_xy = extract_gdf["spatial_block"].str.split("_", expand=True).astype(int)
    extract_gdf = (
        extract_gdf.assign(_bx=block_xy[0], _by=block_xy[1])
        .sort_values(["district", "_bx", "_by", "sample_id"])
        .drop(columns=["_bx", "_by"])
        .reset_index(drop=True)
    )
    print(f"Loaded {len(gdf)} total polygons | pending GEE extraction={len(extract_gdf)} (dry_run={args.dry_run})", flush=True)

    windows = build_time_windows()

    if args.output is not None:
        out_path = args.output
    elif args.dry_run:
        out_path = PROCESSED_DIR / "gt_timeseries_dryrun.parquet"
    else:
        out_path = PROCESSED_DIR / "gt_timeseries.parquet"

    if args.ckpt_dir is not None:
        ckpt_dir = args.ckpt_dir
    else:
        ckpt_dir = PROCESSED_DIR / (
            "_ckpt_s1_s2_dryrun" if args.dry_run else "_ckpt_s1_s2"
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    batches = [
        extract_gdf.iloc[start : start + args.batch_size].copy()
        for start in range(0, len(extract_gdf), args.batch_size)
    ]

    completed_frames: list[pd.DataFrame] = []
    pending_batches: list[tuple[int, gpd.GeoDataFrame]] = []
    for b_idx, b_gdf in enumerate(batches):
        ckpt_path = ckpt_dir / f"batch_{b_idx:03d}.parquet"
        if ckpt_path.exists():
            completed_frames.append(pd.read_parquet(ckpt_path))
        else:
            pending_batches.append((b_idx, b_gdf))

    print(
        f"Batches: {len(batches)} total (batch_size={args.batch_size}) | "
        f"resumed={len(completed_frames)} | pending={len(pending_batches)} | "
        f"workers={args.workers}",
        flush=True,
    )

    if pending_batches:
        expected_parts: dict[int, int] = {}
        collected_parts: dict[int, dict[str, list[pd.DataFrame]]] = defaultdict(
            lambda: {"S1": [], "S2_H1": [], "S2_H2": []}
        )
        futures: dict[Future[tuple[str, int, pd.DataFrame]], int] = {}
        win_h1, win_h2 = windows[:12], windows[12:]

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for b_idx, b_gdf in pending_batches:
                s1_subs = [
                    b_gdf.iloc[s : s + S1_SUB_BATCH_SIZE]
                    for s in range(0, len(b_gdf), S1_SUB_BATCH_SIZE)
                ]
                s2_subs = [
                    b_gdf.iloc[s : s + S2_SUB_BATCH_SIZE]
                    for s in range(0, len(b_gdf), S2_SUB_BATCH_SIZE)
                ]
                expected_parts[b_idx] = len(s1_subs) + 2 * len(s2_subs)

                for s_idx, sub_gdf in enumerate(s1_subs):
                    fut = executor.submit(
                        _extract_subchunk, "S1", b_idx, s_idx, sub_gdf, windows
                    )
                    futures[fut] = b_idx
                for s_idx, sub_gdf in enumerate(s2_subs):
                    fut_h1 = executor.submit(
                        _extract_subchunk, "S2_H1", b_idx, s_idx, sub_gdf, win_h1
                    )
                    fut_h2 = executor.submit(
                        _extract_subchunk, "S2_H2", b_idx, s_idx, sub_gdf, win_h2
                    )
                    futures[fut_h1] = b_idx
                    futures[fut_h2] = b_idx

            pbar = tqdm(total=len(pending_batches), desc="S1/S2 batches (250-poly)")
            for fut in as_completed(futures):
                sensor, b_idx, df_sub = fut.result()
                collected_parts[b_idx][sensor].append(df_sub)
                done_cnt = (
                    len(collected_parts[b_idx]["S1"])
                    + len(collected_parts[b_idx]["S2_H1"])
                    + len(collected_parts[b_idx]["S2_H2"])
                )
                if done_cnt == expected_parts[b_idx]:
                    s1_df = pd.concat(collected_parts[b_idx]["S1"], ignore_index=True)
                    s2_h1_df = pd.concat(collected_parts[b_idx]["S2_H1"], ignore_index=True)
                    s2_h2_df = pd.concat(collected_parts[b_idx]["S2_H2"], ignore_index=True)
                    batch_df = (
                        s1_df.merge(s2_h1_df, on="sample_id", how="inner")
                        .merge(s2_h2_df, on="sample_id", how="inner")
                    )

                    ckpt_path = ckpt_dir / f"batch_{b_idx:03d}.parquet"
                    tmp_path = ckpt_path.with_suffix(".tmp.parquet")
                    batch_df.to_parquet(tmp_path, index=False)
                    tmp_path.replace(ckpt_path)

                    completed_frames.append(batch_df)
                    del collected_parts[b_idx]
                    pbar.update(1)
                    print(
                        f"  Checkpoint saved: {ckpt_path.name} ({len(batch_df)} rows) "
                        f"[{len(completed_frames)}/{len(batches)}]",
                        flush=True,
                    )
            pbar.close()

    if completed_frames:
        raw_ts_df = pd.concat(completed_frames, ignore_index=True)

        for idx_name in ALL_INDICES:
            cols = [f"{idx_name}_t{t:02d}" for t in range(N_STEPS)]
            na_pct = 100.0 * raw_ts_df[cols].isna().mean().mean()
            print(f"  Raw GEE missingness [{idx_name}]: {na_pct:.2f}% across {N_STEPS} windows", flush=True)

        new_smooth_df = interpolate_and_smooth(raw_ts_df, windows)
        if existing_smooth_df is not None:
            smooth_df = pd.concat([existing_smooth_df, new_smooth_df], ignore_index=True)
        else:
            smooth_df = new_smooth_df
    elif existing_smooth_df is not None:
        smooth_df = existing_smooth_df
    else:
        raise RuntimeError("No extracted or existing time-series rows available.")

    meta_cols = [
        "sample_id",
        "crop_label",
        "is_sugarcane",
        "sub_stage",
        "crop_stage",
        "district",
        "season",
        "source_folder",
        "source_file",
        "sowing_date",
        "lat",
        "lon",
        "area_m2",
        "spatial_block",
        "fold_id",
    ]
    if "split" in gdf.columns:
        meta_cols.insert(meta_cols.index("fold_id"), "split")
    meta_df = pd.DataFrame(gdf[meta_cols])
    final_df = (
        meta_df.merge(smooth_df, on="sample_id", how="inner")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    feature_cols = [c for c in smooth_df.columns if c != "sample_id"]
    nan_count = int(final_df[feature_cols].isna().sum().sum())
    assert len(final_df) == len(gdf), f"Row mismatch: {len(final_df)} vs {len(gdf)}"
    assert nan_count == 0, f"Found {nan_count} NaNs in smoothed/phenology features!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(out_path, index=False)
    print(
        f"Saved {out_path} | shape={final_df.shape} | feature_NaNs={nan_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
