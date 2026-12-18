"""Generate 3 Mandya 100m EPSG:32643 Seasonal & Combined GeoTIFF Maps + Area Stats.

Outputs:
  1. outputs/maps/mandya_kharif_2025_100m.tif   + mandya_kharif_legend.csv
  2. outputs/maps/mandya_summer_2026_100m.tif   + mandya_summer_legend.csv
  3. outputs/maps/mandya_combined_3cat_100m.tif + mandya_combined_legend.csv
  4. outputs/metrics/mandya_seasonal_area_stats.csv
  5. deploy_assets/mandya_kharif_points.parquet, mandya_summer_points.parquet, mandya_combined_points.parquet
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from rasterio import features as rio_features
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

map09 = importlib.import_module("09_generate_mandya_map")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"

NODATA_U8 = 255
PIXEL_AREA_HA = 1.0  # 100m x 100m = 1.0 ha/px
FALLOW_NDVI_THRESH = 0.28
INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _write_colormap_tif(
    path: Path, arr: np.ndarray, transform: Any, cmap: dict[int, tuple[int, int, int, int]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:32643",
        transform=transform,
        nodata=NODATA_U8,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(arr, 1)
        dst.write_colormap(1, cmap)


def _train_raster_aligned_seasonal_clf(season: str, q_ranges: tuple[range, range]) -> tuple[lgb.LGBMClassifier, LabelEncoder]:
    """Train fast 100m-raster-aligned LightGBM on seasonal GT using 2-quarter (10-band) features."""
    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    tr_m = (gt["season_split"] == f"{season}_train_80").to_numpy()

    cols_q1 = []
    cols_q2 = []
    for idx in INDICES:
        q1_c = [f"{idx}_t{t:02d}" for t in q_ranges[0] if f"{idx}_t{t:02d}" in ts.columns]
        q2_c = [f"{idx}_t{t:02d}" for t in q_ranges[1] if f"{idx}_t{t:02d}" in ts.columns]
        cols_q1.append(ts[q1_c].mean(axis=1).to_numpy(dtype=np.float32))
        cols_q2.append(ts[q2_c].mean(axis=1).to_numpy(dtype=np.float32))
    X = np.column_stack(cols_q1 + cols_q2).astype(np.float32)

    le = LabelEncoder()
    y = le.fit_transform(gt["crop_label"].to_numpy())
    clf = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.06, num_leaves=31, class_weight="balanced",
        n_jobs=-1, random_state=42, verbose=-1,
    )
    clf.fit(X[tr_m], y[tr_m])
    return clf, le


def main() -> None:
    t0 = time.perf_counter()
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build Mandya 100m grid + Crop Mask + GEE 20-band stack (q1..q4)
    import math
    from concurrent.futures import ThreadPoolExecutor
    import ee
    from rasterio.transform import from_origin

    dist_gdf = gpd.read_file(PROJECT_ROOT / "data" / "raw" / "District Boundary" / "District.shp").to_crs("EPSG:32643")
    mandya_gdf = dist_gdf[dist_gdf["KGISDist_1"] == "Mandya"].copy()
    mandya_utm = mandya_gdf.geometry.iloc[0]
    mandya_wgs = mandya_gdf.to_crs("EPSG:4326").geometry.iloc[0]

    minx, miny, maxx, maxy = mandya_utm.bounds
    minx, miny = math.floor(minx / 100.0) * 100.0, math.floor(miny / 100.0) * 100.0
    maxx, maxy = math.ceil(maxx / 100.0) * 100.0, math.ceil(maxy / 100.0) * 100.0
    w, h = int(round((maxx - minx) / 100.0)), int(round((maxy - miny) / 100.0))
    transform = from_origin(minx, maxy, 100.0, 100.0)

    crop_mask_gdf = gpd.read_file(PROJECT_ROOT / "data" / "raw" / "Agriculture Crop Mask" / "Mandya.shp").to_crs("EPSG:32643")
    dist_mask = rio_features.rasterize([(mandya_utm, 1)], out_shape=(h, w), transform=transform, fill=0, dtype=np.uint8, all_touched=True) == 1
    ag_mask = rio_features.rasterize([(g, 1) for g in crop_mask_gdf.geometry], out_shape=(h, w), transform=transform, fill=0, dtype=np.uint8, all_touched=True) == 1
    valid_mask = dist_mask & ag_mask

    map09.gee_common.init_gee()
    bw = mandya_wgs.bounds
    roi = ee.Geometry.Rectangle([bw[0] - 0.05, bw[1] - 0.05, bw[2] + 0.05, bw[3] + 0.05])
    ee_img, band_names = map09.build_mandya_20band_image(roi)

    stack_20 = np.full((20, h, w), np.nan, dtype=np.float32)
    tiles = [(r0, c0, min(512, h - r0), min(512, w - c0)) for r0 in range(0, h, 512) for c0 in range(0, w, 512) if valid_mask[r0:min(h, r0+512), c0:min(w, c0+512)].any()]

    def _fetch_tile(spec: tuple[int, int, int, int]) -> tuple[int, int, int, int, np.ndarray]:
        r0, c0, th, tw = spec
        tx = float(minx + c0 * 100.0)
        ty = float(maxy - r0 * 100.0)
        req = {
            "expression": ee_img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": tw, "height": th},
                "affineTransform": {"scaleX": 100.0, "shearX": 0.0, "translateX": tx, "shearY": 0.0, "scaleY": -100.0, "translateY": ty},
                "crsCode": "EPSG:32643",
            },
        }
        raw_arr = map09.gee_common.retry_with_backoff(
            lambda: ee.data.computePixels(req), max_retries=4, base_delay=2.0, label=f"100m tile ({r0},{c0})"
        )
        cube = np.stack([raw_arr[b].astype(np.float32) for b in band_names], axis=0)
        cube = np.where(cube == -32768, np.nan, cube / 10000.0)
        return r0, c0, th, tw, cube

    with ThreadPoolExecutor(max_workers=4) as ex:
        for r0, c0, th, tw, arr in ex.map(_fetch_tile, tiles):
            stack_20[:, r0:r0+th, c0:c0+tw] = arr
    print(f"Fetched Mandya 100m 20-band stack: {stack_20.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Train raster-aligned Kharif (q1, q2 -> t02..t07 & t08..t13) & Summer (q3, q4 -> t14..t18 & t19..t23)
    clf_kh, le_kh = _train_raster_aligned_seasonal_clf("kharif", (range(2, 8), range(8, 14)))
    clf_su, le_su = _train_raster_aligned_seasonal_clf("summer", (range(14, 19), range(19, 24)))

    kh_classes = le_kh.classes_.tolist()
    if "Fallow" not in kh_classes:
        kh_classes.append("Fallow")
    kh_fallow_id = kh_classes.index("Fallow")

    su_classes = le_su.classes_.tolist()
    if "Fallow" not in su_classes:
        su_classes.append("Fallow")
    su_fallow_id = su_classes.index("Fallow")

    # 3. Predict Kharif (bands 0..9) & Summer (bands 10..19) over valid cropland pixels
    ys, xs = np.where(valid_mask)
    X_kh_px = np.nan_to_num(stack_20[0:10, ys, xs].T, nan=0.0).astype(np.float32)
    X_su_px = np.nan_to_num(stack_20[10:20, ys, xs].T, nan=0.0).astype(np.float32)

    pred_kh = clf_kh.predict(X_kh_px).astype(np.uint8)
    pred_su = clf_su.predict(X_su_px).astype(np.uint8)

    # Physically grounded Fallow rule: peak seasonal NDVI < 0.28 -> Fallow
    kh_peak_ndvi = np.maximum(X_kh_px[:, 2], X_kh_px[:, 7])
    su_peak_ndvi = np.maximum(X_su_px[:, 2], X_su_px[:, 7])
    pred_kh[kh_peak_ndvi < FALLOW_NDVI_THRESH] = kh_fallow_id
    pred_su[su_peak_ndvi < FALLOW_NDVI_THRESH] = su_fallow_id

    kh_map = np.full((h, w), NODATA_U8, dtype=np.uint8)
    su_map = np.full((h, w), NODATA_U8, dtype=np.uint8)
    kh_map[ys, xs] = pred_kh
    su_map[ys, xs] = pred_su
    kh_map = map09._majority_filter_3x3_numba(kh_map, valid_mask, len(kh_classes))
    su_map = map09._majority_filter_3x3_numba(su_map, valid_mask, len(su_classes))

    # 4. Combined 3-Category Map:
    #   0 = Dual-Season Rotation / Different Crops (both active, kh_crop != su_crop)
    #   1 = Single-Season Cropped Only (active in one season, Fallow in the other; or continuous perennial)
    #   2 = Fallow Land (Fallow in BOTH Kharif and Summer)
    comb_map = np.full((h, w), NODATA_U8, dtype=np.uint8)
    kh_v = kh_map[ys, xs]
    su_v = su_map[ys, xs]
    kh_active = kh_v != kh_fallow_id
    su_active = su_v != su_fallow_id
    both_fallow = (~kh_active) & (~su_active)
    kh_names_px = np.array([kh_classes[int(i)] for i in kh_v])
    su_names_px = np.array([su_classes[int(i)] for i in su_v])
    dual_diff = kh_active & su_active & (kh_names_px != su_names_px)

    comb_px = np.ones(len(ys), dtype=np.uint8)  # Default 1 = Single-Season Cropped Only
    comb_px[dual_diff] = 0
    comb_px[both_fallow] = 2
    comb_map[ys, xs] = comb_px

    # 5. Write GeoTIFFs + Colormaps + Legends
    kh_cmap = {i: (*_hex_to_rgb(map09.CROP_PALETTE.get(c, "#64748B")), 255) for i, c in enumerate(kh_classes)}
    su_cmap = {i: (*_hex_to_rgb(map09.CROP_PALETTE.get(c, "#64748B")), 255) for i, c in enumerate(su_classes)}
    comb_classes = ["Dual-Season Rotation (Different Crops)", "Single-Season Cropped Only", "Fallow Land (Both Seasons)"]
    comb_colors = ["#00C853", "#FFB300", "#94A3B8"]
    comb_cmap = {i: (*_hex_to_rgb(hx), 255) for i, hx in enumerate(comb_colors)}

    _write_colormap_tif(MAPS_DIR / "mandya_kharif_2025_100m.tif", kh_map, transform, kh_cmap)
    _write_colormap_tif(MAPS_DIR / "mandya_summer_2026_100m.tif", su_map, transform, su_cmap)
    _write_colormap_tif(MAPS_DIR / "mandya_combined_3cat_100m.tif", comb_map, transform, comb_cmap)

    for fn in ["mandya_kharif_2025_100m.tif", "mandya_summer_2026_100m.tif", "mandya_combined_3cat_100m.tif"]:
        shutil.copy2(MAPS_DIR / fn, DEPLOY_DIR / fn)

    def _save_legend(classes_list: list[str], arr: np.ndarray, out_csv: Path, palette_fn: Any) -> pd.DataFrame:
        tot = max(1, int((arr != NODATA_U8).sum()))
        rows = []
        for i, c in enumerate(classes_list):
            px = int((arr == i).sum())
            rows.append({"class_id": i, "crop_label": c, "hex_color": palette_fn(i, c), "pixels": px, "area_ha": round(px * PIXEL_AREA_HA, 2), "pct_area": round(100.0 * px / tot, 2)})
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False)
        return df

    df_kh_leg = _save_legend(kh_classes, kh_map, MAPS_DIR / "mandya_kharif_legend.csv", lambda i, c: map09.CROP_PALETTE.get(c, "#64748B"))
    df_su_leg = _save_legend(su_classes, su_map, MAPS_DIR / "mandya_summer_legend.csv", lambda i, c: map09.CROP_PALETTE.get(c, "#64748B"))
    df_cb_leg = _save_legend(comb_classes, comb_map, MAPS_DIR / "mandya_combined_legend.csv", lambda i, c: comb_colors[i])

    # 6. Complete Mandya Area Stats (Kharif, Summer, Combined 3-Cat + Taluk breakdown)
    stats_rows = []
    for sec, df_l in [("kharif_crops", df_kh_leg), ("summer_crops", df_su_leg), ("combined_3cat", df_cb_leg)]:
        for _, r in df_l.iterrows():
            stats_rows.append({"section": sec, "category": r["crop_label"], "pixels": int(r["pixels"]), "area_ha": float(r["area_ha"]), "pct_area": float(r["pct_area"])})

    taluk_shp = PROJECT_ROOT / "data" / "raw" / "Taluk Boundary" / "Taluk.shp"
    if taluk_shp.exists():
        tgdf = gpd.read_file(taluk_shp).to_crs("EPSG:32643")
        if "KGISDist_1" in tgdf.columns:
            tgdf = tgdf[tgdf["KGISDist_1"].astype(str).str.contains("Mandya", case=False, na=False)]
        t_col = next((c for c in ["KGISTaluk_", "TALUK_NAME", "Taluk_Name", "taluk"] if c in tgdf.columns), None)
        if t_col and not tgdf.empty:
            for _, trow in tgdf.iterrows():
                tmask = rio_features.rasterize([(trow.geometry, 1)], out_shape=(h, w), transform=transform, fill=0, dtype="uint8") == 1
                v_t = tmask & (comb_map != NODATA_U8)
                tot_t = max(1, int(v_t.sum()))
                for cid, cname in enumerate(comb_classes):
                    px = int((v_t & (comb_map == cid)).sum())
                    stats_rows.append({"section": f"taluk_{str(trow[t_col]).strip()}", "category": cname, "pixels": px, "area_ha": round(px * PIXEL_AREA_HA, 2), "pct_area": round(100.0 * px / tot_t, 2)})

    pd.DataFrame(stats_rows).to_csv(METRICS_DIR / "mandya_seasonal_area_stats.csv", index=False)

    # 7. Save Mandya Seasonal Points Parquets for 60-FPS WebGL Maps
    for season, out_p in [("kharif", "mandya_kharif_points.parquet"), ("summer", "mandya_summer_points.parquet")]:
        gt_s = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth")
        m_gt = gt_s[gt_s["district"] == "Mandya"].copy().reset_index(drop=True)
        df_pts = pd.DataFrame({
            "sample_id": m_gt["sample_id"].to_numpy(dtype=int),
            "true_crop": m_gt["crop_label"].to_numpy(),
            "is_sugarcane_true": m_gt["is_sugarcane"].to_numpy(dtype=int),
            "split": m_gt["season_split"].to_numpy(),
            "lat": np.round(m_gt["lat"].to_numpy(dtype=float), 6),
            "lon": np.round(m_gt["lon"].to_numpy(dtype=float), 6),
            "area_ha": np.round(m_gt["area_m2"].to_numpy(dtype=float) / 10000.0, 3),
        })
        df_pts.to_parquet(DEPLOY_DIR / out_p, index=False)

    print("Saved all 3 Mandya 100m GeoTIFFs & mandya_seasonal_area_stats.csv:")
    print(df_cb_leg[["crop_label", "area_ha", "pct_area"]].to_string(index=False))


if __name__ == "__main__":
    main()
