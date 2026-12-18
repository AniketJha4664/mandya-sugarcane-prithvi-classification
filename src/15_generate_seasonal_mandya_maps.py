"""v3.1: Fast 10m Mandya Dual-Season & Combined GeoTIFFs (predict at 100m -> nearest-neighbor 10m).

Outputs (10m ONLY, 0.01 ha/px, LZW tiled):
  1. outputs/maps/mandya_kharif_2025_10m.tif   + mandya_kharif_legend.csv
  2. outputs/maps/mandya_summer_2026_10m.tif   + mandya_summer_legend.csv
  3. outputs/maps/mandya_combined_3cat_10m.tif + mandya_combined_legend.csv
  4. outputs/metrics/mandya_seasonal_area_stats.csv & outputs/v3_mandya_area_stats.json
  5. outputs/maps/mandya_v3_points.parquet & deploy_assets/sample_mandya_test_10m.tif
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio import features as rio_features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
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
STACK_CACHE = PROJECT_ROOT / "data" / "mandya_stack_cache.npy"

PIXEL_SIZE_M = 10.0
PIXEL_AREA_HA = 0.01  # 10m x 10m = 0.01 ha/px
TILE_SIZE = 512
NODATA_U8 = 255
INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
PERENNIAL_CROPS = {"Sugarcane", "Coconut", "Arecanut"}
SOUTH_DISTRICTS = {"Mandya", "Mysuru"}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _train_mandya_calibrated_clf(season: str, q_ranges: tuple[range, range]) -> tuple[lgb.LGBMClassifier, LabelEncoder]:
    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    tr_m = (gt["season_split"] == f"{season}_train_80").to_numpy()

    cols_q1, cols_q2 = [], []
    for idx in INDICES:
        q1_c = [f"{idx}_t{t:02d}" for t in q_ranges[0] if f"{idx}_t{t:02d}" in ts.columns]
        q2_c = [f"{idx}_t{t:02d}" for t in q_ranges[1] if f"{idx}_t{t:02d}" in ts.columns]
        cols_q1.append(ts[q1_c].mean(axis=1).to_numpy(dtype=np.float32))
        cols_q2.append(ts[q2_c].mean(axis=1).to_numpy(dtype=np.float32))
    X = np.column_stack(cols_q1 + cols_q2).astype(np.float32)

    le = LabelEncoder()
    y = le.fit_transform(gt["crop_label"].to_numpy())
    sw = np.where(gt["district"].isin(SOUTH_DISTRICTS).to_numpy(), 3.0, 1.0).astype(np.float32)

    clf = lgb.LGBMClassifier(
        n_estimators=240, learning_rate=0.06, num_leaves=31, class_weight="balanced",
        n_jobs=-1, random_state=42, verbose=-1,
    )
    clf.fit(X[tr_m], y[tr_m], sample_weight=sw[tr_m])
    return clf, le


def _write_10m_tif(path: Path, arr10: np.ndarray, transform10: Any, cmap: dict[int, tuple[int, int, int, int]], tags: dict[str, str]) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", height=arr10.shape[0], width=arr10.shape[1], count=1, dtype="uint8",
        crs="EPSG:32643", transform=transform10, nodata=NODATA_U8,
        tiled=True, blockxsize=TILE_SIZE, blockysize=TILE_SIZE,
        compress="lzw", bigtiff="IF_SAFER",
    ) as dst:
        dst.write(arr10, 1)
        dst.write_colormap(1, cmap)
        dst.update_tags(**tags)


def main() -> None:
    t0 = time.perf_counter()
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    for old_tif in list(MAPS_DIR.glob("*_100m.tif")) + list(DEPLOY_DIR.glob("*_100m.tif")):
        old_tif.unlink()

    # 1. Mandya 10m grid & Crop Mask
    dist_gdf = gpd.read_file(PROJECT_ROOT / "data" / "raw" / "District Boundary" / "District.shp").to_crs("EPSG:32643")
    mandya_gdf = dist_gdf[dist_gdf["KGISDist_1"] == "Mandya"].copy()
    mandya_utm = mandya_gdf.geometry.iloc[0]
    mandya_wgs = mandya_gdf.to_crs("EPSG:4326").geometry.iloc[0]

    minx, miny, maxx, maxy = mandya_utm.bounds
    minx, miny = math.floor(minx / PIXEL_SIZE_M) * PIXEL_SIZE_M, math.floor(miny / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxx, maxy = math.ceil(maxx / PIXEL_SIZE_M) * PIXEL_SIZE_M, math.ceil(maxy / PIXEL_SIZE_M) * PIXEL_SIZE_M
    w, h = int(round((maxx - minx) / PIXEL_SIZE_M)), int(round((maxy - miny) / PIXEL_SIZE_M))
    transform10 = from_origin(minx, maxy, PIXEL_SIZE_M, PIXEL_SIZE_M)

    w100, h100 = int(math.ceil(w / 10.0)), int(math.ceil(h / 10.0))
    transform100 = from_origin(minx, maxy, 100.0, 100.0)
    print(f"Mandya 10m Grid: {w} x {h} px | 100m Compute Grid: {w100} x {h100} px", flush=True)

    crop_mask_gdf = gpd.read_file(PROJECT_ROOT / "data" / "raw" / "Agriculture Crop Mask" / "Mandya.shp").to_crs("EPSG:32643")
    dist_mask10 = rio_features.rasterize([(mandya_utm, 1)], out_shape=(h, w), transform=transform10, fill=0, dtype=np.uint8, all_touched=True) == 1
    ag_mask10 = rio_features.rasterize([(g, 1) for g in crop_mask_gdf.geometry], out_shape=(h, w), transform=transform10, fill=0, dtype=np.uint8, all_touched=True) == 1
    valid_mask10 = dist_mask10 & ag_mask10

    dist_mask100 = rio_features.rasterize([(mandya_utm, 1)], out_shape=(h100, w100), transform=transform100, fill=0, dtype=np.uint8, all_touched=True) == 1
    ag_mask100 = rio_features.rasterize([(g, 1) for g in crop_mask_gdf.geometry], out_shape=(h100, w100), transform=transform100, fill=0, dtype=np.uint8, all_touched=True) == 1
    valid_mask100 = dist_mask100 & ag_mask100

    # 2. Load cached 100m stack or fetch 4 strips once
    if STACK_CACHE.exists():
        stack_100 = np.load(STACK_CACHE)
        print(f"Loaded cached 100m stack {stack_100.shape} from {STACK_CACHE.name}", flush=True)
    else:
        ee.Initialize(project=os.getenv("GEE_PROJECT_ID", "kisan-ka-batman"), opt_url="https://earthengine-highvolume.googleapis.com")
        bw = mandya_wgs.bounds
        roi = ee.Geometry.Rectangle([bw[0] - 0.05, bw[1] - 0.05, bw[2] + 0.05, bw[3] + 0.05])
        ee_img, band_names = map09.build_mandya_20band_image(roi)
        stack_100 = np.full((20, h100, w100), np.nan, dtype=np.float32)
        step_h = max(1, (h100 + 3) // 4)
        for r_s in range(0, h100, step_h):
            r_h = min(step_h, h100 - r_s)
            req = {
                "expression": ee_img, "fileFormat": "NUMPY_NDARRAY",
                "grid": {"dimensions": {"width": w100, "height": r_h}, "affineTransform": {"scaleX": 100.0, "shearX": 0.0, "translateX": float(minx), "shearY": 0.0, "scaleY": -100.0, "translateY": float(maxy - r_s * 100.0)}, "crsCode": "EPSG:32643"},
            }
            raw_arr = map09.gee_common.retry_with_backoff(lambda r=req: ee.data.computePixels(r), max_retries=4, base_delay=2.0, label=f"100m strip {r_s}")
            part = np.stack([raw_arr[b].astype(np.float32) for b in band_names], axis=0)
            stack_100[:, r_s:r_s+r_h, :] = np.where(part == -32768, np.nan, part / 10000.0)
        np.save(STACK_CACHE, stack_100)
        print(f"Fetched & cached 100m stack {stack_100.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. Predict at 100m (~400k valid px -> ~2s!)
    clf_kh, le_kh = _train_mandya_calibrated_clf("kharif", (range(2, 8), range(8, 14)))
    clf_su, le_su = _train_mandya_calibrated_clf("summer", (range(14, 19), range(19, 24)))
    kh_classes = le_kh.classes_.tolist()
    if "Fallow" not in kh_classes: kh_classes.append("Fallow")
    kh_fallow_id = kh_classes.index("Fallow")
    su_classes = le_su.classes_.tolist()
    if "Fallow" not in su_classes: su_classes.append("Fallow")
    su_fallow_id = su_classes.index("Fallow")
    kh_per_ids = {kh_classes.index(c) for c in PERENNIAL_CROPS if c in kh_classes}
    su_per_ids = {su_classes.index(c) for c in PERENNIAL_CROPS if c in su_classes}

    ys, xs = np.where(valid_mask100)
    X_kh = np.nan_to_num(stack_100[0:10, ys, xs].T, nan=0.0).astype(np.float32)
    X_su = np.nan_to_num(stack_100[10:20, ys, xs].T, nan=0.0).astype(np.float32)
    p_kh = clf_kh.predict(X_kh).astype(np.uint8)
    su_probs = clf_su.predict_proba(X_su)
    summer_allowed = {"Cowpea", "Bengalgram", "Sorghum", "Sunflower", "Groundnut", "Maize", "Ragi", "Wheat", "Sugarcane", "Coconut", "Arecanut", "Fallow"}
    for ci, cname in enumerate(su_classes):
        if cname not in summer_allowed and ci < su_probs.shape[1]:
            su_probs[:, ci] = -1.0
    p_su = np.argmax(su_probs, axis=1).astype(np.uint8)

    kh_ndvi_max = np.maximum(X_kh[:, 2], X_kh[:, 7])
    su_ndvi_max = np.maximum(X_su[:, 2], X_su[:, 7])
    p_kh[(kh_ndvi_max < 0.35) | ((np.abs(X_kh[:, 2] - X_kh[:, 7]) < 0.12) & (np.maximum(X_kh[:, 3], X_kh[:, 8]) < 0.25))] = kh_fallow_id
    p_su[(su_ndvi_max < 0.35) | ((np.abs(X_su[:, 2] - X_su[:, 7]) < 0.12) & (np.maximum(X_su[:, 3], X_su[:, 8]) < 0.25))] = su_fallow_id

    # Perennial crops (Coconut, Arecanut, Sugarcane) require max NDVI >= 0.40 in BOTH seasons
    both_veg_ok = (kh_ndvi_max >= 0.40) & (su_ndvi_max >= 0.40)
    p_kh[np.isin(p_kh, list(kh_per_ids)) & (~both_veg_ok)] = kh_fallow_id
    p_su[np.isin(p_su, list(su_per_ids)) & (~both_veg_ok)] = su_fallow_id

    kh_act, su_act = p_kh != kh_fallow_id, p_su != su_fallow_id
    both_f = (~kh_act) & (~su_act)
    kh_nm = np.array([kh_classes[int(i)] for i in p_kh])
    su_nm = np.array([su_classes[int(i)] for i in p_su])
    is_per = np.isin(p_kh, list(kh_per_ids)) & np.isin(p_su, list(su_per_ids)) & (kh_nm == su_nm)
    p_cb = np.full(len(ys), 2, dtype=np.uint8)
    p_cb[kh_act & su_act & (kh_nm != su_nm) & (~is_per)] = 1
    p_cb[both_f] = 3

    arr100_kh = np.full((h100, w100), NODATA_U8, dtype=np.uint8); arr100_kh[ys, xs] = p_kh
    arr100_su = np.full((h100, w100), NODATA_U8, dtype=np.uint8); arr100_su[ys, xs] = p_su
    arr100_cb = np.full((h100, w100), NODATA_U8, dtype=np.uint8); arr100_cb[ys, xs] = p_cb

    # 4. Reproject ONLY tiny uint8 arrays to exact 10m grid (3s!)
    def _to_10m(src_u8: np.ndarray) -> np.ndarray:
        dst_u8 = np.full((h, w), NODATA_U8, dtype=np.uint8)
        reproject(
            source=src_u8, destination=dst_u8,
            src_transform=transform100, src_crs="EPSG:32643",
            dst_transform=transform10, dst_crs="EPSG:32643",
            resampling=Resampling.nearest, src_nodata=NODATA_U8, dst_nodata=NODATA_U8,
        )
        dst_u8[~valid_mask10] = NODATA_U8
        return dst_u8

    arr10_kh = _to_10m(arr100_kh)
    arr10_su = _to_10m(arr100_su)
    arr10_cb = _to_10m(arr100_cb)

    kh_cmap = {i: (*_hex_to_rgb(map09.CROP_PALETTE.get(c, "#64748B")), 255) for i, c in enumerate(kh_classes)}
    su_cmap = {i: (*_hex_to_rgb(map09.CROP_PALETTE.get(c, "#64748B")), 255) for i, c in enumerate(su_classes)}
    comb_classes = ["Dual-Season Rotation (Different Crops)", "Single-Season / Perennial Only", "Fallow Land (Both Seasons)"]
    comb_colors = ["#00C853", "#FFB300", "#94A3B8"]
    comb_cmap = {i + 1: (*_hex_to_rgb(hx), 255) for i, hx in enumerate(comb_colors)}

    kh_tif = MAPS_DIR / "mandya_kharif_2025_10m.tif"
    su_tif = MAPS_DIR / "mandya_summer_2026_10m.tif"
    cb_tif = MAPS_DIR / "mandya_combined_3cat_10m.tif"
    _write_10m_tif(kh_tif, arr10_kh, transform10, kh_cmap, {"CLASS_MAP": json.dumps({str(i): c for i, c in enumerate(kh_classes)})})
    _write_10m_tif(su_tif, arr10_su, transform10, su_cmap, {"CLASS_MAP": json.dumps({str(i): c for i, c in enumerate(su_classes)})})
    _write_10m_tif(cb_tif, arr10_cb, transform10, comb_cmap, {"CLASS_MAP": json.dumps({"1": comb_classes[0], "2": comb_classes[1], "3": comb_classes[2]})})

    # Sample 64x64 10m GeoTIFF
    with rasterio.open(kh_tif) as s_kh:
        win64 = Window(w // 2 - 32, h // 2 - 32, 64, 64)
        sub64 = s_kh.read(1, window=win64)
        prof = s_kh.profile.copy()
        prof.update(width=64, height=64, transform=s_kh.window_transform(win64))
        for sp_out in [MAPS_DIR / "sample_mandya_test_10m.tif", DEPLOY_DIR / "sample_mandya_test_10m.tif"]:
            with rasterio.open(sp_out, "w", **prof) as d64:
                d64.write(sub64, 1); d64.write_colormap(1, kh_cmap)

    # 5. Area stats & WebGL points
    kh_cnts = np.bincount(arr10_kh[valid_mask10], minlength=len(kh_classes))
    su_cnts = np.bincount(arr10_su[valid_mask10], minlength=len(su_classes))
    cb_cnts = np.bincount(arr10_cb[valid_mask10], minlength=4)

    def _save_leg(cls_l: list[str], cnts: np.ndarray, out_p: Path, pal_fn: Any, id_off: int = 0) -> pd.DataFrame:
        tot = max(1, int(cnts.sum()))
        df = pd.DataFrame([{"class_id": i + id_off, "crop_label": c, "hex_color": pal_fn(i, c), "pixels": int(cnts[i]), "area_ha": round(float(cnts[i]) * PIXEL_AREA_HA, 2), "pct_area": round(100.0 * float(cnts[i]) / tot, 2)} for i, c in enumerate(cls_l)])
        df.to_csv(out_p, index=False)
        return df

    df_kh_l = _save_leg(kh_classes, kh_cnts, MAPS_DIR / "mandya_kharif_legend.csv", lambda i, c: map09.CROP_PALETTE.get(c, "#64748B"))
    df_su_l = _save_leg(su_classes, su_cnts, MAPS_DIR / "mandya_summer_legend.csv", lambda i, c: map09.CROP_PALETTE.get(c, "#64748B"))
    df_cb_l = _save_leg(comb_classes, cb_cnts[1:4], MAPS_DIR / "mandya_combined_legend.csv", lambda i, c: comb_colors[i], id_off=1)

    stats_rows = [{"section": sec, "category": r["crop_label"], "pixels": int(r["pixels"]), "area_ha": float(r["area_ha"]), "pct_area": float(r["pct_area"])} for sec, df_l in [("kharif_crops", df_kh_l), ("summer_crops", df_su_l), ("combined_3cat", df_cb_l)] for _, r in df_l.iterrows()]
    pd.DataFrame(stats_rows).to_csv(METRICS_DIR / "mandya_seasonal_area_stats.csv", index=False)
    (PROJECT_ROOT / "outputs" / "v3_mandya_area_stats.json").write_text(json.dumps(stats_rows, indent=2), encoding="utf-8")

    # WebGL points with exact requested columns: lat, lon, field_type, kharif_crop, summer_crop, crop_type, taluk
    step_p = max(1, len(ys) // 6000)
    ys_p, xs_p = ys[::step_p], xs[::step_p]
    ux, uy = rasterio.transform.xy(transform100, ys_p, xs_p)
    lons, lats = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(ux, uy)
    cb_map_l = {1: "Double Field (Both-Season Irrigated)", 2: "Single Field", 3: "Fallow Land"}
    kh_l = [kh_classes[int(v)] for v in p_kh[::step_p]]
    su_l = [su_classes[int(v)] for v in p_su[::step_p]]
    ct_l = [f"Kharif: {k} | Summer: {s}" for k, s in zip(kh_l, su_l)]
    pts_df = pd.DataFrame({
        "lat": np.round(lats, 6), "lon": np.round(lons, 6),
        "field_type": [cb_map_l[int(v)] for v in p_cb[::step_p]],
        "kharif_crop": kh_l,
        "summer_crop": su_l,
        "crop_type": ct_l,
        "taluk": "Mandya",
    })
    pts_df.to_parquet(MAPS_DIR / "mandya_v3_points.parquet", index=False)

    print(f"\nCompleted ALL 3 10m GeoTIFFs in {time.perf_counter() - t0:.1f}s!")
    print(df_cb_l[["crop_label", "area_ha", "pct_area"]].to_string(index=False))


if __name__ == "__main__":
    main()
