"""Task 6: Fast Wall-to-Wall 250m Mandya Classification Maps, Area Stats & 300-DPI Cartography.

Workflow:
  1. Load Mandya District Boundary, Agriculture Crop Mask (38,618 polygons), Command Area,
     and Harvest details.xlsx.
  2. Fetch a single 250m wall-to-wall 20-band GeoTIFF/array from GEE High-Volume Endpoint
     (June 2025 - May 2026 quarterly S1 RVI/BR + S2 NDVI/EVI/SAVI medians).
  3. Align identical 45 seasonal + summary features on data/processed/gt_timeseries.parquet
     (7,083 GT polygons), verify 5-fold spatial CV accuracy (Overall & Mandya), and fit
     full Binary + 18-class LightGBM models.
  4. Predict over masked Mandya agricultural pixels, apply a 3x3 majority filter, and export:
       - outputs/maps/mandya_sugarcane_binary.tif
       - outputs/maps/mandya_multicrop.tif
  5. Compute Mandya area statistics (hectares & % by Crop, Taluk, and Command Area)
     cross-checked against Harvest details.xlsx -> outputs/metrics/mandya_area_stats.csv.
  6. Render two 300-DPI publication maps:
       - outputs/maps/mandya_binary_map.png
       - outputs/maps/mandya_multicrop_map.png
"""

from __future__ import annotations

import importlib
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import lightgbm as lgb
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio import features as rio_features
from rasterio.transform import from_origin
from scipy.ndimage import generic_filter
from scipy.spatial import cKDTree
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

gee_common = importlib.import_module("gee_common")
s1s2_mod = importlib.import_module("02_gee_extract_s1_s2")

PROJECT_ROOT = gee_common.PROJECT_ROOT
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"

METRIC_CRS = "EPSG:32643"
PIXEL_SIZE_M = 250.0
PIXEL_AREA_HA = (PIXEL_SIZE_M * PIXEL_SIZE_M) / 10_000.0  # 6.25 ha
NODATA_U8 = 255
RANDOM_STATE = 42

INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
QUARTERS = [
    ("q1", "2025-06-01", "2025-08-30", range(0, 6)),
    ("q2", "2025-08-30", "2025-11-28", range(6, 12)),
    ("q3", "2025-11-28", "2026-02-26", range(12, 18)),
    ("q4", "2026-02-26", "2026-06-01", range(18, 24)),
]

TALUK_NORM_MAP = {
    "K.R.NAGAR": "KRISHNARAJANAGAR",
    "KRISHNARAJPET": "KRISHNARAJAPET",
    "NANJANGUD": "NANJANAGUD",
    "PANDAVPURA": "PANDAVAPURA",
    "PIRIYAPATNA": "PERIYAPATNA",
}

CROP_PALETTE = {
    "Sugarcane": "#D62728",
    "Paddy": "#1F77B4",
    "Ragi": "#8C564B",
    "Maize": "#FF7F0E",
    "Coconut": "#006400",
    "Arecanut": "#2CA02C",
    "Banana": "#BCBD22",
    "Cotton": "#9467BD",
    "Soyabean": "#17BECF",
    "Greengram": "#66C2A5",
    "Urad": "#8DA0CB",
    "Tur": "#E377C2",
    "Sorghum": "#A6761D",
    "Ginger": "#E7298A",
    "Tobacco": "#D95F02",
    "Groundnut": "#FFD92F",
    "Mixed": "#A6D854",
    "Fallow": "#9CA3AF",
    "Others": "#6B7280",
    "Bajra": "#FB8072",
    "Bengalgram": "#FDB462",
    "Chilli": "#E41A1C",
    "Cowpea": "#B3DE69",
    "Sunflower": "#EAB308",
    "Wheat": "#D97706",
}


def build_mandya_20band_image(roi: ee.Geometry) -> tuple[ee.Image, list[str]]:
    """Build 20-band (5 indices x 4 quarters) GEE composite over Jun 2025 - May 2026."""
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(roi)
        .filterDate("2025-06-01", "2026-06-01")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .map(s1s2_mod._add_s1_indices)
    )
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate("2025-06-01", "2026-06-01")
        .linkCollection(
            ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
            .filterBounds(roi)
            .filterDate("2025-06-01", "2026-06-01"),
            ["cs_cdf"],
        )
        .map(lambda img: s1s2_mod._add_s2_indices(img.updateMask(img.select("cs_cdf").gte(0.60))))
    )

    imgs: list[ee.Image] = []
    band_names: list[str] = []
    for q_tag, w_start, w_end, _ in QUARTERS:
        s1_q_names = [f"{b}_{q_tag}" for b in ("RVI", "BR")]
        s2_q_names = [f"{b}_{q_tag}" for b in ("NDVI", "EVI", "SAVI")]
        s1_img = s1s2_mod._safe_median_composite(s1_col.filterDate(w_start, w_end), ["RVI", "BR"], s1_q_names)
        s2_img = s1s2_mod._safe_median_composite(s2_col.filterDate(w_start, w_end), ["NDVI", "EVI", "SAVI"], s2_q_names)
        imgs.extend([s1_img, s2_img])
        band_names.extend(s1_q_names + s2_q_names)

    return ee.Image.cat(imgs).toFloat(), band_names


def fetch_mandya_250m_raster(
    mandya_geom_utm: Any,
    mandya_geom_wgs84: Any,
) -> tuple[np.ndarray, list[str], rasterio.Affine, tuple[int, int], tuple[float, float, float, float]]:
    """Fetch 20-band 250m EPSG:32643 raster over Mandya via single computePixels call."""
    t0 = time.perf_counter()
    gee_common.init_gee()

    minx, miny, maxx, maxy = mandya_geom_utm.bounds
    minx = math.floor(minx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    miny = math.floor(miny / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxx = math.ceil(maxx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxy = math.ceil(maxy / PIXEL_SIZE_M) * PIXEL_SIZE_M

    width = int(round((maxx - minx) / PIXEL_SIZE_M))
    height = int(round((maxy - miny) / PIXEL_SIZE_M))
    transform = from_origin(minx, maxy, PIXEL_SIZE_M, PIXEL_SIZE_M)

    b_wgs = mandya_geom_wgs84.bounds
    roi = ee.Geometry.Rectangle([b_wgs[0] - 0.05, b_wgs[1] - 0.05, b_wgs[2] + 0.05, b_wgs[3] + 0.05])
    img, band_names = build_mandya_20band_image(roi)

    request = {
        "expression": img,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": width, "height": height},
            "affineTransform": {
                "scaleX": PIXEL_SIZE_M,
                "shearX": 0.0,
                "translateX": float(minx),
                "shearY": 0.0,
                "scaleY": -PIXEL_SIZE_M,
                "translateY": float(maxy),
            },
            "crsCode": METRIC_CRS,
        },
    }
    raw_arr = gee_common.retry_with_backoff(
        lambda: ee.data.computePixels(request),
        max_retries=4,
        base_delay=2.0,
        label=f"GEE 250m Mandya fetch ({width}x{height})",
    )
    cube = np.stack([raw_arr[b].astype(np.float32) for b in band_names], axis=-1)  # (H, W, 20)
    print(
        f"Fetched 250m GEE Mandya raster: {cube.shape} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return cube, band_names, transform, (height, width), (minx, miny, maxx, maxy)


def _expand_quarterly_to_45_features(
    q_cube: np.ndarray, band_names: list[str], valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, list[str]]:
    """Impute any quarterly gaps along Q1..Q4 and compute 45 seasonal + summary features."""
    # Input shape: (N, 20) with band_names like RVI_q1, BR_q1, ...
    b_to_col = {b: i for i, b in enumerate(band_names)}
    feat_cols: list[np.ndarray] = []
    feat_names: list[str] = []

    q_tags = [q[0] for q in QUARTERS]
    for idx_name in INDICES:
        q_mat = np.stack([q_cube[:, b_to_col[f"{idx_name}_{qt}"]] for qt in q_tags], axis=1)  # (N, 4)
        # Fill NaNs row-wise across quarters first, then fallback to valid global median
        ref_mat = q_mat[valid_mask] if valid_mask is not None else q_mat
        col_meds = np.nanmedian(ref_mat, axis=0)
        col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)

        bad = ~np.isfinite(q_mat)
        if bad.any():
            x_q = np.arange(4, dtype=np.float32)
            for i in np.where(bad.any(axis=1))[0]:
                row = q_mat[i]
                vm = np.isfinite(row)
                if vm.sum() == 0:
                    q_mat[i] = col_meds
                else:
                    q_mat[i] = np.interp(x_q, x_q[vm], row[vm])

        for qi, qt in enumerate(q_tags):
            feat_cols.append(q_mat[:, qi])
            feat_names.append(f"{idx_name}_{qt}")

        q_min = q_mat.min(axis=1)
        q_max = q_mat.max(axis=1)
        q_mean = q_mat.mean(axis=1)
        q_std = q_mat.std(axis=1, ddof=0)
        q_amp = q_max - q_min
        feat_cols.extend([q_min, q_max, q_mean, q_std, q_amp])
        feat_names.extend([f"{idx_name}_qmin", f"{idx_name}_qmax", f"{idx_name}_qmean", f"{idx_name}_qstd", f"{idx_name}_qamp"])

    return np.column_stack(feat_cols).astype(np.float32), feat_names


def _extract_gt_quarterly_features(ts_df: pd.DataFrame, band_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Compute identical 45 seasonal + summary features from gt_timeseries.parquet."""
    q_cols: list[np.ndarray] = []
    for b in band_names:
        idx_name, qt = b.split("_")
        t_range = next(q[3] for q in QUARTERS if q[0] == qt)
        step_cols = [f"{idx_name}_t{t:02d}" for t in t_range]
        q_cols.append(ts_df[step_cols].median(axis=1).to_numpy(dtype=np.float32))
    q_mat = np.column_stack(q_cols).astype(np.float32)
    return _expand_quarterly_to_45_features(q_mat, band_names)


def train_fast_aligned_s1s2_models(
    ts_df: pd.DataFrame, band_names: list[str]
) -> tuple[Any, Any, LabelEncoder, dict[str, float]]:
    """Train 80%-strict Binary + 24-class LightGBM+XGBoost ensemble on aligned S1+S2 features and eval on locked 20% GT."""
    import json
    import xgboost as xgb
    from sklearn.utils.class_weight import compute_sample_weight

    t0 = time.perf_counter()
    X, feat_names = _extract_gt_quarterly_features(ts_df, band_names)
    y_bin = ts_df["is_sugarcane"].to_numpy(dtype=np.int64)

    bundle_meta_path = PROJECT_ROOT / "outputs" / "models" / "live_bundle" / "label_encoder.json"
    le = LabelEncoder()
    if bundle_meta_path.exists():
        bmeta = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
        le.classes_ = np.array(bmeta["classes"])
        y_mc = le.transform(ts_df["crop_label"].to_numpy())
        w_xgb_bin = float(bmeta.get("prithvi_ens_w_xgb_binary", 0.5))
        w_xgb_mc = float(bmeta.get("prithvi_ens_w_xgb_multiclass", 0.5))
        bin_thresh = float(bmeta.get("s1s2_bin_threshold", 0.5))
    else:
        y_mc = le.fit_transform(ts_df["crop_label"].to_numpy())
        w_xgb_bin = 0.5
        w_xgb_mc = 0.5
        bin_thresh = 0.5

    if "split" in ts_df.columns:
        tr_mask = (ts_df["split"] == "train_80pct").to_numpy()
        te_mask = (ts_df["split"] == "test_20pct").to_numpy()
    else:
        folds = ts_df["fold_id"].to_numpy(dtype=np.int64)
        tr_mask = folds != 0
        te_mask = folds == 0

    mandya_mask = (ts_df["district"] == "Mandya").to_numpy()
    n_classes = len(le.classes_)

    lgb_params = {
        "n_estimators": 280,
        "num_leaves": 36,
        "max_depth": 8,
        "learning_rate": 0.045,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "max_bin": 127,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    }
    spw = float((y_bin[tr_mask] == 0).sum() / max(1, (y_bin[tr_mask] == 1).sum()))
    xgb_bin_params = {
        "n_estimators": 280,
        "max_depth": 6,
        "learning_rate": 0.045,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "scale_pos_weight": spw,
        "objective": "binary:logistic",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    xgb_mc_params = {
        "n_estimators": 280,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "objective": "multi:softprob",
        "num_class": n_classes,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }

    lgb_b = lgb.LGBMClassifier(objective="binary", **lgb_params).fit(X[tr_mask], y_bin[tr_mask])
    xgb_b = xgb.XGBClassifier(**xgb_bin_params).fit(X[tr_mask], y_bin[tr_mask])
    sw_mc = compute_sample_weight("balanced", y_mc[tr_mask])
    lgb_m = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **lgb_params).fit(X[tr_mask], y_mc[tr_mask])
    xgb_m = xgb.XGBClassifier(**xgb_mc_params).fit(X[tr_mask], y_mc[tr_mask], sample_weight=sw_mc)

    class _SoftVoteWrapper:
        def __init__(self, m_xgb: Any, m_lgb: Any, w_xgb: float, is_binary: bool) -> None:
            self.m_xgb = m_xgb
            self.m_lgb = m_lgb
            self.w_xgb = w_xgb
            self.is_binary = is_binary

        def predict_proba(self, X_in: np.ndarray) -> np.ndarray:
            px = self.m_xgb.predict_proba(X_in)
            pl = self.m_lgb.predict_proba(X_in)
            return self.w_xgb * px + (1.0 - self.w_xgb) * pl

    ens_bin = _SoftVoteWrapper(xgb_b, lgb_b, w_xgb_bin, True)
    ens_mc = _SoftVoteWrapper(xgb_m, lgb_m, w_xgb_mc, False)

    te_bin_prob = ens_bin.predict_proba(X[te_mask])[:, 1]
    te_bin_pred = (te_bin_prob >= bin_thresh).astype(int)
    te_mc_pred = np.argmax(ens_mc.predict_proba(X[te_mask]), axis=1)
    m_te = te_mask & mandya_mask

    cv_stats = {
        "n_features": len(feat_names),
        "n_classes": n_classes,
        "bin_thresh": bin_thresh,
        "bin_oa": float(accuracy_score(y_bin[te_mask], te_bin_pred)),
        "bin_f1": float(f1_score(y_bin[te_mask], te_bin_pred, zero_division=0)),
        "bin_roc_auc": float(roc_auc_score(y_bin[te_mask], te_bin_prob)),
        "bin_pr_auc": float(average_precision_score(y_bin[te_mask], te_bin_prob)),
        "mandya_bin_f1": float(f1_score(y_bin[m_te], te_bin_pred[mandya_mask[te_mask]], zero_division=0)),
        "mandya_bin_roc_auc": float(roc_auc_score(y_bin[m_te], te_bin_prob[mandya_mask[te_mask]])),
        "mc_oa": float(accuracy_score(y_mc[te_mask], te_mc_pred)),
        "mc_macro_f1": float(f1_score(y_mc[te_mask], te_mc_pred, average="macro", zero_division=0)),
        "mandya_mc_oa": float(accuracy_score(y_mc[m_te], te_mc_pred[mandya_mask[te_mask]])),
    }
    print(
        f"80%-Trained S1+S2 LGB+XGB ({time.perf_counter() - t0:.1f}s) | "
        f"Locked 20% ROC-AUC={cv_stats['bin_roc_auc']:.3f}, Mandya F1={cv_stats['mandya_bin_f1']:.3f} | "
        f"MC OA={cv_stats['mc_oa']:.3f}, Mandya OA={cv_stats['mandya_mc_oa']:.3f}",
        flush=True,
    )
    return ens_bin, ens_mc, le, cv_stats


def _majority_filter_3x3(arr_u8: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Apply 3x3 modal filter over valid foreground pixels while preserving NODATA_U8."""

    def _mode_valid(window: np.ndarray) -> float:
        center = window[4]
        if center == NODATA_U8:
            return float(NODATA_U8)
        vals = window[window != NODATA_U8].astype(np.int64)
        if len(vals) == 0:
            return float(NODATA_U8)
        counts = np.bincount(vals)
        return float(np.argmax(counts))

    filtered = generic_filter(arr_u8.astype(np.float64), _mode_valid, size=3, mode="nearest").astype(np.uint8)
    filtered[~valid_mask] = NODATA_U8
    return filtered


def _write_geotiff(path: Path, arr: np.ndarray, transform: rasterio.Affine) -> None:
    """Save single-band uint8 GeoTIFF in EPSG:32643 with LZW compression."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=rasterio.uint8,
        crs=METRIC_CRS,
        transform=transform,
        nodata=NODATA_U8,
        compress="lzw",
    ) as dst:
        dst.write(arr, 1)


def _load_harvest_mandya_crops() -> dict[str, dict[str, str]]:
    """Parse Mandya sowing/harvest calendar entries from data/raw/Harvest details.xlsx."""
    xl = pd.read_excel(RAW_DIR / "Harvest details.xlsx", header=None)
    calendar: dict[str, dict[str, str]] = {}
    current_season = "Kharif"
    current_district = ""
    for _, row in xl.iterrows():
        c1 = str(row[1]).strip() if pd.notna(row[1]) else ""
        c2 = str(row[2]).strip() if pd.notna(row[2]) else ""
        c3 = str(row[3]).strip() if pd.notna(row[3]) else ""
        c4 = str(row[4]).strip() if pd.notna(row[4]) else ""
        c5 = str(row[5]).strip() if pd.notna(row[5]) else ""
        if c1 in {"Kharif", "Summer"}:
            current_season = c1
            continue
        if c2 and c2 != "District":
            current_district = c2
        if current_district == "Mandya" and c3 and c3 != "Crop Name":
            calendar.setdefault(c3, {})[current_season] = f"{c4} -> {c5}"
    return calendar


def _build_taluk_and_command_grids(
    shape: tuple[int, int],
    transform: rasterio.Affine,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each Mandya agricultural pixel to its Taluk (via GT centroids) & Command Area."""
    h, w = shape
    rows, cols = np.where(valid_mask)
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    pts_xy = np.column_stack([np.asarray(xs), np.asarray(ys)])

    # Taluk assignment via nearest Mandya reference polygon with kgistalukn
    ref_frames = []
    for rel in ["GT_Summer 2026/Mandya_GT26.shp", "Grount Truth/Summer/Mandya.shp", "Mandya_Hobli_sugracane.shp"]:
        p = RAW_DIR / rel
        if p.exists():
            g = gpd.read_file(p).to_crs(METRIC_CRS)
            g = g[g["kgistalukn"].notna()].copy()
            cent = g.geometry.centroid
            ref_frames.append(
                pd.DataFrame(
                    {
                        "taluk": g["kgistalukn"].astype(str).str.strip().str.upper().replace(TALUK_NORM_MAP),
                        "x": cent.x.to_numpy(),
                        "y": cent.y.to_numpy(),
                    }
                )
            )
    ref_df = pd.concat(ref_frames, ignore_index=True)
    tree = cKDTree(ref_df[["x", "y"]].to_numpy())
    _, idxs = tree.query(pts_xy, k=1)
    taluk_grid = np.full(shape, "", dtype=object)
    taluk_grid[rows, cols] = ref_df.loc[idxs, "taluk"].to_numpy()

    # Command Area polygon rasterization
    ca = gpd.read_file(RAW_DIR / "Command Area" / "Command Area.shp").to_crs(METRIC_CRS)
    ca_names = sorted(ca["Command_Ar"].dropna().unique().tolist())
    shapes_ca = [(geom, ca_names.index(name) + 1) for geom, name in zip(ca.geometry, ca["Command_Ar"]) if pd.notna(name)]
    ca_idx_grid = rio_features.rasterize(
        shapes_ca, out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True
    )
    cmd_grid = np.full(shape, "Outside Command Area", dtype=object)
    for idx_c, cname in enumerate(ca_names, start=1):
        cmd_grid[ca_idx_grid == idx_c] = cname

    return taluk_grid, cmd_grid


def compute_mandya_area_stats(
    bin_map: np.ndarray,
    mc_map: np.ndarray,
    valid_mask: np.ndarray,
    taluk_grid: np.ndarray,
    cmd_grid: np.ndarray,
    le: LabelEncoder,
) -> pd.DataFrame:
    """Compute hectares & share (%) by Crop, Taluk, and Command Area with Harvest details check."""
    harvest_cal = _load_harvest_mandya_crops()
    total_ag_px = int(valid_mask.sum())
    total_ag_ha = total_ag_px * PIXEL_AREA_HA
    records: list[dict[str, Any]] = []

    # 1. Binary Sugarcane summary
    sc_px = int((bin_map == 1).sum())
    non_sc_px = int((bin_map == 0).sum())
    for label, px in [("Sugarcane (Binary)", sc_px), ("Non-Sugarcane Ag (Binary)", non_sc_px)]:
        records.append(
            {
                "section": "binary_summary",
                "region": "Mandya",
                "category": label,
                "pixel_count": px,
                "area_ha": round(px * PIXEL_AREA_HA, 2),
                "share_pct": round(100.0 * px / total_ag_px, 2),
                "harvest_calendar_mandya": str(harvest_cal.get("Sugarcane", "")) if "Sugarcane (" in label else "",
            }
        )

    # 2. Multi-class crop breakdown
    for cls_idx, cname in enumerate(le.classes_):
        px = int((mc_map == cls_idx).sum())
        if px == 0:
            continue
        records.append(
            {
                "section": "multicrop_overall",
                "region": "Mandya",
                "category": cname,
                "pixel_count": px,
                "area_ha": round(px * PIXEL_AREA_HA, 2),
                "share_pct": round(100.0 * px / total_ag_px, 2),
                "harvest_calendar_mandya": str(harvest_cal.get(cname, "")),
            }
        )

    # 3. Taluk-wise Sugarcane breakdown
    taluks = sorted([t for t in np.unique(taluk_grid[valid_mask]) if t])
    for taluk in taluks:
        t_mask = valid_mask & (taluk_grid == taluk)
        t_ag_px = int(t_mask.sum())
        t_sc_px = int((t_mask & (bin_map == 1)).sum())
        records.append(
            {
                "section": "taluk_sugarcane",
                "region": taluk.title(),
                "category": "Sugarcane",
                "pixel_count": t_sc_px,
                "area_ha": round(t_sc_px * PIXEL_AREA_HA, 2),
                "share_pct": round(100.0 * t_sc_px / max(1, t_ag_px), 2),
                "harvest_calendar_mandya": f"Total Ag Area = {t_ag_px * PIXEL_AREA_HA:,.0f} ha",
            }
        )

    # 4. Command Area-wise Sugarcane breakdown
    for cname in sorted(np.unique(cmd_grid[valid_mask])):
        c_mask = valid_mask & (cmd_grid == cname)
        c_ag_px = int(c_mask.sum())
        c_sc_px = int((c_mask & (bin_map == 1)).sum())
        records.append(
            {
                "section": "command_area_sugarcane",
                "region": cname,
                "category": "Sugarcane",
                "pixel_count": c_sc_px,
                "area_ha": round(c_sc_px * PIXEL_AREA_HA, 2),
                "share_pct": round(100.0 * c_sc_px / max(1, c_ag_px), 2),
                "harvest_calendar_mandya": f"Total Ag Area = {c_ag_px * PIXEL_AREA_HA:,.0f} ha",
            }
        )

    return pd.DataFrame(records)


def _add_cartographic_elements(
    ax: plt.Axes,
    bounds_utm: tuple[float, float, float, float],
    extent: tuple[float, float, float, float],
) -> None:
    """Add UTM coordinate grid, north arrow, and scale bar to a map axis."""
    minx, miny, maxx, maxy = bounds_utm
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.grid(True, color="#CBD5E1", linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_xlabel("UTM Zone 43N Easting (m)", fontsize=9.0)
    ax.set_ylabel("UTM Zone 43N Northing (m)", fontsize=9.0)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.tick_params(labelsize=8.0)

    # Scale bar (20 km) in bottom-left
    bar_len_m = 20_000.0
    x0 = extent[0] + 0.05 * (extent[1] - extent[0])
    y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + bar_len_m], [y0, y0], color="#111827", linewidth=3.2, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0 + bar_len_m / 2], [y0, y0], color="#FFFFFF", linewidth=1.4, solid_capstyle="butt", zorder=11)
    ax.text(x0 + bar_len_m / 2, y0 + 1800, "20 km", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#111827", zorder=11)

    # North arrow in top-right
    nx = extent[1] - 0.06 * (extent[1] - extent[0])
    ny = extent[3] - 0.10 * (extent[3] - extent[2])
    ax.annotate(
        "N",
        xy=(nx, ny + 5500),
        xytext=(nx, ny - 2500),
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
        arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#111827", "mutation_scale": 14},
        zorder=12,
    )


def render_binary_map(
    bin_map: np.ndarray,
    mandya_gdf: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    cv_stats: dict[str, float],
    area_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 300-DPI Mandya Binary Sugarcane publication map."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(10.5, 9.2))

    # RGBA array: Non-Ag transparent/light gray, 0=Non-Sugarcane Ag (#E2E8F0 -> muted sage #A7F3D0), 1=Sugarcane (#DC2626)
    rgba = np.ones((bin_map.shape[0], bin_map.shape[1], 4), dtype=np.float32)
    rgba[..., :3] = 0.97  # clean off-white inside bounding box
    rgba[bin_map == 0] = [0.65, 0.85, 0.68, 1.0]  # muted green for non-sugarcane cropland
    rgba[bin_map == 1] = [0.84, 0.15, 0.16, 1.0]  # crisp crimson for sugarcane

    ax.imshow(rgba, extent=extent, origin="upper", interpolation="nearest", zorder=2)
    mandya_gdf.boundary.plot(ax=ax, edgecolor="#111827", linewidth=1.6, zorder=5)
    _add_cartographic_elements(ax, mandya_gdf.total_bounds, extent)

    b_sub = area_df[area_df["section"] == "binary_summary"].set_index("category")
    sc_ha = b_sub.loc["Sugarcane (Binary)", "area_ha"]
    sc_pct = b_sub.loc["Sugarcane (Binary)", "share_pct"]
    ns_ha = b_sub.loc["Non-Sugarcane Ag (Binary)", "area_ha"]
    ns_pct = b_sub.loc["Non-Sugarcane Ag (Binary)", "share_pct"]

    patches = [
        mpatches.Patch(color="#D62629", label=f"Sugarcane ({sc_ha:,.0f} ha | {sc_pct:.1f}%)"),
        mpatches.Patch(color="#A6D9AD", label=f"Other Cropland ({ns_ha:,.0f} ha | {ns_pct:.1f}%)"),
        mpatches.Patch(facecolor="#F7F7F7", edgecolor="#CBD5E1", label="Non-Agricultural / Mask"),
    ]
    ax.legend(handles=patches, loc="upper left", fontsize=9.0, frameon=True, facecolor="white", edgecolor="#D1D5DB", title="Mandya Land-Cover Class", title_fontsize=9.5)

    # Accuracy inset
    inset_txt = (
        f"Model: 80%-Train LGB+XGB (250 m)\n"
        f"20% GT ROC-AUC: {cv_stats['bin_roc_auc']:.3f}\n"
        f"20% GT PR-AUC:  {cv_stats['bin_pr_auc']:.3f}\n"
        f"Mandya Sugarcane F1: {cv_stats['mandya_bin_f1']:.3f}\n"
        f"Mandya ROC-AUC: {cv_stats['mandya_bin_roc_auc']:.3f}"
    )
    ax.text(
        0.02,
        0.13,
        inset_txt,
        transform=ax.transAxes,
        fontsize=8.3,
        family="monospace",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#9CA3AF", "alpha": 0.95},
        zorder=15,
    )

    ax.set_title("Mandya District — Sugarcane Distribution Map (Jun 2025 – May 2026)", fontsize=13.0, fontweight="bold", pad=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_multicrop_map(
    mc_map: np.ndarray,
    mandya_gdf: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    cv_stats: dict[str, float],
    area_df: pd.DataFrame,
    le: LabelEncoder,
    out_path: Path,
) -> None:
    """Render 300-DPI Mandya Multi-Crop publication map."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(11.8, 9.2))

    rgba = np.ones((mc_map.shape[0], mc_map.shape[1], 4), dtype=np.float32)
    rgba[..., :3] = 0.97

    def _hex_to_rgba(hx: str) -> list[float]:
        hx = hx.lstrip("#")
        return [int(hx[i : i + 2], 16) / 255.0 for i in (0, 2, 4)] + [1.0]

    for cls_idx, cname in enumerate(le.classes_):
        mask = mc_map == cls_idx
        if mask.any():
            rgba[mask] = _hex_to_rgba(CROP_PALETTE.get(cname, "#6B7280"))

    ax.imshow(rgba, extent=extent, origin="upper", interpolation="nearest", zorder=2)
    mandya_gdf.boundary.plot(ax=ax, edgecolor="#111827", linewidth=1.6, zorder=5)
    _add_cartographic_elements(ax, mandya_gdf.total_bounds, extent)

    mc_sub = area_df[area_df["section"] == "multicrop_overall"].sort_values("area_ha", ascending=False)
    patches = []
    for _, rec in mc_sub.iterrows():
        if rec["share_pct"] < 0.25 and len(patches) >= 10:
            continue
        cname = rec["category"]
        patches.append(
            mpatches.Patch(
                color=CROP_PALETTE.get(cname, "#6B7280"),
                label=f"{cname} ({rec['area_ha']:,.0f} ha | {rec['share_pct']:.1f}%)",
            )
        )
    ax.legend(
        handles=patches,
        loc="center left",
        bbox_to_anchor=(1.02, 0.55),
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        title="Predicted Crop Class (Mandya)",
        title_fontsize=9.5,
    )

    n_cls = int(cv_stats.get("n_classes", 24))
    inset_txt = (
        f"Model: 80%-Train LGB+XGB ({n_cls}-Class)\n"
        f"Locked 20% GT OA: {cv_stats['mc_oa']:.3f}\n"
        f"Locked 20% Macro-F1: {cv_stats['mc_macro_f1']:.3f}\n"
        f"Mandya Holdout OA: {cv_stats['mandya_mc_oa']:.3f}\n"
        f"Post-proc: 3×3 Majority Filter"
    )
    ax.text(
        1.02,
        0.06,
        inset_txt,
        transform=ax.transAxes,
        fontsize=8.3,
        family="monospace",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#9CA3AF"},
    )

    ax.set_title("Mandya District — Multi-Crop Classification Map (Jun 2025 – May 2026, 250 m)", fontsize=13.0, fontweight="bold", pad=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_points_overlay_maps(
    bin_map: np.ndarray,
    mc_map: np.ndarray,
    mandya_gdf: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    area_df: pd.DataFrame,
    le: LabelEncoder,
    pts_path: Path,
    bin_points_out: Path,
    mc_points_out: Path,
) -> None:
    """Render 300-DPI Binary and Multi-Crop Mandya maps with all 3,971 classified GT points overlaid."""
    if not pts_path.exists():
        print(f"Skipping point-overlaid maps (missing {pts_path})", flush=True)
        return

    pts_df = pd.read_parquet(pts_path)
    pts_utm = gpd.GeoDataFrame(
        pts_df,
        geometry=gpd.points_from_xy(pts_df["lon"], pts_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS)
    pts_df["utm_x"] = pts_utm.geometry.x.to_numpy()
    pts_df["utm_y"] = pts_utm.geometry.y.to_numpy()

    from sklearn.metrics import accuracy_score, f1_score

    te_mask = pts_df["split"] == "test_20pct"
    n_te = int(te_mask.sum())
    te_oa = accuracy_score(pts_df.loc[te_mask, "true_crop"], pts_df.loc[te_mask, "predicted_crop"]) if n_te else 0.0
    te_sc_f1 = f1_score(pts_df.loc[te_mask, "is_sugarcane_true"], pts_df.loc[te_mask, "is_sugarcane_pred"], zero_division=0) if n_te else 0.0
    sc_tot = int((pts_df["is_sugarcane_pred"] == 1).sum())
    ns_tot = len(pts_df) - sc_tot

    def _hex_to_rgba(hx: str, alpha: float = 1.0) -> list[float]:
        hx = hx.lstrip("#")
        return [int(hx[i : i + 2], 16) / 255.0 for i in (0, 2, 4)] + [alpha]

    # ------------------------------------------------------------------
    # 1. Binary Sugarcane Raster + All Mandya Classified Points
    # ------------------------------------------------------------------
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(10.8, 9.2))
    rgba_b = np.ones((bin_map.shape[0], bin_map.shape[1], 4), dtype=np.float32)
    rgba_b[..., :3] = 0.97
    rgba_b[bin_map == 0] = [0.80, 0.93, 0.85, 0.70]  # soft sage cropland raster
    rgba_b[bin_map == 1] = [0.99, 0.76, 0.76, 0.80]  # soft coral sugarcane raster
    ax.imshow(rgba_b, extent=extent, origin="upper", interpolation="nearest", zorder=2)

    ns_pts = pts_df[pts_df["is_sugarcane_pred"] == 0]
    sc_tr = pts_df[(pts_df["is_sugarcane_pred"] == 1) & (pts_df["split"] != "test_20pct")]
    sc_te = pts_df[(pts_df["is_sugarcane_pred"] == 1) & (pts_df["split"] == "test_20pct")]
    ns_te = pts_df[(pts_df["is_sugarcane_pred"] == 0) & (pts_df["split"] == "test_20pct")]

    ax.scatter(ns_pts["utm_x"], ns_pts["utm_y"], s=8, c="#6366F1", alpha=0.55, edgecolors="none", zorder=4)
    ax.scatter(ns_te["utm_x"], ns_te["utm_y"], s=14, c="#4338CA", alpha=0.80, edgecolors="#FBBF24", linewidths=0.45, zorder=5)
    ax.scatter(sc_tr["utm_x"], sc_tr["utm_y"], s=16, c="#059669", alpha=0.88, edgecolors="#FFFFFF", linewidths=0.35, zorder=6)
    ax.scatter(sc_te["utm_x"], sc_te["utm_y"], s=24, c="#10B981", marker="D", alpha=0.95, edgecolors="#0F172A", linewidths=0.55, zorder=7)

    mandya_gdf.boundary.plot(ax=ax, edgecolor="#111827", linewidth=1.7, zorder=8)
    _add_cartographic_elements(ax, mandya_gdf.total_bounds, extent)

    b_sub = area_df[area_df["section"] == "binary_summary"].set_index("category")
    sc_ha = b_sub.loc["Sugarcane (Binary)", "area_ha"]
    sc_pct = b_sub.loc["Sugarcane (Binary)", "share_pct"]
    ns_ha = b_sub.loc["Non-Sugarcane Ag (Binary)", "area_ha"]
    ns_pct = b_sub.loc["Non-Sugarcane Ag (Binary)", "share_pct"]

    from matplotlib.lines import Line2D
    handles_b = [
        mpatches.Patch(color="#FCA5A5", label=f"Raster: Sugarcane ({sc_ha:,.0f} ha | {sc_pct:.1f}%)"),
        mpatches.Patch(color="#BBF7D0", label=f"Raster: Other Ag ({ns_ha:,.0f} ha | {ns_pct:.1f}%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#059669", markersize=7, label=f"Points: Sugarcane Train (n={len(sc_tr):,})"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#10B981", markeredgecolor="#0F172A", markersize=6.5, label=f"Points: Sugarcane 20% Holdout (n={len(sc_te):,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#6366F1", markersize=6.5, label=f"Points: Non-Sugarcane All (n={ns_tot:,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4338CA", markeredgecolor="#FBBF24", markersize=6.5, label=f"Points: Non-Sugarcane 20% Holdout (n={len(ns_te):,})"),
    ]
    ax.legend(handles=handles_b, loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB", title="Mandya Binary Raster + GT Points", title_fontsize=9.0)

    inset_b = (
        f"Points Plotted: {len(pts_df):,} (Prithvi+S1+S2)\n"
        f"Sugarcane Points: {sc_tot:,} ({100*sc_tot/len(pts_df):.1f}%)\n"
        f"Mandya 20% Holdout (n={n_te})\n"
        f"  Sugarcane F1: {te_sc_f1:.3f}\n"
        f"  24-Class OA:  {te_oa:.3f}"
    )
    ax.text(0.02, 0.13, inset_b, transform=ax.transAxes, fontsize=8.2, family="monospace", va="bottom", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#9CA3AF", "alpha": 0.95}, zorder=15)
    ax.set_title("Mandya District — Sugarcane Distribution & All Classified Points (250 m + Field Polygons)", fontsize=12.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(bin_points_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. All-Crop (Multi-Class) Raster + All Mandya Classified Points
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 9.2))
    rgba_m = np.ones((mc_map.shape[0], mc_map.shape[1], 4), dtype=np.float32)
    rgba_m[..., :3] = 0.97
    for cls_idx, cname in enumerate(le.classes_):
        mask = mc_map == cls_idx
        if mask.any():
            rgba_m[mask] = _hex_to_rgba(CROP_PALETTE.get(cname, "#6B7280"), alpha=0.52)
    ax.imshow(rgba_m, extent=extent, origin="upper", interpolation="nearest", zorder=2)

    pt_counts = pts_df["predicted_crop"].value_counts()
    for cname in pt_counts.index.tolist():
        c_sub = pts_df[pts_df["predicted_crop"] == cname]
        col = CROP_PALETTE.get(cname, "#6B7280")
        sz = 16 if cname == "Sugarcane" else 11
        zord = 7 if cname == "Sugarcane" else 5
        ax.scatter(c_sub["utm_x"], c_sub["utm_y"], s=sz, c=col, alpha=0.88, edgecolors="#0F172A", linewidths=0.25, zorder=zord)

    mandya_gdf.boundary.plot(ax=ax, edgecolor="#111827", linewidth=1.7, zorder=8)
    _add_cartographic_elements(ax, mandya_gdf.total_bounds, extent)

    mc_sub = area_df[area_df["section"] == "multicrop_overall"].set_index("category")
    legend_crops = sorted(set(pt_counts.index.tolist()) | set(mc_sub.index.tolist()), key=lambda c: float(mc_sub.loc[c, "area_ha"]) if c in mc_sub.index else 0.0, reverse=True)
    patches_m = []
    for cname in legend_crops:
        ha = float(mc_sub.loc[cname, "area_ha"]) if cname in mc_sub.index else 0.0
        sh = float(mc_sub.loc[cname, "share_pct"]) if cname in mc_sub.index else 0.0
        n_pt = int(pt_counts.get(cname, 0))
        if ha == 0.0 and n_pt == 0:
            continue
        patches_m.append(
            mpatches.Patch(
                color=CROP_PALETTE.get(cname, "#6B7280"),
                label=f"{cname}: {ha:,.0f} ha ({sh:.1f}%) | pts={n_pt:,}",
            )
        )
    ax.legend(handles=patches_m, loc="center left", bbox_to_anchor=(1.02, 0.56), fontsize=8.0, frameon=True, facecolor="white", edgecolor="#D1D5DB", title="Crop Class (Raster Area | Field Pts)", title_fontsize=9.0)

    inset_m = (
        f"Mandya Classified Points: {len(pts_df):,}\n"
        f"Holdout 20% GT (n={n_te})\n"
        f"  24-Class OA:  {te_oa:.3f}\n"
        f"  Sugarcane F1: {te_sc_f1:.3f}\n"
        f"Base: 250m S1+S2 Raster"
    )
    ax.text(1.02, 0.04, inset_m, transform=ax.transAxes, fontsize=8.2, family="monospace", va="bottom", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#9CA3AF"}, zorder=15)
    ax.set_title("Mandya District — All-Crop Classification & Field Points Map (Jun 2025 – May 2026)", fontsize=12.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(mc_points_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved point-overlaid maps: {bin_points_out.name}, {mc_points_out.name}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate Mandya classification GeoTIFFs, area stats & 300-DPI maps.")
    parser.add_argument("--from-existing-tifs", action="store_true", help="Reuse existing mandya_*.tif rasters to render point maps cleanly without re-fetching GEE.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Mandya boundary & Agriculture Crop Mask
    dist_gdf = gpd.read_file(RAW_DIR / "District Boundary" / "District.shp").to_crs(METRIC_CRS)
    mandya_gdf = dist_gdf[dist_gdf["KGISDist_1"] == "Mandya"].copy()
    mandya_wgs = mandya_gdf.to_crs("EPSG:4326").geometry.iloc[0]
    mandya_utm = mandya_gdf.geometry.iloc[0]

    bin_tif = MAPS_DIR / "mandya_sugarcane_binary.tif"
    mc_tif = MAPS_DIR / "mandya_multicrop.tif"
    area_csv = METRICS_DIR / "mandya_area_stats.csv"

    if args.from_existing_tifs and bin_tif.exists() and mc_tif.exists() and area_csv.exists():
        import json

        with rasterio.open(bin_tif) as src_b:
            bin_filtered = src_b.read(1)
            b_bounds = src_b.bounds
            extent = (b_bounds.left, b_bounds.right, b_bounds.bottom, b_bounds.top)
        with rasterio.open(mc_tif) as src_m:
            mc_filtered = src_m.read(1)
        area_df = pd.read_csv(area_csv)
        le = LabelEncoder()
        bmeta = json.loads((PROJECT_ROOT / "outputs" / "models" / "live_bundle" / "label_encoder.json").read_text(encoding="utf-8"))
        le.classes_ = np.array(bmeta["classes"])
        render_points_overlay_maps(
            bin_filtered,
            mc_filtered,
            mandya_gdf,
            extent,
            area_df,
            le,
            METRICS_DIR / "mandya_points_predictions.parquet",
            MAPS_DIR / "mandya_binary_points_map.png",
            MAPS_DIR / "mandya_multicrop_points_map.png",
        )
        return

    crop_mask_gdf = gpd.read_file(RAW_DIR / "Agriculture Crop Mask" / "Mandya.shp").to_crs(METRIC_CRS)
    print(f"Loaded Mandya boundary + Crop Mask ({len(crop_mask_gdf)} polygons)", flush=True)

    # 2. Fetch 250m wall-to-wall 20-band GEE composite
    cube, band_names, transform, shape, bounds_utm = fetch_mandya_250m_raster(mandya_utm, mandya_wgs)
    h, w = shape
    extent = (bounds_utm[0], bounds_utm[2], bounds_utm[1], bounds_utm[3])

    # 3. Rasterize District & Crop Mask
    dist_mask = rio_features.rasterize(
        [(mandya_utm, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True
    ) == 1
    ag_mask = rio_features.rasterize(
        [(g, 1) for g in crop_mask_gdf.geometry], out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True
    ) == 1
    valid_mask = dist_mask & ag_mask
    print(f"Valid agricultural pixels in Mandya: {int(valid_mask.sum())} ({int(valid_mask.sum()) * PIXEL_AREA_HA:,.0f} ha)", flush=True)

    # 4. Train 80%-strict S1+S2 LGB+XGB ensemble on v2 GT (12,983 train / 3,245 test_20pct)
    v2_ts_path = PROCESSED_DIR / "gt_timeseries_v2.parquet"
    ts_path = v2_ts_path if v2_ts_path.exists() else PROCESSED_DIR / "gt_timeseries.parquet"
    ts_df = pd.read_parquet(ts_path).sort_values("sample_id").reset_index(drop=True)
    clf_bin, clf_mc, le, cv_stats = train_fast_aligned_s1s2_models(ts_df, band_names)

    # 5. Vectorized inference over valid agricultural pixels + 3x3 majority filter
    valid_q = cube[valid_mask]  # (N_px, 20)
    X_px, _ = _expand_quarterly_to_45_features(valid_q, band_names)

    bin_thresh = float(cv_stats.get("bin_thresh", 0.5))
    pred_bin_px = (clf_bin.predict_proba(X_px)[:, 1] >= bin_thresh).astype(np.uint8)
    pred_mc_px = np.argmax(clf_mc.predict_proba(X_px), axis=1).astype(np.uint8)

    bin_raw = np.full(shape, NODATA_U8, dtype=np.uint8)
    mc_raw = np.full(shape, NODATA_U8, dtype=np.uint8)
    bin_raw[valid_mask] = pred_bin_px
    mc_raw[valid_mask] = pred_mc_px

    bin_filtered = _majority_filter_3x3(bin_raw, valid_mask)
    mc_filtered = _majority_filter_3x3(mc_raw, valid_mask)

    bin_tif = MAPS_DIR / "mandya_sugarcane_binary.tif"
    mc_tif = MAPS_DIR / "mandya_multicrop.tif"
    _write_geotiff(bin_tif, bin_filtered, transform)
    _write_geotiff(mc_tif, mc_filtered, transform)
    print(f"Saved GeoTIFFs: {bin_tif.name}, {mc_tif.name}", flush=True)

    # 6. Area statistics (Crop, Taluk, Command Area) + Harvest details cross-check
    taluk_grid, cmd_grid = _build_taluk_and_command_grids(shape, transform, valid_mask)
    area_df = compute_mandya_area_stats(bin_filtered, mc_filtered, valid_mask, taluk_grid, cmd_grid, le)
    area_csv = METRICS_DIR / "mandya_area_stats.csv"
    area_df.to_csv(area_csv, index=False)
    print(f"Saved area stats ({len(area_df)} rows): {area_csv}", flush=True)

    # 7. Render 300-DPI publication maps (raster + raster+points)
    bin_png = MAPS_DIR / "mandya_binary_map.png"
    mc_png = MAPS_DIR / "mandya_multicrop_map.png"
    render_binary_map(bin_filtered, mandya_gdf, extent, cv_stats, area_df, bin_png)
    render_multicrop_map(mc_filtered, mandya_gdf, extent, cv_stats, area_df, le, mc_png)
    render_points_overlay_maps(
        bin_filtered,
        mc_filtered,
        mandya_gdf,
        extent,
        area_df,
        le,
        METRICS_DIR / "mandya_points_predictions.parquet",
        MAPS_DIR / "mandya_binary_points_map.png",
        MAPS_DIR / "mandya_multicrop_points_map.png",
    )
    print(f"Saved 300-DPI maps: {bin_png.name}, {mc_png.name} (total {time.perf_counter() - t_start:.1f}s)", flush=True)
    print("\n=== MANDYA AREA STATS ===")
    print(area_df.to_string(index=False))


if __name__ == "__main__":
    main()
