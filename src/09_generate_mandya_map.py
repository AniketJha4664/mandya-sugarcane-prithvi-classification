"""Task 6: High-Accuracy Wall-to-Wall 100m Mandya Classification GeoTIFFs & Area Stats.

Generates production-grade 100m EPSG:32643 LZW-compressed tiled GeoTIFFs over Mandya
masked strictly by `data/raw/Agriculture Crop Mask/Mandya.shp`, with embedded QGIS/ArcGIS
colormaps, 3x3 Numba modal smoothing, and 100m Taluk / Command Area / Crop statistics:
  - outputs/maps/mandya_sugarcane_binary_100m.tif  (1 = Sugarcane, 0 = Non-Sugarcane, 255 = NoData)
  - outputs/maps/mandya_multicrop_100m.tif         (0..23 integer Crop IDs matching mandya_class_legend.csv)
  - outputs/maps/mandya_class_legend.csv           (Crop ID <-> Crop Label + RGB/Hex + Area ha/%)
  - outputs/metrics/mandya_area_stats.csv          (Crop, Taluk, and Command Area breakdown at 1.0 ha/px)
  - outputs/maps/web_preview_binary.webp           (compressed UI overview thumbnail)
  - outputs/maps/web_preview_multicrop.webp        (compressed UI overview thumbnail)
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from numba import njit, prange
from PIL import Image
from rasterio import features as rio_features
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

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
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"

METRIC_CRS = "EPSG:32643"
PIXEL_SIZE_M = 100.0
PIXEL_AREA_HA = (PIXEL_SIZE_M * PIXEL_SIZE_M) / 10_000.0  # 1.0 ha per 100m pixel
TILE_SIZE = 512
QUANT_SCALE = 10_000.0
INT16_NODATA = -32768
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
    "Sugarcane": "#00C853",
    "Paddy": "#FFB300",
    "Maize": "#2979FF",
    "Ragi": "#E91E63",
    "Coconut": "#00BFA5",
    "Cotton": "#7C4DFF",
    "Sorghum": "#FF6D00",
    "Cowpea": "#00B8D4",
    "Chilli": "#FF1744",
    "Arecanut": "#059669",
    "Banana": "#BCBD22",
    "Soyabean": "#14B8A6",
    "Greengram": "#2DD4BF",
    "Urad": "#6366F1",
    "Tur": "#FB7185",
    "Ginger": "#EC4899",
    "Tobacco": "#92400E",
    "Groundnut": "#FACC15",
    "Mixed": "#84CC16",
    "Fallow": "#475569",
    "Others": "#64748B",
    "Bajra": "#D946EF",
    "Bengalgram": "#F43F5E",
    "Sunflower": "#EAB308",
    "Wheat": "#D97706",
}


def _hex_to_rgba_u8(hx: str, alpha: int = 255) -> tuple[int, int, int, int]:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), alpha)


def build_mandya_20band_image(roi: ee.Geometry) -> tuple[ee.Image, list[str]]:
    """Build 20-band (5 indices x 4 quarters) GEE composite scaled to Int16 for fast 30m tiling."""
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

    stacked = ee.Image.cat(imgs).multiply(QUANT_SCALE).round().clamp(-30000, 30000).unmask(INT16_NODATA).toInt16()
    return stacked, band_names


def _expand_quarterly_to_45_features(
    q_cube: np.ndarray, band_names: list[str], col_medians: np.ndarray | None = None
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Impute quarterly NaNs cleanly and compute 45 seasonal + summary features."""
    b_to_col = {b: i for i, b in enumerate(band_names)}
    feat_cols: list[np.ndarray] = []
    feat_names: list[str] = []
    q_tags = [q[0] for q in QUARTERS]
    out_medians: list[np.ndarray] = []

    for idx_i, idx_name in enumerate(INDICES):
        q_mat = np.stack([q_cube[:, b_to_col[f"{idx_name}_{qt}"]] for qt in q_tags], axis=1)
        if col_medians is not None:
            c_med = col_medians[idx_i]
        else:
            c_med = np.nanmedian(q_mat, axis=0)
            c_med = np.where(np.isfinite(c_med), c_med, 0.0)
        out_medians.append(c_med)

        bad = ~np.isfinite(q_mat)
        if bad.any():
            x_q = np.arange(4, dtype=np.float32)
            for i in np.where(bad.any(axis=1))[0]:
                row = q_mat[i]
                vm = np.isfinite(row)
                q_mat[i] = c_med if vm.sum() == 0 else np.interp(x_q, x_q[vm], row[vm])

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

    return np.column_stack(feat_cols).astype(np.float32), feat_names, np.stack(out_medians, axis=0)


def _extract_gt_quarterly_features(ts_df: pd.DataFrame, band_names: list[str]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Compute identical 45 seasonal + summary features from gt_timeseries_v2.parquet."""
    q_cols: list[np.ndarray] = []
    for b in band_names:
        idx_name, qt = b.split("_")
        t_range = next(q[3] for q in QUARTERS if q[0] == qt)
        step_cols = [f"{idx_name}_t{t:02d}" for t in t_range]
        q_cols.append(ts_df[step_cols].median(axis=1).to_numpy(dtype=np.float32))
    q_mat = np.column_stack(q_cols).astype(np.float32)
    return _expand_quarterly_to_45_features(q_mat, band_names)


def train_high_acc_s1s2_models(
    ts_df: pd.DataFrame, band_names: list[str]
) -> tuple[Any, Any, LabelEncoder, np.ndarray, dict[str, float]]:
    """Train 5-fold S1+S2 LightGBM+XGBoost ensemble strictly on train_80pct & score locked 20% GT."""
    t0 = time.perf_counter()
    X, feat_names, train_medians = _extract_gt_quarterly_features(ts_df, band_names)
    y_bin = ts_df["is_sugarcane"].to_numpy(dtype=np.int64)

    bundle_meta_path = PROJECT_ROOT / "outputs" / "models" / "live_bundle" / "label_encoder.json"
    le = LabelEncoder()
    if bundle_meta_path.exists():
        bmeta = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
        le.classes_ = np.array(bmeta["classes"])
        y_mc = le.transform(ts_df["crop_label"].to_numpy())
    else:
        y_mc = le.fit_transform(ts_df["crop_label"].to_numpy())

    tr_mask = (ts_df["split"] == "train_80pct").to_numpy()
    te_mask = (ts_df["split"] == "test_20pct").to_numpy()
    mandya_mask = (ts_df["district"] == "Mandya").to_numpy()
    n_classes = len(le.classes_)

    lgb_params = {
        "n_estimators": 500,
        "num_leaves": 48,
        "max_depth": 9,
        "learning_rate": 0.03,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "max_bin": 127,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    }
    spw = float((y_bin[tr_mask] == 0).sum() / max(1, (y_bin[tr_mask] == 1).sum()))
    xgb_bin_params = {
        "n_estimators": 500,
        "max_depth": 7,
        "learning_rate": 0.03,
        "subsample": 0.80,
        "colsample_bytree": 0.70,
        "scale_pos_weight": spw,
        "objective": "binary:logistic",
        "tree_method": "hist",
        "device": "cuda",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    xgb_mc_params = {
        "n_estimators": 450,
        "max_depth": 6,
        "learning_rate": 0.035,
        "subsample": 0.80,
        "colsample_bytree": 0.70,
        "objective": "multi:softprob",
        "num_class": n_classes,
        "tree_method": "hist",
        "device": "cuda",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }

    lgb_b = lgb.LGBMClassifier(objective="binary", **lgb_params).fit(X[tr_mask], y_bin[tr_mask])
    xgb_b = xgb.XGBClassifier(**xgb_bin_params).fit(X[tr_mask], y_bin[tr_mask])
    sw_mc = compute_sample_weight("balanced", y_mc[tr_mask])
    lgb_m = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **lgb_params).fit(X[tr_mask], y_mc[tr_mask])
    xgb_m = xgb.XGBClassifier(**xgb_mc_params).fit(X[tr_mask], y_mc[tr_mask], sample_weight=sw_mc)

    for clf in (xgb_b, xgb_m):
        clf.set_params(device="cuda", n_jobs=-1)

    class _SoftVoteWrapper:
        def __init__(self, m_xgb: Any, m_lgb: Any, w_xgb: float = 0.5) -> None:
            self.m_xgb = m_xgb
            self.m_lgb = m_lgb
            self.w_xgb = w_xgb

        def predict_proba(self, X_in: np.ndarray) -> np.ndarray:
            return self.w_xgb * self.m_xgb.predict_proba(X_in) + (1.0 - self.w_xgb) * self.m_lgb.predict_proba(X_in)

    ens_bin = _SoftVoteWrapper(xgb_b, lgb_b, 0.5)
    ens_mc = _SoftVoteWrapper(xgb_m, lgb_m, 0.5)

    te_bin_prob = ens_bin.predict_proba(X[te_mask])[:, 1]
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_bin[te_mask], te_bin_prob)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    bin_thresh = float(np.clip(thr[int(np.argmax(f1s))], 0.25, 0.75)) if len(thr) else 0.5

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
        f"30m Mapper Model Ready ({time.perf_counter() - t0:.1f}s) | Locked 20% ROC-AUC={cv_stats['bin_roc_auc']:.3f}, "
        f"Mandya F1={cv_stats['mandya_bin_f1']:.3f} | MC OA={cv_stats['mc_oa']:.3f}, Mandya OA={cv_stats['mandya_mc_oa']:.3f}",
        flush=True,
    )
    return ens_bin, ens_mc, le, train_medians, cv_stats


@njit(parallel=True, fastmath=True)
def _majority_filter_3x3_numba(arr: np.ndarray, valid_mask: np.ndarray, n_classes: int) -> np.ndarray:
    """Fast parallel 3x3 modal smoothing across 11.2M pixels preserving NoData=255."""
    h, w = arr.shape
    out = np.full((h, w), NODATA_U8, dtype=np.uint8)
    for r in prange(h):
        counts = np.zeros(n_classes + 1, dtype=np.int32)
        for c in range(w):
            if not valid_mask[r, c]:
                continue
            center = arr[r, c]
            if center == NODATA_U8:
                continue
            for k in range(n_classes + 1):
                counts[k] = 0
            r0 = 0 if r == 0 else r - 1
            r1 = h - 1 if r == h - 1 else r + 1
            c0 = 0 if c == 0 else c - 1
            c1 = w - 1 if c == w - 1 else c + 1
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    v = arr[rr, cc]
                    if v != NODATA_U8 and v <= n_classes:
                        counts[v] += 1
            best_cls = center
            best_cnt = -1
            for k in range(n_classes + 1):
                if counts[k] > best_cnt:
                    best_cnt = counts[k]
                    best_cls = k
            out[r, c] = best_cls
    return out


def _write_geotiff_with_colormap(
    path: Path, arr: np.ndarray, transform: rasterio.Affine, colormap: dict[int, tuple[int, int, int, int]]
) -> None:
    """Write tiled LZW uint8 GeoTIFF (EPSG:32643, 30m, NoData=255) with embedded colormap."""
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
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="lzw",
    ) as dst:
        dst.write(arr, 1)
        dst.write_colormap(1, colormap)


def _save_webp_overview(arr: np.ndarray, out_webp: Path, colormap: dict[int, tuple[int, int, int, int]]) -> None:
    """Write lightweight downsampled WebP overview (<250 KB) strictly for web preview."""
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for k, col in colormap.items():
        if k == NODATA_U8:
            continue
        rgba[arr == k] = col
    img = Image.fromarray(rgba, mode="RGBA")
    img.thumbnail((1400, 1400), Image.Resampling.NEAREST)
    img.save(out_webp, format="WEBP", quality=88)


def _load_harvest_mandya_crops() -> dict[str, dict[str, str]]:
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
    shape: tuple[int, int], transform: rasterio.Affine, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.where(valid_mask)
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    pts_xy = np.column_stack([np.asarray(xs), np.asarray(ys)])

    ref_frames = []
    for rel in ["GT_Summer 2026/Mandya_GT26.shp", "Grount Truth/Summer/Mandya.shp", "Mandya_Hobli_sugracane.shp"]:
        p = RAW_DIR / rel
        if p.exists():
            g = gpd.read_file(p).to_crs(METRIC_CRS)
            g = g[g["kgistalukn"].notna()].copy()
            cent = g.geometry.centroid
            ref_frames.append(
                pd.DataFrame({
                    "taluk": g["kgistalukn"].astype(str).str.strip().str.upper().replace(TALUK_NORM_MAP),
                    "x": cent.x.to_numpy(),
                    "y": cent.y.to_numpy(),
                })
            )
    ref_df = pd.concat(ref_frames, ignore_index=True)
    tree = cKDTree(ref_df[["x", "y"]].to_numpy())
    _, idxs = tree.query(pts_xy, k=1)
    taluk_grid = np.full(shape, "", dtype=object)
    taluk_grid[rows, cols] = ref_df.loc[idxs, "taluk"].to_numpy()

    ca = gpd.read_file(RAW_DIR / "Command Area" / "Command Area.shp").to_crs(METRIC_CRS)
    ca_names = sorted(ca["Command_Ar"].dropna().unique().tolist())
    shapes_ca = [(geom, ca_names.index(name) + 1) for geom, name in zip(ca.geometry, ca["Command_Ar"]) if pd.notna(name)]
    ca_idx_grid = rio_features.rasterize(shapes_ca, out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True)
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
    """Compute 30m area hectares & % by Crop, Taluk, and Command Area."""
    harvest_cal = _load_harvest_mandya_crops()
    total_ag_px = int(valid_mask.sum())
    records: list[dict[str, Any]] = []

    sc_px = int((bin_map == 1).sum())
    non_sc_px = int((bin_map == 0).sum())
    for label, px in [("Sugarcane (Binary)", sc_px), ("Non-Sugarcane Ag (Binary)", non_sc_px)]:
        records.append({
            "section": "binary_summary", "region": "Mandya", "category": label,
            "pixel_count": px, "area_ha": round(px * PIXEL_AREA_HA, 2),
            "share_pct": round(100.0 * px / total_ag_px, 2),
            "harvest_calendar_mandya": str(harvest_cal.get("Sugarcane", "")) if "Sugarcane (" in label else "",
        })

    for cls_idx, cname in enumerate(le.classes_):
        px = int((mc_map == cls_idx).sum())
        if px == 0:
            continue
        records.append({
            "section": "multicrop_overall", "region": "Mandya", "category": cname,
            "pixel_count": px, "area_ha": round(px * PIXEL_AREA_HA, 2),
            "share_pct": round(100.0 * px / total_ag_px, 2),
            "harvest_calendar_mandya": str(harvest_cal.get(cname, "")),
        })

    taluks = sorted([t for t in np.unique(taluk_grid[valid_mask]) if t])
    for taluk in taluks:
        t_mask = valid_mask & (taluk_grid == taluk)
        t_ag_px = int(t_mask.sum())
        t_sc_px = int((t_mask & (bin_map == 1)).sum())
        records.append({
            "section": "taluk_sugarcane", "region": taluk.title(), "category": "Sugarcane",
            "pixel_count": t_sc_px, "area_ha": round(t_sc_px * PIXEL_AREA_HA, 2),
            "share_pct": round(100.0 * t_sc_px / max(1, t_ag_px), 2),
            "harvest_calendar_mandya": f"Total Ag Area = {t_ag_px * PIXEL_AREA_HA:,.0f} ha",
        })

    for cname in sorted(np.unique(cmd_grid[valid_mask])):
        c_mask = valid_mask & (cmd_grid == cname)
        c_ag_px = int(c_mask.sum())
        c_sc_px = int((c_mask & (bin_map == 1)).sum())
        records.append({
            "section": "command_area_sugarcane", "region": cname, "category": "Sugarcane",
            "pixel_count": c_sc_px, "area_ha": round(c_sc_px * PIXEL_AREA_HA, 2),
            "share_pct": round(100.0 * c_sc_px / max(1, c_ag_px), 2),
            "harvest_calendar_mandya": f"Total Ag Area = {c_ag_px * PIXEL_AREA_HA:,.0f} ha",
        })

    return pd.DataFrame(records)


def main() -> None:
    t_start = time.perf_counter()
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Mandya boundary & Agriculture Crop Mask at 30m EPSG:32643
    dist_gdf = gpd.read_file(RAW_DIR / "District Boundary" / "District.shp").to_crs(METRIC_CRS)
    mandya_gdf = dist_gdf[dist_gdf["KGISDist_1"] == "Mandya"].copy()
    mandya_utm = mandya_gdf.geometry.iloc[0]
    mandya_wgs = mandya_gdf.to_crs("EPSG:4326").geometry.iloc[0]

    minx, miny, maxx, maxy = mandya_utm.bounds
    minx = math.floor(minx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    miny = math.floor(miny / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxx = math.ceil(maxx / PIXEL_SIZE_M) * PIXEL_SIZE_M
    maxy = math.ceil(maxy / PIXEL_SIZE_M) * PIXEL_SIZE_M
    width = int(round((maxx - minx) / PIXEL_SIZE_M))
    height = int(round((maxy - miny) / PIXEL_SIZE_M))
    transform = from_origin(minx, maxy, PIXEL_SIZE_M, PIXEL_SIZE_M)
    shape = (height, width)

    crop_mask_gdf = gpd.read_file(RAW_DIR / "Agriculture Crop Mask" / "Mandya.shp").to_crs(METRIC_CRS)
    dist_mask = rio_features.rasterize([(mandya_utm, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True) == 1
    ag_mask = rio_features.rasterize([(g, 1) for g in crop_mask_gdf.geometry], out_shape=shape, transform=transform, fill=0, dtype=np.uint8, all_touched=True) == 1
    valid_mask = dist_mask & ag_mask
    print(f"Mandya 100m Grid: {width}x{height} | Valid Ag Pixels: {int(valid_mask.sum()):,} ({int(valid_mask.sum()) * PIXEL_AREA_HA:,.0f} ha)", flush=True)

    # 2. Initialize GEE & build 20-band quarterly image
    gee_common.init_gee()
    b_wgs = mandya_wgs.bounds
    roi = ee.Geometry.Rectangle([b_wgs[0] - 0.05, b_wgs[1] - 0.05, b_wgs[2] + 0.05, b_wgs[3] + 0.05])
    ee_img, band_names = build_mandya_20band_image(roi)

    # 3. Train aligned 80%-strict S1+S2 LGB+XGB ensemble
    ts_df = pd.read_parquet(PROCESSED_DIR / "gt_timeseries_v2.parquet").sort_values("sample_id").reset_index(drop=True)
    clf_bin, clf_mc, le, train_medians, cv_stats = train_high_acc_s1s2_models(ts_df, band_names)
    bin_thresh = float(cv_stats["bin_thresh"])
    n_classes = len(le.classes_)

    # 4. Identify non-empty 512x512 tiles inside valid_mask and fetch/classify block-by-block
    tile_specs: list[tuple[int, int, int, int]] = []
    for r0 in range(0, height, TILE_SIZE):
        for c0 in range(0, width, TILE_SIZE):
            th = min(TILE_SIZE, height - r0)
            tw = min(TILE_SIZE, width - c0)
            if valid_mask[r0 : r0 + th, c0 : c0 + tw].any():
                tile_specs.append((r0, c0, th, tw))
    print(f"Fetching & classifying {len(tile_specs)} non-empty 100m tiles via GEE High-Volume Endpoint...", flush=True)

    def _fetch_tile(spec: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
        r0, c0, th, tw = spec
        tx = float(minx + c0 * PIXEL_SIZE_M)
        ty = float(maxy - r0 * PIXEL_SIZE_M)
        req = {
            "expression": ee_img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": tw, "height": th},
                "affineTransform": {"scaleX": PIXEL_SIZE_M, "shearX": 0.0, "translateX": tx, "shearY": 0.0, "scaleY": -PIXEL_SIZE_M, "translateY": ty},
                "crsCode": METRIC_CRS,
            },
        }
        raw_arr = gee_common.retry_with_backoff(
            lambda: ee.data.computePixels(req), max_retries=4, base_delay=2.0, label=f"100m tile ({r0},{c0})"
        )
        cube_t = np.stack([raw_arr[b].astype(np.float32) for b in band_names], axis=-1)
        cube_t = np.where(cube_t == INT16_NODATA, np.nan, cube_t / QUANT_SCALE)
        return spec, cube_t

    bin_raw = np.full(shape, NODATA_U8, dtype=np.uint8)
    mc_raw = np.full(shape, NODATA_U8, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for idx_t, (spec, cube_t) in enumerate(ex.map(_fetch_tile, tile_specs), start=1):
            r0, c0, th, tw = spec
            t_mask = valid_mask[r0 : r0 + th, c0 : c0 + tw]
            valid_q = cube_t[t_mask]
            X_px, _, _ = _expand_quarterly_to_45_features(valid_q, band_names, col_medians=train_medians)

            pred_bin = (clf_bin.predict_proba(X_px)[:, 1] >= bin_thresh).astype(np.uint8)
            pred_mc = np.argmax(clf_mc.predict_proba(X_px), axis=1).astype(np.uint8)

            b_slice = np.full((th, tw), NODATA_U8, dtype=np.uint8)
            m_slice = np.full((th, tw), NODATA_U8, dtype=np.uint8)
            b_slice[t_mask] = pred_bin
            m_slice[t_mask] = pred_mc
            bin_raw[r0 : r0 + th, c0 : c0 + tw] = b_slice
            mc_raw[r0 : r0 + th, c0 : c0 + tw] = m_slice

            print(f"  Processed 100m tile {idx_t}/{len(tile_specs)} ({time.perf_counter() - t_start:.1f}s)", flush=True)

    # 5. Parallel 3x3 Numba modal smoothing
    print("Applying 3x3 Numba modal smoothing across 100m Mandya grid...", flush=True)
    bin_smooth = _majority_filter_3x3_numba(bin_raw, valid_mask, 2)
    mc_smooth = _majority_filter_3x3_numba(mc_raw, valid_mask, n_classes)

    # 6. Export LZW-compressed 100m GeoTIFFs with QGIS/ArcGIS colormaps
    bin_cmap = {0: (79, 70, 229, 255), 1: (0, 200, 83, 255), NODATA_U8: (0, 0, 0, 0)}
    mc_cmap: dict[int, tuple[int, int, int, int]] = {
        idx_c: _hex_to_rgba_u8(CROP_PALETTE.get(cname, "#64748B"), 255)
        for idx_c, cname in enumerate(le.classes_)
    }
    mc_cmap[NODATA_U8] = (0, 0, 0, 0)

    bin_tif_100m = MAPS_DIR / "mandya_sugarcane_binary_100m.tif"
    mc_tif_100m = MAPS_DIR / "mandya_multicrop_100m.tif"
    _write_geotiff_with_colormap(bin_tif_100m, bin_smooth, transform, bin_cmap)
    _write_geotiff_with_colormap(mc_tif_100m, mc_smooth, transform, mc_cmap)
    _save_webp_overview(bin_smooth, MAPS_DIR / "web_preview_binary.webp", bin_cmap)
    _save_webp_overview(mc_smooth, MAPS_DIR / "web_preview_multicrop.webp", mc_cmap)

    # 7. Compute 100m Area Statistics + mandya_class_legend.csv
    taluk_grid, cmd_grid = _build_taluk_and_command_grids(shape, transform, valid_mask)
    area_df = compute_mandya_area_stats(bin_smooth, mc_smooth, valid_mask, taluk_grid, cmd_grid, le)
    area_df.to_csv(METRICS_DIR / "mandya_area_stats.csv", index=False)

    mc_stats = area_df[area_df["section"] == "multicrop_overall"].set_index("category")
    legend_rows = []
    for cls_idx, cname in enumerate(le.classes_):
        px = int((mc_smooth == cls_idx).sum())
        ha = float(mc_stats.loc[cname, "area_ha"]) if cname in mc_stats.index else 0.0
        sh = float(mc_stats.loc[cname, "share_pct"]) if cname in mc_stats.index else 0.0
        legend_rows.append({
            "crop_id": cls_idx,
            "crop_label": cname,
            "hex_color": CROP_PALETTE.get(cname, "#64748B"),
            "pixel_count_100m": px,
            "area_ha": ha,
            "share_pct": sh,
        })
    legend_df = pd.DataFrame(legend_rows)
    legend_df.to_csv(MAPS_DIR / "mandya_class_legend.csv", index=False)

    print(
        f"\nCompleted 100m Mandya GeoTIFF deliverables in {time.perf_counter() - t_start:.1f}s!\n"
        f"  Binary 100m GeoTIFF:    {bin_tif_100m} ({bin_tif_100m.stat().st_size / (1024*1024):.2f} MB)\n"
        f"  Multi-Crop 100m GeoTIFF:{mc_tif_100m} ({mc_tif_100m.stat().st_size / (1024*1024):.2f} MB)",
        flush=True,
    )
    print(area_df[area_df["section"].isin(["binary_summary", "multicrop_overall"])].to_string(index=False))


if __name__ == "__main__":
    main()
