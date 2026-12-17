"""Systematic Feature & Sensor Ablation across 7 Models x 11 Feature Subsets (Binary & Multi-class).

Reuses the exact PyTorch architectures and metric evaluators from src/05_train_dl_and_svm.py,
the Numba-accelerated TWDTW solver from src/06_run_twdtw.py, and the best verified
hyperparameters & cached baseline results from Steps 4, 5A, and 5B across the identical
5 spatial fold_id splits in data/processed/master_gt.gpkg.

Evaluated models (7):
  1. lightgbm   : Fixed best GBDT params (n_estimators=300, num_leaves=31, lr=0.05,
                  early_stopping_rounds=25, fold-isolated PCA=64 on Prithvi)
  2. xgboost    : Fixed best GBDT params (n_estimators=300, max_depth=6, lr=0.05,
                  hist, max_bin=128, early_stopping_rounds=25, PCA=64 on Prithvi)
  3. rbf_svm    : Fixed best C from Step 5A (1.0 binary, 10.0 multiclass) & gamma='scale',
                  cache_size=1000, Platt calibration (fold PCA=128 on Prithvi)
  4. tempcnn    : TempCNN1D (CUDA FP16 AMP, max_epochs=35, patience=7; late-fusion on 10-11)
  5. resnet1d   : ResNet1D18 (CUDA FP16 AMP, max_epochs=35, patience=7; late-fusion on 10-11)
  6. ltae       : LTAENet with DOY encoding (CUDA FP16 AMP, max_epochs=35, patience=7; 10-11)
  7. twdtw      : Numba multivariate TWDTW fixed best (alpha=0.10, beta=45.0) from Step 5B
                  (native on temporal subsets 1-8; N/A on non-temporal 9-11)

Baseline reuse (avoids redundant retraining):
  - Subset 8  (S1 + S2)         : Reuses rbf_svm, tempcnn, resnet1d, ltae from dl_svm_results.csv
                                  and twdtw from twdtw_results.csv (+ twdtw_oof_predictions.csv)
  - Subset 10 (Prithvi + S1+S2) : Reuses xgboost, lightgbm from prithvi_gbdt_results.csv
                                  (+ oof_prithvi_{xgboost,lightgbm}_{binary,multiclass}.parquet)

Evaluated feature subsets (11):
  1.  RVI only
  2.  BR only
  3.  NDVI only
  4.  EVI only
  5.  SAVI only
  6.  S1 only (RVI + BR)
  7.  S2 only (NDVI + EVI + SAVI)
  8.  S1 + S2 combined
  9.  Prithvi-EO-2.0-600M embeddings only
  10. Prithvi + S1 + S2 (Full RS Fusion)
  11. Prithvi + S1 + S2 + Ancillary (Soil, Weather, Command Area)

Outputs:
  - data/processed/ancillary_features.parquet (cached raw sample-aligned ancillary features)
  - outputs/metrics/feature_ablation_matrix.csv (154-row summary matrix: 11 x 7 x 2)
  - outputs/metrics/feature_ablation_folds.csv  (full per-fold, cv_mean, cv_std, oof_overall rows)
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import openpyxl
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.spatial import cKDTree
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

mod_dl = importlib.import_module("05_train_dl_and_svm")
mod_tw = importlib.import_module("06_run_twdtw")

PROJECT_ROOT = mod_dl.PROJECT_ROOT
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = mod_dl.PROCESSED_DIR
METRICS_DIR = mod_dl.METRICS_DIR
METRIC_CRS = "EPSG:32643"

ALL_INDICES = list(mod_dl.ALL_INDICES)  # ["RVI", "BR", "NDVI", "EVI", "SAVI"]
INDEX_TO_POS = {name: i for i, name in enumerate(ALL_INDICES)}
N_STEPS = mod_dl.N_STEPS
N_FOLDS = mod_dl.N_FOLDS
RANDOM_STATE = mod_dl.RANDOM_STATE

ALL_MODELS = [
    "lightgbm",
    "xgboost",
    "rbf_svm",
    "tempcnn",
    "resnet1d",
    "ltae",
    "twdtw",
]
DL_MODELS = {"tempcnn", "resnet1d", "ltae"}
ALL_TASKS = ["binary", "multiclass"]

# Fixed best hyperparameters verified in Steps 4, 5A, and 5B
FIXED_GBDT_PCA = 64
FIXED_SVM_PCA = 128
FIXED_SVM_C = {"binary": 1.0, "multiclass": 10.0}
FIXED_SVM_GAMMA = "scale"
FIXED_TWDTW_ALPHA = 0.10
FIXED_TWDTW_BETA = 45.0

TALUK_NORM_MAP = {
    "K.R.NAGAR": "KRISHNARAJANAGAR",
    "KRISHNARAJPET": "KRISHNARAJAPET",
    "NANJANGUD": "NANJANAGUD",
    "PANDAVPURA": "PANDAVAPURA",
    "PIRIYAPATNA": "PERIYAPATNA",
}

SOIL_TEXTURES = [
    "Sandy Loam",
    "Sandy Clay Loam",
    "Loamy Sand",
    "Sandy Clay",
    "Clay",
    "Clay Loam",
    "Sand",
]
SOIL_ORDERS = [
    "Inceptisols",
    "Alfisols",
    "Entisols",
    "Mollisols",
    "Ultisols",
    "Vertisols",
    "Aridisols",
]
COMMAND_NAMES = [
    "Harangi",
    "Hemavati",
    "Kabini",
    "KRS",
    "Markonalli & Mangala",
]


@dataclass(frozen=True)
class SubsetSpec:
    """Configuration for one of the 11 feature ablation subsets."""

    order: int
    subset_id: str
    subset_name: str
    indices: tuple[str, ...]
    use_prithvi: bool = False
    use_ancillary: bool = False


FEATURE_SUBSETS: list[SubsetSpec] = [
    SubsetSpec(1, "01_rvi_only", "RVI only", ("RVI",)),
    SubsetSpec(2, "02_br_only", "BR only", ("BR",)),
    SubsetSpec(3, "03_ndvi_only", "NDVI only", ("NDVI",)),
    SubsetSpec(4, "04_evi_only", "EVI only", ("EVI",)),
    SubsetSpec(5, "05_savi_only", "SAVI only", ("SAVI",)),
    SubsetSpec(6, "06_s1_only", "S1 only (RVI + BR)", ("RVI", "BR")),
    SubsetSpec(7, "07_s2_only", "S2 only (NDVI + EVI + SAVI)", ("NDVI", "EVI", "SAVI")),
    SubsetSpec(8, "08_s1_s2", "S1 + S2 combined", ("RVI", "BR", "NDVI", "EVI", "SAVI")),
    SubsetSpec(9, "09_prithvi_only", "Prithvi-EO-2.0-600M embeddings only", (), use_prithvi=True),
    SubsetSpec(
        10,
        "10_prithvi_s1_s2",
        "Prithvi + S1 + S2 (Full RS Fusion)",
        ("RVI", "BR", "NDVI", "EVI", "SAVI"),
        use_prithvi=True,
    ),
    SubsetSpec(
        11,
        "11_prithvi_s1_s2_ancillary",
        "Prithvi + S1 + S2 + Ancillary",
        ("RVI", "BR", "NDVI", "EVI", "SAVI"),
        use_prithvi=True,
        use_ancillary=True,
    ),
]
SUBSET_BY_ID = {s.subset_id: s for s in FEATURE_SUBSETS}


# ---------------------------------------------------------------------------
# Ancillary Data Extraction (Soil, Weather, Command Area)
# ---------------------------------------------------------------------------


def _resolve_raw_root() -> Path:
    """Resolve raw ancillary root (PROJECT_CONTEXT.md paths or Data_kharif_summer_2025 if present)."""
    legacy_dir = RAW_DIR / "Data_kharif_summer_2025"
    if legacy_dir.exists():
        return legacy_dir
    return RAW_DIR


def _norm_hobli_name(value: object) -> str:
    """Normalize Hobli names across shapefile circle suffixes and weather tables."""
    text = str(value).strip().upper()
    text = re.sub(r"[-_]\d+$", "", text)
    text = re.sub(r"\s+(AIAIAI|AIAI|AI)\s+NE\s+VALAYA$", "", text)
    text = re.sub(r"\s+(AIAIAI|AIAI|AI)$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_soil_depth_cm(depth_str: object) -> float:
    """Extract numeric soil depth (cm) from strings like '100-150(110)' or '>150(160)'."""
    if depth_str is None or (isinstance(depth_str, float) and np.isnan(depth_str)):
        return np.nan
    s = str(depth_str)
    m = re.search(r"\((\d+(?:\.\d+)?)\)", s)
    if m:
        return float(m.group(1))
    m2 = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m2.group(1)) if m2 else np.nan


def _read_excel_sheet_fast(xlsx_path: Path, sheet_name: str) -> pd.DataFrame:
    """Stream-read an Excel sheet in read_only mode for fast parsing on large workbooks."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows[1:], columns=rows[0])


def _extract_command_area_features(gt_pts: gpd.GeoDataFrame, raw_root: Path) -> pd.DataFrame:
    """Sample irrigation command area membership, zone indicators, and clipped boundary distance."""
    ca_path = raw_root / "Command Area" / "Command Area.shp"
    if not ca_path.exists():
        raise FileNotFoundError(f"Command Area shapefile not found: {ca_path}")
    ca = gpd.read_file(ca_path).to_crs(METRIC_CRS)

    joined = gpd.sjoin(
        gt_pts[["sample_id", "district", "geometry"]],
        ca[["Command_Ar", "geometry"]],
        how="left",
        predicate="within",
    ).drop_duplicates(subset=["sample_id"]).set_index("sample_id")

    nearest = gpd.sjoin_nearest(
        gt_pts[["sample_id", "geometry"]],
        ca[["Command_Ar", "geometry"]],
        how="left",
        distance_col="dist_m",
    ).drop_duplicates(subset=["sample_id"]).set_index("sample_id")

    out = pd.DataFrame({"sample_id": gt_pts["sample_id"].to_numpy(dtype=np.int64)})
    cmd_vals = joined.loc[out["sample_id"], "Command_Ar"].to_numpy()
    dist_km = np.clip(nearest.loc[out["sample_id"], "dist_m"].to_numpy(dtype=np.float32) / 1000.0, 0.0, 50.0)

    is_mm = gt_pts.set_index("sample_id").loc[out["sample_id"], "district"].isin(["Mandya", "Mysuru"]).to_numpy()
    out["anc_has_command_coverage"] = is_mm.astype(np.float32)
    out["anc_in_command_area"] = pd.notna(cmd_vals).astype(np.float32)
    out["anc_dist_to_command_km"] = np.where(is_mm, dist_km, np.nan).astype(np.float32)

    for cname in COMMAND_NAMES:
        slug = re.sub(r"[^a-z0-9]+", "_", cname.lower()).strip("_")
        out[f"anc_cmd_{slug}"] = (pd.Series(cmd_vals).fillna("") == cname).to_numpy(dtype=np.float32)
    return out


def _extract_soil_features(gt_pts: gpd.GeoDataFrame, raw_root: Path) -> pd.DataFrame:
    """Sample topsoil properties and soil taxonomy from Mandya & Mysuru soil shapefiles."""
    soil_files = [raw_root / "Soil" / "Mandya.shp", raw_root / "Soil" / "Mysuru.shp"]
    frames = [gpd.read_file(p).to_crs(METRIC_CRS) for p in soil_files if p.exists()]
    if not frames:
        raise FileNotFoundError(f"No soil shapefiles found under {raw_root / 'Soil'}")

    soil = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=METRIC_CRS)
    soil["_wkb"] = soil.geometry.to_wkb()
    max_depth_map = soil.groupby("_wkb")["Max_Depth_"].max()
    soil_top = (
        soil.sort_values(["Min_Depth_", "Max_Depth_"])
        .groupby("_wkb", sort=False)
        .first()
        .reset_index()
    )
    soil_top["profile_max_depth"] = soil_top["_wkb"].map(max_depth_map).astype(np.float32)
    soil_top["parsed_soil_depth_cm"] = soil_top["Soil_Depth"].map(_parse_soil_depth_cm).astype(np.float32)
    soil_top = gpd.GeoDataFrame(soil_top, geometry="geometry", crs=METRIC_CRS)

    keep_cols = [
        "SoilCode",
        "Horizon_Th",
        "Sand_Perce",
        "Silt_Perce",
        "Clay_Perce",
        "EC_dcpermi",
        "Organic_Ca",
        "Excha_Calc",
        "Excha_Magn",
        "Excha_Sodi",
        "Excha_Pota",
        "Cation_Exc",
        "Base_Satur",
        "Excha_So_1",
        "pH",
        "profile_max_depth",
        "parsed_soil_depth_cm",
        "Texture",
        "Orders",
        "geometry",
    ]
    soil_sub = soil_top[keep_cols]
    within_join = gpd.sjoin(
        gt_pts[["sample_id", "geometry"]],
        soil_sub,
        how="left",
        predicate="within",
    ).drop_duplicates(subset=["sample_id"]).set_index("sample_id")

    missing_ids = within_join[within_join["SoilCode"].isna()].index.tolist()
    if missing_ids:
        pts_miss = gt_pts[gt_pts["sample_id"].isin(missing_ids)][["sample_id", "geometry"]]
        near_join = gpd.sjoin_nearest(
            pts_miss,
            soil_sub,
            how="left",
            max_distance=500.0,
            distance_col="_dist_m",
        ).drop_duplicates(subset=["sample_id"]).set_index("sample_id")
        matched_near = near_join[near_join["SoilCode"].notna()]
        for col in [c for c in keep_cols if c != "geometry"]:
            within_join.loc[matched_near.index, col] = matched_near[col]

    sids = gt_pts["sample_id"].to_numpy(dtype=np.int64)
    matched_df = within_join.loc[sids].reset_index()

    out = pd.DataFrame({"sample_id": sids})
    out["anc_has_soil"] = matched_df["SoilCode"].notna().to_numpy(dtype=np.float32)

    cont_map = {
        "anc_soil_horizon_th": "Horizon_Th",
        "anc_soil_sand_pct": "Sand_Perce",
        "anc_soil_silt_pct": "Silt_Perce",
        "anc_soil_clay_pct": "Clay_Perce",
        "anc_soil_ec": "EC_dcpermi",
        "anc_soil_oc": "Organic_Ca",
        "anc_soil_ca": "Excha_Calc",
        "anc_soil_mg": "Excha_Magn",
        "anc_soil_na": "Excha_Sodi",
        "anc_soil_k": "Excha_Pota",
        "anc_soil_cec": "Cation_Exc",
        "anc_soil_base_sat": "Base_Satur",
        "anc_soil_esp": "Excha_So_1",
        "anc_soil_ph": "pH",
        "anc_soil_profile_depth_cm": "profile_max_depth",
        "anc_soil_depth_cm": "parsed_soil_depth_cm",
    }
    for out_col, src_col in cont_map.items():
        out[out_col] = pd.to_numeric(matched_df[src_col], errors="coerce").to_numpy(dtype=np.float32)

    tex_series = matched_df["Texture"].fillna("").astype(str)
    for tex in SOIL_TEXTURES:
        slug = re.sub(r"[^a-z0-9]+", "_", tex.lower()).strip("_")
        out[f"anc_soil_tex_{slug}"] = (tex_series == tex).to_numpy(dtype=np.float32)

    ord_series = matched_df["Orders"].fillna("").astype(str)
    for ord_name in SOIL_ORDERS:
        out[f"anc_soil_ord_{ord_name.lower()}"] = (ord_series == ord_name).to_numpy(dtype=np.float32)

    return out


def _extract_weather_features(gt_pts: gpd.GeoDataFrame, raw_root: Path) -> pd.DataFrame:
    """Aggregate 2025 temperature, RH, and rainfall features by Hobli (with Taluk fallback)."""
    wx_path = raw_root / "Weather" / "Weather.xlsx"
    if not wx_path.exists():
        raise FileNotFoundError(f"Weather workbook not found: {wx_path}")

    ref_sources = [
        ("GT_Summer 2026/Mandya_GT26.shp", "Mandya"),
        ("GT_Summer 2026/Mysuru_GT26.shp", "Mysuru"),
        ("Grount Truth/Summer/Mandya.shp", "Mandya"),
        ("Grount Truth/Summer/Mysuru.shp", "Mysuru"),
        ("Mandya_Hobli_sugracane.shp", "Mandya"),
    ]
    ref_frames: list[pd.DataFrame] = []
    for rel, dist in ref_sources:
        p = raw_root / rel
        if not p.exists():
            continue
        g = gpd.read_file(p).to_crs(METRIC_CRS)
        g = g[g["kgistalukn"].notna()].copy()
        cent = g.geometry.centroid
        ref_frames.append(
            pd.DataFrame(
                {
                    "district": dist,
                    "taluk_norm": g["kgistalukn"].astype(str).str.strip().str.upper().replace(TALUK_NORM_MAP),
                    "hobli_norm": g["kgishoblin"].fillna("").astype(str).map(_norm_hobli_name),
                    "x": cent.x.to_numpy(),
                    "y": cent.y.to_numpy(),
                }
            )
        )
    ref_df = pd.concat(ref_frames, ignore_index=True)

    gt_coords = gt_pts[["sample_id", "district"]].copy()
    gt_coords["x"] = gt_pts.geometry.x.to_numpy()
    gt_coords["y"] = gt_pts.geometry.y.to_numpy()
    gt_coords["taluk_norm"] = ""
    gt_coords["hobli_norm"] = ""

    for dist in ("Mandya", "Mysuru"):
        d_mask = gt_coords["district"] == dist
        if not d_mask.any():
            continue
        sub_ref = ref_df[ref_df["district"] == dist].reset_index(drop=True)
        tree = cKDTree(sub_ref[["x", "y"]].to_numpy())
        _, idxs = tree.query(gt_coords.loc[d_mask, ["x", "y"]].to_numpy(), k=1)
        gt_coords.loc[d_mask, "taluk_norm"] = sub_ref.loc[idxs, "taluk_norm"].to_numpy()
        gt_coords.loc[d_mask, "hobli_norm"] = sub_ref.loc[idxs, "hobli_norm"].to_numpy()

    w_df = _read_excel_sheet_fast(wx_path, "Weather")
    w_df = w_df[w_df["DISTRICT"].notna()].copy()
    w_df["year"] = pd.to_numeric(w_df["year"], errors="coerce")
    w25 = w_df[w_df["year"] == 2025].copy()
    w25["month"] = pd.to_datetime(w25["DATE"]).dt.month
    w25["taluk_norm"] = w25["TALUKNAME"].astype(str).str.strip().str.upper().replace(TALUK_NORM_MAP)
    w25["hobli_norm"] = w25["HOBLI_NAME"].fillna("").astype(str).map(_norm_hobli_name)
    for col in ("MAX_temp(°C)", "MIN_temp(°C)", "AVG_temp(°C)", "MAX_RH(%)", "MIN_RH(%)", "AVG_RH(%)"):
        w25[col] = pd.to_numeric(w25[col], errors="coerce")
    w25["gdd10"] = np.maximum(0.0, w25["AVG_temp(°C)"] - 10.0)

    def _agg_weather(grp_df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        ann = grp_df.groupby(keys, as_index=False).agg(
            anc_wx_tmax_annual=("MAX_temp(°C)", "mean"),
            anc_wx_tmin_annual=("MIN_temp(°C)", "mean"),
            anc_wx_tavg_annual=("AVG_temp(°C)", "mean"),
            anc_wx_rh_avg_annual=("AVG_RH(%)", "mean"),
            anc_wx_gdd_annual25=("gdd10", "sum"),
        )
        sum25 = grp_df[grp_df["month"].between(1, 5)].groupby(keys, as_index=False).agg(
            anc_wx_tavg_summer25=("AVG_temp(°C)", "mean"),
            anc_wx_tmax_summer25=("MAX_temp(°C)", "mean"),
            anc_wx_rh_summer25=("AVG_RH(%)", "mean"),
        )
        kha25 = grp_df[grp_df["month"].between(6, 10)].groupby(keys, as_index=False).agg(
            anc_wx_tavg_kharif25=("AVG_temp(°C)", "mean"),
            anc_wx_tmax_kharif25=("MAX_temp(°C)", "mean"),
            anc_wx_rh_kharif25=("AVG_RH(%)", "mean"),
        )
        return ann.merge(sum25, on=keys, how="left").merge(kha25, on=keys, how="left")

    wx_hobli = _agg_weather(w25, ["taluk_norm", "hobli_norm"])
    wx_taluk = _agg_weather(w25, ["taluk_norm"])

    r_df = _read_excel_sheet_fast(wx_path, "Rainfall")
    r_df = r_df[r_df["DISTRICT"].notna()].copy()
    r_df["year"] = pd.to_numeric(r_df["year"], errors="coerce")
    r25 = r_df[r_df["year"] == 2025].copy()
    r25["month"] = pd.to_datetime(r25["DATE"]).dt.month
    r25["taluk_norm"] = r25["TALUK"].astype(str).str.strip().str.upper().replace(TALUK_NORM_MAP)
    r25["hobli_norm"] = r25["HOBLINAME"].fillna("").astype(str).map(_norm_hobli_name)
    r25["Rainfall"] = pd.to_numeric(r25["Rainfall"], errors="coerce").fillna(0.0)
    r25["rainy_day"] = (r25["Rainfall"] >= 2.5).astype(np.float32)

    def _agg_rain(grp_df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        daily_cols = ["taluk_norm", "hobli_norm", "DATE", "month", "Rainfall", "rainy_day"]
        if keys == ["taluk_norm"]:
            per_h = grp_df[daily_cols].groupby(["taluk_norm", "hobli_norm", "month"], as_index=False).agg(
                rain=("Rainfall", "sum"), rdays=("rainy_day", "sum"), rmax=("Rainfall", "max")
            )
            ann_h = per_h.groupby(["taluk_norm", "hobli_norm"], as_index=False).agg(
                anc_rain_total_2025=("rain", "sum"),
                anc_rain_rainy_days_2025=("rdays", "sum"),
                anc_rain_max_daily_2025=("rmax", "max"),
            )
            ann = ann_h.groupby("taluk_norm", as_index=False)[
                ["anc_rain_total_2025", "anc_rain_rainy_days_2025", "anc_rain_max_daily_2025"]
            ].mean()
            sum25 = (
                per_h[per_h["month"].between(1, 5)]
                .groupby(["taluk_norm", "hobli_norm"], as_index=False)["rain"].sum()
                .groupby("taluk_norm", as_index=False)["rain"].mean()
                .rename(columns={"rain": "anc_rain_summer25"})
            )
            kha25 = (
                per_h[per_h["month"].between(6, 10)]
                .groupby(["taluk_norm", "hobli_norm"], as_index=False)["rain"].sum()
                .groupby("taluk_norm", as_index=False)["rain"].mean()
                .rename(columns={"rain": "anc_rain_kharif25"})
            )
            post25 = (
                per_h[per_h["month"].between(11, 12)]
                .groupby(["taluk_norm", "hobli_norm"], as_index=False)["rain"].sum()
                .groupby("taluk_norm", as_index=False)["rain"].mean()
                .rename(columns={"rain": "anc_rain_postmonsoon25"})
            )
            return ann.merge(sum25, on="taluk_norm", how="left").merge(kha25, on="taluk_norm", how="left").merge(post25, on="taluk_norm", how="left")

        ann = grp_df.groupby(keys, as_index=False).agg(
            anc_rain_total_2025=("Rainfall", "sum"),
            anc_rain_rainy_days_2025=("rainy_day", "sum"),
            anc_rain_max_daily_2025=("Rainfall", "max"),
        )
        sum25 = (
            grp_df[grp_df["month"].between(1, 5)]
            .groupby(keys, as_index=False)["Rainfall"].sum()
            .rename(columns={"Rainfall": "anc_rain_summer25"})
        )
        kha25 = (
            grp_df[grp_df["month"].between(6, 10)]
            .groupby(keys, as_index=False)["Rainfall"].sum()
            .rename(columns={"Rainfall": "anc_rain_kharif25"})
        )
        post25 = (
            grp_df[grp_df["month"].between(11, 12)]
            .groupby(keys, as_index=False)["Rainfall"].sum()
            .rename(columns={"Rainfall": "anc_rain_postmonsoon25"})
        )
        return ann.merge(sum25, on=keys, how="left").merge(kha25, on=keys, how="left").merge(post25, on=keys, how="left")

    rn_hobli = _agg_rain(r25, ["taluk_norm", "hobli_norm"])
    rn_taluk = _agg_rain(r25, ["taluk_norm"])

    wx_h_join = gt_coords.merge(wx_hobli, on=["taluk_norm", "hobli_norm"], how="left")
    wx_t_join = gt_coords.merge(wx_taluk, on=["taluk_norm"], how="left")
    rn_h_join = gt_coords.merge(rn_hobli, on=["taluk_norm", "hobli_norm"], how="left")
    rn_t_join = gt_coords.merge(rn_taluk, on=["taluk_norm"], how="left")

    wx_cols = [c for c in wx_taluk.columns if c.startswith("anc_wx_")]
    rn_cols = [c for c in rn_taluk.columns if c.startswith("anc_rain_")]

    out = pd.DataFrame({"sample_id": gt_coords["sample_id"].to_numpy(dtype=np.int64)})
    out["anc_has_weather"] = gt_coords["district"].isin(["Mandya", "Mysuru"]).to_numpy(dtype=np.float32)
    for col in wx_cols:
        vals = wx_h_join[col].fillna(wx_t_join[col])
        out[col] = pd.to_numeric(vals, errors="coerce").to_numpy(dtype=np.float32)
    for col in rn_cols:
        vals = rn_h_join[col].fillna(rn_t_join[col])
        out[col] = pd.to_numeric(vals, errors="coerce").to_numpy(dtype=np.float32)
    return out


def load_or_build_ancillary_features(
    processed_dir: Path = PROCESSED_DIR,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Build or load sample-aligned Soil + Weather + Command Area ancillary table."""
    cache_path = processed_dir / "ancillary_features.parquet"
    if cache_path.exists() and not rebuild:
        anc_df = pd.read_parquet(cache_path).sort_values("sample_id").reset_index(drop=True)
        anc_cols = [c for c in anc_df.columns if c.startswith("anc_")]
        return anc_df, anc_cols

    t0 = time.perf_counter()
    raw_root = _resolve_raw_root()
    print(f"Sampling ancillary features (Soil, Weather, Command Area) from {raw_root}...", flush=True)

    gt_gdf = gpd.read_file(processed_dir / "master_gt.gpkg", layer="ground_truth").to_crs(METRIC_CRS)
    gt_gdf = gt_gdf.sort_values("sample_id").reset_index(drop=True)
    gt_pts = gt_gdf.copy()
    gt_pts["geometry"] = gt_pts.geometry.centroid

    ca_df = _extract_command_area_features(gt_pts, raw_root)
    soil_df = _extract_soil_features(gt_pts, raw_root)
    wx_df = _extract_weather_features(gt_pts, raw_root)

    anc_df = (
        gt_gdf[["sample_id"]]
        .merge(ca_df, on="sample_id", how="inner")
        .merge(soil_df, on="sample_id", how="inner")
        .merge(wx_df, on="sample_id", how="inner")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    assert len(anc_df) == len(gt_gdf)
    anc_df.to_parquet(cache_path, index=False)
    anc_cols = [c for c in anc_df.columns if c.startswith("anc_")]
    print(
        f"Cached {len(anc_cols)} ancillary features -> {cache_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return anc_df, anc_cols


def _impute_ancillary_splits(
    X_anc_tr: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Impute missing ancillary values strictly using training-split column medians."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(X_anc_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)

    out: list[np.ndarray] = []
    for arr in (X_anc_tr, *others):
        filled = arr.copy()
        nan_r, nan_c = np.where(~np.isfinite(filled))
        if len(nan_r) > 0:
            filled[nan_r, nan_c] = medians[nan_c]
        out.append(filled.astype(np.float32))
    return tuple(out)


# ---------------------------------------------------------------------------
# PyTorch Late-Fusion Wrapper Reusing 05_train_dl_and_svm Backbones
# ---------------------------------------------------------------------------


class LateFusionBackboneNet(nn.Module):
    """Wrap an unmodified 05_train_dl_and_svm backbone with static Prithvi/Ancillary fusion."""

    def __init__(
        self,
        model_name: str,
        in_channels: int,
        n_classes: int,
        elapsed_days: np.ndarray,
        prithvi_dim: int = 0,
        anc_dim: int = 0,
    ) -> None:
        super().__init__()
        if model_name == "tempcnn":
            backbone = mod_dl.TempCNN1D(in_channels=in_channels, n_classes=n_classes)
            temp_dim = backbone.head[-1].in_features
            backbone.head[-1] = nn.Identity()
        elif model_name == "resnet1d":
            backbone = mod_dl.ResNet1D18(in_channels=in_channels, n_classes=n_classes)
            temp_dim = backbone.head[-1].in_features
            backbone.head[-1] = nn.Identity()
        elif model_name == "ltae":
            backbone = mod_dl.LTAENet(
                in_channels=in_channels, n_classes=n_classes, elapsed_days=elapsed_days
            )
            temp_dim = backbone.mlp[-1].in_features
            backbone.mlp[-1] = nn.Identity()
        else:
            raise ValueError(f"Unsupported DL backbone: {model_name}")

        self.backbone = backbone
        self.temp_proj = nn.Sequential(
            nn.Linear(temp_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        fused_dim = 128

        self.prithvi_branch: nn.Module | None = None
        if prithvi_dim > 0:
            self.prithvi_branch = nn.Sequential(
                nn.Linear(prithvi_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.30),
            )
            fused_dim += 128

        self.anc_branch: nn.Module | None = None
        if anc_dim > 0:
            self.anc_branch = nn.Sequential(
                nn.Linear(anc_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            fused_dim += 64

        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.25),
            nn.Linear(fused_dim, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        z_t = self.temp_proj(self.backbone(x_seq))
        parts = [z_t]
        offset = 0
        if self.prithvi_branch is not None:
            p_in_dim = self.prithvi_branch[0].in_features
            parts.append(self.prithvi_branch(x_static[:, offset : offset + p_in_dim]))
            offset += p_in_dim
        if self.anc_branch is not None:
            parts.append(self.anc_branch(x_static[:, offset:]))
        return self.fusion_head(torch.cat(parts, dim=-1))


def _build_ablation_dl_model(
    model_name: str,
    in_channels: int,
    n_classes: int,
    elapsed_days: np.ndarray,
    prithvi_dim: int,
    anc_dim: int,
) -> nn.Module:
    """Instantiate native 05_train_dl_and_svm model (subsets 1-8) or late-fusion wrapper (10-11)."""
    if prithvi_dim == 0 and anc_dim == 0:
        if model_name == "tempcnn":
            return mod_dl.TempCNN1D(in_channels=in_channels, n_classes=n_classes)
        if model_name == "resnet1d":
            return mod_dl.ResNet1D18(in_channels=in_channels, n_classes=n_classes)
        if model_name == "ltae":
            return mod_dl.LTAENet(
                in_channels=in_channels, n_classes=n_classes, elapsed_days=elapsed_days
            )
        raise ValueError(f"Unknown DL model: {model_name}")

    return LateFusionBackboneNet(
        model_name=model_name,
        in_channels=in_channels,
        n_classes=n_classes,
        elapsed_days=elapsed_days,
        prithvi_dim=prithvi_dim,
        anc_dim=anc_dim,
    )


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Exact sklearn-equivalent Macro-F1 via vectorized bincount."""
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    present = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    return float(f1s[present].mean()) if present.any() else 0.0


def _train_single_dl_split(
    model_name: str,
    task: str,
    in_channels: int,
    n_classes: int,
    X_seq_tr: np.ndarray,
    X_static_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_seq_va: np.ndarray,
    X_static_va: np.ndarray | None,
    y_va: np.ndarray,
    X_seq_te: np.ndarray,
    X_static_te: np.ndarray | None,
    prithvi_dim: int,
    anc_dim: int,
    elapsed_days: np.ndarray,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[np.ndarray, float, int]:
    """Train one DL split with CUDA FP16 AMP, FocalLoss, AdamW, and Macro-F1 early stopping."""
    mod_dl.set_global_seed(seed)
    model = _build_ablation_dl_model(
        model_name=model_name,
        in_channels=in_channels,
        n_classes=n_classes,
        elapsed_days=elapsed_days,
        prithvi_dim=prithvi_dim,
        anc_dim=anc_dim,
    ).to(device)

    alpha_pow = 0.70 if task == "binary" else 0.55
    alpha_w = mod_dl.compute_class_weights(y_tr, n_classes, power=alpha_pow).to(device)
    criterion = mod_dl.FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    use_amp = device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    x_tr_t = torch.from_numpy(X_seq_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    x_va_t = torch.from_numpy(X_seq_va).to(device)
    x_te_t = torch.from_numpy(X_seq_te).to(device)
    s_tr_t = torch.from_numpy(X_static_tr).to(device) if X_static_tr is not None else None
    s_va_t = torch.from_numpy(X_static_va).to(device) if X_static_va is not None else None
    s_te_t = torch.from_numpy(X_static_te).to(device) if X_static_te is not None else None

    n_tr = len(x_tr_t)
    best_macro_f1 = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    min_epochs = min(8, max(1, epochs // 4))

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_tr_t[idx], s_tr_t[idx]) if s_tr_t is not None else model(x_tr_t[idx])
            # Evaluate FocalLoss in float32 for numerical stability under AMP
            loss = criterion(logits.float(), y_tr_t[idx])
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

        scheduler.step()

        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            va_logits = model(x_va_t, s_va_t) if s_va_t is not None else model(x_va_t)
            va_preds = va_logits.argmax(dim=-1).cpu().numpy()
        val_macro_f1 = _fast_macro_f1(y_va, va_preds, n_classes)

        if val_macro_f1 > best_macro_f1 + 1e-5:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        te_logits = model(x_te_t, s_te_t) if s_te_t is not None else model(x_te_t)
        te_probs = F.softmax(te_logits.float(), dim=-1).cpu().numpy().astype(np.float32)

    return te_probs, best_macro_f1, best_epoch


# ---------------------------------------------------------------------------
# Fold PCA Cache & Tabular Feature Assembly
# ---------------------------------------------------------------------------


def build_outer_pca_cache(
    X_emb: np.ndarray,
    folds: np.ndarray,
    pca_dims: tuple[int, ...] = (FIXED_GBDT_PCA, FIXED_SVM_PCA),
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """Precompute leak-free outer-fold StandardScaler + PCA(64/128) projections once."""
    print(f"Precomputing fold-isolated Prithvi PCA caches {pca_dims}...", flush=True)
    t0 = time.perf_counter()
    outer_pca: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for f in range(N_FOLDS):
        tr_mask = folds != f
        te_mask = folds == f
        sc = StandardScaler()
        emb_tr_sc = sc.fit_transform(X_emb[tr_mask])
        emb_te_sc = sc.transform(X_emb[te_mask])
        for n_pca in pca_dims:
            pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
            outer_pca[(f, n_pca)] = (
                pca.fit_transform(emb_tr_sc).astype(np.float32),
                pca.transform(emb_te_sc).astype(np.float32),
            )
    print(f"Precomputed outer PCA caches in {time.perf_counter() - t0:.1f}s", flush=True)
    return outer_pca


def _select_ts_columns(all_svm_cols: list[str], indices: tuple[str, ...]) -> list[str]:
    """Select S1/S2 tabular columns belonging to the subset's indices."""
    if not indices:
        return []
    prefixes = tuple(f"{idx}_" for idx in indices)
    return [c for c in all_svm_cols if c.startswith(prefixes)]


def _assemble_tabular_splits(
    X_ts_tr: np.ndarray | None,
    X_ts_va: np.ndarray | None,
    X_pca_tr: np.ndarray | None,
    X_pca_va: np.ndarray | None,
    X_anc_tr: np.ndarray | None,
    X_anc_va: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate enabled tabular blocks with fold-safe ancillary median imputation."""
    tr_parts: list[np.ndarray] = []
    va_parts: list[np.ndarray] = []
    if X_ts_tr is not None and X_ts_tr.shape[1] > 0:
        assert X_ts_va is not None
        tr_parts.append(X_ts_tr)
        va_parts.append(X_ts_va)
    if X_pca_tr is not None:
        assert X_pca_va is not None
        tr_parts.append(X_pca_tr)
        va_parts.append(X_pca_va)
    if X_anc_tr is not None:
        assert X_anc_va is not None
        anc_tr_imp, anc_va_imp = _impute_ancillary_splits(X_anc_tr, X_anc_va)
        tr_parts.append(anc_tr_imp)
        va_parts.append(anc_va_imp)
    return np.hstack(tr_parts).astype(np.float32), np.hstack(va_parts).astype(np.float32)


# ---------------------------------------------------------------------------
# Summary Metrics Builders & Baseline Reusers
# ---------------------------------------------------------------------------


def _build_fold_and_summary_rows(
    subset: SubsetSpec,
    model_name: str,
    task: str,
    feature_dims: int,
    y: np.ndarray,
    is_mandya: np.ndarray,
    sugarcane_idx: int,
    oof_preds: np.ndarray,
    oof_probs: np.ndarray,
    fold_records: list[dict[str, Any]],
    runtime_sec: float,
    source: str = "ablation_run",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-fold, cv_mean, cv_std, oof_overall rows plus single-row matrix summary."""
    fold_df = pd.DataFrame(fold_records)
    non_metric = {
        "subset_order",
        "subset_id",
        "subset_name",
        "feature_dims",
        "model",
        "task",
        "split",
        "status",
        "source",
        "n_train",
        "n_val",
        "best_params_json",
    }
    metric_cols = [c for c in fold_df.columns if c not in non_metric]

    if task == "binary":
        oof_metrics = mod_dl.compute_binary_metrics(
            y, oof_probs, is_mandya, preds_override=oof_preds
        )
        primary_col = "pr_auc"
    else:
        oof_metrics = mod_dl.compute_multiclass_metrics(
            y, oof_probs, is_mandya, sugarcane_idx, preds_override=oof_preds
        )
        primary_col = "macro_f1"

    cv_means = {c: float(fold_df[c].mean()) for c in metric_cols}
    cv_stds = {c: float(fold_df[c].std(ddof=1)) for c in metric_cols}

    cv_mean_row = {
        "subset_order": subset.order,
        "subset_id": subset.subset_id,
        "subset_name": subset.subset_name,
        "feature_dims": feature_dims,
        "model": model_name,
        "task": task,
        "split": "cv_mean",
        "status": "evaluated",
        "source": source,
        "n_train": int(fold_df["n_train"].mean()),
        "n_val": int(fold_df["n_val"].mean()),
        "best_params_json": "",
        **cv_means,
    }
    cv_std_row = {
        "subset_order": subset.order,
        "subset_id": subset.subset_id,
        "subset_name": subset.subset_name,
        "feature_dims": feature_dims,
        "model": model_name,
        "task": task,
        "split": "cv_std",
        "status": "evaluated",
        "source": source,
        "n_train": 0,
        "n_val": 0,
        "best_params_json": "",
        **cv_stds,
    }
    oof_row = {
        "subset_order": subset.order,
        "subset_id": subset.subset_id,
        "subset_name": subset.subset_name,
        "feature_dims": feature_dims,
        "model": model_name,
        "task": task,
        "split": "oof_overall",
        "status": "evaluated",
        "source": source,
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "best_params_json": "",
        **oof_metrics,
    }
    all_rows = list(fold_records) + [cv_mean_row, cv_std_row, oof_row]

    matrix_row: dict[str, Any] = {
        "subset_order": subset.order,
        "subset_id": subset.subset_id,
        "subset_name": subset.subset_name,
        "feature_dims": feature_dims,
        "model": model_name,
        "task": task,
        "status": "evaluated",
        "source": source,
        "n_samples": int(len(y)),
        "runtime_sec": round(runtime_sec, 2),
        **oof_metrics,
        "cv_mean_primary": cv_means[primary_col],
        "cv_std_primary": cv_stds[primary_col],
    }
    for c in metric_cols:
        matrix_row[f"cv_mean_{c}"] = cv_means[c]
        matrix_row[f"cv_std_{c}"] = cv_stds[c]
    matrix_row["fold_params_json"] = json.dumps(
        {r["split"]: json.loads(r["best_params_json"]) for r in fold_records if r.get("best_params_json")}
    )

    return all_rows, matrix_row


def _build_not_applicable_result(
    subset: SubsetSpec, model_name: str, task: str, n_samples: int, reason: str
) -> dict[str, Any]:
    """Create standardized N/A checkpoint payload for incompatible model-subset pairs."""
    na_fold_rows = [
        {
            "subset_order": subset.order,
            "subset_id": subset.subset_id,
            "subset_name": subset.subset_name,
            "feature_dims": 0,
            "model": model_name,
            "task": task,
            "split": "oof_overall",
            "status": "not_applicable",
            "source": "not_applicable",
            "n_train": 0,
            "n_val": 0,
            "best_params_json": json.dumps({"reason": reason}),
        }
    ]
    matrix_row = {
        "subset_order": subset.order,
        "subset_id": subset.subset_id,
        "subset_name": subset.subset_name,
        "feature_dims": 0,
        "model": model_name,
        "task": task,
        "status": "not_applicable",
        "source": "not_applicable",
        "n_samples": n_samples,
        "runtime_sec": 0.0,
        "fold_params_json": json.dumps({"reason": reason}),
    }
    return {"fold_rows": na_fold_rows, "matrix_row": matrix_row}


def _try_reuse_baseline(
    subset: SubsetSpec,
    model_name: str,
    task: str,
    data: dict[str, Any],
) -> dict[str, Any] | None:
    """Reuse exact precomputed metrics for Subset 8 (DL/SVM/TWDTW) and Subset 10 (GBDTs)."""
    le: LabelEncoder = data["label_encoder"]
    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    # 1) Subset 8: rbf_svm, tempcnn, resnet1d, ltae from dl_svm_results.csv (+ oof parquets)
    if subset.subset_id == "08_s1_s2" and model_name in {"rbf_svm", "tempcnn", "resnet1d", "ltae"}:
        dl_csv = METRICS_DIR / "dl_svm_results.csv"
        oof_pq = METRICS_DIR / f"oof_{model_name}_{task}.parquet"
        if not (dl_csv.exists() and oof_pq.exists()):
            return None
        df = pd.read_csv(dl_csv)
        sub = df[(df["model"] == model_name) & (df["task"] == task)].copy()
        if len(sub) < N_FOLDS:
            return None
        oof_df = pd.read_parquet(oof_pq).sort_values("sample_id").reset_index(drop=True)
        assert (oof_df["sample_id"].to_numpy() == data["meta"]["sample_id"].to_numpy()).all()

        feature_dims = 155 if model_name == "rbf_svm" else N_STEPS * 5
        fold_records: list[dict[str, Any]] = []
        metric_keys = (
            [
                "f1_sugarcane",
                "pr_auc",
                "roc_auc",
                "precision",
                "recall",
                "balanced_accuracy",
                "accuracy",
                "mcc",
                "log_loss",
                "mandya_f1",
                "mandya_pr_auc",
                "mandya_roc_auc",
            ]
            if task == "binary"
            else [
                "macro_f1",
                "weighted_f1",
                "accuracy",
                "balanced_accuracy",
                "cohen_kappa",
                "log_loss",
                "roc_auc_ovr_macro",
                "sugarcane_f1",
                "mandya_macro_f1",
                "mandya_accuracy",
            ]
        )
        for f in range(N_FOLDS):
            row = sub[sub["split"] == f"fold_{f}"].iloc[0]
            fold_records.append(
                {
                    "subset_order": subset.order,
                    "subset_id": subset.subset_id,
                    "subset_name": subset.subset_name,
                    "feature_dims": feature_dims,
                    "model": model_name,
                    "task": task,
                    "split": f"fold_{f}",
                    "status": "evaluated",
                    "source": "reused_step5a",
                    "n_train": int(row["n_train"]),
                    "n_val": int(row["n_val"]),
                    "best_params_json": str(row["best_params_json"]),
                    **{k: float(row[k]) for k in metric_keys},
                }
            )
        oof_preds = oof_df["y_pred"].to_numpy(dtype=np.int64)
        if task == "binary":
            oof_probs = oof_df["pred_prob"].to_numpy(dtype=np.float32)
        else:
            oof_probs = oof_df[[f"prob_{c}" for c in le.classes_]].to_numpy(dtype=np.float32)

        fold_rows, matrix_row = _build_fold_and_summary_rows(
            subset=subset,
            model_name=model_name,
            task=task,
            feature_dims=feature_dims,
            y=y,
            is_mandya=is_mandya,
            sugarcane_idx=sugarcane_idx,
            oof_preds=oof_preds,
            oof_probs=oof_probs,
            fold_records=fold_records,
            runtime_sec=0.0,
            source="reused_step5a",
        )
        return {"fold_rows": fold_rows, "matrix_row": matrix_row}

    # 2) Subset 8: twdtw from twdtw_results.csv + twdtw_oof_predictions.csv
    if subset.subset_id == "08_s1_s2" and model_name == "twdtw":
        tw_csv = METRICS_DIR / "twdtw_results.csv"
        tw_oof_csv = METRICS_DIR / "twdtw_oof_predictions.csv"
        if not (tw_csv.exists() and tw_oof_csv.exists()):
            return None
        tw_res = pd.read_csv(tw_csv)
        oof_df = pd.read_csv(tw_oof_csv).sort_values("sample_id").reset_index(drop=True)
        assert (oof_df["sample_id"].to_numpy() == data["meta"]["sample_id"].to_numpy()).all()

        feature_dims = N_STEPS * 5
        cls_to_idx = {c: i for i, c in enumerate(le.classes_)}
        if task == "binary":
            oof_preds = oof_df["pred_is_sugarcane"].to_numpy(dtype=np.int64)
            oof_probs = oof_df["prob_sugarcane"].to_numpy(dtype=np.float32)
        else:
            oof_preds = oof_df["pred_crop"].map(cls_to_idx).to_numpy(dtype=np.int64)
            oof_probs = oof_df[[f"prob_{c}" for c in le.classes_]].to_numpy(dtype=np.float32)

        fold_records = []
        for f in range(N_FOLDS):
            tr_mask = folds != f
            te_mask = folds == f
            tw_row = tw_res[tw_res["eval_scope"] == f"fold_{f}"].iloc[0]
            if task == "binary":
                f_metrics = mod_dl.compute_binary_metrics(
                    y[te_mask], oof_probs[te_mask], is_mandya[te_mask], preds_override=oof_preds[te_mask]
                )
            else:
                f_metrics = mod_dl.compute_multiclass_metrics(
                    y[te_mask], oof_probs[te_mask], is_mandya[te_mask], sugarcane_idx, preds_override=oof_preds[te_mask]
                )
            meta_json = json.dumps(
                {
                    "alpha": float(tw_row["alpha"]),
                    "beta": float(tw_row["beta"]),
                    "tau_bin": round(float(tw_row["tau_bin"]), 5),
                    "tau_mc": round(float(tw_row["tau_mc"]), 5),
                }
            )
            fold_records.append(
                {
                    "subset_order": subset.order,
                    "subset_id": subset.subset_id,
                    "subset_name": subset.subset_name,
                    "feature_dims": feature_dims,
                    "model": "twdtw",
                    "task": task,
                    "split": f"fold_{f}",
                    "status": "evaluated",
                    "source": "reused_step5b",
                    "n_train": int(tr_mask.sum()),
                    "n_val": int(te_mask.sum()),
                    "best_params_json": meta_json,
                    **f_metrics,
                }
            )

        fold_rows, matrix_row = _build_fold_and_summary_rows(
            subset=subset,
            model_name="twdtw",
            task=task,
            feature_dims=feature_dims,
            y=y,
            is_mandya=is_mandya,
            sugarcane_idx=sugarcane_idx,
            oof_preds=oof_preds,
            oof_probs=oof_probs,
            fold_records=fold_records,
            runtime_sec=0.0,
            source="reused_step5b",
        )
        return {"fold_rows": fold_rows, "matrix_row": matrix_row}

    # 3) Subset 10: xgboost & lightgbm from prithvi_gbdt_results.csv + oof_prithvi_*.parquet
    if subset.subset_id == "10_prithvi_s1_s2" and model_name in {"xgboost", "lightgbm"}:
        gbdt_csv = METRICS_DIR / "prithvi_gbdt_results.csv"
        oof_pq = METRICS_DIR / f"oof_prithvi_{model_name}_{task}.parquet"
        if not (gbdt_csv.exists() and oof_pq.exists()):
            return None
        df = pd.read_csv(gbdt_csv)
        sub = df[(df["model"] == model_name) & (df["task"] == task)].copy()
        if len(sub) < N_FOLDS:
            return None
        oof_df = pd.read_parquet(oof_pq).sort_values("sample_id").reset_index(drop=True)
        assert (oof_df["sample_id"].to_numpy() == data["meta"]["sample_id"].to_numpy()).all()

        oof_preds = oof_df["y_pred"].to_numpy(dtype=np.int64)
        if task == "binary":
            oof_probs = oof_df["pred_prob"].to_numpy(dtype=np.float32)
        else:
            oof_probs = oof_df[[f"prob_{c}" for c in le.classes_]].to_numpy(dtype=np.float32)

        median_pca = int(np.median([int(sub[sub["split"] == f"fold_{f}"].iloc[0]["pca_components"]) for f in range(N_FOLDS)]))
        feature_dims = 155 + median_pca

        fold_records = []
        for f in range(N_FOLDS):
            tr_mask = folds != f
            te_mask = folds == f
            row = sub[sub["split"] == f"fold_{f}"].iloc[0]
            if task == "binary":
                f_metrics = mod_dl.compute_binary_metrics(
                    y[te_mask], oof_probs[te_mask], is_mandya[te_mask], preds_override=oof_preds[te_mask]
                )
            else:
                f_metrics = mod_dl.compute_multiclass_metrics(
                    y[te_mask], oof_probs[te_mask], is_mandya[te_mask], sugarcane_idx, preds_override=oof_preds[te_mask]
                )
            fold_records.append(
                {
                    "subset_order": subset.order,
                    "subset_id": subset.subset_id,
                    "subset_name": subset.subset_name,
                    "feature_dims": 155 + int(row["pca_components"]),
                    "model": model_name,
                    "task": task,
                    "split": f"fold_{f}",
                    "status": "evaluated",
                    "source": "reused_step4",
                    "n_train": int(row["n_train"]),
                    "n_val": int(row["n_val"]),
                    "best_params_json": str(row["best_params_json"]),
                    **f_metrics,
                }
            )

        fold_rows, matrix_row = _build_fold_and_summary_rows(
            subset=subset,
            model_name=model_name,
            task=task,
            feature_dims=feature_dims,
            y=y,
            is_mandya=is_mandya,
            sugarcane_idx=sugarcane_idx,
            oof_preds=oof_preds,
            oof_probs=oof_probs,
            fold_records=fold_records,
            runtime_sec=0.0,
            source="reused_step4",
        )
        return {"fold_rows": fold_rows, "matrix_row": matrix_row}

    return None


# ---------------------------------------------------------------------------
# Fixed-Hyperparameter Model Runners
# ---------------------------------------------------------------------------


def run_gbdt_experiment(
    subset: SubsetSpec,
    model_name: str,
    task: str,
    data: dict[str, Any],
    anc_mat: np.ndarray | None,
    pca_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None,
    xgb_device: str,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Run 5-fold LightGBM or XGBoost with fixed best hyperparameters & leak-free early stopping."""
    t0 = time.perf_counter()
    ts_df = data["ts_df"]
    ts_cols = _select_ts_columns(data["svm_cols"], subset.indices)
    X_ts = ts_df[ts_cols].to_numpy(dtype=np.float32) if ts_cols else None
    X_anc = anc_mat if subset.use_ancillary else None

    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    le: LabelEncoder = data["label_encoder"]
    n_classes = 2 if task == "binary" else len(le.classes_)
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    oof_probs = (
        np.zeros(len(y), dtype=np.float32)
        if task == "binary"
        else np.zeros((len(y), n_classes), dtype=np.float32)
    )
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_records: list[dict[str, Any]] = []

    for f in range(N_FOLDS):
        tr_mask = folds != f
        va_mask = folds == f
        y_tr, y_va = y[tr_mask], y[va_mask]

        # Single disjoint inner spatial fold purely for early_stopping_rounds=25 (zero hyperparameter tuning)
        val_fid = (f + 1) % N_FOLDS
        in_tr_mask = tr_mask & (folds != val_fid)
        in_va_mask = folds == val_fid

        p_in_tr = p_in_va = p_tr_full = p_va_full = None
        if subset.use_prithvi:
            assert pca_cache is not None
            p_tr_full, p_va_full = pca_cache[(f, FIXED_GBDT_PCA)]
            if not fast_mode:
                sc_in = StandardScaler()
                emb_in_tr = sc_in.fit_transform(data["X_emb"][in_tr_mask])
                emb_in_va = sc_in.transform(data["X_emb"][in_va_mask])
                pca_in = PCA(n_components=FIXED_GBDT_PCA, random_state=RANDOM_STATE)
                p_in_tr = pca_in.fit_transform(emb_in_tr).astype(np.float32)
                p_in_va = pca_in.transform(emb_in_va).astype(np.float32)

        X_tr_full, X_va_full = _assemble_tabular_splits(
            X_ts[tr_mask] if X_ts is not None else None,
            X_ts[va_mask] if X_ts is not None else None,
            p_tr_full,
            p_va_full,
            X_anc[tr_mask] if X_anc is not None else None,
            X_anc[va_mask] if X_anc is not None else None,
        )

        if task == "binary":
            spw_in = int((y[in_tr_mask] == 0).sum()) / max(1, int((y[in_tr_mask] == 1).sum()))
            spw_full = int((y_tr == 0).sum()) / max(1, int((y_tr == 1).sum()))
            sw_in = sw_full = None
        else:
            spw_in = spw_full = 1.0
            sw_in = compute_sample_weight("balanced", y[in_tr_mask])
            sw_full = compute_sample_weight("balanced", y_tr)

        if fast_mode:
            best_n_est = 120
            if model_name == "xgboost":
                final_params: dict[str, Any] = {
                    "n_estimators": 120,
                    "max_depth": 5,
                    "learning_rate": 0.08,
                    "subsample": 0.8,
                    "colsample_bytree": 0.7,
                    "tree_method": "hist",
                    "device": xgb_device,
                    "max_bin": 128,
                    "n_jobs": -1,
                    "random_state": RANDOM_STATE,
                }
                if task == "binary":
                    final_params.update({"objective": "binary:logistic", "scale_pos_weight": spw_full})
                else:
                    final_params.update({"objective": "multi:softprob", "num_class": n_classes})
                final_clf = xgb.XGBClassifier(**final_params)
                final_clf.fit(X_tr_full, y_tr, sample_weight=sw_full, verbose=False)
            else:
                final_params = {
                    "n_estimators": 120,
                    "max_depth": 5,
                    "num_leaves": 31,
                    "learning_rate": 0.08,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.7,
                    "max_bin": 127,
                    "class_weight": "balanced",
                    "n_jobs": -1,
                    "random_state": RANDOM_STATE,
                    "verbose": -1,
                }
                if task == "binary":
                    final_params.update({"objective": "binary"})
                else:
                    final_params.update({"objective": "multiclass", "num_class": n_classes})
                final_clf = lgb.LGBMClassifier(**final_params)
                final_clf.fit(X_tr_full, y_tr)
        else:
            X_in_tr, X_in_va = _assemble_tabular_splits(
                X_ts[in_tr_mask] if X_ts is not None else None,
                X_ts[in_va_mask] if X_ts is not None else None,
                p_in_tr,
                p_in_va,
                X_anc[in_tr_mask] if X_anc is not None else None,
                X_anc[in_va_mask] if X_anc is not None else None,
            )
            if model_name == "xgboost":
                probe_params: dict[str, Any] = {
                    "n_estimators": 300,
                    "max_depth": 6,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.7,
                    "tree_method": "hist",
                    "device": xgb_device,
                    "max_bin": 128,
                    "n_jobs": -1,
                    "early_stopping_rounds": 25,
                    "random_state": RANDOM_STATE,
                }
                if task == "binary":
                    probe_params.update(
                        {"objective": "binary:logistic", "eval_metric": "aucpr", "scale_pos_weight": spw_in}
                    )
                else:
                    probe_params.update(
                        {"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"}
                    )
                probe_clf = xgb.XGBClassifier(**probe_params)
                probe_clf.fit(
                    X_in_tr,
                    y[in_tr_mask],
                    sample_weight=sw_in,
                    eval_set=[(X_in_va, y[in_va_mask])],
                    verbose=False,
                )
                best_iter = getattr(probe_clf, "best_iteration", None)
                best_n_est = min(300, max(50, int(round((int(best_iter) + 1) * 1.1)))) if best_iter is not None else 250

                final_params = {
                    k: v for k, v in probe_params.items() if k not in {"early_stopping_rounds", "eval_metric"}
                }
                final_params["n_estimators"] = best_n_est
                if task == "binary":
                    final_params["scale_pos_weight"] = spw_full
                final_clf = xgb.XGBClassifier(**final_params)
                final_clf.fit(X_tr_full, y_tr, sample_weight=sw_full, verbose=False)
            else:
                probe_params = {
                    "n_estimators": 300,
                    "num_leaves": 31,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.7,
                    "max_bin": 127,
                    "class_weight": "balanced",
                    "n_jobs": -1,
                    "random_state": RANDOM_STATE,
                    "verbose": -1,
                }
                if task == "binary":
                    probe_params.update({"objective": "binary", "metric": "average_precision"})
                else:
                    probe_params.update({"objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss"})

                probe_clf = lgb.LGBMClassifier(**probe_params)
                probe_clf.fit(
                    X_in_tr,
                    y[in_tr_mask],
                    eval_set=[(X_in_va, y[in_va_mask])],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                best_iter = getattr(probe_clf, "best_iteration_", None)
                best_n_est = min(300, max(50, int(round(int(best_iter) * 1.1)))) if best_iter and best_iter > 0 else 250

                final_params = {k: v for k, v in probe_params.items() if k != "metric"}
                final_params["n_estimators"] = best_n_est
                final_clf = lgb.LGBMClassifier(**final_params)
                final_clf.fit(X_tr_full, y_tr)

        val_probs = final_clf.predict_proba(X_va_full)
        if task == "binary":
            p_pos = val_probs[:, 1].astype(np.float32)
            preds = (p_pos >= 0.5).astype(np.int64)
            oof_probs[va_mask] = p_pos
            oof_preds[va_mask] = preds
            f_metrics = mod_dl.compute_binary_metrics(y_va, p_pos, is_mandya[va_mask], preds_override=preds)
        else:
            preds = np.argmax(val_probs, axis=1).astype(np.int64)
            oof_probs[va_mask] = val_probs.astype(np.float32)
            oof_preds[va_mask] = preds
            f_metrics = mod_dl.compute_multiclass_metrics(
                y_va, val_probs, is_mandya[va_mask], sugarcane_idx, preds_override=preds
            )

        meta_params = {
            "pca_components": FIXED_GBDT_PCA if subset.use_prithvi else 0,
            "n_estimators": best_n_est,
            "learning_rate": 0.08 if fast_mode else 0.05,
            "max_depth": 5 if fast_mode else (6 if model_name == "xgboost" else -1),
            "num_leaves": 31 if model_name == "lightgbm" else None,
        }
        fold_records.append(
            {
                "subset_order": subset.order,
                "subset_id": subset.subset_id,
                "subset_name": subset.subset_name,
                "feature_dims": int(X_tr_full.shape[1]),
                "model": model_name,
                "task": task,
                "split": f"fold_{f}",
                "status": "evaluated",
                "source": "ablation_run",
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    feat_dims = int(fold_records[0]["feature_dims"])
    runtime_sec = time.perf_counter() - t0
    fold_rows, matrix_row = _build_fold_and_summary_rows(
        subset=subset,
        model_name=model_name,
        task=task,
        feature_dims=feat_dims,
        y=y,
        is_mandya=is_mandya,
        sugarcane_idx=sugarcane_idx,
        oof_preds=oof_preds,
        oof_probs=oof_probs,
        fold_records=fold_records,
        runtime_sec=runtime_sec,
    )
    return {"fold_rows": fold_rows, "matrix_row": matrix_row}


def run_rbf_svm_experiment(
    subset: SubsetSpec,
    task: str,
    data: dict[str, Any],
    anc_mat: np.ndarray | None,
    pca_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None,
) -> dict[str, Any]:
    """Run 5-fold StandardScaler + RBF-SVM with fixed Step 5A best C and gamma='scale'."""
    t0 = time.perf_counter()
    ts_df = data["ts_df"]
    ts_cols = _select_ts_columns(data["svm_cols"], subset.indices)
    X_ts = ts_df[ts_cols].to_numpy(dtype=np.float32) if ts_cols else None
    X_anc = anc_mat if subset.use_ancillary else None

    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    le: LabelEncoder = data["label_encoder"]
    n_classes = 2 if task == "binary" else len(le.classes_)
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    fixed_c = FIXED_SVM_C[task]
    fixed_gamma = FIXED_SVM_GAMMA

    oof_probs = (
        np.zeros(len(y), dtype=np.float32)
        if task == "binary"
        else np.zeros((len(y), n_classes), dtype=np.float32)
    )
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_records: list[dict[str, Any]] = []

    for f in range(N_FOLDS):
        tr_mask = folds != f
        va_mask = folds == f
        y_tr, y_va = y[tr_mask], y[va_mask]

        p_tr_full = p_va_full = None
        if subset.use_prithvi:
            assert pca_cache is not None
            p_tr_full, p_va_full = pca_cache[(f, FIXED_SVM_PCA)]
        X_tr_raw, X_va_raw = _assemble_tabular_splits(
            X_ts[tr_mask] if X_ts is not None else None,
            X_ts[va_mask] if X_ts is not None else None,
            p_tr_full,
            p_va_full,
            X_anc[tr_mask] if X_anc is not None else None,
            X_anc[va_mask] if X_anc is not None else None,
        )

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_va = scaler.transform(X_va_raw).astype(np.float32)

        base_svc = SVC(
            C=fixed_c,
            gamma=fixed_gamma,
            kernel="rbf",
            class_weight="balanced",
            cache_size=1000,
            random_state=RANDOM_STATE,
        )
        base_svc.fit(X_tr, y_tr)
        cal_svc = CalibratedClassifierCV(
            SVC(
                C=fixed_c,
                gamma=fixed_gamma,
                kernel="rbf",
                class_weight="balanced",
                cache_size=1000,
                random_state=RANDOM_STATE,
            ),
            cv=3,
            method="sigmoid",
            ensemble=False,
        )
        cal_svc.fit(X_tr, y_tr)
        val_probs = cal_svc.predict_proba(X_va).astype(np.float32)
        val_preds = base_svc.predict(X_va).astype(np.int64)

        if task == "binary":
            p_pos = val_probs[:, 1]
            oof_probs[va_mask] = p_pos
            oof_preds[va_mask] = val_preds
            f_metrics = mod_dl.compute_binary_metrics(
                y_va, p_pos, is_mandya[va_mask], preds_override=val_preds
            )
        else:
            oof_probs[va_mask] = val_probs
            oof_preds[va_mask] = val_preds
            f_metrics = mod_dl.compute_multiclass_metrics(
                y_va, val_probs, is_mandya[va_mask], sugarcane_idx, preds_override=val_preds
            )

        meta_params = {
            "C": fixed_c,
            "gamma": fixed_gamma,
            "prithvi_pca": FIXED_SVM_PCA if subset.use_prithvi else 0,
        }
        fold_records.append(
            {
                "subset_order": subset.order,
                "subset_id": subset.subset_id,
                "subset_name": subset.subset_name,
                "feature_dims": int(X_tr.shape[1]),
                "model": "rbf_svm",
                "task": task,
                "split": f"fold_{f}",
                "status": "evaluated",
                "source": "ablation_run",
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    feat_dims = int(fold_records[0]["feature_dims"])
    runtime_sec = time.perf_counter() - t0
    fold_rows, matrix_row = _build_fold_and_summary_rows(
        subset=subset,
        model_name="rbf_svm",
        task=task,
        feature_dims=feat_dims,
        y=y,
        is_mandya=is_mandya,
        sugarcane_idx=sugarcane_idx,
        oof_preds=oof_preds,
        oof_probs=oof_probs,
        fold_records=fold_records,
        runtime_sec=runtime_sec,
    )
    return {"fold_rows": fold_rows, "matrix_row": matrix_row}


def run_dl_experiment(
    subset: SubsetSpec,
    model_name: str,
    task: str,
    data: dict[str, Any],
    anc_mat: np.ndarray | None,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    inner_folds: int,
) -> dict[str, Any]:
    """Run 5-fold spatial CV for TempCNN / 1D-ResNet / L-TAE (native 1-8, late-fusion 10-11)."""
    if not subset.indices:
        return _build_not_applicable_result(
            subset=subset,
            model_name=model_name,
            task=task,
            n_samples=len(data["y_bin"]),
            reason="Temporal sequence model requires time-series channels; subset is static embeddings only.",
        )

    t0 = time.perf_counter()
    ch_pos = [INDEX_TO_POS[idx_name] for idx_name in subset.indices]
    X_seq = data["X_seq"][:, :, ch_pos]
    in_channels = X_seq.shape[2]

    X_emb = data["X_emb"] if subset.use_prithvi else None
    X_anc = anc_mat if subset.use_ancillary else None
    prithvi_dim = X_emb.shape[1] if X_emb is not None else 0
    anc_dim = X_anc.shape[1] if X_anc is not None else 0

    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    elapsed_days = data["elapsed_days"]
    le: LabelEncoder = data["label_encoder"]
    n_classes = 2 if task == "binary" else len(le.classes_)
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    oof_probs = (
        np.zeros(len(y), dtype=np.float32)
        if task == "binary"
        else np.zeros((len(y), n_classes), dtype=np.float32)
    )
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_records: list[dict[str, Any]] = []

    for f in range(N_FOLDS):
        tr_mask = folds != f
        te_mask = folds == f
        avail_inner = [(f + 1 + k) % N_FOLDS for k in range(inner_folds)]

        member_probs: list[np.ndarray] = []
        member_f1s: list[float] = []
        member_epochs: list[int] = []

        for m_idx, val_fid in enumerate(avail_inner):
            in_tr_mask = tr_mask & (folds != val_fid)
            in_va_mask = folds == val_fid

            X_seq_tr, X_seq_va, X_seq_te = mod_dl._standardize_seq_splits(
                X_seq[in_tr_mask], X_seq[in_va_mask], X_seq[te_mask]
            )

            static_tr_parts: list[np.ndarray] = []
            static_va_parts: list[np.ndarray] = []
            static_te_parts: list[np.ndarray] = []
            if X_emb is not None:
                e_tr, e_va, e_te = mod_dl._standardize_2d_splits(
                    X_emb[in_tr_mask], X_emb[in_va_mask], X_emb[te_mask]
                )
                static_tr_parts.append(e_tr)
                static_va_parts.append(e_va)
                static_te_parts.append(e_te)
            if X_anc is not None:
                a_tr_i, a_va_i, a_te_i = _impute_ancillary_splits(
                    X_anc[in_tr_mask], X_anc[in_va_mask], X_anc[te_mask]
                )
                a_tr, a_va, a_te = mod_dl._standardize_2d_splits(a_tr_i, a_va_i, a_te_i)
                static_tr_parts.append(a_tr)
                static_va_parts.append(a_va)
                static_te_parts.append(a_te)

            X_static_tr = np.hstack(static_tr_parts).astype(np.float32) if static_tr_parts else None
            X_static_va = np.hstack(static_va_parts).astype(np.float32) if static_va_parts else None
            X_static_te = np.hstack(static_te_parts).astype(np.float32) if static_te_parts else None

            te_probs, best_vf1, best_ep = _train_single_dl_split(
                model_name=model_name,
                task=task,
                in_channels=in_channels,
                n_classes=n_classes,
                X_seq_tr=X_seq_tr,
                X_static_tr=X_static_tr,
                y_tr=y[in_tr_mask],
                X_seq_va=X_seq_va,
                X_static_va=X_static_va,
                y_va=y[in_va_mask],
                X_seq_te=X_seq_te,
                X_static_te=X_static_te,
                prithvi_dim=prithvi_dim,
                anc_dim=anc_dim,
                elapsed_days=elapsed_days,
                device=device,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                seed=RANDOM_STATE + f * 100 + m_idx,
            )
            member_probs.append(te_probs)
            member_f1s.append(best_vf1)
            member_epochs.append(best_ep)

        ens_probs = np.mean(member_probs, axis=0).astype(np.float32)
        if task == "binary":
            p_pos = ens_probs[:, 1]
            preds = (p_pos >= 0.5).astype(np.int64)
            oof_probs[te_mask] = p_pos
            oof_preds[te_mask] = preds
            f_metrics = mod_dl.compute_binary_metrics(
                y[te_mask], p_pos, is_mandya[te_mask], preds_override=preds
            )
        else:
            preds = np.argmax(ens_probs, axis=1).astype(np.int64)
            oof_probs[te_mask] = ens_probs
            oof_preds[te_mask] = preds
            f_metrics = mod_dl.compute_multiclass_metrics(
                y[te_mask], ens_probs, is_mandya[te_mask], sugarcane_idx, preds_override=preds
            )

        meta_params = {
            "in_channels": in_channels,
            "prithvi_dim": prithvi_dim,
            "anc_dim": anc_dim,
            "inner_folds": len(avail_inner),
            "amp": device.type == "cuda",
            "mean_best_epoch": round(float(np.mean(member_epochs)), 1),
            "mean_inner_val_macro_f1": round(float(np.mean(member_f1s)), 5),
        }
        fold_records.append(
            {
                "subset_order": subset.order,
                "subset_id": subset.subset_id,
                "subset_name": subset.subset_name,
                "feature_dims": int(N_STEPS * in_channels + prithvi_dim + anc_dim),
                "model": model_name,
                "task": task,
                "split": f"fold_{f}",
                "status": "evaluated",
                "source": "ablation_run",
                "n_train": int(tr_mask.sum()),
                "n_val": int(te_mask.sum()),
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    feat_dims = int(N_STEPS * in_channels + prithvi_dim + anc_dim)
    runtime_sec = time.perf_counter() - t0
    fold_rows, matrix_row = _build_fold_and_summary_rows(
        subset=subset,
        model_name=model_name,
        task=task,
        feature_dims=feat_dims,
        y=y,
        is_mandya=is_mandya,
        sugarcane_idx=sugarcane_idx,
        oof_preds=oof_preds,
        oof_probs=oof_probs,
        fold_records=fold_records,
        runtime_sec=runtime_sec,
    )
    return {"fold_rows": fold_rows, "matrix_row": matrix_row}


def run_twdtw_experiment(
    subset: SubsetSpec,
    data: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Run Numba TWDTW from 06_run_twdtw.py with fixed best Step 5B (alpha=0.10, beta=45.0)."""
    if not subset.indices or subset.use_prithvi or subset.use_ancillary:
        n_samples = len(data["y_bin"])
        reason = "TWDTW requires temporal curve sequences only; static Prithvi/Ancillary embeddings have no time axis."
        return {
            "binary": _build_not_applicable_result(subset, "twdtw", "binary", n_samples, reason),
            "multiclass": _build_not_applicable_result(subset, "twdtw", "multiclass", n_samples, reason),
        }

    t0 = time.perf_counter()
    ch_pos = [INDEX_TO_POS[idx_name] for idx_name in subset.indices]
    X = data["X_seq"][:, :, ch_pos].astype(np.float64)
    elapsed_days = data["elapsed_days"].astype(np.float64)

    y_bin = data["y_bin"]
    y_mc = data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    le: LabelEncoder = data["label_encoder"]
    n_classes = len(le.classes_)
    sc_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])

    alpha = FIXED_TWDTW_ALPHA
    beta = FIXED_TWDTW_BETA
    time_weights = mod_tw.compute_logistic_time_weights(elapsed_days, alpha, beta)

    oof_prob_sc = np.empty(len(y_bin), dtype=np.float32)
    oof_pred_bin = np.empty(len(y_bin), dtype=np.int64)
    oof_probs_mc = np.empty((len(y_mc), n_classes), dtype=np.float32)
    oof_pred_mc = np.empty(len(y_mc), dtype=np.int64)

    fold_records_bin: list[dict[str, Any]] = []
    fold_records_mc: list[dict[str, Any]] = []
    feat_dims = int(N_STEPS * X.shape[2])

    for f in range(N_FOLDS):
        tr_mask = folds != f
        te_mask = folds == f

        # Fit z-score stats & templates strictly on outer training fold (no inner alpha/beta grid search)
        mu_tr, sd_tr, templates = mod_tw.fit_standardizer_and_templates(
            X[tr_mask], y_mc[tr_mask], n_classes
        )
        X_tr_z = mod_tw.apply_zscore(X[tr_mask], mu_tr, sd_tr)
        X_test_z = mod_tw.apply_zscore(X[te_mask], mu_tr, sd_tr)

        # Calibrate softmax temperature strictly on training-fold distances
        tr_dists = mod_tw.compute_twdtw_distance_matrix(X_tr_z, templates, time_weights)
        tr_d_sc, tr_d_non_sc, _ = mod_tw.split_binary_distances(tr_dists, sc_idx)
        tau_bin = mod_tw._optimize_temperature(np.column_stack([tr_d_non_sc, tr_d_sc]), y_bin[tr_mask])
        tau_mc = mod_tw._optimize_temperature(tr_dists, y_mc[tr_mask])

        test_dists = mod_tw.compute_twdtw_distance_matrix(X_test_z, templates, time_weights)
        d_sc, d_non_sc, _ = mod_tw.split_binary_distances(test_dists, sc_idx)
        d_bin_pair = np.column_stack([d_non_sc, d_sc])
        prob_sc = mod_tw.softmax_negative_distances(d_bin_pair, tau_bin)[:, 1].astype(np.float32)
        probs_mc = mod_tw.softmax_negative_distances(test_dists, tau_mc).astype(np.float32)
        pred_bin = (d_sc < d_non_sc).astype(np.int64)
        pred_mc = np.argmin(test_dists, axis=1).astype(np.int64)

        oof_prob_sc[te_mask] = prob_sc
        oof_pred_bin[te_mask] = pred_bin
        oof_probs_mc[te_mask] = probs_mc
        oof_pred_mc[te_mask] = pred_mc

        bin_metrics = mod_dl.compute_binary_metrics(
            y_bin[te_mask], prob_sc, is_mandya[te_mask], preds_override=pred_bin
        )
        mc_metrics = mod_dl.compute_multiclass_metrics(
            y_mc[te_mask], probs_mc, is_mandya[te_mask], sc_idx, preds_override=pred_mc
        )
        meta_json = json.dumps(
            {
                "alpha": alpha,
                "beta": beta,
                "tau_bin": round(tau_bin, 5),
                "tau_mc": round(tau_mc, 5),
            }
        )

        fold_records_bin.append(
            {
                "subset_order": subset.order,
                "subset_id": subset.subset_id,
                "subset_name": subset.subset_name,
                "feature_dims": feat_dims,
                "model": "twdtw",
                "task": "binary",
                "split": f"fold_{f}",
                "status": "evaluated",
                "source": "ablation_run",
                "n_train": int(tr_mask.sum()),
                "n_val": int(te_mask.sum()),
                "best_params_json": meta_json,
                **bin_metrics,
            }
        )
        fold_records_mc.append(
            {
                "subset_order": subset.order,
                "subset_id": subset.subset_id,
                "subset_name": subset.subset_name,
                "feature_dims": feat_dims,
                "model": "twdtw",
                "task": "multiclass",
                "split": f"fold_{f}",
                "status": "evaluated",
                "source": "ablation_run",
                "n_train": int(tr_mask.sum()),
                "n_val": int(te_mask.sum()),
                "best_params_json": meta_json,
                **mc_metrics,
            }
        )

    runtime_sec = time.perf_counter() - t0
    bin_fold_rows, bin_mat_row = _build_fold_and_summary_rows(
        subset=subset,
        model_name="twdtw",
        task="binary",
        feature_dims=feat_dims,
        y=y_bin,
        is_mandya=is_mandya,
        sugarcane_idx=1,
        oof_preds=oof_pred_bin,
        oof_probs=oof_prob_sc,
        fold_records=fold_records_bin,
        runtime_sec=runtime_sec,
    )
    mc_fold_rows, mc_mat_row = _build_fold_and_summary_rows(
        subset=subset,
        model_name="twdtw",
        task="multiclass",
        feature_dims=feat_dims,
        y=y_mc,
        is_mandya=is_mandya,
        sugarcane_idx=sc_idx,
        oof_preds=oof_pred_mc,
        oof_probs=oof_probs_mc,
        fold_records=fold_records_mc,
        runtime_sec=runtime_sec,
    )
    return {
        "binary": {"fold_rows": bin_fold_rows, "matrix_row": bin_mat_row},
        "multiclass": {"fold_rows": mc_fold_rows, "matrix_row": mc_mat_row},
    }


# ---------------------------------------------------------------------------
# Aggregation, Progress Logging & CLI
# ---------------------------------------------------------------------------


def _aggregate_checkpoints(
    ckpt_dir: Path, fill_missing_as_skipped: bool = False, n_samples: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all saved ablation checkpoint JSONs into ordered matrix & fold DataFrames."""
    matrix_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for subset in FEATURE_SUBSETS:
        for model_name in ALL_MODELS:
            for task in ALL_TASKS:
                p = ckpt_dir / f"{subset.subset_id}__{model_name}__{task}.json"
                if p.exists():
                    with p.open("r", encoding="utf-8") as fp:
                        payload = json.load(fp)
                    mr = dict(payload["matrix_row"])
                    mr.setdefault("source", "ablation_run" if mr.get("status") == "evaluated" else "not_applicable")
                    matrix_rows.append(mr)
                    for fr in payload["fold_rows"]:
                        fr_copy = dict(fr)
                        fr_copy.setdefault("source", mr["source"])
                        fold_rows.append(fr_copy)
                elif fill_missing_as_skipped:
                    is_na_pair = (model_name == "twdtw" and ((not subset.indices) or subset.use_prithvi or subset.use_ancillary)) or (
                        model_name in DL_MODELS and (not subset.indices)
                    )
                    status_val = "not_applicable" if is_na_pair else "skipped_fast_mode"
                    reason = "Non-temporal subset" if is_na_pair else "Skipped in --fast-complete mode"
                    na_payload = _build_not_applicable_result(subset, model_name, task, n_samples, reason)
                    na_payload["matrix_row"]["status"] = status_val
                    na_payload["matrix_row"]["source"] = status_val
                    na_payload["fold_rows"][0]["status"] = status_val
                    na_payload["fold_rows"][0]["source"] = status_val
                    matrix_rows.append(na_payload["matrix_row"])
                    fold_rows.extend(na_payload["fold_rows"])

    matrix_df = pd.DataFrame(matrix_rows)
    folds_df = pd.DataFrame(fold_rows)

    if not matrix_df.empty:
        model_rank = {m: i for i, m in enumerate(ALL_MODELS)}
        task_rank = {t: i for i, t in enumerate(ALL_TASKS)}
        matrix_df = (
            matrix_df.assign(
                _m=matrix_df["model"].map(model_rank),
                _t=matrix_df["task"].map(task_rank),
            )
            .sort_values(["_t", "subset_order", "_m"])
            .drop(columns=["_m", "_t"])
            .reset_index(drop=True)
        )
    if not folds_df.empty:
        model_rank = {m: i for i, m in enumerate(ALL_MODELS)}
        task_rank = {t: i for i, t in enumerate(ALL_TASKS)}
        folds_df = (
            folds_df.assign(
                _m=folds_df["model"].map(model_rank),
                _t=folds_df["task"].map(task_rank),
            )
            .sort_values(["_t", "subset_order", "_m"])
            .drop(columns=["_m", "_t"])
            .reset_index(drop=True)
        )
    return matrix_df, folds_df


def _save_outputs(
    ckpt_dir: Path,
    output_csv: Path,
    folds_csv: Path,
    fill_missing_as_skipped: bool = False,
    n_samples: int = 0,
) -> pd.DataFrame:
    """Persist aggregated feature_ablation_matrix.csv and feature_ablation_folds.csv."""
    matrix_df, folds_df = _aggregate_checkpoints(
        ckpt_dir, fill_missing_as_skipped=fill_missing_as_skipped, n_samples=n_samples
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not matrix_df.empty:
        matrix_df.to_csv(output_csv, index=False)
    if not folds_df.empty:
        folds_df.to_csv(folds_csv, index=False)
    return matrix_df


def _format_cell_summary(mr: dict[str, Any], task: str) -> str:
    """Format concise metric summary string for progress logs."""
    if mr["status"] != "evaluated":
        return "SKIPPED (NaN)" if mr["status"] == "skipped_fast_mode" else "N/A"
    src_tag = f"[{mr.get('source', 'run')}] " if mr.get("source", "ablation_run") != "ablation_run" else ""
    if task == "binary":
        return f"{src_tag}PR-AUC={mr['pr_auc']:.4f} F1={mr['f1_sugarcane']:.4f} ROC={mr['roc_auc']:.4f}"
    return f"{src_tag}MacroF1={mr['macro_f1']:.4f} Acc={mr['accuracy']:.4f} SC_F1={mr['sugarcane_f1']:.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 7-model x 11-subset systematic feature ablation (Binary & Multi-class)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        help="Models to evaluate (default: all 7).",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=[s.subset_id for s in FEATURE_SUBSETS],
        default=[s.subset_id for s in FEATURE_SUBSETS],
        help="Subset IDs to evaluate (default: all 11).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=ALL_TASKS,
        help="Tasks to evaluate (default: binary multiclass).",
    )
    parser.add_argument(
        "--xgb-device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="XGBoost hist device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--dl-inner-folds",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Disjoint inner spatial val folds per outer fold for DL early stopping (default: 1).",
    )
    parser.add_argument("--dl-epochs", type=int, default=35, help="Max DL epochs (default: 35).")
    parser.add_argument("--dl-patience", type=int, default=7, help="DL early stopping patience (default: 7).")
    parser.add_argument("--dl-batch-size", type=int, default=256, help="DL batch size (default: 256).")
    parser.add_argument("--dl-lr", type=float, default=1e-3, help="DL AdamW learning rate (default: 1e-3).")
    parser.add_argument(
        "--no-reuse-baselines",
        action="store_true",
        help="Force retraining instead of reusing Step 4/5A/5B CSV baselines for Subsets 8 & 10.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip (subset, model, task) pairs that already have saved checkpoints.",
    )
    parser.add_argument(
        "--fast-complete",
        action="store_true",
        help="Fast completion: run only missing LightGBM/XGBoost (120 trees, depth=5, lr=0.08) + reuse baselines, mark unrun non-GBDT cells NaN.",
    )
    parser.add_argument(
        "--rebuild-ancillary",
        action="store_true",
        help="Force recomputation of data/processed/ancillary_features.parquet from data/raw/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = METRICS_DIR / "_ckpt_ablation"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    output_csv = METRICS_DIR / "feature_ablation_matrix.csv"
    folds_csv = METRICS_DIR / "feature_ablation_folds.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.2f} GB VRAM) | FP16 AMP enabled", flush=True)

    data = mod_dl.load_aligned_datasets(PROCESSED_DIR)
    ts_df = pd.read_parquet(PROCESSED_DIR / "gt_timeseries.parquet").sort_values("sample_id").reset_index(drop=True)
    assert (ts_df["sample_id"].to_numpy() == data["meta"]["sample_id"].to_numpy()).all()
    data["ts_df"] = ts_df

    anc_df, anc_cols = load_or_build_ancillary_features(PROCESSED_DIR, rebuild=args.rebuild_ancillary)
    assert (anc_df["sample_id"].to_numpy() == data["meta"]["sample_id"].to_numpy()).all()
    anc_mat = anc_df[anc_cols].to_numpy(dtype=np.float32)

    print(
        f"Aligned samples: N={len(data['y_bin'])} | S1+S2 seq={data['X_seq'].shape} | "
        f"Prithvi={data['X_emb'].shape} | Ancillary={anc_mat.shape} | "
        f"Crops={len(data['label_encoder'].classes_)}",
        flush=True,
    )

    selected_subsets = [SUBSET_BY_ID[sid] for sid in args.subsets]
    needs_pca = any(s.use_prithvi for s in selected_subsets) and bool(
        set(args.models) & {"lightgbm", "xgboost", "rbf_svm"}
    )
    pca_cache = (
        build_outer_pca_cache(X_emb=data["X_emb"], folds=data["folds"])
        if needs_pca
        else None
    )

    # Pre-count total and runnable (non-cached, non-reused, non-N/A) cells for accurate ETA
    total_cells = len(selected_subsets) * len(args.models) * len(args.tasks)

    def _is_reusable(s: SubsetSpec, m: str) -> bool:
        if args.no_reuse_baselines:
            return False
        return (s.subset_id == "08_s1_s2" and m in {"rbf_svm", "tempcnn", "resnet1d", "ltae", "twdtw"}) or (
            s.subset_id == "10_prithvi_s1_s2" and m in {"xgboost", "lightgbm"}
        )

    def _is_na(s: SubsetSpec, m: str) -> bool:
        if m == "twdtw":
            return (not s.indices) or s.use_prithvi or s.use_ancillary
        if m in DL_MODELS:
            return not s.indices
        return False

    def _is_fast_skipped(s: SubsetSpec, m: str) -> bool:
        return args.fast_complete and (m not in {"lightgbm", "xgboost"})

    est_train_total = 0
    for s in selected_subsets:
        for m in args.models:
            if m == "twdtw":
                need_tw = any(
                    not (args.skip_existing and (ckpt_dir / f"{s.subset_id}__twdtw__{t}.json").exists())
                    and not _is_reusable(s, "twdtw")
                    and not _is_na(s, "twdtw")
                    and not _is_fast_skipped(s, "twdtw")
                    for t in args.tasks
                )
                if need_tw:
                    est_train_total += 1
            else:
                for t in args.tasks:
                    p = ckpt_dir / f"{s.subset_id}__{m}__{t}.json"
                    if (
                        not (args.skip_existing and p.exists())
                        and not _is_reusable(s, m)
                        and not _is_na(s, m)
                        and not _is_fast_skipped(s, m)
                    ):
                        est_train_total += 1

    print(
        f"Experiment grid: {total_cells} total cells | {est_train_total} trainable runs remaining "
        f"(after cached checkpoints, baseline reuse & N/A cells)",
        flush=True,
    )

    run_start = time.perf_counter()
    cell_idx = 0
    trained_done = 0
    trained_time_sum = 0.0

    def _log_progress(s: SubsetSpec, m: str, t: str, mr: dict[str, Any], cell_sec: float, note: str = "") -> None:
        nonlocal cell_idx
        cell_idx += 1
        elapsed_m = (time.perf_counter() - run_start) / 60.0
        rem_runs = max(0, est_train_total - trained_done)
        if trained_done > 0:
            avg_run_sec = trained_time_sum / trained_done
            eta_str = f"{(rem_runs * avg_run_sec) / 60.0:.1f}m"
        else:
            eta_str = "calc..."
        pct = 100.0 * cell_idx / total_cells
        summary = note if note else _format_cell_summary(mr, t)
        print(
            f"  [{cell_idx:3d}/{total_cells} | {pct:5.1f}%] "
            f"{s.subset_id:24s} | {m:9s} | {t:10s} | {summary} | "
            f"{cell_sec:5.1f}s | elapsed={elapsed_m:4.1f}m | ETA={eta_str}",
            flush=True,
        )

    for subset in selected_subsets:
        print(f"\n================ [{subset.order:02d}/11] {subset.subset_name} ================", flush=True)

        # TWDTW runs binary & multiclass jointly when active
        if "twdtw" in args.models:
            reused_map: dict[str, dict[str, Any]] = {}
            need_run = False
            for t in args.tasks:
                p = ckpt_dir / f"{subset.subset_id}__twdtw__{t}.json"
                if args.skip_existing and p.exists():
                    with p.open("r", encoding="utf-8") as fp:
                        reused_map[t] = json.load(fp)
                elif not args.no_reuse_baselines:
                    reused = _try_reuse_baseline(subset, "twdtw", t, data)
                    if reused is not None:
                        with p.open("w", encoding="utf-8") as fp:
                            json.dump(reused, fp, indent=2)
                        reused_map[t] = reused
                    else:
                        need_run = True
                else:
                    need_run = True

            if need_run:
                if _is_fast_skipped(subset, "twdtw"):
                    reason = (
                        "TWDTW N/A on non-temporal subset"
                        if _is_na(subset, "twdtw")
                        else "Skipped in --fast-complete mode (unrun non-GBDT cell)"
                    )
                    for t in args.tasks:
                        p = ckpt_dir / f"{subset.subset_id}__twdtw__{t}.json"
                        if p.exists():
                            with p.open("r", encoding="utf-8") as fp:
                                row_obj = json.load(fp)["matrix_row"]
                        else:
                            tmp = _build_not_applicable_result(subset, "twdtw", t, len(data["y_bin"]), reason)
                            if not _is_na(subset, "twdtw"):
                                tmp["matrix_row"]["status"] = "skipped_fast_mode"
                                tmp["matrix_row"]["source"] = "skipped_fast_mode"
                            row_obj = tmp["matrix_row"]
                        _log_progress(subset, "twdtw", t, row_obj, 0.0)
                else:
                    t_tw0 = time.perf_counter()
                    tw_res = run_twdtw_experiment(subset, data)
                    tw_elapsed = time.perf_counter() - t_tw0
                    was_na = _is_na(subset, "twdtw")
                    if not was_na:
                        trained_done += 1
                        trained_time_sum += tw_elapsed
                    for t in args.tasks:
                        p = ckpt_dir / f"{subset.subset_id}__twdtw__{t}.json"
                        with p.open("w", encoding="utf-8") as fp:
                            json.dump(tw_res[t], fp, indent=2)
                        _log_progress(subset, "twdtw", t, tw_res[t]["matrix_row"], tw_elapsed if not was_na else 0.0)
            else:
                for t in args.tasks:
                    _log_progress(subset, "twdtw", t, reused_map[t]["matrix_row"], 0.0)

        for model_name in args.models:
            if model_name == "twdtw":
                continue
            for task in args.tasks:
                ckpt_path = ckpt_dir / f"{subset.subset_id}__{model_name}__{task}.json"
                if args.skip_existing and ckpt_path.exists():
                    with ckpt_path.open("r", encoding="utf-8") as fp:
                        cached_payload = json.load(fp)
                    _log_progress(subset, model_name, task, cached_payload["matrix_row"], 0.0)
                    continue

                if not args.no_reuse_baselines:
                    reused_payload = _try_reuse_baseline(subset, model_name, task, data)
                    if reused_payload is not None:
                        with ckpt_path.open("w", encoding="utf-8") as fp:
                            json.dump(reused_payload, fp, indent=2)
                        _log_progress(subset, model_name, task, reused_payload["matrix_row"], 0.0)
                        continue

                if _is_fast_skipped(subset, model_name):
                    reason = (
                        "Temporal DL N/A on static Prithvi subset"
                        if _is_na(subset, model_name)
                        else "Skipped in --fast-complete mode (unrun non-GBDT cell)"
                    )
                    payload = _build_not_applicable_result(subset, model_name, task, len(data["y_bin"]), reason)
                    if not _is_na(subset, model_name):
                        payload["matrix_row"]["status"] = "skipped_fast_mode"
                        payload["matrix_row"]["source"] = "skipped_fast_mode"
                    _log_progress(subset, model_name, task, payload["matrix_row"], 0.0)
                    continue

                t_cell0 = time.perf_counter()
                if model_name in {"lightgbm", "xgboost"}:
                    xgb_dev = "cpu" if args.fast_complete else args.xgb_device
                    payload = run_gbdt_experiment(
                        subset=subset,
                        model_name=model_name,
                        task=task,
                        data=data,
                        anc_mat=anc_mat,
                        pca_cache=pca_cache,
                        xgb_device=xgb_dev,
                        fast_mode=args.fast_complete,
                    )
                elif model_name == "rbf_svm":
                    payload = run_rbf_svm_experiment(
                        subset=subset,
                        task=task,
                        data=data,
                        anc_mat=anc_mat,
                        pca_cache=pca_cache,
                    )
                elif model_name in DL_MODELS:
                    payload = run_dl_experiment(
                        subset=subset,
                        model_name=model_name,
                        task=task,
                        data=data,
                        anc_mat=anc_mat,
                        device=device,
                        epochs=args.dl_epochs,
                        patience=args.dl_patience,
                        batch_size=args.dl_batch_size,
                        lr=args.dl_lr,
                        inner_folds=args.dl_inner_folds,
                    )
                else:
                    raise ValueError(f"Unknown model: {model_name}")

                cell_sec = time.perf_counter() - t_cell0
                with ckpt_path.open("w", encoding="utf-8") as fp:
                    json.dump(payload, fp, indent=2)

                mr = payload["matrix_row"]
                if mr["status"] == "evaluated":
                    trained_done += 1
                    trained_time_sum += cell_sec
                _log_progress(subset, model_name, task, mr, cell_sec)

        _save_outputs(
            ckpt_dir,
            output_csv,
            folds_csv,
            fill_missing_as_skipped=args.fast_complete,
            n_samples=len(data["y_bin"]),
        )

    matrix_df = _save_outputs(
        ckpt_dir,
        output_csv,
        folds_csv,
        fill_missing_as_skipped=args.fast_complete,
        n_samples=len(data["y_bin"]),
    )
    total_min = (time.perf_counter() - run_start) / 60.0
    print(f"\nCompleted in {total_min:.2f} min | Saved {len(matrix_df)} rows -> {output_csv}", flush=True)
    print(f"Saved fold-level records -> {folds_csv}", flush=True)

    for task, metric_col in [("binary", "pr_auc"), ("multiclass", "macro_f1")]:
        sub = matrix_df[(matrix_df["task"] == task) & (matrix_df["status"] == "evaluated")]
        if sub.empty:
            continue
        piv = sub.pivot(index="subset_name", columns="model", values=metric_col)
        order_names = [s.subset_name for s in FEATURE_SUBSETS if s.subset_name in piv.index]
        cols_order = [m for m in ALL_MODELS if m in piv.columns]
        print(f"\n=== ABLATION MATRIX ({task.upper()} OOF {metric_col}) ===")
        print(piv.loc[order_names, cols_order].to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
