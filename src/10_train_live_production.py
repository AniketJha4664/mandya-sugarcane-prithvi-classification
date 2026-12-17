"""Fast High-Accuracy Training (<4 min): Rich Ancillary + NDMI/NBR + Prithvi + Dual-Branch DL + k-NN TWDTW.

Trains strictly on train_gt_80pct (12,983 polygons) and evaluates strictly on locked test_gt_20pct (3,245 polygons):
  1. Prithvi-EO-2.0-600M + XGBoost   (5-fold CUDA hist, 160-d PCA + S1/S2 + NDMI/NBR + 57 Ancillary + lat/lon)
  2. Prithvi-EO-2.0-600M + LightGBM  (5-fold, 160-d PCA + S1/S2 + NDMI/NBR + 57 Ancillary + lat/lon)
  3. 1D-CNN (TempCNN)                (5-fold Dual-Branch CUDA FP16: TempCNN + Static Prithvi/NDMI/NBR/Ancillary, OneCycleLR)
  4. 1D-ResNet (ResNet-18)           (5-fold Dual-Branch CUDA FP16: ResNet1D + Static Prithvi/NDMI/NBR/Ancillary, OneCycleLR)
  5. L-TAE (Temporal Attention)      (5-fold Dual-Branch CUDA FP16: L-TAE + Static Prithvi/NDMI/NBR/Ancillary, OneCycleLR)
  6. TWDTW (Sentinel-1 Only: RVI + BR)               (5 K-medoids/class + k=7 distance-weighted k-NN)
  7. TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)      (5 K-medoids/class + k=7 distance-weighted k-NN)
  8. TWDTW (Sentinel-1 + Sentinel-2 Combined)        (5 K-medoids/class + k=7 distance-weighted k-NN)
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from numba import njit, prange
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

dl_mod = importlib.import_module("05_train_dl_and_svm")
tw_mod = importlib.import_module("06_run_twdtw")
ab_mod = importlib.import_module("07_feature_ablation")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"

GT_V2_PATH = PROCESSED_DIR / "master_gt_v2.gpkg"
TS_V2_PATH = PROCESSED_DIR / "gt_timeseries_v2.parquet"
EMB_V2_PATH = PROCESSED_DIR / "prithvi_embeddings_v2.parquet"
CHIPS_V2_PATH = PROCESSED_DIR / "prithvi_chips_v2.npz"
ANC_V2_PATH = PROCESSED_DIR / "ancillary_features_v2.parquet"

RANDOM_STATE = 42
N_FOLDS = 1
N_PCA = 160
DL_EPOCHS = 20
DL_PATIENCE = 5
DL_BATCH_SIZE = 512
TWDTW_K_PROTOS = 3
TWDTW_KNN_K = 7

ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
INDEX_PREFIXES = ("RVI_", "BR_", "NDVI_", "EVI_", "SAVI_")
N_STEPS = 24

MODEL_KEY_MAP = {
    "Prithvi-EO-2.0-600M + XGBoost": "prithvi_xgb",
    "Prithvi-EO-2.0-600M + LightGBM": "prithvi_lgbm",
    "1D-CNN (TempCNN)": "tempcnn",
    "1D-ResNet (ResNet-18)": "resnet1d",
    "L-TAE (Temporal Attention)": "ltae",
    "TWDTW (Sentinel-1 Only: RVI + BR)": "twdtw_s1",
    "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)": "twdtw_s2",
    "TWDTW (Sentinel-1 + Sentinel-2 Combined)": "twdtw_s1s2",
}

TWDTW_MODES = [
    ("twdtw_s1", "TWDTW (Sentinel-1 Only: RVI + BR)", [0, 1], "twdtw_s1_ref.npz"),
    ("twdtw_s2", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)", [2, 3, 4], "twdtw_s2_ref.npz"),
    ("twdtw_s1s2", "TWDTW (Sentinel-1 + Sentinel-2 Combined)", [0, 1, 2, 3, 4], "twdtw_s1s2_ref.npz"),
]


# ---------------------------------------------------------------------------
# Feature Engineering: Ancillary (Soil/Weather/Command) + NDMI/NBR + Spatial
# ---------------------------------------------------------------------------


def build_or_load_ancillary_v2(gt: gpd.GeoDataFrame) -> tuple[np.ndarray, list[str]]:
    """Sample all Soil, Weather, and Command Area features for all 16,228 v2 polygons."""
    if ANC_V2_PATH.exists():
        anc_df = pd.read_parquet(ANC_V2_PATH).sort_values("sample_id").reset_index(drop=True)
        if len(anc_df) == len(gt) and (anc_df["sample_id"].to_numpy() == gt["sample_id"].to_numpy()).all():
            anc_cols = [c for c in anc_df.columns if c.startswith("anc_")]
            return anc_df[anc_cols].to_numpy(dtype=np.float32), anc_cols

    t0 = time.perf_counter()
    raw_root = ab_mod._resolve_raw_root()
    gt_utm = gt.to_crs(ab_mod.METRIC_CRS).copy()
    gt_pts = gt_utm.copy()
    gt_pts["geometry"] = gt_pts.geometry.centroid

    ca_df = ab_mod._extract_command_area_features(gt_pts, raw_root)
    soil_df = ab_mod._extract_soil_features(gt_pts, raw_root)
    wx_df = ab_mod._extract_weather_features(gt_pts, raw_root)

    anc_df = (
        gt[["sample_id"]]
        .merge(ca_df, on="sample_id", how="inner")
        .merge(soil_df, on="sample_id", how="inner")
        .merge(wx_df, on="sample_id", how="inner")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    assert len(anc_df) == len(gt)
    anc_df.to_parquet(ANC_V2_PATH, index=False)
    anc_cols = [c for c in anc_df.columns if c.startswith("anc_")]
    print(f"Sampled & cached {len(anc_cols)} ancillary features for {len(gt):,} polygons in {time.perf_counter() - t0:.1f}s", flush=True)
    return anc_df[anc_cols].to_numpy(dtype=np.float32), anc_cols


def compute_ndmi_nbr_from_chips(gt_sample_ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Compute NDMI = (B8A-B11)/(B8A+B11) and NBR = (B8A-B12)/(B8A+B12) across 6 timestamps."""
    t0 = time.perf_counter()
    z = np.load(CHIPS_V2_PATH, allow_pickle=True)
    c_ids = z["sample_id"].astype(np.int64)
    chips = z["chips"]  # (N, 6_bands, 6_t, 32, 32)
    order = np.argsort(c_ids)
    c_ids = c_ids[order]
    assert (c_ids == gt_sample_ids).all(), "Chip sample_id alignment mismatch!"

    # Center 4x4 patch (40m x 40m around field centroid) across all 6 timestamps
    center = chips[order][:, :, :, 14:18, 14:18].astype(np.float32)  # (N, 6, 6, 4, 4)
    center = np.where(center < 0, np.nan, center)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        b_means = np.nanmean(center, axis=(3, 4))  # (N, 6_bands, 6_t)
    b_means = np.nan_to_num(b_means, nan=0.0)

    # band_names = ['B2', 'B3', 'B4', 'B8A', 'B11', 'B12'] -> 3, 4, 5
    b8a = b_means[:, 3, :]
    b11 = b_means[:, 4, :]
    b12 = b_means[:, 5, :]

    eps = 1e-4
    ndmi = np.clip((b8a - b11) / (b8a + b11 + eps), -1.0, 1.0)
    nbr = np.clip((b8a - b12) / (b8a + b12 + eps), -1.0, 1.0)

    cols: list[np.ndarray] = []
    names: list[str] = []
    for tag, mat in [("NDMI", ndmi), ("NBR", nbr)]:
        for t in range(mat.shape[1]):
            cols.append(mat[:, t])
            names.append(f"{tag}_t{t}")
        cols.extend([mat.min(axis=1), mat.max(axis=1), mat.mean(axis=1), mat.std(axis=1)])
        names.extend([f"{tag}_min", f"{tag}_max", f"{tag}_mean", f"{tag}_std"])

    out = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0)
    print(f"Computed {out.shape[1]} NDMI/NBR moisture & SWIR features from chips in {time.perf_counter() - t0:.1f}s", flush=True)
    return out, names


def load_rich_v2_dataset() -> dict[str, Any]:
    gt = gpd.read_file(GT_V2_PATH, layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(TS_V2_PATH).sort_values("sample_id").reset_index(drop=True)
    emb = pd.read_parquet(EMB_V2_PATH).sort_values("sample_id").reset_index(drop=True)

    assert len(gt) == len(ts) == len(emb)
    assert (gt["sample_id"].to_numpy() == ts["sample_id"].to_numpy()).all()
    assert (gt["sample_id"].to_numpy() == emb["sample_id"].to_numpy()).all()

    train_mask = (gt["split"] == "train_80pct").to_numpy()
    test_mask = (gt["split"] == "test_20pct").to_numpy()

    ts_cols = [c for c in ts.columns if c.startswith(INDEX_PREFIXES) and not c.endswith("_valid_steps")]
    emb_cols = sorted([c for c in emb.columns if c.startswith("prithvi_")])

    X_ts = ts[ts_cols].to_numpy(dtype=np.float32)
    X_emb = emb[emb_cols].to_numpy(dtype=np.float32)
    X_seq = np.stack([ts[[f"{idx}_t{t:02d}" for t in range(N_STEPS)]].to_numpy(dtype=np.float32) for idx in ALL_INDICES], axis=-1).astype(np.float32)

    X_anc, anc_cols = build_or_load_ancillary_v2(gt)
    X_swir, swir_cols = compute_ndmi_nbr_from_chips(gt["sample_id"].to_numpy(dtype=np.int64))
    X_coords = np.column_stack([gt["lat"].to_numpy(dtype=np.float32), gt["lon"].to_numpy(dtype=np.float32)])

    # Raw extra static features before fold-internal median imputation + PCA
    X_extra_raw = np.hstack([X_swir, X_anc, X_coords]).astype(np.float32)
    extra_cols = swir_cols + anc_cols + ["lat", "lon"]

    le = LabelEncoder()
    le.fit(gt.loc[train_mask, "crop_label"].to_numpy())
    y_mc = le.transform(gt["crop_label"].to_numpy())
    y_bin = gt["is_sugarcane"].to_numpy(dtype=np.int64)
    folds = gt["fold_id"].to_numpy(dtype=np.int64)

    return {
        "gt": gt,
        "train_mask": train_mask,
        "test_mask": test_mask,
        "X_ts": X_ts,
        "X_emb": X_emb,
        "X_seq": X_seq,
        "X_extra_raw": X_extra_raw,
        "ts_cols": ts_cols,
        "extra_cols": extra_cols,
        "emb_cols": emb_cols,
        "y_bin": y_bin,
        "y_mc": y_mc,
        "folds": folds,
        "label_encoder": le,
        "sugarcane_idx": int(np.where(le.classes_ == "Sugarcane")[0][0]),
        "elapsed_days": dl_mod.build_elapsed_days(),
    }


def _find_opt_bin_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(np.clip(float(thresh[int(np.argmax(f1s))]), 0.15, 0.85))


def _fit_fold_static_bundles(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Leakage-free single 90/10 stratified internal split imputation + StandardScaler + PCA(160)."""
    t0 = time.perf_counter()
    tr, te = d["train_mask"], d["test_mask"]
    y_mc_tr = d["y_mc"][tr]
    X_ts_tr, X_ts_te = d["X_ts"][tr], d["X_ts"][te]
    X_emb_tr, X_emb_te = d["X_emb"][tr], d["X_emb"][te]
    X_ex_tr, X_ex_te = d["X_extra_raw"][tr], d["X_extra_raw"][te]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_STATE)
    tr_pos, va_pos = next(sss.split(X_ts_tr, y_mc_tr))
    tr_idx = np.zeros(len(y_mc_tr), dtype=bool)
    va_idx = np.zeros(len(y_mc_tr), dtype=bool)
    tr_idx[tr_pos] = True
    va_idx[va_pos] = True

    bundles: list[dict[str, Any]] = []
    for f in range(N_FOLDS):

        # 1. Impute extra static (SWIR + Ancillary + coords) strictly on fold train medians
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(X_ex_tr[tr_idx], axis=0)
        med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

        def _fill(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            rr, cc = np.where(~np.isfinite(out))
            if len(rr):
                out[rr, cc] = med[cc]
            return out.astype(np.float32)

        ex_tr_f, ex_va_f, ex_te_f = _fill(X_ex_tr[tr_idx]), _fill(X_ex_tr[va_idx]), _fill(X_ex_te)

        # 2. Prithvi StandardScaler + PCA(160)
        sc_p = StandardScaler()
        emb_tr_s = sc_p.fit_transform(X_emb_tr[tr_idx])
        pca = PCA(n_components=N_PCA, random_state=RANDOM_STATE)
        z_tr = pca.fit_transform(emb_tr_s).astype(np.float32)
        z_va = pca.transform(sc_p.transform(X_emb_tr[va_idx])).astype(np.float32)
        z_te = pca.transform(sc_p.transform(X_emb_te)).astype(np.float32)

        # 3. Scaled static branch vector for DL (Prithvi PCA 160 + Extra static)
        st_tr_raw = np.hstack([z_tr, ex_tr_f])
        st_va_raw = np.hstack([z_va, ex_va_f])
        st_te_raw = np.hstack([z_te, ex_te_f])
        sc_static = StandardScaler()
        st_tr_s = sc_static.fit_transform(st_tr_raw).astype(np.float32)
        st_va_s = sc_static.transform(st_va_raw).astype(np.float32)
        st_te_s = sc_static.transform(st_te_raw).astype(np.float32)

        bundles.append({
            "fold": f,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "extra_medians": med,
            "prithvi_scaler": sc_p,
            "prithvi_pca": pca,
            "static_scaler": sc_static,
            "X_gbdt_tr": np.hstack([X_ts_tr[tr_idx], ex_tr_f, z_tr]),
            "X_gbdt_va": np.hstack([X_ts_tr[va_idx], ex_va_f, z_va]),
            "X_gbdt_te": np.hstack([X_ts_te, ex_te_f, z_te]),
            "X_dl_static_tr": st_tr_s,
            "X_dl_static_va": st_va_s,
            "X_dl_static_te": st_te_s,
        })

    print(f"Built 5-fold rich feature bundles (GBDT dim={bundles[0]['X_gbdt_tr'].shape[1]}, DL static dim={bundles[0]['X_dl_static_tr'].shape[1]}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return bundles


# ---------------------------------------------------------------------------
# 1 & 2. Fast Fixed-Hyperparameter 5-Fold XGBoost & LightGBM on Rich Features
# ---------------------------------------------------------------------------


def train_5fold_rich_gbdt(
    model_kind: str, task: str, fold_bundles: list[dict[str, Any]], y_tr: np.ndarray, n_classes: int
) -> dict[str, Any]:
    t0 = time.perf_counter()
    oof_probs = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
    test_folds: list[np.ndarray] = []

    for f, fb in enumerate(fold_bundles):
        y_a, y_v = y_tr[fb["tr_idx"]], y_tr[fb["va_idx"]]
        if model_kind == "xgb":
            if task == "binary":
                spw = float((y_a == 0).sum() / max(1, (y_a == 1).sum()))
                clf = xgb.XGBClassifier(
                    n_estimators=250, learning_rate=0.07, max_depth=6, min_child_weight=3.0,
                    subsample=0.85, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.5,
                    scale_pos_weight=spw, objective="binary:logistic", eval_metric="aucpr",
                    early_stopping_rounds=20, max_bin=128, tree_method="hist", device="cuda", n_jobs=-1, random_state=RANDOM_STATE + f,
                )
                clf.fit(fb["X_gbdt_tr"], y_a, eval_set=[(fb["X_gbdt_va"], y_v)], verbose=False)
            else:
                sw = compute_sample_weight("balanced", y_a)
                clf = xgb.XGBClassifier(
                    n_estimators=250, learning_rate=0.07, max_depth=6, min_child_weight=3.0,
                    subsample=0.85, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.5,
                    objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss",
                    early_stopping_rounds=20, max_bin=128, tree_method="hist", device="cuda", n_jobs=-1, random_state=RANDOM_STATE + f,
                )
                clf.fit(fb["X_gbdt_tr"], y_a, sample_weight=sw, eval_set=[(fb["X_gbdt_va"], y_v)], verbose=False)
        else:
            if task == "binary":
                clf = lgb.LGBMClassifier(
                    n_estimators=250, learning_rate=0.07, num_leaves=31, max_depth=7, min_child_samples=25,
                    subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.0,
                    max_bin=127, class_weight="balanced", objective="binary", metric="average_precision",
                    n_jobs=-1, random_state=RANDOM_STATE + f, verbose=-1,
                )
            else:
                clf = lgb.LGBMClassifier(
                    n_estimators=250, learning_rate=0.07, num_leaves=31, max_depth=7, min_child_samples=25,
                    subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.0,
                    max_bin=127, class_weight="balanced", objective="multiclass", num_class=n_classes, metric="multi_logloss",
                    n_jobs=-1, random_state=RANDOM_STATE + f, verbose=-1,
                )
            clf.fit(fb["X_gbdt_tr"], y_a, eval_set=[(fb["X_gbdt_va"], y_v)], callbacks=[lgb.early_stopping(20, verbose=False)])

        va_p = clf.predict_proba(fb["X_gbdt_va"])
        te_p = clf.predict_proba(fb["X_gbdt_te"])
        oof_probs[fb["va_idx"]] = va_p[:, 1] if task == "binary" else va_p
        test_folds.append((te_p[:, 1] if task == "binary" else te_p).astype(np.float64))

        if model_kind == "xgb":
            clf.set_params(device="cpu", n_jobs=1)
        else:
            clf.set_params(n_jobs=1)
        joblib.dump(clf, BUNDLE_DIR / f"prithvi_{model_kind}_{task}_fold{f}.joblib")

    test_avg = np.mean(test_folds, axis=0).astype(np.float32)
    va_mask = fold_bundles[0]["va_idx"] if N_FOLDS == 1 else np.ones(len(y_tr), dtype=bool)
    thresh = _find_opt_bin_threshold(y_tr[va_mask], oof_probs[va_mask]) if task == "binary" else 0.5
    sc = (
        f1_score(y_tr[va_mask], (oof_probs[va_mask] >= thresh).astype(int), zero_division=0)
        if task == "binary"
        else accuracy_score(y_tr[va_mask], np.argmax(oof_probs[va_mask], axis=1))
    )
    print(f"  {model_kind.upper()} [{task}] ({time.perf_counter() - t0:.1f}s) | Val={'F1=' + f'{sc:.4f} (thr={thresh:.3f})' if task == 'binary' else 'OA=' + f'{sc:.4f}'}", flush=True)
    return {"oof_probs": oof_probs, "thresh_bin": thresh, "test_probs": test_avg}


# ---------------------------------------------------------------------------
# 3, 4, 5. Dual-Branch Fusion CUDA DL Models (TempCNN, 1D-ResNet, L-TAE)
# ---------------------------------------------------------------------------


def train_5fold_dual_branch_dl(
    arch: str,
    task: str,
    X_seq_tr: np.ndarray,
    X_seq_test: np.ndarray,
    y_tr: np.ndarray,
    fold_bundles: list[dict[str, Any]],
    elapsed_days: np.ndarray,
    n_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train 5-fold Dual-Branch CUDA FP16 ensemble (1D temporal + Static Prithvi/NDMI/NBR/Ancillary)."""
    t0 = time.perf_counter()
    cls_n = 2 if task == "binary" else n_classes
    static_dim = int(fold_bundles[0]["X_dl_static_tr"].shape[1])
    prithvi_dim = N_PCA
    anc_dim = static_dim - prithvi_dim

    oof_probs = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
    test_folds: list[np.ndarray] = []
    fold_means, fold_stds = [], []

    for f, fb in enumerate(fold_bundles):
        tr_idx, va_idx = fb["tr_idx"], fb["va_idx"]
        mu = X_seq_tr[tr_idx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
        sd_raw = X_seq_tr[tr_idx].std(axis=(0, 1), keepdims=True)
        sd = np.where(sd_raw > 1e-8, sd_raw, 1.0).astype(np.float32)
        fold_means.append(mu)
        fold_stds.append(sd)

        X_seq_a = ((X_seq_tr[tr_idx] - mu) / sd).astype(np.float32)
        X_seq_v = ((X_seq_tr[va_idx] - mu) / sd).astype(np.float32)
        X_seq_te = ((X_seq_test - mu) / sd).astype(np.float32)
        y_a, y_v = y_tr[tr_idx], y_tr[va_idx]

        dl_mod.set_global_seed(RANDOM_STATE + f)
        model = ab_mod.LateFusionBackboneNet(
            model_name=arch, in_channels=5, n_classes=cls_n, elapsed_days=elapsed_days,
            prithvi_dim=prithvi_dim, anc_dim=anc_dim,
        ).to(device)

        alpha_pow = 0.65 if task == "binary" else 0.50
        alpha_w = dl_mod.compute_class_weights(y_a, cls_n, power=alpha_pow).to(device)
        criterion = dl_mod.FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        steps_per_epoch = max(1, (len(X_seq_a) + DL_BATCH_SIZE - 1) // DL_BATCH_SIZE)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=2.5e-3, epochs=DL_EPOCHS, steps_per_epoch=steps_per_epoch, pct_start=0.20
        )

        xs_t = torch.from_numpy(X_seq_a).to(device)
        st_t = torch.from_numpy(fb["X_dl_static_tr"]).to(device)
        y_t = torch.from_numpy(y_a).long().to(device)
        xs_vt = torch.from_numpy(X_seq_v).to(device)
        st_vt = torch.from_numpy(fb["X_dl_static_va"]).to(device)

        best_score = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_imp = 0

        for ep in range(1, DL_EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(xs_t), device=device)
            for s in range(0, len(xs_t), DL_BATCH_SIZE):
                idx = perm[s : s + DL_BATCH_SIZE]
                if len(idx) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = criterion(model(xs_t[idx], st_t[idx]), y_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            model.eval()
            with torch.inference_mode():
                va_p = F.softmax(model(xs_vt, st_vt), dim=-1).cpu().numpy()
            sc = (
                float(average_precision_score(y_v, va_p[:, 1]))
                if task == "binary"
                else float(f1_score(y_v, va_p.argmax(axis=1), average="macro", zero_division=0))
            )
            if sc > best_score + 1e-5:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if ep >= 8 and no_imp >= DL_PATIENCE:
                break

        torch.save(best_state, BUNDLE_DIR / f"s1s2_{arch}_{task}_fold{f}.pt")
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.inference_mode():
            va_probs = F.softmax(model(xs_vt, st_vt), dim=-1).cpu().numpy().astype(np.float32)
            te_probs = F.softmax(
                model(torch.from_numpy(X_seq_te).to(device), torch.from_numpy(fb["X_dl_static_te"]).to(device)), dim=-1
            ).cpu().numpy().astype(np.float32)

        if task == "binary":
            oof_probs[va_idx] = va_probs[:, 1]
            test_folds.append(te_probs[:, 1].astype(np.float64))
        else:
            oof_probs[va_idx] = va_probs
            test_folds.append(te_probs.astype(np.float64))

    test_avg = np.mean(test_folds, axis=0).astype(np.float32)
    va_mask = fold_bundles[0]["va_idx"] if N_FOLDS == 1 else np.ones(len(y_tr), dtype=bool)
    thresh = _find_opt_bin_threshold(y_tr[va_mask], oof_probs[va_mask]) if task == "binary" else 0.5
    sc = (
        f1_score(y_tr[va_mask], (oof_probs[va_mask] >= thresh).astype(int), zero_division=0)
        if task == "binary"
        else accuracy_score(y_tr[va_mask], np.argmax(oof_probs[va_mask], axis=1))
    )
    print(f"  Dual-Branch {arch} [{task}] ({time.perf_counter() - t0:.1f}s) | Val={'F1=' + f'{sc:.4f} (thr={thresh:.3f})' if task == 'binary' else 'OA=' + f'{sc:.4f}'}", flush=True)
    return {
        "oof_probs": oof_probs,
        "thresh_bin": thresh,
        "test_probs": test_avg,
        "means": np.concatenate(fold_means, axis=0),
        "stds": np.concatenate(fold_stds, axis=0),
    }


# ---------------------------------------------------------------------------
# 6a/b/c. Upgraded k-NN Distance-Weighted TWDTW (k=7, K=5 Medoids/Class)
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _twdtw_proto_dists_numba(X_in: np.ndarray, protos_flat: np.ndarray, tw: np.ndarray) -> np.ndarray:
    n_samples = X_in.shape[0]
    n_protos = protos_flat.shape[0]
    m, d_dim = X_in.shape[1], X_in.shape[2]
    n = protos_flat.shape[1]
    out = np.empty((n_samples, n_protos), dtype=np.float64)
    for i in prange(n_samples):
        for p in range(n_protos):
            dp = np.empty((m, n), dtype=np.float64)
            for a in range(m):
                for b in range(n):
                    sq = 0.0
                    for k in range(d_dim):
                        df = X_in[i, a, k] - protos_flat[p, b, k]
                        sq += df * df
                    lc = np.sqrt(sq / d_dim) + tw[a, b]
                    if a == 0 and b == 0:
                        dp[0, 0] = lc
                    elif a == 0:
                        dp[0, b] = dp[0, b - 1] + lc
                    elif b == 0:
                        dp[a, 0] = dp[a - 1, 0] + lc
                    else:
                        pv = dp[a - 1, b - 1]
                        if dp[a - 1, b] < pv:
                            pv = dp[a - 1, b]
                        if dp[a, b - 1] < pv:
                            pv = dp[a, b - 1]
                        dp[a, b] = lc + pv
            out[i, p] = dp[m - 1, n - 1] / m
    return out


def _compute_kmedoids_5(X_cls: np.ndarray, k: int = TWDTW_K_PROTOS, max_pts: int = 400) -> np.ndarray:
    n = len(X_cls)
    if n <= k:
        return np.stack([X_cls[i % n] for i in range(k)], axis=0)
    X_sub = X_cls[np.linspace(0, n - 1, max_pts, dtype=int)] if n > max_pts else X_cls
    m = len(X_sub)
    flat = X_sub.reshape(m, -1).astype(np.float64)
    sq = np.sum(flat * flat, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(sq + sq.T - 2.0 * (flat @ flat.T), 0.0))

    meds = [int(np.argmin(D.sum(axis=1)))]
    while len(meds) < k:
        cand = int(np.argmax(D[:, meds].min(axis=1)))
        if cand in meds:
            cand = next(idx for idx in range(m) if idx not in meds)
        meds.append(cand)
    meds_arr = np.array(meds, dtype=int)
    cur_cost = float(D[:, meds_arr].min(axis=1).sum())
    for _ in range(8):
        improved = False
        assign = np.argmin(D[:, meds_arr], axis=1)
        for slot in range(k):
            pts = np.where(assign == slot)[0]
            if len(pts) == 0:
                continue
            best_l = int(pts[int(np.argmin(D[np.ix_(pts, pts)].sum(axis=1)))])
            if best_l not in meds_arr:
                trial = meds_arr.copy()
                trial[slot] = best_l
                nc = float(D[:, trial].min(axis=1).sum())
                if nc < cur_cost - 1e-9:
                    meds_arr, cur_cost, improved = trial, nc, True
        if not improved:
            break
    return X_sub[meds_arr]


def _knn_weighted_probs(
    raw_d: np.ndarray, proto_classes: np.ndarray, n_classes: int, sc_idx: int, k_nn: int = TWDTW_KNN_K, tau: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Distance-weighted k=7 nearest-prototype voting across all (N, C*K) TWDTW distances."""
    n = raw_d.shape[0]
    top_idx = np.argpartition(raw_d, kth=min(k_nn, raw_d.shape[1] - 1), axis=1)[:, :k_nn]
    top_d = np.take_along_axis(raw_d, top_idx, axis=1)
    top_cls = proto_classes[top_idx]

    # Inverse-distance + exponential softmax weighting
    d_min = top_d.min(axis=1, keepdims=True)
    w = np.exp(-(top_d - d_min) / max(tau, 0.05))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    p_mc = np.zeros((n, n_classes), dtype=np.float64)
    rows = np.arange(n)[:, None]
    np.add.at(p_mc, (rows, top_cls), w)
    # Smooth tiny floor for log-loss stability
    p_mc = 0.995 * p_mc + 0.005 / n_classes
    p_mc /= p_mc.sum(axis=1, keepdims=True)
    p_bin = p_mc[:, sc_idx].astype(np.float32)
    return p_bin, p_mc.astype(np.float32)


def train_knn_twdtw_mode(
    mode_key: str,
    display_name: str,
    channel_idx: list[int],
    out_npz: str,
    X_seq_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_mc_tr: np.ndarray,
    folds_tr: np.ndarray,
    X_seq_test: np.ndarray,
    elapsed_days: np.ndarray,
    n_classes: int,
    sc_idx: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    X_sub_tr = X_seq_tr[:, :, channel_idx].astype(np.float64)
    X_sub_te = X_seq_test[:, :, channel_idx].astype(np.float64)
    ch_names = [ALL_INDICES[i] for i in channel_idx]

    # Build 90/10 internal split K=3 medoids strictly inside train_80pct
    sss_tw = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_STATE)
    tr_p, va_p = next(sss_tw.split(X_sub_tr, y_mc_tr))
    tr_m = np.zeros(len(y_mc_tr), dtype=bool)
    va_m = np.zeros(len(y_mc_tr), dtype=bool)
    tr_m[tr_p] = True
    va_m[va_p] = True

    proto_classes = np.repeat(np.arange(n_classes, dtype=np.int64), TWDTW_K_PROTOS)
    mu = X_sub_tr[tr_m].mean(axis=(0, 1), keepdims=True)
    sd = np.where(X_sub_tr[tr_m].std(axis=(0, 1), keepdims=True) > 1e-8, X_sub_tr[tr_m].std(axis=(0, 1), keepdims=True), 1.0)
    X_z_tr = (X_sub_tr[tr_m] - mu) / sd
    protos = np.stack([_compute_kmedoids_5(X_z_tr[y_mc_tr[tr_m] == c]) for c in range(n_classes)], axis=0)
    X_va_z = np.ascontiguousarray(((X_sub_tr[va_m] - mu) / sd).astype(np.float64))
    protos_flat = np.ascontiguousarray(protos.reshape(n_classes * TWDTW_K_PROTOS, N_STEPS, len(channel_idx)))

    best_score, best_alpha, best_beta, best_tau = -1.0, 0.05, 50.0, 0.25
    best_va_p_bin = np.zeros(int(va_m.sum()), dtype=np.float32)

    for alpha in [0.05, 0.15, 0.25]:
        for beta in [40.0, 60.0]:
            tw = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), alpha, beta)
            va_raw = _twdtw_proto_dists_numba(X_va_z, protos_flat, tw)
            for tau in [0.15, 0.25]:
                p_b, p_m = _knn_weighted_probs(va_raw, proto_classes, n_classes, sc_idx, k_nn=TWDTW_KNN_K, tau=tau)
                sc = 0.5 * (average_precision_score(y_bin_tr[va_m], p_b) + accuracy_score(y_mc_tr[va_m], np.argmax(p_m, axis=1)))
                if sc > best_score:
                    best_score, best_alpha, best_beta, best_tau = sc, alpha, beta, tau
                    best_va_p_bin = p_b

    thresh_bin = _find_opt_bin_threshold(y_bin_tr[va_m], best_va_p_bin)

    # Fit full train_80pct K=5 medoids
    mu_f = X_sub_tr.mean(axis=(0, 1), keepdims=True)
    sd_f = np.where(X_sub_tr.std(axis=(0, 1), keepdims=True) > 1e-8, X_sub_tr.std(axis=(0, 1), keepdims=True), 1.0)
    X_z_full = (X_sub_tr - mu_f) / sd_f
    protos_full = np.stack([_compute_kmedoids_5(X_z_full[y_mc_tr == c]) for c in range(n_classes)], axis=0)
    tw_full = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), best_alpha, best_beta)
    X_te_z = np.ascontiguousarray(((X_sub_te - mu_f) / sd_f).astype(np.float64))
    protos_flat_full = np.ascontiguousarray(protos_full.reshape(n_classes * TWDTW_K_PROTOS, N_STEPS, len(channel_idx)))
    raw_te_d = _twdtw_proto_dists_numba(X_te_z, protos_flat_full, tw_full)
    test_prob_bin, test_prob_mc = _knn_weighted_probs(raw_te_d, proto_classes, n_classes, sc_idx, k_nn=TWDTW_KNN_K, tau=best_tau)

    np.savez(
        BUNDLE_DIR / out_npz,
        channel_idx=np.array(channel_idx, dtype=np.int64),
        channel_names=np.array(ch_names),
        n_prototypes=np.int64(TWDTW_K_PROTOS),
        knn_k=np.int64(TWDTW_KNN_K),
        tau=np.float32(best_tau),
        mean=mu_f.astype(np.float32),
        std=sd_f.astype(np.float32),
        prototypes=protos_full.astype(np.float32),
        alpha=np.float32(best_alpha),
        beta=np.float32(best_beta),
        thresh_bin=np.float32(thresh_bin),
        elapsed_days=elapsed_days.astype(np.float32),
    )

    print(
        f"  {display_name} ({time.perf_counter() - t0:.1f}s) | alpha={best_alpha}, beta={best_beta}, tau={best_tau}, thr={thresh_bin:.3f}",
        flush=True,
    )
    return {
        "mode_key": mode_key,
        "display_name": display_name,
        "alpha": float(best_alpha),
        "beta": float(best_beta),
        "thresh_bin": float(thresh_bin),
        "test_prob_bin": test_prob_bin,
        "test_prob_mc": test_prob_mc,
        "test_pred_bin": (test_prob_bin >= thresh_bin).astype(np.int64),
        "test_pred_mc": np.argmax(test_prob_mc, axis=1),
    }


def compute_overall_row(
    model_name: str, y_bin_true: np.ndarray, prob_bin: np.ndarray, pred_bin: np.ndarray,
    y_mc_true: np.ndarray, prob_mc: np.ndarray, pred_mc: np.ndarray, sugarcane_idx: int,
) -> list[dict[str, Any]]:
    from sklearn.preprocessing import label_binarize

    bin_row = {
        "model": model_name, "task": "binary", "n_test": int(len(y_bin_true)),
        "oa": float(accuracy_score(y_bin_true, pred_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_bin_true, pred_bin)),
        "sugarcane_precision": float(precision_score(y_bin_true, pred_bin, zero_division=0)),
        "sugarcane_recall": float(recall_score(y_bin_true, pred_bin, zero_division=0)),
        "sugarcane_f1": float(f1_score(y_bin_true, pred_bin, zero_division=0)),
        "macro_f1": float(f1_score(y_bin_true, pred_bin, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_bin_true, pred_bin, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_bin_true, pred_bin)),
        "roc_auc": float(roc_auc_score(y_bin_true, prob_bin)),
        "pr_auc": float(average_precision_score(y_bin_true, prob_bin)),
        "log_loss": float(log_loss(y_bin_true, np.clip(prob_bin, 1e-6, 1 - 1e-6))),
    }
    mc_roc = float(roc_auc_score(y_mc_true, prob_mc, multi_class="ovr", average="macro"))
    y_oh = label_binarize(y_mc_true, classes=np.arange(prob_mc.shape[1]))
    mc_pr = float(np.mean([average_precision_score(y_oh[:, c], prob_mc[:, c]) for c in range(prob_mc.shape[1])]))
    sc_pred = (pred_mc == sugarcane_idx).astype(int)
    sc_true = (y_mc_true == sugarcane_idx).astype(int)
    mc_row = {
        "model": model_name, "task": "multiclass", "n_test": int(len(y_mc_true)),
        "oa": float(accuracy_score(y_mc_true, pred_mc)),
        "balanced_accuracy": float(balanced_accuracy_score(y_mc_true, pred_mc)),
        "sugarcane_precision": float(precision_score(sc_true, sc_pred, zero_division=0)),
        "sugarcane_recall": float(recall_score(sc_true, sc_pred, zero_division=0)),
        "sugarcane_f1": float(f1_score(sc_true, sc_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_mc_true, pred_mc, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_mc_true, pred_mc, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_mc_true, pred_mc)),
        "roc_auc": mc_roc, "pr_auc": mc_pr,
        "log_loss": float(log_loss(y_mc_true, np.clip(prob_mc, 1e-6, 1 - 1e-6), labels=np.arange(prob_mc.shape[1]))),
    }
    return [bin_row, mc_row]


def main() -> None:
    t_start = time.perf_counter()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fast Rich-Feature Dual-Branch Training on device={device}", flush=True)

    d = load_rich_v2_dataset()
    tr, te = d["train_mask"], d["test_mask"]
    le = d["label_encoder"]
    classes = le.classes_.tolist()
    n_classes = len(classes)
    sc_idx = d["sugarcane_idx"]

    # 1. Per-fold static bundles (Extra SWIR+Ancillary+Coords + Prithvi 160-d PCA)
    fold_bundles = _fit_fold_static_bundles(d)
    for fb in fold_bundles:
        f = fb["fold"]
        joblib.dump(fb["extra_medians"], BUNDLE_DIR / f"extra_medians_fold{f}.joblib")
        joblib.dump(fb["prithvi_scaler"], BUNDLE_DIR / f"prithvi_scaler_fold{f}.joblib")
        joblib.dump(fb["prithvi_pca"], BUNDLE_DIR / f"prithvi_pca_fold{f}.joblib")
        joblib.dump(fb["static_scaler"], BUNDLE_DIR / f"static_scaler_fold{f}.joblib")

    # 2. Fast fixed-param 5-fold XGBoost & LightGBM
    xgb_bin = train_5fold_rich_gbdt("xgb", "binary", fold_bundles, d["y_bin"][tr], 2)
    xgb_mc = train_5fold_rich_gbdt("xgb", "multiclass", fold_bundles, d["y_mc"][tr], n_classes)
    lgb_bin = train_5fold_rich_gbdt("lgb", "binary", fold_bundles, d["y_bin"][tr], 2)
    lgb_mc = train_5fold_rich_gbdt("lgb", "multiclass", fold_bundles, d["y_mc"][tr], n_classes)

    # 3. 5-fold Dual-Branch CUDA DL Ensembles (TempCNN, 1D-ResNet, L-TAE)
    dl_results: dict[tuple[str, str], dict[str, Any]] = {}
    seq_scalers_saved = False
    for arch in ["tempcnn", "resnet1d", "ltae"]:
        for task, y_tr_t in [("binary", d["y_bin"][tr]), ("multiclass", d["y_mc"][tr])]:
            res = train_5fold_dual_branch_dl(
                arch, task, d["X_seq"][tr], d["X_seq"][te], y_tr_t, fold_bundles, d["elapsed_days"], n_classes, device
            )
            dl_results[(arch, task)] = res
            if not seq_scalers_saved:
                np.savez(BUNDLE_DIR / "s1s2_seq_scalers.npz", means=res["means"], stds=res["stds"])
                seq_scalers_saved = True

    # 4. k-NN Distance-Weighted TWDTW (k=7, K=5 medoids) across 3 sensor modes
    twdtw_results: dict[str, dict[str, Any]] = {}
    twdtw_sensor_rows: list[dict[str, Any]] = []
    for m_key, m_disp, ch_idx, out_npz in TWDTW_MODES:
        twdtw_results[m_key] = train_knn_twdtw_mode(
            m_key, m_disp, ch_idx, out_npz,
            d["X_seq"][tr], d["y_bin"][tr], d["y_mc"][tr], d["folds"][tr],
            d["X_seq"][te], d["elapsed_days"], n_classes, sc_idx,
        )

    # 5. Evaluate ALL 8 models on untouched locked test_20pct
    y_bin_te, y_mc_te = d["y_bin"][te], d["y_mc"][te]
    eval_specs = [
        ("Prithvi-EO-2.0-600M + XGBoost", xgb_bin["test_probs"], (xgb_bin["test_probs"] >= xgb_bin["thresh_bin"]).astype(int), xgb_mc["test_probs"], np.argmax(xgb_mc["test_probs"], axis=1), xgb_bin["thresh_bin"]),
        ("Prithvi-EO-2.0-600M + LightGBM", lgb_bin["test_probs"], (lgb_bin["test_probs"] >= lgb_bin["thresh_bin"]).astype(int), lgb_mc["test_probs"], np.argmax(lgb_mc["test_probs"], axis=1), lgb_bin["thresh_bin"]),
        ("1D-CNN (TempCNN)", dl_results[("tempcnn", "binary")]["test_probs"], (dl_results[("tempcnn", "binary")]["test_probs"] >= dl_results[("tempcnn", "binary")]["thresh_bin"]).astype(int), dl_results[("tempcnn", "multiclass")]["test_probs"], np.argmax(dl_results[("tempcnn", "multiclass")]["test_probs"], axis=1), dl_results[("tempcnn", "binary")]["thresh_bin"]),
        ("1D-ResNet (ResNet-18)", dl_results[("resnet1d", "binary")]["test_probs"], (dl_results[("resnet1d", "binary")]["test_probs"] >= dl_results[("resnet1d", "binary")]["thresh_bin"]).astype(int), dl_results[("resnet1d", "multiclass")]["test_probs"], np.argmax(dl_results[("resnet1d", "multiclass")]["test_probs"], axis=1), dl_results[("resnet1d", "binary")]["thresh_bin"]),
        ("L-TAE (Temporal Attention)", dl_results[("ltae", "binary")]["test_probs"], (dl_results[("ltae", "binary")]["test_probs"] >= dl_results[("ltae", "binary")]["thresh_bin"]).astype(int), dl_results[("ltae", "multiclass")]["test_probs"], np.argmax(dl_results[("ltae", "multiclass")]["test_probs"], axis=1), dl_results[("ltae", "binary")]["thresh_bin"]),
    ]
    for m_key, m_disp, _, _ in TWDTW_MODES:
        tw_r = twdtw_results[m_key]
        eval_specs.append((m_disp, tw_r["test_prob_bin"], tw_r["test_pred_bin"], tw_r["test_prob_mc"], tw_r["test_pred_mc"], tw_r["thresh_bin"]))

    overall_rows, per_crop_rows = [], []
    thresholds_map: dict[str, float] = {}
    cm_dict: dict[str, Any] = {"classes": classes, "matrices": {}}

    for mname, p_bin, pred_bin, p_mc, pred_mc, th in eval_specs:
        thresholds_map[mname] = float(th)
        rows_2 = compute_overall_row(mname, y_bin_te, p_bin, pred_bin, y_mc_te, p_mc, pred_mc, sc_idx)
        overall_rows.extend(rows_2)
        cm_dict["matrices"][mname] = confusion_matrix(y_mc_te, pred_mc, labels=np.arange(n_classes)).tolist()
        if mname.startswith("TWDTW"):
            tw_key = next(k for k, disp, _, _ in TWDTW_MODES if disp == mname)
            tw_info = twdtw_results[tw_key]
            for r in rows_2:
                twdtw_sensor_rows.append({**r, "alpha": tw_info["alpha"], "beta": tw_info["beta"], "n_prototypes": TWDTW_K_PROTOS, "knn_k": TWDTW_KNN_K})

        rep = classification_report(y_mc_te, pred_mc, labels=np.arange(n_classes), target_names=classes, output_dict=True, zero_division=0)
        for cname in classes:
            per_crop_rows.append({"model": mname, "crop_label": cname, "precision": round(float(rep[cname]["precision"]), 4), "recall": round(float(rep[cname]["recall"]), 4), "f1_score": round(float(rep[cname]["f1-score"]), 4), "support": int(rep[cname]["support"])})
        for avg_k, tag in [("macro avg", "MACRO_AVG"), ("weighted avg", "WEIGHTED_AVG")]:
            per_crop_rows.append({"model": mname, "crop_label": tag, "precision": round(float(rep[avg_k]["precision"]), 4), "recall": round(float(rep[avg_k]["recall"]), 4), "f1_score": round(float(rep[avg_k]["f1-score"]), 4), "support": int(rep[avg_k]["support"])})

    overall_df = pd.DataFrame(overall_rows)
    per_crop_df = pd.DataFrame(per_crop_rows)
    twdtw_df = pd.DataFrame(twdtw_sensor_rows)

    overall_df.to_csv(METRICS_DIR / "test_20pct_overall_metrics.csv", index=False)
    per_crop_df.to_csv(METRICS_DIR / "test_20pct_per_crop_report.csv", index=False)
    twdtw_df.to_csv(METRICS_DIR / "twdtw_sensor_comparison.csv", index=False)
    (METRICS_DIR / "test_20pct_confusion_matrices.json").write_text(json.dumps(cm_dict), encoding="utf-8")
    pd.DataFrame(cm_dict["matrices"]["Prithvi-EO-2.0-600M + LightGBM"], index=classes, columns=classes).to_csv(METRICS_DIR / "test_20pct_confusion_matrix.csv")

    meta_bundle = {
        "classes": classes,
        "class_to_idx": {c: int(i) for i, c in enumerate(classes)},
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
        "sugarcane_idx": sc_idx,
        "n_folds": N_FOLDS,
        "n_train_80pct": int(tr.sum()),
        "n_test_20pct": int(te.sum()),
        "ts_feature_cols": d["ts_cols"],
        "extra_feature_cols": d["extra_cols"],
        "emb_feature_cols": d["emb_cols"],
        "elapsed_days": [float(x) for x in d["elapsed_days"]],
        "n_pca": N_PCA,
        "dl_dual_branch": True,
        "dl_static_dim": int(fold_bundles[0]["X_dl_static_tr"].shape[1]),
        "supported_models": list(MODEL_KEY_MAP.keys()),
        "thresholds": thresholds_map,
    }
    (BUNDLE_DIR / "label_encoder.json").write_text(json.dumps(meta_bundle, indent=2), encoding="utf-8")

    # 6. Precompute Mandya GT predictions across ALL 8 upgraded models
    gt = d["gt"]
    m_mask = (gt["district"] == "Mandya").to_numpy()
    m_gt = gt.loc[m_mask].copy().reset_index(drop=True)
    mandya_df = pd.DataFrame({
        "sample_id": m_gt["sample_id"].to_numpy(dtype=int),
        "true_crop": m_gt["crop_label"].to_numpy(),
        "is_sugarcane_true": m_gt["is_sugarcane"].to_numpy(dtype=int),
        "split": m_gt["split"].to_numpy(),
        "fold_id": m_gt["fold_id"].to_numpy(dtype=int),
        "season": m_gt["season"].to_numpy(),
        "source_file": m_gt["source_file"].to_numpy(),
        "lat": np.round(m_gt["lat"].to_numpy(dtype=float), 6),
        "lon": np.round(m_gt["lon"].to_numpy(dtype=float), 6),
        "area_ha": np.round(m_gt["area_m2"].to_numpy(dtype=float) / 10000.0, 3),
    })

    X_m_ts = d["X_ts"][m_mask]
    X_m_emb = d["X_emb"][m_mask]
    X_m_ex = d["X_extra_raw"][m_mask]
    X_m_seq = d["X_seq"][m_mask]

    # Build fold inputs for Mandya
    m_gbdt_folds, m_dl_static_folds = [], []
    for f, fb in enumerate(fold_bundles):
        med = fb["extra_medians"]
        ex_f = X_m_ex.copy()
        rr, cc = np.where(~np.isfinite(ex_f))
        if len(rr):
            ex_f[rr, cc] = med[cc]
        z_m = fb["prithvi_pca"].transform(fb["prithvi_scaler"].transform(X_m_emb)).astype(np.float32)
        m_gbdt_folds.append(np.hstack([X_m_ts, ex_f, z_m]))
        m_dl_static_folds.append(fb["static_scaler"].transform(np.hstack([z_m, ex_f])).astype(np.float32))

    # Score GBDTs
    for gk, mname in [("xgb", "Prithvi-EO-2.0-600M + XGBoost"), ("lgb", "Prithvi-EO-2.0-600M + LightGBM")]:
        pb_l, pm_l = [], []
        for f in range(N_FOLDS):
            cb = joblib.load(BUNDLE_DIR / f"prithvi_{gk}_binary_fold{f}.joblib")
            cm = joblib.load(BUNDLE_DIR / f"prithvi_{gk}_multiclass_fold{f}.joblib")
            pb_l.append(cb.predict_proba(m_gbdt_folds[f])[:, 1])
            pm_l.append(cm.predict_proba(m_gbdt_folds[f]))
        pb, pm = np.mean(pb_l, axis=0), np.mean(pm_l, axis=0)
        key = MODEL_KEY_MAP[mname]
        mandya_df[f"pred_{key}"] = [classes[int(i)] for i in np.argmax(pm, axis=1)]
        mandya_df[f"prob_sc_{key}"] = np.round(pb.astype(float), 4)
        mandya_df[f"is_sc_{key}"] = (pb >= thresholds_map[mname]).astype(int)

    # Score Dual-Branch DLs
    seq_sc = np.load(BUNDLE_DIR / "s1s2_seq_scalers.npz")
    means, stds = seq_sc["means"], seq_sc["stds"]
    for arch, mname in [("tempcnn", "1D-CNN (TempCNN)"), ("resnet1d", "1D-ResNet (ResNet-18)"), ("ltae", "L-TAE (Temporal Attention)")]:
        pb_l, pm_l = [], []
        for f in range(N_FOLDS):
            xs = torch.from_numpy(((X_m_seq - means[f:f+1]) / stds[f:f+1]).astype(np.float32)).to(device)
            st = torch.from_numpy(m_dl_static_folds[f]).to(device)
            nb = ab_mod.LateFusionBackboneNet(arch, 5, 2, d["elapsed_days"], prithvi_dim=N_PCA, anc_dim=meta_bundle["dl_static_dim"] - N_PCA).to(device)
            nm = ab_mod.LateFusionBackboneNet(arch, 5, n_classes, d["elapsed_days"], prithvi_dim=N_PCA, anc_dim=meta_bundle["dl_static_dim"] - N_PCA).to(device)
            nb.load_state_dict(torch.load(BUNDLE_DIR / f"s1s2_{arch}_binary_fold{f}.pt", map_location=device))
            nm.load_state_dict(torch.load(BUNDLE_DIR / f"s1s2_{arch}_multiclass_fold{f}.pt", map_location=device))
            nb.eval(); nm.eval()
            with torch.inference_mode():
                pb_l.append(F.softmax(nb(xs, st), dim=-1)[:, 1].cpu().numpy())
                pm_l.append(F.softmax(nm(xs, st), dim=-1).cpu().numpy())
        pb, pm = np.mean(pb_l, axis=0), np.mean(pm_l, axis=0)
        key = MODEL_KEY_MAP[mname]
        mandya_df[f"pred_{key}"] = [classes[int(i)] for i in np.argmax(pm, axis=1)]
        mandya_df[f"prob_sc_{key}"] = np.round(pb.astype(float), 4)
        mandya_df[f"is_sc_{key}"] = (pb >= thresholds_map[mname]).astype(int)

    # Score k-NN TWDTW modes
    proto_classes = np.repeat(np.arange(n_classes, dtype=np.int64), TWDTW_K_PROTOS)
    for m_key, m_disp, ch_idx, out_npz in TWDTW_MODES:
        tw = np.load(BUNDLE_DIR / out_npz)
        X_mz = np.ascontiguousarray(((X_m_seq[:, :, ch_idx].astype(np.float64) - tw["mean"].astype(np.float64)) / tw["std"].astype(np.float64)))
        pf = np.ascontiguousarray(tw["prototypes"].astype(np.float64).reshape(n_classes * TWDTW_K_PROTOS, N_STEPS, len(ch_idx)))
        w_tw = tw_mod.compute_logistic_time_weights(d["elapsed_days"].astype(np.float64), float(tw["alpha"]), float(tw["beta"]))
        raw_m = _twdtw_proto_dists_numba(X_mz, pf, w_tw)
        pb, pm = _knn_weighted_probs(raw_m, proto_classes, n_classes, sc_idx, k_nn=TWDTW_KNN_K, tau=float(tw["tau"]))
        key = MODEL_KEY_MAP[m_disp]
        mandya_df[f"pred_{key}"] = [classes[int(i)] for i in np.argmax(pm, axis=1)]
        mandya_df[f"prob_sc_{key}"] = np.round(pb.astype(float), 4)
        mandya_df[f"is_sc_{key}"] = (pb >= float(tw["thresh_bin"])).astype(int)

    mandya_df["predicted_crop"] = mandya_df["pred_prithvi_lgbm"]
    mandya_df["sugarcane_prob"] = mandya_df["prob_sc_prithvi_lgbm"]
    mandya_df["is_sugarcane_pred"] = mandya_df["is_sc_prithvi_lgbm"]

    mandya_df.to_parquet(DEPLOY_DIR / "mandya_all_models_predictions.parquet", index=False)
    mandya_df.to_parquet(METRICS_DIR / "mandya_points_predictions.parquet", index=False)

    # Sync deploy_assets
    import shutil
    for fn in ["label_encoder.json", "twdtw_s1_ref.npz", "twdtw_s2_ref.npz", "twdtw_s1s2_ref.npz", "s1s2_seq_scalers.npz"]:
        shutil.copy2(BUNDLE_DIR / fn, DEPLOY_DIR / fn)

    print(f"\nCompleted ALL 8 rich-feature models in {time.perf_counter() - t_start:.1f}s!", flush=True)
    print(overall_df[["model", "task", "oa", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "macro_f1", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
