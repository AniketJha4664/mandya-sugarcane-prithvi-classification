"""Train 6 Core High-Accuracy Models (8 Selectable Pipelines) on 80% GT & Evaluate on Locked 20% GT.

Strict split protocol (data/processed/master_gt_v2.gpkg, gt_timeseries_v2.parquet, prithvi_embeddings_v2.parquet):
  - Train split: split == 'train_80pct' (12,983 polygons, 5 spatial CV folds fold_id 0..4)
  - Holdout split: split == 'test_20pct' (3,245 polygons, UNTOUCHED until final evaluation)

Exact 8 Selectable High-Accuracy Models:
  1. Prithvi-EO-2.0-600M + XGBoost   (5-fold ensemble, 95%-var PCA 128-256d, 50-trial Optuna, lr=0.03, 1000 trees)
  2. Prithvi-EO-2.0-600M + LightGBM  (5-fold ensemble, 95%-var PCA 128-256d, 50-trial Optuna, lr=0.03, 1000 trees)
  3. 1D-CNN (TempCNN)                (5-fold CUDA ensemble, 85 epochs, AdamW + CosineAnnealingLR + FocalLoss)
  4. 1D-ResNet (ResNet-18)           (5-fold CUDA ensemble, 85 epochs, AdamW + CosineAnnealingLR + FocalLoss)
  5. L-TAE (Temporal Attention)      (5-fold CUDA ensemble, 85 epochs, AdamW + CosineAnnealingLR + FocalLoss)
  6. TWDTW (Sentinel-1 Only: RVI + BR)               (K=3 K-medoids prototypes/crop, tuned alpha/beta)
  7. TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)      (K=3 K-medoids prototypes/crop, tuned alpha/beta)
  8. TWDTW (Sentinel-1 + Sentinel-2 Combined)        (K=3 K-medoids prototypes/crop, tuned alpha/beta)

Outputs:
  - outputs/models/live_bundle/ (clean 8-model artifacts, zero legacy clutter)
  - outputs/metrics/test_20pct_overall_metrics.csv
  - outputs/metrics/test_20pct_per_crop_report.csv
  - outputs/metrics/twdtw_sensor_comparison.csv
  - outputs/metrics/mandya_points_predictions.parquet
  - outputs/figures/fig_test20_confusion.png (300 DPI)
  - outputs/figures/fig_test20_per_crop_f1.png (300 DPI)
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
import optuna
import pandas as pd
import torch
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

dl_mod = importlib.import_module("05_train_dl_and_svm")
tw_mod = importlib.import_module("06_run_twdtw")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"

GT_V2_PATH = PROCESSED_DIR / "master_gt_v2.gpkg"
TS_V2_PATH = PROCESSED_DIR / "gt_timeseries_v2.parquet"
EMB_V2_PATH = PROCESSED_DIR / "prithvi_embeddings_v2.parquet"

RANDOM_STATE = 42
N_FOLDS = 5
N_OPTUNA_TRIALS = 50
DL_EPOCHS = 85
DL_PATIENCE = 20
DL_MIN_EPOCHS = 30
DL_BATCH_SIZE = 256
TWDTW_K_PROTOS = 3

ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
INDEX_PREFIXES = ("RVI_", "BR_", "NDVI_", "EVI_", "SAVI_")
N_STEPS = 24

CANONICAL_MODELS = [
    "Prithvi-EO-2.0-600M + XGBoost",
    "Prithvi-EO-2.0-600M + LightGBM",
    "1D-CNN (TempCNN)",
    "1D-ResNet (ResNet-18)",
    "L-TAE (Temporal Attention)",
    "TWDTW (Sentinel-1 Only: RVI + BR)",
    "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)",
    "TWDTW (Sentinel-1 + Sentinel-2 Combined)",
]

TWDTW_MODES = [
    ("twdtw_s1", "TWDTW (Sentinel-1 Only: RVI + BR)", [0, 1], "twdtw_s1_ref.npz"),
    ("twdtw_s2", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)", [2, 3, 4], "twdtw_s2_ref.npz"),
    ("twdtw_s1s2", "TWDTW (Sentinel-1 + Sentinel-2 Combined)", [0, 1, 2, 3, 4], "twdtw_s1s2_ref.npz"),
]


# ---------------------------------------------------------------------------
# Dataset Loading & Threshold Calibration
# ---------------------------------------------------------------------------


def load_v2_datasets() -> dict[str, Any]:
    """Load and align v2 GT, S1/S2 timeseries, and Prithvi embeddings on sample_id."""
    gt = gpd.read_file(GT_V2_PATH, layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(TS_V2_PATH).sort_values("sample_id").reset_index(drop=True)
    emb = pd.read_parquet(EMB_V2_PATH).sort_values("sample_id").reset_index(drop=True)

    assert len(gt) == len(ts) == len(emb), f"Length mismatch: gt={len(gt)}, ts={len(ts)}, emb={len(emb)}"
    assert (gt["sample_id"].to_numpy() == ts["sample_id"].to_numpy()).all()
    assert (gt["sample_id"].to_numpy() == emb["sample_id"].to_numpy()).all()
    assert (gt["fold_id"].to_numpy() == ts["fold_id"].to_numpy()).all()
    assert (gt["fold_id"].to_numpy() == emb["fold_id"].to_numpy()).all()

    train_mask = (gt["split"] == "train_80pct").to_numpy()
    test_mask = (gt["split"] == "test_20pct").to_numpy()
    assert train_mask.sum() + test_mask.sum() == len(gt)
    assert len(set(gt.loc[train_mask, "spatial_block"]) & set(gt.loc[test_mask, "spatial_block"])) == 0

    ts_cols = [c for c in ts.columns if c.startswith(INDEX_PREFIXES) and not c.endswith("_valid_steps")]
    emb_cols = sorted([c for c in emb.columns if c.startswith("prithvi_")])

    X_ts = ts[ts_cols].to_numpy(dtype=np.float32)
    X_emb = emb[emb_cols].to_numpy(dtype=np.float32)
    seq_channels = [ts[[f"{idx}_t{t:02d}" for t in range(N_STEPS)]].to_numpy(dtype=np.float32) for idx in ALL_INDICES]
    X_seq = np.stack(seq_channels, axis=-1).astype(np.float32)  # (N, 24, 5)
    assert np.isfinite(X_ts).all() and np.isfinite(X_emb).all() and np.isfinite(X_seq).all()

    le = LabelEncoder()
    le.fit(gt.loc[train_mask, "crop_label"].to_numpy())
    assert set(gt.loc[test_mask, "crop_label"].unique()) <= set(le.classes_)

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
        "ts_cols": ts_cols,
        "emb_cols": emb_cols,
        "y_bin": y_bin,
        "y_mc": y_mc,
        "folds": folds,
        "label_encoder": le,
        "sugarcane_idx": int(np.where(le.classes_ == "Sugarcane")[0][0]),
        "elapsed_days": dl_mod.build_elapsed_days(),
    }


def _find_opt_bin_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Choose binary probability threshold maximizing F1 strictly on OOF predictions."""
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best = float(thresh[int(np.argmax(f1s))])
    return float(np.clip(best, 0.15, 0.85))


# ---------------------------------------------------------------------------
# 1 & 2. Prithvi-EO-2.0-600M + XGBoost & LightGBM (95%-var PCA 128-256 + Optuna)
# ---------------------------------------------------------------------------


def prepare_fold_pca_features(
    X_ts_tr: np.ndarray,
    X_emb_tr: np.ndarray,
    folds_tr: np.ndarray,
    X_ts_test: np.ndarray,
    X_emb_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Precompute 5-fold StandardScaler + PCA(95% variance clamped to [128, 256]) features."""
    t0 = time.perf_counter()
    fold_bundles: list[dict[str, Any]] = []
    n_comps: list[int] = []

    for f in range(N_FOLDS):
        tr_idx = folds_tr != f
        va_idx = folds_tr == f

        scaler = StandardScaler()
        emb_tr_s = scaler.fit_transform(X_emb_tr[tr_idx])
        emb_va_s = scaler.transform(X_emb_tr[va_idx])
        emb_te_s = scaler.transform(X_emb_test)

        # Fit 256-dim PCA cleanly on fold training data, pick min dims >= 95% var capped in [128, 256]
        pca_256 = PCA(n_components=256, random_state=RANDOM_STATE)
        Z_tr_256 = pca_256.fit_transform(emb_tr_s)
        cumvar = np.cumsum(pca_256.explained_variance_ratio_)
        n_95 = int(np.searchsorted(cumvar, 0.95) + 1)
        n_comp = int(np.clip(n_95, 128, 256))
        n_comps.append(n_comp)

        pca_opt = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        Z_tr = pca_opt.fit_transform(emb_tr_s).astype(np.float32) if n_comp < 256 else Z_tr_256.astype(np.float32)
        if n_comp == 256:
            pca_opt = pca_256
        Z_va = pca_opt.transform(emb_va_s).astype(np.float32)
        Z_te = pca_opt.transform(emb_te_s).astype(np.float32)

        fold_bundles.append({
            "fold": f,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "n_comp": n_comp,
            "scaler": scaler,
            "pca": pca_opt,
            "X_tr": np.hstack([X_ts_tr[tr_idx], Z_tr]),
            "X_va": np.hstack([X_ts_tr[va_idx], Z_va]),
            "X_te": np.hstack([X_ts_test, Z_te]),
        })

    print(
        f"Precomputed 5-fold Prithvi 95%-var PCA features in {time.perf_counter() - t0:.1f}s "
        f"(dims/fold={n_comps}, total features={fold_bundles[0]['X_tr'].shape[1]}..{fold_bundles[-1]['X_tr'].shape[1]})",
        flush=True,
    )
    return fold_bundles


def tune_and_train_prithvi_gbdt(
    model_kind: str,
    task: str,
    fold_bundles: list[dict[str, Any]],
    y_tr: np.ndarray,
    n_classes: int,
    n_trials: int = N_OPTUNA_TRIALS,
) -> dict[str, Any]:
    """Run 50-trial Optuna tuning inside 5-fold CV and save 5-fold high-accuracy models."""
    t0 = time.perf_counter()
    print(f"\n=== Tuning & Training {model_kind.upper()} (Prithvi+S1+S2) [{task}] ({n_trials} Optuna trials) ===", flush=True)

    # Fast checkpoint resume if all 5 fold models already exist in BUNDLE_DIR
    fold_paths = [BUNDLE_DIR / f"prithvi_{model_kind}_{task}_fold{f_idx}.joblib" for f_idx in range(N_FOLDS)]
    if all(p.exists() for p in fold_paths):
        oof_probs = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
        test_probs_folds: list[np.ndarray] = []
        for f_idx, (fb, p_path) in enumerate(zip(fold_bundles, fold_paths)):
            clf = joblib.load(p_path)
            va_p = clf.predict_proba(fb["X_va"])
            oof_probs[fb["va_idx"]] = va_p[:, 1] if task == "binary" else va_p
            te_p = clf.predict_proba(fb["X_te"])
            test_probs_folds.append((te_p[:, 1] if task == "binary" else te_p).astype(np.float64))
        test_prob_avg = np.mean(test_probs_folds, axis=0).astype(np.float32)
        thresh_bin = _find_opt_bin_threshold(y_tr, oof_probs) if task == "binary" else 0.5
        print(f"  Resumed 5-fold {model_kind.upper()} [{task}] from checkpoints in {time.perf_counter() - t0:.1f}s (thresh={thresh_bin:.3f})", flush=True)
        return {
            "best_params": {"resumed": True},
            "oof_probs": oof_probs,
            "thresh_bin": thresh_bin,
            "test_probs": test_prob_avg,
            "fold_files": [p.name for p in fold_paths],
        }

    sw_folds = [
        None if task == "binary" else compute_sample_weight("balanced", y_tr[fb["tr_idx"]])
        for fb in fold_bundles
    ]
    spw_folds = [
        float((y_tr[fb["tr_idx"]] == 0).sum() / max(1, (y_tr[fb["tr_idx"]] == 1).sum()))
        for fb in fold_bundles
    ]

    def _build_clf(
        params: dict[str, Any], f_idx: int, n_est: int = 1000, lr: float = 0.03, es: int = 40
    ) -> Any:
        max_bin = 128 if model_kind == "xgb" else 127
        if model_kind == "xgb":
            common = {
                "n_estimators": n_est,
                "learning_rate": lr,
                "max_depth": int(params["max_depth"]),
                "min_child_weight": float(params["min_child_weight"]),
                "subsample": float(params["subsample"]),
                "colsample_bytree": float(params["colsample_bytree"]),
                "reg_alpha": float(params["reg_alpha"]),
                "reg_lambda": float(params["reg_lambda"]),
                "gamma": float(params["gamma"]),
                "max_bin": max_bin,
                "early_stopping_rounds": es,
                "tree_method": "hist",
                "device": "cuda",
                "n_jobs": -1,
                "random_state": RANDOM_STATE + f_idx,
            }
            if task == "binary":
                return xgb.XGBClassifier(
                    **common,
                    scale_pos_weight=spw_folds[f_idx] * float(params.get("spw_mult", 1.0)),
                    objective="binary:logistic",
                    eval_metric="aucpr",
                )
            return xgb.XGBClassifier(
                **common,
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
            )
        else:
            common = {
                "n_estimators": n_est,
                "learning_rate": lr,
                "num_leaves": int(params["num_leaves"]),
                "max_depth": int(params["max_depth"]),
                "min_child_samples": int(params["min_child_samples"]),
                "subsample": float(params["subsample"]),
                "subsample_freq": 1,
                "colsample_bytree": float(params["colsample_bytree"]),
                "reg_alpha": float(params["reg_alpha"]),
                "reg_lambda": float(params["reg_lambda"]),
                "max_bin": max_bin,
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": RANDOM_STATE + f_idx,
                "verbose": -1,
            }
            if task == "binary":
                return lgb.LGBMClassifier(**common, objective="binary", metric="average_precision")
            return lgb.LGBMClassifier(**common, objective="multiclass", num_class=n_classes, metric="multi_logloss")

    def _fit_predict_fold(clf: Any, fb: dict[str, Any], f_idx: int, es: int = 40) -> np.ndarray:
        y_a = y_tr[fb["tr_idx"]]
        y_v = y_tr[fb["va_idx"]]
        if model_kind == "xgb":
            clf.fit(fb["X_tr"], y_a, sample_weight=sw_folds[f_idx], eval_set=[(fb["X_va"], y_v)], verbose=False)
        else:
            clf.fit(
                fb["X_tr"],
                y_a,
                eval_set=[(fb["X_va"], y_v)],
                callbacks=[lgb.early_stopping(es, verbose=False)],
            )
        p = clf.predict_proba(fb["X_va"])
        return p[:, 1] if task == "binary" else p

    # Pre-bin datasets cleanly once per tune fold for fast 50-trial Optuna tuning
    tune_fold_ids = [0, 1] if task == "binary" else [0]
    tune_n_est = 400 if task == "binary" else 220
    tune_lr = 0.05 if task == "binary" else 0.07
    tune_es = 25 if task == "binary" else 18

    xgb_dmats: dict[int, tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix, np.ndarray]] = {}
    lgb_dsets: dict[int, tuple[lgb.Dataset, lgb.Dataset, np.ndarray, np.ndarray]] = {}
    for f_idx in tune_fold_ids:
        fb = fold_bundles[f_idx]
        y_a = y_tr[fb["tr_idx"]]
        y_v = y_tr[fb["va_idx"]]
        if model_kind == "xgb":
            d_tr = xgb.QuantileDMatrix(fb["X_tr"], y_a, weight=sw_folds[f_idx], max_bin=128)
            d_va = xgb.QuantileDMatrix(fb["X_va"], y_v, ref=d_tr, max_bin=128)
            xgb_dmats[f_idx] = (d_tr, d_va, y_v)
        else:
            w_a = compute_sample_weight("balanced", y_a)
            d_tr = lgb.Dataset(fb["X_tr"], label=y_a, weight=w_a, params={"max_bin": 127}, free_raw_data=False)
            d_va = lgb.Dataset(fb["X_va"], label=y_v, reference=d_tr, params={"max_bin": 127}, free_raw_data=False)
            lgb_dsets[f_idx] = (d_tr, d_va, fb["X_va"], y_v)

    def _objective(trial: optuna.Trial) -> float:
        if model_kind == "xgb":
            max_d_hi = 8 if task == "binary" else 7
            p = {
                "max_depth": trial.suggest_int("max_depth", 4, max_d_hi),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.30, 0.70),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 1.5),
            }
            if task == "binary":
                p["spw_mult"] = trial.suggest_float("spw_mult", 0.75, 1.35)
        else:
            max_l_hi = 96 if task == "binary" else 64
            max_d_hi = 11 if task == "binary" else 9
            p = {
                "num_leaves": trial.suggest_int("num_leaves", 24, max_l_hi),
                "max_depth": trial.suggest_int("max_depth", 5, max_d_hi),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 70),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.30, 0.70),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            }

        fold_scores: list[float] = []
        for step_i, f_idx in enumerate(tune_fold_ids):
            if model_kind == "xgb":
                d_tr, d_va, y_v = xgb_dmats[f_idx]
                xp: dict[str, Any] = {
                    "learning_rate": tune_lr,
                    "max_depth": int(p["max_depth"]),
                    "min_child_weight": float(p["min_child_weight"]),
                    "subsample": float(p["subsample"]),
                    "colsample_bytree": float(p["colsample_bytree"]),
                    "reg_alpha": float(p["reg_alpha"]),
                    "reg_lambda": float(p["reg_lambda"]),
                    "gamma": float(p["gamma"]),
                    "max_bin": 128,
                    "tree_method": "hist",
                    "device": "cuda",
                    "seed": RANDOM_STATE + f_idx,
                }
                if task == "binary":
                    xp.update({"objective": "binary:logistic", "eval_metric": "aucpr", "scale_pos_weight": spw_folds[f_idx] * float(p["spw_mult"])})
                else:
                    xp.update({"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"})
                bst = xgb.train(xp, d_tr, num_boost_round=tune_n_est, evals=[(d_va, "va")], early_stopping_rounds=tune_es, verbose_eval=False)
                va_prob = bst.predict(d_va)
            else:
                d_tr, d_va, X_v, y_v = lgb_dsets[f_idx]
                lp: dict[str, Any] = {
                    "learning_rate": tune_lr,
                    "num_leaves": int(p["num_leaves"]),
                    "max_depth": int(p["max_depth"]),
                    "min_child_samples": int(p["min_child_samples"]),
                    "subsample": float(p["subsample"]),
                    "subsample_freq": 1,
                    "colsample_bytree": float(p["colsample_bytree"]),
                    "reg_alpha": float(p["reg_alpha"]),
                    "reg_lambda": float(p["reg_lambda"]),
                    "max_bin": 127,
                    "n_jobs": -1,
                    "seed": RANDOM_STATE + f_idx,
                    "verbose": -1,
                }
                if task == "binary":
                    lp.update({"objective": "binary", "metric": "average_precision"})
                else:
                    lp.update({"objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss"})
                bst = lgb.train(lp, d_tr, num_boost_round=tune_n_est, valid_sets=[d_va], callbacks=[lgb.early_stopping(tune_es, verbose=False)])
                va_prob = bst.predict(X_v)

            if task == "binary":
                sc = float(average_precision_score(y_v, va_prob))
            else:
                sc = float(f1_score(y_v, np.argmax(va_prob, axis=1), average="macro", zero_division=0))
            fold_scores.append(sc)
            trial.report(float(np.mean(fold_scores)), step_i)
            if len(tune_fold_ids) > 1 and step_i >= 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    def _log_cb(st: optuna.study.Study, tr_obj: optuna.trial.FrozenTrial) -> None:
        n_done = tr_obj.number + 1
        if n_done % 5 == 0 or n_done == n_trials:
            print(
                f"  [Optuna {model_kind.upper()} {task}] trial {n_done}/{n_trials} | "
                f"best={st.best_value:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(_objective, n_trials=n_trials, callbacks=[_log_cb], show_progress_bar=False)
    best_params = study.best_params
    print(f"  Best Optuna CV score={study.best_value:.4f} | params={best_params}", flush=True)

    # Train final 5-fold ensemble cleanly at full n_estimators=1000, lr=0.03, es=40 and score OOF + test_20pct
    oof_probs = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
    test_probs_folds: list[np.ndarray] = []
    saved_paths: list[str] = []

    for f_idx, fb in enumerate(fold_bundles):
        clf = _build_clf(best_params, f_idx, n_est=1000, lr=0.03, es=40)
        va_prob = _fit_predict_fold(clf, fb, f_idx, es=40)
        oof_probs[fb["va_idx"]] = va_prob

        te_p = clf.predict_proba(fb["X_te"])
        test_probs_folds.append((te_p[:, 1] if task == "binary" else te_p).astype(np.float64))

        # Store CPU-ready inference copy
        if model_kind == "xgb":
            clf.set_params(device="cpu", n_jobs=1)
        else:
            clf.set_params(n_jobs=1)
        out_name = f"prithvi_{model_kind}_{task}_fold{f_idx}.joblib"
        joblib.dump(clf, BUNDLE_DIR / out_name)
        saved_paths.append(out_name)

    test_prob_avg = np.mean(test_probs_folds, axis=0).astype(np.float32)
    thresh_bin = _find_opt_bin_threshold(y_tr, oof_probs) if task == "binary" else 0.5
    oof_metric = (
        float(f1_score(y_tr, (oof_probs >= thresh_bin).astype(int), zero_division=0))
        if task == "binary"
        else float(f1_score(y_tr, np.argmax(oof_probs, axis=1), average="macro", zero_division=0))
    )
    print(
        f"  Saved 5-fold {model_kind.upper()} [{task}] in {time.perf_counter() - t0:.1f}s | "
        f"OOF={'F1=' + f'{oof_metric:.4f} (thresh={thresh_bin:.3f})' if task == 'binary' else 'Macro-F1=' + f'{oof_metric:.4f}'}",
        flush=True,
    )
    return {
        "best_params": best_params,
        "oof_probs": oof_probs,
        "thresh_bin": thresh_bin,
        "test_probs": test_prob_avg,
        "fold_files": saved_paths,
    }


# ---------------------------------------------------------------------------
# 3, 4, 5. 5-Fold CUDA Deep Learning Ensembles (TempCNN, 1D-ResNet, L-TAE)
# ---------------------------------------------------------------------------


def train_5fold_dl_architecture(
    arch: str,
    task: str,
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    X_seq_test: np.ndarray,
    elapsed_days: np.ndarray,
    n_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train 5-fold CUDA ensemble for TempCNN / 1D-ResNet / L-TAE (85 epochs, AdamW, Cosine, Focal)."""
    t0 = time.perf_counter()
    print(f"\n=== Training 5-Fold CUDA Ensemble: {arch} [{task}] (epochs={DL_EPOCHS}) ===", flush=True)
    cls_n = 2 if task == "binary" else n_classes

    oof_probs = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
    test_probs_folds: list[np.ndarray] = []
    fold_means: list[np.ndarray] = []
    fold_stds: list[np.ndarray] = []
    best_epochs: list[int] = []

    for f in range(N_FOLDS):
        tr_idx = folds_tr != f
        va_idx = folds_tr == f

        mu = X_seq_tr[tr_idx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
        sd_raw = X_seq_tr[tr_idx].std(axis=(0, 1), keepdims=True)
        sd = np.where(sd_raw > 1e-8, sd_raw, 1.0).astype(np.float32)
        fold_means.append(mu)
        fold_stds.append(sd)

        X_a = ((X_seq_tr[tr_idx] - mu) / sd).astype(np.float32)
        X_v = ((X_seq_tr[va_idx] - mu) / sd).astype(np.float32)
        X_te_s = ((X_seq_test - mu) / sd).astype(np.float32)
        y_a = y_tr[tr_idx]
        y_v = y_tr[va_idx]

        dl_mod.set_global_seed(RANDOM_STATE + f)
        model = dl_mod.build_dl_model(arch, cls_n, elapsed_days, 0).to(device)
        alpha_pow = 0.70 if task == "binary" else 0.55
        alpha_w = dl_mod.compute_class_weights(y_a, cls_n, power=alpha_pow).to(device)
        criterion = dl_mod.FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DL_EPOCHS, eta_min=1e-5)

        x_t = torch.from_numpy(X_a).to(device)
        y_t = torch.from_numpy(y_a).long().to(device)
        x_vt = torch.from_numpy(X_v).to(device)

        best_score = -1.0
        best_ep = DL_EPOCHS
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_imp = 0

        for ep in range(1, DL_EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(x_t), device=device)
            for s in range(0, len(x_t), DL_BATCH_SIZE):
                idx = perm[s : s + DL_BATCH_SIZE]
                if len(idx) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = criterion(model(x_t[idx]), y_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.inference_mode():
                va_logits = model(x_vt)
                va_p = F.softmax(va_logits, dim=-1).cpu().numpy()
            if task == "binary":
                sc = float(average_precision_score(y_v, va_p[:, 1]))
            else:
                sc = float(f1_score(y_v, va_p.argmax(axis=1), average="macro", zero_division=0))
            if sc > best_score + 1e-5:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if ep >= DL_MIN_EPOCHS and no_imp >= DL_PATIENCE:
                break

        best_epochs.append(best_ep)
        torch.save(best_state, BUNDLE_DIR / f"s1s2_{arch}_{task}_fold{f}.pt")

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.inference_mode():
            va_probs = F.softmax(model(x_vt), dim=-1).cpu().numpy().astype(np.float32)
            te_probs = F.softmax(model(torch.from_numpy(X_te_s).to(device)), dim=-1).cpu().numpy().astype(np.float32)

        if task == "binary":
            oof_probs[va_idx] = va_probs[:, 1]
            test_probs_folds.append(te_probs[:, 1].astype(np.float64))
        else:
            oof_probs[va_idx] = va_probs
            test_probs_folds.append(te_probs.astype(np.float64))

    test_prob_avg = np.mean(test_probs_folds, axis=0).astype(np.float32)
    thresh_bin = _find_opt_bin_threshold(y_tr, oof_probs) if task == "binary" else 0.5
    oof_metric = (
        float(f1_score(y_tr, (oof_probs >= thresh_bin).astype(int), zero_division=0))
        if task == "binary"
        else float(f1_score(y_tr, np.argmax(oof_probs, axis=1), average="macro", zero_division=0))
    )
    print(
        f"  Saved 5-fold {arch} [{task}] in {time.perf_counter() - t0:.1f}s | best_epochs={best_epochs} | "
        f"OOF={'F1=' + f'{oof_metric:.4f} (thresh={thresh_bin:.3f})' if task == 'binary' else 'Macro-F1=' + f'{oof_metric:.4f}'}",
        flush=True,
    )
    return {
        "oof_probs": oof_probs,
        "thresh_bin": thresh_bin,
        "test_probs": test_prob_avg,
        "means": np.concatenate(fold_means, axis=0),  # (5, 1, 1, 5)
        "stds": np.concatenate(fold_stds, axis=0),    # (5, 1, 1, 5)
    }


# ---------------------------------------------------------------------------
# 6a/b/c. Multi-Prototype K-Medoids (K=3) TWDTW for S1, S2, and S1+S2
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True, fastmath=True)
def _twdtw_proto_dists_numba(X_in: np.ndarray, protos_flat: np.ndarray, tw: np.ndarray) -> np.ndarray:
    """Compute (N, C*K) multivariate TWDTW distance matrix in parallel via Numba."""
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


def _compute_kmedoids_3_class(X_cls: np.ndarray, k: int = TWDTW_K_PROTOS, max_pts: int = 750) -> np.ndarray:
    """Select K=3 seasonal sowing prototypes per crop class strictly via deterministic PAM K-medoids."""
    n = len(X_cls)
    if n <= k:
        reps = [X_cls[i % n] for i in range(k)]
        return np.stack(reps, axis=0)

    if n > max_pts:
        pick = np.linspace(0, n - 1, max_pts, dtype=int)
        X_sub = X_cls[pick]
    else:
        X_sub = X_cls
    m = len(X_sub)
    flat = X_sub.reshape(m, -1).astype(np.float64)
    # Pairwise Euclidean distance matrix (m <= 750)
    sq_norm = np.sum(flat * flat, axis=1, keepdims=True)
    D2 = np.maximum(sq_norm + sq_norm.T - 2.0 * (flat @ flat.T), 0.0)
    D = np.sqrt(D2)

    # Farthest-first / PAM initialization starting from central-most curve (overall medoid)
    meds = [int(np.argmin(D.sum(axis=1)))]
    while len(meds) < k:
        dist_to_med = D[:, meds].min(axis=1)
        cand = int(np.argmax(dist_to_med))
        if cand in meds:
            rem = [idx for idx in range(m) if idx not in meds]
            cand = rem[0]
        meds.append(cand)

    meds_arr = np.array(meds, dtype=int)
    cur_cost = float(D[:, meds_arr].min(axis=1).sum())
    # Exact PAM local refinement (converges within ~3-6 passes for K=3)
    for _ in range(12):
        improved = False
        assign = np.argmin(D[:, meds_arr], axis=1)
        for slot in range(k):
            cluster_pts = np.where(assign == slot)[0]
            if len(cluster_pts) == 0:
                continue
            sub_D = D[np.ix_(cluster_pts, cluster_pts)]
            best_local = int(cluster_pts[int(np.argmin(sub_D.sum(axis=1)))])
            if best_local not in meds_arr:
                trial = meds_arr.copy()
                trial[slot] = best_local
                new_cost = float(D[:, trial].min(axis=1).sum())
                if new_cost < cur_cost - 1e-9:
                    meds_arr = trial
                    cur_cost = new_cost
                    improved = True
        if not improved:
            break
    return X_sub[meds_arr]


def _fit_kmedoids_prototypes(
    X_sub_tr: np.ndarray, y_mc_tr: np.ndarray, n_classes: int, k: int = TWDTW_K_PROTOS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit channel z-score and (n_classes, K, 24, D) K-medoids prototypes on training curves."""
    mean = X_sub_tr.mean(axis=(0, 1), keepdims=True)
    std = X_sub_tr.std(axis=(0, 1), keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    X_z = ((X_sub_tr - mean) / std).astype(np.float64)

    protos = np.empty((n_classes, k, X_sub_tr.shape[1], X_sub_tr.shape[2]), dtype=np.float64)
    for c in range(n_classes):
        mask = y_mc_tr == c
        protos[c] = _compute_kmedoids_3_class(X_z[mask], k=k)
    return mean, std, protos


def train_and_eval_twdtw_sensor_mode(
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
    """Grid-search (alpha, beta) on K=3 medoids 5-fold CV for a given sensor subset & score test_20pct."""
    t0 = time.perf_counter()
    X_sub_tr = X_seq_tr[:, :, channel_idx].astype(np.float64)
    X_sub_te = X_seq_test[:, :, channel_idx].astype(np.float64)
    ch_names = [ALL_INDICES[i] for i in channel_idx]
    print(f"\n=== Training {display_name} (channels={ch_names}, K={TWDTW_K_PROTOS} medoids) ===", flush=True)

    inner_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f in range(N_FOLDS):
        tr_m = folds_tr != f
        va_m = folds_tr == f
        mu, sd, protos = _fit_kmedoids_prototypes(X_sub_tr[tr_m], y_mc_tr[tr_m], n_classes, k=TWDTW_K_PROTOS)
        X_va_z = np.ascontiguousarray(((X_sub_tr[va_m] - mu) / sd).astype(np.float64))
        protos_flat = np.ascontiguousarray(protos.reshape(n_classes * TWDTW_K_PROTOS, N_STEPS, len(channel_idx)))
        inner_splits.append((va_m, X_va_z, protos_flat))

    best_score = -1.0
    best_alpha, best_beta = 0.05, 50.0
    best_oof_dists = None

    for alpha in [0.02, 0.05, 0.10, 0.15, 0.25]:
        for beta in [40.0, 50.0, 60.0, 75.0, 90.0]:
            tw = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), alpha, beta)
            oof_dists = np.empty((len(X_sub_tr), n_classes), dtype=np.float64)
            for va_m, X_va_z, protos_flat in inner_splits:
                raw_d = _twdtw_proto_dists_numba(X_va_z, protos_flat, tw)
                oof_dists[va_m] = raw_d.reshape(len(X_va_z), n_classes, TWDTW_K_PROTOS).min(axis=2)

            d_sc, d_non_sc, _ = tw_mod.split_binary_distances(oof_dists, sc_idx)
            bin_pr = float(average_precision_score(y_bin_tr, d_non_sc - d_sc))
            mc_f1 = float(f1_score(y_mc_tr, np.argmin(oof_dists, axis=1), average="macro", zero_division=0))
            comb = 0.5 * (bin_pr + mc_f1)
            if comb > best_score:
                best_score = comb
                best_alpha, best_beta = alpha, beta
                best_oof_dists = oof_dists

    assert best_oof_dists is not None
    d_sc_oof, d_non_oof, _ = tw_mod.split_binary_distances(best_oof_dists, sc_idx)
    tau_bin = tw_mod._optimize_temperature(np.column_stack([d_non_oof, d_sc_oof]), y_bin_tr)
    tau_mc = tw_mod._optimize_temperature(best_oof_dists, y_mc_tr)
    oof_p_bin = tw_mod.softmax_negative_distances(np.column_stack([d_non_oof, d_sc_oof]), tau_bin)[:, 1]
    thresh_bin = _find_opt_bin_threshold(y_bin_tr, oof_p_bin)

    # Full train_80pct K=3 medoids
    mean_full, std_full, protos_full = _fit_kmedoids_prototypes(X_sub_tr, y_mc_tr, n_classes, k=TWDTW_K_PROTOS)
    tw_full = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), best_alpha, best_beta)
    X_te_z = np.ascontiguousarray(((X_sub_te - mean_full) / std_full).astype(np.float64))
    protos_full_flat = np.ascontiguousarray(protos_full.reshape(n_classes * TWDTW_K_PROTOS, N_STEPS, len(channel_idx)))
    raw_te_d = _twdtw_proto_dists_numba(X_te_z, protos_full_flat, tw_full)
    test_dists = raw_te_d.reshape(len(X_te_z), n_classes, TWDTW_K_PROTOS).min(axis=2)

    d_sc_te, d_non_te, _ = tw_mod.split_binary_distances(test_dists, sc_idx)
    test_prob_bin = tw_mod.softmax_negative_distances(np.column_stack([d_non_te, d_sc_te]), tau_bin)[:, 1].astype(np.float32)
    test_prob_mc = tw_mod.softmax_negative_distances(test_dists, tau_mc).astype(np.float32)

    np.savez(
        BUNDLE_DIR / out_npz,
        channel_idx=np.array(channel_idx, dtype=np.int64),
        channel_names=np.array(ch_names),
        n_prototypes=np.int64(TWDTW_K_PROTOS),
        mean=mean_full.astype(np.float32),
        std=std_full.astype(np.float32),
        prototypes=protos_full.astype(np.float32),  # (C, 3, 24, n_ch)
        alpha=np.float32(best_alpha),
        beta=np.float32(best_beta),
        tau_bin=np.float32(tau_bin),
        tau_mc=np.float32(tau_mc),
        thresh_bin=np.float32(thresh_bin),
        elapsed_days=elapsed_days.astype(np.float32),
    )

    print(
        f"  Saved {out_npz} in {time.perf_counter() - t0:.1f}s | alpha={best_alpha}, beta={best_beta}d, "
        f"tau_bin={tau_bin:.4f}, tau_mc={tau_mc:.4f}, thresh={thresh_bin:.3f}",
        flush=True,
    )
    return {
        "mode_key": mode_key,
        "display_name": display_name,
        "alpha": float(best_alpha),
        "beta": float(best_beta),
        "tau_bin": float(tau_bin),
        "tau_mc": float(tau_mc),
        "thresh_bin": float(thresh_bin),
        "test_prob_bin": test_prob_bin,
        "test_prob_mc": test_prob_mc,
        "test_pred_bin": (test_prob_bin >= thresh_bin).astype(np.int64),
        "test_pred_mc": np.argmin(test_dists, axis=1),
    }


# ---------------------------------------------------------------------------
# Metrics, Plots & Mandya Point Predictions
# ---------------------------------------------------------------------------


def compute_overall_row(
    model_name: str,
    y_bin_true: np.ndarray,
    prob_bin: np.ndarray,
    pred_bin: np.ndarray,
    y_mc_true: np.ndarray,
    prob_mc: np.ndarray,
    pred_mc: np.ndarray,
    sugarcane_idx: int,
) -> list[dict[str, Any]]:
    """Compute Binary and Multi-class holdout metrics on locked test_20pct."""
    bin_row = {
        "model": model_name,
        "task": "binary",
        "n_test": int(len(y_bin_true)),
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

    from sklearn.preprocessing import label_binarize

    mc_roc = float(roc_auc_score(y_mc_true, prob_mc, multi_class="ovr", average="macro"))
    y_onehot = label_binarize(y_mc_true, classes=np.arange(prob_mc.shape[1]))
    mc_pr = float(np.mean([average_precision_score(y_onehot[:, c], prob_mc[:, c]) for c in range(prob_mc.shape[1])]))
    sc_bin_from_mc = (pred_mc == sugarcane_idx).astype(int)
    sc_true_mc = (y_mc_true == sugarcane_idx).astype(int)

    mc_row = {
        "model": model_name,
        "task": "multiclass",
        "n_test": int(len(y_mc_true)),
        "oa": float(accuracy_score(y_mc_true, pred_mc)),
        "balanced_accuracy": float(balanced_accuracy_score(y_mc_true, pred_mc)),
        "sugarcane_precision": float(precision_score(sc_true_mc, sc_bin_from_mc, zero_division=0)),
        "sugarcane_recall": float(recall_score(sc_true_mc, sc_bin_from_mc, zero_division=0)),
        "sugarcane_f1": float(f1_score(sc_true_mc, sc_bin_from_mc, zero_division=0)),
        "macro_f1": float(f1_score(y_mc_true, pred_mc, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_mc_true, pred_mc, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_mc_true, pred_mc)),
        "roc_auc": mc_roc,
        "pr_auc": mc_pr,
        "log_loss": float(log_loss(y_mc_true, np.clip(prob_mc, 1e-6, 1 - 1e-6), labels=np.arange(prob_mc.shape[1]))),
    }
    return [bin_row, mc_row]


def plot_test20_confusion(
    y_mc_true: np.ndarray,
    pred_mc: np.ndarray,
    y_bin_true: np.ndarray,
    pred_bin: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> None:
    """Save 300-DPI normalized 24-class + Binary Sugarcane holdout confusion matrices."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, (ax_mc, ax_bin) = plt.subplots(1, 2, figsize=(17.5, 9.2), gridspec_kw={"width_ratios": [4.0, 1.15]})

    cm = confusion_matrix(y_mc_true, pred_mc, labels=np.arange(len(classes)))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    supports = cm.sum(axis=1)
    ytick_labels = [f"{c} (n={n})" for c, n in zip(classes, supports)]

    im = ax_mc.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax_mc.set_xticks(np.arange(len(classes)))
    ax_mc.set_yticks(np.arange(len(classes)))
    ax_mc.set_xticklabels(classes, rotation=48, ha="right", fontsize=8.0)
    ax_mc.set_yticklabels(ytick_labels, fontsize=8.0)
    ax_mc.set_xlabel("Predicted Crop Class", fontsize=10.5, fontweight="bold")
    ax_mc.set_ylabel("True Crop Class (Locked 20% Holdout)", fontsize=10.5, fontweight="bold")
    ax_mc.set_title(
        f"24-Class Holdout Confusion Matrix (Prithvi-EO-2.0-600M + XGBoost | N={len(y_mc_true):,})",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            if val >= 0.08 or i == j:
                ax_mc.text(j, i, f"{val * 100:.0f}", ha="center", va="center", color="white" if val >= 0.50 else "#111827", fontsize=6.6)
    fig.colorbar(im, ax=ax_mc, fraction=0.024, pad=0.02, label="Row-Normalized Recall")

    cm_b = confusion_matrix(y_bin_true, pred_bin, labels=[0, 1])
    cm_bn = cm_b.astype(np.float64) / np.maximum(cm_b.sum(axis=1, keepdims=True), 1)
    ax_bin.imshow(cm_bn, cmap="Greens", vmin=0.0, vmax=1.0, aspect="equal")
    b_labels = ["Non-Sugarcane", "Sugarcane"]
    ax_bin.set_xticks([0, 1])
    ax_bin.set_yticks([0, 1])
    ax_bin.set_xticklabels(b_labels, fontsize=9.0, rotation=15, ha="right")
    ax_bin.set_yticklabels([f"{b_labels[0]}\n(n={cm_b[0].sum()})", f"{b_labels[1]}\n(n={cm_b[1].sum()})"], fontsize=9.0)
    ax_bin.set_xlabel("Predicted", fontsize=10.0, fontweight="bold")
    ax_bin.set_title("Binary Sugarcane Holdout (%)", fontsize=11.0, fontweight="bold", pad=10)
    for i in range(2):
        for j in range(2):
            v = cm_bn[i, j]
            ax_bin.text(j, i, f"{v * 100:.1f}%\n({cm_b[i, j]})", ha="center", va="center", color="white" if v >= 0.55 else "#111827", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_test20_per_crop_f1(per_crop_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300-DPI Per-Crop F1 comparison across top Prithvi GBDT vs L-TAE on test_20pct."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    m1 = per_crop_df[per_crop_df["model"] == "Prithvi-EO-2.0-600M + XGBoost"].copy()
    m2 = per_crop_df[per_crop_df["model"] == "L-TAE (Temporal Attention)"].copy().set_index("crop_label")
    m1 = m1[~m1["crop_label"].isin(["MACRO_AVG", "WEIGHTED_AVG"])].sort_values("f1_score", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(m1))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 9.6))
    ax.barh(y_pos + h / 2, m1["f1_score"], height=h, color="#059669", label="Prithvi-EO-2.0-600M + XGBoost (5-Fold)")
    ax.barh(y_pos - h / 2, [float(m2.loc[c, "f1_score"]) for c in m1["crop_label"]], height=h, color="#2563EB", alpha=0.88, label="L-TAE (Temporal Attention, 5-Fold)")

    for idx, rec in m1.iterrows():
        val = float(rec["f1_score"])
        sup = int(rec["support"])
        ax.text(val + 0.012, idx + h / 2, f"{val:.3f} (n={sup})", va="center", fontsize=8.0, color="#065F46", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(m1["crop_label"], fontsize=9.0)
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Locked 20% Holdout F1-Score", fontsize=10.5, fontweight="bold")
    ax.set_title("Per-Crop F1 across All 24 Classes (Locked 20% Holdout GT, N=3,245)", fontsize=12.0, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", color="#E5E7EB", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=9.0)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_mandya_points_predictions(d: dict[str, Any], fold_bundles: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    """Predict all 3,971 Mandya GT polygons cleanly using the 5-fold Prithvi-EO-2.0-600M + XGBoost bundle."""
    gt = d["gt"]
    classes = meta["classes"]
    mandya_mask = (gt["district"] == "Mandya").to_numpy()
    m_gt = gt.loc[mandya_mask].copy().reset_index(drop=True)
    X_m_ts = d["X_ts"][mandya_mask]
    X_m_emb = d["X_emb"][mandya_mask]

    p_bin_folds: list[np.ndarray] = []
    p_mc_folds: list[np.ndarray] = []
    for f in range(N_FOLDS):
        sc = joblib.load(BUNDLE_DIR / f"prithvi_scaler_fold{f}.joblib")
        pca = joblib.load(BUNDLE_DIR / f"prithvi_pca_fold{f}.joblib")
        X_m_f = np.hstack([X_m_ts, pca.transform(sc.transform(X_m_emb)).astype(np.float32)])
        xgb_b = joblib.load(BUNDLE_DIR / f"prithvi_xgb_binary_fold{f}.joblib")
        xgb_m = joblib.load(BUNDLE_DIR / f"prithvi_xgb_multiclass_fold{f}.joblib")
        p_bin_folds.append(xgb_b.predict_proba(X_m_f)[:, 1].astype(np.float64))
        p_mc_folds.append(xgb_m.predict_proba(X_m_f).astype(np.float64))

    prob_bin = np.mean(p_bin_folds, axis=0)
    prob_mc = np.mean(p_mc_folds, axis=0)
    thresh = float(meta["thresholds"]["Prithvi-EO-2.0-600M + XGBoost"])
    pred_mc_idx = np.argmax(prob_mc, axis=1)
    pred_bin = (prob_bin >= thresh).astype(int)

    mandya_pts = pd.DataFrame({
        "sample_id": m_gt["sample_id"].to_numpy(dtype=int),
        "true_crop": m_gt["crop_label"].to_numpy(),
        "predicted_crop": [classes[int(i)] for i in pred_mc_idx],
        "sugarcane_prob": np.round(prob_bin.astype(float), 4),
        "is_sugarcane_pred": pred_bin,
        "is_sugarcane_true": m_gt["is_sugarcane"].to_numpy(dtype=int),
        "split": m_gt["split"].to_numpy(),
        "fold_id": m_gt["fold_id"].to_numpy(dtype=int),
        "season": m_gt["season"].to_numpy(),
        "source_file": m_gt["source_file"].to_numpy(),
        "lat": np.round(m_gt["lat"].to_numpy(dtype=float), 6),
        "lon": np.round(m_gt["lon"].to_numpy(dtype=float), 6),
        "area_ha": np.round(m_gt["area_m2"].to_numpy(dtype=float) / 10000.0, 3),
    })
    mandya_pts.to_parquet(METRICS_DIR / "mandya_points_predictions.parquet", index=False)

    m_te = mandya_pts["split"] == "test_20pct"
    te_oa = accuracy_score(mandya_pts.loc[m_te, "true_crop"], mandya_pts.loc[m_te, "predicted_crop"])
    te_sc_f1 = f1_score(mandya_pts.loc[m_te, "is_sugarcane_true"], mandya_pts.loc[m_te, "is_sugarcane_pred"], zero_division=0)
    print(
        f"Mandya Holdout 20% (n={int(m_te.sum())}): 24-Class OA={te_oa:.4f}, Binary Sugarcane F1={te_sc_f1:.4f}",
        flush=True,
    )


def main() -> None:
    t_start = time.perf_counter()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    # Keep already-saved 5-fold checkpoints so long training resumes cleanly

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"High-Accuracy Streamlined 6-Core / 8-Option Training on device={device}", flush=True)

    d = load_v2_datasets()
    tr, te = d["train_mask"], d["test_mask"]
    le = d["label_encoder"]
    classes = le.classes_.tolist()
    n_classes = len(classes)
    sc_idx = d["sugarcane_idx"]

    print(
        f"Dataset v2: total={len(d['gt']):,} | train_80pct={int(tr.sum()):,} | "
        f"test_20pct (locked)={int(te.sum()):,} | n_classes={n_classes}",
        flush=True,
    )

    # 1. Precompute & persist 5-fold 95%-var PCA (128-256 dims)
    fold_bundles = prepare_fold_pca_features(
        d["X_ts"][tr], d["X_emb"][tr], d["folds"][tr], d["X_ts"][te], d["X_emb"][te]
    )
    pca_dims_per_fold: list[int] = []
    for fb in fold_bundles:
        f = fb["fold"]
        pca_dims_per_fold.append(fb["n_comp"])
        joblib.dump(fb["scaler"], BUNDLE_DIR / f"prithvi_scaler_fold{f}.joblib")
        joblib.dump(fb["pca"], BUNDLE_DIR / f"prithvi_pca_fold{f}.joblib")

    # 2. Tune (50 Optuna trials) & train 5-fold Prithvi+XGBoost and Prithvi+LightGBM
    xgb_bin = tune_and_train_prithvi_gbdt("xgb", "binary", fold_bundles, d["y_bin"][tr], 2)
    xgb_mc = tune_and_train_prithvi_gbdt("xgb", "multiclass", fold_bundles, d["y_mc"][tr], n_classes)
    lgb_bin = tune_and_train_prithvi_gbdt("lgb", "binary", fold_bundles, d["y_bin"][tr], 2)
    lgb_mc = tune_and_train_prithvi_gbdt("lgb", "multiclass", fold_bundles, d["y_mc"][tr], n_classes)

    # 3. Train 5-fold CUDA DL ensembles (TempCNN, 1D-ResNet, L-TAE)
    dl_results: dict[tuple[str, str], dict[str, Any]] = {}
    seq_scalers_saved = False
    for arch in ["tempcnn", "resnet1d", "ltae"]:
        for task, y_tr_t in [("binary", d["y_bin"][tr]), ("multiclass", d["y_mc"][tr])]:
            res = train_5fold_dl_architecture(
                arch, task, d["X_seq"][tr], y_tr_t, d["folds"][tr], d["X_seq"][te],
                d["elapsed_days"], n_classes, device,
            )
            dl_results[(arch, task)] = res
            if not seq_scalers_saved:
                np.savez(BUNDLE_DIR / "s1s2_seq_scalers.npz", means=res["means"], stds=res["stds"])
                seq_scalers_saved = True

    # 4. Train Multi-Prototype K=3 Medoids TWDTW for 3 Sensor Modes separately
    twdtw_results: dict[str, dict[str, Any]] = {}
    twdtw_sensor_rows: list[dict[str, Any]] = []
    for m_key, m_disp, ch_idx, out_npz in TWDTW_MODES:
        tw_res = train_and_eval_twdtw_sensor_mode(
            m_key, m_disp, ch_idx, out_npz,
            d["X_seq"][tr], d["y_bin"][tr], d["y_mc"][tr], d["folds"][tr],
            d["X_seq"][te], d["elapsed_days"], n_classes, sc_idx,
        )
        twdtw_results[m_key] = tw_res

    # 5. Evaluate ALL 8 options strictly on untouched locked test_20pct
    y_bin_te = d["y_bin"][te]
    y_mc_te = d["y_mc"][te]

    eval_specs = [
        (
            "Prithvi-EO-2.0-600M + XGBoost",
            xgb_bin["test_probs"],
            (xgb_bin["test_probs"] >= xgb_bin["thresh_bin"]).astype(int),
            xgb_mc["test_probs"],
            np.argmax(xgb_mc["test_probs"], axis=1),
            xgb_bin["thresh_bin"],
        ),
        (
            "Prithvi-EO-2.0-600M + LightGBM",
            lgb_bin["test_probs"],
            (lgb_bin["test_probs"] >= lgb_bin["thresh_bin"]).astype(int),
            lgb_mc["test_probs"],
            np.argmax(lgb_mc["test_probs"], axis=1),
            lgb_bin["thresh_bin"],
        ),
        (
            "1D-CNN (TempCNN)",
            dl_results[("tempcnn", "binary")]["test_probs"],
            (dl_results[("tempcnn", "binary")]["test_probs"] >= dl_results[("tempcnn", "binary")]["thresh_bin"]).astype(int),
            dl_results[("tempcnn", "multiclass")]["test_probs"],
            np.argmax(dl_results[("tempcnn", "multiclass")]["test_probs"], axis=1),
            dl_results[("tempcnn", "binary")]["thresh_bin"],
        ),
        (
            "1D-ResNet (ResNet-18)",
            dl_results[("resnet1d", "binary")]["test_probs"],
            (dl_results[("resnet1d", "binary")]["test_probs"] >= dl_results[("resnet1d", "binary")]["thresh_bin"]).astype(int),
            dl_results[("resnet1d", "multiclass")]["test_probs"],
            np.argmax(dl_results[("resnet1d", "multiclass")]["test_probs"], axis=1),
            dl_results[("resnet1d", "binary")]["thresh_bin"],
        ),
        (
            "L-TAE (Temporal Attention)",
            dl_results[("ltae", "binary")]["test_probs"],
            (dl_results[("ltae", "binary")]["test_probs"] >= dl_results[("ltae", "binary")]["thresh_bin"]).astype(int),
            dl_results[("ltae", "multiclass")]["test_probs"],
            np.argmax(dl_results[("ltae", "multiclass")]["test_probs"], axis=1),
            dl_results[("ltae", "binary")]["thresh_bin"],
        ),
    ]
    for m_key, m_disp, _, _ in TWDTW_MODES:
        tw_r = twdtw_results[m_key]
        eval_specs.append(
            (m_disp, tw_r["test_prob_bin"], tw_r["test_pred_bin"], tw_r["test_prob_mc"], tw_r["test_pred_mc"], tw_r["thresh_bin"])
        )

    thresholds_map: dict[str, float] = {}
    overall_rows: list[dict[str, Any]] = []
    per_crop_rows: list[dict[str, Any]] = []

    for mname, p_bin, pred_bin, p_mc, pred_mc, th in eval_specs:
        thresholds_map[mname] = float(th)
        rows_2 = compute_overall_row(mname, y_bin_te, p_bin, pred_bin, y_mc_te, p_mc, pred_mc, sc_idx)
        overall_rows.extend(rows_2)
        if mname.startswith("TWDTW"):
            tw_key = next(k for k, disp, _, _ in TWDTW_MODES if disp == mname)
            tw_info = twdtw_results[tw_key]
            for r in rows_2:
                twdtw_sensor_rows.append({**r, "alpha": tw_info["alpha"], "beta": tw_info["beta"], "n_prototypes": TWDTW_K_PROTOS})

        rep = classification_report(
            y_mc_te, pred_mc, labels=np.arange(n_classes), target_names=classes, output_dict=True, zero_division=0
        )
        for cname in classes:
            per_crop_rows.append({
                "model": mname, "crop_label": cname,
                "precision": round(float(rep[cname]["precision"]), 4),
                "recall": round(float(rep[cname]["recall"]), 4),
                "f1_score": round(float(rep[cname]["f1-score"]), 4),
                "support": int(rep[cname]["support"]),
            })
        for avg_key, tag in [("macro avg", "MACRO_AVG"), ("weighted avg", "WEIGHTED_AVG")]:
            per_crop_rows.append({
                "model": mname, "crop_label": tag,
                "precision": round(float(rep[avg_key]["precision"]), 4),
                "recall": round(float(rep[avg_key]["recall"]), 4),
                "f1_score": round(float(rep[avg_key]["f1-score"]), 4),
                "support": int(rep[avg_key]["support"]),
            })

    overall_df = pd.DataFrame(overall_rows)
    per_crop_df = pd.DataFrame(per_crop_rows)
    twdtw_df = pd.DataFrame(twdtw_sensor_rows)

    overall_df.to_csv(METRICS_DIR / "test_20pct_overall_metrics.csv", index=False)
    per_crop_df.to_csv(METRICS_DIR / "test_20pct_per_crop_report.csv", index=False)
    twdtw_df.to_csv(METRICS_DIR / "twdtw_sensor_comparison.csv", index=False)

    meta_bundle = {
        "classes": classes,
        "class_to_idx": {c: int(i) for i, c in enumerate(classes)},
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
        "sugarcane_idx": sc_idx,
        "n_folds": N_FOLDS,
        "n_train_80pct": int(tr.sum()),
        "n_test_20pct": int(te.sum()),
        "ts_feature_cols": d["ts_cols"],
        "emb_feature_cols": d["emb_cols"],
        "elapsed_days": [float(x) for x in d["elapsed_days"]],
        "prithvi_pca_dims_per_fold": pca_dims_per_fold,
        "supported_models": CANONICAL_MODELS,
        "thresholds": thresholds_map,
        "optuna_trials": N_OPTUNA_TRIALS,
        "dl_epochs": DL_EPOCHS,
        "twdtw_k_prototypes": TWDTW_K_PROTOS,
    }
    (BUNDLE_DIR / "label_encoder.json").write_text(json.dumps(meta_bundle, indent=2), encoding="utf-8")

    # Figures & Mandya point predictions
    xgb_pred_mc = np.argmax(xgb_mc["test_probs"], axis=1)
    xgb_pred_bin = (xgb_bin["test_probs"] >= xgb_bin["thresh_bin"]).astype(int)
    plot_test20_confusion(y_mc_te, xgb_pred_mc, y_bin_te, xgb_pred_bin, classes, FIGURES_DIR / "fig_test20_confusion.png")
    plot_test20_per_crop_f1(per_crop_df, FIGURES_DIR / "fig_test20_per_crop_f1.png")
    compute_mandya_points_predictions(d, fold_bundles, meta_bundle)

    print(f"\nCompleted full high-accuracy 6-core / 8-option training in {time.perf_counter() - t_start:.1f}s!", flush=True)
    print("\n=== LOCKED 20% GT HOLDOUT METRICS (ALL 8 OPTIONS) ===")
    print(overall_df[["model", "task", "oa", "sugarcane_f1", "macro_f1", "kappa", "roc_auc", "pr_auc"]].to_string(index=False))
    print("\n=== TWDTW SENSOR COMPARISON (K=3 MEDOIDS) ===")
    print(twdtw_df[["model", "task", "alpha", "beta", "oa", "sugarcane_f1", "macro_f1", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
