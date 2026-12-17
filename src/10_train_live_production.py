"""Train Production Models on 80% GT Split & Evaluate on Locked 20% Holdout GT.

Uses data/processed/master_gt_v2.gpkg, gt_timeseries_v2.parquet, and
prithvi_embeddings_v2.parquet. Strictly separates:
  - split == 'train_80pct' (12,983 polygons, 5 spatial CV folds fold_id 0..4)
  - split == 'test_20pct'  (3,245 polygons, fold_id == -1, UNTOUCHED until final eval)

Production Models trained strictly on train_80pct:
  1. Full Prithvi + S1 + S2 Ensemble: LightGBM + XGBoost soft-voting (Binary & 24-class)
  2. Fast S1 + S2 Live Fallback:       LightGBM + L-TAE ensemble (Binary & 24-class)
  3. TWDTW Reference Templates:        Numba TWDTW median crop curves (train_80pct only)

Outputs:
  - outputs/metrics/test_20pct_overall_metrics.csv
  - outputs/metrics/test_20pct_per_crop_report.csv
  - outputs/figures/fig_test20_confusion.png (300 DPI)
  - outputs/figures/fig_test20_per_crop_f1.png (300 DPI)
  - outputs/models/live_bundle/ (models, scalers, full-80% PCA, L-TAE weights, TWDTW, label_encoder.json)
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F
import xgboost as xgb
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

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
ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
INDEX_PREFIXES = ("RVI_", "BR_", "NDVI_", "EVI_", "SAVI_")
N_STEPS = 24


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
    """Choose binary threshold maximizing F1 strictly on training OOF probabilities."""
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best = float(thresh[int(np.argmax(f1s))])
    return float(np.clip(best, 0.20, 0.80))


def _fit_prithvi_gbdt_cv_and_full(
    X_ts_tr: np.ndarray,
    X_emb_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    task: str,
    n_classes: int,
    X_ts_test: np.ndarray,
    X_emb_test: np.ndarray,
) -> dict[str, Any]:
    """Run 5-fold CV inside train_80pct to pick PCA dims, early-stop iters & blend weight, then refit on all 80%."""
    t0 = time.perf_counter()
    print(f"\n--- Training Production Model 1 (Prithvi+S1+S2 XGB+LGB) [{task}] ---", flush=True)

    # Compare n_pca in {64, 128} cleanly via 5-fold CV inside train_80pct
    best_pca_score = -1.0
    best_result: dict[str, Any] = {}

    for n_pca in [64, 128]:
        oof_xgb = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
        oof_lgb = np.zeros_like(oof_xgb)
        xgb_iters: list[int] = []
        lgb_iters: list[int] = []

        for f in range(N_FOLDS):
            tr_idx = folds_tr != f
            va_idx = folds_tr == f

            sc = StandardScaler()
            emb_tr_s = sc.fit_transform(X_emb_tr[tr_idx])
            emb_va_s = sc.transform(X_emb_tr[va_idx])
            pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
            X_tr_f = np.hstack([X_ts_tr[tr_idx], pca.fit_transform(emb_tr_s).astype(np.float32)])
            X_va_f = np.hstack([X_ts_tr[va_idx], pca.transform(emb_va_s).astype(np.float32)])

            if task == "binary":
                spw = float((y_tr[tr_idx] == 0).sum() / max(1, (y_tr[tr_idx] == 1).sum()))
                sw_tr = None
                xgb_clf = xgb.XGBClassifier(
                    n_estimators=700,
                    learning_rate=0.04,
                    max_depth=7,
                    min_child_weight=5.0,
                    subsample=0.82,
                    colsample_bytree=0.65,
                    reg_alpha=0.05,
                    reg_lambda=1.5,
                    gamma=0.6,
                    scale_pos_weight=spw,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    early_stopping_rounds=35,
                    tree_method="hist",
                    device="cuda",
                    n_jobs=-1,
                    random_state=RANDOM_STATE + f,
                )
                lgb_clf = lgb.LGBMClassifier(
                    n_estimators=700,
                    learning_rate=0.04,
                    num_leaves=45,
                    max_depth=8,
                    min_child_samples=35,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=0.1,
                    reg_lambda=0.5,
                    class_weight="balanced",
                    objective="binary",
                    n_jobs=-1,
                    random_state=RANDOM_STATE + f,
                    verbose=-1,
                )
            else:
                sw_tr = compute_sample_weight("balanced", y_tr[tr_idx])
                xgb_clf = xgb.XGBClassifier(
                    n_estimators=700,
                    learning_rate=0.045,
                    max_depth=5,
                    min_child_weight=4.0,
                    subsample=0.78,
                    colsample_bytree=0.65,
                    reg_alpha=0.05,
                    reg_lambda=1.5,
                    gamma=0.2,
                    objective="multi:softprob",
                    num_class=n_classes,
                    eval_metric="mlogloss",
                    early_stopping_rounds=35,
                    tree_method="hist",
                    device="cuda",
                    n_jobs=-1,
                    random_state=RANDOM_STATE + f,
                )
                lgb_clf = lgb.LGBMClassifier(
                    n_estimators=700,
                    learning_rate=0.045,
                    num_leaves=36,
                    max_depth=7,
                    min_child_samples=40,
                    subsample=0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    class_weight="balanced",
                    objective="multiclass",
                    num_class=n_classes,
                    n_jobs=-1,
                    random_state=RANDOM_STATE + f,
                    verbose=-1,
                )

            xgb_clf.fit(X_tr_f, y_tr[tr_idx], sample_weight=sw_tr, eval_set=[(X_va_f, y_tr[va_idx])], verbose=False)
            bi_x = getattr(xgb_clf, "best_iteration", None)
            xgb_iters.append(int(bi_x) + 1 if bi_x is not None else 250)

            lgb_clf.fit(
                X_tr_f,
                y_tr[tr_idx],
                eval_set=[(X_va_f, y_tr[va_idx])],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            bi_l = getattr(lgb_clf, "best_iteration_", None)
            lgb_iters.append(int(bi_l) if bi_l is not None and bi_l > 0 else 250)

            if task == "binary":
                oof_xgb[va_idx] = xgb_clf.predict_proba(X_va_f)[:, 1]
                oof_lgb[va_idx] = lgb_clf.predict_proba(X_va_f)[:, 1]
            else:
                oof_xgb[va_idx] = xgb_clf.predict_proba(X_va_f)
                oof_lgb[va_idx] = lgb_clf.predict_proba(X_va_f)

        # Tune blend weight w_xgb strictly on train_80pct OOF
        best_w = 0.5
        best_w_score = -1.0
        for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
            blend = w * oof_xgb + (1.0 - w) * oof_lgb
            if task == "binary":
                sc_val = float(average_precision_score(y_tr, blend))
            else:
                sc_val = float(f1_score(y_tr, np.argmax(blend, axis=1), average="macro", zero_division=0))
            if sc_val > best_w_score:
                best_w_score = sc_val
                best_w = w

        metric_label = "PR-AUC" if task == "binary" else "Macro-F1"
        print(
            f"  [n_pca={n_pca}] train_80pct 5-fold OOF {metric_label}: "
            f"XGB={(average_precision_score(y_tr, oof_xgb) if task=='binary' else f1_score(y_tr, np.argmax(oof_xgb, 1), average='macro')):.4f} | "
            f"LGB={(average_precision_score(y_tr, oof_lgb) if task=='binary' else f1_score(y_tr, np.argmax(oof_lgb, 1), average='macro')):.4f} | "
            f"Blend(w={best_w:.1f})={best_w_score:.4f}",
            flush=True,
        )

        if best_w_score > best_pca_score:
            best_pca_score = best_w_score
            best_result = {
                "n_pca": n_pca,
                "w_xgb": best_w,
                "xgb_iters": max(80, int(round(float(np.median(xgb_iters)) * 1.10))),
                "lgb_iters": max(80, int(round(float(np.median(lgb_iters)) * 1.10))),
                "oof_blend": best_w * oof_xgb + (1.0 - best_w) * oof_lgb,
            }

    n_pca = best_result["n_pca"]
    w_xgb = best_result["w_xgb"]
    thresh_bin = _find_opt_bin_threshold(y_tr, best_result["oof_blend"]) if task == "binary" else 0.5

    # Refit fold-free StandardScaler + PCA + final models on ALL 100% of train_80pct
    full_scaler = StandardScaler()
    emb_tr_scaled = full_scaler.fit_transform(X_emb_tr)
    emb_te_scaled = full_scaler.transform(X_emb_test)

    full_pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
    X_tr_full = np.hstack([X_ts_tr, full_pca.fit_transform(emb_tr_scaled).astype(np.float32)])
    X_te_full = np.hstack([X_ts_test, full_pca.transform(emb_te_scaled).astype(np.float32)])

    if task == "binary":
        spw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        sw_full = None
        final_xgb = xgb.XGBClassifier(
            n_estimators=best_result["xgb_iters"],
            learning_rate=0.04,
            max_depth=7,
            min_child_weight=5.0,
            subsample=0.82,
            colsample_bytree=0.65,
            reg_alpha=0.05,
            reg_lambda=1.5,
            gamma=0.6,
            scale_pos_weight=spw,
            objective="binary:logistic",
            tree_method="hist",
            device="cuda",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        final_lgb = lgb.LGBMClassifier(
            n_estimators=best_result["lgb_iters"],
            learning_rate=0.04,
            num_leaves=45,
            max_depth=8,
            min_child_samples=35,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight="balanced",
            objective="binary",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    else:
        sw_full = compute_sample_weight("balanced", y_tr)
        final_xgb = xgb.XGBClassifier(
            n_estimators=best_result["xgb_iters"],
            learning_rate=0.045,
            max_depth=5,
            min_child_weight=4.0,
            subsample=0.78,
            colsample_bytree=0.65,
            reg_alpha=0.05,
            reg_lambda=1.5,
            gamma=0.2,
            objective="multi:softprob",
            num_class=n_classes,
            tree_method="hist",
            device="cuda",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        final_lgb = lgb.LGBMClassifier(
            n_estimators=best_result["lgb_iters"],
            learning_rate=0.045,
            num_leaves=36,
            max_depth=7,
            min_child_samples=40,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            objective="multiclass",
            num_class=n_classes,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    final_xgb.fit(X_tr_full, y_tr, sample_weight=sw_full, verbose=False)
    final_lgb.fit(X_tr_full, y_tr)

    if task == "binary":
        test_prob_xgb = final_xgb.predict_proba(X_te_full)[:, 1].astype(np.float32)
        test_prob_lgb = final_lgb.predict_proba(X_te_full)[:, 1].astype(np.float32)
    else:
        test_prob_xgb = final_xgb.predict_proba(X_te_full).astype(np.float32)
        test_prob_lgb = final_lgb.predict_proba(X_te_full).astype(np.float32)

    test_prob_ens = (w_xgb * test_prob_xgb + (1.0 - w_xgb) * test_prob_lgb).astype(np.float32)
    print(
        f"  Refitted Full-80% Production Model 1 [{task}] in {time.perf_counter() - t0:.1f}s "
        f"(n_pca={n_pca}, xgb_iters={best_result['xgb_iters']}, lgb_iters={best_result['lgb_iters']}, w_xgb={w_xgb:.1f})",
        flush=True,
    )
    return {
        "n_pca": n_pca,
        "w_xgb": w_xgb,
        "thresh_bin": thresh_bin,
        "scaler": full_scaler,
        "pca": full_pca,
        "xgb_model": final_xgb,
        "lgb_model": final_lgb,
        "test_prob_xgb": test_prob_xgb,
        "test_prob_lgb": test_prob_lgb,
        "test_prob_ens": test_prob_ens,
    }


def _train_ltae_epoch_loop(
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    task: str,
    elapsed_days: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    X_seq_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    patience: int = 8,
    seed: int = RANDOM_STATE,
) -> tuple[dict[str, torch.Tensor], int, np.ndarray | None]:
    """Train LTAENet on CUDA with FocalLoss + CosineAnnealingLR (with or without early-stopping val split)."""
    dl_mod.set_global_seed(seed)
    model = dl_mod.LTAENet(in_channels=5, n_classes=n_classes, elapsed_days=elapsed_days).to(device)
    alpha_pow = 0.70 if task == "binary" else 0.55
    alpha_w = dl_mod.compute_class_weights(y_tr, n_classes, power=alpha_pow).to(device)
    criterion = dl_mod.FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    x_tr_t = torch.from_numpy(X_seq_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    x_va_t = torch.from_numpy(X_seq_va).to(device) if X_seq_va is not None else None

    best_score = -1.0
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    min_epochs = min(12, max(1, epochs // 4))

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr_t), device=device)
        for start in range(0, len(x_tr_t), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x_tr_t[idx])
                loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if x_va_t is not None and y_va is not None:
            model.eval()
            with torch.inference_mode():
                va_logits = model(x_va_t)
                va_preds = va_logits.argmax(dim=-1).cpu().numpy()
            score = float(f1_score(y_va, va_preds, average="macro", zero_division=0))
            if score > best_score + 1e-5:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if epoch >= min_epochs and no_improve >= patience:
                break

    if x_va_t is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return best_state, epochs, None

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        va_probs = F.softmax(model(x_va_t), dim=-1).cpu().numpy().astype(np.float32)
    return best_state, best_epoch, va_probs


def _fit_fast_s1s2_ensemble(
    X_ts_tr: np.ndarray,
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    elapsed_days: np.ndarray,
    task: str,
    n_classes: int,
    X_ts_test: np.ndarray,
    X_seq_test: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Train Fast S1+S2 Live Fallback (LightGBM + L-TAE) via 5-fold CV inside train_80pct then refit full 80%."""
    t0 = time.perf_counter()
    print(f"\n--- Training Production Model 2 (Fast S1+S2 LightGBM + L-TAE) [{task}] ---", flush=True)

    oof_lgb = np.zeros(len(y_tr), dtype=np.float32) if task == "binary" else np.zeros((len(y_tr), n_classes), dtype=np.float32)
    oof_ltae = np.zeros_like(oof_lgb)
    lgb_iters: list[int] = []
    ltae_epochs: list[int] = []

    for f in range(N_FOLDS):
        tr_idx = folds_tr != f
        va_idx = folds_tr == f

        # 1) LightGBM on S1+S2 155 tabular features
        if task == "binary":
            lgb_clf = lgb.LGBMClassifier(
                n_estimators=700,
                learning_rate=0.04,
                num_leaves=45,
                max_depth=8,
                min_child_samples=35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=0.1,
                reg_lambda=0.5,
                class_weight="balanced",
                objective="binary",
                n_jobs=-1,
                random_state=RANDOM_STATE + f,
                verbose=-1,
            )
        else:
            lgb_clf = lgb.LGBMClassifier(
                n_estimators=700,
                learning_rate=0.045,
                num_leaves=36,
                max_depth=7,
                min_child_samples=40,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=0.1,
                reg_lambda=1.0,
                class_weight="balanced",
                objective="multiclass",
                num_class=n_classes,
                n_jobs=-1,
                random_state=RANDOM_STATE + f,
                verbose=-1,
            )

        lgb_clf.fit(
            X_ts_tr[tr_idx],
            y_tr[tr_idx],
            eval_set=[(X_ts_tr[va_idx], y_tr[va_idx])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        bi = getattr(lgb_clf, "best_iteration_", None)
        lgb_iters.append(int(bi) if bi is not None and bi > 0 else 250)
        if task == "binary":
            oof_lgb[va_idx] = lgb_clf.predict_proba(X_ts_tr[va_idx])[:, 1]
        else:
            oof_lgb[va_idx] = lgb_clf.predict_proba(X_ts_tr[va_idx])

        # 2) L-TAE on standardized (N, 24, 5) S1+S2 sequence
        mean_f = X_seq_tr[tr_idx].mean(axis=(0, 1), keepdims=True)
        std_f = np.where(X_seq_tr[tr_idx].std(axis=(0, 1), keepdims=True) > 1e-8, X_seq_tr[tr_idx].std(axis=(0, 1), keepdims=True), 1.0)
        seq_tr_s = ((X_seq_tr[tr_idx] - mean_f) / std_f).astype(np.float32)
        seq_va_s = ((X_seq_tr[va_idx] - mean_f) / std_f).astype(np.float32)

        _, best_ep, va_probs = _train_ltae_epoch_loop(
            X_seq_tr=seq_tr_s,
            y_tr=y_tr[tr_idx],
            n_classes=2 if task == "binary" else n_classes,
            task=task,
            elapsed_days=elapsed_days,
            device=device,
            epochs=45,
            batch_size=256,
            lr=1.5e-3,
            X_seq_va=seq_va_s,
            y_va=y_tr[va_idx],
            patience=9,
            seed=RANDOM_STATE + f,
        )
        ltae_epochs.append(best_ep)
        assert va_probs is not None
        if task == "binary":
            oof_ltae[va_idx] = va_probs[:, 1]
        else:
            oof_ltae[va_idx] = va_probs

    # Tune LightGBM + L-TAE blend weight strictly on train_80pct OOF
    best_w_lgb = 0.6
    best_w_score = -1.0
    for w in [0.4, 0.5, 0.6, 0.7, 0.8]:
        blend = w * oof_lgb + (1.0 - w) * oof_ltae
        sc_val = float(average_precision_score(y_tr, blend)) if task == "binary" else float(f1_score(y_tr, np.argmax(blend, 1), average="macro", zero_division=0))
        if sc_val > best_w_score:
            best_w_score = sc_val
            best_w_lgb = w

    metric_label = "PR-AUC" if task == "binary" else "Macro-F1"
    print(
        f"  train_80pct 5-fold OOF {metric_label}: "
        f"LGB={(average_precision_score(y_tr, oof_lgb) if task=='binary' else f1_score(y_tr, np.argmax(oof_lgb, 1), average='macro')):.4f} | "
        f"L-TAE={(average_precision_score(y_tr, oof_ltae) if task=='binary' else f1_score(y_tr, np.argmax(oof_ltae, 1), average='macro')):.4f} | "
        f"Blend(w_lgb={best_w_lgb:.1f})={best_w_score:.4f}",
        flush=True,
    )

    oof_blend = best_w_lgb * oof_lgb + (1.0 - best_w_lgb) * oof_ltae
    thresh_bin = _find_opt_bin_threshold(y_tr, oof_blend) if task == "binary" else 0.5

    # Refit final LightGBM + L-TAE on ALL 100% of train_80pct
    final_lgb_iters = max(80, int(round(float(np.median(lgb_iters)) * 1.10)))
    final_ltae_epochs = max(16, int(round(float(np.median(ltae_epochs)) * 1.05)))

    if task == "binary":
        final_lgb = lgb.LGBMClassifier(
            n_estimators=final_lgb_iters,
            learning_rate=0.04,
            num_leaves=45,
            max_depth=8,
            min_child_samples=35,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight="balanced",
            objective="binary",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    else:
        final_lgb = lgb.LGBMClassifier(
            n_estimators=final_lgb_iters,
            learning_rate=0.045,
            num_leaves=36,
            max_depth=7,
            min_child_samples=40,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            objective="multiclass",
            num_class=n_classes,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    final_lgb.fit(X_ts_tr, y_tr)

    seq_mean = X_seq_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    seq_std = np.where(X_seq_tr.std(axis=(0, 1), keepdims=True) > 1e-8, X_seq_tr.std(axis=(0, 1), keepdims=True), 1.0).astype(np.float32)
    X_seq_tr_s = ((X_seq_tr - seq_mean) / seq_std).astype(np.float32)
    X_seq_te_s = ((X_seq_test - seq_mean) / seq_std).astype(np.float32)

    final_state, _, _ = _train_ltae_epoch_loop(
        X_seq_tr=X_seq_tr_s,
        y_tr=y_tr,
        n_classes=2 if task == "binary" else n_classes,
        task=task,
        elapsed_days=elapsed_days,
        device=device,
        epochs=final_ltae_epochs,
        batch_size=256,
        lr=1.5e-3,
        seed=RANDOM_STATE,
    )

    ltae_model = dl_mod.LTAENet(in_channels=5, n_classes=2 if task == "binary" else n_classes, elapsed_days=elapsed_days).to(device)
    ltae_model.load_state_dict({k: v.to(device) for k, v in final_state.items()})
    ltae_model.eval()
    with torch.inference_mode():
        test_ltae_logits = ltae_model(torch.from_numpy(X_seq_te_s).to(device))
        test_ltae_probs_full = F.softmax(test_ltae_logits, dim=-1).cpu().numpy().astype(np.float32)

    if task == "binary":
        test_prob_lgb = final_lgb.predict_proba(X_ts_test)[:, 1].astype(np.float32)
        test_prob_ltae = test_ltae_probs_full[:, 1]
    else:
        test_prob_lgb = final_lgb.predict_proba(X_ts_test).astype(np.float32)
        test_prob_ltae = test_ltae_probs_full

    test_prob_ens = (best_w_lgb * test_prob_lgb + (1.0 - best_w_lgb) * test_prob_ltae).astype(np.float32)
    print(
        f"  Refitted Full-80% Production Model 2 [{task}] in {time.perf_counter() - t0:.1f}s "
        f"(lgb_iters={final_lgb_iters}, ltae_epochs={final_ltae_epochs}, w_lgb={best_w_lgb:.1f})",
        flush=True,
    )
    return {
        "w_lgb": best_w_lgb,
        "thresh_bin": thresh_bin,
        "lgb_model": final_lgb,
        "ltae_state": final_state,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "test_prob_lgb": test_prob_lgb,
        "test_prob_ltae": test_prob_ltae,
        "test_prob_ens": test_prob_ens,
    }


def _fit_twdtw_train80_and_eval_test20(
    X_seq_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_mc_tr: np.ndarray,
    folds_tr: np.ndarray,
    X_seq_test: np.ndarray,
    elapsed_days: np.ndarray,
    n_classes: int,
    sc_idx: int,
) -> dict[str, Any]:
    """Tune (alpha, beta) inside train_80pct CV, build templates on all train_80pct, and score test_20pct."""
    t0 = time.perf_counter()
    print("\n--- Building TWDTW Reference Templates on train_80pct ---", flush=True)

    # Precompute fold z-scored val arrays + median templates inside train_80pct
    inner_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f in range(N_FOLDS):
        tr_m = folds_tr != f
        va_m = folds_tr == f
        mu, sd, tmpl = tw_mod.fit_standardizer_and_templates(X_seq_tr[tr_m], y_mc_tr[tr_m], n_classes)
        inner_splits.append((va_m, tw_mod.apply_zscore(X_seq_tr[va_m], mu, sd), tmpl))

    best_score = -1.0
    best_alpha, best_beta = 0.05, 45.0
    best_oof_dists = None

    for alpha in [0.05, 0.10, 0.15]:
        for beta in [40.0, 45.0, 55.0]:
            tw = tw_mod.compute_logistic_time_weights(elapsed_days, alpha, beta)
            oof_dists = np.empty((len(X_seq_tr), n_classes), dtype=np.float64)
            for va_m, X_va_z, tmpl in inner_splits:
                oof_dists[va_m] = tw_mod.compute_twdtw_distance_matrix(X_va_z, tmpl, tw)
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

    # Fit full train_80pct channel z-score + 24-class median templates
    mean_full, std_full, templates_full = tw_mod.fit_standardizer_and_templates(X_seq_tr, y_mc_tr, n_classes)
    tw_full = tw_mod.compute_logistic_time_weights(elapsed_days, best_alpha, best_beta)
    X_test_z = tw_mod.apply_zscore(X_seq_test, mean_full, std_full)
    test_dists = tw_mod.compute_twdtw_distance_matrix(X_test_z, templates_full, tw_full)

    d_sc_te, d_non_te, _ = tw_mod.split_binary_distances(test_dists, sc_idx)
    test_prob_bin = tw_mod.softmax_negative_distances(np.column_stack([d_non_te, d_sc_te]), tau_bin)[:, 1].astype(np.float32)
    test_prob_mc = tw_mod.softmax_negative_distances(test_dists, tau_mc).astype(np.float32)
    # Closest template argmin matches d_sc < d_non_sc threshold 0.5
    print(
        f"  TWDTW finished in {time.perf_counter() - t0:.1f}s | alpha={best_alpha}, beta={best_beta}d, "
        f"tau_bin={tau_bin:.4f}, tau_mc={tau_mc:.4f}",
        flush=True,
    )
    return {
        "alpha": float(best_alpha),
        "beta": float(best_beta),
        "tau_bin": float(tau_bin),
        "tau_mc": float(tau_mc),
        "mean": mean_full.astype(np.float32),
        "std": std_full.astype(np.float32),
        "templates": templates_full.astype(np.float32),
        "test_prob_bin": test_prob_bin,
        "test_prob_mc": test_prob_mc,
        "test_pred_mc": np.argmin(test_dists, axis=1),
        "test_pred_bin": (d_sc_te < d_non_te).astype(np.int64),
    }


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
    """Compute standardized Binary and Multi-class metrics on locked test_20pct."""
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

    mc_roc = float(roc_auc_score(y_mc_true, prob_mc, multi_class="ovr", average="macro"))
    from sklearn.preprocessing import label_binarize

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
    """Save 300-DPI white-background normalized 24-class confusion matrix + Binary Sugarcane panel."""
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
        f"24-Class Holdout Confusion Matrix (Prithvi+S1+S2 Ensemble | N={len(y_mc_true):,})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            if val >= 0.08 or i == j:
                txt_col = "white" if val >= 0.50 else "#111827"
                ax_mc.text(j, i, f"{val * 100:.0f}", ha="center", va="center", color=txt_col, fontsize=6.6)

    fig.colorbar(im, ax=ax_mc, fraction=0.024, pad=0.02, label="Row-Normalized Recall")

    # Binary Sugarcane 2x2 panel
    cm_b = confusion_matrix(y_bin_true, pred_bin, labels=[0, 1])
    cm_bn = cm_b.astype(np.float64) / np.maximum(cm_b.sum(axis=1, keepdims=True), 1)
    ax_bin.imshow(cm_bn, cmap="Reds", vmin=0.0, vmax=1.0, aspect="equal")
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
    """Save 300-DPI horizontal bar chart of Per-Crop F1 across all 24 classes on test_20pct."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    m1 = per_crop_df[per_crop_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)"].copy()
    m2 = per_crop_df[per_crop_df["model"] == "Fast S1+S2 Ensemble (LGB+LTAE)"].copy().set_index("crop_label")
    m1 = m1[~m1["crop_label"].isin(["MACRO_AVG", "WEIGHTED_AVG"])].sort_values("f1_score", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(m1))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 9.6))
    ax.barh(y_pos + h / 2, m1["f1_score"], height=h, color="#1D4ED8", label="Prithvi + S1 + S2 Ensemble (LGB+XGB)")
    m2_vals = [float(m2.loc[c, "f1_score"]) for c in m1["crop_label"]]
    ax.barh(y_pos - h / 2, m2_vals, height=h, color="#059669", alpha=0.88, label="Fast S1 + S2 Ensemble (LGB+LTAE)")

    for idx, rec in m1.iterrows():
        val = float(rec["f1_score"])
        sup = int(rec["support"])
        ax.text(val + 0.012, idx + h / 2, f"{val:.3f} (n={sup})", va="center", fontsize=8.0, color="#1E3A8A", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(m1["crop_label"], fontsize=9.0)
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Locked 20% Holdout F1-Score", fontsize=10.5, fontweight="bold")
    ax.set_title("Per-Crop F1 across All 24 Crop Classes (Locked 20% Holdout GT, N=3,245)", fontsize=12.0, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", color="#E5E7EB", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=9.0)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _train_generic_dl_train80(
    model_name: str,
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    n_classes: int,
    task: str,
    elapsed_days: np.ndarray,
    device: torch.device,
    seq_mean: np.ndarray,
    seq_std: np.ndarray,
    epochs: int = 38,
    patience: int = 8,
    batch_size: int = 256,
    lr: float = 1.5e-3,
) -> dict[str, torch.Tensor]:
    """Fit any DL architecture cleanly on train_80pct (early-stop epoch calibrated on fold_0, refit full 80%)."""
    X_seq_s = ((X_seq_tr - seq_mean) / seq_std).astype(np.float32)
    tr_idx = folds_tr != 0
    va_idx = folds_tr == 0
    cls_n = 2 if task == "binary" else n_classes

    def _run_fit(X_a: np.ndarray, y_a: np.ndarray, n_ep: int, X_v: np.ndarray | None = None, y_v: np.ndarray | None = None) -> tuple[dict[str, torch.Tensor], int]:
        dl_mod.set_global_seed(RANDOM_STATE)
        model = dl_mod.build_dl_model(model_name, cls_n, elapsed_days, 0).to(device)
        alpha_pow = 0.70 if task == "binary" else 0.55
        alpha_w = dl_mod.compute_class_weights(y_a, cls_n, power=alpha_pow).to(device)
        criterion = dl_mod.FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_ep, eta_min=1e-5)

        x_t = torch.from_numpy(X_a).to(device)
        y_t = torch.from_numpy(y_a).long().to(device)
        x_vt = torch.from_numpy(X_v).to(device) if X_v is not None else None

        best_sc = -1.0
        best_ep = n_ep
        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_imp = 0
        min_ep = min(10, max(1, n_ep // 4))

        for ep in range(1, n_ep + 1):
            model.train()
            perm = torch.randperm(len(x_t), device=device)
            for s in range(0, len(x_t), batch_size):
                idx = perm[s : s + batch_size]
                if len(idx) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = criterion(model(x_t[idx]), y_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            if x_vt is not None and y_v is not None:
                model.eval()
                with torch.inference_mode():
                    vp = model(x_vt).argmax(dim=-1).cpu().numpy()
                sc = float(f1_score(y_v, vp, average="macro", zero_division=0))
                if sc > best_sc + 1e-5:
                    best_sc = sc
                    best_ep = ep
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                if ep >= min_ep and no_imp >= patience:
                    break

        if x_vt is None:
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return best_st, best_ep

    _, best_ep = _run_fit(X_seq_s[tr_idx], y_tr[tr_idx], epochs, X_seq_s[va_idx], y_tr[va_idx])
    refit_ep = max(14, int(round(best_ep * 1.05)))
    final_state, _ = _run_fit(X_seq_s, y_tr, refit_ep)
    return final_state


def complete_bundle_and_mandya_points(d: dict[str, Any], device: torch.device) -> None:
    """Train any missing 80%-split models (SVM, S1+S2 XGB, 4 DL nets, Prithvi emb head) & Mandya map points."""
    t0 = time.perf_counter()
    tr, te = d["train_mask"], d["test_mask"]
    le = d["label_encoder"]
    classes = le.classes_.tolist()
    n_classes = len(classes)

    meta_path = BUNDLE_DIR / "label_encoder.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    scaler = joblib.load(BUNDLE_DIR / "prithvi_scaler.joblib")
    pca = joblib.load(BUNDLE_DIR / "prithvi_pca.joblib")
    seq_sc = np.load(BUNDLE_DIR / "s1s2_seq_scaler.npz")
    seq_mean = seq_sc["mean"].astype(np.float32)
    seq_std = seq_sc["std"].astype(np.float32)

    X_ts_tr = d["X_ts"][tr]
    X_emb_pca_tr = pca.transform(scaler.transform(d["X_emb"][tr])).astype(np.float32)
    X_full_tr = np.hstack([X_ts_tr, X_emb_pca_tr])
    y_bin_tr = d["y_bin"][tr]
    y_mc_tr = d["y_mc"][tr]
    folds_tr = d["folds"][tr]

    # 1. Standalone S1+S2 XGBoost (when Prithvi toggle is OFF)
    for task, y_tr_t, fname in [
        ("binary", y_bin_tr, "s1s2_xgb_binary.joblib"),
        ("multiclass", y_mc_tr, "s1s2_xgb_multiclass.joblib"),
    ]:
        p = BUNDLE_DIR / fname
        if not p.exists():
            print(f"Training {fname} on train_80pct...", flush=True)
            if task == "binary":
                spw = float((y_tr_t == 0).sum() / max(1, (y_tr_t == 1).sum()))
                clf = xgb.XGBClassifier(
                    n_estimators=220, learning_rate=0.045, max_depth=6, min_child_weight=5.0,
                    subsample=0.80, colsample_bytree=0.70, scale_pos_weight=spw,
                    objective="binary:logistic", tree_method="hist", device="cuda", n_jobs=-1, random_state=RANDOM_STATE,
                ).fit(X_ts_tr, y_tr_t, verbose=False)
            else:
                sw = compute_sample_weight("balanced", y_tr_t)
                clf = xgb.XGBClassifier(
                    n_estimators=280, learning_rate=0.05, max_depth=5, min_child_weight=4.0,
                    subsample=0.80, colsample_bytree=0.70, objective="multi:softprob", num_class=n_classes,
                    tree_method="hist", device="cuda", n_jobs=-1, random_state=RANDOM_STATE,
                ).fit(X_ts_tr, y_tr_t, sample_weight=sw, verbose=False)
            joblib.dump(clf, p)

    # 2. RBF-SVM (S1+S2 & Prithvi+S1+S2)
    for feat_tag, X_mat in [("s1s2", X_ts_tr), ("prithvi", X_full_tr)]:
        for task, y_tr_t in [("binary", y_bin_tr), ("multiclass", y_mc_tr)]:
            p = BUNDLE_DIR / f"{feat_tag}_svm_{task}.joblib"
            if not p.exists():
                t_s = time.perf_counter()
                print(f"Training {p.name} on train_80pct...", flush=True)
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("svc", SVC(C=3.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, cache_size=1000, random_state=RANDOM_STATE)),
                ])
                pipe.fit(X_mat, y_tr_t)
                joblib.dump(pipe, p)
                print(f"  Saved {p.name} in {time.perf_counter() - t_s:.1f}s", flush=True)

    # 3. Calibrated Prithvi-Embedding Fusion Head (enables Prithvi fusion with ALL temporal models)
    for task, y_tr_t in [("binary", y_bin_tr), ("multiclass", y_mc_tr)]:
        p = BUNDLE_DIR / f"prithvi_emb_head_{task}.joblib"
        if not p.exists():
            print(f"Training {p.name} on train_80pct Prithvi PCA embeddings...", flush=True)
            if task == "binary":
                clf = lgb.LGBMClassifier(
                    n_estimators=220, learning_rate=0.04, num_leaves=31, max_depth=6,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.75, class_weight="balanced",
                    objective="binary", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
                ).fit(X_emb_pca_tr, y_tr_t)
            else:
                clf = lgb.LGBMClassifier(
                    n_estimators=240, learning_rate=0.04, num_leaves=31, max_depth=6,
                    subsample=0.80, subsample_freq=1, colsample_bytree=0.75, class_weight="balanced",
                    objective="multiclass", num_class=n_classes, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
                ).fit(X_emb_pca_tr, y_tr_t)
            joblib.dump(clf, p)

    # 4. Remaining Temporal DL Models (TempCNN, 1D-ResNet, InceptionTime, BiGRU+Attn) on CUDA
    for dl_name in ["tempcnn", "resnet1d", "inceptiontime", "bigru_attn"]:
        for task, y_tr_t in [("binary", y_bin_tr), ("multiclass", y_mc_tr)]:
            p = BUNDLE_DIR / f"s1s2_{dl_name}_{task}.pt"
            if not p.exists():
                t_d = time.perf_counter()
                print(f"Training {p.name} on CUDA...", flush=True)
                st_dict = _train_generic_dl_train80(
                    dl_name, d["X_seq"][tr], y_tr_t, folds_tr, n_classes, task,
                    d["elapsed_days"], device, seq_mean, seq_std,
                )
                torch.save(st_dict, p)
                print(f"  Saved {p.name} in {time.perf_counter() - t_d:.1f}s", flush=True)

    # 5. Precompute ALL Mandya GT points predictions via 80%-trained Prithvi+S1+S2 Ensemble
    gt = d["gt"]
    mandya_mask = (gt["district"] == "Mandya").to_numpy()
    m_gt = gt.loc[mandya_mask].copy().reset_index(drop=True)
    X_m_ts = d["X_ts"][mandya_mask]
    X_m_emb = pca.transform(scaler.transform(d["X_emb"][mandya_mask])).astype(np.float32)
    X_m_full = np.hstack([X_m_ts, X_m_emb])

    p_xgb_b = joblib.load(BUNDLE_DIR / "prithvi_xgb_binary.joblib")
    p_lgb_b = joblib.load(BUNDLE_DIR / "prithvi_lgb_binary.joblib")
    p_xgb_m = joblib.load(BUNDLE_DIR / "prithvi_xgb_multiclass.joblib")
    p_lgb_m = joblib.load(BUNDLE_DIR / "prithvi_lgb_multiclass.joblib")
    for m_x in (p_xgb_b, p_xgb_m):
        m_x.set_params(device="cpu", n_jobs=1)

    wb = float(meta["prithvi_ens_w_xgb_binary"])
    wm = float(meta["prithvi_ens_w_xgb_multiclass"])
    thresh = float(meta["prithvi_bin_threshold"])

    prob_bin = wb * p_xgb_b.predict_proba(X_m_full)[:, 1] + (1.0 - wb) * p_lgb_b.predict_proba(X_m_full)[:, 1]
    prob_mc = wm * p_xgb_m.predict_proba(X_m_full) + (1.0 - wm) * p_lgb_m.predict_proba(X_m_full)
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
    mandya_pts_path = METRICS_DIR / "mandya_points_predictions.parquet"
    mandya_pts.to_parquet(mandya_pts_path, index=False)

    meta["supported_models"] = [
        "Ensemble (LightGBM + XGBoost)",
        "LightGBM",
        "XGBoost",
        "RBF-SVM",
        "TempCNN (1D-CNN)",
        "1D-ResNet",
        "InceptionTime",
        "L-TAE (Temporal Attention)",
        "BiGRU + Attention",
        "TWDTW (Time-Weighted DTW)",
    ]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    m_te = mandya_pts["split"] == "test_20pct"
    te_oa = accuracy_score(mandya_pts.loc[m_te, "true_crop"], mandya_pts.loc[m_te, "predicted_crop"])
    te_sc_f1 = f1_score(mandya_pts.loc[m_te, "is_sugarcane_true"], mandya_pts.loc[m_te, "is_sugarcane_pred"], zero_division=0)
    print(
        f"\nCompleted full 10-model bundle + Mandya points ({len(mandya_pts)} rows -> {mandya_pts_path.name}) in {time.perf_counter() - t0:.1f}s! "
        f"Mandya Holdout 20% (n={int(m_te.sum())}): 24-Class OA={te_oa:.4f}, Binary Sugarcane F1={te_sc_f1:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 80%-split production models and evaluate locked 20% GT.")
    parser.add_argument(
        "--complete-bundle",
        action="store_true",
        help="Train missing 10-model bundle artifacts (SVM, S1+S2 XGB, 4 DL nets, Prithvi head) & Mandya points using existing GBDT/PCA.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    d = load_v2_datasets()
    if args.complete_bundle and (BUNDLE_DIR / "label_encoder.json").exists():
        complete_bundle_and_mandya_points(d, device)
        return
    tr, te = d["train_mask"], d["test_mask"]
    le = d["label_encoder"]
    classes = le.classes_.tolist()
    n_classes = len(classes)
    sc_idx = d["sugarcane_idx"]

    print(
        f"Dataset v2 ready: total={len(d['gt']):,} | train_80pct={int(tr.sum()):,} | "
        f"test_20pct (locked)={int(te.sum()):,} | n_classes={n_classes}",
        flush=True,
    )

    # 1. Production Model 1: Full Prithvi + S1 + S2 (LightGBM + XGBoost soft voting)
    p1_bin = _fit_prithvi_gbdt_cv_and_full(
        d["X_ts"][tr], d["X_emb"][tr], d["y_bin"][tr], d["folds"][tr],
        "binary", 2, d["X_ts"][te], d["X_emb"][te]
    )
    p1_mc = _fit_prithvi_gbdt_cv_and_full(
        d["X_ts"][tr], d["X_emb"][tr], d["y_mc"][tr], d["folds"][tr],
        "multiclass", n_classes, d["X_ts"][te], d["X_emb"][te]
    )

    # Fit canonical fold-free full-80% Prithvi PCA bundle matching best multiclass PCA dim (or store separate binary/mc PCA if needed)
    # Wait: using best_n_pca consistent between binary & multiclass or saving binary_pca / mc_pca if they differ!
    # Check if binary & mc chose different n_pca cleanly:
    joblib.dump(p1_mc["scaler"], BUNDLE_DIR / "prithvi_scaler.joblib")
    joblib.dump(p1_mc["pca"], BUNDLE_DIR / "prithvi_pca.joblib")
    if p1_bin["n_pca"] != p1_mc["n_pca"]:
        joblib.dump(p1_bin["pca"], BUNDLE_DIR / "prithvi_pca_binary.joblib")
    joblib.dump(p1_bin["xgb_model"], BUNDLE_DIR / "prithvi_xgb_binary.joblib")
    joblib.dump(p1_bin["lgb_model"], BUNDLE_DIR / "prithvi_lgb_binary.joblib")
    joblib.dump(p1_mc["xgb_model"], BUNDLE_DIR / "prithvi_xgb_multiclass.joblib")
    joblib.dump(p1_mc["lgb_model"], BUNDLE_DIR / "prithvi_lgb_multiclass.joblib")

    # 2. Production Model 2: Fast S1 + S2 Live Fallback (LightGBM + L-TAE)
    p2_bin = _fit_fast_s1s2_ensemble(
        d["X_ts"][tr], d["X_seq"][tr], d["y_bin"][tr], d["folds"][tr],
        d["elapsed_days"], "binary", 2, d["X_ts"][te], d["X_seq"][te], device
    )
    p2_mc = _fit_fast_s1s2_ensemble(
        d["X_ts"][tr], d["X_seq"][tr], d["y_mc"][tr], d["folds"][tr],
        d["elapsed_days"], "multiclass", n_classes, d["X_ts"][te], d["X_seq"][te], device
    )

    joblib.dump(p2_bin["lgb_model"], BUNDLE_DIR / "s1s2_lgb_binary.joblib")
    joblib.dump(p2_mc["lgb_model"], BUNDLE_DIR / "s1s2_lgb_multiclass.joblib")
    np.savez(BUNDLE_DIR / "s1s2_seq_scaler.npz", mean=p2_mc["seq_mean"], std=p2_mc["seq_std"])
    torch.save(p2_bin["ltae_state"], BUNDLE_DIR / "s1s2_ltae_binary.pt")
    torch.save(p2_mc["ltae_state"], BUNDLE_DIR / "s1s2_ltae_multiclass.pt")

    # 3. TWDTW Reference Templates built strictly on train_80pct
    tw_res = _fit_twdtw_train80_and_eval_test20(
        d["X_seq"][tr], d["y_bin"][tr], d["y_mc"][tr], d["folds"][tr],
        d["X_seq"][te], d["elapsed_days"], n_classes, sc_idx
    )
    np.savez(
        BUNDLE_DIR / "twdtw_reference.npz",
        mean=tw_res["mean"],
        std=tw_res["std"],
        templates=tw_res["templates"],
        alpha=np.float32(tw_res["alpha"]),
        beta=np.float32(tw_res["beta"]),
        tau_bin=np.float32(tw_res["tau_bin"]),
        tau_mc=np.float32(tw_res["tau_mc"]),
        elapsed_days=d["elapsed_days"].astype(np.float32),
    )

    # Save label_encoder.json + production bundle metadata
    meta_bundle = {
        "classes": classes,
        "class_to_idx": {c: int(i) for i, c in enumerate(classes)},
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
        "sugarcane_idx": sc_idx,
        "n_train_80pct": int(tr.sum()),
        "n_test_20pct": int(te.sum()),
        "ts_feature_cols": d["ts_cols"],
        "emb_feature_cols": d["emb_cols"],
        "elapsed_days": [float(x) for x in d["elapsed_days"]],
        "prithvi_n_pca_multiclass": int(p1_mc["n_pca"]),
        "prithvi_n_pca_binary": int(p1_bin["n_pca"]),
        "prithvi_ens_w_xgb_binary": float(p1_bin["w_xgb"]),
        "prithvi_ens_w_xgb_multiclass": float(p1_mc["w_xgb"]),
        "prithvi_bin_threshold": float(p1_bin["thresh_bin"]),
        "s1s2_ens_w_lgb_binary": float(p2_bin["w_lgb"]),
        "s1s2_ens_w_lgb_multiclass": float(p2_mc["w_lgb"]),
        "s1s2_bin_threshold": float(p2_bin["thresh_bin"]),
    }
    (BUNDLE_DIR / "label_encoder.json").write_text(json.dumps(meta_bundle, indent=2), encoding="utf-8")

    # 4. Evaluate ALL production models on untouched test_20pct
    y_bin_te = d["y_bin"][te]
    y_mc_te = d["y_mc"][te]

    eval_specs = [
        (
            "Prithvi+S1+S2 Ensemble (LGB+XGB)",
            p1_bin["test_prob_ens"],
            (p1_bin["test_prob_ens"] >= p1_bin["thresh_bin"]).astype(int),
            p1_mc["test_prob_ens"],
            np.argmax(p1_mc["test_prob_ens"], axis=1),
        ),
        (
            "Prithvi+S1+S2 XGBoost",
            p1_bin["test_prob_xgb"],
            (p1_bin["test_prob_xgb"] >= 0.5).astype(int),
            p1_mc["test_prob_xgb"],
            np.argmax(p1_mc["test_prob_xgb"], axis=1),
        ),
        (
            "Prithvi+S1+S2 LightGBM",
            p1_bin["test_prob_lgb"],
            (p1_bin["test_prob_lgb"] >= 0.5).astype(int),
            p1_mc["test_prob_lgb"],
            np.argmax(p1_mc["test_prob_lgb"], axis=1),
        ),
        (
            "Fast S1+S2 Ensemble (LGB+LTAE)",
            p2_bin["test_prob_ens"],
            (p2_bin["test_prob_ens"] >= p2_bin["thresh_bin"]).astype(int),
            p2_mc["test_prob_ens"],
            np.argmax(p2_mc["test_prob_ens"], axis=1),
        ),
        (
            "Fast S1+S2 LightGBM",
            p2_bin["test_prob_lgb"],
            (p2_bin["test_prob_lgb"] >= 0.5).astype(int),
            p2_mc["test_prob_lgb"],
            np.argmax(p2_mc["test_prob_lgb"], axis=1),
        ),
        (
            "Fast S1+S2 L-TAE",
            p2_bin["test_prob_ltae"],
            (p2_bin["test_prob_ltae"] >= 0.5).astype(int),
            p2_mc["test_prob_ltae"],
            np.argmax(p2_mc["test_prob_ltae"], axis=1),
        ),
        (
            "TWDTW (S1+S2 Templates)",
            tw_res["test_prob_bin"],
            tw_res["test_pred_bin"],
            tw_res["test_prob_mc"],
            tw_res["test_pred_mc"],
        ),
    ]

    overall_rows: list[dict[str, Any]] = []
    per_crop_rows: list[dict[str, Any]] = []

    for mname, p_bin, pred_bin, p_mc, pred_mc in eval_specs:
        overall_rows.extend(compute_overall_row(mname, y_bin_te, p_bin, pred_bin, y_mc_te, p_mc, pred_mc, sc_idx))

        rep = classification_report(
            y_mc_te,
            pred_mc,
            labels=np.arange(n_classes),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        for cname in classes:
            per_crop_rows.append(
                {
                    "model": mname,
                    "crop_label": cname,
                    "precision": round(float(rep[cname]["precision"]), 4),
                    "recall": round(float(rep[cname]["recall"]), 4),
                    "f1_score": round(float(rep[cname]["f1-score"]), 4),
                    "support": int(rep[cname]["support"]),
                }
            )
        for avg_key, tag in [("macro avg", "MACRO_AVG"), ("weighted avg", "WEIGHTED_AVG")]:
            per_crop_rows.append(
                {
                    "model": mname,
                    "crop_label": tag,
                    "precision": round(float(rep[avg_key]["precision"]), 4),
                    "recall": round(float(rep[avg_key]["recall"]), 4),
                    "f1_score": round(float(rep[avg_key]["f1-score"]), 4),
                    "support": int(rep[avg_key]["support"]),
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    per_crop_df = pd.DataFrame(per_crop_rows)

    overall_path = METRICS_DIR / "test_20pct_overall_metrics.csv"
    per_crop_path = METRICS_DIR / "test_20pct_per_crop_report.csv"
    overall_df.to_csv(overall_path, index=False)
    per_crop_df.to_csv(per_crop_path, index=False)

    # Figures (300 DPI white background)
    p1_pred_mc = np.argmax(p1_mc["test_prob_ens"], axis=1)
    p1_pred_bin = (p1_bin["test_prob_ens"] >= p1_bin["thresh_bin"]).astype(int)
    plot_test20_confusion(y_mc_te, p1_pred_mc, y_bin_te, p1_pred_bin, classes, FIGURES_DIR / "fig_test20_confusion.png")
    plot_test20_per_crop_f1(per_crop_df, FIGURES_DIR / "fig_test20_per_crop_f1.png")

    complete_bundle_and_mandya_points(d, device)

    print(f"\nCompleted production training & locked 20% evaluation in {time.perf_counter() - t0:.1f}s!", flush=True)
    print("\n=== LOCKED 20% GT HOLDOUT OVERALL METRICS ===")
    print(overall_df.to_string(index=False))
    print("\n=== LOCKED 20% GT PER-CROP REPORT (Prithvi+S1+S2 Ensemble) ===")
    print(per_crop_df[per_crop_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)"].drop(columns=["model"]).to_string(index=False))


if __name__ == "__main__":
    main()
