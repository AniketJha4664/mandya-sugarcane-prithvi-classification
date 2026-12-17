"""Train 5-fold spatial CV XGBoost and LightGBM on S1/S2 time series + Prithvi embeddings.

Merges data/processed/gt_timeseries.parquet and data/processed/prithvi_embeddings.parquet
on sample_id, fits StandardScaler + PCA strictly inside each training fold to prevent
leakage, handles class imbalance (scale_pos_weight / balanced sample weights /
class_weight='balanced'), tunes hyperparameters with Optuna using inner spatial
StratifiedGroupKFold over 5 km blocks, and evaluates both:
- Binary classification (is_sugarcane: Sugarcane vs. Non-Sugarcane)
- Multi-class classification (crop_label: all 18 crop classes)

Outputs:
- outputs/metrics/prithvi_gbdt_results.csv
- outputs/metrics/oof_prithvi_xgboost_{binary,multiclass}.parquet
- outputs/metrics/oof_prithvi_lightgbm_{binary,multiclass}.parquet
- outputs/metrics/shap_prithvi_{xgboost,lightgbm}_{binary,multiclass}.csv
- outputs/metrics/shap_values_prithvi_{xgboost,lightgbm}_binary.parquet
- outputs/models/prithvi_{xgboost,lightgbm}_{binary,multiclass}_fold{0..4}.joblib
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

TIMESERIES_PATH = PROCESSED_DIR / "gt_timeseries.parquet"
EMBEDDINGS_PATH = PROCESSED_DIR / "prithvi_embeddings.parquet"

RANDOM_STATE = 42
N_FOLDS = 5
INDEX_PREFIXES = ("RVI_", "BR_", "NDVI_", "EVI_", "SAVI_")
STAT_SUFFIXES = ("_min", "_max", "_mean", "_std", "_amplitude", "_auc", "_peak_doy")


def load_merged_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load and merge gt_timeseries.parquet and prithvi_embeddings.parquet on sample_id."""
    ts_df = pd.read_parquet(TIMESERIES_PATH)
    emb_df = pd.read_parquet(EMBEDDINGS_PATH)

    merged = ts_df.merge(
        emb_df,
        on="sample_id",
        how="inner",
        suffixes=("", "_emb"),
    ).sort_values("sample_id").reset_index(drop=True)

    assert len(merged) == len(ts_df) == len(emb_df), (
        f"Merge length mismatch: ts={len(ts_df)}, emb={len(emb_df)}, merged={len(merged)}"
    )
    assert (merged["fold_id"] == merged["fold_id_emb"]).all(), "fold_id mismatch on merge!"
    assert (merged["is_sugarcane"] == merged["is_sugarcane_emb"]).all(), "is_sugarcane mismatch!"
    merged = merged.drop(columns=["fold_id_emb", "is_sugarcane_emb"])

    ts_feature_cols = [
        c
        for c in ts_df.columns
        if c.startswith(INDEX_PREFIXES) and not c.endswith("_valid_steps")
    ]
    emb_feature_cols = sorted([c for c in emb_df.columns if c.startswith("prithvi_")])

    assert merged[ts_feature_cols + emb_feature_cols].isna().sum().sum() == 0, (
        "Found NaNs in merged feature columns!"
    )
    return merged, ts_feature_cols, emb_feature_cols


def fit_transform_fold_features(
    X_ts_tr: np.ndarray,
    X_emb_tr: np.ndarray,
    X_ts_va: np.ndarray,
    X_emb_va: np.ndarray,
    ts_cols: list[str],
    n_pca: int,
) -> tuple[np.ndarray, np.ndarray, list[str], StandardScaler, PCA]:
    """Fit StandardScaler + PCA on training embeddings only and concatenate with S1/S2 features."""
    scaler = StandardScaler()
    X_emb_tr_scaled = scaler.fit_transform(X_emb_tr)
    X_emb_va_scaled = scaler.transform(X_emb_va)

    pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
    X_pca_tr = pca.fit_transform(X_emb_tr_scaled).astype(np.float32)
    X_pca_va = pca.transform(X_emb_va_scaled).astype(np.float32)

    X_tr = np.hstack([X_ts_tr.astype(np.float32), X_pca_tr])
    X_va = np.hstack([X_ts_va.astype(np.float32), X_pca_va])
    feat_names = list(ts_cols) + [f"prithvi_pc_{i:03d}" for i in range(n_pca)]
    return X_tr, X_va, feat_names, scaler, pca


def _suggest_xgb_params(trial: optuna.Trial, task: str, n_classes: int, scale_pos_weight: float) -> dict[str, Any]:
    max_depth_hi = 7 if task == "binary" else 6
    params: dict[str, Any] = {
        "n_estimators": 700,
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.20, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, max_depth_hi),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.90),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "tree_method": "hist",
        "device": "cuda",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "early_stopping_rounds": 35,
    }
    if task == "binary":
        params.update(
            {
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "scale_pos_weight": scale_pos_weight,
            }
        )
    else:
        params.update(
            {
                "objective": "multi:softprob",
                "num_class": n_classes,
                "eval_metric": "mlogloss",
            }
        )
    return params


def _suggest_lgb_params(trial: optuna.Trial, task: str, n_classes: int) -> dict[str, Any]:
    params: dict[str, Any] = {
        "n_estimators": 700,
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.20, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
        "max_bin": 127,
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.90),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    }
    if task == "binary":
        params.update({"objective": "binary", "metric": "average_precision"})
    else:
        params.update(
            {"objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss"}
        )
    return params


def tune_and_fit_fold(
    model_name: str,
    task: str,
    fold_id: int,
    X_ts_tr: np.ndarray,
    X_emb_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_ts_va: np.ndarray,
    X_emb_va: np.ndarray,
    y_va: np.ndarray,
    ts_cols: list[str],
    n_classes: int,
    n_trials: int,
) -> tuple[Any, StandardScaler, PCA, list[str], dict[str, Any], np.ndarray]:
    """Tune hyperparameters with inner spatial CV and refit leak-free on outer train fold."""
    n_inner = 3 if task == "binary" else 2
    inner_cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=RANDOM_STATE + fold_id)
    inner_splits = list(inner_cv.split(X_ts_tr, y_tr, groups=groups_tr))

    # Precompute PCA transforms for candidate dims (64, 128) across inner splits once
    pca_candidates = [64, 128]
    inner_cache: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        k: [] for k in pca_candidates
    }
    for n_pca in pca_candidates:
        for in_tr_idx, in_va_idx in inner_splits:
            X_in_tr, X_in_va, _, _, _ = fit_transform_fold_features(
                X_ts_tr[in_tr_idx],
                X_emb_tr[in_tr_idx],
                X_ts_tr[in_va_idx],
                X_emb_tr[in_va_idx],
                ts_cols,
                n_pca,
            )
            inner_cache[n_pca].append((X_in_tr, y_tr[in_tr_idx], X_in_va, y_tr[in_va_idx]))

    def _objective(trial: optuna.Trial) -> float:
        n_pca = trial.suggest_categorical("pca_components", pca_candidates)
        scores: list[float] = []
        best_iters: list[int] = []

        for step_idx, (X_in_tr, y_in_tr, X_in_va, y_in_va) in enumerate(inner_cache[n_pca]):
            if task == "binary":
                n_pos = max(1, int((y_in_tr == 1).sum()))
                n_neg = int((y_in_tr == 0).sum())
                spw = n_neg / n_pos
                sw_in = None
            else:
                spw = 1.0
                sw_in = compute_sample_weight("balanced", y_in_tr)

            if model_name == "xgboost":
                params = _suggest_xgb_params(trial, task, n_classes, spw)
                clf = xgb.XGBClassifier(**params)
                clf.fit(
                    X_in_tr,
                    y_in_tr,
                    sample_weight=sw_in,
                    eval_set=[(X_in_va, y_in_va)],
                    verbose=False,
                )
                best_iter = getattr(clf, "best_iteration", None)
                best_iters.append(int(best_iter) + 1 if best_iter is not None else 250)
            else:
                params = _suggest_lgb_params(trial, task, n_classes)
                clf = lgb.LGBMClassifier(**params)
                clf.fit(
                    X_in_tr,
                    y_in_tr,
                    eval_set=[(X_in_va, y_in_va)],
                    callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                best_iter = getattr(clf, "best_iteration_", None)
                best_iters.append(int(best_iter) if best_iter is not None and best_iter > 0 else 250)

            probs = clf.predict_proba(X_in_va)
            if task == "binary":
                score = float(average_precision_score(y_in_va, probs[:, 1]))
            else:
                preds = np.argmax(probs, axis=1)
                score = float(f1_score(y_in_va, preds, average="macro", zero_division=0))
            scores.append(score)
            trial.report(float(np.mean(scores)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("median_best_iter", int(np.median(best_iters)))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE + fold_id)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_n_pca = int(best_params.pop("pca_components"))
    best_n_est = max(50, int(round(best_trial.user_attrs["median_best_iter"] * 1.1)))

    # Fit leak-free scaler + PCA on full outer training fold
    X_tr_full, X_va_full, feat_names, scaler, pca = fit_transform_fold_features(
        X_ts_tr, X_emb_tr, X_ts_va, X_emb_va, ts_cols, best_n_pca
    )

    if task == "binary":
        n_pos = max(1, int((y_tr == 1).sum()))
        n_neg = int((y_tr == 0).sum())
        spw = n_neg / n_pos
        sw_tr = None
    else:
        spw = 1.0
        sw_tr = compute_sample_weight("balanced", y_tr)

    if model_name == "xgboost":
        final_params = {
            **best_params,
            "n_estimators": best_n_est,
            "tree_method": "hist",
            "device": "cuda",
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
        }
        if task == "binary":
            final_params.update({"objective": "binary:logistic", "scale_pos_weight": spw})
        else:
            final_params.update({"objective": "multi:softprob", "num_class": n_classes})
        final_clf = xgb.XGBClassifier(**final_params)
        final_clf.fit(X_tr_full, y_tr, sample_weight=sw_tr, verbose=False)
    else:
        final_params = {
            **best_params,
            "n_estimators": best_n_est,
            "max_bin": 127,
            "subsample_freq": 1,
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

    val_probs = final_clf.predict_proba(X_va_full)
    meta_params = {
        "pca_components": best_n_pca,
        "n_estimators": best_n_est,
        "inner_cv_score": round(float(best_trial.value), 5),
        **best_params,
    }
    return final_clf, scaler, pca, feat_names, meta_params, val_probs


def compute_oof_shap(
    model_name: str,
    task: str,
    clf: Any,
    X_val: np.ndarray,
) -> np.ndarray:
    """Compute per-sample |SHAP| or signed binary SHAP values strictly on validation fold."""
    if model_name == "xgboost":
        # Native TreeSHAP via booster pred_contribs avoids XGBoost/SHAP version parser issues
        dmat = xgb.DMatrix(X_val)
        contribs = clf.get_booster().predict(dmat, pred_contribs=True)
        if task == "binary":
            # shape (N, M + 1) -> drop bias term
            return contribs[:, :-1].astype(np.float32)
        # multiclass shape: (N, C, M + 1) -> mean abs across classes -> (N, M)
        return np.abs(contribs[:, :, :-1]).mean(axis=1).astype(np.float32)

    # LightGBM
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_val)
    if task == "binary":
        if isinstance(sv, list):
            return np.asarray(sv[1], dtype=np.float32)
        sv_arr = np.asarray(sv, dtype=np.float32)
        return sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr

    if isinstance(sv, list):
        stacked = np.stack([np.abs(np.asarray(s, dtype=np.float32)) for s in sv], axis=0)
        return stacked.mean(axis=0)
    sv_arr = np.asarray(sv, dtype=np.float32)
    return np.abs(sv_arr).mean(axis=2) if sv_arr.ndim == 3 else np.abs(sv_arr)


def compute_binary_metrics(
    y_true: np.ndarray, probs: np.ndarray, mandya_mask: np.ndarray
) -> dict[str, float]:
    """Compute binary sugarcane classification metrics (overall and Mandya subset)."""
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "f1_sugarcane": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
    }
    if mandya_mask.sum() > 0 and len(np.unique(y_true[mandya_mask])) == 2:
        my, mp = y_true[mandya_mask], probs[mandya_mask]
        mpred = (mp >= 0.5).astype(int)
        metrics["mandya_f1"] = float(f1_score(my, mpred, zero_division=0))
        metrics["mandya_pr_auc"] = float(average_precision_score(my, mp))
        metrics["mandya_roc_auc"] = float(roc_auc_score(my, mp))
    else:
        metrics["mandya_f1"] = np.nan
        metrics["mandya_pr_auc"] = np.nan
        metrics["mandya_roc_auc"] = np.nan
    return metrics


def compute_multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    mandya_mask: np.ndarray,
    sugarcane_idx: int,
) -> dict[str, float]:
    """Compute 18-class crop classification metrics (overall and Mandya subset)."""
    preds = np.argmax(probs, axis=1)
    per_class_f1 = f1_score(y_true, preds, average=None, labels=list(range(probs.shape[1])), zero_division=0)
    metrics = {
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_true, preds)),
        "log_loss": float(log_loss(y_true, probs, labels=list(range(probs.shape[1])))),
        "sugarcane_f1": float(per_class_f1[sugarcane_idx]),
    }
    if mandya_mask.sum() > 0:
        my, mpred = y_true[mandya_mask], preds[mandya_mask]
        metrics["mandya_macro_f1"] = float(f1_score(my, mpred, average="macro", zero_division=0))
        metrics["mandya_accuracy"] = float(accuracy_score(my, mpred))
    else:
        metrics["mandya_macro_f1"] = np.nan
        metrics["mandya_accuracy"] = np.nan
    return metrics


def feature_modality(feat_name: str) -> str:
    """Map feature column name to modality group."""
    if feat_name.startswith("prithvi_pc_"):
        return "Prithvi_PCA"
    if feat_name.startswith(("RVI_", "BR_")):
        return "Sentinel1"
    return "Sentinel2"


def run_task(
    df: pd.DataFrame,
    ts_cols: list[str],
    emb_cols: list[str],
    model_name: str,
    task: str,
    n_trials: int,
) -> list[dict[str, Any]]:
    """Run 5-fold Optuna-tuned training, OOF export, and SHAP evaluation for one suite."""
    X_ts = df[ts_cols].to_numpy(dtype=np.float32)
    X_emb = df[emb_cols].to_numpy(dtype=np.float32)
    folds = df["fold_id"].to_numpy(dtype=int)
    groups = df["spatial_block"].to_numpy()
    is_mandya = (df["district"] == "Mandya").to_numpy()

    le: LabelEncoder | None = None
    if task == "binary":
        y = df["is_sugarcane"].to_numpy(dtype=int)
        n_classes = 2
        sugarcane_idx = 1
        oof_probs = np.zeros(len(df), dtype=np.float32)
    else:
        le = LabelEncoder()
        y = le.fit_transform(df["crop_label"].to_numpy())
        n_classes = len(le.classes_)
        sugarcane_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])
        oof_probs = np.zeros((len(df), n_classes), dtype=np.float32)

    oof_preds = np.zeros(len(df), dtype=int)
    fold_rows: list[dict[str, Any]] = []
    shap_records: list[tuple[np.ndarray, list[str], np.ndarray]] = []

    print(f"\n=== Training {model_name.upper()} | task={task} (n_trials={n_trials}/fold) ===", flush=True)

    for f in range(N_FOLDS):
        tr_mask = folds != f
        va_mask = folds == f

        clf, scaler, pca, feat_names, meta_params, val_probs = tune_and_fit_fold(
            model_name=model_name,
            task=task,
            fold_id=f,
            X_ts_tr=X_ts[tr_mask],
            X_emb_tr=X_emb[tr_mask],
            y_tr=y[tr_mask],
            groups_tr=groups[tr_mask],
            X_ts_va=X_ts[va_mask],
            X_emb_va=X_emb[va_mask],
            y_va=y[va_mask],
            ts_cols=ts_cols,
            n_classes=n_classes,
            n_trials=n_trials,
        )

        # Transform validation set again to get exact X_va_full for SHAP
        X_va_scaled = scaler.transform(X_emb[va_mask])
        X_va_pca = pca.transform(X_va_scaled).astype(np.float32)
        X_va_full = np.hstack([X_ts[va_mask].astype(np.float32), X_va_pca])

        shap_va = compute_oof_shap(model_name, task, clf, X_va_full)
        shap_records.append((df.loc[va_mask, "sample_id"].to_numpy(dtype=np.int64), feat_names, shap_va))

        if task == "binary":
            p_pos = val_probs[:, 1].astype(np.float32)
            oof_probs[va_mask] = p_pos
            oof_preds[va_mask] = (p_pos >= 0.5).astype(int)
            f_metrics = compute_binary_metrics(y[va_mask], p_pos, is_mandya[va_mask])
            primary_str = f"F1={f_metrics['f1_sugarcane']:.4f} PR-AUC={f_metrics['pr_auc']:.4f} MandyaF1={f_metrics['mandya_f1']:.4f}"
        else:
            oof_probs[va_mask] = val_probs.astype(np.float32)
            oof_preds[va_mask] = np.argmax(val_probs, axis=1)
            f_metrics = compute_multiclass_metrics(y[va_mask], val_probs, is_mandya[va_mask], sugarcane_idx)
            primary_str = f"MacroF1={f_metrics['macro_f1']:.4f} Acc={f_metrics['accuracy']:.4f} SugarcaneF1={f_metrics['sugarcane_f1']:.4f}"

        print(
            f"  Fold {f}: {primary_str} | pca={meta_params['pca_components']} n_est={meta_params['n_estimators']}",
            flush=True,
        )

        model_path = MODELS_DIR / f"prithvi_{model_name}_{task}_fold{f}.joblib"
        joblib.dump(
            {
                "model": clf,
                "scaler": scaler,
                "pca": pca,
                "feature_names": feat_names,
                "ts_cols": ts_cols,
                "emb_cols": emb_cols,
                "label_encoder": le,
                "best_params": meta_params,
            },
            model_path,
            compress=3,
        )

        fold_rows.append(
            {
                "model": model_name,
                "task": task,
                "split": f"fold_{f}",
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "pca_components": meta_params["pca_components"],
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    # Overall OOF evaluation
    if task == "binary":
        oof_metrics = compute_binary_metrics(y, oof_probs, is_mandya)
        print(
            f"  ==> OOF {model_name.upper()} BINARY: "
            f"F1={oof_metrics['f1_sugarcane']:.4f} PR-AUC={oof_metrics['pr_auc']:.4f} "
            f"ROC-AUC={oof_metrics['roc_auc']:.4f} MandyaF1={oof_metrics['mandya_f1']:.4f}",
            flush=True,
        )
        oof_df = pd.DataFrame(
            {
                "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                "fold_id": folds,
                "district": df["district"].to_numpy(),
                "crop_label": df["crop_label"].to_numpy(),
                "is_sugarcane": y,
                "y_true": y,
                "y_pred": oof_preds,
                "pred_prob": oof_probs,
            }
        )
    else:
        assert le is not None
        oof_metrics = compute_multiclass_metrics(y, oof_probs, is_mandya, sugarcane_idx)
        print(
            f"  ==> OOF {model_name.upper()} MULTICLASS: "
            f"MacroF1={oof_metrics['macro_f1']:.4f} Acc={oof_metrics['accuracy']:.4f} "
            f"Kappa={oof_metrics['cohen_kappa']:.4f} SugarcaneF1={oof_metrics['sugarcane_f1']:.4f}",
            flush=True,
        )
        prob_df = pd.DataFrame(
            oof_probs, columns=[f"prob_{cls}" for cls in le.classes_]
        )
        oof_df = pd.concat(
            [
                pd.DataFrame(
                    {
                        "sample_id": df["sample_id"].to_numpy(dtype=np.int64),
                        "fold_id": folds,
                        "district": df["district"].to_numpy(),
                        "crop_label": df["crop_label"].to_numpy(),
                        "is_sugarcane": df["is_sugarcane"].to_numpy(dtype=int),
                        "y_true": y,
                        "y_pred": oof_preds,
                        "pred_label": le.inverse_transform(oof_preds),
                    }
                ),
                prob_df,
            ],
            axis=1,
        )

    oof_path = METRICS_DIR / f"oof_prithvi_{model_name}_{task}.parquet"
    oof_df.to_parquet(oof_path, index=False)
    print(f"  Saved OOF predictions: {oof_path}", flush=True)

    # Aggregate SHAP feature importance across all OOF folds (map PC dims safely even if 64 vs 128)
    max_feat_names: list[str] = []
    for _, fnames, _ in shap_records:
        if len(fnames) > len(max_feat_names):
            max_feat_names = fnames

    shap_importance_df = pd.DataFrame({"feature": max_feat_names})
    shap_importance_df["modality"] = shap_importance_df["feature"].map(feature_modality)

    # Accumulate weighted mean(|SHAP|) across folds
    feat_to_sum: dict[str, float] = {fn: 0.0 for fn in max_feat_names}
    total_n = 0
    for sids, fnames, sv in shap_records:
        abs_sum = np.abs(sv).sum(axis=0)
        for fn, val in zip(fnames, abs_sum):
            feat_to_sum[fn] += float(val)
        total_n += len(sids)

    shap_importance_df["mean_abs_shap"] = [
        feat_to_sum[fn] / total_n for fn in max_feat_names
    ]
    shap_importance_df = shap_importance_df.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    shap_csv_path = METRICS_DIR / f"shap_prithvi_{model_name}_{task}.csv"
    shap_importance_df.to_csv(shap_csv_path, index=False)

    # Save per-sample signed SHAP values for binary models (padded to max_feat_names if PCA varied)
    if task == "binary":
        binary_shap_rows: list[pd.DataFrame] = []
        for sids, fnames, sv in shap_records:
            fold_sv_df = pd.DataFrame(sv, columns=fnames)
            for missing_col in [c for c in max_feat_names if c not in fold_sv_df.columns]:
                fold_sv_df[missing_col] = 0.0
            fold_sv_df = fold_sv_df[max_feat_names]
            fold_sv_df.insert(0, "sample_id", sids)
            binary_shap_rows.append(fold_sv_df)
        shap_parquet_path = METRICS_DIR / f"shap_values_prithvi_{model_name}_binary.parquet"
        pd.concat(binary_shap_rows, ignore_index=True).sort_values("sample_id").to_parquet(
            shap_parquet_path, index=False
        )

    fold_rows.append(
        {
            "model": model_name,
            "task": task,
            "split": "oof_overall",
            "n_train": int(len(df)),
            "n_val": int(len(df)),
            "pca_components": int(np.median([r["pca_components"] for r in fold_rows])),
            "best_params_json": "",
            **oof_metrics,
        }
    )
    return fold_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Optuna-tuned 5-fold XGBoost and LightGBM on S1/S2 + Prithvi embeddings."
    )
    parser.add_argument("--n-trials", type=int, default=25, help="Optuna trials per fold (default: 25).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, ts_cols, emb_cols = load_merged_dataset()
    print(
        f"Merged dataset: {df.shape} | S1/S2 features={len(ts_cols)} | Prithvi emb={len(emb_cols)} | "
        f"Sugarcane={int(df['is_sugarcane'].sum())}/{len(df)} | Crops={df['crop_label'].nunique()}",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    for task in ("binary", "multiclass"):
        for model_name in ("xgboost", "lightgbm"):
            rows = run_task(df, ts_cols, emb_cols, model_name, task, args.n_trials)
            all_rows.extend(rows)

    results_df = pd.DataFrame(all_rows)
    results_path = METRICS_DIR / "prithvi_gbdt_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results summary: {results_path}", flush=True)

    oof_summary = results_df[results_df["split"] == "oof_overall"]
    print("\n=== OOF SUMMARY ===")
    print(oof_summary.dropna(axis=1, how="all").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
