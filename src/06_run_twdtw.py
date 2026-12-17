"""Numba-accelerated multivariate Time-Weighted Dynamic Time Warping (TWDTW).

Evaluates leakage-free 5-fold spatial cross-validation over the 24-step smoothed
Sentinel-1 + Sentinel-2 phenology curves (RVI, BR, NDVI, EVI, SAVI) in
data/processed/gt_timeseries.parquet using the exact fold_id splits from
src/01_harmonize_gt.py.

For each outer fold:
1. Hyperparameters (alpha, beta) for the logistic time weight
   w(ti, tj) = 1 / (1 + exp(-alpha * (|ti - tj| - beta)))
   are tuned strictly inside the outer training fold via 4-fold inner spatial CV.
2. Channel-wise z-score statistics (mean, std) and median crop phenology
   templates are computed strictly from the training split (never test data).
3. Softmax temperatures (tau_bin, tau_mc) are calibrated on inner-CV training
   distances by minimizing negative log-likelihood.
4. Both Binary (Sugarcane vs. minimum distance among all Non-Sugarcane templates)
   and Multi-class (nearest crop template) predictions are evaluated out-of-fold.

Outputs:
- outputs/metrics/twdtw_results.csv
- outputs/metrics/twdtw_oof_predictions.csv
- outputs/metrics/twdtw_per_class_metrics.csv
- outputs/metrics/twdtw_confusion_matrix.csv
- outputs/figures/twdtw_median_phenology_curves.png (300 DPI)
- outputs/figures/twdtw_all_18_crop_templates.png (300 DPI)
- outputs/figures/twdtw_evaluation_diagnostics.png (300 DPI)
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "gt_timeseries.parquet"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
N_STEPS = 24
STEP_DAYS = 15
START_DATE = date(2025, 6, 1)
END_DATE = date(2026, 6, 1)

# Hyperparameter search grids tuned strictly inside each outer training fold
ALPHA_GRID = [0.02, 0.05, 0.10, 0.15, 0.25, 0.50]
BETA_GRID = [45.0, 55.0, 65.0, 75.0, 85.0, 100.0]

# Top / benchmark crops highlighted in the physical multi-index phenology figure
HIGHLIGHT_CROPS = [
    "Sugarcane",
    "Paddy",
    "Maize",
    "Cotton",
    "Soyabean",
    "Greengram",
    "Ragi",
    "Tur",
    "Coconut",
    "Fallow",
]

CROP_COLORS = {
    "Sugarcane": "#D62728",
    "Paddy": "#1F77B4",
    "Maize": "#FF7F0E",
    "Cotton": "#9467BD",
    "Soyabean": "#2CA02C",
    "Greengram": "#17BECF",
    "Ragi": "#8C564B",
    "Tur": "#E377C2",
    "Coconut": "#006400",
    "Fallow": "#7F7F7F",
}


def build_time_axis() -> tuple[list[datetime], np.ndarray]:
    """Return 24 window midpoint dates and elapsed days matching 02_gee_extract_s1_s2.py."""
    mid_dates: list[datetime] = []
    mid_elapsed: list[float] = []
    for t in range(N_STEPS):
        w_start = START_DATE + timedelta(days=t * STEP_DAYS)
        w_end = (
            END_DATE
            if t == N_STEPS - 1
            else START_DATE + timedelta(days=(t + 1) * STEP_DAYS)
        )
        w_mid = w_start + (w_end - w_start) / 2
        mid_dates.append(datetime(w_mid.year, w_mid.month, w_mid.day))
        mid_elapsed.append((w_mid - START_DATE).total_seconds() / 86400.0)
    return mid_dates, np.array(mid_elapsed, dtype=np.float64)


def load_timeseries_dataset(
    path: Path = TS_PARQUET_PATH,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Load gt_timeseries.parquet, extract (N, 24, 5) tensor, and validate CV integrity."""
    df = pd.read_parquet(path)

    # Verify spatial block integrity across fold_id (no spatial leakage)
    block_folds = df.groupby("spatial_block")["fold_id"].nunique()
    leaked = block_folds[block_folds > 1]
    if not leaked.empty:
        raise RuntimeError(f"Detected spatial block leakage across fold_id: {leaked}")

    channels = []
    for idx_name in INDICES:
        cols = [f"{idx_name}_t{t:02d}" for t in range(N_STEPS)]
        mat = df[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(mat).all():
            raise ValueError(f"Non-finite values found in {idx_name} columns.")
        channels.append(mat)

    # Shape: (N, T=24, D=5)
    X = np.stack(channels, axis=-1)
    classes = sorted(df["crop_label"].unique().tolist())

    # Verify every class appears in every fold
    fold_counts = pd.crosstab(df["crop_label"], df["fold_id"])
    if (fold_counts == 0).any().any():
        raise ValueError("Some crop_label is missing from at least one fold.")

    return df, X, classes


def compute_logistic_time_weights(
    elapsed_days: np.ndarray, alpha: float, beta: float
) -> np.ndarray:
    """Compute (T, T) logistic time penalty matrix w(ti, tj)."""
    dt = np.abs(elapsed_days[:, None] - elapsed_days[None, :])
    return 1.0 / (1.0 + np.exp(-alpha * (dt - beta)))


@njit(cache=True, fastmath=True)
def _twdtw_single(x: np.ndarray, y: np.ndarray, time_weights: np.ndarray) -> float:
    """Compute normalized multivariate TWDTW distance between (M, D) and (N, D) curves.

    Uses RMS Euclidean point distance across D=5 standardized indices plus the
    additive logistic time weight w(ti, tj), accumulated via standard DTW DP
    and divided by sequence length M=24.
    """
    m, d_dim = x.shape
    n = y.shape[0]
    dp = np.empty((m, n), dtype=np.float64)

    for i in range(m):
        for j in range(n):
            sq_sum = 0.0
            for d in range(d_dim):
                diff = x[i, d] - y[j, d]
                sq_sum += diff * diff
            local_cost = np.sqrt(sq_sum / d_dim) + time_weights[i, j]

            if i == 0 and j == 0:
                dp[0, 0] = local_cost
            elif i == 0:
                dp[0, j] = dp[0, j - 1] + local_cost
            elif j == 0:
                dp[i, 0] = dp[i - 1, 0] + local_cost
            else:
                prev = dp[i - 1, j - 1]
                if dp[i - 1, j] < prev:
                    prev = dp[i - 1, j]
                if dp[i, j - 1] < prev:
                    prev = dp[i, j - 1]
                dp[i, j] = local_cost + prev

    return dp[m - 1, n - 1] / m


@njit(parallel=True, cache=True, fastmath=True)
def compute_twdtw_distance_matrix(
    X: np.ndarray, templates: np.ndarray, time_weights: np.ndarray
) -> np.ndarray:
    """Compute (N_samples, N_classes) TWDTW distance matrix in parallel via Numba."""
    n_samples = X.shape[0]
    n_classes = templates.shape[0]
    dists = np.empty((n_samples, n_classes), dtype=np.float64)
    for i in prange(n_samples):
        for c in range(n_classes):
            dists[i, c] = _twdtw_single(X[i], templates[c], time_weights)
    return dists


def fit_standardizer_and_templates(
    X_train: np.ndarray, y_train_mc: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute channel-wise z-score stats and median templates strictly on training data."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    X_train_z = (X_train - mean) / std

    templates = np.empty((n_classes, X_train.shape[1], X_train.shape[2]), dtype=np.float64)
    for c in range(n_classes):
        mask = y_train_mc == c
        if not mask.any():
            raise ValueError(f"Training fold missing class index {c}.")
        templates[c] = np.median(X_train_z[mask], axis=0)

    return mean, std, templates


def apply_zscore(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply pre-fitted training-fold z-score normalization."""
    return (X - mean) / std


def split_binary_distances(
    dists: np.ndarray, sc_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (d_sugarcane, d_non_sugarcane_min, nearest_non_sc_cls_idx)."""
    d_sc = dists[:, sc_idx]
    non_sc_indices = np.array([c for c in range(dists.shape[1]) if c != sc_idx], dtype=int)
    d_non_sc_mat = dists[:, non_sc_indices]
    best_pos = np.argmin(d_non_sc_mat, axis=1)
    d_non_sc_min = d_non_sc_mat[np.arange(len(dists)), best_pos]
    nearest_non_sc_idx = non_sc_indices[best_pos]
    return d_sc, d_non_sc_min, nearest_non_sc_idx


def softmax_negative_distances(dists: np.ndarray, temperature: float) -> np.ndarray:
    """Convert distances to calibrated probabilities via temperature-scaled softmax."""
    return softmax(-dists / temperature, axis=1)


def _optimize_temperature(dists: np.ndarray, y_true: np.ndarray) -> float:
    """Fit softmax temperature > 0 minimizing cross-entropy on training-fold distances."""
    row_idx = np.arange(len(y_true))

    def _nll(log_tau: float) -> float:
        tau = float(np.exp(log_tau))
        lp = log_softmax(-dists / tau, axis=1)
        return float(-np.mean(lp[row_idx, y_true]))

    res = minimize_scalar(_nll, bounds=(-5.0, 4.0), method="bounded")
    return float(np.exp(res.x))


def _find_optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select binary decision threshold maximizing F1 strictly on training-fold OOF."""
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thresh[int(np.argmax(f1s))])


def tune_fold_hyperparameters(
    X_train: np.ndarray,
    y_bin_train: np.ndarray,
    y_mc_train: np.ndarray,
    fold_ids_train: np.ndarray,
    elapsed_days: np.ndarray,
    n_classes: int,
    sc_idx: int,
) -> tuple[float, float, float, float, float, pd.DataFrame]:
    """Tune (alpha, beta) and softmax temperatures via 4-fold inner spatial CV."""
    inner_folds = sorted(np.unique(fold_ids_train).tolist())

    # Precompute leakage-free z-scored inner validation sets & inner training templates
    inner_splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for vf in inner_folds:
        tr_mask = fold_ids_train != vf
        va_mask = fold_ids_train == vf
        mu, sd, tmpl = fit_standardizer_and_templates(
            X_train[tr_mask], y_mc_train[tr_mask], n_classes
        )
        X_va_z = apply_zscore(X_train[va_mask], mu, sd)
        inner_splits.append((va_mask, X_va_z, tmpl))

    grid_records: list[dict[str, float]] = []
    best_score = -1.0
    best_alpha = ALPHA_GRID[0]
    best_beta = BETA_GRID[0]
    best_inner_dists: np.ndarray | None = None

    for alpha in ALPHA_GRID:
        for beta in BETA_GRID:
            time_weights = compute_logistic_time_weights(elapsed_days, alpha, beta)
            inner_oof_dists = np.empty((len(X_train), n_classes), dtype=np.float64)
            for va_mask, X_va_z, tmpl in inner_splits:
                inner_oof_dists[va_mask] = compute_twdtw_distance_matrix(
                    X_va_z, tmpl, time_weights
                )

            d_sc, d_non_sc_min, _ = split_binary_distances(inner_oof_dists, sc_idx)
            bin_margin = d_non_sc_min - d_sc
            bin_pr_auc = float(average_precision_score(y_bin_train, bin_margin))
            bin_roc_auc = float(roc_auc_score(y_bin_train, bin_margin))
            mc_pred = np.argmin(inner_oof_dists, axis=1)
            mc_macro_f1 = float(
                f1_score(y_mc_train, mc_pred, average="macro", zero_division=0)
            )
            mc_acc = float(accuracy_score(y_mc_train, mc_pred))
            composite = 0.5 * (bin_pr_auc + mc_macro_f1)

            grid_records.append(
                {
                    "alpha": alpha,
                    "beta": beta,
                    "inner_bin_roc_auc": bin_roc_auc,
                    "inner_bin_pr_auc": bin_pr_auc,
                    "inner_mc_macro_f1": mc_macro_f1,
                    "inner_mc_accuracy": mc_acc,
                    "composite_score": composite,
                }
            )

            if composite > best_score:
                best_score = composite
                best_alpha = alpha
                best_beta = beta
                best_inner_dists = inner_oof_dists

    assert best_inner_dists is not None
    d_sc, d_non_sc_min, _ = split_binary_distances(best_inner_dists, sc_idx)
    d_bin_pair = np.column_stack([d_non_sc_min, d_sc])

    tau_bin = _optimize_temperature(d_bin_pair, y_bin_train)
    tau_mc = _optimize_temperature(best_inner_dists, y_mc_train)
    inner_prob_sc = softmax_negative_distances(d_bin_pair, tau_bin)[:, 1]
    bin_opt_thresh = _find_optimal_f1_threshold(y_bin_train, inner_prob_sc)

    return (
        best_alpha,
        best_beta,
        tau_bin,
        tau_mc,
        bin_opt_thresh,
        pd.DataFrame(grid_records),
    )


def evaluate_slice(
    y_bin: np.ndarray,
    pred_bin: np.ndarray,
    pred_bin_tuned: np.ndarray,
    prob_sc: np.ndarray,
    y_mc: np.ndarray,
    pred_mc: np.ndarray,
    probs_mc: np.ndarray,
    present_classes: list[int] | None = None,
) -> dict[str, float]:
    """Compute Binary and Multi-class evaluation metrics on a prediction slice."""
    prob_sc_clipped = np.clip(prob_sc, 1e-15, 1.0 - 1e-15)
    metrics: dict[str, float] = {
        "n_samples": int(len(y_bin)),
        "n_sugarcane": int(y_bin.sum()),
        "bin_roc_auc": float(roc_auc_score(y_bin, prob_sc)),
        "bin_pr_auc": float(average_precision_score(y_bin, prob_sc)),
        "bin_f1": float(f1_score(y_bin, pred_bin, zero_division=0)),
        "bin_f1_tuned_thresh": float(f1_score(y_bin, pred_bin_tuned, zero_division=0)),
        "bin_precision": float(precision_score(y_bin, pred_bin, zero_division=0)),
        "bin_recall": float(recall_score(y_bin, pred_bin, zero_division=0)),
        "bin_accuracy": float(accuracy_score(y_bin, pred_bin)),
        "bin_balanced_accuracy": float(balanced_accuracy_score(y_bin, pred_bin)),
        "bin_mcc": float(matthews_corrcoef(y_bin, pred_bin)),
        "bin_log_loss": float(log_loss(y_bin, prob_sc_clipped, labels=[0, 1])),
        "mc_accuracy": float(accuracy_score(y_mc, pred_mc)),
        "mc_balanced_accuracy": float(
            recall_score(
                y_mc,
                pred_mc,
                labels=present_classes,
                average="macro",
                zero_division=0,
            )
            if present_classes is not None
            else balanced_accuracy_score(y_mc, pred_mc)
        ),
        "mc_macro_f1": float(
            f1_score(
                y_mc,
                pred_mc,
                labels=present_classes,
                average="macro",
                zero_division=0,
            )
        ),
        "mc_weighted_f1": float(
            f1_score(
                y_mc,
                pred_mc,
                labels=present_classes,
                average="weighted",
                zero_division=0,
            )
        ),
        "mc_kappa": float(cohen_kappa_score(y_mc, pred_mc)),
    }

    if present_classes is None:
        all_labels = list(range(probs_mc.shape[1]))
        probs_clipped = np.clip(probs_mc, 1e-15, 1.0)
        probs_clipped /= probs_clipped.sum(axis=1, keepdims=True)
        y_bin_mat = label_binarize(y_mc, classes=all_labels)
        metrics["mc_roc_auc_ovr_macro"] = float(
            roc_auc_score(y_mc, probs_clipped, multi_class="ovr", average="macro")
        )
        metrics["mc_roc_auc_ovr_weighted"] = float(
            roc_auc_score(y_mc, probs_clipped, multi_class="ovr", average="weighted")
        )
        metrics["mc_pr_auc_macro"] = float(
            average_precision_score(y_bin_mat, probs_clipped, average="macro")
        )
        metrics["mc_pr_auc_weighted"] = float(
            average_precision_score(y_bin_mat, probs_clipped, average="weighted")
        )
        metrics["mc_log_loss"] = float(log_loss(y_mc, probs_clipped, labels=all_labels))
    else:
        # Subset (e.g., Mandya with 7 of 18 crop classes): compute OVR AUC over present classes
        probs_sub = np.clip(probs_mc[:, present_classes], 1e-15, 1.0)
        probs_sub /= probs_sub.sum(axis=1, keepdims=True)
        class_map = {orig: idx for idx, orig in enumerate(present_classes)}
        y_sub = np.array([class_map[int(v)] for v in y_mc], dtype=int)
        y_bin_mat = label_binarize(y_sub, classes=list(range(len(present_classes))))
        metrics["mc_roc_auc_ovr_macro"] = float(
            roc_auc_score(y_sub, probs_sub, multi_class="ovr", average="macro")
        )
        metrics["mc_roc_auc_ovr_weighted"] = float(
            roc_auc_score(y_sub, probs_sub, multi_class="ovr", average="weighted")
        )
        metrics["mc_pr_auc_macro"] = float(
            average_precision_score(y_bin_mat, probs_sub, average="macro")
        )
        metrics["mc_pr_auc_weighted"] = float(
            average_precision_score(y_bin_mat, probs_sub, average="weighted")
        )
        metrics["mc_log_loss"] = float(
            log_loss(y_sub, probs_sub, labels=list(range(len(present_classes))))
        )

    return metrics


def run_spatial_cv(
    df: pd.DataFrame, X: np.ndarray, classes: list[str], elapsed_days: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, list[pd.DataFrame]]:
    """Run 5-fold spatial CV TWDTW with strictly fold-isolated tuning & templates."""
    n_samples = len(df)
    n_classes = len(classes)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    sc_idx = cls_to_idx["Sugarcane"]

    y_mc = df["crop_label"].map(cls_to_idx).to_numpy(dtype=int)
    y_bin = df["is_sugarcane"].to_numpy(dtype=int)
    fold_ids = df["fold_id"].to_numpy(dtype=int)

    oof_dists = np.empty((n_samples, n_classes), dtype=np.float64)
    oof_probs_mc = np.empty((n_samples, n_classes), dtype=np.float64)
    oof_prob_sc = np.empty(n_samples, dtype=np.float64)
    oof_d_sc = np.empty(n_samples, dtype=np.float64)
    oof_d_non_sc = np.empty(n_samples, dtype=np.float64)
    oof_nearest_non_sc = np.empty(n_samples, dtype=int)
    oof_pred_bin = np.empty(n_samples, dtype=int)
    oof_pred_bin_tuned = np.empty(n_samples, dtype=int)
    oof_pred_mc = np.empty(n_samples, dtype=int)
    oof_alpha = np.empty(n_samples, dtype=np.float64)
    oof_beta = np.empty(n_samples, dtype=np.float64)
    oof_tau_bin = np.empty(n_samples, dtype=np.float64)
    oof_tau_mc = np.empty(n_samples, dtype=np.float64)

    fold_templates = np.empty((5, n_classes, N_STEPS, len(INDICES)), dtype=np.float64)
    fold_rows: list[dict[str, object]] = []
    tuning_grids: list[pd.DataFrame] = []

    for test_fold in range(5):
        t0 = time.perf_counter()
        tr_mask = fold_ids != test_fold
        te_mask = fold_ids == test_fold

        alpha, beta, tau_bin, tau_mc, bin_thresh, grid_df = tune_fold_hyperparameters(
            X_train=X[tr_mask],
            y_bin_train=y_bin[tr_mask],
            y_mc_train=y_mc[tr_mask],
            fold_ids_train=fold_ids[tr_mask],
            elapsed_days=elapsed_days,
            n_classes=n_classes,
            sc_idx=sc_idx,
        )
        grid_df["fold_id"] = test_fold
        tuning_grids.append(grid_df)

        # Fit z-score standardizer & median templates strictly on outer training fold
        mu_tr, sd_tr, templates = fit_standardizer_and_templates(
            X[tr_mask], y_mc[tr_mask], n_classes
        )
        fold_templates[test_fold] = templates
        X_test_z = apply_zscore(X[te_mask], mu_tr, sd_tr)

        time_weights = compute_logistic_time_weights(elapsed_days, alpha, beta)
        test_dists = compute_twdtw_distance_matrix(X_test_z, templates, time_weights)

        d_sc, d_non_sc, nearest_non_sc = split_binary_distances(test_dists, sc_idx)
        d_bin_pair = np.column_stack([d_non_sc, d_sc])
        prob_sc = softmax_negative_distances(d_bin_pair, tau_bin)[:, 1]
        probs_mc = softmax_negative_distances(test_dists, tau_mc)

        pred_bin = (d_sc < d_non_sc).astype(int)
        pred_bin_tuned = (prob_sc >= bin_thresh).astype(int)
        pred_mc = np.argmin(test_dists, axis=1)

        oof_dists[te_mask] = test_dists
        oof_probs_mc[te_mask] = probs_mc
        oof_prob_sc[te_mask] = prob_sc
        oof_d_sc[te_mask] = d_sc
        oof_d_non_sc[te_mask] = d_non_sc
        oof_nearest_non_sc[te_mask] = nearest_non_sc
        oof_pred_bin[te_mask] = pred_bin
        oof_pred_bin_tuned[te_mask] = pred_bin_tuned
        oof_pred_mc[te_mask] = pred_mc
        oof_alpha[te_mask] = alpha
        oof_beta[te_mask] = beta
        oof_tau_bin[te_mask] = tau_bin
        oof_tau_mc[te_mask] = tau_mc

        fold_metrics = evaluate_slice(
            y_bin=y_bin[te_mask],
            pred_bin=pred_bin,
            pred_bin_tuned=pred_bin_tuned,
            prob_sc=prob_sc,
            y_mc=y_mc[te_mask],
            pred_mc=pred_mc,
            probs_mc=probs_mc,
        )
        elapsed = time.perf_counter() - t0
        fold_rows.append(
            {
                "eval_scope": f"fold_{test_fold}",
                "alpha": alpha,
                "beta": beta,
                "tau_bin": tau_bin,
                "tau_mc": tau_mc,
                "bin_opt_thresh": bin_thresh,
                **fold_metrics,
            }
        )
        print(
            f"Fold {test_fold} ({elapsed:.2f}s) | alpha={alpha:.2f}, beta={beta:.0f}d, "
            f"tau_bin={tau_bin:.4f}, tau_mc={tau_mc:.4f} | "
            f"Bin ROC-AUC={fold_metrics['bin_roc_auc']:.4f}, PR-AUC={fold_metrics['bin_pr_auc']:.4f}, "
            f"F1={fold_metrics['bin_f1']:.4f} | "
            f"MC Acc={fold_metrics['mc_accuracy']:.4f}, Macro-F1={fold_metrics['mc_macro_f1']:.4f}, "
            f"ROC-AUC={fold_metrics['mc_roc_auc_ovr_macro']:.4f}",
            flush=True,
        )

    fold_df = pd.DataFrame(fold_rows)
    numeric_cols = [c for c in fold_df.columns if c != "eval_scope"]

    cv_mean_row: dict[str, object] = {"eval_scope": "cv_mean"}
    cv_std_row: dict[str, object] = {"eval_scope": "cv_std"}
    for col in numeric_cols:
        cv_mean_row[col] = float(fold_df[col].mean())
        cv_std_row[col] = float(fold_df[col].std(ddof=1))

    oof_overall_metrics = evaluate_slice(
        y_bin=y_bin,
        pred_bin=oof_pred_bin,
        pred_bin_tuned=oof_pred_bin_tuned,
        prob_sc=oof_prob_sc,
        y_mc=y_mc,
        pred_mc=oof_pred_mc,
        probs_mc=oof_probs_mc,
    )
    oof_overall_row: dict[str, object] = {
        "eval_scope": "oof_overall",
        "alpha": float(fold_df["alpha"].mean()),
        "beta": float(fold_df["beta"].mean()),
        "tau_bin": float(fold_df["tau_bin"].mean()),
        "tau_mc": float(fold_df["tau_mc"].mean()),
        "bin_opt_thresh": float(fold_df["bin_opt_thresh"].mean()),
        **oof_overall_metrics,
    }

    mandya_mask = (df["district"] == "Mandya").to_numpy()
    mandya_present = sorted(np.unique(y_mc[mandya_mask]).tolist())
    oof_mandya_metrics = evaluate_slice(
        y_bin=y_bin[mandya_mask],
        pred_bin=oof_pred_bin[mandya_mask],
        pred_bin_tuned=oof_pred_bin_tuned[mandya_mask],
        prob_sc=oof_prob_sc[mandya_mask],
        y_mc=y_mc[mandya_mask],
        pred_mc=oof_pred_mc[mandya_mask],
        probs_mc=oof_probs_mc[mandya_mask],
        present_classes=mandya_present,
    )
    oof_mandya_row: dict[str, object] = {
        "eval_scope": "oof_mandya",
        "alpha": float(fold_df["alpha"].mean()),
        "beta": float(fold_df["beta"].mean()),
        "tau_bin": float(fold_df["tau_bin"].mean()),
        "tau_mc": float(fold_df["tau_mc"].mean()),
        "bin_opt_thresh": float(fold_df["bin_opt_thresh"].mean()),
        **oof_mandya_metrics,
    }

    results_df = pd.DataFrame(
        fold_rows + [cv_mean_row, cv_std_row, oof_overall_row, oof_mandya_row]
    )

    # Assemble tidy per-sample OOF prediction dataframe
    pred_crop_names = [classes[i] for i in oof_pred_mc]
    nearest_non_sc_names = [classes[i] for i in oof_nearest_non_sc]
    oof_df = pd.DataFrame(
        {
            "sample_id": df["sample_id"].to_numpy(),
            "fold_id": fold_ids,
            "district": df["district"].to_numpy(),
            "season": df["season"].to_numpy(),
            "spatial_block": df["spatial_block"].to_numpy(),
            "crop_label": df["crop_label"].to_numpy(),
            "is_sugarcane": y_bin,
            "pred_crop": pred_crop_names,
            "pred_is_sugarcane": oof_pred_bin,
            "pred_is_sugarcane_tuned": oof_pred_bin_tuned,
            "prob_sugarcane": oof_prob_sc,
            "dist_sugarcane": oof_d_sc,
            "dist_non_sugarcane_min": oof_d_non_sc,
            "dist_margin_bin": oof_d_non_sc - oof_d_sc,
            "nearest_non_sugarcane_crop": nearest_non_sc_names,
            "alpha": oof_alpha,
            "beta": oof_beta,
            "tau_bin": oof_tau_bin,
            "tau_mc": oof_tau_mc,
        }
    )
    for c_idx, cls_name in enumerate(classes):
        oof_df[f"dist_{cls_name}"] = oof_dists[:, c_idx]
    for c_idx, cls_name in enumerate(classes):
        oof_df[f"prob_{cls_name}"] = oof_probs_mc[:, c_idx]

    # Per-class OOF metrics
    per_class_rows: list[dict[str, object]] = []
    for c_idx, cls_name in enumerate(classes):
        y_c = (y_mc == c_idx).astype(int)
        p_c = (oof_pred_mc == c_idx).astype(int)
        prob_c = oof_probs_mc[:, c_idx]
        per_class_rows.append(
            {
                "crop_label": cls_name,
                "support": int(y_c.sum()),
                "predicted_count": int(p_c.sum()),
                "precision": float(precision_score(y_c, p_c, zero_division=0)),
                "recall": float(recall_score(y_c, p_c, zero_division=0)),
                "f1": float(f1_score(y_c, p_c, zero_division=0)),
                "ovr_roc_auc": float(roc_auc_score(y_c, prob_c)),
                "ovr_pr_auc": float(average_precision_score(y_c, prob_c)),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows).sort_values(
        by="support", ascending=False
    ).reset_index(drop=True)

    cm = confusion_matrix(y_mc, oof_pred_mc, labels=list(range(n_classes)))
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.index.name = "true_crop"

    return results_df, oof_df, per_class_df, cm_df, fold_templates, tuning_grids


def _configure_clean_style() -> None:
    """Apply clean, minimalist white-background publication matplotlib style."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
        }
    )


def plot_median_phenology_curves(
    df: pd.DataFrame, mid_dates: list[datetime], out_path: Path
) -> None:
    """Plot 300 DPI median S1+S2 crop phenology curves with Sugarcane IQR envelope."""
    _configure_clean_style()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    axes_flat = axes.ravel()

    index_labels = {
        "NDVI": "NDVI (Sentinel-2)",
        "EVI": "EVI (Sentinel-2)",
        "SAVI": "SAVI (Sentinel-2)",
        "RVI": "RVI (Sentinel-1, 4·VH / (VV + VH))",
        "BR": "Backscatter Ratio BR (Sentinel-1, VH / VV)",
    }

    counts = df["crop_label"].value_counts().to_dict()
    dates_num = mdates.date2num(mid_dates)

    plot_order = ["NDVI", "EVI", "SAVI", "RVI", "BR"]
    for ax_idx, idx_name in enumerate(plot_order):
        ax = axes_flat[ax_idx]
        cols = [f"{idx_name}_t{t:02d}" for t in range(N_STEPS)]

        # Plot Non-Sugarcane focal crops first
        for crop in HIGHLIGHT_CROPS:
            if crop == "Sugarcane":
                continue
            sub = df[df["crop_label"] == crop][cols].to_numpy(dtype=np.float64)
            med = np.median(sub, axis=0)
            ax.plot(
                dates_num,
                med,
                color=CROP_COLORS[crop],
                linewidth=1.55,
                alpha=0.88,
                label=f"{crop} (n={counts[crop]})",
                zorder=3,
            )

        # Plot Sugarcane prominently with 25th-75th percentile IQR ribbon
        sc_sub = df[df["crop_label"] == "Sugarcane"][cols].to_numpy(dtype=np.float64)
        sc_med = np.median(sc_sub, axis=0)
        sc_q25 = np.percentile(sc_sub, 25, axis=0)
        sc_q75 = np.percentile(sc_sub, 75, axis=0)
        ax.fill_between(
            dates_num,
            sc_q25,
            sc_q75,
            color=CROP_COLORS["Sugarcane"],
            alpha=0.16,
            zorder=2,
            label="Sugarcane IQR (25th–75th pct.)",
        )
        ax.plot(
            dates_num,
            sc_med,
            color=CROP_COLORS["Sugarcane"],
            linewidth=2.8,
            zorder=5,
            label=f"Sugarcane (n={counts['Sugarcane']})",
        )

        ax.set_title(index_labels[idx_name], pad=8)
        ax.set_ylabel(idx_name)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

    # Use 6th subplot cleanly for legend + dataset summary
    legend_ax = axes_flat[5]
    legend_ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Move Sugarcane & Sugarcane IQR to the top of the legend
    order = [len(handles) - 1, len(handles) - 2] + list(range(len(handles) - 2))
    legend_ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        ncol=1,
        fontsize=9.2,
        title="Crop Class (Median Phenology)",
        title_fontsize=10.5,
    )
    legend_ax.text(
        0.02,
        0.04,
        "24 x 15-day Savitzky-Golay smoothed composites\n"
        "Period: Jun 2025 – May 2026 | Total polygons: 7,083\n"
        "Top 9 crop classes + Fallow shown (18 classes total)",
        transform=legend_ax.transAxes,
        fontsize=8.5,
        color="#4B5563",
        verticalalignment="bottom",
    )

    for ax in [axes_flat[2], axes[1, 0], axes[1, 1]]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Composite Window Midpoint")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.suptitle(
        "Median Multi-Sensor Crop Phenology Curves (Sentinel-1 + Sentinel-2)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_zscored_crop_templates(
    fold_templates: np.ndarray,
    classes: list[str],
    mid_dates: list[datetime],
    counts: dict[str, int],
    out_path: Path,
) -> None:
    """Plot 300 DPI 3x6 grid of z-scored median templates across all 18 crop classes."""
    _configure_clean_style()
    mean_templates = fold_templates.mean(axis=0)  # (18, 24, 5)
    std_templates = fold_templates.std(axis=0)

    sorted_crops = sorted(classes, key=lambda c: counts[c], reverse=True)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    dates_num = mdates.date2num(mid_dates)

    idx_palette = {
        "NDVI": "#1B9E77",
        "EVI": "#66A61E",
        "SAVI": "#A6761D",
        "RVI": "#7570B3",
        "BR": "#E7298A",
    }

    fig, axes = plt.subplots(3, 6, figsize=(17.5, 9.2), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    y_min = float(mean_templates.min()) - 0.35
    y_max = float(mean_templates.max()) + 0.35

    for panel_idx, crop in enumerate(sorted_crops):
        ax = axes_flat[panel_idx]
        c_idx = cls_to_idx[crop]
        ax.axhline(0.0, color="#9CA3AF", linewidth=0.7, linestyle=":")
        for d_idx, idx_name in enumerate(INDICES):
            curve = mean_templates[c_idx, :, d_idx]
            band = std_templates[c_idx, :, d_idx]
            ax.plot(
                dates_num,
                curve,
                color=idx_palette[idx_name],
                linewidth=1.6,
                label=idx_name if panel_idx == 0 else None,
            )
            ax.fill_between(
                dates_num,
                curve - band,
                curve + band,
                color=idx_palette[idx_name],
                alpha=0.14,
            )

        title_color = "#B91C1C" if crop == "Sugarcane" else "#111827"
        ax.set_title(f"{crop} (n={counts[crop]})", color=title_color, fontsize=10, pad=5)
        ax.set_ylim(y_min, y_max)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        if panel_idx % 6 == 0:
            ax.set_ylabel("Z-score")
        if panel_idx >= 12:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=5,
        fontsize=9.5,
    )
    fig.suptitle(
        "Fold-Averaged Z-Scored Median Crop Phenology Templates (All 18 Classes, Mean ± SD Across 5 Training Folds)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_evaluation_diagnostics(
    oof_df: pd.DataFrame,
    tuning_grids: list[pd.DataFrame],
    cm_df: pd.DataFrame,
    results_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 300 DPI 3-panel TWDTW evaluation diagnostics figure."""
    _configure_clean_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    y_bin = oof_df["is_sugarcane"].to_numpy()
    prob_sc = oof_df["prob_sugarcane"].to_numpy()
    folds = oof_df["fold_id"].to_numpy()

    # Panel A: Binary ROC and PR summary curves (OOF + per-fold)
    ax_roc = axes[0]
    for f in range(5):
        m = folds == f
        fpr_f, tpr_f, _ = roc_curve(y_bin[m], prob_sc[m])
        ax_roc.plot(fpr_f, tpr_f, color="#93C5FD", linewidth=1.0, alpha=0.7)
    fpr, tpr, _ = roc_curve(y_bin, prob_sc)
    oof_row = results_df[results_df["eval_scope"] == "oof_overall"].iloc[0]
    mandya_row = results_df[results_df["eval_scope"] == "oof_mandya"].iloc[0]
    ax_roc.plot(
        fpr,
        tpr,
        color="#1D4ED8",
        linewidth=2.3,
        label=f"All Districts OOF (AUC = {oof_row['bin_roc_auc']:.3f})",
    )
    m_mask = (oof_df["district"] == "Mandya").to_numpy()
    fpr_m, tpr_m, _ = roc_curve(y_bin[m_mask], prob_sc[m_mask])
    ax_roc.plot(
        fpr_m,
        tpr_m,
        color="#DC2626",
        linewidth=2.0,
        linestyle="--",
        label=f"Mandya OOF (AUC = {mandya_row['bin_roc_auc']:.3f})",
    )
    ax_roc.plot([0, 1], [0, 1], color="#6B7280", linestyle=":", linewidth=1.0)
    ax_roc.set_title("A. Binary Sugarcane Detection (ROC)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.text(
        0.04,
        0.88,
        f"OOF PR-AUC = {oof_row['bin_pr_auc']:.3f}\nMandya PR-AUC = {mandya_row['bin_pr_auc']:.3f}",
        transform=ax_roc.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )

    # Panel B: Inner-CV Tuning Surface (mean across 5 folds)
    ax_heat = axes[1]
    mean_grid = (
        pd.concat(tuning_grids, ignore_index=True)
        .groupby(["alpha", "beta"], as_index=False)["composite_score"]
        .mean()
        .pivot(index="alpha", columns="beta", values="composite_score")
    )
    im = ax_heat.imshow(mean_grid.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax_heat.set_xticks(range(len(mean_grid.columns)))
    ax_heat.set_xticklabels([f"{b:.0f}" for b in mean_grid.columns])
    ax_heat.set_yticks(range(len(mean_grid.index)))
    ax_heat.set_yticklabels([f"{a:.2f}" for a in mean_grid.index])
    ax_heat.set_xlabel("Logistic midpoint β (days)")
    ax_heat.set_ylabel("Logistic steepness α (day⁻¹)")
    ax_heat.set_title("B. Inner-CV Tuning (0.5·PR-AUC + 0.5·Macro-F1)")
    ax_heat.grid(False)
    for r_idx in range(mean_grid.shape[0]):
        for c_idx in range(mean_grid.shape[1]):
            val = mean_grid.iloc[r_idx, c_idx]
            ax_heat.text(
                c_idx,
                r_idx,
                f"{val:.3f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if val > mean_grid.to_numpy().mean() else "#111827",
            )
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    # Panel C: Row-normalized 18x18 Multi-class Confusion Matrix
    ax_cm = axes[2]
    cm_vals = cm_df.to_numpy(dtype=np.float64)
    row_sums = np.maximum(cm_vals.sum(axis=1, keepdims=True), 1.0)
    cm_norm = 100.0 * cm_vals / row_sums
    im_cm = ax_cm.imshow(cm_norm, aspect="auto", cmap="Blues", vmin=0.0, vmax=80.0)
    ax_cm.set_xticks(range(len(cm_df.columns)))
    ax_cm.set_xticklabels(cm_df.columns, rotation=60, ha="right", fontsize=7.0)
    ax_cm.set_yticks(range(len(cm_df.index)))
    ax_cm.set_yticklabels(cm_df.index, fontsize=7.0)
    ax_cm.set_xlabel("Predicted Crop Template")
    ax_cm.set_ylabel("True Crop Label")
    ax_cm.set_title(
        f"C. Multi-Class Confusion (Acc={oof_row['mc_accuracy']:.3f}, BalAcc={oof_row['mc_balanced_accuracy']:.3f})"
    )
    ax_cm.grid(False)
    cbar_cm = fig.colorbar(im_cm, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar_cm.set_label("Row Recall (%)", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    mid_dates, elapsed_days = build_time_axis()
    df, X, classes = load_timeseries_dataset(TS_PARQUET_PATH)
    print(
        f"Loaded {len(df)} samples x {X.shape[1]} steps x {X.shape[2]} indices | "
        f"{len(classes)} crop classes | 5 spatial folds",
        flush=True,
    )

    results_df, oof_df, per_class_df, cm_df, fold_templates, tuning_grids = run_spatial_cv(
        df=df, X=X, classes=classes, elapsed_days=elapsed_days
    )

    results_path = METRICS_DIR / "twdtw_results.csv"
    oof_path = METRICS_DIR / "twdtw_oof_predictions.csv"
    per_class_path = METRICS_DIR / "twdtw_per_class_metrics.csv"
    cm_path = METRICS_DIR / "twdtw_confusion_matrix.csv"

    results_df.to_csv(results_path, index=False)
    oof_df.to_csv(oof_path, index=False)
    per_class_df.to_csv(per_class_path, index=False)
    cm_df.to_csv(cm_path)

    print(f"\nSaved summary metrics: {results_path}", flush=True)
    print(f"Saved OOF predictions: {oof_path} ({len(oof_df)} rows)", flush=True)
    print(f"Saved per-class metrics: {per_class_path}", flush=True)
    print(f"Saved confusion matrix: {cm_path}\n", flush=True)

    print("=== TWDTW SUMMARY RESULTS ===")
    display_cols = [
        "eval_scope",
        "alpha",
        "beta",
        "bin_roc_auc",
        "bin_pr_auc",
        "bin_f1",
        "bin_f1_tuned_thresh",
        "mc_accuracy",
        "mc_balanced_accuracy",
        "mc_macro_f1",
        "mc_roc_auc_ovr_macro",
        "mc_pr_auc_macro",
    ]
    print(results_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== TOP/BOTTOM PER-CLASS OOF METRICS ===")
    print(per_class_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    counts = df["crop_label"].value_counts().to_dict()
    fig1_path = FIGURES_DIR / "twdtw_median_phenology_curves.png"
    fig2_path = FIGURES_DIR / "twdtw_all_18_crop_templates.png"
    fig3_path = FIGURES_DIR / "twdtw_evaluation_diagnostics.png"

    plot_median_phenology_curves(df, mid_dates, fig1_path)
    plot_zscored_crop_templates(fold_templates, classes, mid_dates, counts, fig2_path)
    plot_evaluation_diagnostics(oof_df, tuning_grids, cm_df, results_df, fig3_path)

    print(f"\nSaved 300 DPI figures:")
    print(f"  - {fig1_path}")
    print(f"  - {fig2_path}")
    print(f"  - {fig3_path}")


if __name__ == "__main__":
    main()
