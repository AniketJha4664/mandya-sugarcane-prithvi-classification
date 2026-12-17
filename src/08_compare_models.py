"""Task 5: Master Model Comparison, McNemar Statistical Tests & 300-DPI Publication Figures.

Aggregates all out-of-fold results across:
  - outputs/metrics/prithvi_gbdt_results.csv + oof_prithvi_{xgboost,lightgbm}_{binary,multiclass}.parquet
  - outputs/metrics/dl_svm_results.csv       + oof_<model>_{binary,multiclass}.parquet
  - outputs/metrics/twdtw_results.csv        + twdtw_oof_predictions.csv
  - outputs/metrics/feature_ablation_matrix.csv (+ feature_ablation_folds.csv)

Outputs:
  - outputs/metrics/master_comparison.csv
  - outputs/metrics/mcnemar_tests.csv
  - outputs/figures/fig1_model_comparison_bar.png (300 DPI)
  - outputs/figures/fig2_feature_ablation_heatmap.png (300 DPI)
  - outputs/figures/fig3_confusion_matrices.png (300 DPI)
  - outputs/figures/fig4_shap_feature_importance.png (300 DPI)
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

mod_dl = importlib.import_module("05_train_dl_and_svm")

PROJECT_ROOT = mod_dl.PROJECT_ROOT
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
N_FOLDS = 5

MODEL_DISPLAY = {
    "prithvi_xgboost": "Prithvi + S1/S2 XGBoost",
    "prithvi_lightgbm": "Prithvi + S1/S2 LightGBM",
    "ancillary_xgboost": "Prithvi+S1/S2+Ancillary XGBoost",
    "ancillary_lightgbm": "Prithvi+S1/S2+Ancillary LightGBM",
    "rbf_svm": "RBF-SVM (S1+S2)",
    "tempcnn": "TempCNN (S1+S2)",
    "resnet1d": "1D-ResNet (S1+S2)",
    "inceptiontime": "InceptionTime (S1+S2)",
    "ltae": "L-TAE (S1+S2)",
    "bigru_attn": "BiGRU+Attn (S1+S2)",
    "multimodal_fusion": "MultiModal Fusion (Prithvi+S1+S2)",
    "twdtw": "TWDTW (S1+S2)",
}

BASELINE_MODELS = [
    "prithvi_xgboost",
    "prithvi_lightgbm",
    "rbf_svm",
    "tempcnn",
    "resnet1d",
    "inceptiontime",
    "ltae",
    "bigru_attn",
    "multimodal_fusion",
    "twdtw",
]


def _configure_pub_style() -> None:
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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
        }
    )


def _load_oof_predictions(model_key: str, task: str, classes: list[str]) -> pd.DataFrame:
    """Load standardized per-sample OOF dataframe for any baseline model."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    if model_key == "twdtw":
        raw = pd.read_csv(METRICS_DIR / "twdtw_oof_predictions.csv").sort_values("sample_id").reset_index(drop=True)
        out = pd.DataFrame(
            {
                "sample_id": raw["sample_id"].to_numpy(dtype=np.int64),
                "fold_id": raw["fold_id"].to_numpy(dtype=np.int64),
                "district": raw["district"].to_numpy(),
                "crop_label": raw["crop_label"].to_numpy(),
                "is_sugarcane": raw["is_sugarcane"].to_numpy(dtype=np.int64),
            }
        )
        if task == "binary":
            out["y_true"] = raw["is_sugarcane"].to_numpy(dtype=np.int64)
            out["y_pred"] = raw["pred_is_sugarcane"].to_numpy(dtype=np.int64)
            out["pred_prob"] = raw["prob_sugarcane"].to_numpy(dtype=np.float32)
        else:
            out["y_true"] = raw["crop_label"].map(cls_to_idx).to_numpy(dtype=np.int64)
            out["y_pred"] = raw["pred_crop"].map(cls_to_idx).to_numpy(dtype=np.int64)
            for c in classes:
                out[f"prob_{c}"] = raw[f"prob_{c}"].to_numpy(dtype=np.float32)
        return out

    pq_path = METRICS_DIR / f"oof_{model_key}_{task}.parquet"
    df = pd.read_parquet(pq_path).sort_values("sample_id").reset_index(drop=True)
    return df


def _eval_fold_slice(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    task: str,
    sugarcane_idx: int,
    n_classes: int,
) -> dict[str, float]:
    """Compute unified Binary or Multi-class metrics on one fold or OOF array."""
    if task == "binary":
        return {
            "oa": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "sugarcane_precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "sugarcane_recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "sugarcane_f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "kappa": float(cohen_kappa_score(y_true, y_pred)),
            "roc_auc": float(roc_auc_score(y_true, probs)),
            "pr_auc": float(average_precision_score(y_true, probs)),
        }

    probs_c = np.clip(probs, 1e-15, 1.0)
    probs_c /= probs_c.sum(axis=1, keepdims=True)
    labels = list(range(n_classes))
    y_bin_mat = label_binarize(y_true, classes=labels)

    sc_true = (y_true == sugarcane_idx).astype(int)
    sc_pred = (y_pred == sugarcane_idx).astype(int)
    sc_prob = probs_c[:, sugarcane_idx]

    return {
        "oa": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sugarcane_precision": float(precision_score(sc_true, sc_pred, zero_division=0)),
        "sugarcane_recall": float(recall_score(sc_true, sc_pred, zero_division=0)),
        "sugarcane_f1": float(f1_score(sc_true, sc_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probs_c, multi_class="ovr", average="macro")),
        "pr_auc": float(average_precision_score(y_bin_mat, probs_c, average="macro")),
    }


def build_master_comparison(classes: list[str]) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Aggregate 5-fold mean ± std and OOF metrics across all models and tasks."""
    sugarcane_idx = classes.index("Sugarcane")
    n_classes = len(classes)
    prob_cols = [f"prob_{c}" for c in classes]

    oof_cache: dict[tuple[str, str], pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []

    metric_names = [
        "oa",
        "balanced_accuracy",
        "sugarcane_precision",
        "sugarcane_recall",
        "sugarcane_f1",
        "macro_f1",
        "weighted_f1",
        "kappa",
        "roc_auc",
        "pr_auc",
    ]

    for task in ("binary", "multiclass"):
        for mkey in BASELINE_MODELS:
            oof_df = _load_oof_predictions(mkey, task, classes)
            oof_cache[(mkey, task)] = oof_df

            folds = oof_df["fold_id"].to_numpy(dtype=int)
            y_true = oof_df["y_true"].to_numpy(dtype=int)
            y_pred = oof_df["y_pred"].to_numpy(dtype=int)
            probs = (
                oof_df["pred_prob"].to_numpy(dtype=np.float64)
                if task == "binary"
                else oof_df[prob_cols].to_numpy(dtype=np.float64)
            )

            fold_metrics = [
                _eval_fold_slice(
                    y_true[folds == f],
                    y_pred[folds == f],
                    probs[folds == f],
                    task,
                    sugarcane_idx,
                    n_classes,
                )
                for f in range(N_FOLDS)
            ]
            oof_overall = _eval_fold_slice(y_true, y_pred, probs, task, sugarcane_idx, n_classes)

            # Mandya subset OOF metrics
            m_mask = (oof_df["district"] == "Mandya").to_numpy()
            if task == "binary":
                mandya_score = float(f1_score(y_true[m_mask], y_pred[m_mask], zero_division=0))
            else:
                present_m = sorted(np.unique(y_true[m_mask]).tolist())
                mandya_score = float(
                    f1_score(y_true[m_mask], y_pred[m_mask], labels=present_m, average="macro", zero_division=0)
                )

            rec: dict[str, Any] = {
                "task": task,
                "model_key": mkey,
                "model_name": MODEL_DISPLAY[mkey],
                "n_samples": int(len(oof_df)),
                "mandya_f1_or_macro_f1": mandya_score,
            }
            for mn in metric_names:
                vals = np.array([fm[mn] for fm in fold_metrics], dtype=np.float64)
                mean_v = float(vals.mean())
                std_v = float(vals.std(ddof=1))
                rec[f"{mn}_mean"] = mean_v
                rec[f"{mn}_std"] = std_v
                rec[f"{mn}_oof"] = oof_overall[mn]
                rec[f"{mn}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
            rows.append(rec)

        # Append Subset 11 Ancillary GBDT models from feature_ablation_folds.csv
        ab_folds_path = METRICS_DIR / "feature_ablation_folds.csv"
        if ab_folds_path.exists():
            ab_folds = pd.read_csv(ab_folds_path)
            for base_m, mkey in [("xgboost", "ancillary_xgboost"), ("lightgbm", "ancillary_lightgbm")]:
                sub = ab_folds[
                    (ab_folds["subset_id"] == "11_prithvi_s1_s2_ancillary")
                    & (ab_folds["model"] == base_m)
                    & (ab_folds["task"] == task)
                ]
                if sub.empty:
                    continue
                f_sub = sub[sub["split"].str.startswith("fold_")]
                oof_sub = sub[sub["split"] == "oof_overall"].iloc[0]

                col_map = (
                    {
                        "oa": "accuracy",
                        "balanced_accuracy": "balanced_accuracy",
                        "sugarcane_precision": "precision",
                        "sugarcane_recall": "recall",
                        "sugarcane_f1": "f1_sugarcane",
                        "macro_f1": None,
                        "weighted_f1": None,
                        "kappa": None,
                        "roc_auc": "roc_auc",
                        "pr_auc": "pr_auc",
                    }
                    if task == "binary"
                    else {
                        "oa": "accuracy",
                        "balanced_accuracy": "balanced_accuracy",
                        "sugarcane_precision": None,
                        "sugarcane_recall": None,
                        "sugarcane_f1": "sugarcane_f1",
                        "macro_f1": "macro_f1",
                        "weighted_f1": "weighted_f1",
                        "kappa": "cohen_kappa",
                        "roc_auc": "roc_auc_ovr_macro",
                        "pr_auc": None,
                    }
                )
                rec = {
                    "task": task,
                    "model_key": mkey,
                    "model_name": MODEL_DISPLAY[mkey],
                    "n_samples": int(oof_sub["n_val"]),
                    "mandya_f1_or_macro_f1": float(
                        oof_sub["mandya_f1"] if task == "binary" else oof_sub["mandya_macro_f1"]
                    ),
                }
                for mn, src_col in col_map.items():
                    if src_col is None or src_col not in f_sub.columns:
                        rec[f"{mn}_mean"] = np.nan
                        rec[f"{mn}_std"] = np.nan
                        rec[f"{mn}_oof"] = np.nan
                        rec[f"{mn}_fmt"] = "—"
                    else:
                        vals = f_sub[src_col].to_numpy(dtype=np.float64)
                        mean_v = float(vals.mean())
                        std_v = float(vals.std(ddof=1))
                        rec[f"{mn}_mean"] = mean_v
                        rec[f"{mn}_std"] = std_v
                        rec[f"{mn}_oof"] = float(oof_sub[src_col])
                        rec[f"{mn}_fmt"] = f"{mean_v:.4f} ± {std_v:.4f}"
                rows.append(rec)

    comp_df = pd.DataFrame(rows)
    # Sort cleanly within each task by primary metric (PR-AUC for binary, Macro-F1 for multiclass)
    bin_df = comp_df[comp_df["task"] == "binary"].sort_values("pr_auc_mean", ascending=False)
    mc_df = comp_df[comp_df["task"] == "multiclass"].sort_values("macro_f1_mean", ascending=False)
    comp_df = pd.concat([bin_df, mc_df], ignore_index=True)
    return comp_df, oof_cache


def run_mcnemar_tests(
    comp_df: pd.DataFrame,
    oof_cache: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Run continuity-corrected McNemar's test between top 3 baseline models (+ vs TWDTW)."""
    records: list[dict[str, Any]] = []
    for task, sort_col in [("binary", "pr_auc_mean"), ("multiclass", "macro_f1_mean")]:
        sub = comp_df[
            (comp_df["task"] == task) & (comp_df["model_key"].isin(BASELINE_MODELS))
        ].sort_values(sort_col, ascending=False)
        top3 = sub["model_key"].tolist()[:3]
        pairs = [(top3[0], top3[1]), (top3[0], top3[2]), (top3[1], top3[2])]
        if "twdtw" not in top3:
            pairs.append((top3[0], "twdtw"))

        for ma, mb in pairs:
            da = oof_cache[(ma, task)]
            db = oof_cache[(mb, task)]
            assert (da["sample_id"].to_numpy() == db["sample_id"].to_numpy()).all()
            ca = da["y_pred"].to_numpy() == da["y_true"].to_numpy()
            cb = db["y_pred"].to_numpy() == db["y_true"].to_numpy()

            n11 = int((ca & cb).sum())
            b = int((ca & ~cb).sum())  # A right, B wrong
            c = int((~ca & cb).sum())  # A wrong, B right
            n00 = int((~ca & ~cb).sum())

            denom = b + c
            if denom > 0:
                stat = float((abs(b - c) - 1.0) ** 2 / denom) if abs(b - c) >= 1 else 0.0
                pval = float(chi2.sf(stat, df=1))
            else:
                stat = 0.0
                pval = 1.0

            records.append(
                {
                    "task": task,
                    "model_a": MODEL_DISPLAY[ma],
                    "model_b": MODEL_DISPLAY[mb],
                    "n_samples": len(ca),
                    "both_correct": n11,
                    "a_only_correct": b,
                    "b_only_correct": c,
                    "both_wrong": n00,
                    "mcnemar_chi2": stat,
                    "p_value": pval,
                    "significant_p05": bool(pval < 0.05),
                    "significant_p01": bool(pval < 0.01),
                }
            )
    return pd.DataFrame(records)


def plot_fig1_model_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Fig 1 (300 DPI): Binary vs Multi-class 5-fold mean ± SD across all models."""
    _configure_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

    # Panel A: Binary (PR-AUC, Sugarcane F1, ROC-AUC)
    ax_b = axes[0]
    b_df = comp_df[comp_df["task"] == "binary"].sort_values("pr_auc_mean", ascending=True)
    y_pos = np.arange(len(b_df))
    h = 0.27
    ax_b.barh(y_pos + h, b_df["pr_auc_mean"], height=h, xerr=b_df["pr_auc_std"], color="#1D4ED8", capsize=2, label="PR-AUC")
    ax_b.barh(y_pos, b_df["sugarcane_f1_mean"], height=h, xerr=b_df["sugarcane_f1_std"], color="#DC2626", capsize=2, label="Sugarcane F1")
    ax_b.barh(y_pos - h, b_df["roc_auc_mean"], height=h, xerr=b_df["roc_auc_std"], color="#059669", capsize=2, label="ROC-AUC")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(b_df["model_name"], fontsize=8.8)
    ax_b.set_xlim(0.0, 1.02)
    ax_b.set_xlabel("Score (5-fold Spatial CV Mean ± SD)")
    ax_b.set_title("A. Binary Sugarcane Detection Across All Models")
    ax_b.legend(loc="lower right", fontsize=8.8)
    for idx, val in enumerate(b_df["pr_auc_mean"]):
        ax_b.text(val + b_df["pr_auc_std"].iloc[idx] + 0.012, idx + h, f"{val:.3f}", va="center", fontsize=7.6, color="#1E3A8A")

    # Panel B: Multi-class (Macro-F1, OA, Sugarcane F1)
    ax_m = axes[1]
    m_df = comp_df[comp_df["task"] == "multiclass"].sort_values("macro_f1_mean", ascending=True)
    y_pos_m = np.arange(len(m_df))
    ax_m.barh(y_pos_m + h, m_df["macro_f1_mean"], height=h, xerr=m_df["macro_f1_std"], color="#7C3AED", capsize=2, label="Macro-F1")
    ax_m.barh(y_pos_m, m_df["oa_mean"], height=h, xerr=m_df["oa_std"], color="#0284C7", capsize=2, label="Overall Accuracy")
    ax_m.barh(y_pos_m - h, m_df["sugarcane_f1_mean"], height=h, xerr=m_df["sugarcane_f1_std"], color="#EA580C", capsize=2, label="Sugarcane F1 (18-class)")
    ax_m.set_yticks(y_pos_m)
    ax_m.set_yticklabels(m_df["model_name"], fontsize=8.8)
    ax_m.set_xlim(0.0, 0.72)
    ax_m.set_xlabel("Score (5-fold Spatial CV Mean ± SD)")
    ax_m.set_title("B. 18-Class Crop Classification Across All Models")
    ax_m.legend(loc="lower right", fontsize=8.8)
    for idx, val in enumerate(m_df["macro_f1_mean"]):
        ax_m.text(val + m_df["macro_f1_std"].iloc[idx] + 0.008, idx + h, f"{val:.3f}", va="center", fontsize=7.6, color="#5B21B6")

    fig.suptitle(
        "Model Benchmark Comparison Under 5-Fold Spatial CV (N = 7,083 Polygons, 10 Districts)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_ablation_heatmap(out_path: Path) -> None:
    """Fig 2 (300 DPI): Model x 11 Feature Subsets ablation heatmap (Binary & Multi-class)."""
    _configure_pub_style()
    ab_df = pd.read_csv(METRICS_DIR / "feature_ablation_matrix.csv")

    subset_order = (
        ab_df[["subset_order", "subset_name"]]
        .drop_duplicates()
        .sort_values("subset_order")["subset_name"]
        .tolist()
    )
    model_order = ["lightgbm", "xgboost", "rbf_svm", "tempcnn", "resnet1d", "ltae", "twdtw"]
    model_labels = ["LightGBM", "XGBoost", "RBF-SVM", "TempCNN", "1D-ResNet", "L-TAE", "TWDTW"]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), sharey=True)
    panels = [
        (axes[0], "binary", "pr_auc", "A. Binary Sugarcane OOF PR-AUC", "YlGnBu", 0.25, 0.60),
        (axes[1], "multiclass", "macro_f1", "B. 18-Class Crop OOF Macro-F1", "YlOrRd", 0.16, 0.52),
    ]

    for ax, task, metric_col, title, cmap_name, vmin, vmax in panels:
        sub = ab_df[ab_df["task"] == task]
        piv = sub.pivot(index="subset_name", columns="model", values=metric_col).reindex(
            index=subset_order, columns=model_order
        )
        stat_piv = sub.pivot(index="subset_name", columns="model", values="status").reindex(
            index=subset_order, columns=model_order
        )

        vals = piv.to_numpy(dtype=np.float64)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#F3F4F6")
        im = ax.imshow(np.ma.masked_invalid(vals), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_xticks(range(len(model_order)))
        ax.set_xticklabels(model_labels, rotation=28, ha="right", fontsize=9.0)
        ax.set_yticks(range(len(subset_order)))
        ax.set_yticklabels(subset_order, fontsize=8.8)
        ax.set_title(title, pad=8)
        ax.grid(False)

        for r in range(vals.shape[0]):
            for c in range(vals.shape[1]):
                v = vals[r, c]
                st = stat_piv.iloc[r, c]
                if np.isfinite(v):
                    txt_color = "white" if v > (vmin + 0.62 * (vmax - vmin)) else "#111827"
                    ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_color)
                else:
                    lbl = "N/A" if st == "not_applicable" else "—"
                    ax.text(c, r, lbl, ha="center", va="center", fontsize=7.8, color="#6B7280")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(metric_col.upper(), fontsize=8.5)

    fig.suptitle(
        "Systematic Feature & Sensor Ablation Matrix (11 Subsets × 7 Models)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_confusion_matrices(
    comp_df: pd.DataFrame,
    oof_cache: dict[tuple[str, str], pd.DataFrame],
    classes: list[str],
    out_path: Path,
) -> None:
    """Fig 3 (300 DPI): Normalized 18-class confusion matrices (Best Model vs TWDTW)."""
    _configure_pub_style()
    mc_sorted = comp_df[
        (comp_df["task"] == "multiclass") & (comp_df["model_key"].isin(BASELINE_MODELS))
    ].sort_values("macro_f1_mean", ascending=False)
    best_key = mc_sorted.iloc[0]["model_key"]

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 7.2))
    for ax, mkey, prefix in [
        (axes[0], best_key, "A. Best Multi-Class Model"),
        (axes[1], "twdtw", "B. Baseline Elastic Matcher"),
    ]:
        oof_df = oof_cache[(mkey, "multiclass")]
        y_true = oof_df["y_true"].to_numpy(dtype=int)
        y_pred = oof_df["y_pred"].to_numpy(dtype=int)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        row_info = comp_df[(comp_df["task"] == "multiclass") & (comp_df["model_key"] == mkey)].iloc[0]
        im = ax.imshow(cm_pct, aspect="auto", cmap="Blues", vmin=0.0, vmax=85.0)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=7.5)
        ax.set_xlabel("Predicted Crop Class")
        ax.set_ylabel("True Crop Class")
        ax.grid(False)
        ax.set_title(
            f"{prefix}: {MODEL_DISPLAY[mkey]}\n"
            f"OA={row_info['oa_oof']:.3f} | Macro-F1={row_info['macro_f1_oof']:.3f} | "
            f"Kappa={row_info['kappa_oof']:.3f} | Sugarcane F1={row_info['sugarcane_f1_oof']:.3f}",
            fontsize=10.2,
            pad=8,
        )
        for i in range(len(classes)):
            val = cm_pct[i, i]
            ax.text(
                i,
                i,
                f"{val:.0f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color="white" if val > 42 else "#111827",
                fontweight="bold",
            )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row Recall (%)", fontsize=8.5)

    fig.suptitle(
        "Out-of-Fold 18-Class Normalized Confusion Matrices (All 5 Spatial Folds)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_shap_importance(out_path: Path) -> None:
    """Fig 4 (300 DPI): Modality share & top-20 SHAP feature importance (Prithvi vs S2 vs S1)."""
    _configure_pub_style()
    xgb_bin = pd.read_csv(METRICS_DIR / "shap_prithvi_xgboost_binary.csv")
    lgb_bin = pd.read_csv(METRICS_DIR / "shap_prithvi_lightgbm_binary.csv")
    xgb_mc = pd.read_csv(METRICS_DIR / "shap_prithvi_xgboost_multiclass.csv")
    lgb_mc = pd.read_csv(METRICS_DIR / "shap_prithvi_lightgbm_multiclass.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    # Panel A: Modality SHAP share (%) across models & tasks
    ax_a = axes[0]
    suites = [
        ("XGBoost\nBinary", xgb_bin),
        ("LightGBM\nBinary", lgb_bin),
        ("XGBoost\n18-Class", xgb_mc),
        ("LightGBM\n18-Class", lgb_mc),
    ]
    mod_order = ["Prithvi_PCA", "Sentinel2", "Sentinel1"]
    mod_colors = {"Prithvi_PCA": "#7C3AED", "Sentinel2": "#059669", "Sentinel1": "#2563EB"}
    mod_labels = {"Prithvi_PCA": "Prithvi-EO-2.0 PCA", "Sentinel2": "Sentinel-2 (NDVI/EVI/SAVI)", "Sentinel1": "Sentinel-1 (RVI/BR)"}

    x = np.arange(len(suites))
    bottoms = np.zeros(len(suites))
    for mod in mod_order:
        shares = []
        for _, sdf in suites:
            tot = sdf["mean_abs_shap"].sum()
            m_sum = sdf.loc[sdf["modality"] == mod, "mean_abs_shap"].sum()
            shares.append(100.0 * m_sum / tot if tot > 0 else 0.0)
        shares_arr = np.array(shares)
        bars = ax_a.bar(x, shares_arr, bottom=bottoms, width=0.55, color=mod_colors[mod], label=mod_labels[mod])
        for xi, btm, sh in zip(x, bottoms, shares_arr):
            if sh >= 6.0:
                ax_a.text(xi, btm + sh / 2.0, f"{sh:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        bottoms += shares_arr

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s[0] for s in suites], fontsize=9.2)
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Share of Total Mean |SHAP| (%)")
    ax_a.set_title("A. Multi-Modal Feature Attribution Share")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.5)

    # Panel B: Top 20 features in Binary XGBoost (Prithvi + S1 + S2)
    ax_b = axes[1]
    top20 = xgb_bin.sort_values("mean_abs_shap", ascending=False).head(20).iloc[::-1]
    colors = [mod_colors[m] for m in top20["modality"]]
    y_pos = np.arange(len(top20))
    ax_b.barh(y_pos, top20["mean_abs_shap"], color=colors, height=0.72)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(top20["feature"], fontsize=8.4)
    ax_b.set_xlabel("Mean |SHAP Value| (Binary Sugarcane Log-Odds)")
    ax_b.set_title("B. Top 20 Individual Features (Prithvi+S1+S2 XGBoost)")

    fig.suptitle(
        "TreeSHAP Multi-Modal Attribution: Prithvi-EO-2.0-600M vs. Sentinel-2 vs. Sentinel-1",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ts_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "gt_timeseries.parquet")
    classes = sorted(ts_df["crop_label"].unique().tolist())

    comp_df, oof_cache = build_master_comparison(classes)
    comp_path = METRICS_DIR / "master_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"Saved master comparison ({len(comp_df)} rows): {comp_path}", flush=True)

    mcnemar_df = run_mcnemar_tests(comp_df, oof_cache)
    mcn_path = METRICS_DIR / "mcnemar_tests.csv"
    mcnemar_df.to_csv(mcn_path, index=False)
    print(f"Saved McNemar's tests ({len(mcnemar_df)} pairs): {mcn_path}", flush=True)

    plot_fig1_model_comparison(comp_df, FIGURES_DIR / "fig1_model_comparison_bar.png")
    plot_fig2_ablation_heatmap(FIGURES_DIR / "fig2_feature_ablation_heatmap.png")
    plot_fig3_confusion_matrices(comp_df, oof_cache, classes, FIGURES_DIR / "fig3_confusion_matrices.png")
    plot_fig4_shap_importance(FIGURES_DIR / "fig4_shap_feature_importance.png")
    print("Saved 4 publication figures (300 DPI) in outputs/figures/", flush=True)

    for task in ("binary", "multiclass"):
        print(f"\n=== MASTER COMPARISON ({task.upper()}) ===")
        sub = comp_df[comp_df["task"] == task][
            ["model_name", "oa_fmt", "sugarcane_f1_fmt", "macro_f1_fmt", "kappa_fmt", "roc_auc_fmt", "pr_auc_fmt"]
        ]
        print(sub.to_string(index=False))

    print("\n=== MCNEMAR'S TESTS ===")
    print(
        mcnemar_df[["task", "model_a", "model_b", "a_only_correct", "b_only_correct", "mcnemar_chi2", "p_value", "significant_p05"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
