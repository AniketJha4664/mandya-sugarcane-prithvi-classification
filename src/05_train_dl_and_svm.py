"""Train and evaluate 7 DL + RBF-SVM models on 5-fold spatial CV (Binary & Multi-class).

Uses the exact 5 fold_id splits from data/processed/master_gt.gpkg aligned with
data/processed/gt_timeseries.parquet (24 x 15-day S1+S2 curves & phenology stats)
and data/processed/prithvi_embeddings.parquet (1280-dim Prithvi-EO-2.0-600M-TL
embeddings).

Models:
1. rbf_svm           : StandardScaler + RBF SVC (inner spatial CV tuned C/gamma)
2. tempcnn           : 1D-CNN (TempCNN for satellite time series)
3. resnet1d          : 1D-ResNet-18 temporal residual network
4. inceptiontime     : Multi-scale InceptionTime temporal ensemble
5. ltae              : Lightweight Temporal Attention Encoder with DOY positional encoding
6. bigru_attn        : 2-layer BiGRU + Multi-Head Temporal Self-Attention + pooling
7. multimodal_fusion : Multi-Modal Cross-Attention Fusion Net (S1 + S2 + Prithvi)

Deep learning training protocol (leakage-free):
- Channel-wise / feature-wise StandardScaler fitted strictly on each training split.
- Class-weighted Focal Loss (gamma=2.0), AdamW, CosineAnnealingLR.
- Early stopping strictly on disjoint inner spatial validation Macro-F1 (never test fold).
- 4-fold inner spatial CV ensemble per outer fold (or configurable --inner-folds).

Outputs:
- outputs/metrics/dl_svm_results.csv
- outputs/metrics/oof_<model>.parquet (combined binary + multiclass OOF predictions)
- outputs/metrics/oof_<model>_binary.parquet
- outputs/metrics/oof_<model>_multiclass.parquet
- outputs/models/<model>_<task>_fold{0..4}.pt / .joblib
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

MASTER_GT_PATH = PROCESSED_DIR / "master_gt.gpkg"
TIMESERIES_PATH = PROCESSED_DIR / "gt_timeseries.parquet"
EMBEDDINGS_PATH = PROCESSED_DIR / "prithvi_embeddings.parquet"

S1_INDICES = ["RVI", "BR"]
S2_INDICES = ["NDVI", "EVI", "SAVI"]
ALL_INDICES = S1_INDICES + S2_INDICES
N_STEPS = 24
STEP_DAYS = 15
START_DATE = date(2025, 6, 1)
END_DATE = date(2026, 6, 1)
N_FOLDS = 5
RANDOM_STATE = 42

ALL_MODELS = [
    "rbf_svm",
    "tempcnn",
    "resnet1d",
    "inceptiontime",
    "ltae",
    "bigru_attn",
    "multimodal_fusion",
]
ALL_TASKS = ["binary", "multiclass"]


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_elapsed_days() -> np.ndarray:
    """Return 24 window midpoint elapsed days matching 02_gee_extract_s1_s2.py."""
    days: list[float] = []
    for t in range(N_STEPS):
        w_start = START_DATE + timedelta(days=t * STEP_DAYS)
        w_end = (
            END_DATE
            if t == N_STEPS - 1
            else START_DATE + timedelta(days=(t + 1) * STEP_DAYS)
        )
        w_mid = w_start + (w_end - w_start) / 2
        days.append((w_mid - START_DATE).total_seconds() / 86400.0)
    return np.array(days, dtype=np.float32)


def load_aligned_datasets(
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Load and verify exact alignment across master_gt.gpkg, gt_timeseries, and prithvi_embeddings."""
    gt_gdf = gpd.read_file(processed_dir / "master_gt.gpkg", layer="ground_truth")
    gt_meta = (
        pd.DataFrame(gt_gdf.drop(columns=["geometry"]))
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    ts_df = (
        pd.read_parquet(processed_dir / "gt_timeseries.parquet")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    emb_df = (
        pd.read_parquet(processed_dir / "prithvi_embeddings.parquet")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    assert len(gt_meta) == len(ts_df) == len(emb_df), (
        f"Row mismatch: gt={len(gt_meta)}, ts={len(ts_df)}, emb={len(emb_df)}"
    )
    assert (gt_meta["sample_id"] == ts_df["sample_id"]).all()
    assert (gt_meta["sample_id"] == emb_df["sample_id"]).all()
    assert (gt_meta["fold_id"] == ts_df["fold_id"]).all()
    assert (gt_meta["fold_id"] == emb_df["fold_id"]).all()
    assert (gt_meta["crop_label"] == ts_df["crop_label"]).all()
    assert (gt_meta["is_sugarcane"] == ts_df["is_sugarcane"]).all()
    assert (gt_meta["is_sugarcane"] == emb_df["is_sugarcane"]).all()

    # Verify zero spatial_block leakage across fold_id from master_gt.gpkg
    block_folds = gt_meta.groupby("spatial_block")["fold_id"].nunique()
    leaked = block_folds[block_folds > 1]
    assert leaked.empty, f"Spatial block leakage detected: {leaked}"

    # 24-step sequence tensor (N, 24, 5) ordered [RVI, BR, NDVI, EVI, SAVI]
    seq_channels = [
        ts_df[[f"{idx_name}_t{t:02d}" for t in range(N_STEPS)]].to_numpy(dtype=np.float32)
        for idx_name in ALL_INDICES
    ]
    X_seq = np.stack(seq_channels, axis=-1)

    # Full S1+S2 tabular features (24*5 curve steps + 7*5 phenology stats = 155) for RBF-SVM
    index_prefixes = ("RVI_", "BR_", "NDVI_", "EVI_", "SAVI_")
    svm_cols = [
        c
        for c in ts_df.columns
        if c.startswith(index_prefixes) and not c.endswith("_valid_steps")
    ]
    X_svm = ts_df[svm_cols].to_numpy(dtype=np.float32)

    emb_cols = sorted([c for c in emb_df.columns if c.startswith("prithvi_")])
    X_emb = emb_df[emb_cols].to_numpy(dtype=np.float32)

    assert np.isfinite(X_seq).all() and np.isfinite(X_svm).all() and np.isfinite(X_emb).all()

    le = LabelEncoder()
    y_mc = le.fit_transform(gt_meta["crop_label"].to_numpy())
    y_bin = gt_meta["is_sugarcane"].to_numpy(dtype=np.int64)
    folds = gt_meta["fold_id"].to_numpy(dtype=np.int64)
    groups = gt_meta["spatial_block"].to_numpy()
    is_mandya = (gt_meta["district"] == "Mandya").to_numpy()

    return {
        "meta": gt_meta,
        "X_seq": X_seq,
        "X_svm": X_svm,
        "svm_cols": svm_cols,
        "X_emb": X_emb,
        "y_bin": y_bin,
        "y_mc": y_mc,
        "label_encoder": le,
        "folds": folds,
        "groups": groups,
        "is_mandya": is_mandya,
        "elapsed_days": build_elapsed_days(),
    }


# ---------------------------------------------------------------------------
# Loss & Metrics
# ---------------------------------------------------------------------------


class FocalLoss(nn.Module):
    """Class-weighted Focal Loss over raw logits (works for binary 2-class & 18-class)."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
        loss = -focal_weight * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


def compute_class_weights(y: np.ndarray, n_classes: int, power: float) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights normalized to mean 1.0."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (len(y) / (n_classes * counts)) ** power
    raw /= raw.mean()
    return torch.tensor(raw, dtype=torch.float32)


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    mandya_mask: np.ndarray,
    preds_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary sugarcane metrics matching 04_train_prithvi_gbdt.py schema."""
    preds = preds_override if preds_override is not None else (probs >= 0.5).astype(int)
    probs_c = np.clip(probs, 1e-15, 1.0 - 1e-15)
    metrics: dict[str, float] = {
        "f1_sugarcane": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "log_loss": float(log_loss(y_true, probs_c, labels=[0, 1])),
    }
    if mandya_mask.sum() > 0 and len(np.unique(y_true[mandya_mask])) == 2:
        my, mp = y_true[mandya_mask], probs[mandya_mask]
        mpred = preds[mandya_mask]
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
    preds_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute 18-class metrics matching 04_train_prithvi_gbdt.py schema."""
    n_classes = probs.shape[1]
    preds = preds_override if preds_override is not None else np.argmax(probs, axis=1)
    probs_c = np.clip(probs, 1e-15, 1.0)
    probs_c /= probs_c.sum(axis=1, keepdims=True)

    per_class_f1 = f1_score(
        y_true, preds, average=None, labels=list(range(n_classes)), zero_division=0
    )
    metrics: dict[str, float] = {
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_true, preds)),
        "log_loss": float(log_loss(y_true, probs_c, labels=list(range(n_classes)))),
        "roc_auc_ovr_macro": float(
            roc_auc_score(y_true, probs_c, multi_class="ovr", average="macro")
        ),
        "sugarcane_f1": float(per_class_f1[sugarcane_idx]),
    }
    if mandya_mask.sum() > 0:
        my, mpred = y_true[mandya_mask], preds[mandya_mask]
        present = sorted(np.unique(my).tolist())
        metrics["mandya_macro_f1"] = float(
            f1_score(my, mpred, labels=present, average="macro", zero_division=0)
        )
        metrics["mandya_accuracy"] = float(accuracy_score(my, mpred))
    else:
        metrics["mandya_macro_f1"] = np.nan
        metrics["mandya_accuracy"] = np.nan
    return metrics


# ---------------------------------------------------------------------------
# Neural Network Architectures
# ---------------------------------------------------------------------------


class DOYPositionalEncoding(nn.Module):
    """Sinusoidal Day-of-Year / elapsed-day positional encoder (L-TAE style)."""

    def __init__(self, d_model: int, elapsed_days: np.ndarray, T_period: float = 1000.0) -> None:
        super().__init__()
        days = torch.tensor(elapsed_days, dtype=torch.float32).unsqueeze(1)  # (T, 1)
        div_idx = torch.arange(0, d_model, 2, dtype=torch.float32)
        denom = torch.pow(T_period, div_idx / d_model)
        pe = torch.zeros(len(elapsed_days), d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(days / denom)
        pe[:, 1::2] = torch.cos(days / denom[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, T, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TempCNN1D(nn.Module):
    """1D-CNN (TempCNN, Pelletier et al. 2019) for 24-step satellite time series."""

    def __init__(self, in_channels: int = 5, n_classes: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Preserve coarse seasonal phase via 4-bin pyramid avg pool + global max pool
        self.pyr_pool = nn.AdaptiveAvgPool1d(4)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(128 * 5, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        h = self.conv_blocks(x.transpose(1, 2))
        feat = torch.cat([self.pyr_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(feat)


class ResBlock1D(nn.Module):
    """Standard 1D Residual BasicBlock for ResNet-18 temporal backbone."""

    def __init__(
        self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.10
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.downsample = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = self.drop(self.act(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ResNet1D18(nn.Module):
    """1D-ResNet-18 temporal residual architecture for 24-step crop phenology."""

    def __init__(self, in_channels: int = 5, n_classes: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_stage(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_stage(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_stage(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_stage(256, 512, blocks=2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(1024, n_classes),
        )

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResBlock1D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(ResBlock1D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        feat = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(feat)


class InceptionModule1D(nn.Module):
    """Multi-scale 1D Inception block (Fawaz et al. 2020 adapted to T=24)."""

    def __init__(
        self,
        in_ch: int,
        nb_filters: int = 32,
        kernel_sizes: tuple[int, ...] = (3, 7, 11),
    ) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False)
            if in_ch > 1
            else nn.Identity()
        )
        conv_in = nb_filters if in_ch > 1 else in_ch
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(conv_in, nb_filters, kernel_size=k, padding=k // 2, bias=False)
                for k in kernel_sizes
            ]
        )
        self.max_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False)
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        outs = [branch(z) for branch in self.branches]
        outs.append(self.pool_conv(self.max_pool(x)))
        return self.act(self.bn(torch.cat(outs, dim=1)))


class InceptionTimeNet(nn.Module):
    """6-module InceptionTime backbone with residual shortcuts every 3 modules."""

    def __init__(self, in_channels: int = 5, n_classes: int = 2, nb_filters: int = 32) -> None:
        super().__init__()
        mid_ch = nb_filters * 4  # 3 conv branches + 1 maxpool branch = 128
        self.blocks = nn.ModuleList(
            [
                InceptionModule1D(in_channels if i == 0 else mid_ch, nb_filters=nb_filters)
                for i in range(6)
            ]
        )
        self.shortcut1 = nn.Sequential(
            nn.Conv1d(in_channels, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_ch),
        )
        self.shortcut2 = nn.Sequential(
            nn.Conv1d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_ch),
        )
        self.relu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(mid_ch * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_in = x.transpose(1, 2)
        h = self.blocks[0](h_in)
        h = self.blocks[1](h)
        h = self.relu(self.blocks[2](h) + self.shortcut1(h_in))
        res2 = h
        h = self.blocks[3](h)
        h = self.blocks[4](h)
        h = self.relu(self.blocks[5](h) + self.shortcut2(res2))
        feat = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(feat)


class LTAENet(nn.Module):
    """Lightweight Temporal Attention Encoder with DOY positional encoding (Garnot et al. 2020)."""

    def __init__(
        self,
        in_channels: int = 5,
        n_classes: int = 2,
        elapsed_days: np.ndarray | None = None,
        d_model: int = 128,
        n_head: int = 8,
        d_k: int = 16,
    ) -> None:
        super().__init__()
        assert elapsed_days is not None
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_model // n_head

        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
        )
        self.pos_enc = DOYPositionalEncoding(d_model, elapsed_days)

        # Learned master query per attention head (no quadratic TxT matrix)
        self.master_query = nn.Parameter(torch.randn(n_head, 1, d_k) * (1.0 / math.sqrt(d_k)))
        self.fc_k = nn.Linear(d_model, n_head * d_k)
        self.attn_drop = nn.Dropout(0.15)
        self.out_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_steps, _ = x.shape
        h = self.pos_enc(self.in_proj(x))  # (B, T, d_model)

        # Keys: (B, n_head, T, d_k)
        k = self.fc_k(h).view(bsz, t_steps, self.n_head, self.d_k).permute(0, 2, 1, 3)
        # Channel-grouped values: (B, n_head, T, d_v)
        v = h.view(bsz, t_steps, self.n_head, self.d_v).permute(0, 2, 1, 3)
        # Master query: (1, n_head, 1, d_k)
        q = self.master_query.unsqueeze(0)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, n_head, 1, T)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        pooled = torch.matmul(attn, v).squeeze(2).reshape(bsz, self.d_model)
        pooled = self.out_norm(pooled)
        return self.mlp(pooled)


class BiGRUAttentionNet(nn.Module):
    """2-layer Bidirectional GRU + Multi-Head Temporal Self-Attention + Attention Pooling."""

    def __init__(
        self,
        in_channels: int = 5,
        n_classes: int = 2,
        elapsed_days: np.ndarray | None = None,
        hidden_size: int = 128,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        d_gru = hidden_size * 2
        self.stem = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.pos_enc = DOYPositionalEncoding(64, elapsed_days) if elapsed_days is not None else nn.Identity()
        self.gru = nn.GRU(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.norm1 = nn.LayerNorm(d_gru)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_gru, num_heads=n_heads, dropout=0.20, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_gru)
        self.ffn = nn.Sequential(
            nn.Linear(d_gru, d_gru),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(d_gru, d_gru),
        )
        self.norm3 = nn.LayerNorm(d_gru)
        self.pool_gate = nn.Sequential(
            nn.Linear(d_gru, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_gru * 2),
            nn.Dropout(0.30),
            nn.Linear(d_gru * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.stem(x))
        h, _ = self.gru(h)
        h = self.norm1(h)
        attn_out, _ = self.self_attn(h, h, h)
        h = self.norm2(h + attn_out)
        h = self.norm3(h + self.ffn(h))

        w = F.softmax(self.pool_gate(h), dim=1)
        attn_pool = (w * h).sum(dim=1)
        mean_pool = h.mean(dim=1)
        return self.head(torch.cat([attn_pool, mean_pool], dim=1))


class AttentionPool(nn.Module):
    """Learned additive attention pooling over temporal sequence (B, T, D) -> (B, D)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.gate(x), dim=1)
        return (w * x).sum(dim=1)


class MultiModalCrossAttentionFusionNet(nn.Module):
    """S1 branch + S2 branch + Prithvi embedding branch with bidirectional cross-attention."""

    def __init__(
        self,
        s1_channels: int = 2,
        s2_channels: int = 3,
        prithvi_dim: int = 1280,
        n_classes: int = 2,
        elapsed_days: np.ndarray | None = None,
        d_model: int = 128,
        n_heads: int = 4,
        n_prithvi_tokens: int = 4,
    ) -> None:
        super().__init__()
        assert elapsed_days is not None
        self.d_model = d_model
        self.n_prithvi_tokens = n_prithvi_tokens

        # Branch 1: Sentinel-1 temporal encoder (RVI, BR)
        self.s1_conv = nn.Sequential(
            nn.Conv1d(s1_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.s1_gru = nn.GRU(64, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.s1_norm = nn.LayerNorm(d_model)

        # Branch 2: Sentinel-2 temporal encoder (NDVI, EVI, SAVI)
        self.s2_conv = nn.Sequential(
            nn.Conv1d(s2_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.s2_gru = nn.GRU(64, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.s2_norm = nn.LayerNorm(d_model)

        self.pos_enc = DOYPositionalEncoding(d_model, elapsed_days)

        # Branch 3: Prithvi-EO-2.0-600M-TL embedding tokenizer (1280 -> K=4 latent semantic tokens)
        self.prithvi_proj = nn.Sequential(
            nn.Linear(prithvi_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, n_prithvi_tokens * d_model),
        )
        self.prithvi_token_pos = nn.Parameter(torch.randn(1, n_prithvi_tokens, d_model) * 0.02)
        self.prithvi_norm = nn.LayerNorm(d_model)

        # S1 <-> S2 cross-attention
        self.s2_x_s1 = nn.MultiheadAttention(d_model, n_heads, dropout=0.20, batch_first=True)
        self.s1_x_s2 = nn.MultiheadAttention(d_model, n_heads, dropout=0.20, batch_first=True)
        self.ts_fuse_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Prithvi <-> Fused Temporal cross-attention
        self.p_x_ts = nn.MultiheadAttention(d_model, n_heads, dropout=0.20, batch_first=True)
        self.ts_x_p = nn.MultiheadAttention(d_model, n_heads, dropout=0.20, batch_first=True)
        self.norm_p_cross = nn.LayerNorm(d_model)
        self.norm_ts_cross = nn.LayerNorm(d_model)

        self.pool_s1 = AttentionPool(d_model)
        self.pool_s2 = AttentionPool(d_model)
        self.pool_ts = AttentionPool(d_model)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model * 5),
            nn.Dropout(0.30),
            nn.Linear(d_model * 5, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, n_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_emb: torch.Tensor) -> torch.Tensor:
        x_s1 = x_seq[:, :, :2]  # RVI, BR
        x_s2 = x_seq[:, :, 2:]  # NDVI, EVI, SAVI

        h_s1 = self.s1_conv(x_s1.transpose(1, 2)).transpose(1, 2)
        h_s1, _ = self.s1_gru(h_s1)
        h_s1 = self.pos_enc(self.s1_norm(h_s1))

        h_s2 = self.s2_conv(x_s2.transpose(1, 2)).transpose(1, 2)
        h_s2, _ = self.s2_gru(h_s2)
        h_s2 = self.pos_enc(self.s2_norm(h_s2))

        h_p = self.prithvi_proj(x_emb).view(-1, self.n_prithvi_tokens, self.d_model)
        h_p = self.prithvi_norm(h_p + self.prithvi_token_pos)

        s2_att, _ = self.s2_x_s1(h_s2, h_s1, h_s1)
        s1_att, _ = self.s1_x_s2(h_s1, h_s2, h_s2)
        h_s2_fused = h_s2 + s2_att
        h_s1_fused = h_s1 + s1_att
        h_ts = self.ts_fuse_proj(torch.cat([h_s1_fused, h_s2_fused], dim=-1))

        p_cross, _ = self.p_x_ts(h_p, h_ts, h_ts)
        p_cross = self.norm_p_cross(h_p + p_cross).mean(dim=1)

        ts_cross, _ = self.ts_x_p(h_ts, h_p, h_p)
        ts_cross = self.pool_ts(self.norm_ts_cross(h_ts + ts_cross))

        fused = torch.cat(
            [
                self.pool_s1(h_s1_fused),
                self.pool_s2(h_s2_fused),
                h_p.mean(dim=1),
                p_cross,
                ts_cross,
            ],
            dim=-1,
        )
        return self.classifier(fused)


def build_dl_model(
    model_name: str, n_classes: int, elapsed_days: np.ndarray, prithvi_dim: int
) -> nn.Module:
    """Instantiate one of the 6 PyTorch architectures by name."""
    if model_name == "tempcnn":
        return TempCNN1D(in_channels=5, n_classes=n_classes)
    if model_name == "resnet1d":
        return ResNet1D18(in_channels=5, n_classes=n_classes)
    if model_name == "inceptiontime":
        return InceptionTimeNet(in_channels=5, n_classes=n_classes)
    if model_name == "ltae":
        return LTAENet(in_channels=5, n_classes=n_classes, elapsed_days=elapsed_days)
    if model_name == "bigru_attn":
        return BiGRUAttentionNet(in_channels=5, n_classes=n_classes, elapsed_days=elapsed_days)
    if model_name == "multimodal_fusion":
        return MultiModalCrossAttentionFusionNet(
            s1_channels=2,
            s2_channels=3,
            prithvi_dim=prithvi_dim,
            n_classes=n_classes,
            elapsed_days=elapsed_days,
        )
    raise ValueError(f"Unknown DL model: {model_name}")


# ---------------------------------------------------------------------------
# Training / Evaluation Routines
# ---------------------------------------------------------------------------


def _standardize_seq_splits(
    X_tr: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Channel-wise StandardScaler fitted strictly on X_tr (N, T, C)."""
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    return tuple(((arr - mean) / std).astype(np.float32) for arr in (X_tr, *others))


def _standardize_2d_splits(
    X_tr: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Feature-wise StandardScaler fitted strictly on 2D X_tr."""
    scaler = StandardScaler()
    tr_scaled = scaler.fit_transform(X_tr).astype(np.float32)
    out = [tr_scaled] + [scaler.transform(arr).astype(np.float32) for arr in others]
    return tuple(out)


def _eval_svm_candidate(
    C_val: float,
    gamma_val: str | float,
    splits_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    task: str,
) -> tuple[float, float, str | float]:
    """Evaluate one (C, gamma) candidate on pre-scaled inner spatial CV splits."""
    scores: list[float] = []
    for X_in_tr, y_in_tr, X_in_va, y_in_va in splits_data:
        clf = SVC(
            C=C_val,
            gamma=gamma_val,
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        clf.fit(X_in_tr, y_in_tr)
        if task == "binary":
            dec = clf.decision_function(X_in_va)
            scores.append(float(average_precision_score(y_in_va, dec)))
        else:
            preds = clf.predict(X_in_va)
            scores.append(float(f1_score(y_in_va, preds, average="macro", zero_division=0)))
    return float(np.mean(scores)), C_val, gamma_val


def run_rbf_svm(
    data: dict[str, Any],
    task: str,
    le: LabelEncoder,
) -> tuple[list[dict[str, Any]], pd.DataFrame, np.ndarray, np.ndarray]:
    """Run 5-fold inner-tuned StandardScaler + RBF-SVM for binary or multiclass task."""
    X_all = data["X_svm"]
    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    groups = data["groups"]
    is_mandya = data["is_mandya"]
    meta = data["meta"]
    n_classes = 2 if task == "binary" else len(le.classes_)
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    c_grid = [1.0, 3.0, 10.0, 30.0]
    gamma_grid: list[str | float] = ["scale", 0.005, 0.01, 0.02]

    oof_probs = (
        np.zeros(len(y), dtype=np.float32)
        if task == "binary"
        else np.zeros((len(y), n_classes), dtype=np.float32)
    )
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_rows: list[dict[str, Any]] = []

    print(f"\n=== Training RBF_SVM | task={task} ===", flush=True)
    for f in range(N_FOLDS):
        t0 = time.perf_counter()
        tr_mask = folds != f
        va_mask = folds == f
        X_tr_raw, y_tr, g_tr = X_all[tr_mask], y[tr_mask], groups[tr_mask]
        X_va_raw, y_va = X_all[va_mask], y[va_mask]

        inner_cv = StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=RANDOM_STATE + f
        )
        inner_splits_scaled: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for in_tr, in_va in inner_cv.split(X_tr_raw, y_tr, groups=g_tr):
            sc_in = StandardScaler()
            X_in_tr = sc_in.fit_transform(X_tr_raw[in_tr]).astype(np.float32)
            X_in_va = sc_in.transform(X_tr_raw[in_va]).astype(np.float32)
            inner_splits_scaled.append((X_in_tr, y_tr[in_tr], X_in_va, y_tr[in_va]))

        candidates = [(c_v, g_v) for c_v in c_grid for g_v in gamma_grid]
        evals = Parallel(n_jobs=-1)(
            delayed(_eval_svm_candidate)(c_v, g_v, inner_splits_scaled, task)
            for c_v, g_v in candidates
        )
        best_score, best_c, best_gamma = max(evals, key=lambda item: item[0])

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_va = scaler.transform(X_va_raw).astype(np.float32)

        # Balanced margin SVC for hard predictions + Platt-calibrated wrapper for probabilities
        base_svc = SVC(
            C=best_c,
            gamma=best_gamma,
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        base_svc.fit(X_tr, y_tr)
        cal_svc = CalibratedClassifierCV(
            SVC(
                C=best_c,
                gamma=best_gamma,
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            cv=3,
            method="sigmoid",
            ensemble=False,
        )
        cal_svc.fit(X_tr, y_tr)
        val_probs = cal_svc.predict_proba(X_va).astype(np.float32)

        if task == "binary":
            p_pos = val_probs[:, 1]
            val_preds = base_svc.predict(X_va).astype(np.int64)
            oof_probs[va_mask] = p_pos
            oof_preds[va_mask] = val_preds
            f_metrics = compute_binary_metrics(
                y_va, p_pos, is_mandya[va_mask], preds_override=val_preds
            )
            primary_str = (
                f"F1={f_metrics['f1_sugarcane']:.4f} PR-AUC={f_metrics['pr_auc']:.4f} "
                f"ROC-AUC={f_metrics['roc_auc']:.4f} MandyaF1={f_metrics['mandya_f1']:.4f}"
            )
        else:
            val_preds = base_svc.predict(X_va).astype(np.int64)
            oof_probs[va_mask] = val_probs
            oof_preds[va_mask] = val_preds
            f_metrics = compute_multiclass_metrics(
                y_va, val_probs, is_mandya[va_mask], sugarcane_idx, preds_override=val_preds
            )
            primary_str = (
                f"MacroF1={f_metrics['macro_f1']:.4f} Acc={f_metrics['accuracy']:.4f} "
                f"SugarcaneF1={f_metrics['sugarcane_f1']:.4f}"
            )

        elapsed = time.perf_counter() - t0
        meta_params = {
            "C": best_c,
            "gamma": best_gamma,
            "inner_cv_score": round(best_score, 5),
        }
        print(
            f"  Fold {f} ({elapsed:.1f}s) | C={best_c}, gamma={best_gamma} | {primary_str}",
            flush=True,
        )

        model_path = MODELS_DIR / f"rbf_svm_{task}_fold{f}.joblib"
        joblib.dump(
            {
                "base_svc": base_svc,
                "cal_svc": cal_svc,
                "scaler": scaler,
                "feature_cols": data["svm_cols"],
                "best_params": meta_params,
            },
            model_path,
            compress=3,
        )

        fold_rows.append(
            {
                "model": "rbf_svm",
                "task": task,
                "split": f"fold_{f}",
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    oof_df, overall_row = _build_oof_and_summary(
        model_name="rbf_svm",
        task=task,
        meta=meta,
        folds=folds,
        y=y,
        oof_preds=oof_preds,
        oof_probs=oof_probs,
        is_mandya=is_mandya,
        le=le,
        sugarcane_idx=sugarcane_idx,
        fold_rows=fold_rows,
    )
    return fold_rows, oof_df, oof_preds, oof_probs


def _train_single_dl_split(
    model_name: str,
    task: str,
    n_classes: int,
    X_seq_tr: np.ndarray,
    X_emb_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_seq_va: np.ndarray,
    X_emb_va: np.ndarray | None,
    y_va: np.ndarray,
    X_seq_test: np.ndarray,
    X_emb_test: np.ndarray | None,
    elapsed_days: np.ndarray,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[np.ndarray, float, int, dict[str, torch.Tensor]]:
    """Train one DL model with AdamW, CosineAnnealingLR, FocalLoss, and Macro-F1 early stopping."""
    set_global_seed(seed)
    prithvi_dim = X_emb_tr.shape[1] if X_emb_tr is not None else 0
    model = build_dl_model(model_name, n_classes, elapsed_days, prithvi_dim).to(device)

    alpha_pow = 0.70 if task == "binary" else 0.55
    alpha_w = compute_class_weights(y_tr, n_classes, power=alpha_pow).to(device)
    criterion = FocalLoss(alpha=alpha_w, gamma=2.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    x_tr_t = torch.from_numpy(X_seq_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    x_va_t = torch.from_numpy(X_seq_va).to(device)
    x_te_t = torch.from_numpy(X_seq_test).to(device)
    emb_tr_t = torch.from_numpy(X_emb_tr).to(device) if X_emb_tr is not None else None
    emb_va_t = torch.from_numpy(X_emb_va).to(device) if X_emb_va is not None else None
    emb_te_t = torch.from_numpy(X_emb_test).to(device) if X_emb_test is not None else None

    n_tr = len(x_tr_t)
    best_macro_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    min_epochs = min(15, max(1, epochs // 4))

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2:
                # BatchNorm1d requires batch size >= 2 during training
                continue
            optimizer.zero_grad(set_to_none=True)
            if emb_tr_t is not None:
                logits = model(x_tr_t[idx], emb_tr_t[idx])
            else:
                logits = model(x_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.inference_mode():
            va_logits = (
                model(x_va_t, emb_va_t) if emb_va_t is not None else model(x_va_t)
            )
            va_preds = va_logits.argmax(dim=-1).cpu().numpy()
        val_macro_f1 = float(f1_score(y_va, va_preds, average="macro", zero_division=0))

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
    with torch.inference_mode():
        te_logits = model(x_te_t, emb_te_t) if emb_te_t is not None else model(x_te_t)
        te_probs = F.softmax(te_logits, dim=-1).cpu().numpy().astype(np.float32)

    return te_probs, best_macro_f1, best_epoch, best_state


def run_dl_model(
    model_name: str,
    data: dict[str, Any],
    task: str,
    le: LabelEncoder,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    inner_folds: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame, np.ndarray, np.ndarray]:
    """Run 5-fold spatial CV for a PyTorch model using inner spatial early-stopping splits."""
    X_seq = data["X_seq"]
    X_emb = data["X_emb"] if model_name == "multimodal_fusion" else None
    y = data["y_bin"] if task == "binary" else data["y_mc"]
    folds = data["folds"]
    is_mandya = data["is_mandya"]
    meta = data["meta"]
    elapsed_days = data["elapsed_days"]

    n_classes = 2 if task == "binary" else len(le.classes_)
    sugarcane_idx = 1 if task == "binary" else int(np.where(le.classes_ == "Sugarcane")[0][0])

    oof_probs = (
        np.zeros(len(y), dtype=np.float32)
        if task == "binary"
        else np.zeros((len(y), n_classes), dtype=np.float32)
    )
    oof_preds = np.zeros(len(y), dtype=np.int64)
    fold_rows: list[dict[str, Any]] = []

    print(
        f"\n=== Training {model_name.upper()} | task={task} | device={device} | inner_folds={inner_folds} ===",
        flush=True,
    )

    for f in range(N_FOLDS):
        t0 = time.perf_counter()
        tr_mask = folds != f
        te_mask = folds == f

        # Strictly disjoint inner spatial folds (from the 4 remaining fold_ids)
        avail_inner = [fid for fid in range(N_FOLDS) if fid != f][:inner_folds]
        member_probs: list[np.ndarray] = []
        member_f1s: list[float] = []
        member_epochs: list[int] = []
        saved_states: list[dict[str, torch.Tensor]] = []

        for m_idx, val_fid in enumerate(avail_inner):
            in_tr_mask = tr_mask & (folds != val_fid)
            in_va_mask = folds == val_fid

            X_seq_tr, X_seq_va, X_seq_te = _standardize_seq_splits(
                X_seq[in_tr_mask], X_seq[in_va_mask], X_seq[te_mask]
            )
            if X_emb is not None:
                X_emb_tr, X_emb_va, X_emb_te = _standardize_2d_splits(
                    X_emb[in_tr_mask], X_emb[in_va_mask], X_emb[te_mask]
                )
            else:
                X_emb_tr = X_emb_va = X_emb_te = None

            te_probs, best_vf1, best_ep, state = _train_single_dl_split(
                model_name=model_name,
                task=task,
                n_classes=n_classes,
                X_seq_tr=X_seq_tr,
                X_emb_tr=X_emb_tr,
                y_tr=y[in_tr_mask],
                X_seq_va=X_seq_va,
                X_emb_va=X_emb_va,
                y_va=y[in_va_mask],
                X_seq_test=X_seq_te,
                X_emb_test=X_emb_te,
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
            saved_states.append(state)

        ens_probs = np.mean(member_probs, axis=0).astype(np.float32)
        if task == "binary":
            p_pos = ens_probs[:, 1]
            val_preds = (p_pos >= 0.5).astype(np.int64)
            oof_probs[te_mask] = p_pos
            oof_preds[te_mask] = val_preds
            f_metrics = compute_binary_metrics(y[te_mask], p_pos, is_mandya[te_mask])
            primary_str = (
                f"F1={f_metrics['f1_sugarcane']:.4f} PR-AUC={f_metrics['pr_auc']:.4f} "
                f"ROC-AUC={f_metrics['roc_auc']:.4f} MandyaF1={f_metrics['mandya_f1']:.4f}"
            )
        else:
            val_preds = np.argmax(ens_probs, axis=1).astype(np.int64)
            oof_probs[te_mask] = ens_probs
            oof_preds[te_mask] = val_preds
            f_metrics = compute_multiclass_metrics(
                y[te_mask], ens_probs, is_mandya[te_mask], sugarcane_idx
            )
            primary_str = (
                f"MacroF1={f_metrics['macro_f1']:.4f} Acc={f_metrics['accuracy']:.4f} "
                f"SugarcaneF1={f_metrics['sugarcane_f1']:.4f}"
            )

        elapsed = time.perf_counter() - t0
        meta_params = {
            "inner_folds": len(avail_inner),
            "mean_best_epoch": round(float(np.mean(member_epochs)), 1),
            "mean_inner_val_macro_f1": round(float(np.mean(member_f1s)), 5),
            "lr": lr,
            "batch_size": batch_size,
        }
        print(
            f"  Fold {f} ({elapsed:.1f}s) | ep={meta_params['mean_best_epoch']} "
            f"val_mF1={meta_params['mean_inner_val_macro_f1']:.4f} | {primary_str}",
            flush=True,
        )

        ckpt_path = MODELS_DIR / f"{model_name}_{task}_fold{f}.pt"
        torch.save(
            {
                "model_name": model_name,
                "task": task,
                "n_classes": n_classes,
                "states": saved_states,
                "best_params": meta_params,
            },
            ckpt_path,
        )

        fold_rows.append(
            {
                "model": model_name,
                "task": task,
                "split": f"fold_{f}",
                "n_train": int(tr_mask.sum()),
                "n_val": int(te_mask.sum()),
                "best_params_json": json.dumps(meta_params),
                **f_metrics,
            }
        )

    oof_df, _ = _build_oof_and_summary(
        model_name=model_name,
        task=task,
        meta=meta,
        folds=folds,
        y=y,
        oof_preds=oof_preds,
        oof_probs=oof_probs,
        is_mandya=is_mandya,
        le=le,
        sugarcane_idx=sugarcane_idx,
        fold_rows=fold_rows,
    )
    return fold_rows, oof_df, oof_preds, oof_probs


def _build_oof_and_summary(
    model_name: str,
    task: str,
    meta: pd.DataFrame,
    folds: np.ndarray,
    y: np.ndarray,
    oof_preds: np.ndarray,
    oof_probs: np.ndarray,
    is_mandya: np.ndarray,
    le: LabelEncoder,
    sugarcane_idx: int,
    fold_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute OOF overall metrics, append summary rows, and save per-task OOF parquet."""
    if task == "binary":
        oof_metrics = compute_binary_metrics(
            y, oof_probs, is_mandya, preds_override=oof_preds
        )
        print(
            f"  ==> OOF {model_name.upper()} BINARY: "
            f"F1={oof_metrics['f1_sugarcane']:.4f} PR-AUC={oof_metrics['pr_auc']:.4f} "
            f"ROC-AUC={oof_metrics['roc_auc']:.4f} MandyaF1={oof_metrics['mandya_f1']:.4f}",
            flush=True,
        )
        oof_df = pd.DataFrame(
            {
                "sample_id": meta["sample_id"].to_numpy(dtype=np.int64),
                "fold_id": folds,
                "district": meta["district"].to_numpy(),
                "crop_label": meta["crop_label"].to_numpy(),
                "is_sugarcane": y,
                "y_true": y,
                "y_pred": oof_preds,
                "pred_prob": oof_probs,
            }
        )
    else:
        oof_metrics = compute_multiclass_metrics(
            y, oof_probs, is_mandya, sugarcane_idx, preds_override=oof_preds
        )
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
                        "sample_id": meta["sample_id"].to_numpy(dtype=np.int64),
                        "fold_id": folds,
                        "district": meta["district"].to_numpy(),
                        "crop_label": meta["crop_label"].to_numpy(),
                        "is_sugarcane": meta["is_sugarcane"].to_numpy(dtype=np.int64),
                        "y_true": y,
                        "y_pred": oof_preds,
                        "pred_label": le.inverse_transform(oof_preds),
                    }
                ),
                prob_df,
            ],
            axis=1,
        )

    oof_task_path = METRICS_DIR / f"oof_{model_name}_{task}.parquet"
    oof_df.to_parquet(oof_task_path, index=False)

    # Add cv_mean, cv_std, and oof_overall rows
    fold_df = pd.DataFrame(fold_rows)
    metric_cols = [
        c
        for c in fold_df.columns
        if c not in {"model", "task", "split", "n_train", "n_val", "best_params_json"}
    ]
    cv_mean_row: dict[str, Any] = {
        "model": model_name,
        "task": task,
        "split": "cv_mean",
        "n_train": int(fold_df["n_train"].mean()),
        "n_val": int(fold_df["n_val"].mean()),
        "best_params_json": "",
        **{c: float(fold_df[c].mean()) for c in metric_cols},
    }
    cv_std_row: dict[str, Any] = {
        "model": model_name,
        "task": task,
        "split": "cv_std",
        "n_train": 0,
        "n_val": 0,
        "best_params_json": "",
        **{c: float(fold_df[c].std(ddof=1)) for c in metric_cols},
    }
    oof_row: dict[str, Any] = {
        "model": model_name,
        "task": task,
        "split": "oof_overall",
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "best_params_json": "",
        **oof_metrics,
    }
    fold_rows.extend([cv_mean_row, cv_std_row, oof_row])
    return oof_df, oof_row


def save_combined_model_oof(
    model_name: str,
    bin_df: pd.DataFrame | None,
    mc_df: pd.DataFrame | None,
) -> Path | None:
    """Save combined binary + multiclass OOF predictions to outputs/metrics/oof_<model>.parquet."""
    if bin_df is None and mc_df is None:
        return None
    if bin_df is not None and mc_df is not None:
        mc_prob_cols = [c for c in mc_df.columns if c.startswith("prob_")]
        combined = pd.concat(
            [
                bin_df[["sample_id", "fold_id", "district", "crop_label", "is_sugarcane"]],
                pd.DataFrame(
                    {
                        "bin_y_true": bin_df["y_true"],
                        "bin_y_pred": bin_df["y_pred"],
                        "bin_pred_prob": bin_df["pred_prob"],
                        "mc_y_true": mc_df["y_true"],
                        "mc_y_pred": mc_df["y_pred"],
                        "mc_pred_label": mc_df["pred_label"],
                    }
                ),
                mc_df[mc_prob_cols],
            ],
            axis=1,
        )
    elif bin_df is not None:
        combined = bin_df.copy()
    else:
        assert mc_df is not None
        combined = mc_df.copy()

    out_path = METRICS_DIR / f"oof_{model_name}.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"  Saved combined OOF: {out_path}", flush=True)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 7 DL + RBF-SVM models on 5-fold spatial CV (Binary & Multi-class)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        help="Models to train (default: all 7).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=ALL_TASKS,
        help="Tasks to evaluate (default: binary multiclass).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Max epochs per fold (default: 80).")
    parser.add_argument("--patience", type=int, default=18, help="Early stopping patience on val Macro-F1.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size (default: 256).")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3).")
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=4,
        choices=[1, 2, 3, 4],
        help="Disjoint inner spatial val splits per outer fold (default: 4).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip model-task pairs that already have saved checkpoint JSON metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_metrics_dir = METRICS_DIR / "_ckpt_dl_svm"
    ckpt_metrics_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)", flush=True)

    data = load_aligned_datasets(PROCESSED_DIR)
    le: LabelEncoder = data["label_encoder"]
    print(
        f"Loaded aligned dataset: N={len(data['y_bin'])} | S1+S2 seq={data['X_seq'].shape} | "
        f"SVM feats={data['X_svm'].shape} | Prithvi emb={data['X_emb'].shape} | "
        f"Crops={len(le.classes_)} | Sugarcane={int(data['y_bin'].sum())}",
        flush=True,
    )

    for model_name in args.models:
        bin_oof_df: pd.DataFrame | None = None
        mc_oof_df: pd.DataFrame | None = None

        for task in args.tasks:
            ckpt_json = ckpt_metrics_dir / f"{model_name}_{task}.json"
            task_oof_path = METRICS_DIR / f"oof_{model_name}_{task}.parquet"
            if args.skip_existing and ckpt_json.exists() and task_oof_path.exists():
                print(f"\n[Skip] Loaded cached {model_name} | {task}", flush=True)
                loaded_df = pd.read_parquet(task_oof_path)
                if task == "binary":
                    bin_oof_df = loaded_df
                else:
                    mc_oof_df = loaded_df
                continue

            if model_name == "rbf_svm":
                rows, task_oof_df, _, _ = run_rbf_svm(data, task, le)
            else:
                rows, task_oof_df, _, _ = run_dl_model(
                    model_name=model_name,
                    data=data,
                    task=task,
                    le=le,
                    device=device,
                    epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    inner_folds=args.inner_folds,
                )

            with ckpt_json.open("w", encoding="utf-8") as fp:
                json.dump(rows, fp, indent=2)

            if task == "binary":
                bin_oof_df = task_oof_df
            else:
                mc_oof_df = task_oof_df

        save_combined_model_oof(model_name, bin_oof_df, mc_oof_df)

    # Aggregate all available model results cleanly into outputs/metrics/dl_svm_results.csv
    all_rows: list[dict[str, Any]] = []
    for model_name in ALL_MODELS:
        for task in ALL_TASKS:
            ckpt_json = ckpt_metrics_dir / f"{model_name}_{task}.json"
            if ckpt_json.exists():
                with ckpt_json.open("r", encoding="utf-8") as fp:
                    all_rows.extend(json.load(fp))

    results_df = pd.DataFrame(all_rows)
    results_path = METRICS_DIR / "dl_svm_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved aggregated fold & OOF metrics: {results_path}", flush=True)

    oof_summary = results_df[results_df["split"] == "oof_overall"]
    for task in args.tasks:
        sub = oof_summary[oof_summary["task"] == task]
        if sub.empty:
            continue
        print(f"\n=== OOF SUMMARY ({task.upper()}) ===")
        cols = (
            [
                "model",
                "f1_sugarcane",
                "pr_auc",
                "roc_auc",
                "precision",
                "recall",
                "mcc",
                "mandya_f1",
                "mandya_roc_auc",
            ]
            if task == "binary"
            else [
                "model",
                "macro_f1",
                "weighted_f1",
                "accuracy",
                "balanced_accuracy",
                "cohen_kappa",
                "roc_auc_ovr_macro",
                "sugarcane_f1",
                "mandya_macro_f1",
            ]
        )
        print(sub[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
