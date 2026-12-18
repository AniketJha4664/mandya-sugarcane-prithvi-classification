"""Build Dual-Season Ground Truth, Windowed S1/S2 Time Series, and Seasonal Prithvi-600M Embeddings.

Partitions master_gt_v2.gpkg into:
  - Kharif (Jul-Dec, t02..t13, Prithvi frames t=0,1,2 [DOY 182, 243, 304]) -> gt_kharif.gpkg, ts_kharif.parquet, prithvi_emb_kharif.parquet
  - Summer (Jan-May, t14..t23, Prithvi frames t=3,4,5 [DOY 1, 61, 121])   -> gt_summer.gpkg, ts_summer.parquet, prithvi_emb_summer.parquet
"""

from __future__ import annotations

import gc
import importlib
import sys
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from terratorch.registry import BACKBONE_REGISTRY

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

prithvi_mod = importlib.import_module("03_extract_prithvi_embeddings")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

GT_V2_PATH = PROCESSED_DIR / "master_gt_v2.gpkg"
TS_V2_PATH = PROCESSED_DIR / "gt_timeseries_v2.parquet"
CHIPS_V2_PATH = PROCESSED_DIR / "prithvi_chips_v2.npz"

RANDOM_STATE = 42
MIN_SEASON_SAMPLES = 30
DROP_AMBIGUOUS = {"Others", "Mixed"}

KHARIF_SEASONS = {"Kharif_2025", "Annual_Hobli"}
SUMMER_SEASONS = {"Summer_2025", "Summer_2026", "Rabi_2025", "Annual_Hobli"}
PERENNIAL_CROPS = {"Coconut", "Arecanut", "Sugarcane"}

KHARIF_STEPS = list(range(2, 14))   # t02..t13 (12 steps, Jul-Dec)
SUMMER_STEPS = list(range(14, 24))  # t14..t23 (10 steps, Jan-May)
KHARIF_FRAMES = [0, 1, 2]           # DOY 182, 243, 304
SUMMER_FRAMES = [3, 4, 5]           # DOY 1, 61, 121
ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]


def _split_season_80_20(gdf: gpd.GeoDataFrame, season_tag: str) -> gpd.GeoDataFrame:
    out = gdf.sort_values("sample_id").reset_index(drop=True).copy()
    n = len(out)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(sss.split(np.zeros(n), out["crop_label"].to_numpy()))

    split_arr = np.full(n, f"{season_tag}_train_80", dtype=object)
    split_arr[te_idx] = f"{season_tag}_test_20"
    out["season_split"] = split_arr

    folds = np.full(n, -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=5)
    y_tr = out.loc[tr_idx, "crop_label"].to_numpy()
    grp_tr = out.loc[tr_idx, "spatial_block"].to_numpy()
    for f, (_, va_pos) in enumerate(sgkf.split(np.zeros(len(tr_idx)), y_tr, grp_tr)):
        folds[tr_idx[va_pos]] = f
    out["season_fold_id"] = folds
    return out


def _build_windowed_ts(
    sub_gt: gpd.GeoDataFrame,
    ts_v2: pd.DataFrame,
    chips_npz: Any,
    steps: list[int],
    frames: list[int],
) -> pd.DataFrame:
    ids = sub_gt["sample_id"].to_numpy(dtype=np.int64)
    ts_idx = ts_v2.set_index("sample_id").loc[ids]

    out = pd.DataFrame({"sample_id": ids})
    for idx_name in ALL_INDICES:
        cols = [f"{idx_name}_t{t:02d}" for t in steps]
        arr = ts_idx[cols].to_numpy(dtype=np.float32)
        for j, c in enumerate(cols):
            out[c] = arr[:, j]
        # Seasonal phenology summary stats
        out[f"{idx_name}_seas_mean"] = arr.mean(axis=1)
        out[f"{idx_name}_seas_std"] = arr.std(axis=1)
        out[f"{idx_name}_seas_min"] = arr.min(axis=1)
        out[f"{idx_name}_seas_max"] = arr.max(axis=1)
        out[f"{idx_name}_seas_amp"] = arr.max(axis=1) - arr.min(axis=1)
        out[f"{idx_name}_seas_auc"] = np.trapezoid(arr, axis=1)
        out[f"{idx_name}_seas_peak_t"] = np.argmax(arr, axis=1).astype(np.float32) / max(1, len(steps) - 1)

    # Seasonal SWIR NDMI & NBR from 3x3 center of the exact 3 seasonal chip frames
    id_to_row = {int(s): i for i, s in enumerate(chips_npz["sample_id"])}
    rows_c = [id_to_row[int(s)] for s in ids]
    ch = chips_npz["chips"][rows_c][:, :, frames, 14:18, 14:18].mean(axis=(3, 4)).astype(np.float32)
    b8a, b11, b12 = ch[:, 3, :], ch[:, 4, :], ch[:, 5, :]
    ndmi = (b8a - b11) / np.where(np.abs(b8a + b11) > 1e-6, b8a + b11, 1.0)
    nbr = (b8a - b12) / np.where(np.abs(b8a + b12) > 1e-6, b8a + b12, 1.0)
    for fi, f_orig in enumerate(frames):
        out[f"NDMI_f{f_orig}"] = ndmi[:, fi]
        out[f"NBR_f{f_orig}"] = nbr[:, fi]
    for nm, a in [("NDMI", ndmi), ("NBR", nbr)]:
        out[f"{nm}_seas_mean"] = a.mean(axis=1)
        out[f"{nm}_seas_std"] = a.std(axis=1)
        out[f"{nm}_seas_amp"] = a.max(axis=1) - a.min(axis=1)

    assert np.isfinite(out.drop(columns=["sample_id"]).to_numpy()).all(), "NaNs found in seasonal TS!"
    return out


def _extract_3frame_prithvi_embeddings(
    sub_gt: gpd.GeoDataFrame,
    chips_npz: Any,
    frames: list[int],
    out_parquet: Path,
    model: torch.nn.Module,
    device: torch.device,
) -> pd.DataFrame:
    ids = sub_gt["sample_id"].to_numpy(dtype=np.int64)
    id_to_row = {int(s): i for i, s in enumerate(chips_npz["sample_id"])}
    rows_c = [id_to_row[int(s)] for s in ids]

    chips_sub = chips_npz["chips"][rows_c][:, :, frames, :, :]
    t_coords = chips_npz["temporal_coords"][rows_c][:, frames, :]
    l_coords = chips_npz["location_coords"][rows_c]

    n = len(ids)
    emb_dim = 1280
    embs = np.empty((n, emb_dim), dtype=np.float32)
    mean_t = torch.tensor(prithvi_mod.HLS_MEAN, device=device, dtype=torch.float32).view(1, 6, 1, 1, 1)
    std_t = torch.tensor(prithvi_mod.HLS_STD, device=device, dtype=torch.float32).view(1, 6, 1, 1, 1)

    bs = 32 if device.type == "cuda" else 8
    pos = 0
    while pos < n:
        cur_bs = min(bs, n - pos)
        try:
            x = prithvi_mod.preprocess_batch(chips_sub[pos : pos + cur_bs], mean_t, std_t, device)
            tc = torch.from_numpy(t_coords[pos : pos + cur_bs]).to(device=device, dtype=torch.float32)
            lc = torch.from_numpy(l_coords[pos : pos + cur_bs]).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = model(x, temporal_coords=tc, location_coords=lc)
                else:
                    feats = model(x, temporal_coords=tc, location_coords=lc)
            patch_tokens = feats[-1][:, 1:, :].float()
            tokens_5d = patch_tokens.reshape(cur_bs, len(frames), 3, 3, emb_dim)
            pooled = 0.5 * tokens_5d[:, :, 1, 1, :].mean(dim=1) + 0.5 * tokens_5d.mean(dim=(1, 2, 3))
            embs[pos : pos + cur_bs] = pooled.cpu().numpy().astype(np.float32)
            pos += cur_bs
        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            bs = max(1, bs // 2)

    assert np.isfinite(embs).all(), f"NaNs detected in {out_parquet.name}"
    df = pd.DataFrame(embs, columns=[f"prithvi_{i:04d}" for i in range(emb_dim)])
    df.insert(0, "sample_id", ids)
    df.to_parquet(out_parquet, index=False)
    return df


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    gt = gpd.read_file(GT_V2_PATH, layer="ground_truth")
    ts_v2 = pd.read_parquet(TS_V2_PATH)
    chips_npz = np.load(CHIPS_V2_PATH)

    # 1. Partition Kharif & Summer cleanly with Perennial Symmetry (Coconut, Arecanut, Sugarcane in BOTH)
    kh_raw = gt[(gt["season"].isin(KHARIF_SEASONS) | gt["crop_label"].isin(PERENNIAL_CROPS)) & (~gt["crop_label"].isin(DROP_AMBIGUOUS))].drop_duplicates(subset=["sample_id"]).copy()
    kh_vc = kh_raw["crop_label"].value_counts()
    kh_keep = set(kh_vc[kh_vc >= MIN_SEASON_SAMPLES].index)
    kh_gt = _split_season_80_20(kh_raw[kh_raw["crop_label"].isin(kh_keep)], "kharif")

    su_raw = gt[(gt["season"].isin(SUMMER_SEASONS) | gt["crop_label"].isin(PERENNIAL_CROPS)) & (~gt["crop_label"].isin(DROP_AMBIGUOUS))].drop_duplicates(subset=["sample_id"]).copy()
    su_vc = su_raw["crop_label"].value_counts()
    su_keep = set(su_vc[su_vc >= MIN_SEASON_SAMPLES].index)
    su_gt = _split_season_80_20(su_raw[su_raw["crop_label"].isin(su_keep)], "summer")

    # 2. Crop Season Role Attribution Tag
    all_crops = sorted(kh_keep | su_keep)
    role_map: dict[str, str] = {}
    sum_rows = []
    for c in all_crops:
        nk = int((kh_gt["crop_label"] == c).sum())
        ns = int((su_gt["crop_label"] == c).sum())
        if nk > 0 and ns > 0:
            role = "Dual-Season / Perennial"
        elif nk > 0:
            role = "Kharif-Only"
        else:
            role = "Summer-Only"
        role_map[c] = role
        sum_rows.append({
            "crop_label": c,
            "crop_season_role": role,
            "kharif_total": nk,
            "kharif_train_80": int(((kh_gt["crop_label"] == c) & (kh_gt["season_split"] == "kharif_train_80")).sum()),
            "kharif_test_20": int(((kh_gt["crop_label"] == c) & (kh_gt["season_split"] == "kharif_test_20")).sum()),
            "summer_total": ns,
            "summer_train_80": int(((su_gt["crop_label"] == c) & (su_gt["season_split"] == "summer_train_80")).sum()),
            "summer_test_20": int(((su_gt["crop_label"] == c) & (su_gt["season_split"] == "summer_test_20")).sum()),
        })

    kh_gt["crop_season_role"] = kh_gt["crop_label"].map(role_map)
    su_gt["crop_season_role"] = su_gt["crop_label"].map(role_map)
    kh_gt.to_file(PROCESSED_DIR / "gt_kharif.gpkg", layer="ground_truth", driver="GPKG")
    su_gt.to_file(PROCESSED_DIR / "gt_summer.gpkg", layer="ground_truth", driver="GPKG")
    pd.DataFrame(sum_rows).to_csv(METRICS_DIR / "seasonal_gt_summary.csv", index=False)
    print(f"Kharif GT: {len(kh_gt)} polys ({len(kh_keep)} classes) | Summer GT: {len(su_gt)} polys ({len(su_keep)} classes)", flush=True)

    # 3. Windowed seasonal S1+S2+SWIR time series
    ts_kh = _build_windowed_ts(kh_gt, ts_v2, chips_npz, KHARIF_STEPS, KHARIF_FRAMES)
    ts_su = _build_windowed_ts(su_gt, ts_v2, chips_npz, SUMMER_STEPS, SUMMER_FRAMES)
    ts_kh.to_parquet(PROCESSED_DIR / "ts_kharif.parquet", index=False)
    ts_su.to_parquet(PROCESSED_DIR / "ts_summer.parquet", index=False)
    print(f"Saved ts_kharif.parquet ({ts_kh.shape}) & ts_summer.parquet ({ts_su.shape})", flush=True)

    # 4. Seasonal 3-frame Prithvi-EO-2.0-600M-TL embeddings on CUDA FP16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Prithvi-EO-2.0-600M-TL (num_frames=3) on {device}...", flush=True)
    model = BACKBONE_REGISTRY.build(
        prithvi_mod.BACKBONE_NAME,
        pretrained=True,
        num_frames=3,
        img_size=prithvi_mod.TARGET_IMG_SIZE,
        bands=prithvi_mod.PRITHVI_BANDS,
        out_indices=[-1],
    )
    model.eval()
    model = model.to(device=device, dtype=torch.float16) if device.type == "cuda" else model.to(device=device)

    emb_kh = _extract_3frame_prithvi_embeddings(kh_gt, chips_npz, KHARIF_FRAMES, PROCESSED_DIR / "prithvi_emb_kharif.parquet", model, device)
    emb_su = _extract_3frame_prithvi_embeddings(su_gt, chips_npz, SUMMER_FRAMES, PROCESSED_DIR / "prithvi_emb_summer.parquet", model, device)
    print(f"Saved prithvi_emb_kharif.parquet ({emb_kh.shape}) & prithvi_emb_summer.parquet ({emb_su.shape})", flush=True)

    # 5. Leakage-Free Season Attribution Classifier (ONLY season-relative phenology + Prithvi, NO calendar/DOY/weather, excluding perennials)
    kh_only_mask = (~kh_gt["crop_label"].isin(PERENNIAL_CROPS)).to_numpy()
    su_only_mask = (~su_gt["crop_label"].isin(PERENNIAL_CROPS)).to_numpy()
    seas_rel_cols = [c for c in ts_kh.columns if "_seas_" in c and not c.startswith(("NDMI_", "NBR_"))]
    feat_kh = ts_kh.loc[kh_only_mask, seas_rel_cols].to_numpy(dtype=np.float32)
    feat_su = ts_su.loc[su_only_mask, seas_rel_cols].to_numpy(dtype=np.float32)
    X_seas = np.vstack([feat_kh, feat_su])
    y_seas = np.concatenate([np.zeros(len(feat_kh), dtype=int), np.ones(len(feat_su), dtype=int)])
    is_tr = np.concatenate([
        (kh_gt.loc[kh_only_mask, "season_split"] == "kharif_train_80").to_numpy(),
        (su_gt.loc[su_only_mask, "season_split"] == "summer_train_80").to_numpy(),
    ])
    clf_s = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    clf_s.fit(X_seas[is_tr], y_seas[is_tr])
    p_te = clf_s.predict_proba(X_seas[~is_tr])[:, 1]
    pred_te = (p_te >= 0.5).astype(int)
    seas_df = pd.DataFrame([{
        "task": "Kharif vs. Summer Season Attribution",
        "n_train": int(is_tr.sum()),
        "n_test": int((~is_tr).sum()),
        "oa": round(float(accuracy_score(y_seas[~is_tr], pred_te)), 4),
        "macro_f1": round(float(f1_score(y_seas[~is_tr], pred_te, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_seas[~is_tr], p_te)), 4),
    }])
    seas_df.to_csv(METRICS_DIR / "season_attribution_metrics.csv", index=False)
    print("\nSeason Attribution Verification:")
    print(seas_df.to_string(index=False))
    print(f"\nCompleted seasonal GT + Prithvi extraction in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
