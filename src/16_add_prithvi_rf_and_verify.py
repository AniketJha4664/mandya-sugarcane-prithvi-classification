"""Add Prithvi-EO-2.0-600M + Random Forest to Dual-Season v3.1 & Verify All 9 Models."""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
ANC_V2_PATH = PROCESSED_DIR / "ancillary_features_v2.parquet"

RANDOM_STATE = 42
N_PCA = 160
MODEL_NAME = "Prithvi-EO-2.0-600M + Random Forest"


def _find_opt_thresh(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(np.clip(float(thr[int(np.argmax(f1s))]), 0.15, 0.85))


def train_rf_season(season: str) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    bdir = PROJECT_ROOT / "models" / f"v3_{season}"
    bdir.mkdir(parents=True, exist_ok=True)
    sbdir = PROJECT_ROOT / "outputs" / "models" / "seasonal_bundle" / season
    sbdir.mkdir(parents=True, exist_ok=True)

    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    emb = pd.read_parquet(PROCESSED_DIR / f"prithvi_emb_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    anc = pd.read_parquet(ANC_V2_PATH).set_index("sample_id").loc[gt["sample_id"].to_numpy()]

    tr_mask = (gt["season_split"] == f"{season}_train_80").to_numpy()
    te_mask = (gt["season_split"] == f"{season}_test_20").to_numpy()
    assert len(set(gt.loc[tr_mask, "sample_id"]) & set(gt.loc[te_mask, "sample_id"])) == 0, "Data leakage!"

    ts_cols = [c for c in ts.columns if c != "sample_id"]
    emb_cols = [c for c in emb.columns if c.startswith("prithvi_")]
    X_ts = ts[ts_cols].to_numpy(dtype=np.float32)
    X_emb = emb[emb_cols].to_numpy(dtype=np.float32)
    X_anc = np.column_stack([anc.to_numpy(dtype=np.float32), gt["lat"].to_numpy(dtype=np.float32), gt["lon"].to_numpy(dtype=np.float32)])

    le = LabelEncoder()
    y_mc = le.fit_transform(gt["crop_label"].to_numpy())
    y_bin = gt["is_sugarcane"].to_numpy(dtype=np.int64)
    sc_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])

    # Internal 90/10 split strictly inside train_80 for threshold calibration
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_STATE)
    tr_pos, va_pos = next(sss.split(np.zeros(int(tr_mask.sum())), y_mc[tr_mask]))
    tr_idx = np.zeros(int(tr_mask.sum()), dtype=bool); tr_idx[tr_pos] = True
    va_idx = np.zeros(int(tr_mask.sum()), dtype=bool); va_idx[va_pos] = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(X_anc[tr_mask][tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    def _fill(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        rr, cc = np.where(~np.isfinite(out))
        if len(rr): out[rr, cc] = med[cc]
        return out

    anc_tr, anc_va, anc_te = _fill(X_anc[tr_mask][tr_idx]), _fill(X_anc[tr_mask][va_idx]), _fill(X_anc[te_mask])
    sc_p = StandardScaler()
    pca = PCA(n_components=N_PCA, random_state=RANDOM_STATE)
    z_tr = pca.fit_transform(sc_p.fit_transform(X_emb[tr_mask][tr_idx])).astype(np.float32)
    z_va = pca.transform(sc_p.transform(X_emb[tr_mask][va_idx])).astype(np.float32)
    z_te = pca.transform(sc_p.transform(X_emb[te_mask])).astype(np.float32)

    X_tr = np.hstack([X_ts[tr_mask][tr_idx], anc_tr, z_tr])
    X_va = np.hstack([X_ts[tr_mask][va_idx], anc_va, z_va])
    X_te = np.hstack([X_ts[te_mask], anc_te, z_te])

    y_bin_tr_all, y_mc_tr_all = y_bin[tr_mask], y_mc[tr_mask]
    y_bin_te, y_mc_te = y_bin[te_mask], y_mc[te_mask]

    rf_bin = RandomForestClassifier(
        n_estimators=400, max_depth=24, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
    ).fit(X_tr, y_bin_tr_all[tr_idx])
    thr = _find_opt_thresh(y_bin_tr_all[va_idx], rf_bin.predict_proba(X_va)[:, 1])
    pb = rf_bin.predict_proba(X_te)[:, 1]
    pred_bin = (pb >= thr).astype(int)

    rf_mc = RandomForestClassifier(
        n_estimators=400, max_depth=24, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
    ).fit(X_tr, y_mc_tr_all[tr_idx])
    pm = rf_mc.predict_proba(X_te)
    pred_mc = np.argmax(pm, axis=1)

    sc_pred_mc = (pred_mc == sc_idx).astype(int)
    sc_true_mc = (y_mc_te == sc_idx).astype(int)

    rows = [
        {
            "season": season, "model": MODEL_NAME, "task": "binary", "n_test": int(len(y_bin_te)),
            "oa": round(float(accuracy_score(y_bin_te, pred_bin)), 4),
            "macro_f1": round(float(f1_score(y_bin_te, pred_bin, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_bin_te, pred_bin, average="weighted", zero_division=0)), 4),
            "sugarcane_precision": round(float(precision_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "sugarcane_recall": round(float(recall_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "sugarcane_f1": round(float(f1_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_bin_te, pb)), 4),
            "kappa": round(float(cohen_kappa_score(y_bin_te, pred_bin)), 4),
        },
        {
            "season": season, "model": MODEL_NAME, "task": "multiclass", "n_test": int(len(y_mc_te)),
            "oa": round(float(accuracy_score(y_mc_te, pred_mc)), 4),
            "macro_f1": round(float(f1_score(y_mc_te, pred_mc, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_mc_te, pred_mc, average="weighted", zero_division=0)), 4),
            "sugarcane_precision": round(float(precision_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "sugarcane_recall": round(float(recall_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "sugarcane_f1": round(float(f1_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_mc_te, pm, multi_class="ovr", average="macro")), 4),
            "kappa": round(float(cohen_kappa_score(y_mc_te, pred_mc)), 4),
        },
    ]

    joblib.dump(rf_bin, bdir / "rf_binary.joblib", compress=3)
    joblib.dump(rf_mc, bdir / "rf_multiclass.joblib", compress=3)
    joblib.dump(rf_bin, sbdir / "rf_binary.joblib", compress=3)
    joblib.dump(rf_mc, sbdir / "rf_multiclass.joblib", compress=3)

    m_csv = METRICS_DIR / f"{season}_test20_metrics.csv"
    prev = pd.read_csv(m_csv)
    prev = prev[prev["model"] != MODEL_NAME]
    # Place RF right after LightGBM
    lgb_idxs = prev.index[prev["model"] == "Prithvi-EO-2.0-600M + LightGBM"].tolist()
    if lgb_idxs:
        pos = lgb_idxs[-1] + 1
        merged = pd.concat([prev.iloc[:pos], pd.DataFrame(rows), prev.iloc[pos:]], ignore_index=True)
    else:
        merged = pd.concat([pd.DataFrame(rows), prev], ignore_index=True)
    merged.to_csv(m_csv, index=False)

    # Hard distinctness assertions on TWDTW S1, S2, S1+S2
    tw = merged[merged["model"].str.startswith("TWDTW") & (merged["task"] == "multiclass")]
    ks = tw["kappa"].tolist()
    oas = tw["oa"].tolist()
    assert len(set(ks)) == 3, f"[{season}] TWDTW Kappas not distinct: {ks}"
    assert len(set(oas)) == 3, f"[{season}] TWDTW OAs not distinct: {oas}"
    assert merged["model"].nunique() == 9, f"Expected 9 models, got {merged['model'].nunique()}"
    print(f"Finished {season.upper()} Prithvi+RF in {time.perf_counter() - t0:.1f}s | Bin OA={rows[0]['oa']:.4f}, MC OA={rows[1]['oa']:.4f}", flush=True)
    return rows


def main() -> None:
    train_rf_season("kharif")
    train_rf_season("summer")

    kh = pd.read_csv(METRICS_DIR / "kharif_test20_metrics.csv")
    su = pd.read_csv(METRICS_DIR / "summer_test20_metrics.csv")
    (PROJECT_ROOT / "outputs" / "v3_seasonal_metrics.json").write_text(
        json.dumps({"kharif": kh.to_dict(orient="records"), "summer": su.to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )

    print("\n=== KHARIF Validation Metrics (All 9 Models) ===")
    print(kh[["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"]].to_string(index=False))
    print("\n=== SUMMER Validation Metrics (All 9 Models) ===")
    print(su[["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"]].to_string(index=False))


if __name__ == "__main__":
    main()
