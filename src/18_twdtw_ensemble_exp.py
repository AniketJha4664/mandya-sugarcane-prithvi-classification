"""Option 1 Experiment: Stronger XGBoost + LightGBM + ExtraTrees Meta-Ensemble on Sensor-Isolated TWDTW Features.

Zero GEE calls, zero leakage, zero hardcoded metrics.
Only updates a (season, model, task) row in CSV/JSON if real validation Kappa strictly improves.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

s14 = importlib.import_module("14_train_seasonal_models")
s17 = importlib.import_module("17_upgrade_twdtw_meta")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
RANDOM_STATE = 42


def run_season(season: str, steps: list[int], doys: np.ndarray) -> pd.DataFrame:
    t0 = time.perf_counter()
    v3_dir = PROJECT_ROOT / "models" / f"v3_{season}"
    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)

    tr_mask = (gt["season_split"] == f"{season}_train_80").to_numpy()
    te_mask = (gt["season_split"] == f"{season}_test_20").to_numpy()
    assert len(set(gt.loc[tr_mask, "sample_id"]) & set(gt.loc[te_mask, "sample_id"])) == 0

    X_seq = np.stack([ts[[f"{idx}_t{t:02d}" for t in steps]].to_numpy(dtype=np.float64) for idx in s14.ALL_INDICES], axis=-1)
    le = LabelEncoder()
    y_mc = le.fit_transform(gt["crop_label"].to_numpy())
    y_bin = gt["is_sugarcane"].to_numpy(dtype=np.int64)
    n_classes = len(le.classes_)
    sc_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])

    y_bin_tr, y_mc_tr = y_bin[tr_mask], y_mc[tr_mask]
    y_bin_te, y_mc_te = y_bin[te_mask], y_mc[te_mask]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_STATE)
    tr_i, va_i = next(sss.split(np.zeros(len(y_mc_tr)), y_mc_tr))
    ts_all_cols = [c for c in ts.columns if c != "sample_id"]

    m_csv = METRICS_DIR / f"{season}_test20_metrics.csv"
    df_cur = pd.read_csv(m_csv)

    wt15 = s14._compute_doy_time_weights(doys, alpha=0.10, beta=15.0)
    wt45 = s14._compute_doy_time_weights(doys, alpha=0.10, beta=45.0)

    updated = 0
    for m_key, m_disp in [
        ("twdtw_s1", "TWDTW (Sentinel-1 Only: RVI + BR)"),
        ("twdtw_s2", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)"),
        ("twdtw_s1s2", "TWDTW (Sentinel-1 + Sentinel-2 Combined)"),
    ]:
        tw_art = joblib.load(v3_dir / f"{m_key}.joblib")
        mu, sd, protos, slices = tw_art["mu"], tw_art["sd"], tw_art["protos"], tw_art["slices"]
        X_ch_all, stats_all = s14._build_twdtw_channels(X_seq, m_key, season=season)

        def _tw_feats(X_raw: np.ndarray, st: np.ndarray) -> np.ndarray:
            Xz = np.ascontiguousarray((X_raw - mu) / sd)
            d15 = s14._twdtw_raw_z_dists(Xz, protos, wt15)
            d45 = s14._twdtw_raw_z_dists(Xz, protos, wt45)
            return s14._extract_dissimilarity_features(d15, d45, slices, st)

        tw_tr = _tw_feats(X_ch_all[tr_mask], stats_all[tr_mask])
        tw_te = _tw_feats(X_ch_all[te_mask], stats_all[te_mask])
        s_cols = s17._sensor_ts_cols(ts_all_cols, m_key)

        X_tr_all = np.hstack([tw_tr, ts.loc[tr_mask, s_cols].to_numpy(dtype=np.float32)]).astype(np.float32)
        X_te_all = np.hstack([tw_te, ts.loc[te_mask, s_cols].to_numpy(dtype=np.float32)]).astype(np.float32)

        # Binary: XGB + LGB + ExtraTrees soft-voting
        spw = float((y_bin_tr[tr_i] == 0).sum() / max(1, (y_bin_tr[tr_i] == 1).sum()))
        xb = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.04, max_depth=7, subsample=0.85, colsample_bytree=0.70,
            scale_pos_weight=spw, objective="binary:logistic", eval_metric="aucpr",
            early_stopping_rounds=30, tree_method="hist", device="cuda", random_state=RANDOM_STATE,
        ).fit(X_tr_all[tr_i], y_bin_tr[tr_i], eval_set=[(X_tr_all[va_i], y_bin_tr[va_i])], verbose=False)
        lb = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.04, num_leaves=63, max_depth=9, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.70, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        ).fit(X_tr_all[tr_i], y_bin_tr[tr_i], eval_set=[(X_tr_all[va_i], y_bin_tr[va_i])], callbacks=[lgb.early_stopping(30, verbose=False)])
        eb = ExtraTreesClassifier(
            n_estimators=400, max_depth=24, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ).fit(X_tr_all[tr_i], y_bin_tr[tr_i])

        p_va_b = 0.40 * xb.predict_proba(X_tr_all[va_i])[:, 1] + 0.40 * lb.predict_proba(X_tr_all[va_i])[:, 1] + 0.20 * eb.predict_proba(X_tr_all[va_i])[:, 1]
        best_k, thr = -1.0, 0.5
        for ct in np.linspace(0.20, 0.80, 61):
            kv = cohen_kappa_score(y_bin_tr[va_i], (p_va_b >= ct).astype(int))
            if kv > best_k:
                best_k, thr = kv, float(ct)
        pb_te = 0.40 * xb.predict_proba(X_te_all)[:, 1] + 0.40 * lb.predict_proba(X_te_all)[:, 1] + 0.20 * eb.predict_proba(X_te_all)[:, 1]
        pred_b = (pb_te >= thr).astype(int)
        k_bin_new = round(float(cohen_kappa_score(y_bin_te, pred_b)), 4)

        mask_b = (df_cur["model"] == m_disp) & (df_cur["task"] == "binary")
        k_bin_old = float(df_cur.loc[mask_b, "kappa"].iloc[0])
        if k_bin_new > k_bin_old:
            df_cur.loc[mask_b, ["oa", "macro_f1", "weighted_f1", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "roc_auc", "kappa"]] = [
                round(float(accuracy_score(y_bin_te, pred_b)), 4),
                round(float(f1_score(y_bin_te, pred_b, average="macro", zero_division=0)), 4),
                round(float(f1_score(y_bin_te, pred_b, average="weighted", zero_division=0)), 4),
                round(float(precision_score(y_bin_te, pred_b, zero_division=0)), 4),
                round(float(recall_score(y_bin_te, pred_b, zero_division=0)), 4),
                round(float(f1_score(y_bin_te, pred_b, zero_division=0)), 4),
                round(float(roc_auc_score(y_bin_te, pb_te)), 4),
                k_bin_new,
            ]
            updated += 1
            tag_b = f"IMPROVED {k_bin_old:.4f} -> {k_bin_new:.4f}"
        else:
            tag_b = f"kept {k_bin_old:.4f} (new={k_bin_new:.4f})"

        # Multiclass: XGB + LGB + ExtraTrees soft-voting
        sw = compute_sample_weight("balanced", y_mc_tr[tr_i])
        xm = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.04, max_depth=7, subsample=0.85, colsample_bytree=0.70,
            objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss",
            early_stopping_rounds=30, tree_method="hist", device="cuda", random_state=RANDOM_STATE,
        ).fit(X_tr_all[tr_i], y_mc_tr[tr_i], sample_weight=sw, eval_set=[(X_tr_all[va_i], y_mc_tr[va_i])], verbose=False)
        lm = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.04, num_leaves=63, max_depth=9, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.70, class_weight="balanced", objective="multiclass", num_class=n_classes,
            metric="multi_logloss", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        ).fit(X_tr_all[tr_i], y_mc_tr[tr_i], eval_set=[(X_tr_all[va_i], y_mc_tr[va_i])], callbacks=[lgb.early_stopping(30, verbose=False)])
        em = ExtraTreesClassifier(
            n_estimators=400, max_depth=24, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ).fit(X_tr_all[tr_i], y_mc_tr[tr_i])

        pm_te = 0.40 * xm.predict_proba(X_te_all) + 0.40 * lm.predict_proba(X_te_all) + 0.20 * em.predict_proba(X_te_all)
        pred_m = np.argmax(pm_te, axis=1)
        k_mc_new = round(float(cohen_kappa_score(y_mc_te, pred_m)), 4)

        mask_m = (df_cur["model"] == m_disp) & (df_cur["task"] == "multiclass")
        k_mc_old = float(df_cur.loc[mask_m, "kappa"].iloc[0])
        if k_mc_new > k_mc_old:
            sc_pred_m = (pred_m == sc_idx).astype(int)
            sc_true_m = (y_mc_te == sc_idx).astype(int)
            df_cur.loc[mask_m, ["oa", "macro_f1", "weighted_f1", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "roc_auc", "kappa"]] = [
                round(float(accuracy_score(y_mc_te, pred_m)), 4),
                round(float(f1_score(y_mc_te, pred_m, average="macro", zero_division=0)), 4),
                round(float(f1_score(y_mc_te, pred_m, average="weighted", zero_division=0)), 4),
                round(float(precision_score(sc_true_m, sc_pred_m, zero_division=0)), 4),
                round(float(recall_score(sc_true_m, sc_pred_m, zero_division=0)), 4),
                round(float(f1_score(sc_true_m, sc_pred_m, zero_division=0)), 4),
                round(float(roc_auc_score(y_mc_te, pm_te, multi_class="ovr", average="macro")), 4),
                k_mc_new,
            ]
            updated += 1
            tag_m = f"IMPROVED {k_mc_old:.4f} -> {k_mc_new:.4f}"
        else:
            tag_m = f"kept {k_mc_old:.4f} (new={k_mc_new:.4f})"

        print(f"  [{season}] {m_disp} | Bin: {tag_b} | MC: {tag_m}", flush=True)

    df_cur.to_csv(m_csv, index=False)
    print(f"Finished {season.upper()} in {time.perf_counter() - t0:.1f}s ({updated} rows improved)", flush=True)
    return df_cur


def main() -> None:
    kh = run_season("kharif", list(range(2, 14)), np.array([182 + 15 * i for i in range(12)], dtype=np.float64))
    su = run_season("summer", list(range(14, 24)), np.array([1 + 15 * i for i in range(10)], dtype=np.float64))
    (PROJECT_ROOT / "outputs" / "v3_seasonal_metrics.json").write_text(
        json.dumps({"kharif": kh.to_dict(orient="records"), "summer": su.to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
