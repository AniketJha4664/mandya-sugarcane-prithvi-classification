"""Train and Evaluate All 6 Core Models (8 Pipelines) Independently for Kharif & Summer.

Saves:
  - outputs/models/seasonal_bundle/kharif/ & summer/
  - outputs/metrics/kharif_test20_metrics.csv
  - outputs/metrics/summer_test20_metrics.csv
"""

from __future__ import annotations

import argparse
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
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from numba import njit, prange
from scipy.signal import savgol_filter
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

dl_mod = importlib.import_module("05_train_dl_and_svm")
tw_mod = importlib.import_module("06_run_twdtw")
ab_mod = importlib.import_module("07_feature_ablation")
prod_mod = importlib.import_module("10_train_live_production")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
SEASONAL_BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "seasonal_bundle"
ANC_V2_PATH = PROCESSED_DIR / "ancillary_features_v2.parquet"

RANDOM_STATE = 42
N_PCA = 160
DL_EPOCHS = 22
DL_PATIENCE = 6
DL_BATCH_SIZE = 512
TWDTW_K_PROTOS = 5
TWDTW_KNN_K = 7
ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]


@njit(parallel=True, fastmath=True)
def _twdtw_raw_z_dists(
    X_raw_z: np.ndarray,
    protos_raw_z: np.ndarray,
    tw: np.ndarray,
) -> np.ndarray:
    """Multivariate TWDTW over concatenated [raw, z-scored] channels preserving magnitude + shape."""
    n_samples, m, d_dim = X_raw_z.shape
    n_protos, n, _ = protos_raw_z.shape
    out = np.empty((n_samples, n_protos), dtype=np.float64)

    for i in prange(n_samples):
        dp = np.empty((m, n), dtype=np.float64)
        for p in range(n_protos):
            for a in range(m):
                for b in range(n):
                    sq = 0.0
                    for k in range(d_dim):
                        df = X_raw_z[i, a, k] - protos_raw_z[p, b, k]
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


def _find_opt_thresh(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(np.clip(float(thr[int(np.argmax(f1s))]), 0.15, 0.85))


def _eval_rows(
    model_name: str,
    season: str,
    y_bin_te: np.ndarray,
    p_bin: np.ndarray,
    pred_bin: np.ndarray,
    y_mc_te: np.ndarray,
    p_mc: np.ndarray,
    pred_mc: np.ndarray,
    sc_idx: int,
) -> list[dict[str, Any]]:
    sc_pred_mc = (pred_mc == sc_idx).astype(int)
    sc_true_mc = (y_mc_te == sc_idx).astype(int)
    return [
        {
            "season": season,
            "model": model_name,
            "task": "binary",
            "n_test": int(len(y_bin_te)),
            "oa": round(float(accuracy_score(y_bin_te, pred_bin)), 4),
            "macro_f1": round(float(f1_score(y_bin_te, pred_bin, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_bin_te, pred_bin, average="weighted", zero_division=0)), 4),
            "sugarcane_precision": round(float(precision_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "sugarcane_recall": round(float(recall_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "sugarcane_f1": round(float(f1_score(y_bin_te, pred_bin, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_bin_te, p_bin)), 4),
            "kappa": round(float(cohen_kappa_score(y_bin_te, pred_bin)), 4),
        },
        {
            "season": season,
            "model": model_name,
            "task": "multiclass",
            "n_test": int(len(y_mc_te)),
            "oa": round(float(accuracy_score(y_mc_te, pred_mc)), 4),
            "macro_f1": round(float(f1_score(y_mc_te, pred_mc, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_mc_te, pred_mc, average="weighted", zero_division=0)), 4),
            "sugarcane_precision": round(float(precision_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "sugarcane_recall": round(float(recall_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "sugarcane_f1": round(float(f1_score(sc_true_mc, sc_pred_mc, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_mc_te, p_mc, multi_class="ovr", average="macro")), 4),
            "kappa": round(float(cohen_kappa_score(y_mc_te, pred_mc)), 4),
        },
    ]


def train_season(season: str, steps: list[int], device: torch.device) -> pd.DataFrame:
    t0 = time.perf_counter()
    bdir = SEASONAL_BUNDLE_DIR / season
    bdir.mkdir(parents=True, exist_ok=True)

    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    emb = pd.read_parquet(PROCESSED_DIR / f"prithvi_emb_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    anc = pd.read_parquet(ANC_V2_PATH).set_index("sample_id").loc[gt["sample_id"].to_numpy()]

    assert (gt["sample_id"].to_numpy() == ts["sample_id"].to_numpy()).all()
    assert (gt["sample_id"].to_numpy() == emb["sample_id"].to_numpy()).all()

    tr_mask = (gt["season_split"] == f"{season}_train_80").to_numpy()
    te_mask = (gt["season_split"] == f"{season}_test_20").to_numpy()
    assert len(set(gt.loc[tr_mask, "sample_id"]) & set(gt.loc[te_mask, "sample_id"])) == 0, "Data leakage!"

    ts_cols = [c for c in ts.columns if c != "sample_id"]
    emb_cols = [c for c in emb.columns if c.startswith("prithvi_")]

    X_ts = ts[ts_cols].to_numpy(dtype=np.float32)
    X_emb = emb[emb_cols].to_numpy(dtype=np.float32)
    X_anc = np.column_stack([anc.to_numpy(dtype=np.float32), gt["lat"].to_numpy(dtype=np.float32), gt["lon"].to_numpy(dtype=np.float32)])
    X_seq = np.stack([ts[[f"{idx}_t{t:02d}" for t in steps]].to_numpy(dtype=np.float32) for idx in ALL_INDICES], axis=-1).astype(np.float32)

    assert np.isfinite(X_ts).all() and np.isfinite(X_emb).all() and np.isfinite(X_seq).all()

    le = LabelEncoder()
    y_mc = le.fit_transform(gt["crop_label"].to_numpy())
    y_bin = gt["is_sugarcane"].to_numpy(dtype=np.int64)
    classes = le.classes_.tolist()
    n_classes = len(classes)
    sc_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])
    elapsed_days = np.linspace(0.0, 15.0 * (len(steps) - 1), len(steps), dtype=np.float32)

    # Internal 90/10 stratified split strictly inside train_80
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_STATE)
    tr_pos, va_pos = next(sss.split(np.zeros(int(tr_mask.sum())), y_mc[tr_mask]))
    tr_idx = np.zeros(int(tr_mask.sum()), dtype=bool); tr_idx[tr_pos] = True
    va_idx = np.zeros(int(tr_mask.sum()), dtype=bool); va_idx[va_pos] = True

    # Fit static scalers & PCA strictly on internal train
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

    X_gb_tr = np.hstack([X_ts[tr_mask][tr_idx], anc_tr, z_tr])
    X_gb_va = np.hstack([X_ts[tr_mask][va_idx], anc_va, z_va])
    X_gb_te = np.hstack([X_ts[te_mask], anc_te, z_te])

    st_sc = StandardScaler()
    X_dl_st_tr = st_sc.fit_transform(np.hstack([z_tr, anc_tr])).astype(np.float32)
    X_dl_st_va = st_sc.transform(np.hstack([z_va, anc_va])).astype(np.float32)
    X_dl_st_te = st_sc.transform(np.hstack([z_te, anc_te])).astype(np.float32)

    joblib.dump(med, bdir / "anc_medians.joblib")
    joblib.dump(sc_p, bdir / "prithvi_scaler.joblib")
    joblib.dump(pca, bdir / "prithvi_pca.joblib")
    joblib.dump(st_sc, bdir / "static_scaler.joblib")

    y_bin_tr_all, y_mc_tr_all = y_bin[tr_mask], y_mc[tr_mask]
    y_bin_te, y_mc_te = y_bin[te_mask], y_mc[te_mask]
    rows: list[dict[str, Any]] = []

    # 1 & 2. Prithvi + XGBoost & Prithvi + LightGBM
    for gk, mdisp in [("xgb", "Prithvi-EO-2.0-600M + XGBoost"), ("lgb", "Prithvi-EO-2.0-600M + LightGBM")]:
        if gk == "xgb":
            spw = float((y_bin_tr_all[tr_idx] == 0).sum() / max(1, (y_bin_tr_all[tr_idx] == 1).sum()))
            cb = xgb.XGBClassifier(n_estimators=300, learning_rate=0.06, max_depth=6, subsample=0.85, colsample_bytree=0.75, scale_pos_weight=spw, objective="binary:logistic", eval_metric="aucpr", early_stopping_rounds=25, tree_method="hist", device="cuda", random_state=RANDOM_STATE)
            cb.fit(X_gb_tr, y_bin_tr_all[tr_idx], eval_set=[(X_gb_va, y_bin_tr_all[va_idx])], verbose=False)
            sw = compute_sample_weight("balanced", y_mc_tr_all[tr_idx])
            cm = xgb.XGBClassifier(n_estimators=300, learning_rate=0.06, max_depth=6, subsample=0.85, colsample_bytree=0.75, objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", early_stopping_rounds=25, tree_method="hist", device="cuda", random_state=RANDOM_STATE)
            cm.fit(X_gb_tr, y_mc_tr_all[tr_idx], sample_weight=sw, eval_set=[(X_gb_va, y_mc_tr_all[va_idx])], verbose=False)
            cb.set_params(device="cpu"); cm.set_params(device="cpu")
        else:
            cb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, max_depth=7, subsample=0.85, subsample_freq=1, colsample_bytree=0.75, class_weight="balanced", objective="binary", metric="average_precision", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
            cb.fit(X_gb_tr, y_bin_tr_all[tr_idx], eval_set=[(X_gb_va, y_bin_tr_all[va_idx])], callbacks=[lgb.early_stopping(25, verbose=False)])
            cm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, max_depth=7, subsample=0.85, subsample_freq=1, colsample_bytree=0.75, class_weight="balanced", objective="multiclass", num_class=n_classes, metric="multi_logloss", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
            cm.fit(X_gb_tr, y_mc_tr_all[tr_idx], eval_set=[(X_gb_va, y_mc_tr_all[va_idx])], callbacks=[lgb.early_stopping(25, verbose=False)])

        thr = _find_opt_thresh(y_bin_tr_all[va_idx], cb.predict_proba(X_gb_va)[:, 1])
        pb = cb.predict_proba(X_gb_te)[:, 1]
        pm = cm.predict_proba(X_gb_te)
        rows.extend(_eval_rows(mdisp, season, y_bin_te, pb, (pb >= thr).astype(int), y_mc_te, pm, np.argmax(pm, axis=1), sc_idx))
        joblib.dump(cb, bdir / f"{gk}_binary.joblib"); joblib.dump(cm, bdir / f"{gk}_multiclass.joblib")

    # 3, 4, 5. Dual-Branch CUDA DL (TempCNN, 1D-ResNet, L-TAE)
    mu_seq = X_seq[tr_mask][tr_idx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    sd_seq = np.where(X_seq[tr_mask][tr_idx].std(axis=(0, 1), keepdims=True) > 1e-8, X_seq[tr_mask][tr_idx].std(axis=(0, 1), keepdims=True), 1.0).astype(np.float32)
    np.savez(bdir / "seq_scaler.npz", mean=mu_seq, std=sd_seq)
    xs_tr = torch.from_numpy(((X_seq[tr_mask][tr_idx] - mu_seq) / sd_seq).astype(np.float32)).to(device)
    xs_va = torch.from_numpy(((X_seq[tr_mask][va_idx] - mu_seq) / sd_seq).astype(np.float32)).to(device)
    xs_te = torch.from_numpy(((X_seq[te_mask] - mu_seq) / sd_seq).astype(np.float32)).to(device)
    st_tr_t, st_va_t, st_te_t = torch.from_numpy(X_dl_st_tr).to(device), torch.from_numpy(X_dl_st_va).to(device), torch.from_numpy(X_dl_st_te).to(device)

    for arch, mdisp in [("tempcnn", "1D-CNN (TempCNN + Prithvi Fusion)"), ("resnet1d", "1D-ResNet (ResNet-18 + Prithvi Fusion)"), ("ltae", "L-TAE (Temporal Attention + Prithvi Fusion)")]:
        probs_out: dict[str, Any] = {}
        for task, y_a, y_v, cls_n in [("binary", y_bin_tr_all[tr_idx], y_bin_tr_all[va_idx], 2), ("multiclass", y_mc_tr_all[tr_idx], y_mc_tr_all[va_idx], n_classes)]:
            dl_mod.set_global_seed(RANDOM_STATE)
            net = ab_mod.LateFusionBackboneNet(arch, 5, cls_n, elapsed_days, prithvi_dim=N_PCA, anc_dim=X_dl_st_tr.shape[1] - N_PCA).to(device)
            crit = dl_mod.FocalLoss(alpha=dl_mod.compute_class_weights(y_a, cls_n, power=0.55).to(device), gamma=2.0).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=DL_EPOCHS, steps_per_epoch=max(1, (len(xs_tr) + DL_BATCH_SIZE - 1) // DL_BATCH_SIZE), pct_start=0.2)
            yt = torch.from_numpy(y_a).long().to(device)
            best_sc, best_st, no_imp = -1.0, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0
            for ep in range(1, DL_EPOCHS + 1):
                net.train()
                perm = torch.randperm(len(xs_tr), device=device)
                for s in range(0, len(xs_tr), DL_BATCH_SIZE):
                    ix = perm[s : s + DL_BATCH_SIZE]
                    if len(ix) < 2: continue
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        loss = crit(net(xs_tr[ix], st_tr_t[ix]), yt[ix])
                    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
                net.eval()
                with torch.inference_mode():
                    vp = F.softmax(net(xs_va, st_va_t), dim=-1).cpu().numpy()
                sc = float(average_precision_score(y_v, vp[:, 1])) if task == "binary" else float(f1_score(y_v, vp.argmax(1), average="macro", zero_division=0))
                if sc > best_sc + 1e-5:
                    best_sc, best_st, no_imp = sc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0
                else:
                    no_imp += 1
                if ep >= 8 and no_imp >= DL_PATIENCE: break
            torch.save(best_st, bdir / f"{arch}_{task}.pt")
            net.load_state_dict({k: v.to(device) for k, v in best_st.items()}); net.eval()
            with torch.inference_mode():
                vp_f = F.softmax(net(xs_va, st_va_t), dim=-1).cpu().numpy()
                tp_f = F.softmax(net(xs_te, st_te_t), dim=-1).cpu().numpy()
            probs_out[task] = (vp_f, tp_f)
        thr = _find_opt_thresh(y_bin_tr_all[va_idx], probs_out["binary"][0][:, 1])
        pb, pm = probs_out["binary"][1][:, 1], probs_out["multiclass"][1]
        rows.extend(_eval_rows(mdisp, season, y_bin_te, pb, (pb >= thr).astype(int), y_mc_te, pm, np.argmax(pm, axis=1), sc_idx))

    # 6. Seasonal Raw+Z-Scored K=5 K-Medoids + k=7 Distance-Weighted TWDTW (S1, S2, S1+S2)
    proto_classes = np.repeat(np.arange(n_classes, dtype=np.int64), TWDTW_K_PROTOS)
    for m_key, m_disp, ch_idx in [
        ("twdtw_s1", "TWDTW (Sentinel-1 Only: RVI + BR)", [0, 1]),
        ("twdtw_s2", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)", [2, 3, 4]),
        ("twdtw_s1s2", "TWDTW (Sentinel-1 + Sentinel-2 Combined)", [0, 1, 2, 3, 4]),
    ]:
        X_sub_tr = X_seq[tr_mask][:, :, ch_idx].astype(np.float64)
        X_sub_te = X_seq[te_mask][:, :, ch_idx].astype(np.float64)
        mu = X_sub_tr[tr_idx].mean(axis=(0, 1), keepdims=True)
        sd = np.where(X_sub_tr[tr_idx].std(axis=(0, 1), keepdims=True) > 1e-8, X_sub_tr[tr_idx].std(axis=(0, 1), keepdims=True), 1.0)
        # Concatenate [raw, z-scored] channels to preserve both vegetation magnitude & phenology shape
        X_a_rz = np.concatenate([X_sub_tr[tr_idx], (X_sub_tr[tr_idx] - mu) / sd], axis=2)
        X_v_rz = np.ascontiguousarray(np.concatenate([X_sub_tr[va_idx], (X_sub_tr[va_idx] - mu) / sd], axis=2))
        X_te_rz = np.ascontiguousarray(np.concatenate([X_sub_te, (X_sub_te - mu) / sd], axis=2))

        protos = np.stack([prod_mod._compute_kmedoids_5(X_a_rz[y_mc_tr_all[tr_idx] == c], k=TWDTW_K_PROTOS) for c in range(n_classes)], axis=0)
        pf = np.ascontiguousarray(protos.reshape(n_classes * TWDTW_K_PROTOS, len(steps), len(ch_idx) * 2))

        best_sc, best_a, best_b, best_t, best_vpb = -1.0, 0.15, 30.0, 0.15, None
        for a in [0.05, 0.15, 0.25]:
            for b in [15.0, 30.0, 45.0]:
                wt = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), a, b)
                rd = _twdtw_raw_z_dists(X_v_rz, pf, wt)
                for tau in [0.10, 0.20]:
                    pb_v, pm_v = prod_mod._knn_weighted_probs(rd, proto_classes, n_classes, sc_idx, k_nn=TWDTW_KNN_K, tau=tau)
                    sc = 0.5 * (average_precision_score(y_bin_tr_all[va_idx], pb_v) + accuracy_score(y_mc_tr_all[va_idx], np.argmax(pm_v, axis=1)))
                    if sc > best_sc:
                        best_sc, best_a, best_b, best_t, best_vpb = sc, a, b, tau, pb_v
        thr = _find_opt_thresh(y_bin_tr_all[va_idx], best_vpb)
        wt_f = tw_mod.compute_logistic_time_weights(elapsed_days.astype(np.float64), best_a, best_b)
        rd_te = _twdtw_raw_z_dists(X_te_rz, pf, wt_f)
        pb_te, pm_te = prod_mod._knn_weighted_probs(rd_te, proto_classes, n_classes, sc_idx, k_nn=TWDTW_KNN_K, tau=best_t)
        rows.extend(_eval_rows(m_disp, season, y_bin_te, pb_te, (pb_te >= thr).astype(int), y_mc_te, pm_te, np.argmax(pm_te, axis=1), sc_idx))
        np.savez(bdir / f"{m_key}.npz", channel_idx=np.array(ch_idx), mean=mu, std=sd, prototypes=protos, alpha=best_a, beta=best_b, tau=best_t, thresh_bin=thr)

    (bdir / "label_encoder.json").write_text(json.dumps({"season": season, "classes": classes, "sugarcane_idx": sc_idx, "n_steps": len(steps)}, indent=2), encoding="utf-8")
    df_out = pd.DataFrame(rows)
    assert not df_out.isna().any().any(), f"NaNs in {season} metrics!"
    df_out.to_csv(METRICS_DIR / f"{season}_test20_metrics.csv", index=False)
    print(f"Finished {season.upper()} all 8 models in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_out


def _compute_doy_time_weights(doys: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    diff = np.abs(doys[:, None] - doys[None, :])
    return (1.0 / (1.0 + np.exp(-alpha * (diff - beta)))).astype(np.float64)


def _build_twdtw_channels(X_seq: np.ndarray, mode_key: str, season: str = "kharif") -> tuple[np.ndarray, np.ndarray]:
    """Smooth (Savitzky-Golay w=5, p=2) [levels + derivatives] without per-pixel z-scoring (preserves amplitude)."""
    sm = savgol_filter(X_seq.astype(np.float64), window_length=5, polyorder=2, axis=1)
    grad = np.gradient(sm, axis=1)
    if mode_key == "twdtw_s1":
        ch = np.stack([sm[:, :, 0], sm[:, :, 1], grad[:, :, 0], grad[:, :, 1]], axis=-1)
        base = sm[:, :, [0, 1]]
    elif mode_key == "twdtw_s2":
        ch = np.stack([sm[:, :, 2], sm[:, :, 3], sm[:, :, 4], grad[:, :, 2], grad[:, :, 3]], axis=-1)
        base = sm[:, :, [2, 3, 4]]
    else:
        w_s1, w_s2 = (0.40, 0.60) if season == "kharif" else (0.25, 0.75)
        ch = np.stack([
            w_s1 * sm[:, :, 0], w_s1 * sm[:, :, 1],
            w_s2 * sm[:, :, 2], w_s2 * sm[:, :, 3], w_s2 * sm[:, :, 4],
            w_s1 * grad[:, :, 0], w_s2 * grad[:, :, 2], w_s2 * grad[:, :, 3],
        ], axis=-1)
        base = sm
    stats = np.hstack([
        base.max(axis=1),
        base.min(axis=1),
        base.max(axis=1) - base.min(axis=1),
        base.mean(axis=1),
    ]).astype(np.float32)
    return ch.astype(np.float64), stats


def _extract_dissimilarity_features(
    raw_d: np.ndarray,
    proto_slices: list[tuple[int, int]],
    sensor_stats: np.ndarray,
) -> np.ndarray:
    """Build [all proto dists, per-class min, 2nd-min, mean, margin, sensor seasonal stats]."""
    n = raw_d.shape[0]
    n_cls = len(proto_slices)
    c_min = np.empty((n, n_cls), dtype=np.float32)
    c_min2 = np.empty((n, n_cls), dtype=np.float32)
    c_mean = np.empty((n, n_cls), dtype=np.float32)
    for c, (s, e) in enumerate(proto_slices):
        block = raw_d[:, s:e]
        c_min[:, c] = block.min(axis=1)
        c_min2[:, c] = np.partition(block, 1, axis=1)[:, 1] if block.shape[1] > 1 else c_min[:, c]
        c_mean[:, c] = block.mean(axis=1)
    g_min = c_min.min(axis=1, keepdims=True)
    margin = c_min - g_min
    return np.hstack([raw_d.astype(np.float32), c_min, c_min2, c_mean, margin, sensor_stats]).astype(np.float32)


def _fit_prototypes(
    X_z: np.ndarray, y_mc: np.ndarray, n_classes: int, k_per_class: list[int]
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    protos_list = []
    slices: list[tuple[int, int]] = []
    pos = 0
    _, t_steps, n_ch = X_z.shape
    for c in range(n_classes):
        Xc = X_z[y_mc == c]
        k = k_per_class[c]
        if len(Xc) <= k:
            pr = np.stack([Xc[i % len(Xc)] for i in range(k)], axis=0)
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=3, batch_size=256)
            km.fit(Xc.reshape(len(Xc), -1))
            pr = km.cluster_centers_.reshape(k, t_steps, n_ch)
        protos_list.append(pr)
        slices.append((pos, pos + k))
        pos += k
    return np.ascontiguousarray(np.concatenate(protos_list, axis=0)), slices


def upgrade_twdtw_season(season: str, steps: list[int], doys: np.ndarray) -> pd.DataFrame:
    """Upgrade TWDTW (S1, S2, S1+S2) using DOY weights, smoothed derivatives, OOF dissimilarity & calibrated head."""
    t0 = time.perf_counter()
    v3_dir = PROJECT_ROOT / "models" / f"v3_{season}"
    v3_dir.mkdir(parents=True, exist_ok=True)
    bdir = SEASONAL_BUNDLE_DIR / season
    bdir.mkdir(parents=True, exist_ok=True)

    gt = gpd.read_file(PROCESSED_DIR / f"gt_{season}.gpkg", layer="ground_truth").sort_values("sample_id").reset_index(drop=True)
    ts = pd.read_parquet(PROCESSED_DIR / f"ts_{season}.parquet").sort_values("sample_id").reset_index(drop=True)
    tr_mask = (gt["season_split"] == f"{season}_train_80").to_numpy()
    te_mask = (gt["season_split"] == f"{season}_test_20").to_numpy()
    assert len(set(gt.loc[tr_mask, "sample_id"]) & set(gt.loc[te_mask, "sample_id"])) == 0

    X_seq = np.stack([ts[[f"{idx}_t{t:02d}" for t in steps]].to_numpy(dtype=np.float64) for idx in ALL_INDICES], axis=-1)
    le = LabelEncoder()
    y_mc = le.fit_transform(gt["crop_label"].to_numpy())
    y_bin = gt["is_sugarcane"].to_numpy(dtype=np.int64)
    classes = le.classes_.tolist()
    n_classes = len(classes)
    sc_idx = int(np.where(le.classes_ == "Sugarcane")[0][0])

    y_bin_tr, y_mc_tr = y_bin[tr_mask], y_mc[tr_mask]
    y_bin_te, y_mc_te = y_bin[te_mask], y_mc[te_mask]

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    cv_splits = list(skf.split(np.zeros(len(y_mc_tr)), y_mc_tr))
    k_per_class = [min(8, max(3, int((y_mc_tr == c).sum()) // 15)) for c in range(n_classes)]

    rows: list[dict[str, Any]] = []
    for m_key, m_disp in [
        ("twdtw_s1", "TWDTW (Sentinel-1 Only: RVI + BR)"),
        ("twdtw_s2", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)"),
        ("twdtw_s1s2", "TWDTW (Sentinel-1 + Sentinel-2 Combined)"),
    ]:
        X_ch_all, stats_all = _build_twdtw_channels(X_seq, m_key, season=season)
        X_ch_tr, stats_tr = X_ch_all[tr_mask], stats_all[tr_mask]
        X_ch_te, stats_te = X_ch_all[te_mask], stats_all[te_mask]

        # Full-train standardized channels & prototypes (used ONLY for test inference after CV selection)
        mu_full = X_ch_tr.mean(axis=(0, 1), keepdims=True)
        sd_full = np.where(X_ch_tr.std(axis=(0, 1), keepdims=True) > 1e-8, X_ch_tr.std(axis=(0, 1), keepdims=True), 1.0)
        X_tr_z_full = (X_ch_tr - mu_full) / sd_full
        X_te_z = np.ascontiguousarray((X_ch_te - mu_full) / sd_full)
        protos_full, slices_full = _fit_prototypes(X_tr_z_full, y_mc_tr, n_classes, k_per_class)

        best_beta, best_cv_sc, best_oof_X = 35.0, -1.0, None
        for beta in [35.0]:
            wt = _compute_doy_time_weights(doys, alpha=0.10, beta=beta)
            # Compute strictly out-of-fold dissimilarity features on 80% train
            oof_feats = None
            for tr_i, va_i in cv_splits:
                mu_f = X_ch_tr[tr_i].mean(axis=(0, 1), keepdims=True)
                sd_f = np.where(X_ch_tr[tr_i].std(axis=(0, 1), keepdims=True) > 1e-8, X_ch_tr[tr_i].std(axis=(0, 1), keepdims=True), 1.0)
                pr_f, sl_f = _fit_prototypes((X_ch_tr[tr_i] - mu_f) / sd_f, y_mc_tr[tr_i], n_classes, k_per_class)
                X_va_z = np.ascontiguousarray((X_ch_tr[va_i] - mu_f) / sd_f)
                rd_va = _twdtw_raw_z_dists(X_va_z, pr_f, wt)
                fv = _extract_dissimilarity_features(rd_va, sl_f, stats_tr[va_i])
                if oof_feats is None:
                    oof_feats = np.empty((len(y_mc_tr), fv.shape[1]), dtype=np.float32)
                oof_feats[va_i] = fv

            # Evaluate candidate heads via 3-fold CV on OOF dissimilarity features
            for C_val in [0.1, 1.0, 5.0]:
                oof_p = np.zeros((len(y_mc_tr), n_classes), dtype=np.float32)
                for tr_i, va_i in cv_splits:
                    sc_x = StandardScaler()
                    lr = LogisticRegression(C=C_val, max_iter=500, random_state=RANDOM_STATE)
                    lr.fit(sc_x.fit_transform(oof_feats[tr_i]), y_mc_tr[tr_i])
                    oof_p[va_i] = lr.predict_proba(sc_x.transform(oof_feats[va_i]))
                sc = cohen_kappa_score(y_mc_tr, oof_p.argmax(1))
                if sc > best_cv_sc:
                    best_cv_sc, best_beta, best_oof_X = sc, beta, oof_feats

            oof_p_h = np.zeros((len(y_mc_tr), n_classes), dtype=np.float32)
            for tr_i, va_i in cv_splits:
                hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, random_state=RANDOM_STATE)
                hgb.fit(oof_feats[tr_i], y_mc_tr[tr_i])
                oof_p_h[va_i] = hgb.predict_proba(oof_feats[va_i])
            sc_h = cohen_kappa_score(y_mc_tr, oof_p_h.argmax(1))
            if sc_h > best_cv_sc:
                best_cv_sc, best_beta, best_oof_X = sc_h, beta, oof_feats

        # Select winning classifier head per task (LR vs HGB) on best_oof_X via 3-fold CV
        wt_best = _compute_doy_time_weights(doys, alpha=0.10, beta=best_beta)
        rd_te = _twdtw_raw_z_dists(X_te_z, protos_full, wt_best)
        X_te_feat = _extract_dissimilarity_features(rd_te, slices_full, stats_te)

        # Binary head selection
        oof_b_lr = np.zeros(len(y_bin_tr), dtype=np.float32)
        oof_b_hgb = np.zeros(len(y_bin_tr), dtype=np.float32)
        for tr_i, va_i in cv_splits:
            sc_x = StandardScaler()
            lr_b = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)
            lr_b.fit(sc_x.fit_transform(best_oof_X[tr_i]), y_bin_tr[tr_i])
            oof_b_lr[va_i] = lr_b.predict_proba(sc_x.transform(best_oof_X[va_i]))[:, 1]
            hgb_b = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=RANDOM_STATE)
            hgb_b.fit(best_oof_X[tr_i], y_bin_tr[tr_i])
            oof_b_hgb[va_i] = hgb_b.predict_proba(best_oof_X[va_i])[:, 1]

        if average_precision_score(y_bin_tr, oof_b_hgb) >= average_precision_score(y_bin_tr, oof_b_lr):
            thr = _find_opt_thresh(y_bin_tr, oof_b_hgb)
            clf_b = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=RANDOM_STATE).fit(best_oof_X, y_bin_tr)
            pb_te = clf_b.predict_proba(X_te_feat)[:, 1]
            b_head_name = "HistGB"
        else:
            thr = _find_opt_thresh(y_bin_tr, oof_b_lr)
            sc_xb = StandardScaler().fit(best_oof_X)
            clf_b = (sc_xb, LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=RANDOM_STATE).fit(sc_xb.transform(best_oof_X), y_bin_tr))
            pb_te = clf_b[1].predict_proba(sc_xb.transform(X_te_feat))[:, 1]
            b_head_name = "LogReg"

        # Multiclass head selection
        oof_m_lr = np.zeros((len(y_mc_tr), n_classes), dtype=np.float32)
        oof_m_hgb = np.zeros((len(y_mc_tr), n_classes), dtype=np.float32)
        for tr_i, va_i in cv_splits:
            sc_x = StandardScaler()
            lr_m = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE)
            lr_m.fit(sc_x.fit_transform(best_oof_X[tr_i]), y_mc_tr[tr_i])
            oof_m_lr[va_i] = lr_m.predict_proba(sc_x.transform(best_oof_X[va_i]))
            hgb_m = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, random_state=RANDOM_STATE)
            hgb_m.fit(best_oof_X[tr_i], y_mc_tr[tr_i])
            oof_m_hgb[va_i] = hgb_m.predict_proba(best_oof_X[va_i])

        if cohen_kappa_score(y_mc_tr, oof_m_hgb.argmax(1)) >= cohen_kappa_score(y_mc_tr, oof_m_lr.argmax(1)):
            clf_m = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, random_state=RANDOM_STATE).fit(best_oof_X, y_mc_tr)
            pm_te = clf_m.predict_proba(X_te_feat)
            m_head_name = "HistGB"
        else:
            sc_xm = StandardScaler().fit(best_oof_X)
            clf_m = (sc_xm, LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE).fit(sc_xm.transform(best_oof_X), y_mc_tr))
            pm_te = clf_m[1].predict_proba(sc_xm.transform(X_te_feat))
            m_head_name = "LogReg"

        ev = _eval_rows(m_disp, season, y_bin_te, pb_te, (pb_te >= thr).astype(int), y_mc_te, pm_te, np.argmax(pm_te, axis=1), sc_idx)
        for r, pred_arr in zip(ev, [(pb_te >= thr).astype(int), np.argmax(pm_te, axis=1)]):
            y_ref = y_bin_te if r["task"] == "binary" else y_mc_te
            r["weighted_f1"] = round(float(f1_score(y_ref, pred_arr, average="weighted", zero_division=0)), 4)
        rows.extend(ev)

        joblib.dump({"mu": mu_full, "sd": sd_full, "protos": protos_full, "slices": slices_full, "doys": doys, "alpha": 0.10, "beta": best_beta, "thr": thr, "clf_bin": clf_b, "clf_mc": clf_m, "bin_head": b_head_name, "mc_head": m_head_name}, v3_dir / f"{m_key}.joblib")
        print(f"  [{season}] {m_disp} (beta={best_beta}, bin={b_head_name}, mc={m_head_name}) | MC OA={ev[1]['oa']:.4f}, Kappa={ev[1]['kappa']:.4f}, Bin OA={ev[0]['oa']:.4f}, Bin Kappa={ev[0]['kappa']:.4f}", flush=True)

    df_tw = pd.DataFrame(rows)
    # Merge with existing GBDT/DL rows in {season}_test20_metrics.csv
    m_csv = METRICS_DIR / f"{season}_test20_metrics.csv"
    if m_csv.exists():
        prev = pd.read_csv(m_csv)
        prev_non_tw = prev[~prev["model"].str.startswith("TWDTW")]
        merged = pd.concat([prev_non_tw, df_tw], ignore_index=True)
    else:
        merged = df_tw
    merged.to_csv(m_csv, index=False)
    print(f"Updated {m_csv.name} & {v3_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_tw


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-Season Models (Kharif & Summer).")
    parser.add_argument("--twdtw-only", action="store_true", help="Upgrade only TWDTW (S1, S2, S1+S2) and update v3 metrics.")
    args = parser.parse_args()

    kh_doys = np.array([182 + 15 * i for i in range(12)], dtype=np.float64)
    su_doys = np.array([1 + 15 * i for i in range(10)], dtype=np.float64)

    if args.twdtw_only:
        before_kh = pd.read_csv(METRICS_DIR / "kharif_test20_metrics.csv")
        before_su = pd.read_csv(METRICS_DIR / "summer_test20_metrics.csv")
        b_all = pd.concat([before_kh[before_kh["model"].str.startswith("TWDTW")], before_su[before_su["model"].str.startswith("TWDTW")]], ignore_index=True)

        ak = upgrade_twdtw_season("kharif", list(range(2, 14)), kh_doys)
        asu = upgrade_twdtw_season("summer", list(range(14, 24)), su_doys)
        a_all = pd.concat([ak, asu], ignore_index=True)

        v3_json = {
            "kharif": pd.read_csv(METRICS_DIR / "kharif_test20_metrics.csv").to_dict(orient="records"),
            "summer": pd.read_csv(METRICS_DIR / "summer_test20_metrics.csv").to_dict(orient="records"),
        }
        (PROJECT_ROOT / "outputs" / "v3_seasonal_metrics.json").write_text(json.dumps(v3_json, indent=2), encoding="utf-8")

        cmp = b_all[["season", "model", "task", "oa", "kappa", "macro_f1", "sugarcane_precision", "sugarcane_recall"]].merge(
            a_all[["season", "model", "task", "oa", "kappa", "macro_f1", "weighted_f1", "sugarcane_precision", "sugarcane_recall"]],
            on=["season", "model", "task"], suffixes=("_before", "_after"),
        )
        print("\n=== BEFORE vs. AFTER TWDTW Upgrade (Locked 20% Holdout) ===")
        print(cmp.to_string(index=False))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Dual-Season Architecture on device={device}", flush=True)
    df_kh = train_season("kharif", list(range(2, 14)), device)
    df_su = train_season("summer", list(range(14, 24)), device)
    print("\n=== KHARIF (Jul-Dec) Locked 20% Holdout ===")
    print(df_kh[["model", "task", "oa", "macro_f1", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "roc_auc", "kappa"]].to_string(index=False))
    print("\n=== SUMMER (Jan-May) Locked 20% Holdout ===")
    print(df_su[["model", "task", "oa", "macro_f1", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "roc_auc", "kappa"]].to_string(index=False))


if __name__ == "__main__":
    main()
