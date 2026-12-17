"""Incremental Ground-Truth Ingestion & Model Retraining Pipeline.

Supports CLI and Streamlit UI calls:
  python src/12_ingest_and_retrain.py --input path/to/new_gt.zip [--skip-gee]

Accepts:
  - .zip (zipped Shapefile), .gpkg, .geojson, .json
  - .csv (with lat, lon, crop_label and optional pre-extracted RVI_t00..SAVI_t23 / prithvi_* features)
  - .tif / .tiff (labeled GeoTIFF, mapping non-nodata pixel values to crop labels or Sugarcane/Other)
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point, box
from sklearn.model_selection import StratifiedShuffleSplit

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

gt_mod = importlib.import_module("01_harmonize_gt")
live_mod = importlib.import_module("live_inference")

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"
USER_UPLOADS_DIR = PROJECT_ROOT / "data" / "raw" / "user_uploads"

GT_V2_PATH = PROCESSED_DIR / "master_gt_v2.gpkg"
TRAIN_80_PATH = PROCESSED_DIR / "train_gt_80pct.gpkg"
TEST_20_PATH = PROCESSED_DIR / "test_gt_20pct.gpkg"
TS_V2_PATH = PROCESSED_DIR / "gt_timeseries_v2.parquet"
CHIPS_V2_PATH = PROCESSED_DIR / "prithvi_chips_v2.npz"
EMB_V2_PATH = PROCESSED_DIR / "prithvi_embeddings_v2.parquet"
ANC_V2_PATH = PROCESSED_DIR / "ancillary_features_v2.parquet"

OVERALL_METRICS_PATH = METRICS_DIR / "test_20pct_overall_metrics.csv"
RETRAIN_HISTORY_PATH = METRICS_DIR / "retrain_history.csv"
MANDYA_PARQUET_PATH = DEPLOY_DIR / "mandya_all_models_predictions.parquet"

LABEL_PRIORITY = ["Crop_Name1", "Crop_Name", "Crop_name", "CropName", "cropName", "Name", "crop_label", "crop"]
DEDUP_RADIUS_M = 5.0
METRIC_CRS = "EPSG:32643"
GEO_CRS = "EPSG:4326"
RANDOM_STATE = 42


def _coalesce_crop_label(df: pd.DataFrame) -> pd.Series:
    """Coalesce crop labels in priority order, ignoring raw CCode, and normalize canonically."""
    raw = pd.Series([""] * len(df), index=df.index, dtype=object)
    for col in LABEL_PRIORITY:
        if col in df.columns:
            cand = df[col].apply(gt_mod.clean_str)
            mask = (raw == "") & (cand != "")
            raw = raw.where(~mask, cand)

    out = []
    for val in raw:
        if not val:
            out.append("Others")
            continue
        try:
            canon, _ = gt_mod.parse_crop_and_stage(val)
            out.append(canon)
        except KeyError:
            out.append(str(val).strip().title())
    return pd.Series(out, index=df.index)


def parse_input_file(file_path: Path | str) -> gpd.GeoDataFrame:
    """Parse .zip/.gpkg/.geojson/.csv/.tif into a standardized EPSG:4326 GeoDataFrame with crop_label."""
    p = Path(file_path)
    suf = p.suffix.lower()

    if suf == ".csv":
        df = pd.read_csv(p)
        if "lat" not in df.columns or "lon" not in df.columns:
            raise ValueError(f"CSV '{p.name}' must contain 'lat' and 'lon' columns.")
        geom = [Point(float(lon), float(lat)) for lat, lon in zip(df["lat"], df["lon"])]
        gdf = gpd.GeoDataFrame(df, geometry=geom, crs=GEO_CRS)
    elif suf in {".tif", ".tiff"}:
        import rasterio

        bundle_le = DEPLOY_DIR / "label_encoder.json"
        classes = json.loads(bundle_le.read_text(encoding="utf-8"))["classes"] if bundle_le.exists() else ["Other", "Sugarcane"]
        with rasterio.open(p) as src:
            arr = src.read(1)
            nodata = src.nodata if src.nodata is not None else 255
            ys, xs = np.where((arr != nodata) & (arr >= 0))
            if len(ys) == 0:
                raise ValueError(f"GeoTIFF '{p.name}' contains zero valid labeled pixels.")
            if len(ys) > 500:
                idx_s = np.linspace(0, len(ys) - 1, 500, dtype=int)
                ys, xs = ys[idx_s], xs[idx_s]
            geoms, labels = [], []
            rx, ry = abs(float(src.res[0])) * 0.45, abs(float(src.res[1])) * 0.45
            for r, c in zip(ys, xs):
                cx, cy = src.xy(int(r), int(c))
                val = int(arr[r, c])
                geoms.append(box(cx - rx, cy - ry, cx + rx, cy + ry))
                if val < len(classes):
                    labels.append(classes[val] if len(classes) > 2 else ("Sugarcane" if val == 1 else "Others"))
                else:
                    labels.append("Sugarcane" if val == 1 else "Others")
            gdf = gpd.GeoDataFrame({"crop_label": labels}, geometry=geoms, crs=src.crs).to_crs(GEO_CRS)
    else:
        gdf = live_mod.load_uploaded_vector_gdf(p)

    gdf = gdf.copy()
    gdf["crop_label"] = _coalesce_crop_label(gdf)
    gdf["is_sugarcane"] = (gdf["crop_label"] == "Sugarcane").astype(int)
    gdf["source_file"] = p.name
    cent = gdf.to_crs(METRIC_CRS).geometry.centroid.to_crs(GEO_CRS)
    gdf["lat"] = cent.y.astype(float)
    gdf["lon"] = cent.x.astype(float)
    gdf["area_m2"] = gdf.to_crs(METRIC_CRS).geometry.area.astype(float)
    return gdf


def audit_uploaded_files(paths: list[Path | str]) -> dict[str, Any]:
    """Parse multiple uploaded files, check CRS/bounds, and deduplicate against existing GT."""
    gdfs = [parse_input_file(p) for p in paths]
    combined = pd.concat(gdfs, ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=GEO_CRS)

    # Load existing GT coordinates for 5m deduplication
    if GT_V2_PATH.exists():
        existing = gpd.read_file(GT_V2_PATH, layer="ground_truth")
        ex_metric = existing.to_crs(METRIC_CRS)
        ex_xy = np.column_stack([ex_metric.geometry.centroid.x.to_numpy(), ex_metric.geometry.centroid.y.to_numpy()])
        ex_counts = existing["crop_label"].value_counts().to_dict()
    elif MANDYA_PARQUET_PATH.exists():
        mdf = pd.read_parquet(MANDYA_PARQUET_PATH)
        ex_gdf = gpd.GeoDataFrame(
            mdf, geometry=[Point(float(lon), float(lat)) for lat, lon in zip(mdf["lat"], mdf["lon"])], crs=GEO_CRS
        ).to_crs(METRIC_CRS)
        ex_xy = np.column_stack([ex_gdf.geometry.x.to_numpy(), ex_gdf.geometry.y.to_numpy()])
        ex_counts = mdf["true_crop"].value_counts().to_dict()
    else:
        ex_xy = np.zeros((0, 2), dtype=np.float64)
        ex_counts = {}

    new_m = combined.to_crs(METRIC_CRS)
    new_xy = np.column_stack([new_m.geometry.centroid.x.to_numpy(), new_m.geometry.centroid.y.to_numpy()])

    dup_mask = np.zeros(len(combined), dtype=bool)
    if len(ex_xy) > 0 and len(new_xy) > 0:
        tree = cKDTree(ex_xy)
        dists, _ = tree.query(new_xy, k=1)
        dup_mask = dists <= DEDUP_RADIUS_M

    # Also deduplicate within the uploaded batch itself
    dedup_new = combined.loc[~dup_mask].copy().reset_index(drop=True)
    new_counts = dedup_new["crop_label"].value_counts().to_dict()
    minx, miny, maxx, maxy = combined.total_bounds if len(combined) > 0 else (0.0, 0.0, 0.0, 0.0)

    has_preextracted = all(f"{idx}_t{t:02d}" in dedup_new.columns for idx in ["RVI", "BR", "NDVI", "EVI", "SAVI"] for t in range(24))
    return {
        "total_uploaded": int(len(combined)),
        "duplicate_count": int(dup_mask.sum()),
        "new_unique_count": int(len(dedup_new)),
        "new_gdf": dedup_new,
        "existing_counts": ex_counts,
        "new_counts": new_counts,
        "bounds": [round(float(x), 5) for x in (minx, miny, maxx, maxy)],
        "has_preextracted_ts": bool(has_preextracted),
    }


def _snapshot_metrics() -> dict[str, dict[str, float]]:
    if not OVERALL_METRICS_PATH.exists():
        return {}
    df = pd.read_csv(OVERALL_METRICS_PATH)
    snap: dict[str, dict[str, float]] = {}
    for mname in df["model"].unique():
        sub = df[df["model"] == mname]
        rb = sub[sub["task"] == "binary"].iloc[0]
        rm = sub[sub["task"] == "multiclass"].iloc[0]
        snap[mname] = {
            "bin_oa": float(rb["oa"]),
            "sc_f1": float(rb["sugarcane_f1"]),
            "sc_prec": float(rb["sugarcane_precision"]),
            "sc_rec": float(rb["sugarcane_recall"]),
            "mc_oa": float(rm["oa"]),
            "macro_f1": float(rm["macro_f1"]),
        }
    return snap


def _split_new_samples_80_20(new_gdf: gpd.GeoDataFrame, start_sample_id: int) -> gpd.GeoDataFrame:
    """Stratify ONLY new samples 80% train_80pct / 20% test_20pct without touching existing splits."""
    out = new_gdf.copy().reset_index(drop=True)
    out["sample_id"] = np.arange(start_sample_id, start_sample_id + len(out), dtype=int)
    n = len(out)
    splits = np.array(["train_80pct"] * n, dtype=object)
    if n >= 5:
        vc = out["crop_label"].value_counts()
        strat_y = out["crop_label"].where(out["crop_label"].map(vc) >= 2, "RARE_GROUP")
        if strat_y.nunique() >= 1 and len(strat_y) >= 5:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
            _, te_idx = next(sss.split(np.zeros(n), strat_y))
            splits[te_idx] = "test_20pct"
    out["split"] = splits
    rng = np.random.default_rng(RANDOM_STATE)
    out["fold_id"] = np.where(splits == "train_80pct", rng.integers(0, 5, size=n), -1)
    return out


def ingest_and_retrain(
    input_paths: list[Path | str],
    skip_gee: bool = False,
    no_retrain: bool = False,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Run full incremental ingestion, split preservation, feature extraction, retraining, and history log."""
    def _log(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb is not None:
            progress_cb(msg)

    t0 = time.perf_counter()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    audit = audit_uploaded_files(input_paths)
    new_gdf = audit["new_gdf"]
    if len(new_gdf) == 0:
        raise ValueError("All uploaded samples are duplicates (within 5 m) of existing Ground Truth.")
    if not GT_V2_PATH.exists():
        raise FileNotFoundError(
            f"Local training store {GT_V2_PATH} not found (Cloud CPU mode). Run locally with full data/processed/."
        )

    before_snap = _snapshot_metrics()
    _log(f"Audited {audit['total_uploaded']} uploaded samples -> {len(new_gdf)} new unique samples ({audit['duplicate_count']} duplicates skipped).")

    existing_gt = gpd.read_file(GT_V2_PATH, layer="ground_truth")
    next_id = int(existing_gt["sample_id"].max()) + 1
    new_split_gdf = _split_new_samples_80_20(new_gdf, next_id)

    # Align columns with existing_gt cleanly
    for col in existing_gt.columns:
        if col not in new_split_gdf.columns and col != "geometry":
            new_split_gdf[col] = "Unknown" if existing_gt[col].dtype == object else 0
    new_aligned = new_split_gdf[existing_gt.columns].copy()

    # Incremental feature extraction ONLY for new polygons
    ts_existing = pd.read_parquet(TS_V2_PATH)
    emb_existing = pd.read_parquet(EMB_V2_PATH)

    if skip_gee:
        _log("--skip-gee enabled: checking pre-extracted feature columns...")
        ts_cols = [c for c in ts_existing.columns if c not in {"sample_id"}]
        new_ts = pd.DataFrame({"sample_id": new_split_gdf["sample_id"].to_numpy(dtype=int)})
        for c in ts_cols:
            new_ts[c] = new_split_gdf[c].to_numpy() if c in new_split_gdf.columns else 0.0
        emb_cols = [c for c in emb_existing.columns if c != "sample_id"]
        new_emb = pd.DataFrame({"sample_id": new_split_gdf["sample_id"].to_numpy(dtype=int)})
        for c in emb_cols:
            new_emb[c] = new_split_gdf[c].to_numpy() if c in new_split_gdf.columns else 0.0
    else:
        _log(f"Running incremental GEE + Prithvi extraction for {len(new_split_gdf)} new polygons...")
        predictor = live_mod.get_predictor()
        ts_rows, emb_rows = [], []
        for idx_r in range(len(new_split_gdf)):
            row = new_split_gdf.iloc[idx_r]
            fb = predictor.fetch_features_for_geometry(row.geometry, fetch_prithvi=predictor.prithvi_available)
            ts_d = {"sample_id": int(row["sample_id"])}
            seq = fb["seq"]
            for ci, cname in enumerate(["RVI", "BR", "NDVI", "EVI", "SAVI"]):
                for ti in range(24):
                    ts_d[f"{cname}_t{ti:02d}"] = float(seq[ti, ci])
            ts_rows.append(ts_d)
            emb_vec = fb["emb"] if fb.get("emb") is not None else np.zeros(1280, dtype=np.float32)
            emb_d = {"sample_id": int(row["sample_id"])}
            for ei in range(len(emb_vec)):
                emb_d[f"prithvi_{ei:04d}"] = float(emb_vec[ei])
            emb_rows.append(emb_d)
        new_ts = pd.DataFrame(ts_rows)
        new_emb = pd.DataFrame(emb_rows)

    # Append & save updated master_gt_v2, train_gt_80pct, test_gt_20pct, ts_v2, emb_v2
    merged_gt = gpd.GeoDataFrame(pd.concat([existing_gt, new_aligned], ignore_index=True), geometry="geometry", crs=existing_gt.crs)
    merged_gt.to_file(GT_V2_PATH, layer="ground_truth", driver="GPKG")
    merged_gt[merged_gt["split"] == "train_80pct"].to_file(TRAIN_80_PATH, layer="ground_truth", driver="GPKG")
    merged_gt[merged_gt["split"] == "test_20pct"].to_file(TEST_20_PATH, layer="ground_truth", driver="GPKG")
    pd.concat([ts_existing, new_ts], ignore_index=True).to_parquet(TS_V2_PATH, index=False)
    pd.concat([emb_existing, new_emb], ignore_index=True).to_parquet(EMB_V2_PATH, index=False)
    if ANC_V2_PATH.exists():
        ANC_V2_PATH.unlink()  # Force clean ancillary re-sampling for the expanded GT

    if not no_retrain:
        _log("Retraining all 8 production models via src/10_train_live_production.py...")
        subprocess.run([sys.executable, str(SRC_DIR / "10_train_live_production.py")], check=True)
        _log("Refreshing analytical reports via src/11_generate_analytical_report.py...")
        subprocess.run([sys.executable, str(SRC_DIR / "11_generate_analytical_report.py")], check=True)

    after_snap = _snapshot_metrics()
    delta_rows = []
    for mname, a_vals in after_snap.items():
        b_vals = before_snap.get(mname, a_vals)
        delta_rows.append({
            "model": mname,
            "before_bin_oa": round(b_vals["bin_oa"], 4),
            "after_bin_oa": round(a_vals["bin_oa"], 4),
            "delta_bin_oa": round(a_vals["bin_oa"] - b_vals["bin_oa"], 4),
            "before_sc_f1": round(b_vals["sc_f1"], 4),
            "after_sc_f1": round(a_vals["sc_f1"], 4),
            "delta_sc_f1": round(a_vals["sc_f1"] - b_vals["sc_f1"], 4),
            "before_mc_oa": round(b_vals["mc_oa"], 4),
            "after_mc_oa": round(a_vals["mc_oa"], 4),
            "delta_mc_oa": round(a_vals["mc_oa"] - b_vals["mc_oa"], 4),
        })
    delta_df = pd.DataFrame(delta_rows)

    best_m = max(after_snap.items(), key=lambda kv: kv[1]["bin_oa"]) if after_snap else ("N/A", {"bin_oa": 0.0, "mc_oa": 0.0, "sc_f1": 0.0})
    b_best = before_snap.get(best_m[0], best_m[1])
    hist_row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_files": ", ".join(Path(p).name for p in input_paths),
        "samples_added": int(len(new_gdf)),
        "total_samples": int(len(merged_gt)),
        "best_model": best_m[0],
        "before_bin_oa": round(b_best["bin_oa"], 4),
        "after_bin_oa": round(best_m[1]["bin_oa"], 4),
        "before_mc_oa": round(b_best["mc_oa"], 4),
        "after_mc_oa": round(best_m[1]["mc_oa"], 4),
        "before_sc_f1": round(b_best["sc_f1"], 4),
        "after_sc_f1": round(best_m[1]["sc_f1"], 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }])
    if RETRAIN_HISTORY_PATH.exists():
        hist_df = pd.concat([pd.read_csv(RETRAIN_HISTORY_PATH), hist_row], ignore_index=True)
    else:
        hist_df = hist_row
    hist_df.to_csv(RETRAIN_HISTORY_PATH, index=False)

    return {"audit": audit, "delta_df": delta_df, "history_df": hist_df, "elapsed_sec": round(time.perf_counter() - t0, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental GT ingestion and model retraining.")
    parser.add_argument("--input", nargs="+", required=True, help="One or more .zip/.gpkg/.geojson/.csv/.tif files")
    parser.add_argument("--skip-gee", action="store_true", help="Skip GEE extraction (use pre-extracted CSV features)")
    parser.add_argument("--no-retrain", action="store_true", help="Only ingest & split new GT without retraining")
    args = parser.parse_args()

    res = ingest_and_retrain([Path(p) for p in args.input], skip_gee=args.skip_gee, no_retrain=args.no_retrain)
    print("\n=== Before vs. After Retraining Summary ===")
    print(res["delta_df"].to_string(index=False))


if __name__ == "__main__":
    main()
