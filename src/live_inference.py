"""Live GEE + Prithvi-EO-2.0-600M Inference Engine for Mandya & Karnataka Crops.

Supports live predictions for any:
  - (lat, lon) coordinate (buffered to a smallholder field patch)
  - Polygon GeoJSON/shapefile geometry or bounding box
  - Custom [start_date, end_date] date window (default 2025-06-01 to 2026-06-01)

Two inference modes:
  1. Full Prithvi Mode (`use_prithvi=True`):
     Fetches 24-step S1 (RVI, BR) + S2 (NDVI, EVI, SAVI) time series AND 6-timestamp
     32x32 6-band Sentinel-2 HLS chips from GEE High-Volume Endpoint, runs local CUDA
     FP16 Prithvi-EO-2.0-600M-TL + PCA fusion + LightGBM & XGBoost ensemble.
  2. Fast S1+S2 Mode (`use_prithvi=False`):
     Fetches S1 + S2 time series only and runs our 80%-trained LightGBM + L-TAE
     ensemble (and TWDTW nearest-template reference) with zero GPU chip download.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pyproj import Transformer
from scipy.signal import savgol_filter
from shapely import force_2d
from shapely.geometry import Point, box, mapping, shape

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

gee_common = importlib.import_module("gee_common")
s1s2_mod = importlib.import_module("02_gee_extract_s1_s2")
chips_mod = importlib.import_module("02b_gee_extract_prithvi_chips")
prithvi_mod = importlib.import_module("03_extract_prithvi_embeddings")
dl_mod = importlib.import_module("05_train_dl_and_svm")
tw_mod = importlib.import_module("06_run_twdtw")

PROJECT_ROOT = SRC_DIR.parent
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"

ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
S1_INDICES = ["RVI", "BR"]
S2_INDICES = ["NDVI", "EVI", "SAVI"]
N_STEPS = 24
DEFAULT_START_DATE = "2025-06-01"
DEFAULT_END_DATE = "2026-06-01"


def build_dynamic_24_windows(start_date_str: str, end_date_str: str) -> list[tuple[int, str, str, int, float, str]]:
    """Split any [start_date, end_date) interval cleanly into 24 temporal steps."""
    d0 = date.fromisoformat(start_date_str)
    d1 = date.fromisoformat(end_date_str)
    total_days = (d1 - d0).days
    if total_days < 48:
        raise ValueError(f"Date range must span at least 48 days (got {total_days} days).")

    windows: list[tuple[int, str, str, int, float, str]] = []
    for t in range(N_STEPS):
        w_start = d0 + timedelta(days=int(round(t * total_days / N_STEPS)))
        w_end = d1 if t == N_STEPS - 1 else d0 + timedelta(days=int(round((t + 1) * total_days / N_STEPS)))
        if w_end <= w_start:
            w_end = w_start + timedelta(days=1)
        w_mid = w_start + (w_end - w_start) / 2
        mid_doy = int(w_mid.timetuple().tm_yday)
        mid_elapsed = (w_mid - d0).total_seconds() / 86400.0
        windows.append((t, w_start.isoformat(), w_end.isoformat(), mid_doy, mid_elapsed, w_mid.isoformat()))
    return windows


def build_dynamic_bimonthly_windows(start_date_str: str, end_date_str: str) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """Split [start_date, end_date) into 6 equal temporal composites matching Prithvi T=6 frames."""
    d0 = date.fromisoformat(start_date_str)
    d1 = date.fromisoformat(end_date_str)
    total_days = (d1 - d0).days
    windows: list[tuple[str, str]] = []
    years: list[int] = []
    doys: list[int] = []
    for t in range(6):
        w_start = d0 + timedelta(days=int(round(t * total_days / 6)))
        w_end = d1 if t == 5 else d0 + timedelta(days=int(round((t + 1) * total_days / 6)))
        if w_end <= w_start:
            w_end = w_start + timedelta(days=1)
        w_mid = w_start + (w_end - w_start) / 2
        windows.append((w_start.isoformat(), w_end.isoformat()))
        years.append(w_mid.year)
        doys.append(int(w_mid.timetuple().tm_yday))
    return windows, np.array(years, dtype=np.float32), np.array(doys, dtype=np.float32)


def _smooth_single_timeseries(
    raw_vals: dict[str, list[float | None]],
    windows: list[tuple[int, str, str, int, float, str]],
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, int]]:
    """Interpolate cloud gaps linearly, apply Savitzky-Golay filter, and compute 35 phenology stats."""
    x_steps = np.arange(N_STEPS, dtype=np.float64)
    mid_doys = np.array([w[3] for w in windows], dtype=np.int32)
    mid_days = np.array([w[4] for w in windows], dtype=np.float64)

    curves: dict[str, np.ndarray] = {}
    stats: dict[str, float] = {}
    valid_counts: dict[str, int] = {}

    default_baselines = {
        "RVI": 0.45,
        "BR": 0.22,
        "NDVI": 0.35,
        "EVI": 0.25,
        "SAVI": 0.25,
    }

    for idx_name in ALL_INDICES:
        arr = np.array([np.nan if v is None else float(v) for v in raw_vals[idx_name]], dtype=np.float64)
        vm = np.isfinite(arr)
        n_valid = int(vm.sum())
        valid_counts[idx_name] = n_valid

        if n_valid == N_STEPS:
            filled = arr
        elif n_valid == 0:
            filled = np.full(N_STEPS, default_baselines[idx_name], dtype=np.float64)
        else:
            filled = np.interp(x_steps, x_steps[vm], arr[vm])

        smoothed = savgol_filter(filled, window_length=5, polyorder=2, mode="interp")
        curves[idx_name] = smoothed.astype(np.float32)

        for t in range(N_STEPS):
            stats[f"{idx_name}_t{t:02d}"] = float(smoothed[t])

        vmin = float(smoothed.min())
        vmax = float(smoothed.max())
        vmean = float(smoothed.mean())
        vstd = float(smoothed.std(ddof=0))
        vamp = vmax - vmin
        vauc = float(np.trapezoid(smoothed, x=mid_days))
        peak_doy = float(mid_doys[int(np.argmax(smoothed))])

        stats[f"{idx_name}_min"] = vmin
        stats[f"{idx_name}_max"] = vmax
        stats[f"{idx_name}_mean"] = vmean
        stats[f"{idx_name}_std"] = vstd
        stats[f"{idx_name}_amplitude"] = vamp
        stats[f"{idx_name}_auc"] = vauc
        stats[f"{idx_name}_peak_doy"] = peak_doy

    return curves, stats, valid_counts


class LiveCropPredictor:
    """Thread-safe production inference engine for live GEE + Prithvi-600M crop classification."""

    def __init__(self, bundle_dir: Path = BUNDLE_DIR) -> None:
        self.bundle_dir = bundle_dir
        self._lock = threading.Lock()
        self._gee_ready = False
        self._prithvi_backbone: torch.nn.Module | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        meta_path = bundle_dir / "label_encoder.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Production model bundle not found at {bundle_dir}. Run src/10_train_live_production.py first."
            )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = list(self.meta["classes"])
        self.n_classes = len(self.classes)
        self.sugarcane_idx = int(self.meta["sugarcane_idx"])
        self.ts_feature_cols: list[str] = list(self.meta["ts_feature_cols"])
        self.elapsed_days = np.array(self.meta["elapsed_days"], dtype=np.float32)

        # Load Fast S1+S2 Bundle (LightGBM + L-TAE + TWDTW reference)
        self.s1s2_lgb_bin = joblib.load(bundle_dir / "s1s2_lgb_binary.joblib")
        self.s1s2_lgb_mc = joblib.load(bundle_dir / "s1s2_lgb_multiclass.joblib")
        self.s1s2_lgb_bin.set_params(n_jobs=1)
        self.s1s2_lgb_mc.set_params(n_jobs=1)
        seq_sc = np.load(bundle_dir / "s1s2_seq_scaler.npz")
        self.seq_mean = seq_sc["mean"].astype(np.float32)
        self.seq_std = seq_sc["std"].astype(np.float32)

        self.ltae_bin = dl_mod.LTAENet(in_channels=5, n_classes=2, elapsed_days=self.elapsed_days).to(self.device)
        self.ltae_bin.load_state_dict(torch.load(bundle_dir / "s1s2_ltae_binary.pt", map_location=self.device))
        self.ltae_bin.eval()

        self.ltae_mc = dl_mod.LTAENet(in_channels=5, n_classes=self.n_classes, elapsed_days=self.elapsed_days).to(self.device)
        self.ltae_mc.load_state_dict(torch.load(bundle_dir / "s1s2_ltae_multiclass.pt", map_location=self.device))
        self.ltae_mc.eval()

        tw = np.load(bundle_dir / "twdtw_reference.npz")
        self.tw_mean = tw["mean"].astype(np.float64)
        self.tw_std = tw["std"].astype(np.float64)
        self.tw_templates = tw["templates"].astype(np.float64)
        self.tw_alpha = float(tw["alpha"])
        self.tw_beta = float(tw["beta"])
        self.tw_tau_mc = float(tw["tau_mc"])
        self.tw_weights = tw_mod.compute_logistic_time_weights(self.elapsed_days.astype(np.float64), self.tw_alpha, self.tw_beta)

        # Load Full Prithvi+S1+S2 Bundle (PCA + XGBoost + LightGBM)
        self.prithvi_scaler = joblib.load(bundle_dir / "prithvi_scaler.joblib")
        self.prithvi_pca_mc = joblib.load(bundle_dir / "prithvi_pca.joblib")
        bin_pca_path = bundle_dir / "prithvi_pca_binary.joblib"
        self.prithvi_pca_bin = joblib.load(bin_pca_path) if bin_pca_path.exists() else self.prithvi_pca_mc
        self.prithvi_xgb_bin = joblib.load(bundle_dir / "prithvi_xgb_binary.joblib")
        self.prithvi_lgb_bin = joblib.load(bundle_dir / "prithvi_lgb_binary.joblib")
        self.prithvi_xgb_mc = joblib.load(bundle_dir / "prithvi_xgb_multiclass.joblib")
        self.prithvi_lgb_mc = joblib.load(bundle_dir / "prithvi_lgb_multiclass.joblib")
        for m_xgb in (self.prithvi_xgb_bin, self.prithvi_xgb_mc):
            m_xgb.set_params(n_jobs=1, device="cpu")
        for m_lgb in (self.prithvi_lgb_bin, self.prithvi_lgb_mc):
            m_lgb.set_params(n_jobs=1)

        self.to_utm = Transformer.from_crs("EPSG:4326", gee_common.METRIC_CRS, always_xy=True)

    def _ensure_gee(self) -> None:
        with self._lock:
            if not self._gee_ready:
                gee_common.init_gee()
                self._gee_ready = True

    def _ensure_prithvi_backbone(self) -> torch.nn.Module:
        with self._lock:
            if self._prithvi_backbone is None:
                self._prithvi_backbone = prithvi_mod.load_prithvi_backbone(self.device)
            return self._prithvi_backbone

    def _fetch_s1_single(
        self,
        ee_geom: ee.Geometry,
        roi_bounds: ee.Geometry,
        windows: list[tuple[int, str, str, int, float, str]],
        reduce_scale: float,
    ) -> dict[str, list[float | None]]:
        """Query 24-step S1 RVI & BR polygon means over [start_date, end_date)."""
        s1_col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(roi_bounds)
            .filterDate(windows[0][1], windows[-1][2])
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
            .map(s1s2_mod._add_s1_indices)
        )
        imgs: list[ee.Image] = []
        for t_idx, w_start, w_end, _, _, _ in windows:
            names = [f"{b}_t{t_idx:02d}" for b in S1_INDICES]
            imgs.append(s1s2_mod._safe_median_composite(s1_col.filterDate(w_start, w_end), S1_INDICES, names))
        stacked = ee.Image.cat(imgs).toFloat()

        props = gee_common.retry_with_backoff(
            lambda: stacked.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=ee_geom,
                scale=reduce_scale,
                maxPixels=1_000_000,
                bestEffort=True,
            ).getInfo(),
            max_retries=3,
            base_delay=1.5,
            label="live S1 reduceRegion",
        ) or {}
        return {
            idx_name: [props.get(f"{idx_name}_t{t:02d}") for t in range(N_STEPS)]
            for idx_name in S1_INDICES
        }

    def _fetch_s2_single(
        self,
        ee_geom: ee.Geometry,
        roi_bounds: ee.Geometry,
        windows: list[tuple[int, str, str, int, float, str]],
        reduce_scale: float,
    ) -> dict[str, list[float | None]]:
        """Query 24-step S2 NDVI, EVI & SAVI polygon means with Cloud Score+ cs_cdf >= 0.60."""
        span_start = windows[0][1]
        span_end = windows[-1][2]
        s2_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi_bounds)
            .filterDate(span_start, span_end)
            .linkCollection(
                ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
                .filterBounds(roi_bounds)
                .filterDate(span_start, span_end),
                ["cs_cdf"],
            )
            .map(lambda img: s1s2_mod._add_s2_indices(img.updateMask(img.select("cs_cdf").gte(0.60))))
        )
        imgs: list[ee.Image] = []
        for t_idx, w_start, w_end, _, _, _ in windows:
            names = [f"{b}_t{t_idx:02d}" for b in S2_INDICES]
            imgs.append(s1s2_mod._safe_median_composite(s2_col.filterDate(w_start, w_end), S2_INDICES, names))
        stacked = ee.Image.cat(imgs).toFloat()

        props = gee_common.retry_with_backoff(
            lambda: stacked.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=ee_geom,
                scale=reduce_scale,
                maxPixels=1_000_000,
                bestEffort=True,
            ).getInfo(),
            max_retries=3,
            base_delay=1.5,
            label="live S2 reduceRegion",
        ) or {}
        return {
            idx_name: [props.get(f"{idx_name}_t{t:02d}") for t in range(N_STEPS)]
            for idx_name in S2_INDICES
        }

    def _fetch_prithvi_chip_live(
        self,
        cx_utm: float,
        cy_utm: float,
        lat: float,
        lon: float,
        start_date_str: str,
        end_date_str: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Download 32x32x6x6 Sentinel-2 HLS chip centered on (cx_utm, cy_utm)."""
        bimonthly_wins, years, doys = build_dynamic_bimonthly_windows(start_date_str, end_date_str)
        roi = ee.Geometry.Point([lon, lat]).buffer(600.0).bounds()

        images: list[ee.Image] = []
        for t_idx, (w_start, w_end) in enumerate(bimonthly_wins):
            masked_col = gee_common.build_s2_cloud_masked_collection(
                start_date=w_start,
                end_date=w_end,
                roi=roi,
                cs_threshold=chips_mod.CS_CDF_THRESHOLD,
                bands=chips_mod.PRITHVI_BANDS,
            )
            empty_masked = (
                ee.Image.constant([0.0] * len(chips_mod.PRITHVI_BANDS))
                .selfMask()
                .toFloat()
                .rename(chips_mod.PRITHVI_BANDS)
            )
            median_img = (
                ee.ImageCollection.fromImages([empty_masked])
                .merge(masked_col)
                .median()
                .select(chips_mod.PRITHVI_BANDS)
            )
            quantized = (
                median_img.round()
                .clamp(0, 10000)
                .unmask(-1)
                .toInt16()
                .rename([f"t{t_idx}_{b}" for b in chips_mod.PRITHVI_BANDS])
            )
            images.append(quantized)

        stacked_img = ee.Image.cat(images)
        half_extent = (chips_mod.CHIP_SIZE * 10.0) / 2.0
        request = {
            "expression": stacked_img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": chips_mod.CHIP_SIZE, "height": chips_mod.CHIP_SIZE},
                "affineTransform": {
                    "scaleX": 10.0,
                    "shearX": 0.0,
                    "translateX": float(cx_utm - half_extent),
                    "shearY": 0.0,
                    "scaleY": -10.0,
                    "translateY": float(cy_utm + half_extent),
                },
                "crsCode": gee_common.METRIC_CRS,
            },
        }

        def _fetch() -> np.ndarray:
            raw_arr = ee.data.computePixels(request)
            chip = np.empty((6, 6, chips_mod.CHIP_SIZE, chips_mod.CHIP_SIZE), dtype=np.int16)
            for t_idx in range(6):
                for b_idx, band in enumerate(chips_mod.PRITHVI_BANDS):
                    chip[b_idx, t_idx] = raw_arr[f"t{t_idx}_{band}"]
            return chip

        chip = gee_common.retry_with_backoff(_fetch, max_retries=4, base_delay=1.5, label="live Prithvi chip")
        chip, _ = chips_mod.fill_cloud_gaps(chip)
        temporal_coords = np.stack([years, doys], axis=1)[None, :, :].astype(np.float32)  # (1, 6, 2)
        location_coords = np.array([[lat, lon]], dtype=np.float32)  # (1, 2)
        return chip[None, ...], temporal_coords, location_coords

    def _compute_single_prithvi_embedding(
        self,
        chips: np.ndarray,
        temporal_coords: np.ndarray,
        location_coords: np.ndarray,
    ) -> np.ndarray:
        """Run local CUDA FP16 Prithvi-EO-2.0-600M-TL forward pass on (1, 6, 6, 32, 32)."""
        model = self._ensure_prithvi_backbone()
        mean_t = torch.tensor(prithvi_mod.HLS_MEAN, device=self.device, dtype=torch.float32).view(1, 6, 1, 1, 1)
        std_t = torch.tensor(prithvi_mod.HLS_STD, device=self.device, dtype=torch.float32).view(1, 6, 1, 1, 1)

        x = prithvi_mod.preprocess_batch(chips, mean_t, std_t, self.device)
        t_c = torch.from_numpy(temporal_coords).to(device=self.device, dtype=torch.float32)
        l_c = torch.from_numpy(location_coords).to(device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model(x, temporal_coords=t_c, location_coords=l_c)
            else:
                feats = model(x, temporal_coords=t_c, location_coords=l_c)
        emb = prithvi_mod.pool_encoder_tokens(feats[-1])
        return emb  # (1, 1280)

    def predict_geometry(
        self,
        geom_wgs84: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end live GEE + ML/DL/Prithvi prediction for any WGS84 Shapely geometry."""
        def _notify(msg: str) -> None:
            if progress_callback is not None:
                progress_callback(msg)

        t0 = time.perf_counter()
        _notify("Connecting to Google Earth Engine High-Volume Endpoint...")
        self._ensure_gee()

        geom_clean = force_2d(geom_wgs84)
        if not geom_clean.is_valid:
            geom_clean = geom_clean.make_valid()
        centroid = geom_clean.centroid
        lat = float(centroid.y)
        lon = float(centroid.x)
        cx_utm, cy_utm = self.to_utm.transform(lon, lat)

        # If geometry is a Point, buffer 30m in UTM so reduceRegion samples field pixels cleanly
        if geom_clean.geom_type == "Point":
            poly_utm = Point(cx_utm, cy_utm).buffer(30.0)
            to_wgs = Transformer.from_crs(gee_common.METRIC_CRS, "EPSG:4326", always_xy=True)
            from shapely.ops import transform as shp_transform

            poly_wgs = shp_transform(to_wgs.transform, poly_utm)
            reduce_scale = 10.0
        else:
            poly_wgs = geom_clean
            # Estimate size in degrees -> switch to 20m scale if huge polygon
            area_deg2 = float(poly_wgs.area)
            reduce_scale = 20.0 if area_deg2 > 1e-4 else 10.0

        ee_geom = ee.Geometry(mapping(poly_wgs))
        roi_bounds = ee_geom.buffer(50.0).bounds()
        windows = build_dynamic_24_windows(start_date, end_date)

        _notify(
            "Fetching live Sentinel-1 (RVI, BR) + Sentinel-2 (NDVI, EVI, SAVI)"
            + (" + 6-band Prithvi chip from GEE..." if use_prithvi else " from GEE...")
        )
        raw_vals: dict[str, list[float | None]] = {}
        chip_data = None
        t_chip_sec = 0.0

        def _timed_call(fn: Any, *a: Any, **kw: Any) -> tuple[Any, float]:
            ts = time.perf_counter()
            res = fn(*a, **kw)
            return res, time.perf_counter() - ts

        with ThreadPoolExecutor(max_workers=3) as ex:
            fut_s1 = ex.submit(_timed_call, self._fetch_s1_single, ee_geom, roi_bounds, windows, reduce_scale)
            fut_s2 = ex.submit(_timed_call, self._fetch_s2_single, ee_geom, roi_bounds, windows, reduce_scale)
            fut_chip = (
                ex.submit(_timed_call, self._fetch_prithvi_chip_live, float(cx_utm), float(cy_utm), lat, lon, start_date, end_date)
                if use_prithvi
                else None
            )

            s1_res, t_s1 = fut_s1.result()
            s2_res, t_s2 = fut_s2.result()
            raw_vals.update(s1_res)
            raw_vals.update(s2_res)
            t_s1s2_sec = max(t_s1, t_s2)

            if fut_chip is not None:
                chip_data, t_chip_sec = fut_chip.result()

        t_inf_0 = time.perf_counter()
        curves, stats, valid_counts = _smooth_single_timeseries(raw_vals, windows)
        X_ts = np.nan_to_num(
            np.array([[stats[col] for col in self.ts_feature_cols]], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )  # (1, 155)
        X_seq = np.nan_to_num(
            np.stack([curves[idx] for idx in ALL_INDICES], axis=-1)[None, :, :].astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )  # (1, 24, 5)

        # TWDTW nearest template comparison
        X_seq_tw_z = ((X_seq.astype(np.float64) - self.tw_mean) / self.tw_std)
        tw_dists = tw_mod.compute_twdtw_distance_matrix(X_seq_tw_z, self.tw_templates, self.tw_weights)[0]
        tw_probs = tw_mod.softmax_negative_distances(tw_dists[None, :], self.tw_tau_mc)[0]
        tw_order = np.argsort(tw_dists)
        twdtw_top3 = [
            {"crop": self.classes[int(idx)], "distance": round(float(tw_dists[int(idx)]), 4), "probability": round(float(tw_probs[int(idx)]), 4)}
            for idx in tw_order[:3]
        ]

        if use_prithvi and chip_data is not None:
            _notify("Running CUDA FP16 Prithvi-EO-2.0-600M-TL embeddings & XGB+LGB ensemble...")
            chips, t_coords, l_coords = chip_data
            emb = self._compute_single_prithvi_embedding(chips, t_coords, l_coords)
            emb_scaled = self.prithvi_scaler.transform(emb)
            X_full_bin = np.hstack([X_ts, self.prithvi_pca_bin.transform(emb_scaled).astype(np.float32)])
            X_full_mc = np.hstack([X_ts, self.prithvi_pca_mc.transform(emb_scaled).astype(np.float32)])

            w_xb = float(self.meta["prithvi_ens_w_xgb_binary"])
            w_xm = float(self.meta["prithvi_ens_w_xgb_multiclass"])
            p_bin = float(
                w_xb * self.prithvi_xgb_bin.predict_proba(X_full_bin)[0, 1]
                + (1.0 - w_xb) * self.prithvi_lgb_bin.predict_proba(X_full_bin)[0, 1]
            )
            p_mc = (
                w_xm * self.prithvi_xgb_mc.predict_proba(X_full_mc)[0]
                + (1.0 - w_xm) * self.prithvi_lgb_mc.predict_proba(X_full_mc)[0]
            )
            thresh_bin = float(self.meta["prithvi_bin_threshold"])
            mode_name = "Full Prithvi-600M + S1 + S2 Ensemble (LGB+XGB)"
        else:
            _notify("Running Fast S1+S2 LightGBM + L-TAE temporal attention ensemble...")
            X_seq_s = ((X_seq - self.seq_mean) / self.seq_std).astype(np.float32)
            with torch.inference_mode():
                x_t = torch.from_numpy(X_seq_s).to(self.device)
                p_ltae_bin = float(F.softmax(self.ltae_bin(x_t), dim=-1)[0, 1].cpu().item())
                p_ltae_mc = F.softmax(self.ltae_mc(x_t), dim=-1)[0].cpu().numpy()

            p_lgb_bin = float(self.s1s2_lgb_bin.predict_proba(X_ts)[0, 1])
            p_lgb_mc = self.s1s2_lgb_mc.predict_proba(X_ts)[0]

            w_lb = float(self.meta["s1s2_ens_w_lgb_binary"])
            w_lm = float(self.meta["s1s2_ens_w_lgb_multiclass"])
            p_bin = float(w_lb * p_lgb_bin + (1.0 - w_lb) * p_ltae_bin)
            p_mc = (w_lm * p_lgb_mc + (1.0 - w_lm) * p_ltae_mc)
            thresh_bin = float(self.meta["s1s2_bin_threshold"])
            mode_name = "Fast S1 + S2 Live Fallback (LGB+LTAE)"

        p_mc = np.nan_to_num(np.asarray(p_mc, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        p_mc = np.clip(p_mc, 0.0, None)
        if p_mc.sum() > 0:
            p_mc = p_mc / p_mc.sum()
        p_bin = float(np.clip(np.nan_to_num(p_bin, nan=0.5), 0.0, 1.0))

        order = np.argsort(-p_mc)
        top3 = [{"crop": self.classes[int(i)], "probability": round(float(p_mc[int(i)]), 4)} for i in order[:3]]
        pred_crop = self.classes[int(order[0])]
        t_inf_sec = time.perf_counter() - t_inf_0

        ts_payload = {
            "dates": [w[5] for w in windows],
            "elapsed_days": [round(float(w[4]), 1) for w in windows],
            "NDVI": [round(float(v), 4) for v in curves["NDVI"]],
            "EVI": [round(float(v), 4) for v in curves["EVI"]],
            "SAVI": [round(float(v), 4) for v in curves["SAVI"]],
            "RVI": [round(float(v), 4) for v in curves["RVI"]],
            "BR": [round(float(v), 4) for v in curves["BR"]],
            "raw_valid_steps": valid_counts,
        }

        return {
            "predicted_crop": pred_crop,
            "sugarcane_prob": round(p_bin, 4),
            "top3_crops": top3,
            "mode_used": mode_name,
            "timeseries": ts_payload,
            "latency_sec": {
                "total": round(time.perf_counter() - t0, 2),
                "gee_s1_s2": round(t_s1s2_sec, 2),
                "gee_prithvi_chip": round(t_chip_sec, 2),
                "inference": round(t_inf_sec, 3),
            },
            # Detailed / compatible fields
            "mode": mode_name,
            "use_prithvi": bool(use_prithvi),
            "sugarcane_probability": round(p_bin, 4),
            "sugarcane_threshold": round(thresh_bin, 4),
            "is_sugarcane_binary": bool(p_bin >= thresh_bin),
            "top3_classes": top3,
            "all_class_probabilities": {c: round(float(p_mc[i]), 5) for i, c in enumerate(self.classes)},
            "twdtw_nearest_crop": twdtw_top3[0]["crop"],
            "twdtw_top3": twdtw_top3,
            "phenology_series": ts_payload,
            "location": {"lat": round(lat, 6), "lon": round(lon, 6), "utm_x": round(float(cx_utm), 2), "utm_y": round(float(cy_utm), 2)},
            "date_range": {"start_date": start_date, "end_date": end_date},
        }

    def predict_point(
        self,
        lat: float,
        lon: float,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Predict crop class and Sugarcane probability for any (lat, lon)."""
        return self.predict_geometry(
            Point(lon, lat),
            start_date=start_date,
            end_date=end_date,
            use_prithvi=use_prithvi,
            progress_callback=progress_callback,
        )

    def predict_bbox(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Predict dominant crop class over a WGS84 bounding box."""
        return self.predict_geometry(
            box(min_lon, min_lat, max_lon, max_lat),
            start_date=start_date,
            end_date=end_date,
            use_prithvi=use_prithvi,
            progress_callback=progress_callback,
        )

    def predict_geojson(
        self,
        geojson_obj: dict[str, Any],
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Predict from a GeoJSON Geometry or Feature / FeatureCollection."""
        gtype = geojson_obj.get("type")
        if gtype == "FeatureCollection":
            geom_dict = geojson_obj["features"][0]["geometry"]
        elif gtype == "Feature":
            geom_dict = geojson_obj["geometry"]
        else:
            geom_dict = geojson_obj
        return self.predict_geometry(
            shape(geom_dict),
            start_date=start_date,
            end_date=end_date,
            use_prithvi=use_prithvi,
            progress_callback=progress_callback,
        )

    def predict_vector_file(
        self,
        file_path: Path,
        feature_index: int = 0,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Predict for a selected feature in an uploaded .geojson / .shp / .gpkg file."""
        gdf = gpd.read_file(file_path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs("EPSG:4326")
        geom = gdf.geometry.iloc[feature_index]
        return self.predict_geometry(
            geom,
            start_date=start_date,
            end_date=end_date,
            use_prithvi=use_prithvi,
            progress_callback=progress_callback,
        )


_GLOBAL_PREDICTOR: LiveCropPredictor | None = None
_GLOBAL_LOCK = threading.Lock()


def get_predictor() -> LiveCropPredictor:
    """Return cached thread-safe LiveCropPredictor singleton."""
    global _GLOBAL_PREDICTOR
    with _GLOBAL_LOCK:
        if _GLOBAL_PREDICTOR is None:
            _GLOBAL_PREDICTOR = LiveCropPredictor()
        return _GLOBAL_PREDICTOR


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Live Crop Inference CLI via GEE + Prithvi-600M.")
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--start-date", type=str, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--no-prithvi", action="store_true", help="Use Fast S1+S2 mode without Prithvi chip fetch.")
    args = parser.parse_args()

    pred = get_predictor()
    res = pred.predict_point(
        lat=args.lat,
        lon=args.lon,
        start_date=args.start_date,
        end_date=args.end_date,
        use_prithvi=not args.no_prithvi,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
