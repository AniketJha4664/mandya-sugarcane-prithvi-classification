"""Live GEE + Prithvi-EO-2.0-600M Inference Engine (Lazy-Loaded, 10 Selectable Models).

Designed for <0.2s cold import & instant per-model switching:
  - Heavy backends (`torch`, `terratorch`, `numba`, `lightgbm`, `xgboost`, `ee`, `geopandas`)
    are imported lazily only when requested.
  - Supports all 10 models (with Prithvi-EO-2.0-600M-TL fusion ON or OFF), single points,
    polygons, bounding boxes, and batch vector files (.geojson, .json, .gpkg, .kml, zipped .shp).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT_ROOT = SRC_DIR.parent
_FULL_BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"
BUNDLE_DIR = _FULL_BUNDLE_DIR if (_FULL_BUNDLE_DIR / "label_encoder.json").exists() else DEPLOY_DIR
RELEASE_SVM_URL = (
    "https://github.com/AniketJha4664/mandya-sugarcane-prithvi-classification/"
    "releases/download/v1.0.0/s1s2_svm_cloud.zip"
)

ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
S1_INDICES = ["RVI", "BR"]
S2_INDICES = ["NDVI", "EVI", "SAVI"]
N_STEPS = 24
DEFAULT_START_DATE = "2025-06-01"
DEFAULT_END_DATE = "2026-06-01"

SUPPORTED_MODELS = [
    "Ensemble (LightGBM + XGBoost)",
    "LightGBM",
    "XGBoost",
    "RBF-SVM",
    "TempCNN (1D-CNN)",
    "1D-ResNet",
    "InceptionTime",
    "L-TAE (Temporal Attention)",
    "BiGRU + Attention",
    "TWDTW (Time-Weighted DTW)",
]

CLOUD_CPU_MODELS = [
    "Ensemble (LightGBM + XGBoost)",
    "LightGBM",
    "XGBoost",
    "RBF-SVM",
    "TWDTW (Time-Weighted DTW)",
]

DL_NAME_MAP = {
    "TempCNN (1D-CNN)": "tempcnn",
    "1D-ResNet": "resnet1d",
    "InceptionTime": "inceptiontime",
    "L-TAE (Temporal Attention)": "ltae",
    "BiGRU + Attention": "bigru_attn",
}

_MOD_CACHE: dict[str, Any] = {}
_MOD_LOCK = threading.Lock()


def _lazy_src(name: str) -> Any:
    """Thread-safe lazy importer for sibling modules in src/."""
    with _MOD_LOCK:
        if name not in _MOD_CACHE:
            _MOD_CACHE[name] = importlib.import_module(name)
        return _MOD_CACHE[name]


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
    from scipy.signal import savgol_filter

    x_steps = np.arange(N_STEPS, dtype=np.float64)
    mid_doys = np.array([w[3] for w in windows], dtype=np.int32)
    mid_days = np.array([w[4] for w in windows], dtype=np.float64)

    curves: dict[str, np.ndarray] = {}
    stats: dict[str, float] = {}
    valid_counts: dict[str, int] = {}
    default_baselines = {"RVI": 0.45, "BR": 0.22, "NDVI": 0.35, "EVI": 0.25, "SAVI": 0.25}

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
        stats[f"{idx_name}_min"] = vmin
        stats[f"{idx_name}_max"] = vmax
        stats[f"{idx_name}_mean"] = float(smoothed.mean())
        stats[f"{idx_name}_std"] = float(smoothed.std(ddof=0))
        stats[f"{idx_name}_amplitude"] = vmax - vmin
        stats[f"{idx_name}_auc"] = float(np.trapezoid(smoothed, x=mid_days))
        stats[f"{idx_name}_peak_doy"] = float(mid_doys[int(np.argmax(smoothed))])

    return curves, stats, valid_counts


def load_uploaded_vector_gdf(file_path: Path) -> Any:
    """Load .geojson / .json / .gpkg / .kml / zipped .shp into clean WGS84 2D GeoDataFrame."""
    import geopandas as gpd
    from shapely import force_2d

    suffix = file_path.suffix.lower()
    if suffix == ".zip":
        extract_dir = file_path.parent / "_unzipped"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(file_path, "r") as zf:
            zf.extractall(extract_dir)
        shps = list(extract_dir.rglob("*.shp"))
        if not shps:
            raise ValueError("Uploaded ZIP contains no .shp shapefile.")
        gdf = gpd.read_file(shps[0])
    elif suffix == ".kml":
        gdf = gpd.read_file(file_path, driver="KML")
    else:
        gdf = gpd.read_file(file_path)

    if gdf.empty:
        raise ValueError("Uploaded vector file contains 0 features.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy().reset_index(drop=True)
    gdf["geometry"] = gdf["geometry"].apply(lambda g: force_2d(g.make_valid() if not g.is_valid else g))
    for col in gdf.columns:
        if col != "geometry" and (pd.api.types.is_datetime64_any_dtype(gdf[col]) or gdf[col].dtype == object):
            if any(isinstance(v, pd.Timestamp) for v in gdf[col].dropna().head(5)):
                gdf[col] = gdf[col].astype(str)
    return gdf


def detect_gt_label_column(gdf: Any) -> str | None:
    """Detect optional existing ground-truth crop column in an uploaded polygon file."""
    candidates = ("Crop_Name1", "Crop_Name", "Crop_name", "CropName", "cropName", "Name", "crop_label", "true_crop", "crop")
    for col in candidates:
        if col in gdf.columns and gdf[col].notna().any():
            return col
    return None


class LiveCropPredictor:
    """Fast lazy-loading production inference engine across all 10 models & Prithvi-EO-2.0-600M."""

    def __init__(self, bundle_dir: Path = BUNDLE_DIR) -> None:
        self.bundle_dir = bundle_dir
        self._lock = threading.Lock()
        self._gee_ready = False
        self._prithvi_backbone: Any = None
        self._device: Any = None
        self._cuda_hint = shutil.which("nvidia-smi") is not None
        self._torch_spec = importlib.util.find_spec("torch") is not None
        self._terratorch_spec = importlib.util.find_spec("terratorch") is not None
        self._prithvi_pca_present = (bundle_dir / "prithvi_pca.joblib").exists()
        self._dl_weights_present = (bundle_dir / "s1s2_ltae_binary.pt").exists()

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

        seq_sc = np.load(bundle_dir / "s1s2_seq_scaler.npz")
        self.seq_mean = seq_sc["mean"].astype(np.float32)
        self.seq_std = seq_sc["std"].astype(np.float32)

        tw = np.load(bundle_dir / "twdtw_reference.npz")
        self.tw_mean = tw["mean"].astype(np.float64)
        self.tw_std = tw["std"].astype(np.float64)
        self.tw_templates = tw["templates"].astype(np.float64)
        self.tw_alpha = float(tw["alpha"])
        self.tw_beta = float(tw["beta"])
        self.tw_tau_bin = float(tw["tau_bin"])
        self.tw_tau_mc = float(tw["tau_mc"])
        dt = np.abs(self.elapsed_days.astype(np.float64)[:, None] - self.elapsed_days.astype(np.float64)[None, :])
        self.tw_weights = 1.0 / (1.0 + np.exp(-self.tw_alpha * (dt - self.tw_beta)))

        self._sklearn_cache: dict[str, Any] = {}
        self._dl_cache: dict[tuple[str, str], Any] = {}
        self._to_utm: Any = None
        self._to_wgs: Any = None

    @property
    def device_label(self) -> str:
        """Return 'CUDA' or 'CPU' without forcing heavy PyTorch import at UI startup."""
        if self._device is not None:
            return str(self._device).upper()
        return "CUDA" if (self._cuda_hint and self._torch_spec) else "CPU"

    @property
    def prithvi_available(self) -> bool:
        """Return True when Prithvi-EO-2.0-600M-TL backbone and PCA weights are available."""
        return bool(self._torch_spec and self._terratorch_spec and self._cuda_hint and self._prithvi_pca_present)

    @property
    def dl_available(self) -> bool:
        """Return True when PyTorch DL checkpoints exist locally and torch is installed."""
        return bool(self._torch_spec and self._dl_weights_present)

    @property
    def available_models(self) -> list[str]:
        """Return all models runnable in the active runtime (all 10 locally, 5 on Cloud CPU)."""
        if self.dl_available:
            return list(SUPPORTED_MODELS)
        return list(CLOUD_CPU_MODELS)

    @property
    def device(self) -> Any:
        if self._device is None:
            import torch

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self._device

    def _download_cloud_svm_if_needed(self) -> None:
        """Download S1+S2 RBF-SVM weights from GitHub Release v1.0.0 on first Cloud request."""
        b_path = self.bundle_dir / "s1s2_svm_binary.joblib"
        m_path = self.bundle_dir / "s1s2_svm_multiclass.joblib"
        if b_path.exists() and m_path.exists():
            return
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpd:
            zip_p = Path(tmpd) / "s1s2_svm_cloud.zip"
            urllib.request.urlretrieve(RELEASE_SVM_URL, zip_p)
            with zipfile.ZipFile(zip_p, "r") as zf:
                zf.extractall(self.bundle_dir)

    @property
    def to_utm(self) -> Any:
        if self._to_utm is None:
            from pyproj import Transformer

            self._to_utm = Transformer.from_crs("EPSG:4326", _lazy_src("gee_common").METRIC_CRS, always_xy=True)
        return self._to_utm

    @property
    def to_wgs(self) -> Any:
        if self._to_wgs is None:
            from pyproj import Transformer

            self._to_wgs = Transformer.from_crs(_lazy_src("gee_common").METRIC_CRS, "EPSG:4326", always_xy=True)
        return self._to_wgs

    def _get_sklearn_model(self, filename: str) -> Any:
        with self._lock:
            if filename not in self._sklearn_cache:
                import joblib

                path = self.bundle_dir / filename
                if not path.exists() and filename in {"s1s2_svm_binary.joblib", "s1s2_svm_multiclass.joblib"}:
                    self._download_cloud_svm_if_needed()
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing model artifact {path}. Run `python src/10_train_live_production.py --complete-bundle`."
                    )
                model = joblib.load(path)
                if hasattr(model, "set_params"):
                    params = model.get_params(deep=False)
                    if "n_jobs" in params:
                        model.set_params(n_jobs=1)
                    if "device" in params:
                        model.set_params(device="cpu")
                self._sklearn_cache[filename] = model
            return self._sklearn_cache[filename]

    def _get_dl_model(self, dl_arch: str, task: str) -> Any:
        key = (dl_arch, task)
        with self._lock:
            if key not in self._dl_cache:
                import torch

                dl_mod = _lazy_src("05_train_dl_and_svm")
                ckpt_path = self.bundle_dir / f"s1s2_{dl_arch}_{task}.pt"
                if not ckpt_path.exists():
                    raise FileNotFoundError(
                        f"Missing DL checkpoint {ckpt_path}. Run `python src/10_train_live_production.py --complete-bundle`."
                    )
                n_cls = 2 if task == "binary" else self.n_classes
                net = dl_mod.build_dl_model(dl_arch, n_cls, self.elapsed_days, 0).to(self.device)
                net.load_state_dict(torch.load(ckpt_path, map_location=self.device))
                net.eval()
                self._dl_cache[key] = net
            return self._dl_cache[key]

    def _ensure_gee(self) -> None:
        with self._lock:
            if not self._gee_ready:
                _lazy_src("gee_common").init_gee()
                self._gee_ready = True

    def _ensure_prithvi_backbone(self) -> Any:
        with self._lock:
            if self._prithvi_backbone is None:
                prithvi_mod = _lazy_src("03_extract_prithvi_embeddings")
                self._prithvi_backbone = prithvi_mod.load_prithvi_backbone(self.device)
            return self._prithvi_backbone

    def _fetch_s1_single(
        self,
        ee_geom: Any,
        roi_bounds: Any,
        windows: list[tuple[int, str, str, int, float, str]],
        reduce_scale: float,
    ) -> dict[str, list[float | None]]:
        """Query 24-step S1 RVI & BR polygon means over [start_date, end_date)."""
        import ee

        gee_common = _lazy_src("gee_common")
        s1s2_mod = _lazy_src("02_gee_extract_s1_s2")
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
        imgs = [
            s1s2_mod._safe_median_composite(
                s1_col.filterDate(w_start, w_end), S1_INDICES, [f"{b}_t{t_idx:02d}" for b in S1_INDICES]
            )
            for t_idx, w_start, w_end, _, _, _ in windows
        ]
        stacked = ee.Image.cat(imgs).toFloat()
        props = gee_common.retry_with_backoff(
            lambda: stacked.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=ee_geom, scale=reduce_scale, maxPixels=1_000_000, bestEffort=True
            ).getInfo(),
            max_retries=3, base_delay=1.5, label="live S1 reduceRegion",
        ) or {}
        return {idx_name: [props.get(f"{idx_name}_t{t:02d}") for t in range(N_STEPS)] for idx_name in S1_INDICES}

    def _fetch_s2_single(
        self,
        ee_geom: Any,
        roi_bounds: Any,
        windows: list[tuple[int, str, str, int, float, str]],
        reduce_scale: float,
    ) -> dict[str, list[float | None]]:
        """Query 24-step S2 NDVI, EVI & SAVI polygon means with Cloud Score+ cs_cdf >= 0.60."""
        import ee

        gee_common = _lazy_src("gee_common")
        s1s2_mod = _lazy_src("02_gee_extract_s1_s2")
        span_start, span_end = windows[0][1], windows[-1][2]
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
        imgs = [
            s1s2_mod._safe_median_composite(
                s2_col.filterDate(w_start, w_end), S2_INDICES, [f"{b}_t{t_idx:02d}" for b in S2_INDICES]
            )
            for t_idx, w_start, w_end, _, _, _ in windows
        ]
        stacked = ee.Image.cat(imgs).toFloat()
        props = gee_common.retry_with_backoff(
            lambda: stacked.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=ee_geom, scale=reduce_scale, maxPixels=1_000_000, bestEffort=True
            ).getInfo(),
            max_retries=3, base_delay=1.5, label="live S2 reduceRegion",
        ) or {}
        return {idx_name: [props.get(f"{idx_name}_t{t:02d}") for t in range(N_STEPS)] for idx_name in S2_INDICES}

    def _build_live_prithvi_stack(self, roi: Any, bimonthly_wins: list[tuple[str, str]]) -> Any:
        import ee

        gee_common = _lazy_src("gee_common")
        chips_mod = _lazy_src("02b_gee_extract_prithvi_chips")
        images: list[Any] = []
        for t_idx, (w_start, w_end) in enumerate(bimonthly_wins):
            masked_col = gee_common.build_s2_cloud_masked_collection(
                start_date=w_start, end_date=w_end, roi=roi, cs_threshold=chips_mod.CS_CDF_THRESHOLD, bands=chips_mod.PRITHVI_BANDS
            )
            empty_masked = ee.Image.constant([0.0] * len(chips_mod.PRITHVI_BANDS)).selfMask().toFloat().rename(chips_mod.PRITHVI_BANDS)
            median_img = ee.ImageCollection.fromImages([empty_masked]).merge(masked_col).median().select(chips_mod.PRITHVI_BANDS)
            quantized = median_img.round().clamp(0, 10000).unmask(-1).toInt16().rename([f"t{t_idx}_{b}" for b in chips_mod.PRITHVI_BANDS])
            images.append(quantized)
        return ee.Image.cat(images)

    def _fetch_single_chip_from_stack(
        self, stacked_img: Any, cx_utm: float, cy_utm: float, bimonthly_wins: list[tuple[str, str]], label: str = "live Prithvi chip"
    ) -> np.ndarray:
        import ee

        gee_common = _lazy_src("gee_common")
        chips_mod = _lazy_src("02b_gee_extract_prithvi_chips")
        half_extent = (chips_mod.CHIP_SIZE * 10.0) / 2.0
        request = {
            "expression": stacked_img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": chips_mod.CHIP_SIZE, "height": chips_mod.CHIP_SIZE},
                "affineTransform": {
                    "scaleX": 10.0, "shearX": 0.0, "translateX": float(cx_utm - half_extent),
                    "shearY": 0.0, "scaleY": -10.0, "translateY": float(cy_utm + half_extent),
                },
                "crsCode": gee_common.METRIC_CRS,
            },
        }

        def _fetch() -> np.ndarray:
            raw_arr = ee.data.computePixels(request)
            chip = np.empty((6, len(bimonthly_wins), chips_mod.CHIP_SIZE, chips_mod.CHIP_SIZE), dtype=np.int16)
            for t_idx in range(len(bimonthly_wins)):
                for b_idx, band in enumerate(chips_mod.PRITHVI_BANDS):
                    chip[b_idx, t_idx] = raw_arr[f"t{t_idx}_{band}"]
            return chip

        chip = gee_common.retry_with_backoff(_fetch, max_retries=4, base_delay=1.5, label=label)
        chip, _ = chips_mod.fill_cloud_gaps(chip)
        return chip

    def _fetch_prithvi_chip_live(
        self, cx_utm: float, cy_utm: float, lat: float, lon: float, start_date_str: str, end_date_str: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import ee

        bimonthly_wins, years, doys = build_dynamic_bimonthly_windows(start_date_str, end_date_str)
        roi = ee.Geometry.Point([lon, lat]).buffer(600.0).bounds()
        stacked_img = self._build_live_prithvi_stack(roi, bimonthly_wins)
        chip = self._fetch_single_chip_from_stack(stacked_img, cx_utm, cy_utm, bimonthly_wins)
        temporal_coords = np.stack([years, doys], axis=1)[None, :, :].astype(np.float32)
        location_coords = np.array([[lat, lon]], dtype=np.float32)
        return chip[None, ...], temporal_coords, location_coords

    def _compute_prithvi_embeddings(
        self, chips: np.ndarray, temporal_coords: np.ndarray, location_coords: np.ndarray, batch_size: int = 16
    ) -> np.ndarray:
        import torch

        prithvi_mod = _lazy_src("03_extract_prithvi_embeddings")
        model = self._ensure_prithvi_backbone()
        mean_t = torch.tensor(prithvi_mod.HLS_MEAN, device=self.device, dtype=torch.float32).view(1, 6, 1, 1, 1)
        std_t = torch.tensor(prithvi_mod.HLS_STD, device=self.device, dtype=torch.float32).view(1, 6, 1, 1, 1)

        n = len(chips)
        out = np.empty((n, prithvi_mod.EMBED_DIM), dtype=np.float32)
        for pos in range(0, n, batch_size):
            end = min(pos + batch_size, n)
            x = prithvi_mod.preprocess_batch(chips[pos:end], mean_t, std_t, self.device)
            t_c = torch.from_numpy(temporal_coords[pos:end]).to(device=self.device, dtype=torch.float32)
            l_c = torch.from_numpy(location_coords[pos:end]).to(device=self.device, dtype=torch.float32)
            with torch.inference_mode():
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = model(x, temporal_coords=t_c, location_coords=l_c)
                else:
                    feats = model(x, temporal_coords=t_c, location_coords=l_c)
            out[pos:end] = prithvi_mod.pool_encoder_tokens(feats[-1])
        return out

    def _compute_twdtw_dists(self, X_seq: np.ndarray) -> np.ndarray:
        """Compute (N, C) TWDTW distances via Numba JIT or pure NumPy DP (matplotlib-free)."""
        X_seq_tw_z = (X_seq.astype(np.float64) - self.tw_mean) / self.tw_std
        tw = self.tw_weights
        templates = self.tw_templates

        def _dp_single(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
            m, d_dim = x.shape
            n = y.shape[0]
            local = np.sqrt(np.mean((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)) + w
            dp = np.empty((m, n), dtype=np.float64)
            dp[0, 0] = local[0, 0]
            for j in range(1, n):
                dp[0, j] = dp[0, j - 1] + local[0, j]
            for i in range(1, m):
                dp[i, 0] = dp[i - 1, 0] + local[i, 0]
            for i in range(1, m):
                for j in range(1, n):
                    prev = dp[i - 1, j - 1]
                    if dp[i - 1, j] < prev:
                        prev = dp[i - 1, j]
                    if dp[i, j - 1] < prev:
                        prev = dp[i, j - 1]
                    dp[i, j] = local[i, j] + prev
            return float(dp[m - 1, n - 1] / m)

        if importlib.util.find_spec("numba") is not None:
            from numba import njit, prange

            if not hasattr(self, "_numba_twdtw_fn"):
                @njit(parallel=True, fastmath=True)
                def _numba_batch(X_in: np.ndarray, T_in: np.ndarray, W_in: np.ndarray) -> np.ndarray:
                    n_s = X_in.shape[0]
                    n_c = T_in.shape[0]
                    m, d_dim = X_in.shape[1], X_in.shape[2]
                    n = T_in.shape[1]
                    out = np.empty((n_s, n_c), dtype=np.float64)
                    for i in prange(n_s):
                        for c in range(n_c):
                            dp = np.empty((m, n), dtype=np.float64)
                            for a in range(m):
                                for b in range(n):
                                    sq = 0.0
                                    for k in range(d_dim):
                                        df = X_in[i, a, k] - T_in[c, b, k]
                                        sq += df * df
                                    lc = np.sqrt(sq / d_dim) + W_in[a, b]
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
                            out[i, c] = dp[m - 1, n - 1] / m
                    return out

                self._numba_twdtw_fn = _numba_batch
            return self._numba_twdtw_fn(X_seq_tw_z, templates, tw)

        n_s, n_c = X_seq_tw_z.shape[0], templates.shape[0]
        dists = np.empty((n_s, n_c), dtype=np.float64)
        for i in range(n_s):
            for c in range(n_c):
                dists[i, c] = _dp_single(X_seq_tw_z[i], templates[c], tw)
        return dists

    def _predict_batch_arrays(
        self,
        X_ts: np.ndarray,
        X_seq: np.ndarray,
        emb: np.ndarray | None,
        model_name: str,
        use_prithvi: bool,
        compute_twdtw_ref: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, str, np.ndarray | None]:
        """Vectorized inference across selectable models (auto-downgrades gracefully on CPU)."""
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose one of {SUPPORTED_MODELS}.")
        if use_prithvi and (emb is None or not self.prithvi_available):
            use_prithvi = False

        X_ts = np.nan_to_num(X_ts, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        tw_dists = (
            self._compute_twdtw_dists(X_seq)
            if (compute_twdtw_ref or model_name == "TWDTW (Time-Weighted DTW)")
            else None
        )

        emb_pca_bin = None
        emb_pca_mc = None
        if use_prithvi and emb is not None:
            sc_p = self._get_sklearn_model("prithvi_scaler.joblib")
            pca_mc = self._get_sklearn_model("prithvi_pca.joblib")
            pca_bin = (
                self._get_sklearn_model("prithvi_pca_binary.joblib")
                if (self.bundle_dir / "prithvi_pca_binary.joblib").exists()
                else pca_mc
            )
            emb_scaled = sc_p.transform(emb)
            emb_pca_bin = pca_bin.transform(emb_scaled).astype(np.float32)
            emb_pca_mc = pca_mc.transform(emb_scaled).astype(np.float32)

        if model_name in {"Ensemble (LightGBM + XGBoost)", "LightGBM", "XGBoost", "RBF-SVM"}:
            if use_prithvi and emb_pca_bin is not None and emb_pca_mc is not None:
                X_b = np.hstack([X_ts, emb_pca_bin])
                X_m = np.hstack([X_ts, emb_pca_mc])
                prefix = "prithvi"
                thresh_bin = float(self.meta["prithvi_bin_threshold"])
                badge = f"{model_name} + Prithvi-EO-2.0-600M-TL"
            else:
                X_b = X_ts
                X_m = X_ts
                prefix = "s1s2"
                thresh_bin = float(self.meta.get("s1s2_bin_threshold", 0.5))
                badge = f"{model_name} (S1 + S2)"

            if model_name == "Ensemble (LightGBM + XGBoost)":
                xgb_b = self._get_sklearn_model(f"{prefix}_xgb_binary.joblib")
                lgb_b = self._get_sklearn_model(f"{prefix}_lgb_binary.joblib")
                xgb_m = self._get_sklearn_model(f"{prefix}_xgb_multiclass.joblib")
                lgb_m = self._get_sklearn_model(f"{prefix}_lgb_multiclass.joblib")
                wb = float(self.meta["prithvi_ens_w_xgb_binary"]) if prefix == "prithvi" else 0.5
                wm = float(self.meta["prithvi_ens_w_xgb_multiclass"]) if prefix == "prithvi" else 0.5
                p_bin = wb * xgb_b.predict_proba(X_b)[:, 1] + (1.0 - wb) * lgb_b.predict_proba(X_b)[:, 1]
                p_mc = wm * xgb_m.predict_proba(X_m) + (1.0 - wm) * lgb_m.predict_proba(X_m)
            elif model_name == "LightGBM":
                p_bin = self._get_sklearn_model(f"{prefix}_lgb_binary.joblib").predict_proba(X_b)[:, 1]
                p_mc = self._get_sklearn_model(f"{prefix}_lgb_multiclass.joblib").predict_proba(X_m)
            elif model_name == "XGBoost":
                p_bin = self._get_sklearn_model(f"{prefix}_xgb_binary.joblib").predict_proba(X_b)[:, 1]
                p_mc = self._get_sklearn_model(f"{prefix}_xgb_multiclass.joblib").predict_proba(X_m)
            else:  # RBF-SVM
                p_bin = self._get_sklearn_model(f"{prefix}_svm_binary.joblib").predict_proba(X_b)[:, 1]
                p_mc = self._get_sklearn_model(f"{prefix}_svm_multiclass.joblib").predict_proba(X_m)
        else:
            if model_name == "TWDTW (Time-Weighted DTW)":
                from scipy.special import softmax

                assert tw_dists is not None
                d_sc = tw_dists[:, self.sugarcane_idx]
                non_sc_idx = [c for c in range(self.n_classes) if c != self.sugarcane_idx]
                d_non_sc = tw_dists[:, non_sc_idx].min(axis=1)
                p_bin_seq = softmax(-np.column_stack([d_non_sc, d_sc]) / self.tw_tau_bin, axis=1)[:, 1]
                p_mc_seq = softmax(-tw_dists / self.tw_tau_mc, axis=1)
            else:
                import torch
                import torch.nn.functional as F

                dl_arch = DL_NAME_MAP[model_name]
                X_seq_s = ((X_seq - self.seq_mean) / self.seq_std).astype(np.float32)
                net_bin = self._get_dl_model(dl_arch, "binary")
                net_mc = self._get_dl_model(dl_arch, "multiclass")
                x_t = torch.from_numpy(X_seq_s).to(self.device)
                with torch.inference_mode():
                    p_bin_seq = F.softmax(net_bin(x_t), dim=-1)[:, 1].cpu().numpy()
                    p_mc_seq = F.softmax(net_mc(x_t), dim=-1).cpu().numpy()

            if use_prithvi and emb_pca_mc is not None:
                emb_head_b = self._get_sklearn_model("prithvi_emb_head_binary.joblib")
                emb_head_m = self._get_sklearn_model("prithvi_emb_head_multiclass.joblib")
                p_bin_emb = emb_head_b.predict_proba(emb_pca_mc)[:, 1]
                p_mc_emb = emb_head_m.predict_proba(emb_pca_mc)
                p_bin = 0.50 * p_bin_seq + 0.50 * p_bin_emb
                p_mc = 0.50 * p_mc_seq + 0.50 * p_mc_emb
                thresh_bin = 0.50
                badge = f"{model_name} + Prithvi-EO-2.0-600M-TL"
            else:
                p_bin = p_bin_seq
                p_mc = p_mc_seq
                thresh_bin = 0.50
                badge = f"{model_name} (S1 + S2)"

        p_bin = np.clip(np.nan_to_num(np.asarray(p_bin, dtype=np.float64), nan=0.5), 0.0, 1.0)
        p_mc = np.clip(np.nan_to_num(np.asarray(p_mc, dtype=np.float64), nan=0.0), 0.0, None)
        row_sums = p_mc.sum(axis=1, keepdims=True)
        p_mc = np.where(row_sums > 0, p_mc / np.maximum(row_sums, 1e-12), 1.0 / self.n_classes)
        return p_bin, p_mc, thresh_bin, badge, tw_dists

    def fetch_features_for_geometry(
        self,
        geom_wgs84: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        fetch_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Fetch and smooth S1/S2 features + optional Prithvi-600M embedding once for caching."""
        import ee
        from shapely import force_2d
        from shapely.geometry import Point, mapping
        from shapely.ops import transform as shp_transform

        def _notify(msg: str) -> None:
            if progress_callback is not None:
                progress_callback(msg)

        _notify("Connecting to Google Earth Engine High-Volume Endpoint...")
        self._ensure_gee()

        geom_clean = force_2d(geom_wgs84)
        if not geom_clean.is_valid:
            geom_clean = geom_clean.make_valid()
        centroid = geom_clean.centroid
        lat, lon = float(centroid.y), float(centroid.x)
        cx_utm, cy_utm = self.to_utm.transform(lon, lat)

        if geom_clean.geom_type == "Point":
            poly_utm = Point(cx_utm, cy_utm).buffer(30.0)
            poly_wgs = shp_transform(self.to_wgs.transform, poly_utm)
            reduce_scale = 10.0
        else:
            poly_wgs = geom_clean
            reduce_scale = 20.0 if float(poly_wgs.area) > 1e-4 else 10.0

        ee_geom = ee.Geometry(mapping(poly_wgs))
        roi_bounds = ee_geom.buffer(50.0).bounds()
        windows = build_dynamic_24_windows(start_date, end_date)

        _notify(
            "Fetching live Sentinel-1 (RVI, BR) + Sentinel-2 (NDVI, EVI, SAVI)"
            + (" + 6-band Prithvi chip from GEE..." if fetch_prithvi else " from GEE...")
        )
        raw_vals: dict[str, list[float | None]] = {}
        chip_data = None
        t_chip_sec = 0.0

        def _timed_call(fn: Any, *a: Any, **kw: Any) -> tuple[Any, float]:
            ts = time.perf_counter()
            return fn(*a, **kw), time.perf_counter() - ts

        with ThreadPoolExecutor(max_workers=3) as ex:
            fut_s1 = ex.submit(_timed_call, self._fetch_s1_single, ee_geom, roi_bounds, windows, reduce_scale)
            fut_s2 = ex.submit(_timed_call, self._fetch_s2_single, ee_geom, roi_bounds, windows, reduce_scale)
            fut_chip = (
                ex.submit(_timed_call, self._fetch_prithvi_chip_live, float(cx_utm), float(cy_utm), lat, lon, start_date, end_date)
                if fetch_prithvi
                else None
            )
            s1_res, t_s1 = fut_s1.result()
            s2_res, t_s2 = fut_s2.result()
            raw_vals.update(s1_res)
            raw_vals.update(s2_res)
            t_s1s2_sec = max(t_s1, t_s2)
            if fut_chip is not None:
                chip_data, t_chip_sec = fut_chip.result()

        curves, stats, valid_counts = _smooth_single_timeseries(raw_vals, windows)
        X_ts = np.array([[stats[col] for col in self.ts_feature_cols]], dtype=np.float32)
        X_seq = np.stack([curves[idx] for idx in ALL_INDICES], axis=-1)[None, :, :].astype(np.float32)

        emb = None
        t_emb_sec = 0.0
        if fetch_prithvi and chip_data is not None:
            t_e0 = time.perf_counter()
            _notify("Extracting CUDA FP16 Prithvi-EO-2.0-600M-TL embeddings...")
            chips, t_coords, l_coords = chip_data
            emb = self._compute_prithvi_embeddings(chips, t_coords, l_coords)
            t_emb_sec = time.perf_counter() - t_e0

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
            "X_ts": X_ts,
            "X_seq": X_seq,
            "emb": emb,
            "ts_payload": ts_payload,
            "location": {"lat": round(lat, 6), "lon": round(lon, 6), "utm_x": round(float(cx_utm), 2), "utm_y": round(float(cy_utm), 2)},
            "date_range": {"start_date": start_date, "end_date": end_date},
            "t_s1s2_sec": round(float(t_s1s2_sec), 2),
            "t_chip_sec": round(float(t_chip_sec + t_emb_sec), 2),
        }

    def ensure_prithvi_in_features(
        self, feat_bundle: dict[str, Any], progress_callback: Any | None = None
    ) -> dict[str, Any]:
        """Populate Prithvi embedding on an existing S1+S2 feature bundle if missing."""
        if feat_bundle.get("emb") is not None:
            return feat_bundle
        if progress_callback is not None:
            progress_callback("Fetching 6-band Prithvi chip & computing CUDA embeddings...")
        self._ensure_gee()
        loc = feat_bundle["location"]
        dr = feat_bundle["date_range"]
        t0 = time.perf_counter()
        chips, t_coords, l_coords = self._fetch_prithvi_chip_live(
            float(loc["utm_x"]), float(loc["utm_y"]), float(loc["lat"]), float(loc["lon"]),
            dr["start_date"], dr["end_date"],
        )
        emb = self._compute_prithvi_embeddings(chips, t_coords, l_coords)
        updated = dict(feat_bundle)
        updated["emb"] = emb
        updated["t_chip_sec"] = round(time.perf_counter() - t0, 2)
        return updated

    def predict_from_features(
        self,
        feat_bundle: dict[str, Any],
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        use_prithvi: bool = True,
        total_elapsed_override: float | None = None,
    ) -> dict[str, Any]:
        """Run fast (<0.1s) local prediction from cached S1/S2 (+ Prithvi) feature bundle."""
        t_inf_0 = time.perf_counter()
        p_bin_arr, p_mc_arr, thresh_bin, mode_badge, tw_dists_mat = self._predict_batch_arrays(
            feat_bundle["X_ts"],
            feat_bundle["X_seq"],
            feat_bundle.get("emb"),
            model_name=model_name,
            use_prithvi=use_prithvi,
            compute_twdtw_ref=(model_name == "TWDTW (Time-Weighted DTW)"),
        )
        p_bin = float(p_bin_arr[0])
        p_mc = p_mc_arr[0]

        twdtw_nearest = ""
        twdtw_top3: list[dict[str, Any]] = []
        if tw_dists_mat is not None:
            from scipy.special import softmax

            tw_dists = tw_dists_mat[0]
            tw_probs = softmax(-tw_dists / self.tw_tau_mc)
            tw_order = np.argsort(tw_dists)
            twdtw_top3 = [
                {"crop": self.classes[int(idx)], "distance": round(float(tw_dists[int(idx)]), 4), "probability": round(float(tw_probs[int(idx)]), 4)}
                for idx in tw_order[:3]
            ]
            twdtw_nearest = twdtw_top3[0]["crop"]

        order = np.argsort(-p_mc)
        top3 = [{"crop": self.classes[int(i)], "probability": round(float(p_mc[int(i)]), 4)} for i in order[:3]]
        pred_crop = self.classes[int(order[0])]
        t_inf_sec = time.perf_counter() - t_inf_0
        t_s1s2 = float(feat_bundle.get("t_s1s2_sec", 0.0))
        t_chip = float(feat_bundle.get("t_chip_sec", 0.0)) if use_prithvi else 0.0
        tot_sec = round(total_elapsed_override, 2) if total_elapsed_override is not None else round(t_inf_sec, 3)

        return {
            "predicted_crop": pred_crop,
            "sugarcane_prob": round(p_bin, 4),
            "top3_crops": top3,
            "mode_used": mode_badge,
            "model_name": model_name,
            "timeseries": feat_bundle["ts_payload"],
            "latency_sec": {
                "total": tot_sec,
                "gee_s1_s2": round(t_s1s2, 2),
                "gee_prithvi_chip": round(t_chip, 2),
                "inference": round(t_inf_sec, 3),
            },
            "mode": mode_badge,
            "use_prithvi": bool(use_prithvi),
            "sugarcane_probability": round(p_bin, 4),
            "sugarcane_threshold": round(thresh_bin, 4),
            "is_sugarcane_binary": bool(p_bin >= thresh_bin),
            "top3_classes": top3,
            "all_class_probabilities": {c: round(float(p_mc[i]), 5) for i, c in enumerate(self.classes)},
            "twdtw_nearest_crop": twdtw_nearest or pred_crop,
            "twdtw_top3": twdtw_top3,
            "phenology_series": feat_bundle["ts_payload"],
            "location": feat_bundle["location"],
            "date_range": feat_bundle["date_range"],
        }

    def fetch_precomputed_mandya_features(
        self,
        lat: float,
        lon: float,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
    ) -> dict[str, Any]:
        """Instant cloud-safe fallback using nearest pre-extracted Mandya GT field time series."""
        t0 = time.perf_counter()
        parquet_p = DEPLOY_DIR / "mandya_gt_timeseries.parquet"
        if not parquet_p.exists():
            raise FileNotFoundError(
                f"Precomputed Mandya fallback missing at {parquet_p}, and GEE credentials are not configured."
            )
        df = pd.read_parquet(parquet_p)
        d2 = (df["lat"].to_numpy(dtype=np.float64) - float(lat)) ** 2 + (
            df["lon"].to_numpy(dtype=np.float64) - float(lon)
        ) ** 2
        best_idx = int(np.argmin(d2))
        row = df.iloc[best_idx]

        windows = build_dynamic_24_windows(start_date, end_date)
        mid_doys = np.array([w[3] for w in windows], dtype=np.int32)
        mid_days = np.array([w[4] for w in windows], dtype=np.float64)

        curves: dict[str, np.ndarray] = {}
        stats: dict[str, float] = {}
        valid_counts: dict[str, int] = {}
        for idx_name in ALL_INDICES:
            arr = np.array([float(row[f"{idx_name}_t{t:02d}"]) for t in range(N_STEPS)], dtype=np.float64)
            curves[idx_name] = arr.astype(np.float32)
            valid_counts[idx_name] = N_STEPS
            for t in range(N_STEPS):
                stats[f"{idx_name}_t{t:02d}"] = float(arr[t])
            vmin, vmax = float(arr.min()), float(arr.max())
            stats[f"{idx_name}_min"] = vmin
            stats[f"{idx_name}_max"] = vmax
            stats[f"{idx_name}_mean"] = float(arr.mean())
            stats[f"{idx_name}_std"] = float(arr.std(ddof=0))
            stats[f"{idx_name}_amplitude"] = vmax - vmin
            stats[f"{idx_name}_auc"] = float(np.trapezoid(arr, x=mid_days))
            stats[f"{idx_name}_peak_doy"] = float(mid_doys[int(np.argmax(arr))])

        X_ts = np.array([[stats[col] for col in self.ts_feature_cols]], dtype=np.float32)
        X_seq = np.stack([curves[idx] for idx in ALL_INDICES], axis=-1)[None, :, :].astype(np.float32)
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
            "X_ts": X_ts,
            "X_seq": X_seq,
            "emb": None,
            "ts_payload": ts_payload,
            "location": {
                "lat": round(float(row["lat"]), 6),
                "lon": round(float(row["lon"]), 6),
                "sample_id": int(row["sample_id"]),
                "matched_gt_crop": str(row["true_crop"]),
            },
            "date_range": {"start_date": start_date, "end_date": end_date},
            "t_s1s2_sec": round(time.perf_counter() - t0, 3),
            "t_chip_sec": 0.0,
            "source": "precomputed_mandya_fallback",
        }

    def compare_all_models_from_features(
        self, feat_bundle: dict[str, Any], use_prithvi: bool = True
    ) -> list[dict[str, Any]]:
        """Score available models on cached satellite features for side-by-side comparison."""
        rows: list[dict[str, Any]] = []
        for mname in self.available_models:
            res = self.predict_from_features(feat_bundle, model_name=mname, use_prithvi=use_prithvi)
            t3 = res["top3_crops"]
            rows.append(
                {
                    "Model": mname,
                    "Pipeline": res["mode_used"],
                    "Predicted Crop": res["predicted_crop"],
                    "Sugarcane %": round(res["sugarcane_prob"] * 100.0, 2),
                    "Binary Decision": "Sugarcane" if res["is_sugarcane_binary"] else "Non-Sugarcane",
                    "Top-1 Conf %": round(t3[0]["probability"] * 100.0, 1),
                    "2nd Best Crop": f"{t3[1]['crop']} ({t3[1]['probability'] * 100:.1f}%)" if len(t3) > 1 else "",
                }
            )
        return rows

    def predict_geometry(
        self,
        geom_wgs84: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end live GEE + ML/DL/Prithvi prediction for any WGS84 Shapely geometry."""
        t0 = time.perf_counter()
        feat_bundle = self.fetch_features_for_geometry(
            geom_wgs84, start_date=start_date, end_date=end_date, fetch_prithvi=use_prithvi, progress_callback=progress_callback
        )
        if progress_callback is not None:
            progress_callback(f"Running {model_name}" + (" + Prithvi-EO-2.0-600M-TL..." if use_prithvi else " (S1 + S2)..."))
        return self.predict_from_features(
            feat_bundle, model_name=model_name, use_prithvi=use_prithvi, total_elapsed_override=time.perf_counter() - t0
        )

    def predict_gdf(
        self,
        gdf: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        max_polygons: int = 100,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Batch live GEE + Prithvi-600M prediction over an uploaded polygon GeoDataFrame (<= 100 polygons)."""
        import ee
        import geopandas as gpd
        from shapely import force_2d
        from shapely.geometry import Point
        from shapely.ops import transform as shp_transform
        from sklearn.metrics import accuracy_score, f1_score

        gee_common = _lazy_src("gee_common")
        s1s2_mod = _lazy_src("02_gee_extract_s1_s2")
        chips_mod = _lazy_src("02b_gee_extract_prithvi_chips")
        harmonize_mod = _lazy_src("01_harmonize_gt")

        def _upd(frac: float, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(min(max(frac, 0.0), 1.0), msg)

        t0 = time.perf_counter()
        self._ensure_gee()

        work_gdf = gdf.copy().reset_index(drop=True)
        if len(work_gdf) > max_polygons:
            work_gdf = work_gdf.iloc[:max_polygons].copy()

        if work_gdf.crs is None or work_gdf.crs.to_epsg() != 4326:
            work_gdf = work_gdf.to_crs("EPSG:4326")
        utm_gdf = work_gdf.to_crs(gee_common.METRIC_CRS)
        cent_utm = utm_gdf.geometry.centroid
        cent_wgs = cent_utm.to_crs("EPSG:4326")
        cx_arr = cent_utm.x.to_numpy(dtype=np.float64)
        cy_arr = cent_utm.y.to_numpy(dtype=np.float64)
        lat_arr = cent_wgs.y.to_numpy(dtype=np.float64)
        lon_arr = cent_wgs.x.to_numpy(dtype=np.float64)
        area_ha_arr = (utm_gdf.geometry.area.to_numpy(dtype=np.float64) / 10_000.0).round(3)

        gee_geoms = []
        for idx in range(len(work_gdf)):
            g = force_2d(work_gdf.geometry.iloc[idx])
            if not g.is_valid:
                g = g.make_valid()
            if g.geom_type == "Point":
                g = shp_transform(self.to_wgs.transform, Point(cx_arr[idx], cy_arr[idx]).buffer(30.0))
            gee_geoms.append(g)

        batch_gdf = gpd.GeoDataFrame({"sample_id": np.arange(len(work_gdf), dtype=int)}, geometry=gee_geoms, crs="EPSG:4326")
        windows = build_dynamic_24_windows(start_date, end_date)
        win_ts = [(w[0], w[1], w[2], w[3], w[4]) for w in windows]
        n_poly = len(batch_gdf)

        _upd(0.10, f"Querying GEE Sentinel-1 & Sentinel-2 for {n_poly} polygon(s)...")

        chunk_size = 25
        chunks = [batch_gdf.iloc[s : s + chunk_size].copy() for s in range(0, n_poly, chunk_size)]

        def _extract_s1_s2_chunk(sub_gdf: Any) -> pd.DataFrame:
            fc = s1s2_mod._gdf_to_fc(sub_gdf)
            s1_img, s1_bands = s1s2_mod.build_s1_image(win_ts, fc)
            s2_img, s2_bands = s1s2_mod.build_s2_image(win_ts, fc)
            comb_img = ee.Image.cat([s1_img, s2_img]).toFloat()
            all_b = s1_bands + s2_bands
            info = gee_common.retry_with_backoff(
                lambda: comb_img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, tileScale=4).getInfo(),
                max_retries=4, base_delay=2.0, label=f"live batch S1+S2 (n={len(sub_gdf)})",
            )
            recs: list[dict[str, Any]] = []
            for feat in info.get("features", []):
                props = feat.get("properties") or {}
                rec: dict[str, Any] = {"sample_id": int(props["sample_id"])}
                for b in all_b:
                    v = props.get(b)
                    rec[b] = float(v) if v is not None else np.nan
                recs.append(rec)
            return pd.DataFrame(recs)

        raw_parts: list[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=min(8, len(chunks))) as ex:
            for i_c, df_c in enumerate(ex.map(_extract_s1_s2_chunk, chunks)):
                raw_parts.append(df_c)
                _upd(0.10 + 0.35 * ((i_c + 1) / len(chunks)), f"Extracted S1+S2 chunk {i_c + 1}/{len(chunks)}...")

        raw_df = pd.concat(raw_parts, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
        X_ts_list: list[np.ndarray] = []
        X_seq_list: list[np.ndarray] = []
        for idx in range(n_poly):
            row_r = raw_df.iloc[idx]
            raw_dict = {
                idx_name: [None if pd.isna(row_r[f"{idx_name}_t{t:02d}"]) else float(row_r[f"{idx_name}_t{t:02d}"]) for t in range(N_STEPS)]
                for idx_name in ALL_INDICES
            }
            curves, stats, _ = _smooth_single_timeseries(raw_dict, windows)
            X_ts_list.append(np.array([stats[col] for col in self.ts_feature_cols], dtype=np.float32))
            X_seq_list.append(np.stack([curves[idx_n] for idx_n in ALL_INDICES], axis=-1).astype(np.float32))

        X_ts = np.stack(X_ts_list, axis=0)
        X_seq = np.stack(X_seq_list, axis=0)

        emb: np.ndarray | None = None
        t_chip_sec = 0.0
        if use_prithvi:
            t_c0 = time.perf_counter()
            _upd(0.50, f"Downloading {n_poly} x 32x32 6-band Sentinel-2 chips for Prithvi-600M...")
            bimonthly_wins, years, doys = build_dynamic_bimonthly_windows(start_date, end_date)
            pad_deg = 0.05
            roi_bbox = ee.Geometry.Rectangle([
                float(lon_arr.min() - pad_deg), float(lat_arr.min() - pad_deg),
                float(lon_arr.max() + pad_deg), float(lat_arr.max() + pad_deg),
            ])
            stacked_img = self._build_live_prithvi_stack(roi_bbox, bimonthly_wins)
            chips = np.empty((n_poly, 6, 6, chips_mod.CHIP_SIZE, chips_mod.CHIP_SIZE), dtype=np.int16)

            def _dl_idx(i_p: int) -> tuple[int, np.ndarray]:
                return i_p, self._fetch_single_chip_from_stack(
                    stacked_img, float(cx_arr[i_p]), float(cy_arr[i_p]), bimonthly_wins, label=f"batch chip {i_p}"
                )

            with ThreadPoolExecutor(max_workers=min(10, n_poly)) as ex:
                done_c = 0
                for i_p, ch in ex.map(_dl_idx, range(n_poly)):
                    chips[i_p] = ch
                    done_c += 1
                    _upd(0.50 + 0.30 * (done_c / n_poly), f"Downloaded Prithvi chip {done_c}/{n_poly}...")

            _upd(0.84, f"Running CUDA FP16 Prithvi-EO-2.0-600M-TL inference on {n_poly} chips...")
            t_coords = np.broadcast_to(np.stack([years, doys], axis=1)[None, :, :], (n_poly, 6, 2)).copy()
            l_coords = np.stack([lat_arr, lon_arr], axis=1).astype(np.float32)
            emb = self._compute_prithvi_embeddings(chips, t_coords, l_coords, batch_size=16)
            t_chip_sec = time.perf_counter() - t_c0

        _upd(0.92, f"Running {model_name} classification across {n_poly} polygons...")
        p_bin_arr, p_mc_arr, thresh_bin, mode_badge, _ = self._predict_batch_arrays(
            X_ts, X_seq, emb, model_name=model_name, use_prithvi=use_prithvi
        )
        pred_indices = np.argmax(p_mc_arr, axis=1)

        out_gdf = work_gdf.copy()
        out_gdf["feature_id"] = np.arange(1, n_poly + 1, dtype=int)
        out_gdf["lat"] = np.round(lat_arr, 6)
        out_gdf["lon"] = np.round(lon_arr, 6)
        out_gdf["area_ha"] = area_ha_arr
        out_gdf["predicted_crop"] = [self.classes[int(i)] for i in pred_indices]
        out_gdf["sugarcane_prob"] = np.round(p_bin_arr, 4)
        out_gdf["is_sugarcane_pred"] = (p_bin_arr >= thresh_bin).astype(int)
        out_gdf["mode_used"] = mode_badge

        top3_texts: list[str] = []
        for i in range(n_poly):
            ord_i = np.argsort(-p_mc_arr[i])[:3]
            top3_texts.append(", ".join([f"{self.classes[int(c)]} ({p_mc_arr[i, int(c)] * 100:.1f}%)" for c in ord_i]))
        out_gdf["top3_probabilities"] = top3_texts

        gt_col = detect_gt_label_column(work_gdf)
        gt_metrics: dict[str, Any] | None = None
        if gt_col is not None:
            norm_truth: list[str] = []
            valid_gt_mask = np.ones(n_poly, dtype=bool)
            for idx_r, raw_val in enumerate(work_gdf[gt_col].tolist()):
                try:
                    canon, _ = harmonize_mod.parse_crop_and_stage(str(raw_val))
                    norm_truth.append(canon)
                except Exception:
                    norm_truth.append(str(raw_val))
                    valid_gt_mask[idx_r] = False
            out_gdf["true_crop"] = norm_truth
            if valid_gt_mask.any():
                y_t = out_gdf.loc[valid_gt_mask, "true_crop"].to_numpy()
                y_p = out_gdf.loc[valid_gt_mask, "predicted_crop"].to_numpy()
                sc_t = (y_t == "Sugarcane").astype(int)
                sc_p = out_gdf.loc[valid_gt_mask, "is_sugarcane_pred"].to_numpy()
                gt_metrics = {
                    "gt_column": gt_col,
                    "n_evaluated": int(valid_gt_mask.sum()),
                    "multiclass_oa": round(float(accuracy_score(y_t, y_p)), 4),
                    "sugarcane_f1": round(float(f1_score(sc_t, sc_p, zero_division=0)), 4) if sc_t.sum() > 0 else None,
                    "sugarcane_true_count": int(sc_t.sum()),
                }

        _upd(1.0, "Batch classification complete!")
        return {
            "gdf": out_gdf,
            "mode_used": mode_badge,
            "n_polygons": n_poly,
            "gt_metrics": gt_metrics,
            "latency_sec": {"total": round(time.perf_counter() - t0, 2), "prithvi_chips_and_emb": round(t_chip_sec, 2)},
        }

    def predict_point(
        self,
        lat: float,
        lon: float,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import Point

        return self.predict_geometry(
            Point(lon, lat), start_date=start_date, end_date=end_date, use_prithvi=use_prithvi, model_name=model_name, progress_callback=progress_callback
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
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import box

        return self.predict_geometry(
            box(min_lon, min_lat, max_lon, max_lat), start_date=start_date, end_date=end_date, use_prithvi=use_prithvi, model_name=model_name, progress_callback=progress_callback
        )

    def predict_geojson(
        self,
        geojson_obj: dict[str, Any],
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        use_prithvi: bool = True,
        model_name: str = "Ensemble (LightGBM + XGBoost)",
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import shape

        gtype = geojson_obj.get("type")
        if gtype == "FeatureCollection":
            geom_dict = geojson_obj["features"][0]["geometry"]
        elif gtype == "Feature":
            geom_dict = geojson_obj["geometry"]
        else:
            geom_dict = geojson_obj
        return self.predict_geometry(
            shape(geom_dict), start_date=start_date, end_date=end_date, use_prithvi=use_prithvi, model_name=model_name, progress_callback=progress_callback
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
    parser.add_argument("--model", type=str, default="Ensemble (LightGBM + XGBoost)", choices=SUPPORTED_MODELS)
    parser.add_argument("--no-prithvi", action="store_true", help="Disable Prithvi-EO-2.0-600M-TL fusion.")
    args = parser.parse_args()

    pred = get_predictor()
    res = pred.predict_point(
        lat=args.lat, lon=args.lon, start_date=args.start_date, end_date=args.end_date, use_prithvi=not args.no_prithvi, model_name=args.model
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
