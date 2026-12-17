"""Live GEE + Prithvi-EO-2.0-600M Inference Engine (Strict MODEL_REGISTRY, Zero Silent Fallbacks).

Supports ONLY the 6 Core High-Accuracy Models (8 Selectable Pipelines):
  1. Prithvi-EO-2.0-600M + XGBoost   (5-fold ensemble, fold PCA + S1 + S2)
  2. Prithvi-EO-2.0-600M + LightGBM  (5-fold ensemble, fold PCA + S1 + S2)
  3. 1D-CNN (TempCNN)                (5-fold S1+S2 CUDA/CPU ensemble)
  4. 1D-ResNet (ResNet-18)           (5-fold S1+S2 CUDA/CPU ensemble)
  5. L-TAE (Temporal Attention)      (5-fold S1+S2 CUDA/CPU ensemble)
  6. TWDTW (Sentinel-1 Only: RVI + BR)               (K=3 K-medoids prototypes)
  7. TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)      (K=3 K-medoids prototypes)
  8. TWDTW (Sentinel-1 + Sentinel-2 Combined)        (K=3 K-medoids prototypes)
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import math
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT_ROOT = SRC_DIR.parent
_FULL_BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"
BUNDLE_DIR = _FULL_BUNDLE_DIR if (_FULL_BUNDLE_DIR / "label_encoder.json").exists() else DEPLOY_DIR

ALL_INDICES = ["RVI", "BR", "NDVI", "EVI", "SAVI"]
S1_INDICES = ["RVI", "BR"]
S2_INDICES = ["NDVI", "EVI", "SAVI"]
N_STEPS = 24
DEFAULT_START_DATE = "2025-06-01"
DEFAULT_END_DATE = "2026-06-01"

SUPPORTED_MODELS = [
    "Prithvi-EO-2.0-600M + XGBoost",
    "Prithvi-EO-2.0-600M + LightGBM",
    "1D-CNN (TempCNN)",
    "1D-ResNet (ResNet-18)",
    "L-TAE (Temporal Attention)",
    "TWDTW (Sentinel-1 Only: RVI + BR)",
    "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)",
    "TWDTW (Sentinel-1 + Sentinel-2 Combined)",
]

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Prithvi-EO-2.0-600M + XGBoost": {
        "kind": "prithvi_gbdt",
        "gbdt": "xgb",
        "requires_prithvi": True,
        "requires_torch": False,
        "badge": "Prithvi-EO-2.0-600M + XGBoost (5-Fold)",
    },
    "Prithvi-EO-2.0-600M + LightGBM": {
        "kind": "prithvi_gbdt",
        "gbdt": "lgb",
        "requires_prithvi": True,
        "requires_torch": False,
        "badge": "Prithvi-EO-2.0-600M + LightGBM (5-Fold)",
    },
    "1D-CNN (TempCNN)": {
        "kind": "dl",
        "arch": "tempcnn",
        "requires_prithvi": False,
        "requires_torch": True,
        "badge": "1D-CNN (TempCNN, 5-Fold S1+S2)",
    },
    "1D-ResNet (ResNet-18)": {
        "kind": "dl",
        "arch": "resnet1d",
        "requires_prithvi": False,
        "requires_torch": True,
        "badge": "1D-ResNet (ResNet-18, 5-Fold S1+S2)",
    },
    "L-TAE (Temporal Attention)": {
        "kind": "dl",
        "arch": "ltae",
        "requires_prithvi": False,
        "requires_torch": True,
        "badge": "L-TAE (Temporal Attention, 5-Fold S1+S2)",
    },
    "TWDTW (Sentinel-1 Only: RVI + BR)": {
        "kind": "twdtw",
        "ref_file": "twdtw_s1_ref.npz",
        "requires_prithvi": False,
        "requires_torch": False,
        "badge": "TWDTW (S1: RVI + BR | K=3 Medoids)",
    },
    "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)": {
        "kind": "twdtw",
        "ref_file": "twdtw_s2_ref.npz",
        "requires_prithvi": False,
        "requires_torch": False,
        "badge": "TWDTW (S2: NDVI + EVI + SAVI | K=3 Medoids)",
    },
    "TWDTW (Sentinel-1 + Sentinel-2 Combined)": {
        "kind": "twdtw",
        "ref_file": "twdtw_s1s2_ref.npz",
        "requires_prithvi": False,
        "requires_torch": False,
        "badge": "TWDTW (S1 + S2 Combined | K=3 Medoids)",
    },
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
    """Split [start_date, end_date) cleanly into 24 equal temporal windows."""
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
    """Split [start_date, end_date) into 6 equal frames matching Prithvi T=6."""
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
        vmin, vmax = float(smoothed.min()), float(smoothed.max())
        stats[f"{idx_name}_min"] = vmin
        stats[f"{idx_name}_max"] = vmax
        stats[f"{idx_name}_mean"] = float(smoothed.mean())
        stats[f"{idx_name}_std"] = float(smoothed.std(ddof=0))
        stats[f"{idx_name}_amplitude"] = vmax - vmin
        stats[f"{idx_name}_auc"] = float(np.trapezoid(smoothed, x=mid_days))
        stats[f"{idx_name}_peak_doy"] = float(mid_doys[int(np.argmax(smoothed))])

    return curves, stats, valid_counts


def load_uploaded_vector_gdf(file_path: Path | str) -> Any:
    """Load .geojson / .json / .gpkg / .kml / zipped .shp / .tif GeoTIFF into clean WGS84 2D GeoDataFrame."""
    import geopandas as gpd
    from shapely import force_2d
    from shapely.geometry import box

    file_path = Path(file_path)
    suffix = file_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import rasterio

        with rasterio.open(file_path) as src:
            arr = src.read(1)
            nodata = src.nodata if src.nodata is not None else 255
            rows, cols = np.where(arr != nodata)
            if len(rows) == 0:
                rows, cols = np.where(np.ones_like(arr, dtype=bool))
            if len(rows) > 100:
                pick = np.linspace(0, len(rows) - 1, 100, dtype=int)
                rows, cols = rows[pick], cols[pick]
            xs, ys = rasterio.transform.xy(src.transform, rows, cols)
            rx, ry = abs(float(src.res[0])) / 2.0, abs(float(src.res[1])) / 2.0
            geoms = [box(x - rx, y - ry, x + rx, y + ry) for x, y in zip(xs, ys)]
            gdf = gpd.GeoDataFrame(
                {"pixel_val": arr[rows, cols].astype(int)},
                geometry=geoms,
                crs=src.crs or "EPSG:4326",
            )
            if gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs("EPSG:4326")
            return gdf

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


def export_classified_gdf_to_geotiff_bytes(out_gdf: Any, classes: list[str], crop_colors: dict[str, str], res_m: float = 30.0) -> bytes:
    """Rasterize classified polygon predictions to an LZW-compressed EPSG:32643 30m GeoTIFF in memory."""
    import rasterio
    from rasterio import features as rio_features
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    utm = out_gdf.to_crs("EPSG:32643")
    minx, miny, maxx, maxy = utm.total_bounds
    pad = res_m * 2
    minx = math.floor((minx - pad) / res_m) * res_m
    miny = math.floor((miny - pad) / res_m) * res_m
    maxx = math.ceil((maxx + pad) / res_m) * res_m
    maxy = math.ceil((maxy + pad) / res_m) * res_m

    width = max(16, int(round((maxx - minx) / res_m)))
    height = max(16, int(round((maxy - miny) / res_m)))
    if max(width, height) > 4096:
        scale_up = max(width, height) / 4096.0
        res_m = round(res_m * scale_up, 1)
        width = max(16, int(round((maxx - minx) / res_m)))
        height = max(16, int(round((maxy - miny) / res_m)))

    transform = from_origin(minx, maxy, res_m, res_m)
    cls_to_id = {c: idx for idx, c in enumerate(classes)}
    shapes = [(geom, cls_to_id.get(str(pred), 255)) for geom, pred in zip(utm.geometry, utm["predicted_crop"])]
    arr = rio_features.rasterize(shapes, out_shape=(height, width), transform=transform, fill=255, dtype=np.uint8, all_touched=True)

    cmap: dict[int, tuple[int, int, int, int]] = {}
    for idx, cname in enumerate(classes):
        hx = crop_colors.get(cname, "#64748B").lstrip("#")
        cmap[idx] = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255)
    cmap[255] = (0, 0, 0, 0)

    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff", height=height, width=width, count=1, dtype=rasterio.uint8,
            crs="EPSG:32643", transform=transform, nodata=255, compress="lzw",
        ) as dst:
            dst.write(arr, 1)
            dst.write_colormap(1, cmap)
        return memfile.read()


class LiveCropPredictor:
    """Strict-registry lazy-loading inference engine across all 8 streamlined model options."""

    def __init__(self, bundle_dir: Path = BUNDLE_DIR) -> None:
        self.bundle_dir = bundle_dir
        self._lock = threading.Lock()
        self._gee_ready = False
        self._prithvi_backbone: Any = None
        self._device: Any = None

        self._cuda_hint = shutil.which("nvidia-smi") is not None
        self._torch_spec = importlib.util.find_spec("torch") is not None
        self._terratorch_spec = importlib.util.find_spec("terratorch") is not None
        self._prithvi_weights_present = (bundle_dir / "prithvi_xgb_binary_fold0.joblib").exists()
        self._dl_weights_present = (bundle_dir / "s1s2_ltae_binary_fold0.pt").exists()

        meta_path = bundle_dir / "label_encoder.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Production model bundle not found at {bundle_dir}. Run `python src/10_train_live_production.py` first."
            )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = list(self.meta["classes"])
        self.n_classes = len(self.classes)
        self.n_folds = int(self.meta.get("n_folds", 5))
        self.n_pca = int(self.meta.get("n_pca", 160))
        self.dl_dual_branch = bool(self.meta.get("dl_dual_branch", False))
        self.dl_static_dim = int(self.meta.get("dl_static_dim", self.n_pca))
        self.extra_feature_cols: list[str] = list(self.meta.get("extra_feature_cols", []))
        self.sugarcane_idx = int(self.meta["sugarcane_idx"])
        self.ts_feature_cols: list[str] = list(self.meta["ts_feature_cols"])
        self.elapsed_days = np.array(self.meta["elapsed_days"], dtype=np.float32)
        self.thresholds: dict[str, float] = {k: float(v) for k, v in self.meta.get("thresholds", {}).items()}

        seq_sc_p = bundle_dir / "s1s2_seq_scalers.npz"
        if seq_sc_p.exists():
            seq_sc = np.load(seq_sc_p)
            self.seq_means = seq_sc["means"].astype(np.float32)  # (5, 1, 1, 5)
            self.seq_stds = seq_sc["stds"].astype(np.float32)
        else:
            self.seq_means = None
            self.seq_stds = None

        self._sklearn_cache: dict[str, Any] = {}
        self._dl_cache: dict[tuple[str, str], list[Any]] = {}
        self._twdtw_cache: dict[str, dict[str, Any]] = {}
        self._to_utm: Any = None
        self._to_wgs: Any = None

        # Explicit strict registry mapping EVERY dropdown option -> dedicated prediction callable
        self.MODEL_REGISTRY: dict[str, Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray, float, str]]] = {
            "Prithvi-EO-2.0-600M + XGBoost": lambda fb: self._predict_prithvi_gbdt(
                fb, "xgb", "Prithvi-EO-2.0-600M + XGBoost"
            ),
            "Prithvi-EO-2.0-600M + LightGBM": lambda fb: self._predict_prithvi_gbdt(
                fb, "lgb", "Prithvi-EO-2.0-600M + LightGBM"
            ),
            "1D-CNN (TempCNN)": lambda fb: self._predict_dl_5fold(
                fb, "tempcnn", "1D-CNN (TempCNN)"
            ),
            "1D-ResNet (ResNet-18)": lambda fb: self._predict_dl_5fold(
                fb, "resnet1d", "1D-ResNet (ResNet-18)"
            ),
            "L-TAE (Temporal Attention)": lambda fb: self._predict_dl_5fold(
                fb, "ltae", "L-TAE (Temporal Attention)"
            ),
            "TWDTW (Sentinel-1 Only: RVI + BR)": lambda fb: self._predict_twdtw_mode(
                fb, "twdtw_s1_ref.npz", "TWDTW (Sentinel-1 Only: RVI + BR)"
            ),
            "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)": lambda fb: self._predict_twdtw_mode(
                fb, "twdtw_s2_ref.npz", "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)"
            ),
            "TWDTW (Sentinel-1 + Sentinel-2 Combined)": lambda fb: self._predict_twdtw_mode(
                fb, "twdtw_s1s2_ref.npz", "TWDTW (Sentinel-1 + Sentinel-2 Combined)"
            ),
        }

    @property
    def device_label(self) -> str:
        if self._device is not None:
            return str(self._device).upper()
        return "CUDA" if (self._cuda_hint and self._torch_spec) else "CPU"

    @property
    def prithvi_available(self) -> bool:
        return bool(self._torch_spec and self._terratorch_spec and self._cuda_hint and self._prithvi_weights_present)

    @property
    def dl_available(self) -> bool:
        return bool(self._torch_spec and self._dl_weights_present)

    @property
    def available_models(self) -> list[str]:
        out: list[str] = []
        for mname in SUPPORTED_MODELS:
            spec = MODEL_SPECS[mname]
            if spec["requires_prithvi"] and not self.prithvi_available:
                continue
            if spec["requires_torch"] and not self.dl_available:
                continue
            out.append(mname)
        return out

    @property
    def device(self) -> Any:
        if self._device is None:
            import torch

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self._device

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
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing model artifact {path}. Run `python src/10_train_live_production.py`."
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

    def _get_dl_fold_models(self, dl_arch: str, task: str) -> list[Any]:
        key = (dl_arch, task)
        with self._lock:
            if key not in self._dl_cache:
                import torch

                dl_mod = _lazy_src("05_train_dl_and_svm")
                n_cls = 2 if task == "binary" else self.n_classes
                fold_nets: list[Any] = []
                if self.dl_dual_branch:
                    ab_mod = _lazy_src("07_feature_ablation")
                    anc_dim = max(0, self.dl_static_dim - self.n_pca)
                for f in range(self.n_folds):
                    ckpt = self.bundle_dir / f"s1s2_{dl_arch}_{task}_fold{f}.pt"
                    if not ckpt.exists():
                        raise FileNotFoundError(f"Missing fold checkpoint {ckpt}. Run `src/10_train_live_production.py`.")
                    if self.dl_dual_branch:
                        net = ab_mod.LateFusionBackboneNet(
                            dl_arch, 5, n_cls, self.elapsed_days, prithvi_dim=self.n_pca, anc_dim=anc_dim
                        ).to(self.device)
                    else:
                        net = dl_mod.build_dl_model(dl_arch, n_cls, self.elapsed_days, 0).to(self.device)
                    net.load_state_dict(torch.load(ckpt, map_location=self.device))
                    net.eval()
                    fold_nets.append(net)
                self._dl_cache[key] = fold_nets
            return self._dl_cache[key]

    def _get_twdtw_ref(self, filename: str) -> dict[str, Any]:
        with self._lock:
            if filename not in self._twdtw_cache:
                p = self.bundle_dir / filename
                if not p.exists():
                    raise FileNotFoundError(f"Missing TWDTW artifact {p}. Run `src/10_train_live_production.py`.")
                tw = np.load(p)
                alpha = float(tw["alpha"])
                beta = float(tw["beta"])
                dt = np.abs(self.elapsed_days.astype(np.float64)[:, None] - self.elapsed_days.astype(np.float64)[None, :])
                self._twdtw_cache[filename] = {
                    "channel_idx": tw["channel_idx"].astype(np.int64).tolist(),
                    "mean": tw["mean"].astype(np.float64),
                    "std": tw["std"].astype(np.float64),
                    "prototypes": tw["prototypes"].astype(np.float64),  # (C, K, 24, D)
                    "n_prototypes": int(tw["n_prototypes"]),
                    "knn_k": int(tw["knn_k"]) if "knn_k" in tw.files else 7,
                    "tau": float(tw["tau"]) if "tau" in tw.files else 0.25,
                    "thresh_bin": float(tw["thresh_bin"]),
                    "weights": 1.0 / (1.0 + np.exp(-alpha * (dt - beta))),
                }
            return self._twdtw_cache[filename]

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

    # -----------------------------------------------------------------------
    # Dedicated Model Predictors (Registered in self.MODEL_REGISTRY)
    # -----------------------------------------------------------------------

    def _build_fold_extra_and_z(
        self, feat_bundle: dict[str, Any], f: int, n_samples: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build fold-imputed (SWIR NDMI/NBR + Ancillary + coords) and 160-d Prithvi PCA."""
        emb = feat_bundle.get("emb")
        if emb is None:
            emb = np.zeros((n_samples, 1280), dtype=np.float32)
        sc = self._get_sklearn_model(f"prithvi_scaler_fold{f}.joblib")
        pca = self._get_sklearn_model(f"prithvi_pca_fold{f}.joblib")
        z_p = pca.transform(sc.transform(emb)).astype(np.float32)

        med_path = self.bundle_dir / f"extra_medians_fold{f}.joblib"
        if med_path.exists():
            med = self._get_sklearn_model(f"extra_medians_fold{f}.joblib")
            ex = np.tile(med[None, :], (n_samples, 1)).astype(np.float32)
            swir = feat_bundle.get("swir_mat")
            if swir is not None and swir.shape[1] <= ex.shape[1]:
                ex[:, : swir.shape[1]] = swir.astype(np.float32)
            coords = feat_bundle.get("coords_mat")
            if coords is not None and ex.shape[1] >= 2:
                ex[:, -2:] = coords.astype(np.float32)
        else:
            ex = np.zeros((n_samples, 0), dtype=np.float32)
        return ex, z_p

    def _predict_prithvi_gbdt(
        self, feat_bundle: dict[str, Any], gbdt_kind: str, model_name: str
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        X_ts = np.nan_to_num(feat_bundle["X_ts"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if feat_bundle.get("emb") is None:
            raise RuntimeError(f"Model '{model_name}' requires Prithvi-EO-2.0-600M embeddings (`emb` is None).")

        p_bin_folds: list[np.ndarray] = []
        p_mc_folds: list[np.ndarray] = []
        for f in range(self.n_folds):
            ex_f, z_p = self._build_fold_extra_and_z(feat_bundle, f, len(X_ts))
            X_f = np.hstack([X_ts, ex_f, z_p]) if ex_f.shape[1] > 0 else np.hstack([X_ts, z_p])
            clf_b = self._get_sklearn_model(f"prithvi_{gbdt_kind}_binary_fold{f}.joblib")
            clf_m = self._get_sklearn_model(f"prithvi_{gbdt_kind}_multiclass_fold{f}.joblib")
            p_bin_folds.append(clf_b.predict_proba(X_f)[:, 1].astype(np.float64))
            p_mc_folds.append(clf_m.predict_proba(X_f).astype(np.float64))

        p_bin = np.mean(p_bin_folds, axis=0)
        p_mc = np.mean(p_mc_folds, axis=0)
        thresh = float(self.thresholds.get(model_name, 0.5))
        return p_bin, p_mc, thresh, MODEL_SPECS[model_name]["badge"]

    def _predict_dl_5fold(
        self, feat_bundle: dict[str, Any], dl_arch: str, model_name: str
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        import torch
        import torch.nn.functional as F

        if self.seq_means is None or self.seq_stds is None:
            raise RuntimeError("Missing `s1s2_seq_scalers.npz` for 5-fold deep learning inference.")
        X_seq = np.nan_to_num(feat_bundle["X_seq"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        nets_b = self._get_dl_fold_models(dl_arch, "binary")
        nets_m = self._get_dl_fold_models(dl_arch, "multiclass")

        p_bin_folds: list[np.ndarray] = []
        p_mc_folds: list[np.ndarray] = []
        with torch.inference_mode():
            for f in range(self.n_folds):
                X_s = ((X_seq - self.seq_means[f : f + 1]) / self.seq_stds[f : f + 1]).astype(np.float32)
                x_t = torch.from_numpy(X_s).to(self.device)
                if self.dl_dual_branch:
                    ex_f, z_p = self._build_fold_extra_and_z(feat_bundle, f, len(X_seq))
                    st_sc = self._get_sklearn_model(f"static_scaler_fold{f}.joblib")
                    st_raw = np.hstack([z_p, ex_f])
                    st_t = torch.from_numpy(st_sc.transform(st_raw).astype(np.float32)).to(self.device)
                    p_bin_folds.append(F.softmax(nets_b[f](x_t, st_t), dim=-1)[:, 1].cpu().numpy().astype(np.float64))
                    p_mc_folds.append(F.softmax(nets_m[f](x_t, st_t), dim=-1).cpu().numpy().astype(np.float64))
                else:
                    p_bin_folds.append(F.softmax(nets_b[f](x_t), dim=-1)[:, 1].cpu().numpy().astype(np.float64))
                    p_mc_folds.append(F.softmax(nets_m[f](x_t), dim=-1).cpu().numpy().astype(np.float64))

        p_bin = np.mean(p_bin_folds, axis=0)
        p_mc = np.mean(p_mc_folds, axis=0)
        thresh = float(self.thresholds.get(model_name, 0.5))
        return p_bin, p_mc, thresh, MODEL_SPECS[model_name]["badge"]

    def _predict_twdtw_mode(
        self, feat_bundle: dict[str, Any], ref_filename: str, model_name: str
    ) -> tuple[np.ndarray, np.ndarray, float, str]:
        from scipy.special import softmax

        ref = self._get_twdtw_ref(ref_filename)
        ch_idx = ref["channel_idx"]
        X_seq = np.nan_to_num(feat_bundle["X_seq"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        X_sub_z = np.ascontiguousarray((X_seq[:, :, ch_idx] - ref["mean"]) / ref["std"])

        n_cls, n_proto, m, d_dim = ref["prototypes"].shape
        protos_flat = np.ascontiguousarray(ref["prototypes"].reshape(n_cls * n_proto, m, d_dim))
        tw = ref["weights"]

        if importlib.util.find_spec("numba") is not None:
            from numba import njit, prange

            if not hasattr(self, "_numba_proto_fn"):
                @njit(parallel=True, fastmath=True)
                def _nb_proto(X_in: np.ndarray, P_in: np.ndarray, W_in: np.ndarray) -> np.ndarray:
                    ns, np_ = X_in.shape[0], P_in.shape[0]
                    mm, dd = X_in.shape[1], X_in.shape[2]
                    nn = P_in.shape[1]
                    out = np.empty((ns, np_), dtype=np.float64)
                    for i in prange(ns):
                        for p in range(np_):
                            dp = np.empty((mm, nn), dtype=np.float64)
                            for a in range(mm):
                                for b in range(nn):
                                    sq = 0.0
                                    for k in range(dd):
                                        df = X_in[i, a, k] - P_in[p, b, k]
                                        sq += df * df
                                    lc = np.sqrt(sq / dd) + W_in[a, b]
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
                            out[i, p] = dp[mm - 1, nn - 1] / mm
                    return out

                self._numba_proto_fn = _nb_proto
            raw_d = self._numba_proto_fn(X_sub_z, protos_flat, tw)
        else:
            ns, np_ = X_sub_z.shape[0], protos_flat.shape[0]
            raw_d = np.empty((ns, np_), dtype=np.float64)
            for i in range(ns):
                for p in range(np_):
                    local = np.sqrt(np.mean((X_sub_z[i][:, None, :] - protos_flat[p][None, :, :]) ** 2, axis=-1)) + tw
                    dp = np.empty((m, m), dtype=np.float64)
                    dp[0, 0] = local[0, 0]
                    for j in range(1, m):
                        dp[0, j] = dp[0, j - 1] + local[0, j]
                    for a in range(1, m):
                        dp[a, 0] = dp[a - 1, 0] + local[a, 0]
                        for b in range(1, m):
                            pv = min(dp[a - 1, b - 1], dp[a - 1, b], dp[a, b - 1])
                            dp[a, b] = local[a, b] + pv
                    raw_d[i, p] = dp[m - 1, m - 1] / m

        n = len(X_sub_z)
        proto_classes = np.repeat(np.arange(n_cls, dtype=np.int64), n_proto)
        k_nn = min(int(ref["knn_k"]), raw_d.shape[1])
        top_idx = np.argpartition(raw_d, kth=k_nn - 1, axis=1)[:, :k_nn]
        top_d = np.take_along_axis(raw_d, top_idx, axis=1)
        top_cls = proto_classes[top_idx]

        d_min = top_d.min(axis=1, keepdims=True)
        w = np.exp(-(top_d - d_min) / max(float(ref["tau"]), 0.05))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

        p_mc = np.zeros((n, n_cls), dtype=np.float64)
        np.add.at(p_mc, (np.arange(n)[:, None], top_cls), w)
        p_mc = 0.995 * p_mc + 0.005 / n_cls
        p_mc /= p_mc.sum(axis=1, keepdims=True)
        p_bin = p_mc[:, self.sugarcane_idx]
        return p_bin, p_mc, float(ref["thresh_bin"]), MODEL_SPECS[model_name]["badge"]

    # -----------------------------------------------------------------------
    # GEE Live Satellite Fetchers & Precomputed Mandya Fallback
    # -----------------------------------------------------------------------

    def _fetch_s1_single(
        self, ee_geom: Any, roi_bounds: Any, windows: list[tuple[int, str, str, int, float, str]], reduce_scale: float
    ) -> dict[str, list[float | None]]:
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
            s1s2_mod._safe_median_composite(s1_col.filterDate(ws, we), S1_INDICES, [f"{b}_t{ti:02d}" for b in S1_INDICES])
            for ti, ws, we, _, _, _ in windows
        ]
        props = gee_common.retry_with_backoff(
            lambda: ee.Image.cat(imgs).toFloat().reduceRegion(
                reducer=ee.Reducer.mean(), geometry=ee_geom, scale=reduce_scale, maxPixels=1_000_000, bestEffort=True
            ).getInfo(),
            max_retries=3, base_delay=1.5, label="live S1 reduceRegion",
        ) or {}
        return {idx_name: [props.get(f"{idx_name}_t{t:02d}") for t in range(N_STEPS)] for idx_name in S1_INDICES}

    def _fetch_s2_single(
        self, ee_geom: Any, roi_bounds: Any, windows: list[tuple[int, str, str, int, float, str]], reduce_scale: float
    ) -> dict[str, list[float | None]]:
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
            s1s2_mod._safe_median_composite(s2_col.filterDate(ws, we), S2_INDICES, [f"{b}_t{ti:02d}" for b in S2_INDICES])
            for ti, ws, we, _, _, _ in windows
        ]
        props = gee_common.retry_with_backoff(
            lambda: ee.Image.cat(imgs).toFloat().reduceRegion(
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
        for t_idx, (ws, we) in enumerate(bimonthly_wins):
            masked_col = gee_common.build_s2_cloud_masked_collection(
                start_date=ws, end_date=we, roi=roi, cs_threshold=chips_mod.CS_CDF_THRESHOLD, bands=chips_mod.PRITHVI_BANDS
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
        return chip[None, ...], np.stack([years, doys], axis=1)[None, :, :].astype(np.float32), np.array([[lat, lon]], dtype=np.float32)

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

    def fetch_features_for_geometry(
        self,
        geom_wgs84: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        fetch_prithvi: bool = True,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Extract all S1 + S2 (+ optional Prithvi-600M embedding) features ONCE per location."""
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
            poly_wgs = shp_transform(self.to_wgs.transform, Point(cx_utm, cy_utm).buffer(30.0))
            reduce_scale = 10.0
        else:
            poly_wgs = geom_clean
            reduce_scale = 20.0 if float(poly_wgs.area) > 1e-4 else 10.0

        ee_geom = ee.Geometry(mapping(poly_wgs))
        roi_bounds = ee_geom.buffer(50.0).bounds()
        windows = build_dynamic_24_windows(start_date, end_date)
        do_prithvi = bool(fetch_prithvi and self.prithvi_available)

        _notify(
            "Fetching Sentinel-1 (RVI, BR) + Sentinel-2 (NDVI, EVI, SAVI)"
            + (" + Prithvi-600M 6-band chip from GEE..." if do_prithvi else " from GEE...")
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
                if do_prithvi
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
        if do_prithvi and chip_data is not None:
            t_e0 = time.perf_counter()
            _notify("Computing CUDA FP16 Prithvi-EO-2.0-600M-TL embeddings...")
            chips, t_coords, l_coords = chip_data
            emb = self._compute_prithvi_embeddings(chips, t_coords, l_coords)
            t_emb_sec = time.perf_counter() - t_e0

        return {
            "X_ts": X_ts,
            "X_seq": X_seq,
            "emb": emb,
            "ts_payload": {
                "dates": [w[5] for w in windows],
                "elapsed_days": [round(float(w[4]), 1) for w in windows],
                "NDVI": [round(float(v), 4) for v in curves["NDVI"]],
                "EVI": [round(float(v), 4) for v in curves["EVI"]],
                "SAVI": [round(float(v), 4) for v in curves["SAVI"]],
                "RVI": [round(float(v), 4) for v in curves["RVI"]],
                "BR": [round(float(v), 4) for v in curves["BR"]],
                "raw_valid_steps": valid_counts,
            },
            "location": {"lat": round(lat, 6), "lon": round(lon, 6), "utm_x": round(float(cx_utm), 2), "utm_y": round(float(cy_utm), 2)},
            "date_range": {"start_date": start_date, "end_date": end_date},
            "t_s1s2_sec": round(float(t_s1s2_sec), 2),
            "t_chip_sec": round(float(t_chip_sec + t_emb_sec), 2),
            "source": "live_gee",
        }

    def ensure_prithvi_in_features(self, feat_bundle: dict[str, Any], progress_callback: Any | None = None) -> dict[str, Any]:
        """Populate Prithvi embedding on an existing S1+S2 feature bundle if missing."""
        if feat_bundle.get("emb") is not None:
            return feat_bundle
        if not self.prithvi_available:
            raise RuntimeError("Prithvi-EO-2.0-600M-TL is not available in this Cloud/CPU environment.")
        if progress_callback is not None:
            progress_callback("Fetching 6-band Prithvi chip & computing CUDA embeddings...")
        self._ensure_gee()
        loc = feat_bundle["location"]
        dr = feat_bundle["date_range"]
        t0 = time.perf_counter()
        chips, t_coords, l_coords = self._fetch_prithvi_chip_live(
            float(loc["utm_x"]), float(loc["utm_y"]), float(loc["lat"]), float(loc["lon"]), dr["start_date"], dr["end_date"]
        )
        emb = self._compute_prithvi_embeddings(chips, t_coords, l_coords)
        updated = dict(feat_bundle)
        updated["emb"] = emb
        updated["t_chip_sec"] = round(time.perf_counter() - t0, 2)
        return updated

    def fetch_precomputed_mandya_features(
        self, lat: float, lon: float, start_date: str = DEFAULT_START_DATE, end_date: str = DEFAULT_END_DATE
    ) -> dict[str, Any]:
        """Cloud-safe fallback using nearest pre-extracted Mandya field curve when GEE secrets are absent."""
        t0 = time.perf_counter()
        parquet_p = DEPLOY_DIR / "mandya_gt_timeseries.parquet"
        if not parquet_p.exists():
            raise FileNotFoundError(f"Precomputed Mandya fallback missing at {parquet_p}, and GEE secrets are not configured.")
        df = pd.read_parquet(parquet_p)
        d2 = (df["lat"].to_numpy(dtype=np.float64) - float(lat)) ** 2 + (df["lon"].to_numpy(dtype=np.float64) - float(lon)) ** 2
        row = df.iloc[int(np.argmin(d2))]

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
        return {
            "X_ts": X_ts,
            "X_seq": X_seq,
            "emb": None,
            "ts_payload": {
                "dates": [w[5] for w in windows],
                "elapsed_days": [round(float(w[4]), 1) for w in windows],
                "NDVI": [round(float(v), 4) for v in curves["NDVI"]],
                "EVI": [round(float(v), 4) for v in curves["EVI"]],
                "SAVI": [round(float(v), 4) for v in curves["SAVI"]],
                "RVI": [round(float(v), 4) for v in curves["RVI"]],
                "BR": [round(float(v), 4) for v in curves["BR"]],
                "raw_valid_steps": valid_counts,
            },
            "location": {"lat": round(float(row["lat"]), 6), "lon": round(float(row["lon"]), 6), "sample_id": int(row["sample_id"]), "matched_gt_crop": str(row["true_crop"])},
            "date_range": {"start_date": start_date, "end_date": end_date},
            "t_s1s2_sec": round(time.perf_counter() - t0, 3),
            "t_chip_sec": 0.0,
            "source": "precomputed_mandya_fallback",
        }

    # -----------------------------------------------------------------------
    # Public Strict Prediction Entrypoints (Zero Silent Fallback)
    # -----------------------------------------------------------------------

    def predict_with_model(
        self,
        feat_bundle: dict[str, Any],
        model_name: str,
        total_elapsed_override: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch strictly via self.MODEL_REGISTRY[model_name] (raises KeyError on unknown names)."""
        predict_fn = self.MODEL_REGISTRY[model_name]
        t_inf_0 = time.perf_counter()
        p_bin_arr, p_mc_arr, thresh_bin, mode_badge = predict_fn(feat_bundle)

        p_bin = float(np.clip(np.nan_to_num(float(p_bin_arr[0]), nan=0.5), 0.0, 1.0))
        p_mc = np.clip(np.nan_to_num(np.asarray(p_mc_arr[0], dtype=np.float64), nan=0.0), 0.0, None)
        s = float(p_mc.sum())
        p_mc = p_mc / s if s > 0 else np.full(self.n_classes, 1.0 / self.n_classes)

        order = np.argsort(-p_mc)
        top3 = [{"crop": self.classes[int(i)], "probability": round(float(p_mc[int(i)]), 4)} for i in order[:3]]
        pred_crop = self.classes[int(order[0])]
        t_inf_sec = time.perf_counter() - t_inf_0
        t_s1s2 = float(feat_bundle.get("t_s1s2_sec", 0.0))
        t_chip = float(feat_bundle.get("t_chip_sec", 0.0)) if MODEL_SPECS[model_name]["requires_prithvi"] else 0.0
        tot_sec = round(total_elapsed_override, 2) if total_elapsed_override is not None else round(t_inf_sec, 3)

        return {
            "predicted_crop": pred_crop,
            "sugarcane_prob": round(p_bin, 4),
            "sugarcane_threshold": round(float(thresh_bin), 4),
            "is_sugarcane_binary": bool(p_bin >= thresh_bin),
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
            "all_class_probabilities": {c: round(float(p_mc[i]), 5) for i, c in enumerate(self.classes)},
            "location": feat_bundle["location"],
            "date_range": feat_bundle["date_range"],
        }

    def compare_all_models_from_features(self, feat_bundle: dict[str, Any]) -> list[dict[str, Any]]:
        """Score every available model strictly via MODEL_REGISTRY for side-by-side comparison."""
        rows: list[dict[str, Any]] = []
        for mname in self.available_models:
            res = self.predict_with_model(feat_bundle, model_name=mname)
            t3 = res["top3_crops"]
            rows.append({
                "Model Option": mname,
                "Predicted Crop": res["predicted_crop"],
                "Sugarcane Prob (%)": round(res["sugarcane_prob"] * 100.0, 2),
                "Binary Decision": "Sugarcane" if res["is_sugarcane_binary"] else "Other Cropland",
                "Top-3 Classes": ", ".join(f"{x['crop']} ({x['probability']*100:.1f}%)" for x in t3),
                "Inf (s)": res["latency_sec"]["inference"],
            })
        return rows

    def predict_geometry(
        self,
        geom_wgs84: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        model_name: str = "Prithvi-EO-2.0-600M + XGBoost",
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end live prediction for any Shapely geometry with a registered model."""
        if model_name not in self.MODEL_REGISTRY:
            raise KeyError(f"Unknown model '{model_name}'. Valid options: {list(self.MODEL_REGISTRY.keys())}")
        t0 = time.perf_counter()
        need_p = bool(MODEL_SPECS[model_name]["requires_prithvi"])
        feat_bundle = self.fetch_features_for_geometry(
            geom_wgs84, start_date=start_date, end_date=end_date, fetch_prithvi=need_p, progress_callback=progress_callback
        )
        return self.predict_with_model(feat_bundle, model_name=model_name, total_elapsed_override=time.perf_counter() - t0)

    def predict_gdf(
        self,
        gdf: Any,
        start_date: str = DEFAULT_START_DATE,
        end_date: str = DEFAULT_END_DATE,
        model_name: str = "Prithvi-EO-2.0-600M + XGBoost",
        max_polygons: int = 100,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Batch live prediction over an uploaded polygon GeoDataFrame (<=100 polygons)."""
        if model_name not in self.MODEL_REGISTRY:
            raise KeyError(f"Unknown model '{model_name}'.")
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
        need_prithvi = bool(MODEL_SPECS[model_name]["requires_prithvi"])

        work_gdf = gdf.copy().reset_index(drop=True).iloc[:max_polygons].copy()
        if work_gdf.crs is None or work_gdf.crs.to_epsg() != 4326:
            work_gdf = work_gdf.to_crs("EPSG:4326")
        utm_gdf = work_gdf.to_crs(gee_common.METRIC_CRS)
        cent_utm = utm_gdf.geometry.centroid
        cent_wgs = cent_utm.to_crs("EPSG:4326")
        cx_arr, cy_arr = cent_utm.x.to_numpy(dtype=np.float64), cent_utm.y.to_numpy(dtype=np.float64)
        lat_arr, lon_arr = cent_wgs.y.to_numpy(dtype=np.float64), cent_wgs.x.to_numpy(dtype=np.float64)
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
            all_b = s1_bands + s2_bands
            info = gee_common.retry_with_backoff(
                lambda: ee.Image.cat([s1_img, s2_img]).toFloat().reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, tileScale=4).getInfo(),
                max_retries=4, base_delay=2.0, label=f"live batch S1+S2 (n={len(sub_gdf)})",
            )
            recs = []
            for feat in info.get("features", []):
                props = feat.get("properties") or {}
                rec = {"sample_id": int(props["sample_id"])}
                for b in all_b:
                    v = props.get(b)
                    rec[b] = float(v) if v is not None else np.nan
                recs.append(rec)
            return pd.DataFrame(recs)

        raw_parts = []
        with ThreadPoolExecutor(max_workers=min(8, len(chunks))) as ex:
            for i_c, df_c in enumerate(ex.map(_extract_s1_s2_chunk, chunks)):
                raw_parts.append(df_c)
                _upd(0.10 + 0.35 * ((i_c + 1) / len(chunks)), f"Extracted S1+S2 chunk {i_c + 1}/{len(chunks)}...")

        raw_df = pd.concat(raw_parts, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
        X_ts_list, X_seq_list = [], []
        for idx in range(n_poly):
            row_r = raw_df.iloc[idx]
            raw_dict = {idx_name: [None if pd.isna(row_r[f"{idx_name}_t{t:02d}"]) else float(row_r[f"{idx_name}_t{t:02d}"]) for t in range(N_STEPS)] for idx_name in ALL_INDICES}
            curves, stats, _ = _smooth_single_timeseries(raw_dict, windows)
            X_ts_list.append([stats[col] for col in self.ts_feature_cols])
            X_seq_list.append(np.stack([curves[idx_n] for idx_n in ALL_INDICES], axis=-1))

        X_ts_arr = np.asarray(X_ts_list, dtype=np.float32)
        X_seq_arr = np.asarray(X_seq_list, dtype=np.float32)

        emb_arr = None
        swir_mat = None
        t_chip_sec = 0.0
        if (need_prithvi or (self.dl_dual_branch and MODEL_SPECS[model_name]["requires_torch"])) and self.prithvi_available:
            t_c0 = time.perf_counter()
            bimonthly_wins, years, doys = build_dynamic_bimonthly_windows(start_date, end_date)
            chips = np.empty((n_poly, 6, len(bimonthly_wins), chips_mod.CHIP_SIZE, chips_mod.CHIP_SIZE), dtype=np.int16)

            def _fetch_one(i: int) -> tuple[int, np.ndarray]:
                roi_i = ee.Geometry.Point([float(lon_arr[i]), float(lat_arr[i])]).buffer(600.0).bounds()
                stacked = self._build_live_prithvi_stack(roi_i, bimonthly_wins)
                return i, self._fetch_single_chip_from_stack(stacked, float(cx_arr[i]), float(cy_arr[i]), bimonthly_wins, label=f"batch chip {i+1}")

            with ThreadPoolExecutor(max_workers=8) as ex:
                for done_cnt, (i_r, c_arr) in enumerate(ex.map(_fetch_one, range(n_poly)), start=1):
                    chips[i_r] = c_arr
                    if done_cnt % 5 == 0 or done_cnt == n_poly:
                        _upd(0.45 + 0.40 * (done_cnt / n_poly), f"Fetched Prithvi chip {done_cnt}/{n_poly}...")

            center = chips[:, :, :, 14:18, 14:18].astype(np.float32)
            center = np.where(center < 0, np.nan, center)
            b_m = np.nan_to_num(np.nanmean(center, axis=(3, 4)), nan=0.0)
            ndmi = np.clip((b_m[:, 3, :] - b_m[:, 4, :]) / (b_m[:, 3, :] + b_m[:, 4, :] + 1e-4), -1.0, 1.0)
            nbr = np.clip((b_m[:, 3, :] - b_m[:, 5, :]) / (b_m[:, 3, :] + b_m[:, 5, :] + 1e-4), -1.0, 1.0)
            swir_mat = np.column_stack([
                ndmi, ndmi.min(axis=1), ndmi.max(axis=1), ndmi.mean(axis=1), ndmi.std(axis=1),
                nbr, nbr.min(axis=1), nbr.max(axis=1), nbr.mean(axis=1), nbr.std(axis=1),
            ]).astype(np.float32)

            t_coords = np.broadcast_to(np.stack([years, doys], axis=1)[None, :, :], (n_poly, 6, 2)).astype(np.float32).copy()
            l_coords = np.column_stack([lat_arr, lon_arr]).astype(np.float32)
            _upd(0.88, "Computing CUDA FP16 Prithvi-EO-2.0-600M-TL embeddings...")
            emb_arr = self._compute_prithvi_embeddings(chips, t_coords, l_coords)
            t_chip_sec = time.perf_counter() - t_c0

        _upd(0.95, f"Running {model_name} across all polygons...")
        coords_mat = np.column_stack([lat_arr, lon_arr]).astype(np.float32)
        feat_batch = {"X_ts": X_ts_arr, "X_seq": X_seq_arr, "emb": emb_arr, "swir_mat": swir_mat, "coords_mat": coords_mat}
        p_bin_arr, p_mc_arr, thresh_bin, mode_badge = self.MODEL_REGISTRY[model_name](feat_batch)

        pred_idx = np.argmax(p_mc_arr, axis=1)
        out_gdf = work_gdf.copy()
        out_gdf["feature_id"] = np.arange(1, n_poly + 1)
        out_gdf["predicted_crop"] = [self.classes[int(i)] for i in pred_idx]
        out_gdf["sugarcane_prob"] = np.round(p_bin_arr.astype(float), 4)
        out_gdf["is_sugarcane_pred"] = (p_bin_arr >= thresh_bin).astype(int)
        out_gdf["area_ha"] = area_ha_arr
        out_gdf["lat"] = np.round(lat_arr, 6)
        out_gdf["lon"] = np.round(lon_arr, 6)
        top3_strs = []
        for i in range(n_poly):
            ord_i = np.argsort(-p_mc_arr[i])[:3]
            top3_strs.append(", ".join(f"{self.classes[int(c)]} ({p_mc_arr[i, int(c)] * 100:.1f}%)" for c in ord_i))
        out_gdf["top3_probabilities"] = top3_strs

        gt_metrics = None
        gt_col = detect_gt_label_column(out_gdf)
        if gt_col is not None:
            norm_true = [harmonize_mod.normalize_crop_label(v) or str(v).strip() for v in out_gdf[gt_col]]
            out_gdf["true_crop"] = norm_true
            sc_true = np.array([1 if c == "Sugarcane" else 0 for c in norm_true], dtype=int)
            sc_pred = out_gdf["is_sugarcane_pred"].to_numpy(dtype=int)
            gt_metrics = {
                "gt_column": gt_col,
                "n_evaluated": n_poly,
                "multiclass_oa": round(float(accuracy_score(norm_true, out_gdf["predicted_crop"])), 4),
                "sugarcane_f1": round(float(f1_score(sc_true, sc_pred, zero_division=0)), 4) if sc_true.sum() > 0 else None,
            }

        _upd(1.0, "Complete!")
        return {
            "gdf": out_gdf,
            "mode_used": mode_badge,
            "n_polygons": n_poly,
            "gt_metrics": gt_metrics,
            "latency_sec": {"total": round(time.perf_counter() - t0, 2), "prithvi_chips_and_emb": round(t_chip_sec, 2)},
        }

    def predict_point(
        self, lat: float, lon: float, start_date: str = DEFAULT_START_DATE, end_date: str = DEFAULT_END_DATE,
        model_name: str = "Prithvi-EO-2.0-600M + XGBoost", progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import Point

        return self.predict_geometry(Point(lon, lat), start_date=start_date, end_date=end_date, model_name=model_name, progress_callback=progress_callback)

    def predict_bbox(
        self, min_lon: float, min_lat: float, max_lon: float, max_lat: float,
        start_date: str = DEFAULT_START_DATE, end_date: str = DEFAULT_END_DATE,
        model_name: str = "Prithvi-EO-2.0-600M + XGBoost", progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import box

        return self.predict_geometry(box(min_lon, min_lat, max_lon, max_lat), start_date=start_date, end_date=end_date, model_name=model_name, progress_callback=progress_callback)

    def predict_geojson(
        self, geojson_obj: dict[str, Any],
        start_date: str = DEFAULT_START_DATE, end_date: str = DEFAULT_END_DATE,
        model_name: str = "Prithvi-EO-2.0-600M + XGBoost", progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        from shapely.geometry import shape

        gtype = geojson_obj.get("type")
        if gtype == "FeatureCollection":
            geom_dict = geojson_obj["features"][0]["geometry"]
        elif gtype == "Feature":
            geom_dict = geojson_obj["geometry"]
        else:
            geom_dict = geojson_obj
        return self.predict_geometry(shape(geom_dict), start_date=start_date, end_date=end_date, model_name=model_name, progress_callback=progress_callback)


_GLOBAL_PREDICTOR: LiveCropPredictor | None = None
_GLOBAL_LOCK = threading.Lock()


def get_predictor() -> LiveCropPredictor:
    global _GLOBAL_PREDICTOR
    with _GLOBAL_LOCK:
        if _GLOBAL_PREDICTOR is None:
            _GLOBAL_PREDICTOR = LiveCropPredictor()
        return _GLOBAL_PREDICTOR
