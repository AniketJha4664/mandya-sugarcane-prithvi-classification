"""Mandya & Karnataka Geo-AI Command Center — High-Speed WebGL + Fragment Streamlit App.

Run locally:
  streamlit run app/streamlit_app.py

Optimizations:
  - Lazy ML/DL/Prithvi/GEE loading (<2s cold app boot)
  - WebGL 60-FPS Plotly scatter_map for all 3,971 Mandya classified points
  - @st.fragment partial reruns per tab (zero full-page reloads on filter/model switch)
  - Instant <0.2s local re-prediction across all 10 models on cached satellite features
  - Web-optimized WebP map previews (<250 KB) with 300-DPI PNG download buttons
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

live_mod = importlib.import_module("live_inference")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
DEPLOY_DIR = PROJECT_ROOT / "deploy_assets"
BUNDLE_DIR = live_mod.BUNDLE_DIR
TEST_20_GPKG = PROCESSED_DIR / "test_gt_20pct.gpkg"
MANDYA_ALL_MODELS_PARQUET = DEPLOY_DIR / "mandya_all_models_predictions.parquet"
MANDYA_PTS_PARQUET = METRICS_DIR / "mandya_points_predictions.parquet"
DISTRICT_SHP = RAW_DIR / "District Boundary" / "District.shp"
CLOUD_MODE_MSG = "Cloud CPU Mode: LightGBM, XGBoost, and TWDTW (S1/S2/S1+S2) active; enable local GPU for Prithvi-600M / CUDA DL"

MODEL_KEY_MAP = {
    "Prithvi-EO-2.0-600M + XGBoost": "prithvi_xgb",
    "Prithvi-EO-2.0-600M + LightGBM": "prithvi_lgbm",
    "1D-CNN (TempCNN)": "tempcnn",
    "1D-ResNet (ResNet-18)": "resnet1d",
    "L-TAE (Temporal Attention)": "ltae",
    "TWDTW (Sentinel-1 Only: RVI + BR)": "twdtw_s1",
    "TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)": "twdtw_s2",
    "TWDTW (Sentinel-1 + Sentinel-2 Combined)": "twdtw_s1s2",
}

st.set_page_config(
    page_title="Mandya Geo-AI Command Center",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Jewel-Tone Geo-AI Color Palette (consistent across WebGL maps, KPI badges, and Plotly charts)
CROP_BADGE_COLORS = {
    "Sugarcane": "#00C853",      # Electric Emerald
    "Paddy": "#FFB300",          # Solar Gold
    "Maize": "#2979FF",          # Cobalt Blue
    "Ragi": "#E91E63",           # Vivid Magenta
    "Coconut": "#00BFA5",        # Bright Teal
    "Cotton": "#7C4DFF",         # Royal Violet
    "Sorghum": "#FF6D00",        # Tangerine
    "Cowpea": "#00B8D4",         # Electric Cyan
    "Chilli": "#FF1744",         # Crimson
    "Other Cropland": "#4F46E5", # Deep Indigo (Binary Non-Sugarcane)
    "Soyabean": "#14B8A6",
    "Groundnut": "#FACC15",
    "Bengalgram": "#F43F5E",
    "Sunflower": "#EAB308",
    "Bajra": "#D946EF",
    "Wheat": "#F59E0B",
    "Ginger": "#EC4899",
    "Tobacco": "#92400E",
    "Arecanut": "#059669",
    "Greengram": "#2DD4BF",
    "Urad": "#6366F1",
    "Tur": "#FB7185",
    "Mixed": "#84CC16",
    "Others": "#64748B",
    "Fallow": "#475569",
}

# Geo-AI Command Center CSS: Space Grotesk + Plus Jakarta Sans + JetBrains Mono
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

    html, body, [class*="css"], .stApp, p, span, label, div {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, h4, .hero-title, .card-title {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #0F172A;
    }
    code, .mono, .kpi-value, .status-pill, .active-badge {
        font-family: 'JetBrains Mono', monospace !important;
    }
    .stApp {
        background-color: #F1F5F9;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2.5rem;
        max-width: 1480px;
    }

    /* Deep Midnight Slate-Teal Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071923 0%, #0D2F3F 100%) !important;
        border-right: 1px solid rgba(16, 185, 129, 0.25);
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] div,
    section[data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #0F172A !important;
    }
    .sidebar-glass-card {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 12px;
        padding: 12px 14px;
        margin-top: 10px;
        color: #F8FAFC !important;
        font-size: 0.80rem;
        line-height: 1.55;
    }
    .sidebar-accent {
        color: #10B981 !important;
        font-weight: 700;
    }

    /* Dramatic Multi-Stop Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #061A23 0%, #065F46 48%, #0284C7 100%);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 18px;
        color: #FFFFFF !important;
        box-shadow: 0 18px 38px -14px rgba(6, 26, 35, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }
    .hero-title {
        font-size: 1.90rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #FFFFFF !important;
        margin: 0 0 6px 0;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        font-weight: 400;
        color: rgba(248, 250, 252, 0.90) !important;
        margin: 0 0 14px 0;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 10px; }
    .status-pill {
        display: inline-flex; align-items: center; gap: 7px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.28);
        backdrop-filter: blur(8px);
        padding: 6px 13px; border-radius: 999px;
        font-size: 0.76rem; font-weight: 700; color: #FFFFFF !important;
    }
    .dot-emerald { width: 8px; height: 8px; border-radius: 50%; background: #00C853; box-shadow: 0 0 8px #00C853; display: inline-block; }
    .dot-cyan    { width: 8px; height: 8px; border-radius: 50%; background: #00B8D4; box-shadow: 0 0 8px #00B8D4; display: inline-block; }
    .dot-gold    { width: 8px; height: 8px; border-radius: 50%; background: #FFB300; box-shadow: 0 0 8px #FFB300; display: inline-block; }
    .dot-violet  { width: 8px; height: 8px; border-radius: 50%; background: #A78BFA; box-shadow: 0 0 8px #A78BFA; display: inline-block; }

    /* Floating Glass-Edged White Cards with 4px Gradient Top Strip */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 16px 18px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #10B981;
        box-shadow: 0 12px 32px -12px rgba(15, 23, 42, 0.14);
        margin-bottom: 12px;
        min-height: 112px;
    }
    .top-emerald { border-top: 4px solid #00C853; }
    .top-indigo  { border-top: 4px solid #4F46E5; }
    .top-sky     { border-top: 4px solid #2979FF; }
    .top-gold    { border-top: 4px solid #FFB300; }
    .top-magenta { border-top: 4px solid #E91E63; }

    .kpi-label {
        font-size: 0.74rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.06em; color: #334155 !important; margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.55rem; font-weight: 700; color: #0F172A !important; line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.80rem; font-weight: 600; color: #475569 !important; margin-top: 6px;
    }
    .crop-badge {
        display: inline-block; padding: 6px 16px; border-radius: 10px;
        color: #FFFFFF !important; font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.32rem; font-weight: 700; letter-spacing: -0.01em;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14);
    }
    .config-bar {
        background: #FFFFFF; border: 1px solid #CBD5E1; border-top: 4px solid #0D9488;
        border-radius: 14px; padding: 10px 16px; margin-bottom: 14px;
        box-shadow: 0 8px 24px -10px rgba(15, 23, 42, 0.10);
    }
    .active-badge {
        display: inline-block; background: #ECFDF5; color: #065F46 !important;
        border: 1px solid #6EE7B7; padding: 5px 12px; border-radius: 999px;
        font-size: 0.76rem; font-weight: 700;
    }
    .panel-card {
        background: #FFFFFF; border-radius: 16px; padding: 14px 16px;
        border: 1px solid #E2E8F0; box-shadow: 0 12px 32px -12px rgba(15, 23, 42, 0.12);
        margin-bottom: 14px;
    }

    /* Styled Pill Tabs with Gradient Active Underline */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px; background: #FFFFFF; padding: 8px 12px; border-radius: 14px;
        border: 1px solid #E2E8F0; box-shadow: 0 4px 16px -6px rgba(15, 23, 42, 0.08);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; padding: 9px 18px; font-weight: 700;
        color: #334155 !important; transition: all 0.18s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #F1F5F9 !important; color: #0F172A !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(16,185,129,0.12) 0%, rgba(2,132,199,0.12) 100%) !important;
        color: #047857 !important;
        border-bottom: 3px solid #10B981 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Fast Cached Resources & Lightweight Data Loaders (<2s startup)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_cached_predictor() -> Any:
    """Instant (<0.1s) lazy-loaded predictor singleton (zero torch/terratorch import at boot)."""
    return live_mod.get_predictor()


@st.cache_resource(show_spinner="Waking Prithvi-EO-2.0-600M-TL CUDA Backbone...")
def warm_prithvi_backbone() -> str:
    predictor = get_cached_predictor()
    predictor._ensure_prithvi_backbone()
    return predictor.device_label


@st.cache_resource(show_spinner=False)
def warm_model_artifact(model_name: str) -> bool:
    """Lazy-cache individual model weights cleanly for the selected MODEL_REGISTRY option."""
    predictor = get_cached_predictor()
    spec = live_mod.MODEL_SPECS[model_name]
    if spec["kind"] == "prithvi_gbdt":
        gk = spec["gbdt"]
        for f in range(predictor.n_folds):
            predictor._get_sklearn_model(f"prithvi_scaler_fold{f}.joblib")
            predictor._get_sklearn_model(f"prithvi_pca_fold{f}.joblib")
            predictor._get_sklearn_model(f"prithvi_{gk}_binary_fold{f}.joblib")
            predictor._get_sklearn_model(f"prithvi_{gk}_multiclass_fold{f}.joblib")
    elif spec["kind"] == "dl":
        predictor._get_dl_fold_models(spec["arch"], "binary")
        predictor._get_dl_fold_models(spec["arch"], "multiclass")
    else:
        predictor._get_twdtw_ref(spec["ref_file"])
    return True


@st.cache_data(show_spinner=False)
def has_gee_ready_cached() -> bool:
    """Check whether GEE credentials are configured via .env, local auth, or st.secrets."""
    try:
        gee_mod = importlib.import_module("gee_common")
        return bool(gee_mod.has_gee_credentials())
    except Exception:
        return False


@st.cache_data(show_spinner=False)
def load_mandya_demo_presets() -> dict[str, dict[str, Any]]:
    """Load 3 real holdout Mandya fields cleanly (prefers fast mandya_points_predictions.parquet)."""
    defaults = {
        "Sugarcane": {"sample_id": 2331, "crop_label": "Sugarcane", "lat": 12.65021, "lon": 77.04821},
        "Paddy": {"sample_id": 177, "crop_label": "Paddy", "lat": 12.39931, "lon": 77.05628},
        "Ragi": {"sample_id": 500, "crop_label": "Ragi", "lat": 12.6012, "lon": 76.7845},
    }
    if MANDYA_PTS_PARQUET.exists():
        pts = pd.read_parquet(MANDYA_PTS_PARQUET)
        te = pts[pts["split"] == "test_20pct"].sort_values("sample_id")
        presets: dict[str, dict[str, Any]] = {}
        for cname in ["Sugarcane", "Paddy", "Ragi"]:
            sub = te[te["true_crop"] == cname]
            if len(sub) > 0:
                r = sub.iloc[0]
                presets[cname] = {"sample_id": int(r["sample_id"]), "crop_label": cname, "lat": float(r["lat"]), "lon": float(r["lon"])}
            else:
                presets[cname] = defaults[cname]
        return presets
    return defaults


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_model_metrics(model_name: str) -> dict[str, Any]:
    """Return exact locked 20% holdout metrics (OA, Macro-F1, Sugarcane F1, ROC-AUC, Kappa) for `model_name`."""
    ov_df = load_csv_cached(str(METRICS_DIR / "test_20pct_overall_metrics.csv"))
    if ov_df.empty:
        raise FileNotFoundError("Missing outputs/metrics/test_20pct_overall_metrics.csv")
    sub = ov_df[ov_df["model"] == model_name]
    if sub.empty:
        raise KeyError(f"Model '{model_name}' not found in test_20pct_overall_metrics.csv")
    r_bin = sub[sub["task"] == "binary"].iloc[0]
    r_mc = sub[sub["task"] == "multiclass"].iloc[0]
    return {
        "model": model_name,
        "oa": float(r_mc["oa"]),
        "bin_oa": float(r_bin["oa"]),
        "macro_f1": float(r_mc["macro_f1"]),
        "weighted_f1": float(r_mc["weighted_f1"]),
        "kappa": float(r_mc["kappa"]),
        "sugarcane_f1": float(r_bin["sugarcane_f1"]),
        "sugarcane_recall": float(r_bin["sugarcane_recall"]),
        "sugarcane_precision": float(r_bin["sugarcane_precision"]),
        "roc_auc": float(r_bin["roc_auc"]),
        "pr_auc": float(r_bin["pr_auc"]),
        "mc_roc_auc": float(r_mc["roc_auc"]),
        "mc_pr_auc": float(r_mc["pr_auc"]),
    }


@st.cache_data(show_spinner=False)
def load_confusion_matrices_json() -> dict[str, Any]:
    p = METRICS_DIR / "test_20pct_confusion_matrices.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_mandya_points_df(model_name: str = "Prithvi-EO-2.0-600M + XGBoost") -> pd.DataFrame:
    src_p = MANDYA_ALL_MODELS_PARQUET if MANDYA_ALL_MODELS_PARQUET.exists() else MANDYA_PTS_PARQUET
    if not src_p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(src_p)
    mkey = MODEL_KEY_MAP.get(model_name)
    if mkey and f"pred_{mkey}" in df.columns:
        df["predicted_crop"] = df[f"pred_{mkey}"]
        df["sugarcane_prob"] = df[f"prob_sc_{mkey}"]
        df["is_sugarcane_pred"] = df[f"is_sc_{mkey}"]
    df["binary_label"] = np.where(df["is_sugarcane_pred"] == 1, "Sugarcane", "Other Cropland")
    df["split_badge"] = np.where(df["split"] == "test_20pct", "Holdout 20% GT", "Train 80%")
    df["sugarcane_pct"] = (df["sugarcane_prob"] * 100.0).round(1)
    return df


@st.cache_data(show_spinner=False)
def load_mandya_boundary_geojson() -> dict[str, Any] | None:
    deploy_gj = DEPLOY_DIR / "mandya_boundary.geojson"
    if deploy_gj.exists():
        return json.loads(deploy_gj.read_text(encoding="utf-8"))
    if not DISTRICT_SHP.exists():
        return None
    import geopandas as gpd

    dgdf = gpd.read_file(DISTRICT_SHP)
    m_bnd = dgdf.loc[dgdf["KGISDist_1"] == "Mandya", ["KGISDist_1", "geometry"]].to_crs("EPSG:4326")
    return json.loads(m_bnd.to_json()) if not m_bnd.empty else None


@st.cache_data(show_spinner=False)
def _load_csv_unused_placeholder() -> None:
    return None


@st.cache_data(show_spinner=False)
def raster_to_webgl_data_uri(tif_path_str: str, is_binary: bool, classes: list[str], max_dim: int = 1024) -> tuple[str, list[list[float]]]:
    """Reproject EPSG:32643 30m GeoTIFF to compact WebGL RGBA PNG URI (full .tif stays on Download button)."""
    from PIL import Image
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    with rasterio.open(tif_path_str) as src:
        dst_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        if max(width, height) > max_dim:
            scale = max_dim / max(width, height)
            new_w = max(64, int(round(width * scale)))
            new_h = max(64, int(round(height * scale)))
            transform = transform * rasterio.Affine.scale(width / new_w, height / new_h)
            width, height = new_w, new_h
        dst_arr = np.full((height, width), 255, dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1), destination=dst_arr,
            src_transform=src.transform, src_crs=src.crs, dst_transform=transform, dst_crs=dst_crs,
            resampling=Resampling.nearest, src_nodata=255, dst_nodata=255,
        )
        left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    if is_binary:
        rgba[dst_arr == 0] = [79, 70, 229, 130]
        rgba[dst_arr == 1] = [0, 200, 83, 210]
    else:
        for idx, cname in enumerate(classes):
            hx = CROP_BADGE_COLORS.get(cname, "#64748B").lstrip("#")
            rgba[dst_arr == idx] = [int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 175]

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    coords_4 = [[float(left), float(top)], [float(right), float(top)], [float(right), float(bottom)], [float(left), float(bottom)]]
    return uri, coords_4


@st.cache_data(show_spinner=False)
def read_geotiff_meta(tif_path_str: str) -> dict[str, Any]:
    import rasterio

    p = Path(tif_path_str)
    with rasterio.open(p) as src:
        arr = src.read(1)
        valid_px = int((arr != (src.nodata if src.nodata is not None else 255)).sum())
        res_x, res_y = abs(float(src.res[0])), abs(float(src.res[1]))
        return {
            "crs": str(src.crs),
            "width": int(src.width),
            "height": int(src.height),
            "res_m": f"{res_x:.0f}m x {res_y:.0f}m",
            "valid_px": valid_px,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        }


# ---------------------------------------------------------------------------
# Plotly Interactive Charts (Jewel-Tone Palette)
# ---------------------------------------------------------------------------


def make_sugarcane_gauge_plotly(prob: float, threshold: float) -> go.Figure:
    pct = prob * 100.0
    t_pct = threshold * 100.0
    bar_color = "#00C853" if prob >= threshold else "#4F46E5"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "font": {"size": 28, "color": "#0F172A", "family": "JetBrains Mono"}},
            delta={"reference": t_pct, "increasing": {"color": "#00C853"}, "decreasing": {"color": "#4F46E5"}, "valueformat": ".1f"},
            title={"text": f"Sugarcane Probability (Thresh: {t_pct:.0f}%)", "font": {"size": 13, "color": "#334155", "family": "Space Grotesk"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"color": "#0F172A"}},
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "#F1F5F9",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, t_pct], "color": "#EEF2FF"},
                    {"range": [t_pct, 100], "color": "#DCFCE7"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": t_pct},
            },
        )
    )
    fig.update_layout(height=225, margin=dict(l=18, r=18, t=40, b=10), paper_bgcolor="#FFFFFF", font={"family": "Plus Jakarta Sans", "color": "#0F172A"})
    return fig


def make_top3_bar_plotly(top3: list[dict[str, Any]]) -> go.Figure:
    ordered = list(reversed(top3))
    crops = [item["crop"] for item in ordered]
    probs = [item["probability"] * 100.0 for item in ordered]
    colors = [CROP_BADGE_COLORS.get(c, "#2979FF") for c in crops]

    fig = go.Figure(
        go.Bar(
            x=probs, y=crops, orientation="h",
            marker=dict(color=colors, line=dict(color="#0F172A", width=0.6)),
            text=[f"{p:.1f}%" for p in probs], textposition="outside",
            textfont=dict(size=12, color="#0F172A", family="JetBrains Mono"),
            hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Top-3 Multi-Class Crop Confidence", font=dict(size=13, color="#334155", family="Space Grotesk")),
        height=225, margin=dict(l=10, r=44, t=36, b=16),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        xaxis=dict(range=[0, max(106, max(probs) + 18)], ticksuffix="%", gridcolor="#E2E8F0", tickfont=dict(color="#0F172A")),
        yaxis=dict(tickfont=dict(size=12, color="#0F172A")),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    return fig


def make_phenology_plotly(ts_data: dict[str, Any]) -> go.Figure:
    dates = ts_data["dates"]
    rv = ts_data.get("raw_valid_steps", {})
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.11, row_heights=[0.56, 0.44],
        subplot_titles=(
            "Sentinel-2 Optical Vegetation Trajectory (Savitzky–Golay Smoothed)",
            "Sentinel-1 Dual-Pol Radar Trajectory (Cloud-Penetrating SAR)",
        ),
    )
    for name, color, dash_style in [("NDVI", "#00C853", "solid"), ("EVI", "#2979FF", "solid"), ("SAVI", "#FFB300", "dash")]:
        fig.add_trace(
            go.Scatter(
                x=dates, y=ts_data[name], name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers", line=dict(color=color, width=3.0, dash=dash_style), marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=1, col=1,
        )
    for name, color in [("RVI", "#7C4DFF"), ("BR", "#E91E63")]:
        fig.add_trace(
            go.Scatter(
                x=dates, y=ts_data[name], name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers", line=dict(color=color, width=2.8), marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=2, col=1,
        )
    fig.update_layout(
        height=450, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", hovermode="x unified",
        margin=dict(l=45, r=20, t=48, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0, font=dict(size=11, color="#0F172A")),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    fig.update_xaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"))
    fig.update_yaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="Optical Index", row=1, col=1)
    fig.update_yaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="SAR Ratio", row=2, col=1)
    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(size=13, color="#0F172A", family="Space Grotesk")
    return fig


def make_webgl_mandya_scatter_map(
    sub_df: pd.DataFrame,
    is_binary: bool,
    boundary_gj: dict[str, Any] | None,
    raster_layer: tuple[str, list[list[float]]] | None,
    title: str,
) -> go.Figure:
    """Render all filtered Mandya points at 60 FPS using Plotly WebGL scatter_map."""
    if is_binary:
        color_col = "binary_label"
        color_map = {"Sugarcane": "#00C853", "Other Cropland": "#4F46E5"}
    else:
        color_col = "predicted_crop"
        color_map = {c: CROP_BADGE_COLORS.get(c, "#64748B") for c in sub_df[color_col].unique()}

    fig = px.scatter_map(
        sub_df,
        lat="lat",
        lon="lon",
        color=color_col,
        color_discrete_map=color_map,
        hover_name="predicted_crop",
        hover_data={
            "true_crop": True,
            "sugarcane_pct": ":.1f",
            "split_badge": True,
            "season": True,
            "lat": ":.5f",
            "lon": ":.5f",
            "binary_label": False,
            "predicted_crop": False,
        },
        labels={
            "true_crop": "True GT Crop",
            "sugarcane_pct": "Sugarcane %",
            "split_badge": "Split",
            "season": "Season",
        },
        map_style="carto-positron",
        center={"lat": 12.56, "lon": 76.85},
        zoom=9.3,
        height=470,
        opacity=0.86,
    )
    fig.update_traces(marker=dict(size=7 if is_binary else 6.5))

    layers: list[dict[str, Any]] = []
    if raster_layer is not None:
        uri, coords_4 = raster_layer
        layers.append({"below": "traces", "sourcetype": "image", "source": uri, "coordinates": coords_4, "opacity": 0.72})
    if boundary_gj is not None:
        layers.append({"below": "traces", "sourcetype": "geojson", "type": "line", "source": boundary_gj, "color": "#0F172A", "line": {"width": 2.2}})

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A", family="Space Grotesk")),
        map_layers=layers,
        margin=dict(l=4, r=4, t=38, b=4),
        paper_bgcolor="#FFFFFF",
        legend=dict(
            orientation="h" if is_binary else "v",
            yanchor="bottom" if is_binary else "top",
            y=0.01 if is_binary else 0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.88)",
            font=dict(size=10.5, color="#0F172A"),
            title=None,
        ),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    return fig


def _set_target_coords(lat: float, lon: float, gt_hint: str | None = None) -> None:
    st.session_state["selected_lat"] = round(float(lat), 6)
    st.session_state["selected_lon"] = round(float(lon), 6)
    st.session_state["lat_input_box"] = round(float(lat), 6)
    st.session_state["lon_input_box"] = round(float(lon), 6)
    st.session_state["selected_gt_hint"] = gt_hint


ALL_MODEL_WIDGET_KEYS = ("sidebar_model_select", "cfg_model_tab1", "cfg_model_tab2", "cfg_model_tab3", "cfg_model_tab4")


def _sync_model(source_key: str) -> None:
    val = st.session_state[source_key]
    st.session_state["model_choice"] = val
    for k in ALL_MODEL_WIDGET_KEYS:
        if k != source_key:
            st.session_state[k] = val


def render_model_config_bar(prefix_key: str) -> str:
    predictor = get_cached_predictor()
    avail = predictor.available_models
    active_model = st.session_state["model_choice"]
    if active_model not in avail:
        active_model = avail[0]
    badge_txt = live_mod.MODEL_SPECS[active_model]["badge"]
    m_key = f"cfg_model_{prefix_key}"

    st.markdown('<div class="config-bar">', unsafe_allow_html=True)
    c1, c2 = st.columns([1.45, 1.55], vertical_alignment="center")
    with c1:
        st.selectbox("Select Model (6 Core / 8 Pipelines)", options=avail, key=m_key, on_change=_sync_model, args=(m_key,))
    with c2:
        st.markdown(f"<div style='text-align:right;'><span class='active-badge'>Active: {badge_txt}</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    if st.session_state.get("_rendered_app_model") != st.session_state["model_choice"]:
        st.session_state["_rendered_app_model"] = st.session_state["model_choice"]
        st.rerun(scope="app")
    if not predictor.prithvi_available:
        st.info(CLOUD_MODE_MSG)
    return st.session_state["model_choice"]


# ---------------------------------------------------------------------------
# Partial-Rerun Fragments (Zero Full-App Reloads)
# ---------------------------------------------------------------------------


@st.fragment
def render_live_predictor_fragment(presets: dict[str, dict[str, Any]]) -> None:
    import folium
    from shapely.geometry import Point
    from streamlit_folium import st_folium

    predictor = get_cached_predictor()
    active_model = render_model_config_bar("tab1")
    need_prithvi = bool(live_mod.MODEL_SPECS[active_model]["requires_prithvi"])

    left_col, right_col = st.columns([1.02, 1.18], gap="large")
    with left_col:
        st.markdown("### 1. Select Field or Click Map")
        st.caption("One-click held-out Mandya Ground-Truth test points (`test_gt_20pct.gpkg`):")
        b1, b2, b3 = st.columns(3)
        if b1.button("Test Mandya Sugarcane", width="stretch"):
            p = presets["Sugarcane"]
            _set_target_coords(p["lat"], p["lon"], f"Holdout GT: Sugarcane (sample_id={p['sample_id']})")
        if b2.button("Test Mandya Paddy", width="stretch"):
            p = presets["Paddy"]
            _set_target_coords(p["lat"], p["lon"], f"Holdout GT: Paddy (sample_id={p['sample_id']})")
        if b3.button("Test Mandya Ragi", width="stretch"):
            p = presets["Ragi"]
            _set_target_coords(p["lat"], p["lon"], f"Holdout GT: Ragi (sample_id={p['sample_id']})")

        if st.session_state.get("selected_gt_hint"):
            st.info(st.session_state["selected_gt_hint"])

        m = folium.Map(location=[st.session_state["selected_lat"], st.session_state["selected_lon"]], zoom_start=12, tiles="CartoDB positron")
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery", name="Esri Satellite",
        ).add_to(m)
        folium.Marker(
            [st.session_state["selected_lat"], st.session_state["selected_lon"]],
            tooltip=f"Query Field ({st.session_state['selected_lat']:.5f}, {st.session_state['selected_lon']:.5f})",
            icon=folium.Icon(color="green", icon="crosshairs", prefix="fa"),
        ).add_to(m)
        folium.LayerControl().add_to(m)

        map_out = st_folium(m, height=330, width=None, use_container_width=True, returned_objects=["last_clicked"], key="live_selector_map")
        if map_out and map_out.get("last_clicked"):
            click_pt = (round(float(map_out["last_clicked"]["lat"]), 6), round(float(map_out["last_clicked"]["lng"]), 6))
            if click_pt != st.session_state["last_map_click"]:
                st.session_state["last_map_click"] = click_pt
                _set_target_coords(click_pt[0], click_pt[1], gt_hint=None)
                st.rerun(scope="fragment")

        lat_c, lon_c = st.columns(2)
        with lat_c:
            lat_val = st.number_input("Latitude (WGS84)", format="%.6f", key="lat_input_box")
        with lon_c:
            lon_val = st.number_input("Longitude (WGS84)", format="%.6f", key="lon_input_box")
        st.session_state["selected_lat"] = float(lat_val)
        st.session_state["selected_lon"] = float(lon_val)

        d1, d2 = st.columns(2)
        with d1:
            start_d = st.date_input("Start Date", value=date(2025, 6, 1), key="t1_start")
        with d2:
            end_d = st.date_input("End Date", value=date(2026, 6, 1), key="t1_end")

        run_btn = st.button("Run Live Satellite Prediction", type="primary", width="stretch")

        cur_key = (
            round(float(st.session_state["selected_lat"]), 6),
            round(float(st.session_state["selected_lon"]), 6),
            start_d.isoformat(),
            end_d.isoformat(),
        )
        if run_btn:
            gee_ok = has_gee_ready_cached()
            status_lbl = "Running Live Satellite Analysis..." if gee_ok else "Evaluating Pre-Extracted Mandya Sentinel-1/2 Curve..."
            with st.status(status_lbl, expanded=True) as status:
                try:
                    def _step_log(msg: str) -> None:
                        status.write(f"• {msg}")

                    fetch_p = bool(predictor.prithvi_available and gee_ok)
                    if fetch_p:
                        _step_log("Ensuring Prithvi-EO-2.0-600M-TL CUDA backbone is warm...")
                        warm_prithvi_backbone()
                    warm_model_artifact(active_model)

                    t_live0 = time.perf_counter()
                    if gee_ok:
                        feat_bundle = predictor.fetch_features_for_geometry(
                            Point(cur_key[1], cur_key[0]),
                            start_date=cur_key[2], end_date=cur_key[3],
                            fetch_prithvi=fetch_p, progress_callback=_step_log,
                        )
                    else:
                        _step_log("GEE secrets not configured; matching nearest Mandya field in deploy_assets/mandya_gt_timeseries.parquet...")
                        feat_bundle = predictor.fetch_precomputed_mandya_features(
                            cur_key[0], cur_key[1], start_date=cur_key[2], end_date=cur_key[3]
                        )
                    _step_log(f"Running {active_model}...")
                    result = predictor.predict_with_model(
                        feat_bundle, model_name=active_model, total_elapsed_override=time.perf_counter() - t_live0
                    )
                    if feat_bundle.get("source") == "precomputed_mandya_fallback":
                        loc_m = feat_bundle["location"]
                        result["gt_hint"] = (
                            f"Cloud Preset/Nearest Mandya GT (sample_id={loc_m['sample_id']}, True: {loc_m['matched_gt_crop']})"
                        )
                    else:
                        result["gt_hint"] = st.session_state.get("selected_gt_hint")
                    st.session_state["cached_point_features"] = feat_bundle
                    st.session_state["cached_point_key"] = cur_key
                    st.session_state["last_eval_sig"] = (cur_key, active_model)
                    st.session_state["prediction_result"] = result
                    st.session_state["compare_rows_cache"] = None
                    status.update(label=f"Analysis Complete — {result['predicted_crop']} ({result['latency_sec']['total']:.2f}s)", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Live Satellite Analysis Failed", state="error", expanded=True)
                    st.error(f"Prediction error: {exc}")
        elif (
            st.session_state.get("cached_point_features") is not None
            and st.session_state.get("cached_point_key") == cur_key
            and st.session_state.get("last_eval_sig") != (cur_key, active_model)
        ):
            # Re-run fresh from cached satellite features whenever model dropdown changes (zero stale result!)
            try:
                feat_b = st.session_state["cached_point_features"]
                if need_prithvi and feat_b.get("emb") is None:
                    with st.spinner("Fetching 6-band Prithvi chip & CUDA embeddings..."):
                        warm_prithvi_backbone()
                        feat_b = predictor.ensure_prithvi_in_features(feat_b)
                        st.session_state["cached_point_features"] = feat_b
                warm_model_artifact(active_model)
                re_res = predictor.predict_with_model(feat_b, model_name=active_model)
                if feat_b.get("source") == "precomputed_mandya_fallback":
                    loc_m = feat_b["location"]
                    re_res["gt_hint"] = f"Cloud Preset/Nearest Mandya GT (sample_id={loc_m['sample_id']}, True: {loc_m['matched_gt_crop']})"
                else:
                    re_res["gt_hint"] = st.session_state.get("selected_gt_hint")
                st.session_state["prediction_result"] = re_res
                st.session_state["last_eval_sig"] = (cur_key, active_model)
            except Exception as exc:
                st.error(f"Model switch inference error: {exc}")

    with right_col:
        st.markdown("### 2. Live Classification & Phenology Output")
        res = st.session_state.get("prediction_result")
        if res is None:
            st.markdown(
                """
                <div class="panel-card">
                    <h4 style="margin-top:0; color:#0F172A;">Geo-AI Inference Ready</h4>
                    <p style="color:#334155; margin-bottom:0;">
                        Choose any of the <b>8 Model Pipelines</b> (Prithvi+XGBoost, Prithvi+LightGBM, 1D-CNN, 1D-ResNet, L-TAE, TWDTW S1/S2/S1+S2),
                        click a Mandya Holdout Preset or map coordinate, and press <b>Run Live Satellite Prediction</b>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            crop_name = res["predicted_crop"]
            badge_col = CROP_BADGE_COLORS.get(crop_name, "#0D9488")
            bin_tag = "SUGARCANE DETECTED" if res["is_sugarcane_binary"] else "NON-SUGARCANE CROPLAND"
            gt_line = f"<div class='kpi-sub'>{res['gt_hint']}</div>" if res.get("gt_hint") else ""

            kc1, kc2 = st.columns(2)
            with kc1:
                st.markdown(
                    f"""
                    <div class="kpi-card top-emerald">
                        <div class="kpi-label">Predicted Crop (24-Class)</div>
                        <div><span class="crop-badge" style="background:{badge_col};">{crop_name}</span></div>
                        <div class="kpi-sub">Binary Head: {bin_tag}</div>
                        {gt_line}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kc2:
                lat_s = res["latency_sec"]
                st.markdown(
                    f"""
                    <div class="kpi-card top-gold">
                        <div class="kpi-label">Active Pipeline & Latency</div>
                        <div class="kpi-value">{lat_s['total']:.3f} s</div>
                        <div class="kpi-sub"><span class="active-badge">{res['mode_used']}</span></div>
                        <div class="kpi-sub">GEE: {lat_s['gee_s1_s2']}s • Chip: {lat_s['gee_prithvi_chip']}s • Inf: {lat_s['inference']}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            g_col, b_col = st.columns(2)
            with g_col:
                st.markdown('<div class="panel-card" style="padding:8px;">', unsafe_allow_html=True)
                st.plotly_chart(make_sugarcane_gauge_plotly(res["sugarcane_prob"], res["sugarcane_threshold"]), width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)
            with b_col:
                st.markdown('<div class="panel-card" style="padding:8px;">', unsafe_allow_html=True)
                st.plotly_chart(make_top3_bar_plotly(res["top3_crops"]), width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            st.caption(f"Coords: `({res['location']['lat']}, {res['location']['lon']})` | Window: `{res['date_range']['start_date']}` to `{res['date_range']['end_date']}`")

            st.markdown('<div class="panel-card" style="padding:10px;">', unsafe_allow_html=True)
            st.plotly_chart(make_phenology_plotly(res["timeseries"]), width="stretch", config={"displayModeBar": True})
            st.markdown("</div>", unsafe_allow_html=True)

            cached_feat = st.session_state.get("cached_point_features")
            if cached_feat is not None:
                n_avail = len(predictor.available_models)
                with st.expander(f"Compare All {n_avail} Models on This Point", expanded=False):
                    if st.button(f"Run All {n_avail} Models Comparison", key="btn_compare_all"):
                        with st.spinner(f"Scoring all {n_avail} models on cached satellite features..."):
                            if predictor.prithvi_available and cached_feat.get("emb") is None and has_gee_ready_cached():
                                warm_prithvi_backbone()
                                cached_feat = predictor.ensure_prithvi_in_features(cached_feat)
                                st.session_state["cached_point_features"] = cached_feat
                            st.session_state["compare_rows_cache"] = predictor.compare_all_models_from_features(cached_feat)
                    cmp_cache = st.session_state.get("compare_rows_cache")
                    if cmp_cache is not None:
                        st.caption(f"Side-by-side predictions across all {len(cmp_cache)} registered models:")
                        st.dataframe(pd.DataFrame(cmp_cache), width="stretch", hide_index=True)


@st.fragment
def render_mandya_map_fragment() -> None:
    from sklearn.metrics import accuracy_score, f1_score

    active_model = render_model_config_bar("tab2")
    st.markdown(f"### Mandya District — 60-FPS WebGL Binary & All-Crop Maps (`{active_model}`)")
    pts_df = load_mandya_points_df(active_model)
    boundary_gj = load_mandya_boundary_geojson()
    bundle_meta = json.loads((BUNDLE_DIR / "label_encoder.json").read_text(encoding="utf-8"))
    classes = bundle_meta["classes"]

    if pts_df.empty:
        st.warning("Mandya points parquet missing. Run `python src/10_train_live_production.py`.")
        return

    f_c1, f_c2, f_c3 = st.columns([1.8, 1.1, 1.1])
    with f_c1:
        filter_pill = st.radio(
            "Filter Mandya Points",
            options=["All Points", "Sugarcane Only", "Non-Sugarcane Only", "Holdout 20% GT Only"],
            index=0, horizontal=True, key="mandya_filter_pill",
        )
    with f_c2:
        crop_opts = ["All Crops"] + sorted(pts_df["predicted_crop"].unique().tolist())
        specific_crop = st.selectbox("Filter by Specific Crop", options=crop_opts, index=0, key="mandya_crop_filter")
    with f_c3:
        show_raster = st.toggle("Overlay 100m Classification Raster", value=True, key="mandya_show_raster")

    sub_df = pts_df
    if filter_pill == "Sugarcane Only":
        sub_df = sub_df[sub_df["is_sugarcane_pred"] == 1]
    elif filter_pill == "Non-Sugarcane Only":
        sub_df = sub_df[sub_df["is_sugarcane_pred"] == 0]
    elif filter_pill == "Holdout 20% GT Only":
        sub_df = sub_df[sub_df["split"] == "test_20pct"]
    if specific_crop != "All Crops":
        sub_df = sub_df[sub_df["predicted_crop"] == specific_crop]

    bin_tif = MAPS_DIR / "mandya_sugarcane_binary_100m.tif"
    if not bin_tif.exists():
        bin_tif = DEPLOY_DIR / "mandya_sugarcane_binary_100m.tif"
    mc_tif = MAPS_DIR / "mandya_multicrop_100m.tif"
    if not mc_tif.exists():
        mc_tif = DEPLOY_DIR / "mandya_multicrop_100m.tif"
    bin_raster = raster_to_webgl_data_uri(str(bin_tif), True, classes) if (show_raster and bin_tif.exists()) else None
    mc_raster = raster_to_webgl_data_uri(str(mc_tif), False, classes) if (show_raster and mc_tif.exists()) else None

    m_left, m_right = st.columns(2, gap="medium")
    with m_left:
        st.markdown('<div class="panel-card" style="padding:10px;">', unsafe_allow_html=True)
        st.plotly_chart(
            make_webgl_mandya_scatter_map(sub_df, True, boundary_gj, bin_raster, f"Binary Sugarcane — {active_model} ({len(sub_df):,} pts)"),
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with m_right:
        st.markdown('<div class="panel-card" style="padding:10px;">', unsafe_allow_html=True)
        st.plotly_chart(
            make_webgl_mandya_scatter_map(sub_df, False, boundary_gj, mc_raster, f"All-Crop 24-Class — {active_model} ({len(sub_df):,} pts)"),
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    tot_m = len(pts_df)
    sc_cnt = int((pts_df["is_sugarcane_pred"] == 1).sum())
    non_sc_cnt = tot_m - sc_cnt
    m_te = pts_df["split"] == "test_20pct"
    m_hold_oa = accuracy_score(pts_df.loc[m_te, "true_crop"], pts_df.loc[m_te, "predicted_crop"]) if m_te.any() else 0.0
    m_hold_sc_f1 = f1_score(pts_df.loc[m_te, "is_sugarcane_true"], pts_df.loc[m_te, "is_sugarcane_pred"], zero_division=0) if m_te.any() else 0.0

    mk1, mk2, mk3, mk4 = st.columns(4)
    for col_w, top_cls, lbl, val, sub in [
        (mk1, "top-sky", f"Total Mandya Points ({active_model})", f"{tot_m:,}", f"Filtered on Map: {len(sub_df):,} pts"),
        (mk2, "top-emerald", "Predicted Sugarcane", f"{sc_cnt:,}", f"{100.0 * sc_cnt / max(1, tot_m):.1f}% ({active_model})"),
        (mk3, "top-indigo", "Non-Sugarcane / Other Crops", f"{non_sc_cnt:,}", f"{100.0 * non_sc_cnt / max(1, tot_m):.1f}% ({active_model})"),
        (mk4, "top-gold", f"Mandya 20% Holdout OA (n={int(m_te.sum())})", f"{m_hold_oa * 100:.1f}%", f"Sugarcane F1: {m_hold_sc_f1:.3f} | {active_model}"),
    ]:
        with col_w:
            st.markdown(f"<div class='kpi-card {top_cls}' style='min-height:105px;'><div class='kpi-label'>{lbl}</div><div class='kpi-value'>{val}</div><div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)

    st.markdown("#### Final 100m Georeferenced GeoTIFF Deliverables (`.tif`, QGIS / ArcGIS Colormap Embedded)")
    t_left, t_right = st.columns(2, gap="large")
    with t_left:
        if bin_tif.exists():
            bm = read_geotiff_meta(str(bin_tif))
            st.markdown(
                f"""
                <div class="panel-card">
                    <h4 style="margin-top:0; color:#0F172A;">Binary Sugarcane 100m GeoTIFF</h4>
                    <div class="kpi-sub"><b>CRS:</b> {bm['crs']} &bull; <b>Resolution:</b> {bm['res_m']} (1.0 ha/px)</div>
                    <div class="kpi-sub"><b>Grid:</b> {bm['width']} &times; {bm['height']} px &bull; <b>Valid Ag Pixels:</b> {bm['valid_px']:,} ({bm['valid_px']*1.0:,.0f} ha)</div>
                    <div class="kpi-sub"><b>Encoding:</b> LZW uint8 (1=Sugarcane, 0=Other Ag, 255=NoData) &bull; <b>Size:</b> {bm['size_mb']} MB</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button("Download Binary 100m GeoTIFF (.tif)", data=bin_tif.read_bytes(), file_name="mandya_sugarcane_binary_100m.tif", mime="image/tiff", width="stretch")
    with t_right:
        if mc_tif.exists():
            mm = read_geotiff_meta(str(mc_tif))
            st.markdown(
                f"""
                <div class="panel-card">
                    <h4 style="margin-top:0; color:#0F172A;">All-Crop 24-Class 100m GeoTIFF</h4>
                    <div class="kpi-sub"><b>CRS:</b> {mm['crs']} &bull; <b>Resolution:</b> {mm['res_m']} (1.0 ha/px)</div>
                    <div class="kpi-sub"><b>Grid:</b> {mm['width']} &times; {mm['height']} px &bull; <b>Valid Ag Pixels:</b> {mm['valid_px']:,} ({mm['valid_px']*1.0:,.0f} ha)</div>
                    <div class="kpi-sub"><b>Encoding:</b> LZW uint8 (Crop IDs 0..23 + Colormap) &bull; <b>Size:</b> {mm['size_mb']} MB</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button("Download All-Crop 100m GeoTIFF (.tif)", data=mc_tif.read_bytes(), file_name="mandya_multicrop_100m.tif", mime="image/tiff", width="stretch")

    area_csv = METRICS_DIR / "mandya_area_stats.csv"
    legend_csv = MAPS_DIR / "mandya_class_legend.csv"
    if area_csv.exists():
        area_df = load_csv_cached(str(area_csv))
        st.markdown("#### Mandya 100m Area Breakdown (Taluk, Command Area & Crops)")
        sec_choice = st.selectbox("Filter Section", options=area_df["section"].unique().tolist(), index=0, key="mandya_area_sec")
        st.dataframe(area_df[area_df["section"] == sec_choice], width="stretch", hide_index=True)
        dl1, dl2 = st.columns(2)
        dl1.download_button("Download 100m Area Stats CSV", data=area_csv.read_bytes(), file_name="mandya_area_stats.csv", mime="text/csv", width="stretch")
        if legend_csv.exists():
            dl2.download_button("Download GeoTIFF Crop Class Legend CSV", data=legend_csv.read_bytes(), file_name="mandya_class_legend.csv", mime="text/csv", width="stretch")


@st.fragment
def render_batch_upload_fragment() -> None:
    import folium
    import geopandas as gpd
    from streamlit_folium import st_folium

    predictor = get_cached_predictor()
    st.markdown("### Upload Any Ground-Truth Polygon File & Run Live Satellite Prediction")
    batch_model = render_model_config_bar("tab3")
    batch_prithvi = bool(live_mod.MODEL_SPECS[batch_model]["requires_prithvi"])

    up_c1, up_c2 = st.columns([1.1, 1.0], gap="large")
    with up_c1:
        uploaded_file = st.file_uploader(
            "Upload polygon vector file (.geojson, .json, .gpkg, .kml, or zipped Shapefile .zip)",
            type=["geojson", "json", "gpkg", "kml", "zip"], key="batch_polygon_uploader",
        )
    with up_c2:
        bd1, bd2 = st.columns(2)
        b_start = bd1.date_input("Batch Start Date", value=date(2025, 6, 1), key="b_start")
        b_end = bd2.date_input("Batch End Date", value=date(2026, 6, 1), key="b_end")

    if uploaded_file is not None:
        try:
            file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("uploaded_sig") != file_sig:
                with tempfile.TemporaryDirectory() as tmpd:
                    tmp_path = Path(tmpd) / uploaded_file.name
                    tmp_path.write_bytes(uploaded_file.getvalue())
                    parsed_gdf = live_mod.load_uploaded_vector_gdf(tmp_path)
                st.session_state["uploaded_gdf"] = parsed_gdf
                st.session_state["uploaded_sig"] = file_sig
                st.session_state["upload_batch_result"] = None

            up_gdf = st.session_state["uploaded_gdf"]
            st.success(f"Loaded **{len(up_gdf)} polygons** from `{uploaded_file.name}` (EPSG:4326). Supports up to 100 polygons per live batch.")

            gee_ok = has_gee_ready_cached()
            if not gee_ok:
                st.info("Live multi-polygon batch extraction requires `GEE_PROJECT_ID` + `GEE_SERVICE_ACCOUNT_JSON` in Streamlit Secrets (previewing uploaded polygons below).")
            if st.button("Run Live Prediction on Uploaded Polygons", type="primary", width="stretch", disabled=not gee_ok):
                prog_bar = st.progress(0.0, text="Starting batch live satellite extraction...")
                try:
                    if batch_prithvi:
                        prog_bar.progress(0.05, text="Warming Prithvi-EO-2.0-600M-TL backbone...")
                        warm_prithvi_backbone()
                    warm_model_artifact(batch_model)

                    batch_res = predictor.predict_gdf(
                        up_gdf, start_date=b_start.isoformat(), end_date=b_end.isoformat(),
                        model_name=batch_model, max_polygons=100,
                        progress_callback=lambda f, m: prog_bar.progress(f, text=m),
                    )
                    st.session_state["upload_batch_result"] = batch_res
                except Exception as exc:
                    st.error(f"Batch live inference error: {exc}")

            batch_res = st.session_state.get("upload_batch_result")
            if batch_res is None:
                minx, miny, maxx, maxy = up_gdf.total_bounds
                pm = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12, tiles="CartoDB positron", prefer_canvas=True)
                folium.GeoJson(
                    up_gdf.iloc[:100][["geometry"]].to_json(), name="Uploaded Polygons Preview",
                    style_function=lambda _: {"color": "#2979FF", "weight": 2.0, "fillColor": "#00B8D4", "fillOpacity": 0.28},
                ).add_to(pm)
                pm.fit_bounds([[miny, minx], [maxy, maxx]])
                st_folium(pm, height=390, width=None, use_container_width=True, returned_objects=[], key="upload_preview_map")
            else:
                out_gdf = batch_res["gdf"]
                minx, miny, maxx, maxy = out_gdf.total_bounds
                cm_map = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12, tiles="CartoDB positron", prefer_canvas=True)
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery", name="Esri Satellite",
                ).add_to(cm_map)

                for rec_idx in range(len(out_gdf)):
                    r = out_gdf.iloc[rec_idx]
                    pred_c = str(r["predicted_crop"])
                    fill_col = CROP_BADGE_COLORS.get(pred_c, "#4F46E5")
                    true_line = f"<b>True GT:</b> {r['true_crop']}<br>" if "true_crop" in out_gdf.columns else ""
                    p_html = (
                        f"<div style='font-family:Plus Jakarta Sans,sans-serif; font-size:12px; min-width:220px;'>"
                        f"<div style='font-weight:800; color:{fill_col}; font-size:13px;'>Predicted: {pred_c}</div>"
                        f"{true_line}<b>Sugarcane Prob:</b> {r['sugarcane_prob'] * 100:.1f}%<br>"
                        f"<b>Top-3:</b> {r['top3_probabilities']}<br><b>Area:</b> {r['area_ha']:.3f} ha</div>"
                    )
                    gj_feat = json.loads(gpd.GeoSeries([r.geometry], crs="EPSG:4326").to_json())
                    folium.GeoJson(
                        gj_feat,
                        style_function=lambda _, c=fill_col: {"color": "#0F172A", "weight": 1.6, "fillColor": c, "fillOpacity": 0.68},
                        popup=folium.Popup(p_html, max_width=300),
                    ).add_to(cm_map)

                cm_map.fit_bounds([[miny, minx], [maxy, maxx]])
                folium.LayerControl().add_to(cm_map)
                st_folium(cm_map, height=440, width=None, use_container_width=True, returned_objects=[], key="upload_classified_map")

                sc_n = int(out_gdf["is_sugarcane_pred"].sum())
                tot_ha = float(out_gdf["area_ha"].sum())
                gtm = batch_res.get("gt_metrics")
                bk1, bk2, bk3, bk4 = st.columns(4)
                bk1.markdown(f"<div class='kpi-card top-sky'><div class='kpi-label'>Polygons Classified</div><div class='kpi-value'>{len(out_gdf)}</div><div class='kpi-sub'>{tot_ha:.2f} ha • {batch_res['latency_sec']['total']}s</div></div>", unsafe_allow_html=True)
                bk2.markdown(f"<div class='kpi-card top-emerald'><div class='kpi-label'>Predicted Sugarcane</div><div class='kpi-value'>{sc_n} ({100.0 * sc_n / max(1, len(out_gdf)):.1f}%)</div><div class='kpi-sub'>{out_gdf.loc[out_gdf['is_sugarcane_pred']==1, 'area_ha'].sum():.2f} ha</div></div>", unsafe_allow_html=True)
                bk3.markdown(f"<div class='kpi-card top-indigo'><div class='kpi-label'>Active Pipeline</div><div class='kpi-value' style='font-size:1.0rem;'>{batch_res['mode_used']}</div><div class='kpi-sub'>Prithvi: {batch_res['latency_sec']['prithvi_chips_and_emb']}s</div></div>", unsafe_allow_html=True)
                if gtm is not None:
                    f1_str = f"Sugarcane F1: {gtm['sugarcane_f1']:.3f}" if gtm["sugarcane_f1"] is not None else "No Sugarcane in GT"
                    bk4.markdown(f"<div class='kpi-card top-gold'><div class='kpi-label'>Live Accuracy vs `{gtm['gt_column']}`</div><div class='kpi-value'>{gtm['multiclass_oa'] * 100:.1f}%</div><div class='kpi-sub'>{f1_str} (n={gtm['n_evaluated']})</div></div>", unsafe_allow_html=True)
                else:
                    bk4.markdown(f"<div class='kpi-card top-gold'><div class='kpi-label'>Dominant Crop</div><div class='kpi-value'>{out_gdf['predicted_crop'].value_counts().index[0]}</div><div class='kpi-sub'>No GT label column detected</div></div>", unsafe_allow_html=True)

                res_c1, res_c2 = st.columns([0.9, 1.3], gap="large")
                with res_c1:
                    cnts = out_gdf["predicted_crop"].value_counts().sort_values(ascending=True)
                    fig_b = go.Figure(go.Bar(x=cnts.values, y=cnts.index, orientation="h", marker_color=[CROP_BADGE_COLORS.get(c, "#00BFA5") for c in cnts.index], text=[f"{int(v)}" for v in cnts.values], textposition="outside"))
                    fig_b.update_layout(title=dict(text="Predicted Crop Breakdown", font=dict(size=13, color="#0F172A", family="Space Grotesk")), height=320, margin=dict(l=10, r=30, t=38, b=20), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", xaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A")), yaxis=dict(tickfont=dict(color="#0F172A")), font={"family": "Plus Jakarta Sans", "color": "#0F172A"})
                    st.plotly_chart(fig_b, width="stretch", config={"displayModeBar": False})
                with res_c2:
                    show_cols = [c for c in ["feature_id", "predicted_crop", "true_crop", "sugarcane_prob", "area_ha", "top3_probabilities", "lat", "lon"] if c in out_gdf.columns]
                    st.dataframe(out_gdf[show_cols], width="stretch", hide_index=True)

                dl_b1, dl_b2, dl_b3 = st.columns(3)
                csv_bytes = pd.DataFrame(out_gdf.drop(columns=["geometry"])).to_csv(index=False).encode("utf-8")
                safe_export = out_gdf.copy()
                for ecol in safe_export.columns:
                    if ecol != "geometry" and pd.api.types.is_datetime64_any_dtype(safe_export[ecol]):
                        safe_export[ecol] = safe_export[ecol].astype(str)
                tif_bytes = live_mod.export_classified_gdf_to_geotiff_bytes(out_gdf, predictor.classes, CROP_BADGE_COLORS, res_m=30.0)
                dl_b1.download_button("Download Predictions as CSV", data=csv_bytes, file_name="live_polygon_predictions.csv", mime="text/csv", width="stretch")
                dl_b2.download_button("Download Classified GeoJSON", data=safe_export.to_json(default=str).encode("utf-8"), file_name="live_classified_polygons.geojson", mime="application/geo+json", width="stretch")
                dl_b3.download_button("Download Classified GeoTIFF (30m .tif)", data=tif_bytes, file_name="live_classified_polygons_30m.tif", mime="image/tiff", width="stretch")
        except Exception as exc:
            st.error(f"Could not process `{uploaded_file.name}`: {exc}")


@st.fragment
def render_validation_dashboard_fragment() -> None:
    active_model = render_model_config_bar("tab4")
    st.markdown(f"### Locked 20% Holdout Ground-Truth Evaluation — `{active_model}` (N = 3,245 Untouched Polygons)")
    ov_df = load_csv_cached(str(METRICS_DIR / "test_20pct_overall_metrics.csv"))
    pc_df = load_csv_cached(str(METRICS_DIR / "test_20pct_per_crop_report.csv"))
    tw_df = load_csv_cached(str(METRICS_DIR / "twdtw_sensor_comparison.csv"))
    cm_json = load_confusion_matrices_json()
    cm_path = METRICS_DIR / "test_20pct_confusion_matrix.csv"
    sp_df = load_csv_cached(str(METRICS_DIR / "gt_v2_split_summary.csv"))

    if not ov_df.empty:
        ms = get_model_metrics(active_model)
        k1, k2, k3, k4, k5 = st.columns(5)
        for col_w, top_cls, lbl, val, sub in [
            (k1, "top-emerald", f"Binary Sugarcane ROC-AUC ({active_model})", f"{ms['roc_auc']:.4f}", f"PR-AUC: {ms['pr_auc']:.4f} | Bin OA: {ms['bin_oa']:.4f}"),
            (k2, "top-indigo", f"Binary Sugarcane F1 ({active_model})", f"{ms['sugarcane_f1']:.4f}", f"Prec: {ms['sugarcane_precision']:.4f} | Rec: {ms['sugarcane_recall']:.4f}"),
            (k3, "top-sky", f"24-Class Holdout OA ({active_model})", f"{ms['oa']:.4f}", f"Weighted-F1: {ms['weighted_f1']:.4f}"),
            (k4, "top-gold", f"24-Class Macro-F1 ({active_model})", f"{ms['macro_f1']:.4f}", f"OvR ROC-AUC: {ms['mc_roc_auc']:.4f}"),
            (k5, "top-magenta", f"24-Class Cohen Kappa ({active_model})", f"{ms['kappa']:.4f}", "0 Spatial Block Leakage"),
        ]:
            with col_w:
                st.markdown(f"<div class='kpi-card {top_cls}' style='min-height:105px;'><div class='kpi-label'>{lbl}</div><div class='kpi-value'>{val}</div><div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)

    ch_col1, ch_col2 = st.columns(2, gap="large")
    with ch_col1:
        if not pc_df.empty:
            p_models = pc_df["model"].unique().tolist()
            m1_name = active_model if active_model in p_models else p_models[0]
            ref_name = "Prithvi-EO-2.0-600M + LightGBM" if m1_name != "Prithvi-EO-2.0-600M + LightGBM" else "Prithvi-EO-2.0-600M + XGBoost"
            if ref_name not in p_models:
                ref_name = p_models[0]
            m1 = pc_df[pc_df["model"] == m1_name]
            m2 = pc_df[pc_df["model"] == ref_name].set_index("crop_label")
            m1 = m1[~m1["crop_label"].isin(["MACRO_AVG", "WEIGHTED_AVG"])].sort_values("f1_score", ascending=True)

            fig_f1 = go.Figure()
            fig_f1.add_trace(go.Bar(y=m1["crop_label"], x=m1["f1_score"], name=m1_name, orientation="h", marker_color="#00C853", customdata=np.stack([m1["precision"], m1["recall"], m1["support"]], axis=-1), hovertemplate="<b>%{y}</b><br>F1: %{x:.3f}<br>Prec: %{customdata[0]:.3f} | Rec: %{customdata[1]:.3f} | n=%{customdata[2]}<extra></extra>"))
            fig_f1.add_trace(go.Bar(y=m1["crop_label"], x=[float(m2.loc[c, "f1_score"]) for c in m1["crop_label"]], name=f"Ref: {ref_name}", orientation="h", marker_color="#4F46E5"))
            fig_f1.update_layout(
                barmode="group", title=dict(text=f"Per-Crop Holdout F1 — {m1_name}", font=dict(size=13.5, color="#0F172A", family="Space Grotesk")),
                height=590, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=10, r=20, t=52, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(color="#0F172A")),
                xaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0", title_text="F1-Score", tickfont=dict(color="#0F172A")),
                yaxis=dict(tickfont=dict(size=11, color="#0F172A")), font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
            )
            st.plotly_chart(fig_f1, width="stretch")

    with ch_col2:
        matrices = cm_json.get("matrices", {})
        cm_classes = cm_json.get("classes", [])
        if active_model in matrices and cm_classes:
            cm_vals = np.asarray(matrices[active_model], dtype=np.float64)
            cm_cols, cm_rows = cm_classes, cm_classes
        elif cm_path.exists():
            cm_df = pd.read_csv(cm_path, index_col=0)
            cm_vals = cm_df.to_numpy(dtype=np.float64)
            cm_cols, cm_rows = cm_df.columns.tolist(), cm_df.index.tolist()
        else:
            cm_vals = None
        if cm_vals is not None:
            cm_norm = cm_vals / np.maximum(cm_vals.sum(axis=1, keepdims=True), 1.0)
            fig_cm = go.Figure(go.Heatmap(z=cm_norm, x=cm_cols, y=cm_rows, customdata=cm_vals.astype(int), colorscale="Viridis", zmin=0.0, zmax=1.0, hovertemplate="True: <b>%{y}</b><br>Pred: <b>%{x}</b><br>Recall Share: %{z:.1%}<br>Count: %{customdata}<extra></extra>"))
            fig_cm.update_layout(
                title=dict(text=f"24-Class Holdout Confusion Matrix — {active_model}", font=dict(size=13.5, color="#0F172A", family="Space Grotesk")),
                height=590, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=10, r=20, t=52, b=80),
                xaxis=dict(tickangle=-45, tickfont=dict(size=10, color="#0F172A"), title_text="Predicted Crop"),
                yaxis=dict(autorange="reversed", tickfont=dict(size=10, color="#0F172A"), title_text="True Crop"),
                font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
            )
            st.plotly_chart(fig_cm, width="stretch")

    if not ov_df.empty:
        st.markdown("#### Full Benchmark Table (All 8 Production Pipelines on Locked 20% GT)")
        st.dataframe(ov_df, width="stretch", hide_index=True)
    if not tw_df.empty:
        st.markdown("#### TWDTW Sensor Ablation (K=3 K-Medoids: S1 Only vs S2 Only vs S1+S2)")
        st.dataframe(tw_df, width="stretch", hide_index=True)
    if not pc_df.empty:
        st.markdown(f"#### Detailed Per-Crop Classification Report — `{active_model}`")
        st.dataframe(pc_df[pc_df["model"] == active_model].drop(columns=["model"]), width="stretch", hide_index=True)
    if not sp_df.empty:
        with st.expander("View Strict 80% Train / 20% Holdout Dataset Distribution"):
            st.dataframe(sp_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main Command Center Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    predictor = get_cached_predictor()
    presets = load_mandya_demo_presets()

    if "model_choice" not in st.session_state or st.session_state["model_choice"] not in predictor.available_models:
        st.session_state["model_choice"] = predictor.available_models[0]
    for mk in ALL_MODEL_WIDGET_KEYS:
        if mk not in st.session_state or st.session_state[mk] not in predictor.available_models:
            st.session_state[mk] = st.session_state["model_choice"]
    st.session_state["_rendered_app_model"] = st.session_state["model_choice"]

    if "selected_lat" not in st.session_state:
        st.session_state["selected_lat"] = presets["Sugarcane"]["lat"]
        st.session_state["selected_lon"] = presets["Sugarcane"]["lon"]
        st.session_state["selected_gt_hint"] = f"Demo Preset GT: Sugarcane (sample_id={presets['Sugarcane']['sample_id']})"
    if "lat_input_box" not in st.session_state:
        st.session_state["lat_input_box"] = float(st.session_state["selected_lat"])
    if "lon_input_box" not in st.session_state:
        st.session_state["lon_input_box"] = float(st.session_state["selected_lon"])
    if "last_map_click" not in st.session_state:
        st.session_state["last_map_click"] = None
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "cached_point_features" not in st.session_state:
        st.session_state["cached_point_features"] = None
    if "cached_point_key" not in st.session_state:
        st.session_state["cached_point_key"] = None
    if "last_eval_sig" not in st.session_state:
        st.session_state["last_eval_sig"] = None
    if "compare_rows_cache" not in st.session_state:
        st.session_state["compare_rows_cache"] = None
    if "upload_batch_result" not in st.session_state:
        st.session_state["upload_batch_result"] = None

    device_lbl = predictor.device_label
    prithvi_ok = predictor.prithvi_available

    with st.sidebar:
        st.markdown("## 🛰️ Geo-AI Controls")
        st.selectbox("Select Classification Model", options=predictor.available_models, key="sidebar_model_select", on_change=_sync_model, args=("sidebar_model_select",))
        if not prithvi_ok:
            st.caption(CLOUD_MODE_MSG)
        st.markdown(
            f"""
            <div class="sidebar-glass-card">
                <div><span class="sidebar-accent">Active Model:</span> {st.session_state['model_choice']}</div>
                <div><span class="sidebar-accent">Prithvi-600M:</span> {'Ready (CUDA)' if prithvi_ok else 'Cloud CPU Mode'}</div>
                <div><span class="sidebar-accent">Compute:</span> {device_lbl}</div>
                <div><span class="sidebar-accent">Train / Locked GT:</span> 12,983 / 3,245</div>
                <div><span class="sidebar-accent">Mandya Grid:</span> 100 m EPSG:32643</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    prithvi_pill = f"Prithvi-EO-2.0-600M ({device_lbl})" if prithvi_ok else "Cloud CPU Mode (S1+S2 Active)"
    n_models_lbl = f"{len(predictor.available_models)} Model Pipelines"
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Mandya & Karnataka Geo-AI Command Center</div>
            <div class="hero-subtitle">
                WebGL Multi-Modal Sentinel-1 SAR + Sentinel-2 Optical + Prithvi-EO-2.0-600M Intelligence •
                6 Core High-Accuracy Models (8 Selectable Pipelines) verified on Locked 20% Holdout & 100m GeoTIFFs.
            </div>
            <div class="pill-row">
                <span class="status-pill"><span class="dot-emerald"></span> 16,228 GT Polygons</span>
                <span class="status-pill"><span class="dot-cyan"></span> {prithvi_pill}</span>
                <span class="status-pill"><span class="dot-gold"></span> {n_models_lbl}</span>
                <span class="status-pill"><span class="dot-violet"></span> 100m Mandya GeoTIFFs</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Crop Predictor",
            "Mandya Classification Maps",
            "Upload GT Polygon & Batch Predict",
            "Locked 20% GT Validation Dashboard",
        ]
    )

    with tab1:
        render_live_predictor_fragment(presets)
    with tab2:
        render_mandya_map_fragment()
    with tab3:
        render_batch_upload_fragment()
    with tab4:
        render_validation_dashboard_fragment()


if __name__ == "__main__":
    main()
