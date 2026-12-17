"""Mandya & Karnataka Crop Classification — Live 10-Model + Prithvi-600M Interactive Web App.

Run locally:
  streamlit run app/streamlit_app.py

Tabs:
  1. Live Crop Predictor                (Click map / 3 Mandya presets / 10-model + Prithvi toggle)
  2. Mandya Classification Map          (All 3,971 Mandya classified points + filter pills + raster overlay)
  3. Upload GT Polygon & Batch Predict  (.geojson, .json, .gpkg, .kml, zipped .shp -> live GEE + export)
  4. Locked 20% GT Validation Dashboard (Interactive Plotly 24-class F1, confusion heatmap, holdout tables)
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from sklearn.metrics import accuracy_score, f1_score
from shapely.geometry import Point
import streamlit as st
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

live_mod = importlib.import_module("live_inference")
map_mod = importlib.import_module("09_generate_mandya_map")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"
TEST_20_GPKG = PROCESSED_DIR / "test_gt_20pct.gpkg"
MANDYA_PTS_PARQUET = METRICS_DIR / "mandya_points_predictions.parquet"
DISTRICT_SHP = RAW_DIR / "District Boundary" / "District.shp"

st.set_page_config(
    page_title="Mandya Live Crop & Sugarcane Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast vibrant crop palette across all 24 classes
CROP_BADGE_COLORS = {
    "Sugarcane": "#10B981",
    "Paddy": "#0284C7",
    "Ragi": "#F59E0B",
    "Maize": "#EA580C",
    "Coconut": "#15803D",
    "Cotton": "#7C3AED",
    "Soyabean": "#0D9488",
    "Groundnut": "#CA8A04",
    "Sorghum": "#9333EA",
    "Bengalgram": "#E11D48",
    "Chilli": "#DC2626",
    "Sunflower": "#EAB308",
    "Cowpea": "#65A30D",
    "Bajra": "#EC4899",
    "Wheat": "#D97706",
    "Ginger": "#DB2777",
    "Tobacco": "#92400E",
    "Arecanut": "#047857",
    "Greengram": "#14B8A6",
    "Urad": "#6366F1",
    "Tur": "#F43F5E",
    "Mixed": "#84CC16",
    "Others": "#64748B",
    "Fallow": "#475569",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    html, body, [class*="css"], .stApp, p, span, label, h1, h2, h3, h4, h5, div {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1460px; }
    .hero-banner {
        background: linear-gradient(135deg, #047857 0%, #0D9488 55%, #1D4ED8 100%);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 18px;
        color: #FFFFFF !important;
        box-shadow: 0 10px 25px -5px rgba(13, 148, 136, 0.28);
    }
    .hero-title { font-size: 1.80rem; font-weight: 800; letter-spacing: -0.02em; color: #FFFFFF !important; margin: 0 0 6px 0; }
    .hero-subtitle { font-size: 0.94rem; font-weight: 400; color: rgba(255,255,255,0.92) !important; margin: 0 0 12px 0; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 10px; }
    .status-pill {
        display: inline-flex; align-items: center; gap: 6px;
        background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.30);
        padding: 5px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; color: #FFFFFF !important;
    }
    .dot-green { width: 8px; height: 8px; border-radius: 50%; background: #34D399; display: inline-block; }
    .dot-sky   { width: 8px; height: 8px; border-radius: 50%; background: #38BDF8; display: inline-block; }
    .dot-amber { width: 8px; height: 8px; border-radius: 50%; background: #FBBF24; display: inline-block; }
    .config-bar {
        background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 5px solid #0D9488;
        border-radius: 12px; padding: 10px 16px; margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .active-badge {
        display: inline-block; background: #ECFDF5; color: #065F46 !important; border: 1px solid #A7F3D0;
        padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    }
    .kpi-card {
        background: #FFFFFF; border-radius: 14px; padding: 15px 18px;
        border: 1px solid #E2E8F0; box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.06);
        margin-bottom: 12px; min-height: 112px;
    }
    .accent-emerald { border-left: 5px solid #10B981; }
    .accent-indigo  { border-left: 5px solid #4F46E5; }
    .accent-sky     { border-left: 5px solid #0EA5E9; }
    .accent-amber   { border-left: 5px solid #F59E0B; }
    .kpi-label { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #475569 !important; margin-bottom: 5px; }
    .kpi-value { font-size: 1.60rem; font-weight: 800; color: #0F172A !important; line-height: 1.15; }
    .kpi-sub   { font-size: 0.80rem; font-weight: 600; color: #64748B !important; margin-top: 5px; }
    .crop-badge {
        display: inline-block; padding: 6px 16px; border-radius: 10px;
        color: #FFFFFF !important; font-size: 1.30rem; font-weight: 800;
    }
    .panel-card {
        background: #FFFFFF; border-radius: 14px; padding: 16px 20px;
        border: 1px solid #E2E8F0; box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.05); margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: #FFFFFF; padding: 6px 10px; border-radius: 12px; border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 16px; font-weight: 700; color: #334155 !important; }
    .stTabs [aria-selected="true"] { background: #ECFDF5 !important; color: #047857 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing Google Earth Engine & 10-Model Production Bundle...")
def get_cached_predictor() -> Any:
    """Cache GEE connection, live_bundle models, and predictor singleton across reruns."""
    predictor = live_mod.get_predictor()
    predictor._ensure_gee()
    return predictor


@st.cache_resource(show_spinner="Warming Prithvi-EO-2.0-600M-TL CUDA Backbone...")
def warm_prithvi_backbone() -> str:
    """Load Prithvi-EO-2.0-600M-TL weights onto GPU/CPU once per server session."""
    predictor = get_cached_predictor()
    predictor._ensure_prithvi_backbone()
    return str(predictor.device).upper()


@st.cache_data(show_spinner=False)
def load_mandya_demo_presets() -> dict[str, dict[str, Any]]:
    """Load 3 real holdout Mandya fields (Sugarcane, Paddy, Ragi) from test_gt_20pct.gpkg."""
    defaults = {
        "Sugarcane": {"sample_id": 2331, "crop_label": "Sugarcane", "lat": 12.65021, "lon": 77.04821},
        "Paddy": {"sample_id": 177, "crop_label": "Paddy", "lat": 12.39931, "lon": 77.05628},
        "Ragi": {"sample_id": 500, "crop_label": "Ragi", "lat": 12.6012, "lon": 76.7845},
    }
    if not TEST_20_GPKG.exists():
        return defaults
    te = gpd.read_file(TEST_20_GPKG, layer="ground_truth")
    mandya = te[te["district"] == "Mandya"].sort_values("sample_id")
    presets: dict[str, dict[str, Any]] = {}
    for cname in ["Sugarcane", "Paddy", "Ragi"]:
        sub = mandya[mandya["crop_label"] == cname]
        if len(sub) > 0:
            r = sub.iloc[0]
            presets[cname] = {
                "sample_id": int(r["sample_id"]),
                "crop_label": str(r["crop_label"]),
                "lat": round(float(r["lat"]), 6),
                "lon": round(float(r["lon"]), 6),
            }
        else:
            presets[cname] = defaults[cname]
    return presets


@st.cache_data(show_spinner=False)
def load_mandya_points_and_boundary() -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Load precomputed Mandya points predictions + Mandya boundary GeoJSON."""
    pts_df = pd.read_parquet(MANDYA_PTS_PARQUET) if MANDYA_PTS_PARQUET.exists() else pd.DataFrame()
    boundary_gj = None
    if DISTRICT_SHP.exists():
        dgdf = gpd.read_file(DISTRICT_SHP)
        m_bnd = dgdf.loc[dgdf["KGISDist_1"] == "Mandya", ["KGISDist_1", "geometry"]].to_crs("EPSG:4326")
        if not m_bnd.empty:
            boundary_gj = json.loads(m_bnd.to_json())
    return pts_df, boundary_gj


@st.cache_data(show_spinner=False)
def raster_to_wgs84_overlay(tif_path: str, is_binary: bool, classes: list[str]) -> tuple[np.ndarray, list[list[float]]]:
    """Reproject EPSG:32643 classified GeoTIFF to RGBA EPSG:4326 image + Leaflet bounds."""
    with rasterio.open(tif_path) as src:
        dst_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        dst_arr = np.full((height, width), 255, dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
            src_nodata=255,
            dst_nodata=255,
        )
        left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    if is_binary:
        rgba[dst_arr == 0] = [99, 102, 241, 165]    # Indigo for non-sugarcane
        rgba[dst_arr == 1] = [16, 185, 129, 230]    # Emerald for sugarcane
    else:
        for idx, cname in enumerate(classes):
            hx = CROP_BADGE_COLORS.get(cname, "#64748B").lstrip("#")
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            rgba[dst_arr == idx] = [r, g, b, 210]

    return rgba, [[float(bottom), float(left)], [float(top), float(right)]]


def make_sugarcane_gauge_plotly(prob: float, threshold: float) -> go.Figure:
    """Create vibrant Plotly Sugarcane probability gauge."""
    pct = prob * 100.0
    t_pct = threshold * 100.0
    bar_color = "#10B981" if prob >= threshold else "#4F46E5"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "font": {"size": 28, "color": "#0F172A", "family": "Plus Jakarta Sans"}},
            delta={"reference": t_pct, "increasing": {"color": "#059669"}, "decreasing": {"color": "#4F46E5"}, "valueformat": ".1f"},
            title={"text": f"Sugarcane Probability (Thresh: {t_pct:.0f}%)", "font": {"size": 13, "color": "#334155", "family": "Plus Jakarta Sans"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"color": "#0F172A"}},
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "#F1F5F9",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, t_pct], "color": "#EEF2FF"},
                    {"range": [t_pct, 100], "color": "#D1FAE5"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": t_pct},
            },
        )
    )
    fig.update_layout(height=225, margin=dict(l=18, r=18, t=40, b=10), paper_bgcolor="#FFFFFF", font={"family": "Plus Jakarta Sans", "color": "#0F172A"})
    return fig


def make_top3_bar_plotly(top3: list[dict[str, Any]]) -> go.Figure:
    """Create vibrant horizontal Top-3 Crop Probabilities Plotly bar chart."""
    ordered = list(reversed(top3))
    crops = [item["crop"] for item in ordered]
    probs = [item["probability"] * 100.0 for item in ordered]
    colors = ["#94A3B8", "#0EA5E9", "#10B981"][-len(crops):]

    fig = go.Figure(
        go.Bar(
            x=probs, y=crops, orientation="h",
            marker=dict(color=colors, line=dict(color="#0F172A", width=0.5)),
            text=[f"{p:.1f}%" for p in probs], textposition="outside",
            textfont=dict(size=12, color="#0F172A", family="Plus Jakarta Sans"),
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Top-3 Multi-Class Crop Confidence", font=dict(size=13, color="#334155")),
        height=225, margin=dict(l=10, r=42, t=36, b=16),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        xaxis=dict(range=[0, max(105, max(probs) + 18)], ticksuffix="%", gridcolor="#E2E8F0", tickfont=dict(color="#0F172A")),
        yaxis=dict(tickfont=dict(size=12, color="#0F172A")),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    return fig


def make_phenology_plotly(ts_data: dict[str, Any]) -> go.Figure:
    """Interactive 24-step Sentinel-2 Optical + Sentinel-1 SAR Plotly time-series chart."""
    dates = ts_data["dates"]
    rv = ts_data.get("raw_valid_steps", {})
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.11, row_heights=[0.56, 0.44],
        subplot_titles=(
            "Sentinel-2 Optical Vegetation Trajectory (Savitzky–Golay Smoothed)",
            "Sentinel-1 Dual-Pol Radar Trajectory (Cloud-Penetrating SAR)",
        ),
    )
    for name, color, dash_style in [("NDVI", "#10B981", "solid"), ("EVI", "#0EA5E9", "solid"), ("SAVI", "#F59E0B", "dash")]:
        fig.add_trace(
            go.Scatter(
                x=dates, y=ts_data[name], name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers", line=dict(color=color, width=3.0, dash=dash_style), marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=1, col=1,
        )
    for name, color in [("RVI", "#8B5CF6"), ("BR", "#EC4899")]:
        fig.add_trace(
            go.Scatter(
                x=dates, y=ts_data[name], name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers", line=dict(color=color, width=2.8), marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=2, col=1,
        )
    fig.update_layout(
        height=460, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", hovermode="x unified",
        margin=dict(l=45, r=20, t=48, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0, font=dict(size=11, color="#0F172A")),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    fig.update_xaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"))
    fig.update_yaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="Optical Index", row=1, col=1)
    fig.update_yaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="SAR Ratio", row=2, col=1)
    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(size=13, color="#0F172A", family="Plus Jakarta Sans")
    return fig


def _set_target_coords(lat: float, lon: float, gt_hint: str | None = None) -> None:
    st.session_state["selected_lat"] = round(float(lat), 6)
    st.session_state["selected_lon"] = round(float(lon), 6)
    st.session_state["lat_input_box"] = round(float(lat), 6)
    st.session_state["lon_input_box"] = round(float(lon), 6)
    st.session_state["selected_gt_hint"] = gt_hint


def _sync_model(source_key: str) -> None:
    """Keep Sidebar, Tab 1, and Tab 3 model selectors synchronized without rerun loops."""
    val = st.session_state[source_key]
    st.session_state["model_choice"] = val
    for k in ("sidebar_model_select", "cfg_model_tab1", "cfg_model_tab3"):
        st.session_state[k] = val


def _sync_prithvi(source_key: str) -> None:
    """Keep Sidebar, Tab 1, and Tab 3 Prithvi toggles synchronized without rerun loops."""
    val = bool(st.session_state[source_key])
    st.session_state["use_prithvi"] = val
    for k in ("sidebar_prithvi_toggle", "cfg_prithvi_tab1", "cfg_prithvi_tab3"):
        st.session_state[k] = val


def render_model_config_bar(prefix_key: str) -> tuple[str, bool]:
    """Render compact top Model Configuration Bar synchronized cleanly via on_change callbacks."""
    active_model = st.session_state["model_choice"]
    active_prithvi = bool(st.session_state["use_prithvi"])
    badge_txt = f"{active_model} + Prithvi-EO-2.0-600M-TL" if active_prithvi else f"{active_model} (S1 + S2 Only)"
    m_key = f"cfg_model_{prefix_key}"
    p_key = f"cfg_prithvi_{prefix_key}"

    st.markdown('<div class="config-bar">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.4, 1.2, 1.2], vertical_alignment="center")
    with c1:
        st.selectbox(
            "Model Architecture",
            options=live_mod.SUPPORTED_MODELS,
            key=m_key,
            on_change=_sync_model,
            args=(m_key,),
        )
    with c2:
        st.toggle(
            "Enable Prithvi-EO-2.0-600M-TL Fusion",
            key=p_key,
            on_change=_sync_prithvi,
            args=(p_key,),
        )
    with c3:
        st.markdown(f"<div style='text-align:right;'><span class='active-badge'>Active: {badge_txt}</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    return st.session_state["model_choice"], bool(st.session_state["use_prithvi"])


def main() -> None:
    predictor = get_cached_predictor()
    presets = load_mandya_demo_presets()

    # Initialize persistent state keys & mirrored widget defaults cleanly
    if "model_choice" not in st.session_state:
        st.session_state["model_choice"] = live_mod.SUPPORTED_MODELS[0]
    if "use_prithvi" not in st.session_state:
        st.session_state["use_prithvi"] = True
    for mk in ("sidebar_model_select", "cfg_model_tab1", "cfg_model_tab3"):
        if mk not in st.session_state:
            st.session_state[mk] = st.session_state["model_choice"]
    for pk in ("sidebar_prithvi_toggle", "cfg_prithvi_tab1", "cfg_prithvi_tab3"):
        if pk not in st.session_state:
            st.session_state[pk] = st.session_state["use_prithvi"]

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
    if "upload_batch_result" not in st.session_state:
        st.session_state["upload_batch_result"] = None

    # Sidebar Model Configuration Controls (synchronized via on_change callbacks)
    with st.sidebar:
        st.markdown("## Model Configuration")
        st.selectbox(
            "Select Classification Model",
            options=live_mod.SUPPORTED_MODELS,
            key="sidebar_model_select",
            on_change=_sync_model,
            args=("sidebar_model_select",),
        )
        st.toggle(
            "Enable Prithvi-EO-2.0-600M-TL Foundation Model Fusion",
            key="sidebar_prithvi_toggle",
            on_change=_sync_prithvi,
            args=("sidebar_prithvi_toggle",),
        )

        st.markdown("---")
        st.caption(
            f"**Active Pipeline:** `{st.session_state['model_choice']}`\n\n"
            f"**Prithvi-EO-2.0-600M:** `{'ON' if st.session_state['use_prithvi'] else 'OFF'}`\n\n"
            f"**Device:** `{str(predictor.device).upper()}`\n\n"
            "**Training Split:** `train_80pct` (`12,983`)\n\n"
            "**Locked Holdout:** `test_20pct` (`3,245`)"
        )

    device_label = str(predictor.device).upper()
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Mandya & Karnataka Crop Classification — Live Satellite Intelligence</div>
            <div class="hero-subtitle">
                10-Model Multi-Modal Inference (GBDTs, RBF-SVM, TempCNN, 1D-ResNet, InceptionTime, L-TAE, BiGRU+Attn, TWDTW)
                with Toggleable Prithvi-EO-2.0-600M-TL Foundation Fusion & Live Batch GT Upload.
            </div>
            <div class="pill-row">
                <span class="status-pill"><span class="dot-green"></span> GEE High-Volume Connected</span>
                <span class="status-pill"><span class="dot-sky"></span> Prithvi-EO-2.0-600M ({device_label})</span>
                <span class="status-pill"><span class="dot-amber"></span> 16,228 GT Polygons • 24 Crops</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Crop Predictor",
            "Mandya Classification Map",
            "Upload GT Polygon & Batch Predict",
            "Locked 20% GT Validation Dashboard",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE CROP PREDICTOR
    # =========================================================================
    with tab1:
        active_model, active_prithvi = render_model_config_bar("tab1")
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

            m = folium.Map(
                location=[st.session_state["selected_lat"], st.session_state["selected_lon"]],
                zoom_start=12,
                tiles="CartoDB positron",
            )
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
                name="Esri Satellite",
            ).add_to(m)
            folium.Marker(
                [st.session_state["selected_lat"], st.session_state["selected_lon"]],
                tooltip=f"Query Field ({st.session_state['selected_lat']:.5f}, {st.session_state['selected_lon']:.5f})",
                icon=folium.Icon(color="green", icon="crosshairs", prefix="fa"),
            ).add_to(m)
            folium.LayerControl().add_to(m)

            map_out = st_folium(
                m, height=340, width=None, use_container_width=True,
                returned_objects=["last_clicked"], key="live_selector_map",
            )
            if map_out and map_out.get("last_clicked"):
                click_pt = (
                    round(float(map_out["last_clicked"]["lat"]), 6),
                    round(float(map_out["last_clicked"]["lng"]), 6),
                )
                if click_pt != st.session_state["last_map_click"]:
                    st.session_state["last_map_click"] = click_pt
                    _set_target_coords(click_pt[0], click_pt[1], gt_hint=None)
                    st.rerun()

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

            if run_btn:
                with st.status("Running Live Satellite Analysis...", expanded=True) as status:
                    try:
                        def _step_log(msg: str) -> None:
                            status.write(f"• {msg}")

                        if active_prithvi:
                            _step_log("Ensuring Prithvi-EO-2.0-600M-TL backbone is warm on CUDA...")
                            warm_prithvi_backbone()

                        t_live0 = time.perf_counter()
                        feat_bundle = predictor.fetch_features_for_geometry(
                            Point(float(st.session_state["selected_lon"]), float(st.session_state["selected_lat"])),
                            start_date=start_d.isoformat(),
                            end_date=end_d.isoformat(),
                            fetch_prithvi=active_prithvi,
                            progress_callback=_step_log,
                        )
                        _step_log(f"Running {active_model}" + (" + Prithvi-EO-2.0-600M-TL..." if active_prithvi else " (S1 + S2)..."))
                        result = predictor.predict_from_features(
                            feat_bundle,
                            model_name=active_model,
                            use_prithvi=active_prithvi,
                            total_elapsed_override=time.perf_counter() - t_live0,
                        )
                        cur_key = (
                            round(float(st.session_state["selected_lat"]), 6),
                            round(float(st.session_state["selected_lon"]), 6),
                            start_d.isoformat(),
                            end_d.isoformat(),
                        )
                        result["gt_hint"] = st.session_state.get("selected_gt_hint")
                        st.session_state["cached_point_features"] = feat_bundle
                        st.session_state["cached_point_key"] = cur_key
                        st.session_state["last_eval_sig"] = (cur_key, active_model, active_prithvi)
                        st.session_state["prediction_result"] = result
                        status.update(
                            label=f"Analysis Complete — Predicted: {result['predicted_crop']} ({result['latency_sec']['total']:.2f}s)",
                            state="complete", expanded=False,
                        )
                    except Exception as exc:
                        status.update(label="Live Satellite Analysis Failed", state="error", expanded=True)
                        st.error(f"Prediction error: {exc}")
            else:
                # Auto re-predict instantaneously (<1s) whenever Model or Prithvi toggle changes for the cached point
                cur_key = (
                    round(float(st.session_state["selected_lat"]), 6),
                    round(float(st.session_state["selected_lon"]), 6),
                    start_d.isoformat(),
                    end_d.isoformat(),
                )
                desired_sig = (cur_key, active_model, active_prithvi)
                if (
                    st.session_state.get("cached_point_features") is not None
                    and st.session_state.get("cached_point_key") == cur_key
                    and st.session_state.get("last_eval_sig") != desired_sig
                ):
                    try:
                        feat_b = st.session_state["cached_point_features"]
                        if active_prithvi and feat_b.get("emb") is None:
                            with st.spinner("Fetching Prithvi-EO-2.0-600M chip for cached point..."):
                                warm_prithvi_backbone()
                                feat_b = predictor.ensure_prithvi_in_features(feat_b)
                                st.session_state["cached_point_features"] = feat_b
                        re_res = predictor.predict_from_features(
                            feat_b, model_name=active_model, use_prithvi=active_prithvi
                        )
                        re_res["gt_hint"] = st.session_state.get("selected_gt_hint")
                        st.session_state["prediction_result"] = re_res
                        st.session_state["last_eval_sig"] = desired_sig
                    except Exception as exc:
                        st.error(f"Auto re-prediction error: {exc}")

        with right_col:
            st.markdown("### 2. Live Classification & Phenology Output")
            res = st.session_state.get("prediction_result")
            if res is None:
                st.markdown(
                    """
                    <div class="panel-card">
                        <h4 style="margin-top:0; color:#0F172A;">Ready for Real-Time Satellite Classification</h4>
                        <p style="color:#475569; margin-bottom:0;">
                            Choose any of the <b>10 Classification Models</b> + <b>Prithvi-EO-2.0-600M Toggle</b> above,
                            pick a Mandya preset or click the map, and press <b>Run Live Satellite Prediction</b>.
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
                        <div class="kpi-card accent-emerald">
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
                        <div class="kpi-card accent-amber">
                            <div class="kpi-label">Active Model & Latency</div>
                            <div class="kpi-value">{lat_s['total']:.2f} s</div>
                            <div class="kpi-sub"><span class="active-badge">{res['mode_used']}</span></div>
                            <div class="kpi-sub">
                                GEE S1/S2: {lat_s['gee_s1_s2']}s • Chip: {lat_s['gee_prithvi_chip']}s • Inf: {lat_s['inference']}s
                            </div>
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

                st.caption(
                    f"Coordinates: `({res['location']['lat']}, {res['location']['lon']})` | "
                    f"TWDTW Nearest Reference: `{res['twdtw_nearest_crop']}` | "
                    f"Window: `{res['date_range']['start_date']}` to `{res['date_range']['end_date']}`"
                )
                st.markdown('<div class="panel-card" style="padding:10px;">', unsafe_allow_html=True)
                st.plotly_chart(make_phenology_plotly(res["timeseries"]), width="stretch", config={"displayModeBar": True})
                st.markdown("</div>", unsafe_allow_html=True)

                cached_feat = st.session_state.get("cached_point_features")
                if cached_feat is not None:
                    with st.expander("Compare All 10 Models on This Point", expanded=False):
                        if active_prithvi and cached_feat.get("emb") is None:
                            st.info("Enable Prithvi prediction once or toggle Prithvi OFF to compare all 10 S1+S2 models.")
                        else:
                            comp_rows = predictor.compare_all_models_from_features(cached_feat, use_prithvi=active_prithvi)
                            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: MANDYA CLASSIFICATION MAPS (BINARY + ALL-CROP WITH ALL POINTS)
    # =========================================================================
    with tab2:
        st.markdown("### Mandya District — Binary & All-Crop Classification Maps (All Classified Points)")
        pts_df, boundary_gj = load_mandya_points_and_boundary()
        bundle_meta = json.loads((BUNDLE_DIR / "label_encoder.json").read_text(encoding="utf-8"))
        classes = bundle_meta["classes"]

        if pts_df.empty:
            st.warning("Precomputed Mandya points file not found. Run `python src/10_train_live_production.py --complete-bundle`.")
        else:
            f_c1, f_c2, f_c3 = st.columns([1.8, 1.1, 1.1])
            with f_c1:
                filter_pill = st.radio(
                    "Filter Mandya Points",
                    options=["All Points", "Sugarcane Only", "Non-Sugarcane Only", "Holdout 20% GT Only"],
                    index=0, horizontal=True,
                )
            with f_c2:
                crop_opts = ["All Crops"] + sorted(pts_df["predicted_crop"].unique().tolist())
                specific_crop = st.selectbox("Filter by Specific Crop", options=crop_opts, index=0)
            with f_c3:
                show_raster = st.toggle("Overlay 250m Classification Raster", value=True)

            sub_df = pts_df.copy()
            if filter_pill == "Sugarcane Only":
                sub_df = sub_df[sub_df["is_sugarcane_pred"] == 1]
            elif filter_pill == "Non-Sugarcane Only":
                sub_df = sub_df[sub_df["is_sugarcane_pred"] == 0]
            elif filter_pill == "Holdout 20% GT Only":
                sub_df = sub_df[sub_df["split"] == "test_20pct"]

            if specific_crop != "All Crops":
                sub_df = sub_df[sub_df["predicted_crop"] == specific_crop]

            def _build_mandya_dual_folium(is_bin: bool) -> folium.Map:
                fmap = folium.Map(location=[12.56, 76.85], zoom_start=10, tiles="CartoDB positron", prefer_canvas=True)
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery", name="Esri Satellite",
                ).add_to(fmap)
                if boundary_gj is not None:
                    folium.GeoJson(
                        boundary_gj, name="Mandya Boundary",
                        style_function=lambda _: {"color": "#0F172A", "weight": 2.4, "fillOpacity": 0.02},
                    ).add_to(fmap)
                if show_raster:
                    tif_p = MAPS_DIR / ("mandya_sugarcane_binary.tif" if is_bin else "mandya_multicrop.tif")
                    if tif_p.exists():
                        rgba_ov, wgs_bounds = raster_to_wgs84_overlay(str(tif_p), is_bin, classes)
                        folium.raster_layers.ImageOverlay(
                            image=rgba_ov, bounds=wgs_bounds, opacity=0.55,
                            name="250m Binary Raster" if is_bin else "250m All-Crop Raster",
                        ).add_to(fmap)

                fg = folium.FeatureGroup(name=f"Mandya Points ({len(sub_df):,})")
                for rec in sub_df.itertuples(index=False):
                    if is_bin:
                        col_hex = "#10B981" if rec.is_sugarcane_pred == 1 else "#6366F1"
                    else:
                        col_hex = CROP_BADGE_COLORS.get(rec.predicted_crop, "#64748B")
                    split_badge = "Holdout 20% GT" if rec.split == "test_20pct" else "Train 80%"
                    popup_html = (
                        f"<div style='font-family:Plus Jakarta Sans,sans-serif; font-size:12px; min-width:210px;'>"
                        f"<div style='font-weight:800; font-size:13px; color:{col_hex}; margin-bottom:4px;'>"
                        f"Predicted: {rec.predicted_crop}</div>"
                        f"<b>True GT Crop:</b> {rec.true_crop}<br>"
                        f"<b>Sugarcane Prob:</b> {rec.sugarcane_prob * 100:.1f}%<br>"
                        f"<b>Split:</b> {split_badge}<br>"
                        f"<b>Season:</b> {rec.season}<br>"
                        f"<b>Coords:</b> {rec.lat:.5f}, {rec.lon:.5f}</div>"
                    )
                    folium.CircleMarker(
                        location=[float(rec.lat), float(rec.lon)], radius=4.2, color=col_hex,
                        fill=True, fill_color=col_hex, fill_opacity=0.84, weight=0.7,
                        popup=folium.Popup(popup_html, max_width=280),
                    ).add_to(fg)
                fg.add_to(fmap)
                folium.LayerControl().add_to(fmap)
                return fmap

            m_left, m_right = st.columns(2, gap="medium")
            with m_left:
                st.markdown("#### Binary View (Sugarcane vs. Others + Raster)")
                st_folium(_build_mandya_dual_folium(True), height=460, width=None, use_container_width=True, returned_objects=[], key="mandya_bin_dual_map")
            with m_right:
                st.markdown("#### Multi-Crop View (All 24 Crops + Raster)")
                st_folium(_build_mandya_dual_folium(False), height=460, width=None, use_container_width=True, returned_objects=[], key="mandya_mc_dual_map")

            tot_m = len(pts_df)
            sc_cnt = int((pts_df["is_sugarcane_pred"] == 1).sum())
            non_sc_cnt = tot_m - sc_cnt
            m_te = pts_df["split"] == "test_20pct"
            m_hold_oa = accuracy_score(pts_df.loc[m_te, "true_crop"], pts_df.loc[m_te, "predicted_crop"]) if m_te.any() else 0.0
            m_hold_sc_f1 = f1_score(pts_df.loc[m_te, "is_sugarcane_true"], pts_df.loc[m_te, "is_sugarcane_pred"], zero_division=0) if m_te.any() else 0.0

            mk1, mk2, mk3, mk4 = st.columns(4)
            for col_w, acc, lbl, val, sub in [
                (mk1, "accent-sky", "Total Mandya Points (All GT)", f"{tot_m:,}", f"Showing {len(sub_df):,} filtered points"),
                (mk2, "accent-emerald", "Predicted Sugarcane", f"{sc_cnt:,}", f"{100.0 * sc_cnt / max(1, tot_m):.1f}% of Mandya Points"),
                (mk3, "accent-indigo", "Non-Sugarcane / Other Crops", f"{non_sc_cnt:,}", f"{100.0 * non_sc_cnt / max(1, tot_m):.1f}% of Mandya Points"),
                (mk4, "accent-amber", f"Mandya 20% Holdout (n={int(m_te.sum())})", f"OA {m_hold_oa * 100:.1f}%", f"Sugarcane F1: {m_hold_sc_f1:.3f}"),
            ]:
                with col_w:
                    st.markdown(
                        f"<div class='kpi-card {acc}' style='min-height:105px;'><div class='kpi-label'>{lbl}</div><div class='kpi-value'>{val}</div><div class='kpi-sub'>{sub}</div></div>",
                        unsafe_allow_html=True,
                    )

            st.markdown("#### 300-DPI Publication Maps (250 m Classification + All Classified Field Points)")
            bin_pts_png = MAPS_DIR / "mandya_binary_points_map.png"
            mc_pts_png = MAPS_DIR / "mandya_multicrop_points_map.png"
            p_left, p_right = st.columns(2, gap="large")
            with p_left:
                if bin_pts_png.exists():
                    st.image(str(bin_pts_png), caption="Mandya Binary Sugarcane + All Classified GT Points (300 DPI)", width="stretch")
                    st.download_button("Download Binary Points Map PNG", data=bin_pts_png.read_bytes(), file_name="mandya_binary_points_map.png", mime="image/png", width="stretch")
            with p_right:
                if mc_pts_png.exists():
                    st.image(str(mc_pts_png), caption="Mandya All-Crop Multi-Class + All Classified GT Points (300 DPI)", width="stretch")
                    st.download_button("Download All-Crop Points Map PNG", data=mc_pts_png.read_bytes(), file_name="mandya_multicrop_points_map.png", mime="image/png", width="stretch")

            area_csv = METRICS_DIR / "mandya_area_stats.csv"
            if area_csv.exists():
                area_df = pd.read_csv(area_csv)
                st.markdown("#### Mandya Area Breakdown (Taluk, Command Area & Crops)")
                sec_choice = st.selectbox("Filter Section", options=area_df["section"].unique().tolist(), index=0)
                st.dataframe(area_df[area_df["section"] == sec_choice], width="stretch", hide_index=True)
                dl1, dl2, dl3 = st.columns(3)
                dl1.download_button("Area CSV", data=area_csv.read_bytes(), file_name="mandya_area_stats.csv", mime="text/csv", width="stretch")
                if (MAPS_DIR / "mandya_sugarcane_binary.tif").exists():
                    dl2.download_button("Binary GeoTIFF", data=(MAPS_DIR / "mandya_sugarcane_binary.tif").read_bytes(), file_name="mandya_sugarcane_binary.tif", mime="image/tiff", width="stretch")
                if (MAPS_DIR / "mandya_multicrop.tif").exists():
                    dl3.download_button("Multi-Crop GeoTIFF", data=(MAPS_DIR / "mandya_multicrop.tif").read_bytes(), file_name="mandya_multicrop.tif", mime="image/tiff", width="stretch")

    # =========================================================================
    # TAB 3: UPLOAD GT POLYGON & BATCH LIVE PREDICT
    # =========================================================================
    with tab3:
        st.markdown("### Upload Any Ground-Truth Polygon File & Run Live Satellite Prediction")
        batch_model, batch_prithvi = render_model_config_bar("tab3")

        up_c1, up_c2 = st.columns([1.1, 1.0], gap="large")
        with up_c1:
            uploaded_file = st.file_uploader(
                "Upload polygon vector file (.geojson, .json, .gpkg, .kml, or zipped Shapefile .zip)",
                type=["geojson", "json", "gpkg", "kml", "zip"],
                key="batch_polygon_uploader",
            )
        with up_c2:
            bd1, bd2 = st.columns(2)
            with bd1:
                b_start = st.date_input("Batch Start Date", value=date(2025, 6, 1), key="b_start")
            with bd2:
                b_end = st.date_input("Batch End Date", value=date(2026, 6, 1), key="b_end")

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

                up_gdf: gpd.GeoDataFrame = st.session_state["uploaded_gdf"]
                st.success(f"Loaded **{len(up_gdf)} polygons** from `{uploaded_file.name}` (automatically aligned to EPSG:4326). Up to 100 polygons supported per live batch.")

                batch_btn = st.button("Run Live Prediction on Uploaded Polygons", type="primary", width="stretch")

                if batch_btn:
                    prog_bar = st.progress(0.0, text="Starting batch live satellite extraction...")
                    try:
                        if batch_prithvi:
                            prog_bar.progress(0.05, text="Warming Prithvi-EO-2.0-600M-TL CUDA backbone...")
                            warm_prithvi_backbone()

                        def _on_prog(frac: float, msg: str) -> None:
                            prog_bar.progress(frac, text=msg)

                        batch_res = predictor.predict_gdf(
                            up_gdf,
                            start_date=b_start.isoformat(),
                            end_date=b_end.isoformat(),
                            use_prithvi=batch_prithvi,
                            model_name=batch_model,
                            max_polygons=100,
                            progress_callback=_on_prog,
                        )
                        st.session_state["upload_batch_result"] = batch_res
                    except Exception as exc:
                        st.error(f"Batch live inference error: {exc}")

                # Render either Classified Map (after prediction) or Preview Map (before prediction)
                batch_res = st.session_state.get("upload_batch_result")
                if batch_res is None:
                    minx, miny, maxx, maxy = up_gdf.total_bounds
                    pm = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12, tiles="CartoDB positron")
                    preview_df = up_gdf.iloc[:100][["geometry"]].copy()
                    folium.GeoJson(
                        preview_df.to_json(),
                        name="Uploaded Polygons Preview",
                        style_function=lambda _: {"color": "#0284C7", "weight": 2.0, "fillColor": "#38BDF8", "fillOpacity": 0.25},
                    ).add_to(pm)
                    pm.fit_bounds([[miny, minx], [maxy, maxx]])
                    st_folium(pm, height=400, width=None, use_container_width=True, returned_objects=[], key="upload_preview_map")
                else:
                    out_gdf: gpd.GeoDataFrame = batch_res["gdf"]
                    minx, miny, maxx, maxy = out_gdf.total_bounds
                    cm_map = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12, tiles="CartoDB positron")
                    folium.TileLayer(
                        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                        attr="Esri World Imagery", name="Esri Satellite",
                    ).add_to(cm_map)

                    for rec_idx in range(len(out_gdf)):
                        r = out_gdf.iloc[rec_idx]
                        pred_c = str(r["predicted_crop"])
                        fill_col = "#10B981" if pred_c == "Sugarcane" else CROP_BADGE_COLORS.get(pred_c, "#6366F1")
                        true_line = f"<b>True GT:</b> {r['true_crop']}<br>" if "true_crop" in out_gdf.columns else ""
                        p_html = (
                            f"<div style='font-family:Plus Jakarta Sans,sans-serif; font-size:12px; min-width:220px;'>"
                            f"<div style='font-weight:800; color:{fill_col}; font-size:13px;'>Predicted: {pred_c}</div>"
                            f"{true_line}"
                            f"<b>Sugarcane Prob:</b> {r['sugarcane_prob'] * 100:.1f}%<br>"
                            f"<b>Top-3:</b> {r['top3_probabilities']}<br>"
                            f"<b>Area:</b> {r['area_ha']:.3f} ha"
                            f"</div>"
                        )
                        gj_feat = json.loads(gpd.GeoSeries([r.geometry], crs="EPSG:4326").to_json())
                        folium.GeoJson(
                            gj_feat,
                            style_function=lambda _, c=fill_col: {"color": "#0F172A", "weight": 1.6, "fillColor": c, "fillOpacity": 0.68},
                            popup=folium.Popup(p_html, max_width=300),
                        ).add_to(cm_map)

                    cm_map.fit_bounds([[miny, minx], [maxy, maxx]])
                    folium.LayerControl().add_to(cm_map)
                    st_folium(cm_map, height=450, width=None, use_container_width=True, returned_objects=[], key="upload_classified_map")

                    # Batch Summary KPI Cards (with live GT Accuracy & Sugarcane F1 if ground-truth column detected)
                    sc_n = int(out_gdf["is_sugarcane_pred"].sum())
                    tot_ha = float(out_gdf["area_ha"].sum())
                    gtm = batch_res.get("gt_metrics")
                    bk1, bk2, bk3, bk4 = st.columns(4)
                    bk1.markdown(f"<div class='kpi-card accent-sky'><div class='kpi-label'>Polygons Classified</div><div class='kpi-value'>{len(out_gdf)}</div><div class='kpi-sub'>Total Area: {tot_ha:.2f} ha • {batch_res['latency_sec']['total']}s</div></div>", unsafe_allow_html=True)
                    bk2.markdown(f"<div class='kpi-card accent-emerald'><div class='kpi-label'>Predicted Sugarcane</div><div class='kpi-value'>{sc_n} ({100.0 * sc_n / max(1, len(out_gdf)):.1f}%)</div><div class='kpi-sub'>{out_gdf.loc[out_gdf['is_sugarcane_pred']==1, 'area_ha'].sum():.2f} ha</div></div>", unsafe_allow_html=True)
                    bk3.markdown(f"<div class='kpi-card accent-indigo'><div class='kpi-label'>Active Pipeline</div><div class='kpi-value' style='font-size:1.05rem;'>{batch_res['mode_used']}</div><div class='kpi-sub'>Prithvi: {batch_res['latency_sec']['prithvi_chips_and_emb']}s</div></div>", unsafe_allow_html=True)
                    if gtm is not None:
                        f1_str = f"Sugarcane F1: {gtm['sugarcane_f1']:.3f}" if gtm["sugarcane_f1"] is not None else "No Sugarcane in GT"
                        bk4.markdown(f"<div class='kpi-card accent-amber'><div class='kpi-label'>Live Accuracy vs `{gtm['gt_column']}`</div><div class='kpi-value'>{gtm['multiclass_oa'] * 100:.1f}%</div><div class='kpi-sub'>{f1_str} (n={gtm['n_evaluated']})</div></div>", unsafe_allow_html=True)
                    else:
                        top_c = out_gdf["predicted_crop"].value_counts().index[0]
                        bk4.markdown(f"<div class='kpi-card accent-amber'><div class='kpi-label'>Dominant Crop</div><div class='kpi-value'>{top_c}</div><div class='kpi-sub'>No GT label column detected</div></div>", unsafe_allow_html=True)

                    res_c1, res_c2 = st.columns([0.9, 1.3], gap="large")
                    with res_c1:
                        cnts = out_gdf["predicted_crop"].value_counts().sort_values(ascending=True)
                        fig_b = go.Figure(
                            go.Bar(
                                x=cnts.values, y=cnts.index, orientation="h",
                                marker_color=[CROP_BADGE_COLORS.get(c, "#0D9488") for c in cnts.index],
                                text=[f"{int(v)}" for v in cnts.values], textposition="outside",
                            )
                        )
                        fig_b.update_layout(
                            title=dict(text="Predicted Crop Breakdown (Uploaded File)", font=dict(size=13, color="#0F172A")),
                            height=320, margin=dict(l=10, r=30, t=38, b=20),
                            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                            xaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A")),
                            yaxis=dict(tickfont=dict(color="#0F172A")),
                            font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
                        )
                        st.plotly_chart(fig_b, width="stretch", config={"displayModeBar": False})

                    with res_c2:
                        show_cols = [c for c in ["feature_id", "predicted_crop", "true_crop", "sugarcane_prob", "area_ha", "top3_probabilities", "lat", "lon"] if c in out_gdf.columns]
                        st.dataframe(out_gdf[show_cols], width="stretch", hide_index=True)

                    dl_b1, dl_b2 = st.columns(2)
                    csv_bytes = pd.DataFrame(out_gdf.drop(columns=["geometry"])).to_csv(index=False).encode("utf-8")
                    safe_export = out_gdf.copy()
                    for ecol in safe_export.columns:
                        if ecol != "geometry" and pd.api.types.is_datetime64_any_dtype(safe_export[ecol]):
                            safe_export[ecol] = safe_export[ecol].astype(str)
                    gj_bytes = safe_export.to_json(default=str).encode("utf-8")
                    dl_b1.download_button("Download Predictions as CSV", data=csv_bytes, file_name="live_polygon_predictions.csv", mime="text/csv", width="stretch")
                    dl_b2.download_button("Download Classified GeoJSON", data=gj_bytes, file_name="live_classified_polygons.geojson", mime="application/geo+json", width="stretch")
            except Exception as exc:
                st.error(f"Could not process uploaded file `{uploaded_file.name}`: {exc}")

    # =========================================================================
    # TAB 4: LOCKED 20% GT VALIDATION DASHBOARD
    # =========================================================================
    with tab4:
        st.markdown("### Locked 20% Holdout Ground-Truth Evaluation (N = 3,245 Untouched Polygons)")
        ov_path = METRICS_DIR / "test_20pct_overall_metrics.csv"
        pc_path = METRICS_DIR / "test_20pct_per_crop_report.csv"
        cm_path = METRICS_DIR / "test_20pct_confusion_matrix.csv"
        sp_path = METRICS_DIR / "gt_v2_split_summary.csv"

        if ov_path.exists():
            ov_df = pd.read_csv(ov_path)
            best_bin = ov_df[(ov_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)") & (ov_df["task"] == "binary")].iloc[0]
            best_mc = ov_df[(ov_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)") & (ov_df["task"] == "multiclass")].iloc[0]

            k1, k2, k3, k4, k5 = st.columns(5)
            for col_w, accent, lbl, val, sub in [
                (k1, "accent-emerald", "Binary Sugarcane ROC-AUC", f"{best_bin['roc_auc']:.4f}", f"PR-AUC: {best_bin['pr_auc']:.4f}"),
                (k2, "accent-indigo", "Binary Sugarcane F1", f"{best_bin['sugarcane_f1']:.4f}", f"Recall: {best_bin['sugarcane_recall']:.4f}"),
                (k3, "accent-sky", "24-Class Holdout OA", f"{best_mc['oa']:.4f}", f"Weighted-F1: {best_mc['weighted_f1']:.4f}"),
                (k4, "accent-amber", "24-Class Macro-F1", f"{best_mc['macro_f1']:.4f}", f"OvR AUC: {best_mc['roc_auc']:.4f}"),
                (k5, "accent-emerald", "24-Class Cohen Kappa", f"{best_mc['kappa']:.4f}", "0 Spatial Block Leakage"),
            ]:
                with col_w:
                    st.markdown(
                        f"<div class='kpi-card {accent}' style='min-height:105px;'><div class='kpi-label'>{lbl}</div><div class='kpi-value'>{val}</div><div class='kpi-sub'>{sub}</div></div>",
                        unsafe_allow_html=True,
                    )

        ch_col1, ch_col2 = st.columns(2, gap="large")
        with ch_col1:
            if pc_path.exists():
                pc_df = pd.read_csv(pc_path)
                m1 = pc_df[pc_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)"]
                m2 = pc_df[pc_df["model"] == "Fast S1+S2 Ensemble (LGB+LTAE)"].set_index("crop_label")
                m1 = m1[~m1["crop_label"].isin(["MACRO_AVG", "WEIGHTED_AVG"])].sort_values("f1_score", ascending=True)

                fig_f1 = go.Figure()
                fig_f1.add_trace(
                    go.Bar(
                        y=m1["crop_label"], x=m1["f1_score"], name="Full Prithvi+S1+S2 (LGB+XGB)", orientation="h",
                        marker_color="#10B981", customdata=np.stack([m1["precision"], m1["recall"], m1["support"]], axis=-1),
                        hovertemplate="<b>%{y}</b><br>F1: %{x:.3f}<br>Prec: %{customdata[0]:.3f} | Rec: %{customdata[1]:.3f} | n=%{customdata[2]}<extra></extra>",
                    )
                )
                fig_f1.add_trace(
                    go.Bar(
                        y=m1["crop_label"], x=[float(m2.loc[c, "f1_score"]) for c in m1["crop_label"]],
                        name="Fast S1+S2 (LGB+LTAE)", orientation="h", marker_color="#4F46E5",
                    )
                )
                fig_f1.update_layout(
                    barmode="group", title=dict(text="Per-Crop Holdout F1 Across All 24 Crop Classes", font=dict(size=14, color="#0F172A")),
                    height=600, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=10, r=20, t=52, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(color="#0F172A")),
                    xaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0", title_text="F1-Score", tickfont=dict(color="#0F172A")),
                    yaxis=dict(tickfont=dict(size=11, color="#0F172A")), font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
                )
                st.plotly_chart(fig_f1, width="stretch")

        with ch_col2:
            if cm_path.exists():
                cm_df = pd.read_csv(cm_path, index_col=0)
                cm_vals = cm_df.to_numpy(dtype=np.float64)
                cm_norm = cm_vals / np.maximum(cm_vals.sum(axis=1, keepdims=True), 1.0)
                fig_cm = go.Figure(
                    go.Heatmap(
                        z=cm_norm, x=cm_df.columns.tolist(), y=cm_df.index.tolist(), customdata=cm_vals.astype(int),
                        colorscale="Tealgrn", zmin=0.0, zmax=1.0,
                        hovertemplate="True: <b>%{y}</b><br>Pred: <b>%{x}</b><br>Recall Share: %{z:.1%}<br>Count: %{customdata}<extra></extra>",
                    )
                )
                fig_cm.update_layout(
                    title=dict(text="Interactive 24-Class Row-Normalized Confusion Matrix", font=dict(size=14, color="#0F172A")),
                    height=600, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=10, r=20, t=52, b=80),
                    xaxis=dict(tickangle=-45, tickfont=dict(size=10, color="#0F172A"), title_text="Predicted Crop"),
                    yaxis=dict(autorange="reversed", tickfont=dict(size=10, color="#0F172A"), title_text="True Crop"),
                    font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
                )
                st.plotly_chart(fig_cm, width="stretch")

        if ov_path.exists():
            st.markdown("#### Full Benchmark Table (All Production Models on Locked 20% GT)")
            st.dataframe(pd.read_csv(ov_path), width="stretch", hide_index=True)
        if pc_path.exists():
            pc_df = pd.read_csv(pc_path)
            st.markdown("#### Detailed Per-Crop Classification Report")
            model_sel = st.selectbox("Select Model", options=pc_df["model"].unique().tolist(), index=0)
            st.dataframe(pc_df[pc_df["model"] == model_sel].drop(columns=["model"]), width="stretch", hide_index=True)
        if sp_path.exists():
            with st.expander("View Strict 80% Train / 20% Holdout Dataset Distribution"):
                st.dataframe(pd.read_csv(sp_path), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
