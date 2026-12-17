"""Mandya & Karnataka Crop Classification — Vibrant Live Prithvi-EO-2.0 Streamlit App.

Run locally:
  streamlit run app/streamlit_app.py

Tabs:
  1. Live Crop Predictor            (Click map / 3 Mandya presets / polygon upload -> GEE + Prithvi-600M)
  2. Mandya Classification Maps     (Interactive GeoTIFF overlay + 300-DPI maps + Taluk/Command charts & exports)
  3. Locked 20% GT Validation       (Interactive Plotly 24-class F1, confusion heatmap, and holdout tables)
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
import streamlit as st
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

live_mod = importlib.import_module("live_inference")
map_mod = importlib.import_module("09_generate_mandya_map")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"
TEST_20_GPKG = PROCESSED_DIR / "test_gt_20pct.gpkg"

st.set_page_config(
    page_title="Mandya Live Crop & Sugarcane Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Vibrant crop pill badge colors
CROP_BADGE_COLORS = {
    "Sugarcane": "#059669",
    "Paddy": "#0284C7",
    "Ragi": "#D97706",
    "Maize": "#EA580C",
    "Coconut": "#15803D",
    "Cotton": "#7C3AED",
    "Soyabean": "#0D9488",
    "Groundnut": "#CA8A04",
    "Sorghum": "#B45309",
    "Bengalgram": "#E11D48",
    "Chilli": "#DC2626",
    "Sunflower": "#EAB308",
    "Cowpea": "#65A30D",
    "Bajra": "#9333EA",
    "Wheat": "#D97706",
    "Ginger": "#DB2777",
    "Tobacco": "#92400E",
    "Arecanut": "#047857",
    "Fallow": "#64748B",
}

# Custom Plus Jakarta Sans CSS + Executive Hero Banner + Elevated White KPI Cards
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    html, body, [class*="css"], .stApp, p, span, label, h1, h2, h3, h4, h5, div {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #047857 0%, #0D9488 55%, #1D4ED8 100%);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        color: #FFFFFF !important;
        box-shadow: 0 10px 25px -5px rgba(13, 148, 136, 0.28);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF !important;
        margin: 0 0 6px 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        font-weight: 400;
        color: rgba(255, 255, 255, 0.92) !important;
        margin: 0 0 14px 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.30);
        backdrop-filter: blur(6px);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #FFFFFF !important;
    }
    .dot-green {
        width: 8px; height: 8px; border-radius: 50%; background: #34D399; display: inline-block;
    }
    .dot-sky {
        width: 8px; height: 8px; border-radius: 50%; background: #38BDF8; display: inline-block;
    }
    .dot-amber {
        width: 8px; height: 8px; border-radius: 50%; background: #FBBF24; display: inline-block;
    }
    .kpi-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 18px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.06);
        margin-bottom: 12px;
        min-height: 118px;
    }
    .accent-emerald { border-left: 5px solid #10B981; }
    .accent-indigo  { border-left: 5px solid #4F46E5; }
    .accent-sky     { border-left: 5px solid #0EA5E9; }
    .accent-amber   { border-left: 5px solid #F59E0B; }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569 !important;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A !important;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.80rem;
        font-weight: 600;
        color: #64748B !important;
        margin-top: 6px;
    }
    .crop-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 10px;
        color: #FFFFFF !important;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }
    .panel-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 20px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.05);
        margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #FFFFFF;
        padding: 6px 10px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 700;
        color: #334155 !important;
    }
    .stTabs [aria-selected="true"] {
        background: #ECFDF5 !important;
        color: #047857 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing Google Earth Engine & Production Ensemble...")
def get_cached_predictor() -> Any:
    """Cache GEE connection, live_bundle models, and predictor singleton across reruns."""
    predictor = live_mod.get_predictor()
    predictor._ensure_gee()
    return predictor


@st.cache_resource(show_spinner="Warming Prithvi-EO-2.0-600M-TL CUDA Backbone...")
def warm_prithvi_backbone() -> str:
    """Cache Prithvi-EO-2.0-600M-TL GPU weights once per server process."""
    predictor = get_cached_predictor()
    predictor._ensure_prithvi_backbone()
    return str(predictor.device).upper()


@st.cache_data(show_spinner=False)
def load_mandya_demo_presets() -> dict[str, dict[str, Any]]:
    """Dynamically load 3 locked holdout Mandya fields (Sugarcane, Paddy, Ragi) from test_gt_20pct.gpkg."""
    defaults = {
        "Sugarcane": {"sample_id": 2331, "crop_label": "Sugarcane", "lat": 12.5218, "lon": 76.8951, "season": "Holdout"},
        "Paddy": {"sample_id": 177, "crop_label": "Paddy", "lat": 12.5364, "lon": 76.8542, "season": "Holdout"},
        "Ragi": {"sample_id": 500, "crop_label": "Ragi", "lat": 12.6012, "lon": 76.7845, "season": "Holdout"},
    }
    if not TEST_20_GPKG.exists():
        return defaults
    import geopandas as gpd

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
                "season": str(r.get("season", "Holdout")),
            }
        else:
            presets[cname] = defaults[cname]
    return presets


@st.cache_data(show_spinner=False)
def raster_to_wgs84_overlay(tif_path: str, is_binary: bool, classes: list[str]) -> tuple[np.ndarray, list[list[float]]]:
    """Reproject EPSG:32643 classified GeoTIFF to RGBA EPSG:4326 image + Leaflet bounds."""
    with rasterio.open(tif_path) as src:
        dst_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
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
        rgba[dst_arr == 0] = [16, 185, 129, 175]   # vibrant emerald for other cropland
        rgba[dst_arr == 1] = [225, 29, 72, 235]    # vivid crimson-rose for Sugarcane
    else:
        for idx, cname in enumerate(classes):
            hx = map_mod.CROP_PALETTE.get(cname, "#64748B").lstrip("#")
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            rgba[dst_arr == idx] = [r, g, b, 220]

    bounds = [[float(bottom), float(left)], [float(top), float(right)]]
    return rgba, bounds


def make_sugarcane_gauge_plotly(prob: float, threshold: float) -> go.Figure:
    """Create vibrant Plotly Sugarcane probability gauge (Emerald #10B981 vs Indigo #4F46E5)."""
    pct = prob * 100.0
    t_pct = threshold * 100.0
    bar_color = "#10B981" if prob >= threshold else "#4F46E5"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "font": {"size": 30, "color": "#0F172A", "family": "Plus Jakarta Sans"}},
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
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="#FFFFFF",
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    return fig


def make_top3_bar_plotly(top3: list[dict[str, Any]]) -> go.Figure:
    """Create vibrant horizontal Top-3 Crop Probabilities Plotly bar chart."""
    ordered = list(reversed(top3))
    crops = [item["crop"] for item in ordered]
    probs = [item["probability"] * 100.0 for item in ordered]
    palette = ["#94A3B8", "#0EA5E9", "#10B981"]
    colors = palette[-len(crops):]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=crops,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0F172A", width=0.5)),
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
            textfont=dict(size=12, color="#0F172A", family="Plus Jakarta Sans"),
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Top-3 Multi-Class Crop Confidence", font=dict(size=13, color="#334155")),
        height=230,
        margin=dict(l=10, r=42, t=38, b=18),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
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
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.56, 0.44],
        subplot_titles=(
            "Sentinel-2 Optical Vegetation Trajectory (Savitzky–Golay Smoothed)",
            "Sentinel-1 Dual-Pol Radar Trajectory (Cloud-Penetrating SAR)",
        ),
    )

    optical_specs = [
        ("NDVI", "#10B981", "solid"),
        ("EVI", "#0EA5E9", "solid"),
        ("SAVI", "#F59E0B", "dash"),
    ]
    for name, color, dash_style in optical_specs:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ts_data[name],
                name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers",
                line=dict(color=color, width=3.0, dash=dash_style),
                marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    sar_specs = [
        ("RVI", "#8B5CF6", "solid"),
        ("BR", "#EC4899", "solid"),
    ]
    for name, color, dash_style in sar_specs:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ts_data[name],
                name=f"{name} (obs={rv.get(name, 24)})",
                mode="lines+markers",
                line=dict(color=color, width=2.8, dash=dash_style),
                marker=dict(size=5, color=color),
                hovertemplate=f"<b>{name}</b>: %{{y:.4f}}<br>%{{x}}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        height=470,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        margin=dict(l=45, r=20, t=48, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#0F172A"),
            bgcolor="rgba(255,255,255,0.9)",
        ),
        font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
    )
    fig.update_xaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"))
    fig.update_yaxes(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="Index Value", row=1, col=1)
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


def main() -> None:
    # Initialize GEE + Bundle + Presets cleanly once
    predictor = get_cached_predictor()
    presets = load_mandya_demo_presets()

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

    device_label = str(predictor.device).upper()

    # Hero Gradient Header Banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Mandya & Karnataka Crop Classification — Live Satellite Intelligence</div>
            <div class="hero-subtitle">
                Multi-Modal Sentinel-1 SAR + Sentinel-2 Optical + Prithvi-EO-2.0-600M Foundation Fusion
                trained on strict 80% spatial blocks (24 crops) & verified on 3,245 locked holdout fields.
            </div>
            <div class="pill-row">
                <span class="status-pill"><span class="dot-green"></span> GEE High-Volume Connected</span>
                <span class="status-pill"><span class="dot-sky"></span> Prithvi-EO-2.0-600M Ready ({device_label})</span>
                <span class="status-pill"><span class="dot-amber"></span> 16,228 GT Polygons • 24 Crops</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Live Crop Predictor",
            "Mandya Classification Maps",
            "Locked 20% GT Validation Dashboard",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE CROP PREDICTOR
    # =========================================================================
    with tab1:
        left_col, right_col = st.columns([1.02, 1.18], gap="large")

        with left_col:
            st.markdown("### 1. Select Field or Click Map")
            st.caption("One-click held-out Mandya Ground-Truth test points (from locked `test_gt_20pct.gpkg`):")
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

            # Interactive selector map (returned_objects=['last_clicked'] avoids zoom/pan rerun loops)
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
                m,
                height=340,
                width=None,
                use_container_width=True,
                returned_objects=["last_clicked"],
                key="live_selector_map",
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

            mode_choice = st.radio(
                "Inference Pipeline Mode",
                options=[
                    "Full Prithvi-EO-2.0-600M + S1 + S2 Ensemble (LGB+XGB)",
                    "Fast S1 + S2 Live Fallback (LGB+LTAE, instant no-chip)",
                ],
                index=0,
            )
            use_prithvi = mode_choice.startswith("Full Prithvi")

            d1, d2 = st.columns(2)
            with d1:
                start_d = st.date_input("Start Date", value=date(2025, 6, 1))
            with d2:
                end_d = st.date_input("End Date", value=date(2026, 6, 1))

            uploaded = st.file_uploader(
                "Optional: Upload Field Polygon (.geojson / .json / zipped .shp)",
                type=["geojson", "json", "zip"],
            )

            run_btn = st.button("Run Live Satellite Prediction", type="primary", width="stretch")

            if run_btn:
                with st.status("Running Live Satellite Analysis...", expanded=True) as status:
                    try:
                        def _step_log(msg: str) -> None:
                            status.write(f"• {msg}")

                        if use_prithvi:
                            _step_log("Ensuring Prithvi-EO-2.0-600M-TL backbone is warm on CUDA...")
                            warm_prithvi_backbone()

                        if uploaded is not None:
                            raw_bytes = uploaded.getvalue()
                            if uploaded.name.lower().endswith(".zip"):
                                with tempfile.TemporaryDirectory() as tmpdir:
                                    zpath = Path(tmpdir) / "upload.zip"
                                    zpath.write_bytes(raw_bytes)
                                    with zipfile.ZipFile(zpath, "r") as zf:
                                        zf.extractall(tmpdir)
                                    shps = list(Path(tmpdir).rglob("*.shp"))
                                    if not shps:
                                        raise ValueError("No .shp file found inside uploaded ZIP.")
                                    result = predictor.predict_vector_file(
                                        shps[0],
                                        start_date=start_d.isoformat(),
                                        end_date=end_d.isoformat(),
                                        use_prithvi=use_prithvi,
                                        progress_callback=_step_log,
                                    )
                            else:
                                gj = json.loads(raw_bytes.decode("utf-8"))
                                result = predictor.predict_geojson(
                                    gj,
                                    start_date=start_d.isoformat(),
                                    end_date=end_d.isoformat(),
                                    use_prithvi=use_prithvi,
                                    progress_callback=_step_log,
                                )
                        else:
                            result = predictor.predict_point(
                                lat=float(st.session_state["selected_lat"]),
                                lon=float(st.session_state["selected_lon"]),
                                start_date=start_d.isoformat(),
                                end_date=end_d.isoformat(),
                                use_prithvi=use_prithvi,
                                progress_callback=_step_log,
                            )

                        result["gt_hint"] = st.session_state.get("selected_gt_hint")
                        st.session_state["prediction_result"] = result
                        status.update(
                            label=f"Analysis Complete — Predicted: {result['predicted_crop']} ({result['latency_sec']['total']:.2f}s)",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as exc:
                        status.update(label="Live Satellite Analysis Failed", state="error", expanded=True)
                        st.error(f"Prediction error: {exc}")

        with right_col:
            st.markdown("### 2. Live Classification & Phenology Output")
            res = st.session_state.get("prediction_result")
            if res is None:
                st.markdown(
                    """
                    <div class="panel-card">
                        <h4 style="margin-top:0; color:#0F172A;">Ready for Real-Time Satellite Classification</h4>
                        <p style="color:#475569; margin-bottom:0;">
                            Select one of the <b>3 Mandya Holdout Presets</b> or click any field on the map,
                            then press <b>Run Live Satellite Prediction</b> to query live Sentinel-1 (RVI, BR),
                            Sentinel-2 (NDVI, EVI, SAVI), and Prithvi-EO-2.0-600M chips from Google Earth Engine.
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
                            <div class="kpi-label">Mode & Live Latency</div>
                            <div class="kpi-value">{lat_s['total']:.2f} s</div>
                            <div class="kpi-sub">{res['mode_used']}</div>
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
                    st.plotly_chart(
                        make_sugarcane_gauge_plotly(res["sugarcane_prob"], res["sugarcane_threshold"]),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                with b_col:
                    st.markdown('<div class="panel-card" style="padding:8px;">', unsafe_allow_html=True)
                    st.plotly_chart(
                        make_top3_bar_plotly(res["top3_crops"]),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

                st.caption(
                    f"Coordinates: `({res['location']['lat']}, {res['location']['lon']})` | "
                    f"TWDTW Nearest Reference Template: `{res['twdtw_nearest_crop']}` | "
                    f"Window: `{res['date_range']['start_date']}` to `{res['date_range']['end_date']}`"
                )

                st.markdown('<div class="panel-card" style="padding:10px;">', unsafe_allow_html=True)
                st.plotly_chart(
                    make_phenology_plotly(res["timeseries"]),
                    width="stretch",
                    config={"displayModeBar": True},
                )
                st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================================
    # TAB 2: MANDYA CLASSIFICATION MAPS
    # =========================================================================
    with tab2:
        st.markdown("### Mandya District Wall-to-Wall Classification Maps (250 m, Jun 2025 – May 2026)")
        bundle_meta = json.loads((BUNDLE_DIR / "label_encoder.json").read_text(encoding="utf-8"))
        classes = bundle_meta["classes"]

        layer_choice = st.radio(
            "Select Classification Map Layer",
            options=["Binary Sugarcane Map", "24-Class Multi-Crop Map"],
            horizontal=True,
        )
        is_bin_layer = layer_choice.startswith("Binary")
        tif_file = MAPS_DIR / ("mandya_sugarcane_binary.tif" if is_bin_layer else "mandya_multicrop.tif")
        png_file = MAPS_DIR / ("mandya_binary_map.png" if is_bin_layer else "mandya_multicrop_map.png")
        area_csv = METRICS_DIR / "mandya_area_stats.csv"

        m_col1, m_col2 = st.columns([1.15, 1.0], gap="large")
        with m_col1:
            if tif_file.exists():
                rgba_overlay, wgs_bounds = raster_to_wgs84_overlay(str(tif_file), is_bin_layer, classes)
                fm = folium.Map(location=[12.56, 76.85], zoom_start=10, tiles="CartoDB positron")
                folium.raster_layers.ImageOverlay(
                    image=rgba_overlay,
                    bounds=wgs_bounds,
                    opacity=0.84,
                    name=layer_choice,
                ).add_to(fm)
                folium.LayerControl().add_to(fm)
                st_folium(
                    fm,
                    height=480,
                    width=None,
                    use_container_width=True,
                    returned_objects=[],
                    key=f"mandya_overlay_{layer_choice}",
                )
            else:
                st.warning(f"GeoTIFF not found at {tif_file}. Run `src/09_generate_mandya_map.py`.")

        with m_col2:
            if png_file.exists():
                st.image(str(png_file), caption=f"300-DPI Publication Cartography — {layer_choice}", width="stretch")

        if area_csv.exists():
            area_df = pd.read_csv(area_csv)
            c_left, c_right = st.columns([1.05, 1.0], gap="large")
            with c_left:
                mc_area = area_df[area_df["section"] == "multicrop_overall"].sort_values("area_ha", ascending=True)
                fig_area = go.Figure(
                    go.Bar(
                        x=mc_area["area_ha"],
                        y=mc_area["category"],
                        orientation="h",
                        marker=dict(color=[CROP_BADGE_COLORS.get(c, "#0D9488") for c in mc_area["category"]]),
                        text=[f"{a:,.0f} ha ({s:.1f}%)" for a, s in zip(mc_area["area_ha"], mc_area["share_pct"])],
                        textposition="outside",
                        textfont=dict(size=11, color="#0F172A"),
                    )
                )
                fig_area.update_layout(
                    title=dict(text="Mandya Predicted Crop Area (ha)", font=dict(size=14, color="#0F172A")),
                    height=420,
                    margin=dict(l=10, r=70, t=42, b=20),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    xaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_text="Area (ha)"),
                    yaxis=dict(tickfont=dict(color="#0F172A")),
                    font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
                )
                st.plotly_chart(fig_area, width="stretch", config={"displayModeBar": False})

            with c_right:
                st.markdown("#### Breakdown by Crop, Taluk & Command Area")
                sec_choice = st.selectbox("Filter Section", options=area_df["section"].unique().tolist(), index=0)
                st.dataframe(area_df[area_df["section"] == sec_choice], width="stretch", hide_index=True)

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button("Download Area CSV", data=area_csv.read_bytes(), file_name="mandya_area_stats.csv", mime="text/csv", width="stretch")
            with dl2:
                bin_tif = MAPS_DIR / "mandya_sugarcane_binary.tif"
                if bin_tif.exists():
                    st.download_button("Download Binary GeoTIFF", data=bin_tif.read_bytes(), file_name="mandya_sugarcane_binary.tif", mime="image/tiff", width="stretch")
            with dl3:
                mc_tif = MAPS_DIR / "mandya_multicrop.tif"
                if mc_tif.exists():
                    st.download_button("Download Multi-Crop GeoTIFF", data=mc_tif.read_bytes(), file_name="mandya_multicrop.tif", mime="image/tiff", width="stretch")

    # =========================================================================
    # TAB 3: LOCKED 20% GT VALIDATION DASHBOARD
    # =========================================================================
    with tab3:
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
            kpi_defs = [
                (k1, "accent-emerald", "Binary Sugarcane ROC-AUC", f"{best_bin['roc_auc']:.4f}", f"PR-AUC: {best_bin['pr_auc']:.4f}"),
                (k2, "accent-indigo", "Binary Sugarcane F1", f"{best_bin['sugarcane_f1']:.4f}", f"Recall: {best_bin['sugarcane_recall']:.4f}"),
                (k3, "accent-sky", "24-Class Holdout OA", f"{best_mc['oa']:.4f}", f"Weighted-F1: {best_mc['weighted_f1']:.4f}"),
                (k4, "accent-amber", "24-Class Macro-F1", f"{best_mc['macro_f1']:.4f}", f"OvR AUC: {best_mc['roc_auc']:.4f}"),
                (k5, "accent-emerald", "24-Class Cohen Kappa", f"{best_mc['kappa']:.4f}", "0 Spatial Block Leakage"),
            ]
            for col_w, accent, lbl, val, sub in kpi_defs:
                with col_w:
                    st.markdown(
                        f"""
                        <div class="kpi-card {accent}" style="min-height:105px;">
                            <div class="kpi-label">{lbl}</div>
                            <div class="kpi-value">{val}</div>
                            <div class="kpi-sub">{sub}</div>
                        </div>
                        """,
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
                        y=m1["crop_label"],
                        x=m1["f1_score"],
                        name="Full Prithvi+S1+S2 (LGB+XGB)",
                        orientation="h",
                        marker_color="#10B981",
                        customdata=np.stack([m1["precision"], m1["recall"], m1["support"]], axis=-1),
                        hovertemplate="<b>%{y}</b><br>F1: %{x:.3f}<br>Prec: %{customdata[0]:.3f} | Rec: %{customdata[1]:.3f} | n=%{customdata[2]}<extra></extra>",
                    )
                )
                fig_f1.add_trace(
                    go.Bar(
                        y=m1["crop_label"],
                        x=[float(m2.loc[c, "f1_score"]) for c in m1["crop_label"]],
                        name="Fast S1+S2 (LGB+LTAE)",
                        orientation="h",
                        marker_color="#4F46E5",
                    )
                )
                fig_f1.update_layout(
                    barmode="group",
                    title=dict(text="Per-Crop Holdout F1 Across All 24 Crop Classes", font=dict(size=14, color="#0F172A")),
                    height=600,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    margin=dict(l=10, r=20, t=52, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(color="#0F172A")),
                    xaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0", title_text="F1-Score", tickfont=dict(color="#0F172A")),
                    yaxis=dict(tickfont=dict(size=11, color="#0F172A")),
                    font={"family": "Plus Jakarta Sans", "color": "#0F172A"},
                )
                st.plotly_chart(fig_f1, width="stretch")

        with ch_col2:
            if cm_path.exists():
                cm_df = pd.read_csv(cm_path, index_col=0)
                cm_vals = cm_df.to_numpy(dtype=np.float64)
                cm_norm = cm_vals / np.maximum(cm_vals.sum(axis=1, keepdims=True), 1.0)
                fig_cm = go.Figure(
                    go.Heatmap(
                        z=cm_norm,
                        x=cm_df.columns.tolist(),
                        y=cm_df.index.tolist(),
                        customdata=cm_vals.astype(int),
                        colorscale="Tealgrn",
                        zmin=0.0,
                        zmax=1.0,
                        hovertemplate="True: <b>%{y}</b><br>Pred: <b>%{x}</b><br>Recall Share: %{z:.1%}<br>Count: %{customdata}<extra></extra>",
                    )
                )
                fig_cm.update_layout(
                    title=dict(text="Interactive 24-Class Row-Normalized Confusion Matrix", font=dict(size=14, color="#0F172A")),
                    height=600,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    margin=dict(l=10, r=20, t=52, b=80),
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
