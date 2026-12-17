"""Hugging Face Spaces (16 GB RAM Free Tier) Cloud Edition — Live GEE Crop & Sugarcane Classifier."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import ee
import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import savgol_filter
from shapely import force_2d
from shapely.geometry import Point, mapping
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="Mandya Crop & Sugarcane Cloud Classifier", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', sans-serif; background: #F8FAFC; color: #0F172A; }
    .hero { background: linear-gradient(135deg, #047857 0%, #0D9488 55%, #1D4ED8 100%); border-radius: 16px; padding: 22px 26px; color: #FFFFFF !important; margin-bottom: 18px; }
    .hero h1 { color: #FFFFFF !important; margin: 0 0 6px 0; font-size: 1.75rem; font-weight: 800; }
    .hero p { color: rgba(255,255,255,0.92) !important; margin: 0; font-size: 0.94rem; }
    .card { background: #FFFFFF; border-radius: 14px; padding: 16px; border: 1px solid #E2E8F0; border-left: 5px solid #10B981; box-shadow: 0 4px 12px rgba(15,23,42,0.05); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Connecting to Google Earth Engine via Space Secrets...")
def init_gee_space() -> str:
    """Authenticate Earth Engine via GEE_SERVICE_ACCOUNT_JSON secret or ADC."""
    project_id = os.environ.get("GEE_PROJECT_ID", "").strip()
    sa_json = os.environ.get("GEE_SERVICE_ACCOUNT_JSON", "").strip()
    if sa_json:
        sa_info = json.loads(sa_json)
        creds = ee.ServiceAccountCredentials(sa_info["client_email"], key_data=sa_json)
        ee.Initialize(credentials=creds, project=project_id or sa_info.get("project_id"))
        return f"ServiceAccount ({project_id or sa_info.get('project_id')})"
    if not project_id:
        raise RuntimeError("Configure GEE_PROJECT_ID and GEE_SERVICE_ACCOUNT_JSON in Hugging Face Space Secrets.")
    ee.Initialize(project=project_id)
    return project_id


def _build_windows(start_str: str, end_str: str, n_steps: int = 24) -> list[tuple[int, str, str, int, float, str]]:
    d0, d1 = date.fromisoformat(start_str), date.fromisoformat(end_str)
    tot = max(48, (d1 - d0).days)
    wins = []
    for t in range(n_steps):
        ws = d0 + timedelta(days=int(round(t * tot / n_steps)))
        we = d1 if t == n_steps - 1 else d0 + timedelta(days=int(round((t + 1) * tot / n_steps)))
        wm = ws + (we - ws) / 2
        wins.append((t, ws.isoformat(), we.isoformat(), int(wm.timetuple().tm_yday), (wm - d0).total_seconds() / 86400.0, wm.isoformat()))
    return wins


def fetch_s1_s2_phenology(geom_wgs84: Any, start_str: str, end_str: str) -> tuple[dict[str, np.ndarray], dict[str, float], list[str]]:
    """Query 24-step live S1 (RVI, BR) + S2 (NDVI, EVI, SAVI) from Earth Engine."""
    wins = _build_windows(start_str, end_str)
    ee_geom = ee.Geometry(mapping(force_2d(geom_wgs84)))
    if geom_wgs84.geom_type == "Point":
        ee_geom = ee_geom.buffer(30.0)
    bounds = ee_geom.buffer(50.0).bounds()

    def _add_s1(img: ee.Image) -> ee.Image:
        lin = ee.Image(10.0).pow(img.select(["VV", "VH"]).divide(10.0)).focalMedian(1)
        vv, vh = lin.select("VV"), lin.select("VH")
        tot = vv.add(vh)
        return ee.Image.cat([
            vh.multiply(4.0).divide(tot).updateMask(tot.gt(1e-6)).rename("RVI"),
            vh.divide(vv).updateMask(vv.gt(1e-6)).clamp(0.0, 10.0).rename("BR"),
        ])

    def _add_s2(img: ee.Image) -> ee.Image:
        sc = img.select(["B2", "B4", "B8"]).multiply(0.0001)
        b, r, n = sc.select("B2"), sc.select("B4"), sc.select("B8")
        ndvi = n.subtract(r).divide(n.add(r)).clamp(-1.0, 1.0).rename("NDVI")
        evi = n.subtract(r).multiply(2.5).divide(n.add(r.multiply(6.0)).subtract(b.multiply(7.5)).add(1.0)).clamp(-1.0, 2.0).rename("EVI")
        savi = n.subtract(r).multiply(1.5).divide(n.add(r).add(0.5)).clamp(-1.0, 1.5).rename("SAVI")
        return ee.Image.cat([ndvi, evi, savi])

    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(bounds).filterDate(start_str, end_str)
        .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .map(_add_s1)
    )
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(bounds).filterDate(start_str, end_str)
        .linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(bounds).filterDate(start_str, end_str), ["cs_cdf"])
        .map(lambda i: _add_s2(i.updateMask(i.select("cs_cdf").gte(0.60))))
    )

    def _safe_med(col: ee.ImageCollection, bs: list[str], rn: list[str]) -> ee.Image:
        emp = ee.Image.constant([0.0] * len(bs)).selfMask().toFloat().rename(bs)
        return ee.ImageCollection.fromImages([emp]).merge(col.select(bs)).median().toFloat().rename(rn)

    s1_imgs = [_safe_med(s1_col.filterDate(ws, we), ["RVI", "BR"], [f"RVI_t{t:02d}", f"BR_t{t:02d}"]) for t, ws, we, _, _, _ in wins]
    s2_imgs = [_safe_med(s2_col.filterDate(ws, we), ["NDVI", "EVI", "SAVI"], [f"NDVI_t{t:02d}", f"EVI_t{t:02d}", f"SAVI_t{t:02d}"]) for t, ws, we, _, _, _ in wins]
    props = ee.Image.cat(s1_imgs + s2_imgs).reduceRegion(ee.Reducer.mean(), geometry=ee_geom, scale=10, maxPixels=1_000_000, bestEffort=True).getInfo() or {}

    curves: dict[str, np.ndarray] = {}
    stats: dict[str, float] = {}
    x_steps = np.arange(24, dtype=np.float64)
    mid_doys = np.array([w[3] for w in wins])
    mid_days = np.array([w[4] for w in wins])
    defaults = {"RVI": 0.45, "BR": 0.22, "NDVI": 0.35, "EVI": 0.25, "SAVI": 0.25}

    for idx in ["RVI", "BR", "NDVI", "EVI", "SAVI"]:
        arr = np.array([np.nan if props.get(f"{idx}_t{t:02d}") is None else float(props[f"{idx}_t{t:02d}"]) for t in range(24)])
        vm = np.isfinite(arr)
        filled = arr if vm.all() else (np.full(24, defaults[idx]) if vm.sum() == 0 else np.interp(x_steps, x_steps[vm], arr[vm]))
        sm = savgol_filter(filled, 5, 2, mode="interp")
        curves[idx] = sm
        for t in range(24):
            stats[f"{idx}_t{t:02d}"] = float(sm[t])
        stats[f"{idx}_min"], stats[f"{idx}_max"] = float(sm.min()), float(sm.max())
        stats[f"{idx}_mean"], stats[f"{idx}_std"] = float(sm.mean()), float(sm.std(ddof=0))
        stats[f"{idx}_amplitude"] = float(sm.max() - sm.min())
        stats[f"{idx}_auc"] = float(np.trapezoid(sm, x=mid_days))
        stats[f"{idx}_peak_doy"] = float(mid_doys[int(np.argmax(sm))])
    return curves, stats, [w[5] for w in wins]


def score_optional_bundle(stats: dict[str, float], curves: dict[str, np.ndarray]) -> tuple[str, float, list[dict[str, Any]]]:
    """Use uploaded live_bundle/ if present in Space, else transparent S1+S2 phenology rule."""
    bundle_dir = Path("live_bundle")
    if (bundle_dir / "label_encoder.json").exists() and (bundle_dir / "s1s2_lgb_multiclass.joblib").exists():
        meta = json.loads((bundle_dir / "label_encoder.json").read_text(encoding="utf-8"))
        X = np.array([[stats[c] for c in meta["ts_feature_cols"]]], dtype=np.float32)
        lgb_b = joblib.load(bundle_dir / "s1s2_lgb_binary.joblib")
        lgb_m = joblib.load(bundle_dir / "s1s2_lgb_multiclass.joblib")
        p_bin = float(lgb_b.predict_proba(X)[0, 1])
        p_mc = lgb_m.predict_proba(X)[0]
        order = np.argsort(-p_mc)
        top3 = [{"crop": meta["classes"][int(i)], "probability": float(p_mc[int(i)])} for i in order[:3]]
        return meta["classes"][int(order[0])], p_bin, top3

    # Lightweight phenological proxy when live_bundle weights aren't uploaded to Space
    ndvi = curves["NDVI"]
    high_ndvi_steps = int((ndvi >= 0.45).sum())
    sc_score = float(np.clip((high_ndvi_steps / 18.0) * 0.65 + (stats["NDVI_auc"] / 220.0) * 0.35, 0.05, 0.95))
    pred = "Sugarcane" if sc_score >= 0.55 else ("Paddy" if stats["NDVI_max"] > 0.58 else "Ragi")
    return pred, sc_score, [{"crop": pred, "probability": sc_score}]


def main() -> None:
    st.markdown("<div class='hero'><h1>Mandya & Karnataka Live Crop Classifier</h1><p>Cloud Space Edition • Live Sentinel-1 SAR + Sentinel-2 Optical Inference via Earth Engine</p></div>", unsafe_allow_html=True)
    try:
        proj = init_gee_space()
        st.caption(f"Connected to Earth Engine: `{proj}`")
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    col1, col2 = st.columns([1.0, 1.15], gap="large")
    with col1:
        lat = st.number_input("Latitude", value=12.65021, format="%.6f")
        lon = st.number_input("Longitude", value=77.04821, format="%.6f")
        d1 = st.date_input("Start Date", value=date(2025, 6, 1))
        d2 = st.date_input("End Date", value=date(2026, 6, 1))
        m = folium.Map(location=[lat, lon], zoom_start=12, tiles="CartoDB positron")
        folium.Marker([lat, lon]).add_to(m)
        st_folium(m, height=340, width=None, use_container_width=True, returned_objects=["last_clicked"], key="space_map")
        run_btn = st.button("Run Live Satellite Prediction", type="primary", use_container_width=True)

    with col2:
        if run_btn:
            with st.spinner("Fetching 24-step Sentinel-1 & Sentinel-2 curves from Google Earth Engine..."):
                curves, stats, dates = fetch_s1_s2_phenology(Point(lon, lat), d1.isoformat(), d2.isoformat())
                pred_crop, sc_prob, top3 = score_optional_bundle(stats, curves)
            st.markdown(f"<div class='card'><h3>Predicted Crop: {pred_crop}</h3><p><b>Sugarcane Probability:</b> {sc_prob*100:.1f}%</p></div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(top3), use_container_width=True, hide_index=True)

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
            for k, col in [("NDVI", "#10B981"), ("EVI", "#0EA5E9"), ("SAVI", "#F59E0B")]:
                fig.add_trace(go.Scatter(x=dates, y=curves[k], name=k, line=dict(color=col, width=2.5)), row=1, col=1)
            for k, col in [("RVI", "#8B5CF6"), ("BR", "#EC4899")]:
                fig.add_trace(go.Scatter(x=dates, y=curves[k], name=k, line=dict(color=col, width=2.5)), row=2, col=1)
            fig.update_layout(height=420, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
