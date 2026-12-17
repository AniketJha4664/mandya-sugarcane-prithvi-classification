"""Clean White-Background Streamlit Dashboard for Mandya & Karnataka Crop Classification.

Run locally:
  streamlit run app/streamlit_app.py

Tabs:
  1. Live Crop Predictor            (Interactive click map / GeoJSON or SHP upload -> live GEE + Prithvi-600M)
  2. Mandya Classification Maps     (Interactive GeoTIFF overlay + 300-DPI maps + Taluk/Command stats + downloads)
  3. Locked 20% GT Validation       (Untouched 3,245-polygon holdout metrics, 24-class F1 & confusion matrix)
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

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
import streamlit as st
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

live_mod = importlib.import_module("live_inference")
map_mod = importlib.import_module("09_generate_mandya_map")

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MAPS_DIR = PROJECT_ROOT / "outputs" / "maps"
BUNDLE_DIR = PROJECT_ROOT / "outputs" / "models" / "live_bundle"

st.set_page_config(
    page_title="Mandya Live Crop & Sugarcane Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Force crisp minimalist white-background presentation
st.markdown(
    """
    <style>
    .stApp { background-color: #FFFFFF; color: #111827; }
    section[data-testid="stSidebar"] { background-color: #F9FAFB; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 12px 16px;
    }
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading 80%-trained production model bundle...")
def load_cached_predictor() -> Any:
    return live_mod.get_predictor()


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
        rgba[dst_arr == 0] = [166, 217, 173, 185]
        rgba[dst_arr == 1] = [214, 38, 41, 225]
    else:
        for idx, cname in enumerate(classes):
            hx = map_mod.CROP_PALETTE.get(cname, "#6B7280").lstrip("#")
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            rgba[dst_arr == idx] = [r, g, b, 215]

    bounds = [[float(bottom), float(left)], [float(top), float(right)]]
    return rgba, bounds


def render_gauge_figure(prob: float, threshold: float) -> plt.Figure:
    """Render minimalist horizontal Sugarcane probability gauge bar on white background."""
    fig, ax = plt.subplots(figsize=(5.2, 1.35))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.barh([0], [1.0], height=0.42, color="#F3F4F6", edgecolor="#D1D5DB")
    bar_col = "#DC2626" if prob >= threshold else "#16A34A"
    ax.barh([0], [prob], height=0.42, color=bar_col)
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.6)
    ax.text(
        min(max(threshold, 0.10), 0.90),
        0.32,
        f"Threshold ({threshold:.2f})",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#374151",
    )
    ax.text(
        min(max(prob, 0.08), 0.92),
        0.0,
        f"{prob * 100:.1f}%",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="white" if prob > 0.22 else "#111827",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.35, 0.52)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
    for sp in ["top", "left", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("Sugarcane Probability (Binary Ensemble)", fontsize=9.5, fontweight="bold", loc="left", pad=2)
    fig.tight_layout()
    return fig


def render_phenology_figure(pheno: dict[str, Any]) -> plt.Figure:
    """Plot 24-step Savitzky-Golay smoothed S2 + S1 phenology trajectory."""
    dates = pd.to_datetime(pheno["dates"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]})
    fig.patch.set_facecolor("white")

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", color="#E5E7EB", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.plot(dates, pheno["NDVI"], label=f"NDVI (n={pheno['raw_valid_steps']['NDVI']})", color="#16A34A", linewidth=2.2)
    ax1.plot(dates, pheno["EVI"], label=f"EVI (n={pheno['raw_valid_steps']['EVI']})", color="#2563EB", linewidth=1.8)
    ax1.plot(dates, pheno["SAVI"], label=f"SAVI (n={pheno['raw_valid_steps']['SAVI']})", color="#D97706", linewidth=1.6, linestyle="--")
    ax1.set_ylabel("Optical Index", fontsize=9.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    ax1.set_title("Live 12-Month Sentinel-2 Optical & Sentinel-1 SAR Phenology Curve", fontsize=10.5, fontweight="bold")

    ax2.plot(dates, pheno["RVI"], label=f"RVI (n={pheno['raw_valid_steps']['RVI']})", color="#7C3AED", linewidth=2.0)
    ax2.plot(dates, pheno["BR"], label=f"VH/VV BR (n={pheno['raw_valid_steps']['BR']})", color="#DC2626", linewidth=1.8)
    ax2.set_ylabel("Radar Index", fontsize=9.0, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("Mandya & Karnataka Crop Classification — Live Prithvi-EO-2.0 System")
    st.caption(
        "Trained on strict 80% stratified spatial blocks (12,983 polygons, 24 classes) | "
        "Verified on untouched 20% GT holdout (3,245 polygons) | Live GEE High-Volume + CUDA Prithvi-600M Inference"
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Live Crop Predictor",
            "2. Mandya Classification Maps",
            "3. Locked 20% GT Validation Dashboard",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE CROP PREDICTOR
    # =========================================================================
    with tab1:
        predictor = load_cached_predictor()

        if "target_lat" not in st.session_state:
            st.session_state["target_lat"] = 12.5218
            st.session_state["target_lon"] = 76.8951

        ctrl_col, res_col = st.columns([1.05, 1.15], gap="large")

        with ctrl_col:
            st.subheader("Query Location, Polygon & Mode")
            mode_choice = st.radio(
                "Inference Pipeline",
                options=[
                    "Full Prithvi-EO-2.0-600M + S1 + S2 Ensemble (LGB+XGB)",
                    "Fast S1 + S2 Live Fallback (LGB+LTAE, no chip download)",
                ],
                index=0,
            )
            use_prithvi = mode_choice.startswith("Full Prithvi")

            d_c1, d_c2 = st.columns(2)
            with d_c1:
                start_d = st.date_input("Start Date", value=date(2025, 6, 1))
            with d_c2:
                end_d = st.date_input("End Date", value=date(2026, 6, 1))

            st.markdown("**Click anywhere on Karnataka / Mandya map below to set query coordinates:**")
            m = folium.Map(
                location=[st.session_state["target_lat"], st.session_state["target_lon"]],
                zoom_start=11,
                tiles="CartoDB positron",
            )
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
                name="Esri Satellite",
            ).add_to(m)
            folium.Marker(
                [st.session_state["target_lat"], st.session_state["target_lon"]],
                tooltip="Selected Field Center",
                icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
            ).add_to(m)
            folium.LayerControl().add_to(m)

            map_out = st_folium(m, height=340, width="100%", key="live_selector_map")
            if map_out and map_out.get("last_clicked"):
                clicked_lat = float(map_out["last_clicked"]["lat"])
                clicked_lon = float(map_out["last_clicked"]["lng"])
                if abs(clicked_lat - st.session_state["target_lat"]) > 1e-6 or abs(clicked_lon - st.session_state["target_lon"]) > 1e-6:
                    st.session_state["target_lat"] = round(clicked_lat, 6)
                    st.session_state["target_lon"] = round(clicked_lon, 6)
                    st.rerun()

            ll_c1, ll_c2 = st.columns(2)
            with ll_c1:
                lat_in = st.number_input("Latitude", value=float(st.session_state["target_lat"]), format="%.6f")
            with ll_c2:
                lon_in = st.number_input("Longitude", value=float(st.session_state["target_lon"]), format="%.6f")

            uploaded = st.file_uploader(
                "Or upload field polygon (.geojson / .json / zipped .shp)",
                type=["geojson", "json", "zip"],
            )

            run_clicked = st.button("Run Live Prediction via GEE", type="primary", use_container_width=True)

            if run_clicked:
                with st.spinner("Querying live Sentinel-1 + Sentinel-2 (+ Prithvi chip) from GEE and running inference..."):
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
                                    st.error("No .shp file found inside uploaded ZIP.")
                                    st.stop()
                                result = predictor.predict_vector_file(
                                    shps[0],
                                    start_date=start_d.isoformat(),
                                    end_date=end_d.isoformat(),
                                    use_prithvi=use_prithvi,
                                )
                        else:
                            gj = json.loads(raw_bytes.decode("utf-8"))
                            result = predictor.predict_geojson(
                                gj,
                                start_date=start_d.isoformat(),
                                end_date=end_d.isoformat(),
                                use_prithvi=use_prithvi,
                            )
                    else:
                        result = predictor.predict_point(
                            lat=lat_in,
                            lon=lon_in,
                            start_date=start_d.isoformat(),
                            end_date=end_d.isoformat(),
                            use_prithvi=use_prithvi,
                        )
                    st.session_state["last_prediction"] = result

        with res_col:
            st.subheader("Live Prediction Output")
            res = st.session_state.get("last_prediction")
            if res is None:
                st.info("Click anywhere on the map (or upload a polygon) and press **Run Live Prediction via GEE**.")
            else:
                k1, k2, k3 = st.columns(3)
                k1.metric("Predicted Crop (24-Class)", res["predicted_crop"])
                k2.metric("Sugarcane Prob (Binary)", f"{res['sugarcane_probability'] * 100:.1f}%")
                k3.metric("Total Latency", f"{res['latency_sec']['total']:.2f} s")

                st.caption(
                    f"Mode: `{res['mode']}` | Binary Decision: `{'SUGARCANE' if res['is_sugarcane_binary'] else 'NON-SUGARCANE'}` | "
                    f"TWDTW Nearest Reference: `{res['twdtw_nearest_crop']}` | "
                    f"Coords: `({res['location']['lat']}, {res['location']['lon']})`"
                )

                gauge_fig = render_gauge_figure(res["sugarcane_probability"], res["sugarcane_threshold"])
                st.pyplot(gauge_fig, use_container_width=True)
                plt.close(gauge_fig)

                st.markdown("**Top-3 Multi-Class Crop Probabilities**")
                top3_df = pd.DataFrame(res["top3_classes"])
                top3_df["probability_pct"] = (top3_df["probability"] * 100).round(2)
                st.dataframe(top3_df[["crop", "probability_pct"]], use_container_width=True, hide_index=True)

                pheno_fig = render_phenology_figure(res["phenology_series"])
                st.pyplot(pheno_fig, use_container_width=True)
                plt.close(pheno_fig)

    # =========================================================================
    # TAB 2: MANDYA CLASSIFICATION MAPS
    # =========================================================================
    with tab2:
        st.subheader("Mandya District Wall-to-Wall Classification Maps (250 m, Jun 2025 – May 2026)")
        bundle_meta = json.loads((BUNDLE_DIR / "label_encoder.json").read_text(encoding="utf-8"))
        classes = bundle_meta["classes"]

        layer_choice = st.radio(
            "Select Classification Layer",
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
                    opacity=0.82,
                    name=layer_choice,
                ).add_to(fm)
                folium.LayerControl().add_to(fm)
                st_folium(fm, height=480, width="100%", key=f"mandya_overlay_{layer_choice}")
            else:
                st.warning(f"GeoTIFF not found at {tif_file}. Run src/09_generate_mandya_map.py.")

        with m_col2:
            if png_file.exists():
                st.image(str(png_file), caption=f"300-DPI Publication Cartography — {layer_choice}", use_container_width=True)

        if area_csv.exists():
            area_df = pd.read_csv(area_csv)
            st.markdown("### Mandya Area Breakdown (Taluk, Command Area & Crops)")
            sec_choice = st.selectbox(
                "Filter Breakdown Section",
                options=area_df["section"].unique().tolist(),
                index=0,
            )
            st.dataframe(area_df[area_df["section"] == sec_choice], use_container_width=True, hide_index=True)

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "Download Mandya Area CSV",
                    data=area_csv.read_bytes(),
                    file_name="mandya_area_stats.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl2:
                bin_tif = MAPS_DIR / "mandya_sugarcane_binary.tif"
                if bin_tif.exists():
                    st.download_button(
                        "Download Binary Sugarcane GeoTIFF",
                        data=bin_tif.read_bytes(),
                        file_name="mandya_sugarcane_binary.tif",
                        mime="image/tiff",
                        use_container_width=True,
                    )
            with dl3:
                mc_tif = MAPS_DIR / "mandya_multicrop.tif"
                if mc_tif.exists():
                    st.download_button(
                        "Download Multi-Crop GeoTIFF",
                        data=mc_tif.read_bytes(),
                        file_name="mandya_multicrop.tif",
                        mime="image/tiff",
                        use_container_width=True,
                    )

    # =========================================================================
    # TAB 3: LOCKED 20% GT VALIDATION DASHBOARD
    # =========================================================================
    with tab3:
        st.subheader("Locked 20% Holdout Ground-Truth Evaluation (N = 3,245 Untouched Polygons)")
        ov_path = METRICS_DIR / "test_20pct_overall_metrics.csv"
        pc_path = METRICS_DIR / "test_20pct_per_crop_report.csv"
        sp_path = METRICS_DIR / "gt_v2_split_summary.csv"

        if ov_path.exists():
            ov_df = pd.read_csv(ov_path)
            best_bin = ov_df[(ov_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)") & (ov_df["task"] == "binary")].iloc[0]
            best_mc = ov_df[(ov_df["model"] == "Prithvi+S1+S2 Ensemble (LGB+XGB)") & (ov_df["task"] == "multiclass")].iloc[0]

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("24-Class OA (Holdout)", f"{best_mc['oa']:.4f}")
            c2.metric("24-Class Macro-F1", f"{best_mc['macro_f1']:.4f}")
            c3.metric("24-Class Cohen Kappa", f"{best_mc['kappa']:.4f}")
            c4.metric("Binary Sugarcane F1", f"{best_bin['sugarcane_f1']:.4f}")
            c5.metric("Binary Sugarcane ROC-AUC", f"{best_bin['roc_auc']:.4f}")

            st.markdown("### All Production Models on Locked 20% GT Holdout")
            st.dataframe(ov_df, use_container_width=True, hide_index=True)

        if pc_path.exists():
            pc_df = pd.read_csv(pc_path)
            st.markdown("### Per-Crop Precision, Recall, F1 & Support Across All 24 Classes")
            model_sel = st.selectbox(
                "Select Model",
                options=pc_df["model"].unique().tolist(),
                index=0,
            )
            st.dataframe(pc_df[pc_df["model"] == model_sel].drop(columns=["model"]), use_container_width=True, hide_index=True)

        f1_col, f2_col = st.columns(2, gap="large")
        with f1_col:
            cm_fig = FIGURES_DIR / "fig_test20_confusion.png"
            if cm_fig.exists():
                st.image(str(cm_fig), caption="Locked 20% Holdout 24-Class & Binary Confusion Matrices (300 DPI)", use_container_width=True)
        with f2_col:
            bar_fig = FIGURES_DIR / "fig_test20_per_crop_f1.png"
            if bar_fig.exists():
                st.image(str(bar_fig), caption="Per-Crop F1 Comparison Across All 24 Crop Classes (300 DPI)", use_container_width=True)

        if sp_path.exists():
            with st.expander("View Strict 80% Train / 20% Holdout Dataset Counts"):
                st.dataframe(pd.read_csv(sp_path), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
