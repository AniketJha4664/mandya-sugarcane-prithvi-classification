# Mandya Dual-Season 10 m Geo-AI Crop Classification (v3.1)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=AniketJha4664/mandya-sugarcane-prithvi-classification&branch=master&mainModule=app/streamlit_app.py)

## 1. Project Overview
A Dual-Season (**Kharif: Jul–Dec** & **Summer: Jan–May**) **10 m** Geo-AI Crop Classification pipeline and interactive Streamlit Command Center for **Mandya District, Karnataka** (`EPSG:32643`, `10,931 × 9,237 px`, `10.0 m × 10.0 m`, `0.01 ha/px`, `291,870.52 ha` classified agricultural area).

- **10 m GeoTIFF Deliverables (GitHub Release `v3.1.1`):**
  - `mandya_kharif_2025_10m.tif`
  - `mandya_summer_2026_10m.tif`
  - `mandya_combined_3cat_10m.tif`
  - [Download from GitHub Releases](https://github.com/AniketJha4664/mandya-sugarcane-prithvi-classification/releases/tag/v3.1.1)

---

## 2. Data & Agronomic Pipeline
- **Multi-Sensor Satellite Inputs:** Sentinel-2 optical (`NDVI`, `EVI`, `SAVI`, `NDMI`, `NBR` + spectral bands), Sentinel-1 C-band SAR (`RVI`, Backscatter Ratio `BR`), and NASA/IBM **Prithvi-EO-2.0-600M-TL** 3-frame seasonal embeddings.
- **Dual-Season Agronomic Constraints:**
  - **Kharif (Jul–Dec, 17 classes):** `Sugarcane`, `Maize`, `Ragi`, `Coconut`, `Paddy`, `Cotton`, `Soyabean`, `Greengram`, `Chilli`, `Bajra`, `Urad`, `Tobacco`, `Ginger`, `Tur`, `Fallow`, `Groundnut`, `Arecanut`.
  - **Summer (Jan–May, 15 classes / Mandya allowlist):** `Sugarcane`, `Maize`, `Fallow`, `Coconut`, `Cowpea`, `Ragi`, `Sunflower`, `Groundnut`, `Sorghum`, `Arecanut`, `Bengalgram`, `Wheat` (`Paddy`, `Cotton`, `Soyabean`, `Tobacco`, `Greengram`, `Urad`, `Bajra` strictly disallowed in Summer = 0 ha).
- **Combined 3-Category Cropping Pattern (`291,870.52 ha`):**
  - **Dual-Season Rotation (Different Crops):** `147,391.76 ha` (`50.50%`)
  - **Single-Season / Perennial Only:** `128,539.51 ha` (`44.04%`)
  - **Fallow Land (Both Seasons):** `15,939.25 ha` (`5.46%`)
- **Season Attribution (Kharif vs. Summer):** `n_train = 8,754`, `n_test = 2,189`, `OA = 0.9991`, `Macro-F1 = 0.9991`, `ROC-AUC = 1.0000`.

---

## 3. Complete Model Architectures & Feature/Sensor Combinations (All 9 Models)

### Foundation Model + Tree Ensembles (Prithvi-EO-2.0-600M + S1/S2 Multi-Temporal Fusion)
1. **`Prithvi-EO-2.0-600M + XGBoost`** — Prithvi-EO-2.0-600M embeddings (160-d PCA) fused with S1+S2 phenological features & ancillary context, classified with regularized gradient-boosted trees (XGBoost). Best Kharif model (`Bin OA 0.8885 / κ 0.7742`; `MC OA 0.7340 / κ 0.6585`) & Best Summer Multiclass (`MC OA 0.7334 / κ 0.6405`).
2. **`Prithvi-EO-2.0-600M + LightGBM`** — Prithvi-EO-2.0-600M embeddings + S1+S2 features with leaf-wise gradient boosting (LightGBM). Best Summer Binary model (`Bin OA 0.8481 / κ 0.6965`).
3. **`Prithvi-EO-2.0-600M + Random Forest`** — Prithvi-EO-2.0-600M embeddings + S1+S2 features with bagged decision-tree ensemble (`Kharif Bin κ 0.7213 / MC κ 0.5618`; `Summer Bin κ 0.6625 / MC κ 0.5593`).

### Deep Temporal Neural Networks + Prithvi Fusion (S1/S2 Time Series + Prithvi-EO-2.0-600M)
4. **`1D-CNN (TempCNN + Prithvi Fusion)`** — 1D temporal convolutions over multi-date S1/S2 sequences fused with Prithvi embeddings.
5. **`1D-ResNet (ResNet-18 + Prithvi Fusion)`** — 1D residual blocks with skip connections over S1/S2 time series fused with Prithvi embeddings.
6. **`L-TAE (Temporal Attention + Prithvi Fusion)`** — Lightweight Temporal Attention Encoder weighting key phenological dates, fused with Prithvi embeddings.

### Sensor-Isolated TWDTW Phenological Models (Time-Weighted Dynamic Time Warping + Tree Ensemble)
7. **`TWDTW (Sentinel-1 Only: RVI + BR)`** — C-band SAR only (`Kharif Bin κ 0.4159 / MC κ 0.2440`; `Summer Bin κ 0.2774 / MC κ 0.1870`).
8. **`TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)`** — Optical vegetation indices + SWIR moisture (`Kharif Bin κ 0.6289 / MC κ 0.4664`; `Summer Bin κ 0.5939 / MC κ 0.4941`).
9. **`TWDTW (Sentinel-1 + Sentinel-2 Combined)`** — Fused SAR + Optical TWDTW (`Kharif Bin κ 0.6510 / MC κ 0.4722`; `Summer Bin κ 0.5748 / MC κ 0.4784`).

> **Sensor Ablation Insight:** C-band SAR alone has lower Kappa than optical S2 because 2-channel SAR ratios (`RVI`, `BR`) carry speckle and lack chlorophyll/red-edge biochemistry. Fusing S1+S2 improves Kharif performance (`0.6289 → 0.6510`) during monsoon cloud cover, while cloud-free Summer favors optical S2 (`0.5939`).

---

## 4. Full Validation Benchmark Tables

### Table A: Kharif (Jul–Dec) Validation Metrics — All 9 Models
| Model | Task | OA | Macro-F1 | Weighted-F1 | Sugarcane F1 | ROC-AUC | Kappa |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prithvi-EO-2.0-600M + XGBoost** | binary | **0.8885** | **0.8871** | **0.8887** | **0.8744** | **0.9473** | **0.7742** |
| **Prithvi-EO-2.0-600M + XGBoost** | multiclass | **0.7340** | **0.6381** | **0.7338** | 0.8663 | **0.9743** | **0.6585** |
| **Prithvi-EO-2.0-600M + LightGBM** | binary | 0.8834 | 0.8819 | 0.8836 | 0.8685 | 0.9451 | 0.7638 |
| **Prithvi-EO-2.0-600M + LightGBM** | multiclass | 0.7211 | 0.6100 | 0.7203 | **0.8670** | 0.9725 | 0.6426 |
| **Prithvi-EO-2.0-600M + Random Forest** | binary | 0.8631 | 0.8606 | 0.8629 | 0.8420 | 0.9262 | 0.7213 |
| **Prithvi-EO-2.0-600M + Random Forest** | multiclass | 0.6767 | 0.5153 | 0.6556 | 0.8173 | 0.9585 | 0.5618 |
| **1D-CNN (TempCNN + Prithvi Fusion)** | binary | 0.8474 | 0.8465 | 0.8479 | 0.8350 | 0.9296 | 0.6937 |
| **1D-CNN (TempCNN + Prithvi Fusion)** | multiclass | 0.6841 | 0.5826 | 0.6908 | 0.8485 | 0.9661 | 0.6035 |
| **1D-ResNet (ResNet-18 + Prithvi Fusion)** | binary | 0.8515 | 0.8492 | 0.8515 | 0.8306 | 0.9269 | 0.6985 |
| **1D-ResNet (ResNet-18 + Prithvi Fusion)** | multiclass | 0.6910 | 0.6003 | 0.6970 | 0.8432 | 0.9659 | 0.6105 |
| **L-TAE (Temporal Attention + Prithvi Fusion)** | binary | 0.8552 | 0.8537 | 0.8555 | 0.8386 | 0.9336 | 0.7075 |
| **L-TAE (Temporal Attention + Prithvi Fusion)** | multiclass | 0.6767 | 0.5715 | 0.6819 | 0.8391 | 0.9673 | 0.5932 |
| **TWDTW (Sentinel-1 Only: RVI + BR)** | binary | 0.7183 | 0.7033 | 0.7115 | 0.6364 | 0.7792 | 0.4159 |
| **TWDTW (Sentinel-1 Only: RVI + BR)** | multiclass | 0.4080 | 0.2020 | 0.4078 | 0.6529 | 0.7925 | 0.2440 |
| **TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)** | binary | 0.8173 | 0.8145 | 0.8173 | 0.7916 | 0.8853 | 0.6289 |
| **TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)** | multiclass | 0.5879 | 0.4253 | 0.5846 | 0.7864 | 0.8868 | 0.4664 |
| **TWDTW (Sentinel-1 + Sentinel-2 Combined)** | binary | 0.8293 | 0.8254 | 0.8286 | 0.7991 | 0.8972 | **0.6510** |
| **TWDTW (Sentinel-1 + Sentinel-2 Combined)** | multiclass | 0.5934 | 0.4051 | 0.5874 | 0.8010 | 0.9017 | **0.4722** |

### Table B: Summer (Jan–May) Validation Metrics — All 9 Models
| Model | Task | OA | Macro-F1 | Weighted-F1 | Sugarcane F1 | ROC-AUC | Kappa |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prithvi-EO-2.0-600M + XGBoost** | binary | 0.8384 | 0.8384 | 0.8385 | 0.8374 | 0.9269 | 0.6787 |
| **Prithvi-EO-2.0-600M + XGBoost** | multiclass | **0.7334** | **0.6173** | **0.7262** | 0.8432 | **0.9565** | **0.6405** |
| **Prithvi-EO-2.0-600M + LightGBM** | binary | **0.8481** | **0.8479** | **0.8483** | **0.8425** | **0.9272** | **0.6965** |
| **Prithvi-EO-2.0-600M + LightGBM** | multiclass | 0.7252 | 0.5854 | 0.7173 | **0.8448** | 0.9540 | 0.6280 |
| **Prithvi-EO-2.0-600M + Random Forest** | binary | 0.8307 | 0.8306 | 0.8309 | 0.8269 | 0.9137 | 0.6625 |
| **Prithvi-EO-2.0-600M + Random Forest** | multiclass | 0.6884 | 0.5264 | 0.6659 | 0.8051 | 0.9465 | 0.5593 |
| **1D-CNN (TempCNN + Prithvi Fusion)** | binary | 0.8345 | 0.8345 | 0.8347 | 0.8330 | 0.9178 | 0.6709 |
| **1D-CNN (TempCNN + Prithvi Fusion)** | multiclass | 0.6715 | 0.5645 | 0.6794 | 0.7919 | 0.9491 | 0.5784 |
| **1D-ResNet (ResNet-18 + Prithvi Fusion)** | binary | 0.8181 | 0.8181 | 0.8180 | 0.8187 | 0.9122 | 0.6389 |
| **1D-ResNet (ResNet-18 + Prithvi Fusion)** | multiclass | 0.6826 | 0.5608 | 0.6868 | 0.8140 | 0.9468 | 0.5870 |
| **L-TAE (Temporal Attention + Prithvi Fusion)** | binary | 0.8278 | 0.8277 | 0.8279 | 0.8251 | 0.9124 | 0.6571 |
| **L-TAE (Temporal Attention + Prithvi Fusion)** | multiclass | 0.6473 | 0.5344 | 0.6576 | 0.7801 | 0.9454 | 0.5466 |
| **TWDTW (Sentinel-1 Only: RVI + BR)** | binary | 0.6386 | 0.6380 | 0.6392 | 0.6233 | 0.6830 | 0.2774 |
| **TWDTW (Sentinel-1 Only: RVI + BR)** | multiclass | 0.4078 | 0.1668 | 0.3887 | 0.6011 | 0.7187 | 0.1870 |
| **TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)** | binary | 0.7973 | 0.7968 | 0.7976 | 0.7863 | 0.8805 | **0.5939** |
| **TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)** | multiclass | 0.6222 | 0.4269 | 0.6173 | 0.7875 | 0.8907 | **0.4941** |
| **TWDTW (Sentinel-1 + Sentinel-2 Combined)** | binary | 0.7866 | 0.7866 | 0.7869 | 0.7822 | 0.8762 | 0.5748 |
| **TWDTW (Sentinel-1 + Sentinel-2 Combined)** | multiclass | 0.6154 | 0.4336 | 0.6056 | 0.7730 | 0.8942 | 0.4784 |

### Table C: Mandya 10 m Area Breakdown (Combined 3-Category)
| Category | Area (ha) | Share (%) |
| :--- | ---: | ---: |
| **Dual-Season Rotation (Different Crops)** | 147,391.76 | 50.50% |
| **Single-Season / Perennial Only** | 128,539.51 | 44.04% |
| **Fallow Land (Both Seasons)** | 15,939.25 | 5.46% |

---

## 5. Interactive Streamlit Dashboard Features
- **True Square Grid Choropleth (`Grid View`)** & **Field Points (`Zoomed`)** over Mandya agricultural cells (lakes, hills, and towns remain uncolored).
- **Watermark-Free Basemaps:** OpenStreetMap (Blue Lakes), Esri Satellite Hybrid, and Dark Geo-AI.
- **Dual-Season KPI Cards:** Live Binary & Multiclass OA/Kappa for all 9 models, Taluk & Crop filters, hover tooltips, side-by-side Area Breakdown charts, direct 10 m GeoTIFF downloads, and downloadable v3.1 reports (`.html`, `.docx`, `.xlsx`).

---

## 6. Repository Structure & Quickstart
```text
mandya_crop_classification/
├── app/streamlit_app.py                  # 4-Tab Geo-AI Streamlit Command Center
├── src/13_build_seasonal_gt.py           # Dual-Season GT & 3-frame Prithvi embeddings
├── src/14_train_seasonal_models.py       # Kharif & Summer 8-pipeline training
├── src/15_generate_seasonal_mandya_maps.py # 10 m EPSG:32643 GeoTIFF generator
├── src/16_add_prithvi_rf_and_verify.py   # Prithvi + Random Forest trainer & verifier
├── src/18_twdtw_ensemble_exp.py          # Sensor-isolated TWDTW meta-ensemble
├── src/11_generate_analytical_report.py  # HTML, DOCX, XLSX v3.1 report generator
├── outputs/metrics/                      # kharif_test20_metrics.csv, summer_test20_metrics.csv
├── outputs/reports/                      # Mandya_All_Models_Analytical_Report.{html,docx,xlsx}
└── requirements.txt                      # CPU-only Streamlit Cloud dependencies
```

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Offline / Locally Hostable HTML Dashboard
For instant offline viewing without Streamlit or Python dependencies, open Mandya_Local_Dashboard.html directly:
- **Double-click** Mandya_Local_Dashboard.html in File Explorer to open it in Chrome or Edge.
- **Or serve locally** via Python:
`ash
python -m http.server 8000
# Open http://localhost:8000/Mandya_Local_Dashboard.html
`
