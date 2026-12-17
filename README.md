# Mandya & Karnataka Crop Classification with Prithvi-EO-2.0, Sentinel-1/2 & Multi-Modal Fusion

End-to-end geospatial machine learning, deep temporal modeling, foundation-model fusion, and **live inference system** for **Sugarcane detection (Binary)** and **24-class Crop Mapping (Multi-class)** across **16,228 harmonized field polygons** spanning **11 districts of Karnataka, India** (June 2025 – May 2026), with dedicated wall-to-wall 250 m cartography over **Mandya District** and a real-time **Streamlit + FastAPI** prediction stack.

---

## Live Inference Quickstart

### 1. Launch Interactive Web App (Streamlit)
```bash
streamlit run app/streamlit_app.py
```
- **Tab 1 — Live Crop Predictor:** Click anywhere on a Karnataka/Mandya map or upload a `.geojson` / zipped `.shp` polygon -> choose **Full Prithvi-600M + S1 + S2 Ensemble** or **Fast S1 + S2 Fallback (LGB+LTAE)** -> displays live predicted crop, Sugarcane probability gauge, Top-3 classes, and 24-step Sentinel-1/2 phenology curves.
- **Tab 2 — Mandya Classification Maps:** Interactive toggleable Binary Sugarcane & 24-class Multi-Crop overlays, Taluk & Command Area breakdown tables, and GeoTIFF/CSV downloads.
- **Tab 3 — Locked 20% GT Validation Dashboard:** Overall & per-crop metrics across all 24 crop classes (`N = 3,245` untouched holdout polygons) plus 300-DPI confusion matrix & F1 charts.

### 2. Launch FastAPI REST Server
```bash
uvicorn src.api_server:app --reload
```
Example `POST /predict` call:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"lat": 12.5218, "lon": 76.8951, "start_date": "2025-06-01", "end_date": "2026-06-01", "use_prithvi": true}'
```

### 3. Direct CLI Prediction
```bash
python src/live_inference.py --lat 12.5218 --lon 76.8951
```

---

## Ground Truth Dataset v2 (`16,228` Polygons, `80/20` Spatial Split)

- **Multi-Source Crop Harmonization**: Coalesces `Crop_Name1`, `Crop_Name`, `Crop_name`, `CropName`, `cropName`, and `Name` (ignoring conflicting raw `CCode` integers) across v1 sources (`7,083` polygons) plus Kharif, Rabi, and Summer 2025 competing-crop & sugarcane surveys (`Final_Comepting _Sugarcane Crop/`, `9,145` new polygons after 5 m centroid deduplication).
- **Zero-Leakage 80/20 Spatial Holdout**:
  - **Training (`train_80pct`)**: **`12,983` polygons** across all 24 crop classes (with 5-fold `StratifiedGroupKFold` over 5 km UTM blocks inside train only).
  - **Locked Holdout (`test_20pct`)**: **`3,245` polygons** (`20.00%` of every single crop class), **0 overlapping 5 km spatial blocks** with training.

---

## Locked 20% Holdout GT Evaluation (`N = 3,245` Untouched Polygons)

### Overall Production Model Performance (Binary & 24-Class)
| Model | Task | OA | Sugarcane Prec | Sugarcane Rec | Sugarcane F1 | Macro-F1 | Weighted-F1 | Kappa | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prithvi+S1+S2 Ensemble (LGB+XGB)** | Binary | 0.8512 | 0.7035 | 0.8469 | **0.7686** | 0.8294 | 0.8548 | 0.6602 | **0.9156** | **0.8077** |
| **Prithvi+S1+S2 Ensemble (LGB+XGB)** | 24-Class | **0.5729** | 0.7396 | 0.7920 | 0.7649 | 0.4283 | **0.5592** | **0.5032** | 0.9304 | **0.4653** |
| Prithvi+S1+S2 XGBoost | Binary | 0.8545 | 0.7273 | 0.8025 | 0.7631 | 0.8291 | 0.8565 | 0.6585 | 0.9126 | 0.8029 |
| Prithvi+S1+S2 XGBoost | 24-Class | 0.5701 | 0.7440 | 0.7888 | 0.7658 | **0.4339** | 0.5581 | 0.5008 | 0.9299 | 0.4641 |
| Prithvi+S1+S2 LightGBM | Binary | 0.8579 | 0.7346 | 0.8036 | 0.7675 | 0.8326 | 0.8597 | 0.6655 | 0.9157 | 0.8079 |
| Prithvi+S1+S2 LightGBM | 24-Class | 0.5698 | 0.7232 | 0.7973 | 0.7584 | 0.4172 | 0.5536 | 0.4982 | 0.9269 | 0.4511 |
| **Fast S1+S2 Ensemble (LGB+LTAE)** | Binary | 0.8404 | 0.7117 | 0.7614 | 0.7357 | 0.8107 | 0.8419 | 0.6216 | 0.9008 | 0.7975 |
| **Fast S1+S2 Ensemble (LGB+LTAE)** | 24-Class | 0.5492 | 0.7473 | 0.7402 | 0.7438 | 0.4270 | 0.5411 | 0.4818 | **0.9323** | 0.4614 |
| Fast S1+S2 LightGBM | Binary | 0.8361 | 0.6993 | 0.7687 | 0.7324 | 0.8071 | 0.8382 | 0.6146 | 0.8979 | 0.7891 |
| Fast S1+S2 LightGBM | 24-Class | 0.5319 | 0.7254 | 0.7392 | 0.7322 | 0.3996 | 0.5230 | 0.4586 | 0.9134 | 0.4170 |
| Fast S1+S2 L-TAE | Binary | 0.8425 | 0.6989 | 0.8089 | 0.7499 | 0.8175 | 0.8456 | 0.6359 | 0.8986 | 0.7951 |
| Fast S1+S2 L-TAE | 24-Class | 0.5162 | 0.7706 | 0.6526 | 0.7067 | 0.4210 | 0.5172 | 0.4539 | 0.9296 | 0.4407 |
| TWDTW (S1+S2 Templates) | Binary | 0.7390 | 0.6488 | 0.2302 | 0.3398 | 0.5886 | 0.6921 | 0.2207 | 0.7850 | 0.5661 |
| TWDTW (S1+S2 Templates) | 24-Class | 0.2718 | 0.6488 | 0.2302 | 0.3398 | 0.2079 | 0.2837 | 0.2232 | 0.8399 | 0.2595 |

### Locked 20% Per-Crop Classification Report (`Prithvi+S1+S2 Ensemble (LGB+XGB)`)
| Crop Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Fallow | 0.7083 | 0.8947 | 0.7907 | 19 |
| **Sugarcane** | **0.7396** | **0.7920** | **0.7649** | **947** |
| Paddy | 0.7105 | 0.8050 | 0.7548 | 436 |
| Arecanut | 0.5417 | 0.9286 | 0.6842 | 14 |
| Coconut | 0.6286 | 0.7458 | 0.6822 | 59 |
| Groundnut | 0.6370 | 0.6370 | 0.6370 | 146 |
| Chilli | 0.6735 | 0.5593 | 0.6111 | 59 |
| Tobacco | 0.5294 | 0.5455 | 0.5373 | 33 |
| Sunflower | 0.6562 | 0.3559 | 0.4615 | 59 |
| Soyabean | 0.4433 | 0.4526 | 0.4479 | 190 |
| Mixed | 0.5000 | 0.3846 | 0.4348 | 13 |
| Bengalgram | 0.4250 | 0.4416 | 0.4331 | 77 |
| Cotton | 0.3828 | 0.4317 | 0.4058 | 227 |
| Maize | 0.3840 | 0.4100 | 0.3966 | 339 |
| Sorghum | 0.4384 | 0.3478 | 0.3879 | 92 |
| Ragi | 0.3750 | 0.3987 | 0.3865 | 158 |
| Tur | 0.3902 | 0.3077 | 0.3441 | 52 |
| Ginger | 0.6364 | 0.1750 | 0.2745 | 40 |
| Greengram | 0.2639 | 0.2676 | 0.2657 | 71 |
| Bajra | 0.2593 | 0.1207 | 0.1647 | 58 |
| Urad | 0.2000 | 0.1277 | 0.1558 | 47 |
| Cowpea | 0.3125 | 0.0926 | 0.1429 | 54 |
| Wheat | 0.1538 | 0.0909 | 0.1143 | 22 |
| Others | 0.0000 | 0.0000 | 0.0000 | 33 |
| **MACRO AVG** | **0.4579** | **0.4297** | **0.4283** | **3245** |
| **WEIGHTED AVG** | **0.5567** | **0.5729** | **0.5592** | **3245** |

### Locked 20% Holdout Validation Figures (300 DPI)
| 24-Class & Binary Holdout Confusion Matrices | Per-Crop F1 Comparison Across All 24 Classes |
| :---: | :---: |
| ![Locked 20% Confusion Matrix](outputs/figures/fig_test20_confusion.png) | ![Locked 20% Per-Crop F1](outputs/figures/fig_test20_per_crop_f1.png) |

---

## Wall-to-Wall Mandya District Classification (250 m, 80%-Trained Production Model)

### Mandya Binary Sugarcane & 24-Class Multi-Crop Maps
| Binary Sugarcane Map | 24-Class Multi-Crop Map |
| :---: | :---: |
| ![Mandya Binary Sugarcane Map](outputs/maps/mandya_binary_map.png) | ![Mandya Multi-Crop Map](outputs/maps/mandya_multicrop_map.png) |

### Updated Mandya Crop Area Statistics (`448,337.50 ha` Agricultural Mask)
| Section | Category / Region | Pixels (250 m) | Area (ha) | Share (%) |
| :--- | :--- | ---: | ---: | ---: |
| binary_summary | Sugarcane (Binary) | 1,811 | 11,318.75 | 2.52% |
| binary_summary | Non-Sugarcane Ag (Binary) | 69,923 | 437,018.75 | 97.48% |
| multicrop_overall | Ragi | 18,612 | 116,325.00 | 25.95% |
| multicrop_overall | Coconut | 17,688 | 110,550.00 | 24.66% |
| multicrop_overall | Maize | 14,064 | 87,900.00 | 19.61% |
| multicrop_overall | Ginger | 7,899 | 49,368.75 | 11.01% |
| multicrop_overall | Cowpea | 6,444 | 40,275.00 | 8.98% |
| multicrop_overall | Paddy | 4,676 | 29,225.00 | 6.52% |
| multicrop_overall | Sugarcane | 1,548 | 9,675.00 | 2.16% |
| taluk_sugarcane | Malavalli | 936 | 5,850.00 | 9.02% |
| taluk_sugarcane | Mandya | 496 | 3,100.00 | 5.18% |
| taluk_sugarcane | Maddur | 217 | 1,356.25 | 2.29% |
| taluk_sugarcane | Srirangapatna | 92 | 575.00 | 1.50% |
| taluk_sugarcane | Pandavapura | 51 | 318.75 | 0.97% |
| taluk_sugarcane | Nagamangala | 18 | 112.50 | 0.11% |
| taluk_sugarcane | Krishnarajapet | 1 | 6.25 | 0.01% |
| command_area_sugarcane | KRS | 1,749 | 10,931.25 | 6.85% |
| command_area_sugarcane | Outside Command Area | 30 | 187.50 | 0.14% |
| command_area_sugarcane | Hemavati | 26 | 162.50 | 0.10% |
| command_area_sugarcane | Kabini | 5 | 31.25 | 22.73% |
| command_area_sugarcane | Markonalli & Mangala | 1 | 6.25 | 0.43% |

---

## v1 Benchmark Study (7,083 Polygons, 18 Classes, 5-Fold Spatial CV)

### Master Model Comparison (Mean ± SD)
| Model | Binary PR-AUC | Binary ROC-AUC | Binary Sugarcane F1 | 18-Class OA | 18-Class Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prithvi+S1/S2+Ancillary XGBoost | 0.5943 ± 0.0546 | 0.8933 ± 0.0253 | 0.5887 ± 0.0414 | 0.5340 ± 0.0168 | 0.5001 ± 0.0208 |
| Prithvi + S1/S2 XGBoost | 0.5898 ± 0.0488 | 0.8867 ± 0.0237 | 0.5677 ± 0.0377 | 0.5229 ± 0.0107 | 0.4803 ± 0.0194 |
| Prithvi + S1/S2 LightGBM | 0.5885 ± 0.0514 | 0.8842 ± 0.0235 | 0.5669 ± 0.0422 | 0.5310 ± 0.0237 | 0.4838 ± 0.0212 |
| MultiModal Fusion (Prithvi+S1+S2) | 0.5583 ± 0.0510 | 0.8827 ± 0.0243 | 0.5239 ± 0.0404 | 0.5296 ± 0.0211 | **0.5018 ± 0.0142** |
| InceptionTime (S1+S2) | 0.5586 ± 0.0355 | 0.8662 ± 0.0238 | 0.5685 ± 0.0326 | 0.5253 ± 0.0161 | 0.4923 ± 0.0213 |
| L-TAE (S1+S2) | 0.5414 ± 0.0228 | 0.8635 ± 0.0222 | 0.5574 ± 0.0331 | 0.5126 ± 0.0169 | 0.4840 ± 0.0257 |
| TWDTW (S1+S2) | 0.3644 ± 0.0374 | 0.7907 ± 0.0249 | 0.3628 ± 0.0288 | 0.3137 ± 0.0135 | 0.2607 ± 0.0127 |

### Benchmark Diagnostic Figures (300 DPI)
| Model Comparison | Feature & Sensor Ablation Heatmap |
| :---: | :---: |
| ![Model Comparison Bar Chart](outputs/figures/fig1_model_comparison_bar.png) | ![Feature Ablation Heatmap](outputs/figures/fig2_feature_ablation_heatmap.png) |

| Multi-Class Confusion vs. TWDTW | TreeSHAP Multi-Modal Feature Attribution |
| :---: | :---: |
| ![Confusion Matrices](outputs/figures/fig3_confusion_matrices.png) | ![SHAP Feature Importance](outputs/figures/fig4_shap_feature_importance.png) |

---

## Repository Structure

```text
├── app/
│   └── streamlit_app.py                  # Interactive 3-tab white-background Streamlit app
└── src/
    ├── 01_harmonize_gt.py                # Multi-source GT v2 harmonization & strict 80/20 spatial split
    ├── 02_gee_extract_s1_s2.py           # Incremental GEE S1 (RVI, BR) + S2 (NDVI, EVI, SAVI) extraction
    ├── 02b_gee_extract_prithvi_chips.py  # Incremental GEE 6-band x 6-timestamp 32x32 HLS chip extraction
    ├── 03_extract_prithvi_embeddings.py  # Prithvi-EO-2.0-600M-TL FP16 GPU inference (1280-d embeddings)
    ├── 04_train_prithvi_gbdt.py          # Optuna-tuned XGBoost & LightGBM + TreeSHAP attribution
    ├── 05_train_dl_and_svm.py            # RBF-SVM, TempCNN, 1D-ResNet, InceptionTime, L-TAE, BiGRU, Fusion
    ├── 06_run_twdtw.py                   # Numba-accelerated multivariate TWDTW baseline & diagnostics
    ├── 07_feature_ablation.py            # 11-subset x 7-model systematic sensor & ancillary ablation
    ├── 08_compare_models.py              # Master comparison, McNemar tests, and 300-DPI figures
    ├── 09_generate_mandya_map.py         # Wall-to-wall 250m Mandya GeoTIFFs, area stats & cartography
    ├── 10_train_live_production.py       # 80%-trained production bundle + locked 20% GT holdout evaluation
    ├── live_inference.py                 # Live GEE + CUDA FP16 Prithvi-600M inference engine
    └── api_server.py                     # FastAPI REST endpoint (POST /predict, GET /health)
```
