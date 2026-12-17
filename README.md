# Mandya & Karnataka Crop Classification with Prithvi-EO-2.0, Sentinel-1/2 & Deep Temporal Models

End-to-end geospatial machine learning, deep temporal modeling, foundation-model fusion, and **live inference system** for **Sugarcane detection (Binary)** and **24-class Crop Mapping (Multi-class)** across **16,228 harmonized field polygons** spanning **11 districts of Karnataka, India** (June 2025 – May 2026), with **100 m wall-to-wall Mandya classification GeoTIFFs** and a **Streamlit + FastAPI** command center.

---

## Live Inference & GeoTIFF Deliverables

### 1. Interactive Web App (Streamlit) & Cloud Deploy
- **Run Locally (CUDA GPU — All 8 Model Pipelines + Prithvi-EO-2.0-600M-TL):**
  ```bash
  streamlit run app/streamlit_app.py
  ```
- **1-Click Streamlit Community Cloud Deploy (`master` branch):**
  https://share.streamlit.io/deploy?repository=AniketJha4664/mandya-sugarcane-prithvi-classification&branch=master&mainModule=app/streamlit_app.py
- **FastAPI REST Server (`POST /predict`):**
  ```bash
  uvicorn src.api_server:app --reload
  ```
  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"lat": 12.5218, "lon": 76.8951, "start_date": "2025-06-01", "end_date": "2026-06-01", "model_name": "Prithvi-EO-2.0-600M + XGBoost"}'
  ```

### 2. Streamlined 6 Core Models (8 Selectable Pipelines, Strict `MODEL_REGISTRY`)
1. `Prithvi-EO-2.0-600M + XGBoost` — 5-fold ensemble (95%-var fold PCA, 50-trial Optuna, `n_estimators=1000`, `lr=0.03`)
2. `Prithvi-EO-2.0-600M + LightGBM` — 5-fold ensemble (95%-var fold PCA, 50-trial Optuna, `n_estimators=1000`, `lr=0.03`)
3. `1D-CNN (TempCNN)` — 5-fold S1+S2 CUDA ensemble (85 epochs, AdamW, CosineAnnealingLR, Focal Loss)
4. `1D-ResNet (ResNet-18)` — 5-fold S1+S2 CUDA ensemble (85 epochs, AdamW, CosineAnnealingLR, Focal Loss)
5. `L-TAE (Temporal Attention)` — 5-fold S1+S2 CUDA ensemble (85 epochs, AdamW, CosineAnnealingLR, Focal Loss)
6. `TWDTW (Sentinel-1 Only: RVI + BR)` — K=3 seasonal sowing K-medoids prototypes per crop (`alpha=0.25, beta=40.0d`)
7. `TWDTW (Sentinel-2 Only: NDVI + EVI + SAVI)` — K=3 seasonal sowing K-medoids prototypes per crop (`alpha=0.15, beta=50.0d`)
8. `TWDTW (Sentinel-1 + Sentinel-2 Combined)` — K=3 seasonal sowing K-medoids prototypes per crop (`alpha=0.05, beta=40.0d`)

### 3. Mandya 100 m Georeferenced GeoTIFFs (`EPSG:32643`, LZW, Colormap Embedded)
Directly downloadable from [**GitHub Release `v2.0.0`**](https://github.com/AniketJha4664/mandya-sugarcane-prithvi-classification/releases/tag/v2.0.0) and Tab 2 of the Streamlit app:
- `mandya_sugarcane_binary_100m.tif` (`1 = Sugarcane`, `0 = Non-Sugarcane Ag`, `255 = Masked/NoData`)
- `mandya_multicrop_100m.tif` (`0..23` integer Crop IDs matching `outputs/maps/mandya_class_legend.csv`, `255 = NoData`)

---

## Locked 20% GT Holdout Evaluation (`N = 3,245` Untouched Polygons, 0 Spatial Leakage)

### Overall Model Performance (Binary & 24-Class Multi-Crop)
| Model Option | Task | OA | Sugarcane Prec | Sugarcane Rec | Sugarcane F1 | Macro-F1 | Weighted-F1 | Kappa | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prithvi-EO-2.0-600M + LightGBM** | Binary | **0.8545** | 0.7161 | **0.8310** | **0.7693** | **0.8315** | **0.8575** | **0.6639** | 0.9128 | 0.8018 |
| **Prithvi-EO-2.0-600M + LightGBM** | 24-Class | **0.5763** | 0.7130 | **0.8184** | 0.7620 | 0.4089 | 0.5549 | **0.5038** | 0.9332 | 0.4632 |
| **Prithvi-EO-2.0-600M + XGBoost** | Binary | 0.8533 | 0.7135 | **0.8310** | 0.7678 | 0.8303 | 0.8563 | 0.6615 | **0.9128** | **0.8059** |
| **Prithvi-EO-2.0-600M + XGBoost** | 24-Class | 0.5723 | 0.7392 | 0.7962 | **0.7666** | 0.4126 | **0.5557** | 0.5022 | 0.9328 | 0.4622 |
| **L-TAE (Temporal Attention)** | Binary | 0.8447 | 0.7076 | 0.7973 | 0.7498 | 0.8186 | 0.8472 | 0.6377 | 0.9004 | 0.7989 |
| **L-TAE (Temporal Attention)** | 24-Class | 0.5599 | 0.7616 | 0.7286 | 0.7447 | **0.4699** | 0.5539 | 0.4973 | **0.9387** | **0.4831** |
| **1D-CNN (TempCNN)** | Binary | 0.8447 | 0.7148 | 0.7782 | 0.7452 | 0.8167 | 0.8465 | 0.6338 | 0.9024 | 0.7968 |
| **1D-CNN (TempCNN)** | 24-Class | 0.5436 | **0.7760** | 0.7096 | 0.7413 | 0.4436 | 0.5457 | 0.4799 | 0.9285 | 0.4580 |
| **1D-ResNet (ResNet-18)** | Binary | 0.8471 | **0.7318** | 0.7518 | 0.7417 | 0.8166 | 0.8477 | 0.6332 | 0.9030 | 0.7953 |
| **1D-ResNet (ResNet-18)** | 24-Class | 0.5593 | 0.6649 | 0.8152 | 0.7324 | 0.4295 | 0.5425 | 0.4821 | 0.9202 | 0.4382 |
| **TWDTW (S2 Only: NDVI+EVI+SAVI)** | Binary | 0.6888 | 0.4776 | 0.7086 | 0.5706 | 0.6632 | 0.7018 | 0.3407 | 0.7598 | 0.5343 |
| **TWDTW (S1+S2 Combined)** | Binary | 0.6305 | 0.4280 | 0.7909 | 0.5554 | 0.6197 | 0.6464 | 0.2844 | 0.7432 | 0.5161 |
| **TWDTW (S1+S2 Combined)** | 24-Class | 0.2077 | 0.6420 | 0.1742 | 0.2741 | 0.1791 | 0.2331 | 0.1597 | 0.7944 | 0.1879 |
| **TWDTW (S1 Only: RVI+BR)** | Binary | 0.6398 | 0.4320 | 0.7445 | 0.5467 | 0.6239 | 0.6560 | 0.2813 | 0.7186 | 0.4791 |

### Locked 20% Holdout Figures (300 DPI)
| Confusion Matrices (`Prithvi-EO-2.0-600M + XGBoost`) | Per-Crop F1 (`Prithvi+XGBoost` vs `L-TAE`) |
| :---: | :---: |
| ![Locked 20% Confusion Matrix](outputs/figures/fig_test20_confusion.png) | ![Locked 20% Per-Crop F1](outputs/figures/fig_test20_per_crop_f1.png) |

---

## Mandya 100 m Area Breakdown (`401,020 ha` Agricultural Mask)
| Section | Category / Region | Pixels (100 m) | Area (ha) | Share (%) |
| :--- | :--- | ---: | ---: | ---: |
| binary_summary | Sugarcane (Binary) | 34,561 | 34,561.00 | 8.62% |
| binary_summary | Non-Sugarcane Ag (Binary) | 366,459 | 366,459.00 | 91.38% |
| multicrop_overall | Maize | 166,831 | 166,831.00 | 41.60% |
| multicrop_overall | Ragi | 69,886 | 69,886.00 | 17.43% |
| multicrop_overall | Coconut | 58,740 | 58,740.00 | 14.65% |
| multicrop_overall | Paddy | 43,730 | 43,730.00 | 10.90% |
| multicrop_overall | Sugarcane | 40,639 | 40,639.00 | 10.13% |
| multicrop_overall | Cowpea | 10,079 | 10,079.00 | 2.51% |
| multicrop_overall | Ginger | 6,796 | 6,796.00 | 1.69% |
| taluk_sugarcane | Mandya | 11,768 | 11,768.00 | 21.01% |
| taluk_sugarcane | Malavalli | 10,852 | 10,852.00 | 18.48% |
| taluk_sugarcane | Maddur | 6,294 | 6,294.00 | 11.62% |
| taluk_sugarcane | Srirangapatna | 3,021 | 3,021.00 | 8.90% |
| taluk_sugarcane | Pandavapura | 1,534 | 1,534.00 | 5.08% |
| taluk_sugarcane | Nagamangala | 563 | 563.00 | 0.66% |
| taluk_sugarcane | Krishnarajapet | 529 | 529.00 | 0.64% |
| command_area_sugarcane | KRS | 31,100 | 31,100.00 | 21.55% |
| command_area_sugarcane | Hemavati | 1,735 | 1,735.00 | 1.23% |
| command_area_sugarcane | Outside Command Area | 1,694 | 1,694.00 | 1.47% |

---

## Repository Structure
```text
├── app/
│   └── streamlit_app.py                  # WebGL + @st.fragment Geo-AI Command Center (8 pipelines, 100m GeoTIFFs)
├── deploy_assets/                        # Compact 4.25 MB cloud bundle (metadata, TWDTW refs, 100m GeoTIFFs, boundary)
├── tests/
│   └── test_models_distinct.py           # Strict MODEL_REGISTRY verification across all 8 selectable pipelines
└── src/
    ├── 01_harmonize_gt.py                # Multi-source GT v2 harmonization & strict 80/20 spatial split
    ├── 02_gee_extract_s1_s2.py           # Incremental GEE S1 (RVI, BR) + S2 (NDVI, EVI, SAVI) extraction
    ├── 02b_gee_extract_prithvi_chips.py  # Incremental GEE 6-band x 6-timestamp 32x32 HLS chip extraction
    ├── 03_extract_prithvi_embeddings.py  # Prithvi-EO-2.0-600M-TL FP16 GPU inference (1280-d embeddings)
    ├── 09_generate_mandya_map.py         # Tiled 100m Mandya LZW GeoTIFFs (embedded colormaps) & area stats
    ├── 10_train_live_production.py       # 80%-split 6-core / 8-option training + locked 20% GT validation
    ├── live_inference.py                 # Strict MODEL_REGISTRY live inference & GeoTIFF polygon exporter
    └── api_server.py                     # FastAPI REST endpoint (POST /predict, GET /health)
```
