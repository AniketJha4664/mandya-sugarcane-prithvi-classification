# Mandya & Karnataka Crop Classification with Prithvi-EO-2.0, Sentinel-1/2 & Multi-Modal Fusion

End-to-end geospatial machine learning, deep temporal modeling, and foundation-model fusion pipeline for **Sugarcane detection (Binary)** and **18-class Crop Mapping (Multi-class)** across **7,083 harmonized field polygons** spanning **10 districts of Karnataka, India** (June 2025 – May 2026), with dedicated wall-to-wall 250 m cartography over **Mandya District**.

---

## Key Methodological Safeguards
- **Crop Label Harmonization**: Unified raw attribute labels across `Crop_Name`, `cropName`, and `Name` (never training on conflicting `CCode` integers), retaining **18 crop classes** (`>= 15` samples/class) after `5 m` centroid deduplication.
- **Mandya Sugarcane Ground Truth**: Sourced directly from `Mandya_Hobli_sugracane.shp` and `Grount Truth/` (`Kharif_2025/` & `Summer/`), avoiding zero-sugarcane bias in `Mandya_GT26.shp`.
- **Leakage-Free 5-Fold Spatial CV**: Every model (GBDTs, RBF-SVM, 1D-CNN/ResNet/InceptionTime/L-TAE/BiGRU+Attn, MultiModal Fusion, and Numba TWDTW) shares the exact same `StratifiedGroupKFold` (`fold_id`) split over `5 km` UTM Zone 43N spatial blocks.
- **Prithvi-EO-2.0-600M-TL Multi-Modal Fusion**: Extracts 1280-d spatiotemporal embeddings from `32×32` (`6` bands × `6` bi-monthly composites) Sentinel-2 HLS chips and fuses them downstream with 24×15-day Savitzky–Golay smoothed **Sentinel-1 (`RVI`, `BR`)**, **Sentinel-2 (`NDVI`, `EVI`, `SAVI`)**, and **Ancillary (`Soil`, `Weather`, `Command Area`)** layers.

---

## Master Model Comparison (5-Fold Spatial CV Mean ± SD)

### Binary Sugarcane Detection
| Model | OA | Precision | Recall | Sugarcane F1 | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prithvi+S1/S2+Ancillary XGBoost | 0.8921 ± 0.0086 | 0.5489 ± 0.0315 | 0.6369 ± 0.0687 | 0.5887 ± 0.0414 | 0.8933 ± 0.0253 | 0.5943 ± 0.0546 |
| Prithvi + S1/S2 XGBoost | 0.8944 ± 0.0089 | 0.5732 ± 0.0605 | 0.5754 ± 0.0999 | 0.5677 ± 0.0377 | 0.8867 ± 0.0237 | 0.5898 ± 0.0488 |
| Prithvi + S1/S2 LightGBM | 0.8900 ± 0.0173 | 0.5569 ± 0.0823 | 0.5904 ± 0.0749 | 0.5669 ± 0.0422 | 0.8842 ± 0.0235 | 0.5885 ± 0.0514 |
| Prithvi+S1/S2+Ancillary LightGBM | 0.8849 ± 0.0100 | 0.5222 ± 0.0347 | 0.6381 ± 0.0675 | 0.5737 ± 0.0432 | 0.8911 ± 0.0253 | 0.5882 ± 0.0485 |
| InceptionTime (S1+S2) | 0.8971 ± 0.0040 | 0.5823 ± 0.0261 | 0.5615 ± 0.0771 | 0.5685 ± 0.0326 | 0.8662 ± 0.0238 | 0.5586 ± 0.0355 |
| MultiModal Fusion (Prithvi+S1+S2) | 0.8878 ± 0.0070 | 0.5407 ± 0.0304 | 0.5093 ± 0.0546 | 0.5239 ± 0.0404 | 0.8827 ± 0.0243 | 0.5583 ± 0.0510 |
| RBF-SVM (S1+S2) | 0.8375 ± 0.0076 | 0.4092 ± 0.0150 | 0.7529 ± 0.0347 | 0.5300 ± 0.0171 | 0.8718 ± 0.0230 | 0.5451 ± 0.0405 |
| L-TAE (S1+S2) | 0.8797 ± 0.0121 | 0.5063 ± 0.0413 | 0.6206 ± 0.0232 | 0.5574 ± 0.0331 | 0.8635 ± 0.0222 | 0.5414 ± 0.0228 |
| BiGRU+Attn (S1+S2) | 0.8835 ± 0.0079 | 0.5211 ± 0.0320 | 0.5754 ± 0.0314 | 0.5461 ± 0.0203 | 0.8665 ± 0.0265 | 0.5397 ± 0.0214 |
| 1D-ResNet (S1+S2) | 0.8885 ± 0.0093 | 0.5528 ± 0.0479 | 0.4803 ± 0.0587 | 0.5110 ± 0.0318 | 0.8537 ± 0.0187 | 0.5308 ± 0.0293 |
| TempCNN (S1+S2) | 0.8916 ± 0.0085 | 0.5616 ± 0.0397 | 0.5081 ± 0.0694 | 0.5314 ± 0.0451 | 0.8617 ± 0.0258 | 0.5266 ± 0.0477 |
| TWDTW (S1+S2) | 0.8628 ± 0.0085 | 0.4195 ± 0.0426 | 0.3213 ± 0.0334 | 0.3628 ± 0.0288 | 0.7907 ± 0.0249 | 0.3644 ± 0.0374 |

### 18-Class Crop Classification
| Model | OA | Sugarcane F1 | Macro-F1 | Weighted-F1 | Kappa | ROC-AUC (OvR) | PR-AUC (Macro) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MultiModal Fusion (Prithvi+S1+S2) | 0.5296 ± 0.0211 | 0.5481 ± 0.0452 | 0.5018 ± 0.0142 | 0.5236 ± 0.0204 | 0.4701 ± 0.0243 | 0.9289 ± 0.0043 | 0.5310 ± 0.0197 |
| Prithvi+S1/S2+Ancillary XGBoost | 0.5340 ± 0.0168 | 0.5975 ± 0.0458 | 0.5001 ± 0.0208 | 0.5300 ± 0.0160 | 0.4784 ± 0.0196 | 0.9285 ± 0.0050 | — |
| InceptionTime (S1+S2) | 0.5253 ± 0.0161 | 0.5630 ± 0.0292 | 0.4923 ± 0.0213 | 0.5210 ± 0.0139 | 0.4672 ± 0.0176 | 0.9190 ± 0.0039 | 0.5131 ± 0.0179 |
| Prithvi+S1/S2+Ancillary LightGBM | 0.5365 ± 0.0208 | 0.5905 ± 0.0502 | 0.4855 ± 0.0210 | 0.5278 ± 0.0188 | 0.4768 ± 0.0243 | 0.9280 ± 0.0057 | — |
| TempCNN (S1+S2) | 0.5011 ± 0.0197 | 0.5246 ± 0.0294 | 0.4844 ± 0.0172 | 0.5047 ± 0.0172 | 0.4450 ± 0.0218 | 0.9178 ± 0.0037 | 0.5131 ± 0.0233 |
| L-TAE (S1+S2) | 0.5126 ± 0.0169 | 0.5464 ± 0.0343 | 0.4840 ± 0.0257 | 0.5088 ± 0.0160 | 0.4562 ± 0.0192 | 0.9215 ± 0.0049 | 0.5104 ± 0.0233 |
| Prithvi + S1/S2 LightGBM | 0.5310 ± 0.0237 | 0.5798 ± 0.0443 | 0.4838 ± 0.0212 | 0.5226 ± 0.0220 | 0.4722 ± 0.0274 | 0.9213 ± 0.0080 | 0.5112 ± 0.0287 |
| Prithvi + S1/S2 XGBoost | 0.5229 ± 0.0107 | 0.5766 ± 0.0366 | 0.4803 ± 0.0194 | 0.5184 ± 0.0120 | 0.4654 ± 0.0139 | 0.9221 ± 0.0046 | 0.5065 ± 0.0182 |
| BiGRU+Attn (S1+S2) | 0.5109 ± 0.0133 | 0.5656 ± 0.0229 | 0.4760 ± 0.0131 | 0.5058 ± 0.0108 | 0.4518 ± 0.0141 | 0.9107 ± 0.0049 | 0.4892 ± 0.0219 |
| 1D-ResNet (S1+S2) | 0.4984 ± 0.0164 | 0.5219 ± 0.0242 | 0.4731 ± 0.0199 | 0.4938 ± 0.0142 | 0.4360 ± 0.0187 | 0.9049 ± 0.0041 | 0.4798 ± 0.0228 |
| RBF-SVM (S1+S2) | 0.4919 ± 0.0163 | 0.5561 ± 0.0156 | 0.4603 ± 0.0208 | 0.4920 ± 0.0135 | 0.4325 ± 0.0170 | 0.8916 ± 0.0086 | 0.3933 ± 0.0230 |
| TWDTW (S1+S2) | 0.3137 ± 0.0135 | 0.3628 ± 0.0288 | 0.2607 ± 0.0127 | 0.3126 ± 0.0147 | 0.2601 ± 0.0136 | 0.8451 ± 0.0061 | 0.3555 ± 0.0157 |

---

## Feature & Sensor Ablation Matrix

### Binary Sugarcane OOF PR-AUC (11 Subsets × 7 Models)
| Feature Subset | LightGBM | XGBoost | RBF-SVM | TempCNN | 1D-ResNet | L-TAE | TWDTW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RVI only | 0.3803 | 0.3717 | 0.3729 | 0.3724 | 0.2864 | 0.3818 | 0.2746 |
| BR only | 0.3952 | 0.3946 | 0.3430 | 0.3788 | 0.3416 | 0.3706 | 0.2773 |
| NDVI only | 0.4859 | 0.4774 | 0.4720 | 0.4647 | 0.4573 | 0.4524 | 0.2804 |
| EVI only | 0.4678 | 0.4607 | 0.4485 | 0.4729 | 0.4632 | 0.4278 | 0.2974 |
| SAVI only | 0.4621 | 0.4726 | 0.4611 | 0.4857 | 0.4464 | 0.4520 | 0.2767 |
| S1 only (RVI + BR) | 0.3951 | 0.3882 | 0.3484 | 0.3677 | 0.3087 | 0.3898 | 0.2789 |
| S2 only (NDVI + EVI + SAVI) | 0.5060 | 0.5114 | — | — | — | — | 0.3036 |
| S1 + S2 combined | 0.5521 | 0.5382 | 0.5410 | 0.5156 | 0.5137 | 0.5307 | 0.3568 |
| Prithvi-EO-2.0-600M embeddings only | 0.3794 | 0.3837 | — | N/A | N/A | N/A | N/A |
| Prithvi + S1 + S2 (Full RS Fusion) | 0.5795 | 0.5788 | — | — | — | — | N/A |
| Prithvi + S1 + S2 + Ancillary | 0.5837 | 0.5909 | — | — | — | — | N/A |

### 18-Class Crop OOF Macro-F1 (11 Subsets × 7 Models)
| Feature Subset | LightGBM | XGBoost | RBF-SVM | TempCNN | 1D-ResNet | L-TAE | TWDTW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RVI only | 0.2902 | 0.2799 | 0.2640 | 0.2686 | 0.2559 | 0.2633 | 0.1797 |
| BR only | 0.2741 | 0.2941 | 0.2537 | 0.2569 | 0.2594 | 0.2639 | 0.1707 |
| NDVI only | 0.3650 | 0.3728 | 0.3621 | 0.3475 | 0.3585 | 0.3403 | 0.2173 |
| EVI only | 0.3678 | 0.3733 | 0.3631 | 0.3503 | 0.3487 | 0.3478 | 0.2152 |
| SAVI only | 0.3817 | 0.3861 | 0.3631 | 0.3473 | 0.3633 | 0.3447 | 0.2181 |
| S1 only (RVI + BR) | 0.2798 | 0.2944 | 0.2688 | 0.2733 | 0.2729 | 0.2832 | 0.1704 |
| S2 only (NDVI + EVI + SAVI) | 0.4185 | 0.4162 | — | — | — | — | 0.2346 |
| S1 + S2 combined | 0.4550 | 0.4615 | 0.4600 | 0.4867 | 0.4742 | 0.4847 | 0.2604 |
| Prithvi-EO-2.0-600M embeddings only | 0.3337 | 0.3345 | — | N/A | N/A | N/A | N/A |
| Prithvi + S1 + S2 (Full RS Fusion) | 0.4853 | 0.4816 | — | — | — | — | N/A |
| Prithvi + S1 + S2 + Ancillary | 0.4870 | 0.5007 | — | — | — | — | N/A |

> Note: `N/A` denotes non-temporal subsets where pure sequence models (`TWDTW`, or `TempCNN`/`1D-ResNet`/`L-TAE` on static Prithvi embeddings alone) do not apply; `—` denotes cells omitted in fast completion mode.

---

## Publication Figures (300 DPI)

### Model Benchmark Comparison
![Model Comparison Bar Chart](outputs/figures/fig1_model_comparison_bar.png)

### Feature & Sensor Ablation Heatmap
![Feature Ablation Heatmap](outputs/figures/fig2_feature_ablation_heatmap.png)

### Confusion Matrices (Best Multi-Class Model vs. TWDTW)
![Confusion Matrices](outputs/figures/fig3_confusion_matrices.png)

### TreeSHAP Multi-Modal Feature Attribution
![SHAP Feature Importance](outputs/figures/fig4_shap_feature_importance.png)

---

## Wall-to-Wall Mandya District Classification (250 m, Jun 2025 – May 2026)

### Mandya Binary Sugarcane & Multi-Crop Maps
| Binary Sugarcane Map | 18-Class Multi-Crop Map |
| :---: | :---: |
| ![Mandya Binary Sugarcane Map](outputs/maps/mandya_binary_map.png) | ![Mandya Multi-Crop Map](outputs/maps/mandya_multicrop_map.png) |

### Mandya Crop Area Statistics (`448,337.50 ha` Cropland)
| Scope | Class | Pixels (250 m) | Area (ha) | Share (%) |
| :--- | ---: | ---: | ---: | ---: |
| binary_summary | Sugarcane (Binary) | 4720 | 29,500.00 | 6.58% |
| binary_summary | Non-Sugarcane Ag (Binary) | 67014 | 418,837.50 | 93.42% |
| multicrop_overall | Arecanut | 217 | 1,356.25 | 0.30% |
| multicrop_overall | Coconut | 12304 | 76,900.00 | 17.15% |
| multicrop_overall | Cotton | 276 | 1,725.00 | 0.38% |
| multicrop_overall | Fallow | 21 | 131.25 | 0.03% |
| multicrop_overall | Ginger | 2093 | 13,081.25 | 2.92% |
| multicrop_overall | Greengram | 71 | 443.75 | 0.10% |
| multicrop_overall | Maize | 10047 | 62,793.75 | 14.01% |
| multicrop_overall | Others | 8 | 50.00 | 0.01% |
| multicrop_overall | Paddy | 8952 | 55,950.00 | 12.48% |
| multicrop_overall | Ragi | 30646 | 191,537.50 | 42.72% |
| multicrop_overall | Sorghum | 478 | 2,987.50 | 0.67% |
| multicrop_overall | Soyabean | 66 | 412.50 | 0.09% |
| multicrop_overall | Sugarcane | 6470 | 40,437.50 | 9.02% |
| multicrop_overall | Tobacco | 82 | 512.50 | 0.11% |
| multicrop_overall | Tur | 3 | 18.75 | 0.00% |

### Mandya Sugarcane Area by Taluk & Irrigation Command Area
| Breakdown | Region / Zone | Sugarcane Area (ha) | Sugarcane Share (%) | Total Cropland |
| :--- | ---: | ---: | ---: | ---: |
| taluk_sugarcane | Krishnarajapet | 31.25 | 0.03% | Total Ag Area = 92,112 ha |
| taluk_sugarcane | Maddur | 7,975.00 | 13.46% | Total Ag Area = 59,256 ha |
| taluk_sugarcane | Malavalli | 3,175.00 | 4.90% | Total Ag Area = 64,825 ha |
| taluk_sugarcane | Mandya | 13,487.50 | 22.54% | Total Ag Area = 59,850 ha |
| taluk_sugarcane | Nagamangala | 381.25 | 0.38% | Total Ag Area = 101,125 ha |
| taluk_sugarcane | Pandavapura | 1,837.50 | 5.59% | Total Ag Area = 32,900 ha |
| taluk_sugarcane | Srirangapatna | 2,612.50 | 6.83% | Total Ag Area = 38,269 ha |
| command_area_sugarcane | Hemavati | 968.75 | 0.61% | Total Ag Area = 157,775 ha |
| command_area_sugarcane | KRS | 27,650.00 | 17.33% | Total Ag Area = 159,525 ha |
| command_area_sugarcane | Kabini | 6.25 | 4.55% | Total Ag Area = 138 ha |
| command_area_sugarcane | Markonalli & Mangala | 25.00 | 1.70% | Total Ag Area = 1,469 ha |
| command_area_sugarcane | Outside Command Area | 850.00 | 0.66% | Total Ag Area = 129,431 ha |

---

## Pipeline Structure

```text
src/
├── 01_harmonize_gt.py                 # Ground-truth harmonization & 5km spatial StratifiedGroupKFold
├── 02_gee_extract_s1_s2.py            # GEE S1 (RVI, BR) + S2 (NDVI, EVI, SAVI) 24x15-day extraction
├── 02b_gee_extract_prithvi_chips.py   # GEE 6-band x 6-timestamp 32x32 Sentinel-2 HLS chip extraction
├── 03_extract_prithvi_embeddings.py   # Prithvi-EO-2.0-600M-TL FP16 GPU inference (1280-d embeddings)
├── 04_train_prithvi_gbdt.py           # Optuna-tuned XGBoost & LightGBM + TreeSHAP attribution
├── 05_train_dl_and_svm.py             # RBF-SVM, TempCNN, 1D-ResNet, InceptionTime, L-TAE, BiGRU, Fusion
├── 06_run_twdtw.py                    # Numba-accelerated multivariate TWDTW baseline & diagnostics
├── 07_feature_ablation.py             # 11-subset x 7-model systematic sensor & ancillary ablation
├── 08_compare_models.py               # Master comparison, McNemar tests, and 300-DPI figures
└── 09_generate_mandya_map.py          # Wall-to-wall 250m Mandya GeoTIFFs, area stats & cartography
```
