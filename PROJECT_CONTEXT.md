# Project Context: Mandya & Karnataka Crop Classification

This file records mandatory rules, data conventions, and project standards. All scripts, notebooks, and future tasks in this repository **must** strictly adhere to these rules.

## Mandatory Rules

1. **Crop Label Harmonization (Never Train on Raw `CCode`)**
   - Never train on raw `CCode` integers—integer crop codes conflict across districts and datasets.
   - Always harmonize crop classes using normalized crop names extracted from `Crop_Name1`, `Crop_Name`, `Crop_name`, `CropName`, `cropName`, or `Name` columns (ignoring raw `CCode`) before encoding target labels.

2. **Mandya Sugarcane Ground Truth Sourcing**
   - `data/raw/GT_Summer 2026/Mandya_GT26.shp` has **0 Sugarcane rows** (it contains only Paddy, Ragi, Maize, and Jowar).
   - Mandya Sugarcane ground truth **must** be sourced from `data/raw/Mandya_Hobli_sugracane.shp` (note exact filename spelling) and `data/raw/Grount Truth/` (`Kharif_2025/` and `Summer/`).

3. **Leakage-Free Spatial Cross-Validation**
   - Every model (classical ML, GBDTs, deep learning, and fusion models) **must** use the exact same 5-fold spatial `StratifiedGroupKFold` (`fold_id`) split to prevent spatial leakage and ensure fair model comparison.

4. **Prithvi-EO-2.0-600M-TL Inputs & Multi-Modal Feature Fusion**
   - `Prithvi-EO-2.0-600M-TL` takes **6 raw Sentinel-2 reflectance bands** (`B2`, `B3`, `B4`, `B8A`, `B11`, `B12`) across `T` timestamps.
   - Sentinel-1 radar indices (`RVI`, `BR`) and Sentinel-2 spectral indices (`NDVI`, `EVI`, `SAVI`) are fused downstream with the extracted Prithvi embeddings rather than fed as extra raw input channels into the backbone.

5. **Publication-Ready Figure Standards**
   - All figures **must** be saved at **300 DPI** with a **clean, minimalist white background**.

## Directory Structure

```text
mandya_crop_classification/
├── .venv/                  # Local Python virtual environment (git-ignored)
├── data/
│   ├── raw/                # Original shapefiles, Excel files, boundaries (git-ignored)
│   ├── processed/          # Harmonized labels, fold splits, extracted features
│   └── tiles_mandya/       # Satellite imagery tiles & chips (git-ignored)
├── src/                    # Reusable data, feature, modeling, and plotting modules
├── notebooks/              # Exploratory analysis and experiment notebooks
├── outputs/
│   ├── metrics/            # Evaluation metrics, CV scores, confusion matrices
│   ├── figures/            # 300 DPI plots and diagnostic figures
│   └── maps/               # Classification & spatial maps (*.png, *.pdf tracked)
├── PROJECT_CONTEXT.md      # Mandatory project rules (this file)
└── .gitignore              # Git exclusion rules for large/binary artifacts
```

## Raw Data Paths (`data/raw/`)

### Ground Truth Shapefiles
- `data/raw/GT_Summer 2026/`: Summer 2026 ground truth (`Davanagere_GT26.shp`, `Haveri_GT26.shp`, `Mandya_GT26.shp`, `Mysuru_GT26.shp`, `Shivamogga_GT26.shp`, `Yadgir_GT26.shp`)
- `data/raw/FInal_GT/`: District ground truth (`BelagaviSoyaGT.shp`, `BidarSoyaGT.shp`, `DharwadSoyaGt2.shp`, `HaveriSoyaGT.shp`, `KalaburagiSoyaGT.shp`)
- `data/raw/Grount Truth/`: 2025 ground truth (`Kharif_2025/Mandya.shp`, `Kharif_2025/Mysuru.shp`, `Summer/Mandya.shp`, `Summer/Mysuru.shp`)
- `data/raw/Mandya_Hobli_sugracane.shp`: Mandya hobli sugarcane ground truth shapefile
- `data/raw/Final_Comepting _Sugarcane Crop/`: Kharif, Rabi, and Summer 2025 competing & sugarcane crop ground truth across Bagalkote & Mandya (`Bagalkote_kharif/Bagalkote_Kharif_2025_gt.shp`, `Bagalkote_Rabi/Bagalkote_Rabi_2025.shp`, `Bagalkote_summer/Bagalkote_summer_2025_gt.shp`, `Mandya_Kharif/Mandya_Kharif_2025.shp`, `Mandya_Rabi/Mandya_Rabi_2025_gt.shp`, `Mandya_Summer/Mandya_Summer_2025.shp`)

### Harmonized Ground Truth & Splits (`data/processed/`)
- `data/processed/master_gt_v2.gpkg`: Deduplicated multi-source ground truth with preserved v1 `sample_id`s, strict 80/20 split (`split` = `train_80pct` / `test_20pct`), and 5-fold `StratifiedGroupKFold` (`fold_id` 0..4 inside `train_80pct`, `-1` inside `test_20pct`)
- `data/processed/train_gt_80pct.gpkg` & `data/processed/test_gt_20pct.gpkg`: Locked 80% training and 20% holdout ground truth splits
- `data/processed/gt_timeseries_v2.parquet`, `data/processed/prithvi_chips_v2.npz`, `data/processed/prithvi_embeddings_v2.parquet`: Incrementally extracted v2 S1+S2 features, Prithvi 6-band chips, and Prithvi-EO-2.0-600M embeddings

### Ancillary Spatial & Tabular Datasets
- `data/raw/District Boundary/`: District boundary shapefile (`District.shp`)
- `data/raw/Agriculture Crop Mask/`: Agricultural crop mask shapefiles (`Mandya.shp`, `Mysuru.shp`)
- `data/raw/Command Area/`: Irrigation command area shapefile (`Command Area.shp`)
- `data/raw/Soil/`: Soil shapefiles (`Mandya.shp`, `Mysuru.shp`)
- `data/raw/Weather/`: Weather time-series workbook (`Weather.xlsx`)
- `data/raw/Harvest details.xlsx`: Harvest metadata spreadsheet
