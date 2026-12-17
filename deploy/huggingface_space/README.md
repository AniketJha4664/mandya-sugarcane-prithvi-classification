---
title: Mandya Crop & Sugarcane Classifier
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: "1.44.0"
app_file: app.py
pinned: false
---

# Mandya & Karnataka Crop Classification (Cloud Space Edition)

Live Google Earth Engine (Sentinel-1 SAR `RVI/BR` + Sentinel-2 Optical `NDVI/EVI/SAVI`) crop classification and Sugarcane monitoring app.

## Setup Secrets in Hugging Face Space Settings
Add these under **Settings -> Variables and secrets**:
1. `GEE_PROJECT_ID` — your Earth Engine Cloud project ID (e.g. `kisan-ka-batman`).
2. `GEE_SERVICE_ACCOUNT_JSON` *(Secret)* — full JSON contents of a Google Cloud Service Account key authorized for Earth Engine.
3. Optional: upload your `live_bundle/` artifacts (`s1s2_lgb_*.joblib`, `label_encoder.json`, `twdtw_reference.npz`) into `live_bundle/` via Git LFS to run the full 24-class GBDT + TWDTW stack in the cloud alongside Sentinel-1/2 phenology!
