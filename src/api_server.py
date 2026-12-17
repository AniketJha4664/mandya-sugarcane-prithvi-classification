"""FastAPI REST Server for Live GEE + Prithvi-EO-2.0-600M Crop Classification.

Launch:
  uvicorn src.api_server:app --reload --host 0.0.0.0 --port 8000

Primary endpoint:
  POST /predict
  Body: {"lat": 12.52, "lon": 76.89, "start_date": "2025-06-01", "end_date": "2026-06-01", "use_prithvi": true}
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

live_mod = importlib.import_module("live_inference")

app = FastAPI(
    title="Mandya & Karnataka Live Crop Classification API",
    description=(
        "Real-time crop classification & Sugarcane detection using Google Earth Engine "
        "(Sentinel-1 RVI/BR + Sentinel-2 NDVI/EVI/SAVI) fused with Prithvi-EO-2.0-600M-TL."
    ),
    version="2.0.0",
)


class PredictRequest(BaseModel):
    lat: float | None = Field(default=None, description="Point latitude (WGS84), e.g. 12.52")
    lon: float | None = Field(default=None, description="Point longitude (WGS84), e.g. 76.89")
    bbox: list[float] | None = Field(
        default=None,
        description="Optional [min_lon, min_lat, max_lon, max_lat] bounding box in WGS84",
    )
    geojson: dict[str, Any] | None = Field(
        default=None,
        description="Optional GeoJSON Geometry / Feature / FeatureCollection in WGS84",
    )
    start_date: str = Field(default=live_mod.DEFAULT_START_DATE, description="Start date YYYY-MM-DD")
    end_date: str = Field(default=live_mod.DEFAULT_END_DATE, description="End date YYYY-MM-DD")
    use_prithvi: bool = Field(
        default=True,
        description="If true, fetch 32x32 6-band HLS chips and fuse Prithvi-EO-2.0-600M; if false, run S1+S2 only.",
    )
    model_name: str = Field(
        default="Ensemble (LightGBM + XGBoost)",
        description="Model name from supported 10-model catalog.",
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service status, CUDA device info, and loaded model bundle metadata."""
    predictor = live_mod.get_predictor()
    return {
        "status": "ok",
        "device": str(predictor.device),
        "n_classes": predictor.n_classes,
        "classes": predictor.classes,
        "supported_models": live_mod.SUPPORTED_MODELS,
        "n_train_80pct": predictor.meta.get("n_train_80pct"),
        "n_test_20pct": predictor.meta.get("n_test_20pct"),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    """Predict crop class, Top-3 probabilities, Sugarcane probability, and 24-step phenology curve."""
    predictor = live_mod.get_predictor()
    try:
        if req.geojson is not None:
            return predictor.predict_geojson(
                req.geojson,
                start_date=req.start_date,
                end_date=req.end_date,
                use_prithvi=req.use_prithvi,
                model_name=req.model_name,
            )
        if req.bbox is not None:
            if len(req.bbox) != 4:
                raise HTTPException(status_code=422, detail="bbox must have 4 floats: [min_lon, min_lat, max_lon, max_lat]")
            return predictor.predict_bbox(
                req.bbox[0],
                req.bbox[1],
                req.bbox[2],
                req.bbox[3],
                start_date=req.start_date,
                end_date=req.end_date,
                use_prithvi=req.use_prithvi,
                model_name=req.model_name,
            )
        if req.lat is not None and req.lon is not None:
            return predictor.predict_point(
                lat=req.lat,
                lon=req.lon,
                start_date=req.start_date,
                end_date=req.end_date,
                use_prithvi=req.use_prithvi,
                model_name=req.model_name,
            )
        raise HTTPException(status_code=422, detail="Provide either (lat, lon), bbox, or geojson.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Live inference failed: {exc}") from exc
