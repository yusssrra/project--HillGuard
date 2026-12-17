"""FastAPI Production REST API for HILLGUARD-AI v2.

Endpoints:
  GET  /health           System health, model status, and feature manifest.
  GET  /basins           GIS catchment directory and baseline geomorphology.
  POST /predict          Real-time prediction with uncertainty & XAI.
  POST /simulate         Hypothetical storm scenario simulation.
  POST /bulletin         Generate formal Civil Defense Emergency Bulletin.
"""
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import (
    FEATURE_COLUMNS, CLASS_NAMES, KNOWN_CATCHMENTS,
    WARNING_PRESETS, CLASS_COLORS
)
from src.features import build_features, build_single_scenario_features
from src.predict import get_loaded_bundle, predict_from_raw
from src.warning import warning_decision, generate_emergency_bulletin
from src.xai import explain_prediction

PUBLIC_DIR = Path(__file__).resolve().parent / "public"

app = FastAPI(
    title="HILLGUARD-AI Early Warning API",
    description="Terrain-aware, uncertainty-guided mountain flash-flood risk intelligence service.",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- Request / Response Models -----------------

class ScenarioRequest(BaseModel):
    catchment_id: str = Field(default="BASIN_01", description="Catchment basin code")
    rain_now: float = Field(default=35.0, ge=0.0, le=250.0, description="Latest hourly rainfall (mm/h)")
    previous: float = Field(default=8.0, ge=0.0, le=100.0, description="Prior 6h mean rainfall (mm/h)")
    soil_moisture: float = Field(default=0.72, ge=0.0, le=1.0, description="Soil saturation (0-1)")
    slope_deg: Optional[float] = Field(default=None, ge=0.0, le=80.0, description="Catchment slope degrees")
    elevation_m: Optional[float] = Field(default=None, ge=100.0, le=6000.0, description="Elevation in meters")
    drainage_density: Optional[float] = Field(default=None, ge=0.1, le=10.0, description="Drainage density km/km²")
    temperature_c: float = Field(default=16.5, description="Ambient temperature (°C)")
    humidity_pct: float = Field(default=88.0, ge=0.0, le=100.0, description="Relative humidity (%)")
    river_stage_m: float = Field(default=3.2, ge=0.1, le=25.0, description="Current river gauge stage (m)")
    entropy_limit: float = Field(default=0.72, description="Entropy abstention threshold")
    disagreement_limit: float = Field(default=0.16, description="Disagreement abstention threshold")

class RawObservation(BaseModel):
    timestamp: str = Field(description="ISO 8601 hourly timestamp")
    catchment_id: str = Field(description="Unique basin identifier")
    rainfall_mm: float = Field(ge=0.0, description="Hourly rainfall total mm")
    soil_moisture: float = Field(ge=0.0, le=1.0, description="Soil moisture ratio 0-1")
    slope_deg: float = Field(ge=0.0, le=90.0, description="Mean basin slope")
    elevation_m: float = Field(ge=0.0, description="Basin elevation meters")
    drainage_density: float = Field(ge=0.0, description="Drainage density")
    temperature_c: float = Field(description="Ambient temperature °C")
    humidity_pct: float = Field(ge=0.0, le=100.0, description="Relative humidity %")
    river_stage_m: float = Field(ge=0.0, description="River gauge height meters")

class BatchObservationRequest(BaseModel):
    observations: List[RawObservation]
    latest_only: bool = Field(default=True, description="Return only latest prediction per basin")
    include_xai: bool = Field(default=True, description="Compute local XAI attributions")

# ----------------- Endpoints -----------------

@app.get("/", tags=["General"])
def root(request: Request):
    accept = request.headers.get("accept", "")
    index_file = PUBLIC_DIR / "index.html"
    if "text/html" in accept and index_file.exists():
        return FileResponse(index_file, media_type="text/html")
    return {
        "service": "HILLGUARD-AI Early Warning API",
        "version": "2.1.0",
        "status": "online",
        "dashboard": "/dashboard",
        "documentation": "/docs"
    }

@app.get("/dashboard", tags=["General"], include_in_schema=False)
def serve_dashboard():
    index_file = PUBLIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(index_file, media_type="text/html")

@app.get("/styles.css", include_in_schema=False)
def serve_css():
    f = PUBLIC_DIR / "styles.css"
    if not f.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(f, media_type="text/css")

@app.get("/app.js", include_in_schema=False)
def serve_js():
    f = PUBLIC_DIR / "app.js"
    if not f.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(f, media_type="application/javascript")

@app.get("/precomputed_data.json", include_in_schema=False)
def serve_precomputed():
    f = PUBLIC_DIR / "precomputed_data.json"
    if not f.exists():
        f = Path(__file__).resolve().parent / "precomputed_data.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(f, media_type="application/json")

@app.get("/health", tags=["General"])
def health_check():
    try:
        bundle = get_loaded_bundle()
        models_loaded = [name for name, _ in bundle["models"]]
        model_ready = True
    except Exception as e:
        models_loaded = []
        model_ready = False
        
    return {
        "status": "healthy" if model_ready else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": model_ready,
        "ensemble_members": models_loaded,
        "feature_count": len(FEATURE_COLUMNS),
        "classes": CLASS_NAMES
    }

@app.get("/basins", tags=["Metadata"])
def get_catchments():
    """List monitored mountain catchments and physical parameters."""
    return {
        "count": len(KNOWN_CATCHMENTS),
        "catchments": KNOWN_CATCHMENTS
    }

@app.post("/simulate", tags=["Inference"])
def simulate_scenario(req: ScenarioRequest):
    """Simulate a 24-hour storm scenario and evaluate flash flood risk."""
    meta = KNOWN_CATCHMENTS.get(req.catchment_id, {})
    scen_dict = {
        "catchment_id": req.catchment_id,
        "rain_now": req.rain_now,
        "previous": req.previous,
        "soil": req.soil_moisture,
        "slope": req.slope_deg or meta.get("slope_deg", 32.0),
        "elevation": req.elevation_m or meta.get("elevation_m", 1800.0),
        "drainage": req.drainage_density or meta.get("drainage_density", 3.2),
        "temp": req.temperature_c,
        "humidity": req.humidity_pct,
        "river": req.river_stage_m
    }
    
    try:
        raw_seq = build_single_scenario_features(scen_dict)
        preds = predict_from_raw(
            raw_seq,
            include_xai=True,
            latest_only=True,
            entropy_limit=req.entropy_limit,
            disagreement_limit=req.disagreement_limit
        )
        if not preds:
            raise HTTPException(status_code=500, detail="Failed to generate prediction")
        return preds[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-batch", tags=["Inference"])
def predict_batch(req: BatchObservationRequest):
    """Process an array of multi-hour or multi-basin hourly observations."""
    if not req.observations:
        raise HTTPException(status_code=400, detail="Observation list is empty")
        
    raw_df = pd.DataFrame([obs.dict() for obs in req.observations])
    try:
        results = predict_from_raw(
            raw_df,
            include_xai=req.include_xai,
            latest_only=req.latest_only
        )
        return {
            "count": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/bulletin", tags=["Disaster Management"])
def create_bulletin(req: ScenarioRequest):
    """Generate a formal Civil Defense Warning Bulletin for emergency services."""
    sim = simulate_scenario(req)
    bulletin_text = generate_emergency_bulletin(
        decision={
            "risk": sim["risk"],
            "status": sim["status"],
            "message": sim["message"],
            "confidence": sim["confidence"],
            "abstain": sim["abstain"],
            "entropy": sim["entropy"],
            "disagreement": sim["disagreement"],
            "action_directive": sim["action_directive"]
        },
        catchment_id=req.catchment_id,
        latest_metrics=sim["hydrological_snapshot"]
    )
    return {
        "catchment_id": req.catchment_id,
        "status": sim["status"],
        "risk": sim["risk"],
        "bulletin_text": bulletin_text
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
