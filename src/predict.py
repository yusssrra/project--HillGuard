"""Prediction service for batch, streaming, and single-catchment inference."""
from pathlib import Path
from typing import List, Dict, Any, Optional
import joblib
import pandas as pd
from .features import build_features
from .model import ensemble_predict, predict_model_breakdown
from .warning import warning_decision
from .xai import explain_prediction
from .config import FEATURE_COLUMNS, MODELS_DIR

def get_loaded_bundle(bundle_path: Optional[Path] = None):
    """Load model bundle with path fallback."""
    path = bundle_path or (MODELS_DIR / "hillguard_ensemble.joblib")
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run: python -m src.generate_data && python -m src.train"
        )
    return joblib.load(path)

def predict_from_raw(
    raw: pd.DataFrame,
    include_xai: bool = True,
    latest_only: bool = True,
    entropy_limit: float = 0.72,
    disagreement_limit: float = 0.16
) -> List[Dict[str, Any]]:
    """Generate risk predictions, uncertainty assessments, and explanations from raw observations.
    
    Parameters
    ----------
    raw : DataFrame
        Observational data matching RAW_COLUMNS.
    include_xai : bool
        Whether to compute local XAI feature explanations.
    latest_only : bool
        If True, returns only the latest timestamp per catchment. If False, returns all timestamps.
    entropy_limit : float
        Abstention entropy cutoff.
    disagreement_limit : float
        Abstention disagreement cutoff.
    """
    bundle = get_loaded_bundle()
    models = bundle["models"]
    
    engineered = build_features(raw)
    
    if latest_only:
        eval_df = engineered.sort_values("timestamp").groupby("catchment_id", as_index=False).tail(1)
    else:
        eval_df = engineered.sort_values(["catchment_id", "timestamp"]).reset_index(drop=True)
        
    probs, entropy, disagreement = ensemble_predict(models, eval_df)
    breakdowns = predict_model_breakdown(models, eval_df)
    
    results = []
    for i, (_, row) in enumerate(eval_df.iterrows()):
        cid = str(row["catchment_id"])
        ts = str(row["timestamp"])
        
        decision = warning_decision(
            probabilities=probs[i],
            entropy=float(entropy[i]),
            disagreement=float(disagreement[i]),
            entropy_limit=entropy_limit,
            disagreement_limit=disagreement_limit,
            catchment_id=cid
        )
        
        model_votes = {
            m_name: [round(float(p), 4) for p in breakdowns[m_name][i]]
            for m_name in breakdowns
        }
        
        item = {
            "catchment_id": cid,
            "timestamp": ts,
            "lat": float(row.get("lat", 30.0)),
            "lon": float(row.get("lon", 78.0)),
            "risk": decision["risk"],
            "status": decision["status"],
            "severity_level": decision["severity_level"],
            "confidence": decision["confidence"],
            "abstain": decision["abstain"],
            "entropy": decision["entropy"],
            "disagreement": decision["disagreement"],
            "color": decision["color"],
            "badge_color": decision["badge_color"],
            "action_directive": decision["action_directive"],
            "message": decision["message"],
            "class_probabilities": decision["probabilities"],
            "model_breakdown": model_votes,
            "hydrological_snapshot": {
                "rainfall_1h_mm": round(float(row.get("rain_1h", 0)), 1),
                "rainfall_6h_mm": round(float(row.get("rain_6h", 0)), 1),
                "rain_burst_ratio": round(float(row.get("rain_burst_ratio", 1.0)), 2),
                "soil_moisture": round(float(row.get("soil_moisture", 0.5)), 3),
                "river_stage_m": round(float(row.get("river_stage_m", 1.0)), 2),
                "terrain_runoff_factor": round(float(row.get("terrain_runoff_factor", 0.5)), 3)
            }
        }
        
        if include_xai:
            xai_res = explain_prediction(models, row)
            item["xai_explanation"] = {
                "top_escalators": xai_res["top_escalators"],
                "top_mitigators": xai_res["top_mitigators"]
            }
            
        results.append(item)
        
    return results
