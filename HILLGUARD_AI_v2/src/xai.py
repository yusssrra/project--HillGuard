"""Explainable AI (XAI) and local feature attribution engine for HILLGUARD-AI.

Provides transparent attribution of hydrological features to explain WHY
a specific risk classification (Low, Watch, High, Severe) or abstention
was produced by the ensemble.
"""
from typing import List, Dict, Any, Tuple, Union
import numpy as np
import pandas as pd
from .config import FEATURE_COLUMNS, CLASS_NAMES

# Baseline reference medians for mountain catchments under normal conditions
NORMAL_FEATURE_BASELINES = {
    "rain_1h": 2.0,
    "rain_3h": 6.0,
    "rain_6h": 12.0,
    "rain_24h": 25.0,
    "rain_burst_ratio": 1.0,
    "rain_acceleration": 0.0,
    "antecedent_precipitation_index": 5.0,
    "soil_moisture": 0.35,
    "slope_deg": 25.0,
    "elevation_m": 1800.0,
    "drainage_density": 2.5,
    "temperature_c": 18.0,
    "humidity_pct": 65.0,
    "river_stage_m": 1.2,
    "terrain_runoff_factor": 0.35,
    "wet_slope_interaction": 0.15,
    "rain_3h_x_terrain": 2.1,
    "rain_6h_x_api": 60.0
}

# Human-readable labels for features
FEATURE_DISPLAY_NAMES = {
    "rain_1h": "Latest 1h Rainfall (mm)",
    "rain_3h": "3h Accumulated Rain (mm)",
    "rain_6h": "6h Accumulated Rain (mm)",
    "rain_24h": "24h Accumulated Rain (mm)",
    "rain_burst_ratio": "Rain Burst Ratio (x baseline)",
    "rain_acceleration": "Rainfall Acceleration (mm/h²)",
    "antecedent_precipitation_index": "Antecedent Precip Index (API)",
    "soil_moisture": "Soil Moisture Saturation",
    "slope_deg": "Catchment Terrain Slope (°)",
    "elevation_m": "Elevation (m)",
    "drainage_density": "Drainage Density (km/km²)",
    "temperature_c": "Temperature (°C)",
    "humidity_pct": "Relative Humidity (%)",
    "river_stage_m": "River Stage Level (m)",
    "terrain_runoff_factor": "Terrain Runoff Susceptibility",
    "wet_slope_interaction": "Wet-Slope Interaction",
    "rain_3h_x_terrain": "Rain(3h) × Terrain Factor",
    "rain_6h_x_api": "Rain(6h) × API Memory"
}

def explain_prediction(
    models: List[Tuple[str, Any]],
    feature_row: Union[pd.DataFrame, pd.Series, Dict[str, float]],
    target_class_idx: int = 3
) -> Dict[str, Any]:
    """Compute local feature attributions explaining the prediction.
    
    Uses marginal sensitivity attribution across the ensemble relative to
    hydrological baseline conditions.
    
    Parameters
    ----------
    models : list of (name, pipeline)
        Fitted ensemble models.
    feature_row : DataFrame or dict
        Single row of engineered features.
    target_class_idx : int
        Index of class to explain (3 for Severe, or argmax).
        
    Returns
    -------
    dict
        Contributions for each feature, top drivers, and chart data.
    """
    if isinstance(feature_row, dict):
        f_df = pd.DataFrame([feature_row])
    elif isinstance(feature_row, pd.Series):
        f_df = pd.DataFrame([feature_row.to_dict()])
    else:
        f_df = feature_row.copy()
        
    for c in FEATURE_COLUMNS:
        if c not in f_df.columns:
            f_df[c] = NORMAL_FEATURE_BASELINES.get(c, 0.0)
            
    base_df = pd.DataFrame([NORMAL_FEATURE_BASELINES])
    
    # Compute base score and current score
    def get_ensemble_prob(df_input):
        probs = []
        for _, m in models:
            try:
                p = m.predict_proba(df_input[FEATURE_COLUMNS])[0]
                probs.append(p)
            except Exception:
                pass
        if not probs:
            return np.array([0.25, 0.25, 0.25, 0.25])
        return np.mean(probs, axis=0)

    actual_probs = get_ensemble_prob(f_df)
    baseline_probs = get_ensemble_prob(base_df)
    
    pred_idx = int(np.argmax(actual_probs))
    explain_idx = target_class_idx if target_class_idx is not None else pred_idx
    explain_class_name = CLASS_NAMES[explain_idx]
    
    actual_score = float(actual_probs[explain_idx])
    base_score = float(baseline_probs[explain_idx])
    total_delta = actual_score - base_score
    
    # Perturbation attribution
    attributions = {}
    row_vals = f_df[FEATURE_COLUMNS].iloc[0].to_dict()
    
    for col in FEATURE_COLUMNS:
        temp_df = f_df.copy()
        # Replace feature with baseline
        temp_df[col] = NORMAL_FEATURE_BASELINES[col]
        perturbed_prob = get_ensemble_prob(temp_df)[explain_idx]
        # Impact is how much probability drops when feature is reset to baseline
        impact = actual_score - perturbed_prob
        attributions[col] = float(impact)
        
    # Normalize attributions to match delta if non-zero
    raw_sum = sum(abs(v) for v in attributions.values()) + 1e-9
    scaling = abs(total_delta) / raw_sum if raw_sum > 0 else 1.0
    
    items = []
    for col, imp in attributions.items():
        scaled_val = imp * (scaling if abs(total_delta) > 0.02 else 1.0)
        items.append({
            "feature": col,
            "display_name": FEATURE_DISPLAY_NAMES.get(col, col),
            "actual_value": round(float(row_vals[col]), 3),
            "baseline_value": round(float(NORMAL_FEATURE_BASELINES[col]), 3),
            "contribution": round(float(scaled_val), 4),
            "direction": "Risk Escalator" if scaled_val > 0 else "Risk Mitigator"
        })
        
    # Sort by absolute contribution descending
    items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    
    top_escalators = [it for it in items if it["contribution"] > 0][:5]
    top_mitigators = [it for it in items if it["contribution"] < 0][:5]
    
    return {
        "explained_class": explain_class_name,
        "explained_class_idx": explain_idx,
        "actual_score": round(actual_score, 4),
        "baseline_score": round(base_score, 4),
        "net_delta": round(total_delta, 4),
        "all_attributions": items,
        "top_escalators": top_escalators,
        "top_mitigators": top_mitigators
    }
