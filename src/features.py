"""Causal hydrological feature engineering for mountainous flash-flood risk."""
from typing import List, Dict, Any, Union
import numpy as np
import pandas as pd
from .config import FEATURE_COLUMNS, RAW_COLUMNS, KNOWN_CATCHMENTS

REQUIRED = [
    "timestamp", "catchment_id", "rainfall_mm", "soil_moisture",
    "slope_deg", "elevation_m", "drainage_density", "temperature_c",
    "humidity_pct", "river_stage_m"
]

def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Engineer causal hydrological features from raw catchment observations.
    
    Guarantees strict causal ordering: only current and past timestamps are used.
    Features capture three hydrological dimensions:
      1. Immediate rainfall burst dynamics (1h, 3h, 6h, 24h, burst ratio, acceleration).
      2. Antecedent hydrological memory (exponentially decaying API).
      3. Nonlinear terrain conditioning (slope x wetness, runoff susceptibility proxy).
    """
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}")
        
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Invalid or missing timestamps detected.")
        
    df = df.sort_values(["catchment_id", "timestamp"]).reset_index(drop=True)

    numeric = [c for c in REQUIRED if c not in ("timestamp", "catchment_id")]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        
    # Forward-fill missing static catchment characteristics within each basin
    df[numeric] = df.groupby("catchment_id", group_keys=False)[numeric].ffill()
    
    # Safe bounded imputation for meteorological observations
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0.0)
    df["soil_moisture"] = df["soil_moisture"].clip(0.0, 1.0)
    df["slope_deg"] = df["slope_deg"].clip(0.0, 80.0)
    df["drainage_density"] = df["drainage_density"].clip(0.1, 10.0)
    df["river_stage_m"] = df["river_stage_m"].clip(0.05, 25.0)

    g = df.groupby("catchment_id", group_keys=False)
    
    # 1. Multi-temporal rainfall accumulations
    df["rain_1h"] = df["rainfall_mm"].clip(lower=0.0)
    df["rain_3h"] = g["rain_1h"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["rain_6h"] = g["rain_1h"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    df["rain_24h"] = g["rain_1h"].transform(lambda s: s.rolling(24, min_periods=1).sum())

    # 2. Rainfall burst ratio & acceleration (flash convective storm signal)
    prior_mean = g["rain_1h"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=2).mean()
    )
    df["rain_burst_ratio"] = (
        df["rain_1h"] / (prior_mean.fillna(0.0) + 0.5)
    ).clip(0.0, 25.0)
    
    prior_rain = g["rain_1h"].shift(1).fillna(0.0)
    df["rain_acceleration"] = (df["rain_1h"] - prior_rain).clip(-60.0, 60.0)

    # 3. Antecedent Precipitation Index (API): exponentially decaying rainfall memory (k=0.85/hr)
    api_values = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby("catchment_id", sort=False):
        api = 0.0
        vals = []
        for rainfall in group["rain_1h"].to_numpy():
            api = 0.85 * api + float(rainfall)
            vals.append(api)
        api_values.loc[group.index] = vals
    df["antecedent_precipitation_index"] = api_values

    # 4. Dimensionless terrain runoff susceptibility factor (0 to 1)
    slope_term = (df["slope_deg"].clip(0.0, 60.0) / 60.0)
    drainage_term = (df["drainage_density"].clip(0.0, 6.0) / 6.0)
    wetness = df["soil_moisture"].clip(0.0, 1.0)
    
    df["terrain_runoff_factor"] = (
        0.45 * slope_term + 0.30 * drainage_term + 0.25 * wetness
    ).clip(0.0, 1.0)
    
    # 5. Non-linear interaction terms
    df["wet_slope_interaction"] = wetness * slope_term
    df["rain_3h_x_terrain"] = df["rain_3h"] * df["terrain_runoff_factor"]
    df["rain_6h_x_api"] = df["rain_6h"] * df["antecedent_precipitation_index"]

    # Attach GIS coordinates if available or known
    if "lat" not in df.columns or "lon" not in df.columns:
        latitudes = []
        longitudes = []
        for cid in df["catchment_id"]:
            meta = KNOWN_CATCHMENTS.get(cid, {})
            latitudes.append(meta.get("lat", 30.5))
            longitudes.append(meta.get("lon", 78.5))
        df["lat"] = latitudes
        df["lon"] = longitudes

    return df

def build_single_scenario_features(scenario_dict: Dict[str, Any]) -> pd.DataFrame:
    """Helper to convert a single scenario parameter dict into a full 24h DataFrame and build features."""
    previous = float(scenario_dict.get("previous", 4.0))
    rain_now = float(scenario_dict.get("rain_now", 25.0))
    seq = [previous] * 23 + [rain_now]
    
    cid = scenario_dict.get("catchment_id", "DEMO_BASIN")
    meta = KNOWN_CATCHMENTS.get(cid, {})
    
    raw = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01 00:00:00", periods=24, freq="h"),
        "catchment_id": cid,
        "rainfall_mm": seq,
        "soil_moisture": float(scenario_dict.get("soil", scenario_dict.get("soil_moisture", 0.65))),
        "slope_deg": float(scenario_dict.get("slope", scenario_dict.get("slope_deg", meta.get("slope_deg", 32.0)))),
        "elevation_m": float(scenario_dict.get("elevation", scenario_dict.get("elevation_m", meta.get("elevation_m", 1800.0)))),
        "drainage_density": float(scenario_dict.get("drainage", scenario_dict.get("drainage_density", meta.get("drainage_density", 3.2)))),
        "temperature_c": float(scenario_dict.get("temp", scenario_dict.get("temperature_c", 17.0))),
        "humidity_pct": float(scenario_dict.get("humidity", scenario_dict.get("humidity_pct", 85.0))),
        "river_stage_m": float(scenario_dict.get("river", scenario_dict.get("river_stage_m", 2.5))),
    })
    return build_features(raw)
