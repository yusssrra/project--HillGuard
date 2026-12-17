"""Generate realistic synthetic hourly hydrological time-series for mountainous catchments."""
from pathlib import Path
import numpy as np
import pandas as pd
from .features import build_features
from .config import FEATURE_COLUMNS, KNOWN_CATCHMENTS, DATA_DIR

def generate(n_hours: int = 1500, n_catchments: int = 6, seed: int = 42):
    """Generate multi-basin hourly meteorological and river stage records.
    
    Includes diurnal convective rainfall, intermittent cloudburst events,
    exponentially decaying hydrological storage, and river stage hydrographs.
    """
    rng = np.random.default_rng(seed)
    frames = []
    start = pd.Timestamp("2026-06-01 00:00:00") # Monsoon onset simulation
    
    basin_keys = list(KNOWN_CATCHMENTS.keys())[:n_catchments]
    if len(basin_keys) < n_catchments:
        for i in range(len(basin_keys), n_catchments):
            basin_keys.append(f"BASIN_{i+1:02d}")

    for c, cid in enumerate(basin_keys):
        meta = KNOWN_CATCHMENTS.get(cid, {
            "name": f"Catchment {cid}",
            "lat": 30.0 + c * 0.5,
            "lon": 78.0 + c * 0.5,
            "elevation_m": float(rng.uniform(1000, 3200)),
            "slope_deg": float(rng.uniform(25, 48)),
            "drainage_density": float(rng.uniform(2.5, 5.0))
        })
        
        slope = meta.get("slope_deg", float(rng.uniform(20, 50)))
        elevation = meta.get("elevation_m", float(rng.uniform(800, 3500)))
        drainage = meta.get("drainage_density", float(rng.uniform(2.0, 5.5)))
        lat = meta.get("lat", 30.0)
        lon = meta.get("lon", 78.0)
        
        t = np.arange(n_hours)
        
        # Diurnal solar cycle + seasonal monsoon oscillation
        diurnal = 0.8 + 0.6 * np.sin(2 * np.pi * (t % 24) / 24.0 - np.pi / 2.0)
        seasonal = 1.6 + 1.2 * np.sin(2 * np.pi * (t % 8760) / 8760.0)
        baseline_rate = (diurnal * seasonal).clip(0.1, 4.0)
        
        # Background rainfall (Gamma distributed)
        rain = rng.gamma(0.65, baseline_rate, n_hours)
        
        # Intermittent cloudburst and localized heavy convective storm clusters
        storm_mask = rng.random(n_hours) < 0.04
        storm_intensity = rng.gamma(3.0, 11.0, n_hours)
        rain += storm_mask * storm_intensity
        
        # Autoregressive persistence (multi-hour wet spells)
        for i in range(1, n_hours):
            if rng.random() < 0.22:
                rain[i] += 0.30 * rain[i-1]
        rain = np.clip(rain, 0.0, 110.0) # Up to 110 mm/h cloudburst ceiling

        # Soil moisture (responds with lag to 24h rolling rainfall + seasonal saturation)
        rain_24h_conv = np.convolve(rain, np.ones(24)/24.0, mode="same")
        soil = np.clip(
            0.22 + 0.007 * rain_24h_conv + rng.normal(0, 0.04, n_hours),
            0.05, 0.98
        )
        
        humidity = np.clip(65.0 + 0.35 * rain + rng.normal(0, 8, n_hours), 20.0, 100.0)
        temp = np.clip(22.0 - (elevation / 500.0) + 5.0 * np.sin(2 * np.pi * (t % 24) / 24.0) + rng.normal(0, 1.5, n_hours), -5.0, 38.0)
        
        # Hydrological river stage responds to cumulative rainfall, soil saturation, and terrain slope
        stage = np.zeros(n_hours)
        base_river = 0.8 + (elevation / 3000.0) * 0.4
        for i in range(n_hours):
            prev = stage[i-1] if i > 0 else base_river
            runoff_surge = 0.024 * rain[i] * (slope / 30.0) + 0.008 * (soil[i] * 100.0)
            stage[i] = max(0.2, 0.91 * prev + runoff_surge + rng.normal(0, 0.06))
        stage = np.clip(stage, 0.2, 9.5)
        
        frames.append(pd.DataFrame({
            "timestamp": pd.date_range(start, periods=n_hours, freq="h"),
            "catchment_id": cid,
            "rainfall_mm": np.round(rain, 2),
            "soil_moisture": np.round(soil, 3),
            "slope_deg": np.round(slope, 1),
            "elevation_m": np.round(elevation, 1),
            "drainage_density": np.round(drainage, 2),
            "temperature_c": np.round(temp, 1),
            "humidity_pct": np.round(humidity, 1),
            "river_stage_m": np.round(stage, 2),
            "lat": lat,
            "lon": lon
        }))
        
    raw = pd.concat(frames, ignore_index=True)
    feat = build_features(raw)
    
    # Latent synthetic flash-flood risk index
    z = (
        0.038 * feat["rain_1h"] +
        0.022 * feat["rain_3h"] +
        0.008 * feat["rain_6h"] +
        0.58 * feat["antecedent_precipitation_index"] +
        2.4 * feat["terrain_runoff_factor"] +
        0.22 * feat["river_stage_m"] +
        1.35 * feat["rain_burst_ratio"] +
        0.015 * feat["rain_acceleration"].clip(lower=0) +
        rng.normal(0, 0.75, len(feat))
    )
    
    # Stratified multi-class quantiles: Low (0), Moderate (1), High (2), Severe (3)
    q = np.quantile(z, [0.55, 0.80, 0.94])
    feat["risk_class"] = np.digitize(z, q).astype(int)
    
    return raw, feat

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw, feat = generate()
    raw_path = DATA_DIR / "synthetic_hourly_data.csv"
    feat_path = DATA_DIR / "synthetic_feature_dataset.csv"
    
    raw.to_csv(raw_path, index=False)
    feat.to_csv(feat_path, index=False)
    
    print(f"Generated {len(raw):,} hourly catchment records across {raw['catchment_id'].nunique()} basins.")
    print(f"Saved raw observations to: {raw_path}")
    print(f"Saved engineered dataset to: {feat_path}")
    print("Class distribution:\n", feat["risk_class"].value_counts().sort_index())
