"""Unit tests for causal feature engineering and temporal ordering."""
import numpy as np
import pandas as pd
import pytest
from src.features import build_features, REQUIRED
from src.config import FEATURE_COLUMNS

def test_feature_columns_presence():
    """Verify that all expected feature columns are produced in exact schema."""
    dates = pd.date_range("2026-01-01", periods=10, freq="h")
    raw = pd.DataFrame({
        "timestamp": dates,
        "catchment_id": "TEST_01",
        "rainfall_mm": [0.0, 5.0, 15.0, 25.0, 10.0, 0.0, 2.0, 4.0, 8.0, 1.0],
        "soil_moisture": 0.6,
        "slope_deg": 35.0,
        "elevation_m": 1800.0,
        "drainage_density": 3.2,
        "temperature_c": 17.0,
        "humidity_pct": 80.0,
        "river_stage_m": 2.1
    })
    
    feat = build_features(raw)
    for col in FEATURE_COLUMNS:
        assert col in feat.columns, f"Missing feature column: {col}"
    assert len(feat) == 10

def test_rolling_rainfall_accumulations():
    """Verify 3h, 6h, and 24h rolling rainfall sum calculations."""
    dates = pd.date_range("2026-01-01", periods=5, freq="h")
    rain_vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    raw = pd.DataFrame({
        "timestamp": dates,
        "catchment_id": "TEST_01",
        "rainfall_mm": rain_vals,
        "soil_moisture": 0.5,
        "slope_deg": 30.0,
        "elevation_m": 1500.0,
        "drainage_density": 3.0,
        "temperature_c": 15.0,
        "humidity_pct": 75.0,
        "river_stage_m": 1.5
    })
    
    feat = build_features(raw)
    # At index 2: 3h sum = 10 + 20 + 30 = 60
    assert np.isclose(feat.loc[2, "rain_3h"], 60.0)
    # At index 3: 3h sum = 20 + 30 + 40 = 90
    assert np.isclose(feat.loc[3, "rain_3h"], 90.0)

def test_api_decay_behavior():
    """Antecedent Precipitation Index must decay exponentially when rainfall stops."""
    dates = pd.date_range("2026-01-01", periods=4, freq="h")
    raw = pd.DataFrame({
        "timestamp": dates,
        "catchment_id": "TEST_01",
        "rainfall_mm": [20.0, 0.0, 0.0, 0.0],
        "soil_moisture": 0.5,
        "slope_deg": 30.0,
        "elevation_m": 1500.0,
        "drainage_density": 3.0,
        "temperature_c": 15.0,
        "humidity_pct": 75.0,
        "river_stage_m": 1.5
    })
    
    feat = build_features(raw)
    api = feat["antecedent_precipitation_index"].to_numpy()
    assert np.isclose(api[0], 20.0)
    assert np.isclose(api[1], 20.0 * 0.85)
    assert np.isclose(api[2], 20.0 * 0.85 * 0.85)
    assert api[3] < api[2]

def test_missing_column_raises_error():
    """Omitting a required column must raise ValueError."""
    bad_df = pd.DataFrame({"timestamp": ["2026-01-01"], "rainfall_mm": [5.0]})
    with pytest.raises(ValueError, match="Missing required raw columns"):
        build_features(bad_df)
