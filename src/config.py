"""Shared configuration, geographic metadata, and alert schemas for HILLGUARD-AI."""
from pathlib import Path

# Base paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Core schema columns
RAW_COLUMNS = [
    "timestamp", "catchment_id", "rainfall_mm", "soil_moisture",
    "slope_deg", "elevation_m", "drainage_density", "temperature_c",
    "humidity_pct", "river_stage_m"
]

FEATURE_COLUMNS = [
    "rain_1h", "rain_3h", "rain_6h", "rain_24h",
    "rain_burst_ratio", "rain_acceleration", "antecedent_precipitation_index",
    "soil_moisture", "slope_deg", "elevation_m", "drainage_density",
    "temperature_c", "humidity_pct", "river_stage_m",
    "terrain_runoff_factor", "wet_slope_interaction",
    "rain_3h_x_terrain", "rain_6h_x_api"
]

CLASS_NAMES = ["Low", "Moderate", "High", "Severe"]
TARGET = "risk_class"

# Visual & Alert styling
CLASS_COLORS = {
    "Low": "#10B981",       # Green
    "Moderate": "#F59E0B",  # Amber / Yellow
    "High": "#F97316",      # Orange
    "Severe": "#DC2626",    # Red
    "Uncertain": "#8B5CF6"  # Purple / Indigo (Abstained)
}

CLASS_SEVERITY_LEVELS = {
    "Low": {
        "level": 0,
        "title": "LOW RISK (NORMAL)",
        "badge_color": "green",
        "action": "Routine hydrological surveillance. No immediate threat."
    },
    "Moderate": {
        "level": 1,
        "title": "WATCH (ELEVATED SATURATION)",
        "badge_color": "yellow",
        "action": "Issue hydrological advisory. Monitor upstream radar and river gauge velocity."
    },
    "High": {
        "level": 2,
        "title": "HIGH RISK (FLASH FLOOD WARNING)",
        "badge_color": "orange",
        "action": "Alert local emergency response units. Prepare vulnerable low-lying settlements for evacuation."
    },
    "Severe": {
        "level": 3,
        "title": "CRITICAL RISK (IMMINENT FLASH FLOOD)",
        "badge_color": "red",
        "action": "Trigger emergency sirens immediately. Execute mandatory evacuation protocols in mountain floodways."
    },
    "Uncertain": {
        "level": -1,
        "title": "UNCERTAIN (HUMAN VERIFICATION REQUIRED)",
        "badge_color": "purple",
        "action": "Model ensemble disagreement exceeds safety limits. Dispatch ground confirmation before broadcasting alert."
    }
}

# Pre-configured mountainous catchments with GIS centroids & physical characteristics
KNOWN_CATCHMENTS = {
    "BASIN_01": {
        "name": "Alaknanda - Chamoli Basin",
        "region": "Garhwal Himalayas, Uttarakhand",
        "lat": 30.375,
        "lon": 79.332,
        "elevation_m": 2450.0,
        "slope_deg": 38.5,
        "drainage_density": 3.8,
        "river_name": "Alaknanda River",
        "critical_river_stage_m": 4.5
    },
    "BASIN_02": {
        "name": "Beas - Mandi Valley",
        "region": "Himachal Pradesh",
        "lat": 31.708,
        "lon": 76.932,
        "elevation_m": 1820.0,
        "slope_deg": 34.0,
        "drainage_density": 3.2,
        "river_name": "Beas River",
        "critical_river_stage_m": 3.8
    },
    "BASIN_03": {
        "name": "Kabini - Wayanad Highlands",
        "region": "Western Ghats, Kerala",
        "lat": 11.685,
        "lon": 76.132,
        "elevation_m": 980.0,
        "slope_deg": 29.5,
        "drainage_density": 4.1,
        "river_name": "Kabini River",
        "critical_river_stage_m": 3.2
    },
    "BASIN_04": {
        "name": "Teesta - Mangan Catchment",
        "region": "North Sikkim",
        "lat": 27.502,
        "lon": 88.528,
        "elevation_m": 2880.0,
        "slope_deg": 44.5,
        "drainage_density": 4.6,
        "river_name": "Teesta River",
        "critical_river_stage_m": 5.0
    },
    "BASIN_05": {
        "name": "Parvati - Kullu Gorge",
        "region": "Himachal Pradesh",
        "lat": 31.986,
        "lon": 77.165,
        "elevation_m": 2240.0,
        "slope_deg": 41.0,
        "drainage_density": 3.7,
        "river_name": "Parvati River",
        "critical_river_stage_m": 3.9
    },
    "BASIN_06": {
        "name": "Mandakini - Rudraprayag",
        "region": "Uttarakhand",
        "lat": 30.285,
        "lon": 78.981,
        "elevation_m": 2100.0,
        "slope_deg": 42.0,
        "drainage_density": 4.2,
        "river_name": "Mandakini River",
        "critical_river_stage_m": 4.2
    }
}

# Warning policy presets
WARNING_PRESETS = {
    "Balanced (Default)": {"entropy_limit": 0.72, "disagreement_limit": 0.16},
    "Conservative (High Safety)": {"entropy_limit": 0.58, "disagreement_limit": 0.11},
    "Sensitive (Early Alert)": {"entropy_limit": 0.82, "disagreement_limit": 0.22}
}
