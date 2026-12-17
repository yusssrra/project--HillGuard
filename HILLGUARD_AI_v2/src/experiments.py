"""Ablation experiments comparing hydrological feature groupings and cross-basin generalization."""
from pathlib import Path
import json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, recall_score, balanced_accuracy_score
from .config import FEATURE_COLUMNS, CLASS_NAMES, DATA_DIR, REPORTS_DIR

GROUPS = {
    "baseline_raw": [
        "rain_1h", "rain_3h", "rain_6h", "soil_moisture",
        "slope_deg", "elevation_m", "drainage_density", "temperature_c",
        "humidity_pct", "river_stage_m"
    ],
    "plus_burst": ["rain_burst_ratio", "rain_acceleration"],
    "plus_memory": ["antecedent_precipitation_index", "rain_24h"],
    "plus_terrain": ["terrain_runoff_factor", "wet_slope_interaction", "rain_3h_x_terrain", "rain_6h_x_api"]
}

def run_chronological_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Run chronological feature ablations."""
    cutoff = df["timestamp"].quantile(0.80)
    train = df[df["timestamp"] <= cutoff]
    test = df[df["timestamp"] > cutoff]
    
    configs = {
        "1_Baseline_Raw": GROUPS["baseline_raw"],
        "2_Plus_Burst_Dynamics": GROUPS["baseline_raw"] + GROUPS["plus_burst"],
        "3_Plus_Hydrological_Memory": GROUPS["baseline_raw"] + GROUPS["plus_burst"] + GROUPS["plus_memory"],
        "4_Full_HILLGUARD_v2": list(dict.fromkeys(FEATURE_COLUMNS))
    }
    
    results = []
    for exp_name, cols in configs.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(
                n_estimators=150, max_depth=12, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            ))
        ])
        pipe.fit(train[cols], train["risk_class"])
        pred = pipe.predict(test[cols])
        
        results.append({
            "experiment": exp_name,
            "feature_count": len(cols),
            "macro_f1": round(float(f1_score(test["risk_class"], pred, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(test["risk_class"], pred)), 4),
            "severe_recall": round(float(recall_score(test["risk_class"], pred, labels=[3], average="macro", zero_division=0)), 4)
        })
        
    return pd.DataFrame(results)

def run_spatial_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Run Leave-One-Basin-Out (LOBO) spatial cross validation."""
    basins = df["catchment_id"].unique()
    results = []
    
    for basin in basins:
        train = df[df["catchment_id"] != basin]
        test = df[df["catchment_id"] == basin]
        
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(
                n_estimators=150, max_depth=12, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            ))
        ])
        pipe.fit(train[FEATURE_COLUMNS], train["risk_class"])
        pred = pipe.predict(test[FEATURE_COLUMNS])
        
        results.append({
            "held_out_basin": basin,
            "test_samples": len(test),
            "macro_f1": round(float(f1_score(test["risk_class"], pred, average="macro", zero_division=0)), 4),
            "severe_recall": round(float(recall_score(test["risk_class"], pred, labels=[3], average="macro", zero_division=0)), 4)
        })
        
    return pd.DataFrame(results)

def main():
    data_path = DATA_DIR / "synthetic_feature_dataset.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Feature dataset not found at {data_path}.")
        
    df = pd.read_csv(data_path, parse_dates=["timestamp"]).sort_values("timestamp")
    
    print("=== Running Chronological Feature Ablation ===")
    chrono_df = run_chronological_ablations(df)
    print(chrono_df.to_string(index=False))
    
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    chrono_df.to_csv(REPORTS_DIR / "ablation_results.csv", index=False)
    
    print("\n=== Running Spatial Leave-One-Basin-Out Evaluation ===")
    spatial_df = run_spatial_ablations(df)
    print(spatial_df.to_string(index=False))
    spatial_df.to_csv(REPORTS_DIR / "spatial_ablation_results.csv", index=False)
    
    print("\n[NOTE] Experiments executed on synthetic benchmark dataset.")

if __name__ == "__main__":
    main()
