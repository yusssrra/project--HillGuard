"""Validation utility for observational hourly catchment CSV files."""
import argparse
from typing import List, Dict, Any
import pandas as pd
from .features import REQUIRED

EXPECTED_RANGES = {
    "rainfall_mm": (0.0, 500.0),
    "soil_moisture": (0.0, 1.0),
    "slope_deg": (0.0, 90.0),
    "elevation_m": (0.0, 9000.0),
    "drainage_density": (0.0, 20.0),
    "temperature_c": (-50.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "river_stage_m": (0.0, 50.0)
}

def validate(df: pd.DataFrame) -> List[str]:
    """Validate observational DataFrame schema, hourly cadence, and sensor ranges."""
    errors = []
    
    # 1. Column Presence
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        return [f"Schema Violation: Missing required columns: {sorted(missing)}"]
        
    # 2. Timestamp Validity
    dt = pd.to_datetime(df["timestamp"], errors="coerce")
    if dt.isna().any():
        bad_count = int(dt.isna().sum())
        errors.append(f"Timestamp Error: {bad_count} unparseable timestamps found.")
        
    # 3. Duplicate Catchment/Timestamp Records
    dups = df.duplicated(["catchment_id", "timestamp"]).sum()
    if dups > 0:
        errors.append(f"Cadence Error: {dups} duplicate catchment_id & timestamp rows.")
        
    # 4. Hourly Interval Regularity per Basin
    clean_df = df.assign(_dt=dt).dropna(subset=["_dt"])
    for basin, g in clean_df.groupby("catchment_id"):
        t_sorted = g["_dt"].sort_values()
        if len(t_sorted) > 1:
            diffs = t_sorted.diff().dropna()
            irregular = diffs[diffs != pd.Timedelta(hours=1)]
            if len(irregular) > 0:
                errors.append(
                    f"Cadence Warning [{basin}]: Found {len(irregular)} non-1-hour timestamp intervals."
                )
                
    # 5. Numerical Range Sanity Checks
    for col, (low, high) in EXPECTED_RANGES.items():
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            out_of_bounds = ((vals < low) | (vals > high)).sum()
            if out_of_bounds > 0:
                errors.append(
                    f"Sensor Range Error: '{col}' has {out_of_bounds} values outside [{low}, {high}]."
                )
                
    return errors

def validate_and_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate structured validation summary for UI and API consumption."""
    problems = validate(df)
    is_valid = len([p for p in problems if not p.startswith("Cadence Warning")]) == 0
    return {
        "valid": is_valid,
        "total_rows": len(df),
        "catchments": list(df["catchment_id"].unique()) if "catchment_id" in df.columns else [],
        "issues": problems,
        "summary": "Validation PASSED" if is_valid else f"Validation FAILED ({len(problems)} issues found)"
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate observational catchment CSV.")
    parser.add_argument("csv", help="Path to raw CSV file")
    args = parser.parse_args()
    
    data = pd.read_csv(args.csv)
    rep = validate_and_report(data)
    print(f"Status   : {rep['summary']}")
    print(f"Rows     : {rep['total_rows']}")
    print(f"Basins   : {', '.join(rep['catchments'])}")
    if rep["issues"]:
        print("\nIssues:")
        for issue in rep["issues"]:
            print(f"  - {issue}")
    if not rep["valid"]:
        raise SystemExit(1)
