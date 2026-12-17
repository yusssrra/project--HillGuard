"""Command-Line Interface (CLI) for HILLGUARD-AI v2."""
import argparse
import sys
import json
from pathlib import Path
import pandas as pd

from .config import ROOT_DIR, DATA_DIR, REPORTS_DIR, KNOWN_CATCHMENTS
from .features import build_single_scenario_features
from .predict import predict_from_raw
from .warning import generate_emergency_bulletin
from .validate_data import validate_and_report
from .train import train_pipeline
from .experiments import main as run_experiments

def cmd_predict(args):
    print(f"Loading observations from: {args.csv}")
    df = pd.read_csv(args.csv)
    results = predict_from_raw(
        df,
        include_xai=not args.no_xai,
        latest_only=not args.all_timestamps,
        entropy_limit=args.entropy_limit,
        disagreement_limit=args.disagreement_limit
    )
    
    print(f"\nGenerated predictions for {len(results)} records:")
    summary_rows = []
    for r in results:
        summary_rows.append({
            "Catchment": r["catchment_id"],
            "Timestamp": r["timestamp"],
            "Risk": r["risk"],
            "Status": r["status"],
            "Score": f"{r['confidence']*100:.1f}%",
            "Entropy": r["entropy"],
            "Abstain": "YES" if r["abstain"] else "No"
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))
    
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if str(out_path).endswith(".json"):
            out_path.write_text(json.dumps(results, indent=2))
        else:
            pd.DataFrame(summary_rows).to_csv(out_path, index=False)
        print(f"\nSaved prediction output to: {out_path}")

def cmd_bulletin(args):
    cid = args.catchment
    meta = KNOWN_CATCHMENTS.get(cid, {})
    scenario = {
        "catchment_id": cid,
        "rain_now": args.rain_now,
        "previous": args.rain_prior,
        "soil": args.soil,
        "river": args.river,
        "slope": meta.get("slope_deg", 35.0),
        "elevation": meta.get("elevation_m", 2000.0),
        "drainage": meta.get("drainage_density", 3.5),
        "temp": 16.0,
        "humidity": 85.0
    }
    feat_df = build_single_scenario_features(scenario)
    preds = predict_from_raw(feat_df, include_xai=True, latest_only=True)
    p = preds[0]
    
    decision = {
        "risk": p["risk"],
        "status": p["status"],
        "message": p["message"],
        "confidence": p["confidence"],
        "abstain": p["abstain"],
        "entropy": p["entropy"],
        "disagreement": p["disagreement"],
        "action_directive": p["action_directive"]
    }
    
    text = generate_emergency_bulletin(
        decision=decision,
        catchment_id=cid,
        latest_metrics=p["hydrological_snapshot"]
    )
    print(text)
    if args.output:
        Path(args.output).write_text(text)
        print(f"\nSaved bulletin to: {args.output}")

def cmd_validate(args):
    df = pd.read_csv(args.csv)
    rep = validate_and_report(df)
    print(f"Status   : {rep['summary']}")
    print(f"Total Rows: {rep['total_rows']}")
    print(f"Basins   : {', '.join(rep['catchments'])}")
    if rep["issues"]:
        print("\nIdentified Issues:")
        for issue in rep["issues"]:
            print(f"  * {issue}")
    sys.exit(0 if rep["valid"] else 1)

def main():
    parser = argparse.ArgumentParser(
        prog="hillguard",
        description="HILLGUARD-AI v2: Terrain-Aware Flash-Flood Early Warning System"
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    
    # Predict
    p_pred = sub.add_parser("predict", help="Generate predictions from CSV")
    p_pred.add_argument("--csv", required=True, help="Input CSV path")
    p_pred.add_argument("--output", "-o", default=None, help="Output file path (CSV or JSON)")
    p_pred.add_argument("--all-timestamps", action="store_true", help="Predict all hourly timestamps")
    p_pred.add_argument("--no-xai", action="store_true", help="Skip XAI explanation generation")
    p_pred.add_argument("--entropy-limit", type=float, default=0.72, help="Entropy threshold")
    p_pred.add_argument("--disagreement-limit", type=float, default=0.16, help="Disagreement threshold")
    p_pred.set_defaults(func=cmd_predict)
    
    # Train
    p_train = sub.add_parser("train", help="Train the ensemble model")
    p_train.add_argument("--xgboost", action="store_true", help="Include XGBoost in ensemble")
    p_train.set_defaults(func=lambda args: train_pipeline(include_xgboost=args.xgboost))
    
    # Experiments
    p_exp = sub.add_parser("experiments", help="Run chronological and spatial ablation benchmarks")
    p_exp.set_defaults(func=lambda args: run_experiments())
    
    # Validate
    p_val = sub.add_parser("validate", help="Validate observational dataset CSV")
    p_val.add_argument("csv", help="Input CSV path")
    p_val.set_defaults(func=cmd_validate)
    
    # Bulletin
    p_bul = sub.add_parser("bulletin", help="Generate Emergency Warning Bulletin")
    p_bul.add_argument("--catchment", default="BASIN_01", choices=list(KNOWN_CATCHMENTS.keys()), help="Target basin")
    p_bul.add_argument("--rain-now", type=float, default=45.0, help="Latest hourly rainfall mm/h")
    p_bul.add_argument("--rain-prior", type=float, default=15.0, help="Prior 6h mean rainfall mm/h")
    p_bul.add_argument("--soil", type=float, default=0.82, help="Soil moisture (0-1)")
    p_bul.add_argument("--river", type=float, default=3.9, help="River stage (m)")
    p_bul.add_argument("--output", "-o", default=None, help="Output file path")
    p_bul.set_defaults(func=cmd_bulletin)
    
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
