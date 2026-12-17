"""Train HILLGUARD-AI ensemble with chronological and spatial evaluation."""
from pathlib import Path
import json
import joblib
import pandas as pd
from .config import FEATURE_COLUMNS, CLASS_NAMES, DATA_DIR, MODELS_DIR, REPORTS_DIR
from .model import fit_ensemble, evaluate

def train_pipeline(include_xgboost: bool = False):
    data_path = DATA_DIR / "synthetic_feature_dataset.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run 'python -m src.generate_data' first.")
        
    df = pd.read_csv(data_path, parse_dates=["timestamp"]).sort_values("timestamp")
    
    # 1. Chronological Split (80% Train, 20% Test)
    cutoff = df["timestamp"].quantile(0.80)
    train = df[df["timestamp"] <= cutoff]
    test = df[df["timestamp"] > cutoff]
    
    X_train, y_train = train[FEATURE_COLUMNS], train["risk_class"].astype(int)
    X_test, y_test = test[FEATURE_COLUMNS], test["risk_class"].astype(int)
    
    print(f"Training ensemble on {len(X_train):,} samples (up to {cutoff})...")
    models = fit_ensemble(X_train, y_train, include_xgboost=include_xgboost)
    
    print(f"Evaluating ensemble on {len(X_test):,} held-out test samples...")
    metrics = evaluate(models, X_test, y_test)
    metrics["split"] = {
        "train_end": str(train["timestamp"].max()),
        "test_start": str(test["timestamp"].min()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "total_catchments": int(df["catchment_id"].nunique())
    }
    metrics["model_architectures"] = [name for name, _ in models]
    metrics["data_provenance"] = "Synthetic hydrological demonstration dataset."
    
    # 2. Spatial Basin-Held-Out Cross Validation
    catchments = df["catchment_id"].unique()
    if len(catchments) > 1:
        held_out_basin = catchments[-1]
        spatial_train = df[df["catchment_id"] != held_out_basin]
        spatial_test = df[df["catchment_id"] == held_out_basin]
        
        print(f"Running Spatial Holdout validation on basin: {held_out_basin} ({len(spatial_test):,} rows)...")
        spatial_models = fit_ensemble(
            spatial_train[FEATURE_COLUMNS],
            spatial_train["risk_class"].astype(int),
            include_xgboost=False
        )
        spatial_metrics = evaluate(
            spatial_models,
            spatial_test[FEATURE_COLUMNS],
            spatial_test["risk_class"].astype(int)
        )
        metrics["spatial_holdout"] = {
            "held_out_basin": str(held_out_basin),
            "macro_f1": spatial_metrics["macro_f1"],
            "balanced_accuracy": spatial_metrics["balanced_accuracy"],
            "severe_recall": spatial_metrics["severe_class_recall"]
        }
    
    # Ensure destination directories exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save model artifact
    bundle_path = MODELS_DIR / "hillguard_ensemble.joblib"
    joblib.dump(
        {
            "models": models,
            "features": FEATURE_COLUMNS,
            "classes": CLASS_NAMES,
            "version": "2.1.0"
        },
        bundle_path
    )
    print(f"Saved model bundle to {bundle_path}")
    
    # Save evaluation report
    eval_path = REPORTS_DIR / "evaluation.json"
    eval_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved evaluation metrics to {eval_path}")
    
    # Save confusion matrix CSV
    cm_path = REPORTS_DIR / "confusion_matrix.csv"
    pd.DataFrame(metrics["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(cm_path)
    print(f"Saved confusion matrix to {cm_path}")
    
    print("\n--- Model Training Summary ---")
    print(f"Overall Accuracy     : {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy    : {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1 Score       : {metrics['macro_f1']:.4f}")
    print(f"Mean Ensemble Entropy: {metrics['mean_entropy']:.4f}")
    if "spatial_holdout" in metrics:
        print(f"Spatial Generalization F1 ({metrics['spatial_holdout']['held_out_basin']}): {metrics['spatial_holdout']['macro_f1']:.4f}")
        
    return metrics

if __name__ == "__main__":
    train_pipeline()
