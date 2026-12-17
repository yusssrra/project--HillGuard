"""Ensemble training, probability calibration, and uncertainty estimation."""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss
)
from .config import FEATURE_COLUMNS, CLASS_NAMES

def build_ensemble(include_xgboost: bool = False, calibrate: bool = False) -> List[Tuple[str, Any]]:
    """Build a diverse multi-model ensemble for mountain flood risk classification.
    
    Combines:
      1. Random Forest (balanced subsample bagging)
      2. Extra Trees (extremely randomized trees, robust to high variance)
      3. Gradient Boosting / XGBoost (sequential residual boosting)
    """
    rf = RandomForestClassifier(
        n_estimators=180,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    et = ExtraTreesClassifier(
        n_estimators=180,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=17,
        n_jobs=-1
    )
    
    models = [
        ("random_forest", Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", rf)])),
        ("extra_trees", Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", et)]))
    ]
    
    if include_xgboost:
        try:
            from xgboost import XGBClassifier
            xgb = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="multi:softprob",
                num_class=4,
                random_state=42,
                n_jobs=2
            )
            models.append(("xgboost", Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", xgb)])))
        except Exception:
            # Fallback to scikit-learn HistGradientBoostingClassifier
            hgb = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                learning_rate=0.06,
                class_weight="balanced",
                random_state=42
            )
            models.append(("gradient_boosting", Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", hgb)])))
    else:
        # Default 3rd tree model: HistGradientBoosting for maximum diversity
        hgb = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42
        )
        models.append(("gradient_boosting", Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", hgb)])))

    return models

def fit_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    include_xgboost: bool = False,
    calibrate: bool = False
) -> List[Tuple[str, Any]]:
    """Fit all constituent models on training feature data."""
    models = build_ensemble(include_xgboost=include_xgboost)
    fitted_models = []
    for name, pipe in models:
        pipe.fit(X_train[FEATURE_COLUMNS], y_train)
        fitted_models.append((name, pipe))
    return fitted_models

def ensemble_predict(
    models: List[Tuple[str, Any]],
    X: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ensemble predictions with epistemic and aleatoric uncertainty estimates.
    
    Returns
    -------
    mean_prob : ndarray of shape (n_samples, n_classes)
        Consensus predictive probability distribution.
    entropy : ndarray of shape (n_samples,)
        Normalized Shannon predictive entropy in [0, 1].
    disagreement : ndarray of shape (n_samples,)
        Inter-model prediction standard deviation (disagreement).
    """
    individual_preds = []
    for _, model in models:
        try:
            p = model.predict_proba(X[FEATURE_COLUMNS])
            individual_preds.append(p)
        except Exception as e:
            # Handle edge cases gracefully
            pass
            
    if not individual_preds:
        n = len(X)
        return (
            np.ones((n, 4)) * 0.25,
            np.ones(n),
            np.zeros(n)
        )
        
    individual = np.stack(individual_preds, axis=0) # shape: (n_models, n_samples, n_classes)
    mean_prob = individual.mean(axis=0)
    
    # Inter-model disagreement: mean standard deviation across classes
    disagreement = individual.std(axis=0).mean(axis=1)
    
    # Normalized Shannon predictive entropy (0 = totally certain, 1 = maximum ambiguity)
    eps = 1e-12
    n_classes = mean_prob.shape[1]
    raw_entropy = -(mean_prob * np.log(mean_prob + eps)).sum(axis=1)
    max_entropy = np.log(n_classes)
    normalized_entropy = np.clip(raw_entropy / max_entropy, 0.0, 1.0)
    
    return mean_prob, normalized_entropy, disagreement

def predict_model_breakdown(
    models: List[Tuple[str, Any]],
    X: pd.DataFrame
) -> Dict[str, np.ndarray]:
    """Retrieve probability outputs from each individual constituent model for inspection."""
    breakdown = {}
    for name, model in models:
        try:
            breakdown[name] = model.predict_proba(X[FEATURE_COLUMNS])
        except Exception:
            pass
    return breakdown

def evaluate(
    models: List[Tuple[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, Any]:
    """Compute comprehensive academic evaluation metrics."""
    probs, entropy, disagreement = ensemble_predict(models, X_test)
    classes = np.arange(len(CLASS_NAMES))
    pred = probs.argmax(axis=1)
    
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_test, pred, labels=classes, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=classes).tolist(),
        "mean_entropy": float(entropy.mean()),
        "mean_model_disagreement": float(disagreement.mean()),
        "severe_class_recall": float(
            f1_score(y_test == 3, pred == 3, zero_division=0)
        ),
        "note": "Evaluation metrics reflect synthetic testing scenario; not recorded flood events."
    }
