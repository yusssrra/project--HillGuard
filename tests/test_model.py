"""Unit tests for ensemble training and uncertainty calculation."""
import numpy as np
import pandas as pd
import pytest
from src.model import build_ensemble, ensemble_predict
from src.config import FEATURE_COLUMNS, CLASS_NAMES

def test_ensemble_architecture():
    """Ensemble must contain at least 2 distinct model families."""
    models = build_ensemble(include_xgboost=False)
    assert len(models) >= 2
    names = [name for name, _ in models]
    assert "random_forest" in names
    assert "extra_trees" in names

def test_entropy_and_disagreement_calculation():
    """Predictive entropy must correctly range between 0 and 1."""
    class DummyModel:
        def __init__(self, prob_matrix):
            self.prob_matrix = prob_matrix
        def predict_proba(self, X):
            return self.prob_matrix

    # Case 1: Pure certainty (prob = 1.0 for class 0)
    certain_probs = np.array([[1.0, 0.0, 0.0, 0.0]])
    dummy_models = [("m1", DummyModel(certain_probs)), ("m2", DummyModel(certain_probs))]
    
    dummy_X = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    mean_prob, entropy, disagreement = ensemble_predict(dummy_models, dummy_X)
    
    assert np.isclose(entropy[0], 0.0, atol=1e-3)
    assert np.isclose(disagreement[0], 0.0, atol=1e-3)
    assert np.isclose(mean_prob[0, 0], 1.0)

    # Case 2: Maximum uncertainty (equal probabilities across 4 classes)
    uniform_probs = np.array([[0.25, 0.25, 0.25, 0.25]])
    dummy_models_uniform = [("m1", DummyModel(uniform_probs)), ("m2", DummyModel(uniform_probs))]
    _, max_entropy, _ = ensemble_predict(dummy_models_uniform, dummy_X)
    assert np.isclose(max_entropy[0], 1.0, atol=1e-3)

    # Case 3: Complete disagreement between models
    m1_probs = np.array([[1.0, 0.0, 0.0, 0.0]])
    m2_probs = np.array([[0.0, 0.0, 0.0, 1.0]])
    opposing_models = [("m1", DummyModel(m1_probs)), ("m2", DummyModel(m2_probs))]
    _, _, high_disagreement = ensemble_predict(opposing_models, dummy_X)
    assert high_disagreement[0] >= 0.20
