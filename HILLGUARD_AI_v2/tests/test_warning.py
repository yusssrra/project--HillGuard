"""Unit tests for the uncertainty-guided warning and abstention policy."""
import numpy as np
import pytest
from src.warning import warning_decision, generate_emergency_bulletin

def test_confident_severe_decision():
    """Confident severe probabilities with low uncertainty should trigger SEVERE alert."""
    probs = [0.02, 0.05, 0.15, 0.78] # Argmax is Severe (idx 3)
    entropy = 0.40 # Well below default limit 0.72
    disagreement = 0.05 # Well below limit 0.16
    
    dec = warning_decision(probs, entropy, disagreement)
    assert dec["risk"] == "Severe"
    assert dec["status"] == "SEVERE FLASH-FLOOD RISK"
    assert dec["abstain"] is False
    assert dec["confidence"] == 0.78
    assert dec["severity_level"] == 3

def test_entropy_triggered_abstention():
    """When predictive entropy exceeds threshold, system must abstain."""
    probs = [0.26, 0.24, 0.26, 0.24] # High ambiguity
    entropy = 0.98 # Above limit 0.72
    disagreement = 0.02
    
    dec = warning_decision(probs, entropy, disagreement, entropy_limit=0.72)
    assert dec["abstain"] is True
    assert dec["status"] == "UNCERTAIN — VERIFY"
    assert "Entropy" in dec["message"]
    assert dec["severity_level"] == -1

def test_disagreement_triggered_abstention():
    """When inter-model disagreement exceeds limit, system must abstain."""
    probs = [0.10, 0.10, 0.20, 0.60]
    entropy = 0.50 # Low entropy
    disagreement = 0.28 # High model disagreement (> 0.16)
    
    dec = warning_decision(probs, entropy, disagreement, disagreement_limit=0.16)
    assert dec["abstain"] is True
    assert dec["status"] == "UNCERTAIN — VERIFY"
    assert "Disagreement" in dec["message"]

def test_emergency_bulletin_generation():
    """Verify formatting of the civil emergency bulletin."""
    dec = {
        "risk": "High",
        "status": "HIGH FLASH-FLOOD WARNING",
        "message": "Immediate runoff expected.",
        "confidence": 0.85,
        "abstain": False,
        "entropy": 0.45,
        "disagreement": 0.08,
        "action_directive": "Alert district authorities."
    }
    metrics = {
        "rain_1h": 42.5,
        "rain_6h": 85.0,
        "rain_burst_ratio": 4.5,
        "soil_moisture": 0.85,
        "river_stage_m": 4.1,
        "terrain_runoff_factor": 0.75
    }
    bulletin = generate_emergency_bulletin(dec, "BASIN_01", metrics)
    assert "HILLGUARD-AI EARLY WARNING DISPATCH BULLETIN" in bulletin
    assert "HIGH FLASH-FLOOD WARNING" in bulletin
    assert "Alaknanda - Chamoli Basin" in bulletin
    assert "42.5 mm/h" in bulletin
