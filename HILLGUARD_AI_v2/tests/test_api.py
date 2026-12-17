"""Unit tests for the FastAPI REST API."""
import pytest
from starlette.testclient import TestClient
from api import app

client = TestClient(app)

def test_api_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "HILLGUARD-AI Early Warning API"
    assert data["status"] == "online"

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "classes" in data
    assert len(data["classes"]) == 4

def test_api_basins():
    response = client.get("/basins")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] >= 4
    assert "BASIN_01" in data["catchments"]

def test_api_simulate():
    payload = {
        "catchment_id": "BASIN_01",
        "rain_now": 65.0,
        "previous": 20.0,
        "soil_moisture": 0.88,
        "river_stage_m": 4.5
    }
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "risk" in data
    assert "confidence" in data
    assert "status" in data
    assert "xai_explanation" in data
