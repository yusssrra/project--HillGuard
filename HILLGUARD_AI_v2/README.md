# ⛰️ HILLGUARD-AI v2 — Terrain-Aware Mountain Flash-Flood Early Warning System

> **Research Prototype**  
> *Terrain-Aware Flash-Flood Risk Classification with Hydrological Memory, Multi-Model Consensus, and Predictive Uncertainty-Guided Warnings.*

---

## 📌 Executive Summary

Mountain flash floods are characterized by sudden onset, violent hydrograph spikes, and localized convective storm cells. Traditional monitoring relies predominantly on threshold-based rainfall accumulations, neglecting crucial basin memory (prior saturation) and topographic acceleration. 

**HILLGUARD-AI v2** bridges this gap through a multi-source, uncertainty-guided framework that integrates:
1. **Rainfall Burst Dynamics:** Ratio of short-term convective bursts to trailing historical baselines and hourly rainfall acceleration.
2. **Antecedent Hydrological Memory:** Exponentially decaying Antecedent Precipitation Index ($\text{API}$) capturing multi-day catchment retention.
3. **Terrain Susceptibility Conditioning:** Non-linear interactions combining slope, drainage density, and soil saturation with multi-hour rainfall totals.
4. **Epistemic & Aleatoric Uncertainty Quantification:** Normalized Shannon predictive entropy and inter-model consensus variance.
5. **Abstention Policy:** Withholds automated public alerts when uncertainty exceeds safety thresholds, triggering mandatory human-in-the-loop expert review.
6. **Transparent Explainable AI (XAI):** Local feature attribution decomposing risk drivers (e.g., $+35\%$ risk from burst ratio vs. $-12\%$ from high elevation).
7. **Interactive GIS Dashboard & REST API:** Real-time geospatial basin tracking, storm simulation, civil defense bulletin generation, and FastAPI endpoints.

---

## 🏛️ System Architecture

```
                    [ SENSOR & OBSERVATIONAL DATA ]
              Precipitation (GPM/IMD) | Soil Moisture (SMAP) 
              DEM Topography (SRTM)   | River Stage Gauges
                                   │
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │      Causal Hydrological Feature Engineering     │
          │  • Multi-temporal sums (1h, 3h, 6h, 24h)         │
          │  • Rainfall Burst Ratio & Hourly Acceleration    │
          │  • Antecedent Precipitation Index (API decay)     │
          │  • Terrain Runoff Susceptibility & Wet-Slope     │
          └────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │     Heterogeneous Multi-Model Ensemble           │
          │  • Random Forest (Balanced Subsample)            │
          │  • Extra Trees (Variance Reduction)              │
          │  • Gradient Boosting / XGBoost (Residual Boost)  │
          └────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │       Uncertainty Quantification Engine          │
          │  • Normalized Shannon Predictive Entropy         │
          │  • Inter-Model Disagreement (Variance)           │
          └────────────────────────┬─────────────────────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   ▼                               ▼
       [ High Uncertainty / Conflict ]   [ Model Consensus ]
                   │                               │
                   ▼                               ▼
         ┌───────────────────┐           ┌───────────────────┐
         │ UNCERTAIN-VERIFY  │           │   Actionable      │
         │ Human In The Loop │           │  Warning Class    │
         │ Ground Dispatch   │           │ Low/Watch/High/Sev│
         └───────────────────┘           └─────────┬─────────┘
                                                   │
                                   ┌───────────────┴───────────────┐
                                   ▼                               ▼
                      ┌────────────────────────┐      ┌────────────────────────┐
                      │ Streamlit GIS Monitor  │      │   FastAPI REST API     │
                      │ • PyDeck/Plotly Map    │      │ • /predict, /simulate  │
                      │ • Storm Playback       │      │ • /bulletin, /basins   │
                      │ • XAI Waterfall Chart  │      │ • Civil Defense Alert  │
                      └────────────────────────┘      └────────────────────────┘
```

---

## 🗂️ Project Structure

```
HILLGUARD_AI_v2/
├── app.py                     # Streamlit Interactive Web Application (7 Tabs)
├── api.py                     # Production FastAPI REST Service
├── requirements.txt           # Python dependency specifications
├── Dockerfile                 # Production multi-stage Docker build
├── docker-compose.yml         # Multi-container orchestration (UI + API)
├── README.md                  # Comprehensive technical documentation
├── data/                      # Observational and feature datasets
│   ├── synthetic_hourly_data.csv
│   └── synthetic_feature_dataset.csv
├── models/                    # Serialized model bundles
│   └── hillguard_ensemble.joblib
├── reports/                   # Academic benchmarks and ablation logs
│   ├── ablation_results.csv
│   ├── spatial_ablation_results.csv
│   ├── confusion_matrix.csv
│   └── evaluation.json
├── src/                       # Core Python library
│   ├── __init__.py
│   ├── config.py              # Catchment GIS metadata, columns, and thresholds
│   ├── features.py            # Causal hydrological feature engineering
│   ├── model.py               # Ensemble training, calibration, and uncertainty
│   ├── warning.py             # Abstention policy and Emergency Bulletin generator
│   ├── xai.py                 # Local feature attribution (Explainable AI)
│   ├── predict.py             # Single, streaming, and batch inference engine
│   ├── generate_data.py       # Realistic mountainous hydro-meteorological generator
│   ├── validate_data.py       # CSV schema, cadence, and boundary verification
│   ├── experiments.py         # Chronological and spatial ablation experiments
│   └── cli.py                 # Command-line interface for batch tasks
└── tests/                     # Pytest automated test suite
    ├── test_features.py       # Causal ordering and rolling feature tests
    ├── test_warning.py        # Warning decision and abstention policy tests
    ├── test_model.py          # Entropy, disagreement, and ensemble tests
    └── test_api.py            # REST API endpoint verification
```

---

## 🚀 Quickstart Guide

### 1. Installation
Clone the repository and install required packages:
```bash
pip install -r requirements.txt
```

### 2. Generate Data & Train Ensemble
```bash
# 1. Generate 1,500 hours of multi-basin mountain observations
python -m src.generate_data

# 2. Train the Random Forest + Extra Trees + Gradient Boosting ensemble
python -m src.train

# 3. Execute chronological & spatial feature ablation benchmarks
python -m src.experiments

# 4. Run automated unit test suite
pytest tests/
```

### 3. Launch Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 4. Launch Production REST API
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation is available at `http://localhost:8000/docs`.

---

## 💻 Command-Line Interface (CLI)

The included CLI (`src/cli.py`) enables automated headless batch execution:

```bash
# 1. Batch prediction from CSV with XAI explanations
python -m src.cli predict --csv data/synthetic_hourly_data.csv --output reports/batch_output.csv

# 2. Generate a formatted Civil Defense Warning Bulletin
python -m src.cli bulletin --catchment BASIN_01 --rain-now 55.0 --soil 0.85

# 3. Validate raw sensor CSV before feature ingestion
python -m src.cli validate data/synthetic_hourly_data.csv
```

---

## 🌐 Production REST API Specification

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model status, loaded ensemble members, and feature manifest |
| `GET` | `/basins` | GIS coordinates and geomorphology of monitored catchments |
| `POST` | `/predict` | Real-time prediction with uncertainty and XAI feature drivers |
| `POST` | `/simulate` | 24-hour storm hydrograph simulation and risk evaluation |
| `POST` | `/predict-batch` | Bulk observational time-series batch inference |
| `POST` | `/bulletin` | Standardized Civil Defense Emergency Bulletin dispatch |

### Example Request (`POST /simulate`):
```json
{
  "catchment_id": "BASIN_01",
  "rain_now": 65.0,
  "previous": 18.0,
  "soil_moisture": 0.85,
  "river_stage_m": 4.2
}
```

---

## 🔬 Hydrological Formulations

### 1. Rainfall Burst Ratio
Measures instantaneous convective rainfall intensity relative to the trailing 6-hour moving baseline:
$$\text{Burst Ratio}_t = \frac{R_t}{\overline{R}_{t-6:t-1} + 0.5}$$

### 2. Antecedent Precipitation Index ($\text{API}$)
Models soil memory and retention through an exponential decay factor ($k = 0.85$ per hour):
$$\text{API}_t = k \cdot \text{API}_{t-1} + R_t$$

### 3. Dimensionless Terrain Susceptibility Proxy
$$\text{Runoff Factor} = 0.45 \cdot \left(\frac{\theta}{60}\right) + 0.30 \cdot \left(\frac{D_d}{6}\right) + 0.25 \cdot S_m$$
where $\theta$ is slope in degrees, $D_d$ is drainage density in $\text{km/km}^2$, and $S_m$ is soil moisture ratio in $[0, 1]$.

### 4. Normalized Predictive Uncertainty (Shannon Entropy)
$$H(p) = -\frac{\sum_{c=1}^C p_c \ln(p_c + \epsilon)}{\ln(C)}$$
where $C=4$ classes and $\epsilon = 10^{-12}$.

---

## 🐳 Docker Deployment

Run the complete platform (Streamlit UI on port `8501`, FastAPI on port `8000`) in one command:
```bash
docker-compose up --build
```

---

## ⚠️ Research Disclaimer
HILLGUARD-AI v2 is an academic prototype designed to demonstrate multi-source feature engineering and uncertainty-aware warning policies. The bundled training target is an illustrative synthetic risk index. For operational deployment, observed gauge records, calibrated physical hydrological models, official meteorological radar feeds, and statutory civil authority oversight are strictly required.
