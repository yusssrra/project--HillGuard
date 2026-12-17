"""HILLGUARD-AI v2: Terrain-Aware Mountain Flash-Flood Early Warning System.

A modern hydrological monitoring and research prototype featuring:
- Interactive GIS Catchment Command Map across Himalayan & Western Ghats basins.
- Dynamic 24-hour storm simulation and hydrological memory playback.
- Transparent local Explainable AI (XAI) risk attribution.
- Dual uncertainty quantification (predictive entropy & ensemble disagreement).
- Safety-first abstention policy flagging uncertain conditions for human review.
- Standardized Civil Defense Emergency Dispatch Bulletin generator.
- Batch CSV sensor validation, sample quick-demo, and academic benchmarks.
"""
from pathlib import Path
import html
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import (
    FEATURE_COLUMNS,
    CLASS_NAMES,
    CLASS_COLORS,
    KNOWN_CATCHMENTS,
    WARNING_PRESETS,
    CLASS_SEVERITY_LEVELS,
)
from src.features import build_features, build_single_scenario_features
from src.model import ensemble_predict, predict_model_breakdown
from src.warning import warning_decision, generate_emergency_bulletin
from src.xai import explain_prediction
from src.validate_data import validate_and_report


# ----------------- Page Configuration -----------------
st.set_page_config(
    page_title="HILLGUARD-AI v2 | Mountain Flash-Flood Command",
    page_icon="⛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(markup: str) -> None:
    """Render raw HTML safely without CommonMark ever misparsing it as Markdown."""
    if hasattr(st, "html"):
        st.html(markup)
    else:
        compact = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
        st.markdown(compact, unsafe_allow_html=True)


# ----------------- Global Design System & Custom CSS -----------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: #F1F5F9;
        color: #0F172A;
    }

    .block-container {
        padding-top: 3.3rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-right: 1px solid #E2E8F0;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, #0B192C 0%, #13315C 60%, #1D4E89 100%);
        color: #FFFFFF;
        padding: 18px 16px;
        border-radius: 14px;
        margin-bottom: 12px;
        box-shadow: 0 10px 24px -8px rgba(11, 25, 44, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .sidebar-brand-eyebrow {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #7DD3FC;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .sidebar-brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-top: 4px;
        line-height: 1.35;
    }

    .sidebar-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #64748B;
        margin: 12px 0 4px 0;
    }

    .preset-desc-box {
        background: #EFF6FF;
        border-left: 3px solid #2563EB;
        border-radius: 0 8px 8px 0;
        padding: 9px 11px;
        font-size: 0.80rem;
        color: #1E3A8A;
        line-height: 1.4;
        margin: 4px 0 10px 0;
    }

    .policy-pill-row {
        display: flex;
        gap: 8px;
        margin-top: 2px;
        margin-bottom: 8px;
    }
    .policy-pill {
        flex: 1;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 6px 8px;
        text-align: center;
    }
    .policy-pill-label {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        font-weight: 600;
        white-space: nowrap;
    }
    .policy-pill-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Top Hero Command Banner */
    .hero-banner {
        background: linear-gradient(125deg, #091526 0%, #112A4E 55%, #1A4473 100%);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 12px;
        color: #F8FAFC;
        box-shadow: 0 14px 32px -12px rgba(15, 23, 42, 0.35);
        border: 1px solid rgba(148, 163, 184, 0.18);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
    }
    .hero-left {
        flex: 1 1 380px;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: #7DD3FC;
        margin-bottom: 5px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #CBD5E1;
        margin: 5px 0 0 0;
        line-height: 1.4;
    }
    .hero-right {
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: 8px;
    }
    .hero-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        padding: 8px 15px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        color: #FFFFFF;
        letter-spacing: 0.02em;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.22);
        white-space: nowrap;
    }
    .pulse-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #FFFFFF;
        box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.28);
        display: inline-block;
    }
    .hero-meta-strip {
        font-size: 0.76rem;
        color: #CBD5E1;
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        justify-content: flex-end;
    }
    .hero-meta-chip {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 3px 10px;
        border-radius: 999px;
        color: #E2E8F0;
        font-weight: 500;
        white-space: nowrap;
    }

    /* Compact Research Disclaimer Bar */
    .prototype-notice {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 8px 14px;
        font-size: 0.80rem;
        color: #92400E;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .prototype-tag {
        background: #F59E0B;
        color: #FFFFFF;
        font-size: 0.66rem;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        white-space: nowrap;
    }

    /* Modern Pill Tabs — compact so all 7 fit cleanly */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: #FFFFFF;
        padding: 5px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 12px;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        height: 35px;
        border-radius: 8px;
        padding: 0 9px;
        font-weight: 600;
        font-size: 0.78rem;
        color: #475569;
        border: none;
        background: transparent;
        transition: all 0.18s ease;
        white-space: nowrap;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #F1F5F9;
        color: #0F172A;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px -2px rgba(30, 58, 138, 0.35);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Custom Elevated KPI Cards — zero mid-word or mid-number wrapping */
    .kpi-grid {
        display: grid;
        gap: 11px;
        margin-bottom: 14px;
    }
    .kpi-grid-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    .kpi-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .kpi-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi-grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }

    @media (max-width: 1120px) {
        .kpi-grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 680px) {
        .kpi-grid-5, .kpi-grid-4, .kpi-grid-3, .kpi-grid-2 { grid-template-columns: 1fr; }
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 12px;
        padding: 13px 14px;
        box-shadow: 0 4px 14px -4px rgba(15, 23, 42, 0.06);
        min-width: 0;
    }
    .kpi-label {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 5px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.18;
        white-space: nowrap;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #475569;
        margin-top: 4px;
        font-weight: 500;
        line-height: 1.3;
    }

    /* Section Cards & Containers */
    .surface-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 16px -6px rgba(15, 23, 42, 0.07);
        margin-bottom: 12px;
    }
    .section-heading {
        font-size: 1.16rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 2px 0;
        letter-spacing: -0.015em;
    }
    .section-caption {
        font-size: 0.84rem;
        color: #64748B;
        margin: 0 0 12px 0;
    }

    /* Risk Assessment Alert Banner */
    .risk-alert-card {
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
        color: #FFFFFF;
        box-shadow: 0 12px 26px -10px rgba(15, 23, 42, 0.35);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
    }
    .risk-alert-kicker {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        opacity: 0.9;
        margin-bottom: 4px;
    }
    .risk-alert-title {
        font-size: 1.38rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
        letter-spacing: -0.015em;
    }
    .risk-alert-msg {
        font-size: 0.92rem;
        margin: 5px 0 0 0;
        color: rgba(255, 255, 255, 0.95);
        max-width: 740px;
        line-height: 1.45;
    }
    .risk-alert-action {
        background: rgba(15, 23, 42, 0.24);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 0.82rem;
        line-height: 1.4;
        max-width: 340px;
    }

    /* Progress Bars */
    .gauge-track {
        width: 100%;
        height: 6px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 7px;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* XAI Driver Cards */
    .xai-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.06);
    }
    .xai-panel-title {
        font-size: 0.96rem;
        font-weight: 700;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .xai-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        padding: 9px 11px;
        border-radius: 9px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        margin-bottom: 8px;
    }
    .xai-row:last-child {
        margin-bottom: 0;
    }
    .xai-name {
        font-size: 0.85rem;
        font-weight: 600;
        color: #0F172A;
    }
    .xai-vals {
        font-size: 0.74rem;
        color: #64748B;
        font-family: 'JetBrains Mono', monospace;
        margin-top: 2px;
    }
    .xai-badge-pos {
        background: #FEE2E2;
        color: #B91C1C;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 9px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .xai-badge-neg {
        background: #D1FAE5;
        color: #047857;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 9px;
        border-radius: 999px;
        white-space: nowrap;
    }

    /* Comparison Cards */
    .comp-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 6px 18px -8px rgba(15, 23, 42, 0.08);
        margin-top: 6px;
    }
    .comp-card-header {
        padding: 12px 16px;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.92rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
    }
    .comp-card-body {
        padding: 14px 16px;
    }
    .comp-mini-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 8px;
        margin-bottom: 10px;
    }
    .comp-mini-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 10px;
        padding: 9px 10px;
        text-align: center;
        min-width: 0;
    }
    .comp-mini-label {
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        white-space: nowrap;
    }
    .comp-mini-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.05rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 3px;
        white-space: nowrap;
    }
    .comp-pill-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }
    .comp-pill {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Civil Defense Dispatch Terminal */
    .bulletin-shell {
        background: #0B1220;
        border: 1px solid #1E293B;
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 14px 32px -12px rgba(15, 23, 42, 0.45);
        margin-bottom: 12px;
    }
    .bulletin-topbar {
        background: #111C30;
        border-bottom: 1px solid #1E293B;
        padding: 10px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .bulletin-topbar-left {
        display: flex;
        align-items: center;
        gap: 9px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #E2E8F0;
        letter-spacing: 0.04em;
    }
    .bulletin-topbar-right {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #94A3B8;
    }
    .bulletin-pre {
        margin: 0;
        padding: 16px 18px;
        background: #0B1220 !important;
        color: #E2E8F0 !important;
        font-family: 'JetBrains Mono', 'Consolas', monospace !important;
        font-size: 0.76rem !important;
        line-height: 1.55 !important;
        white-space: pre !important;
        overflow-x: auto;
        border: none !important;
    }

    /* Schema pills in CSV tab */
    .schema-chip {
        display: inline-block;
        background: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        padding: 3px 8px;
        border-radius: 6px;
        margin: 2px 4px 2px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------- Helper Renderers & Plotly Theme -----------------
PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.94)",
    font=dict(family="Inter, sans-serif", color="#1E293B", size=12),
    title_font=dict(size=14, color="#0F172A"),
    hoverlabel=dict(bgcolor="#0F172A", font_color="#F8FAFC", font_family="Inter, sans-serif"),
)


def render_kpi_cards(cards, cols=4):
    """Render responsive custom HTML KPI cards that never truncate units."""
    items_html = []
    for c in cards:
        accent = c.get("accent", "#2563EB")
        sub_html = f'<div class="kpi-sub">{html.escape(str(c["sub"]))}</div>' if c.get("sub") else ""
        bar_html = ""
        if "bar_pct" in c:
            pct = max(0.0, min(100.0, float(c["bar_pct"])))
            bar_color = c.get("bar_color", accent)
            bar_html = (
                f'<div class="gauge-track">'
                f'<div class="gauge-fill" style="width:{pct:.1f}%; background:{bar_color};"></div>'
                f"</div>"
            )
        items_html.append(
            f'<div class="kpi-card" style="border-top-color:{accent};">'
            f'<div class="kpi-label">{html.escape(str(c["label"]))}</div>'
            f'<div class="kpi-value">{html.escape(str(c["value"]))}</div>'
            f"{sub_html}{bar_html}"
            f"</div>"
        )
    render_html(f'<div class="kpi-grid kpi-grid-{cols}">{"".join(items_html)}</div>')


def risk_gradient(color_hex: str) -> str:
    """Return a rich gradient for a given risk accent color."""
    gradients = {
        "#DC2626": "linear-gradient(135deg, #991B1B 0%, #DC2626 60%, #EF4444 100%)",
        "#F97316": "linear-gradient(135deg, #C2410C 0%, #EA580C 60%, #F97316 100%)",
        "#F59E0B": "linear-gradient(135deg, #B45309 0%, #D97706 60%, #F59E0B 100%)",
        "#10B981": "linear-gradient(135deg, #047857 0%, #059669 60%, #10B981 100%)",
        "#8B5CF6": "linear-gradient(135deg, #5B21B6 0%, #7C3AED 60%, #8B5CF6 100%)",
    }
    return gradients.get(color_hex, f"linear-gradient(135deg, {color_hex} 0%, {color_hex} 100%)")


# Deterministic realistic baseline conditions for non-selected basins on GIS map
BASIN_BACKGROUND_CONDITIONS = {
    "BASIN_01": {"rain_now": 28.0, "previous": 9.0, "soil": 0.71, "river": 2.9},
    "BASIN_02": {"rain_now": 16.0, "previous": 5.5, "soil": 0.58, "river": 2.1},
    "BASIN_03": {"rain_now": 22.0, "previous": 8.0, "soil": 0.66, "river": 2.3},
    "BASIN_04": {"rain_now": 34.0, "previous": 12.0, "soil": 0.76, "river": 3.4},
    "BASIN_05": {"rain_now": 10.5, "previous": 3.5, "soil": 0.48, "river": 1.6},
    "BASIN_06": {"rain_now": 24.5, "previous": 7.5, "soil": 0.68, "river": 2.6},
}


# ----------------- Model Caching -----------------
@st.cache_resource(show_spinner="Loading HILLGUARD-AI v2 ensemble models...")
def load_cached_models():
    model_path = ROOT / "models" / "hillguard_ensemble.joblib"
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception as exc:
        st.error(f"Error loading model bundle: {exc}")
        return None


bundle = load_cached_models()
if bundle is None:
    st.error("Risk models not found. Run `python -m src.generate_data` and `python -m src.train` first.")
    st.stop()

models = bundle["models"]


# ----------------- Scenario Presets -----------------
SCENARIO_PRESETS = {
    "Cloudburst Flash Surge": {
        "rain_now": 72.0, "previous": 18.0, "soil": 0.88, "slope": 42.0,
        "elevation": 2200, "drainage": 4.5, "humidity": 95.0,
        "temp": 14.0, "river": 4.8, "catchment_id": "BASIN_01",
        "desc": "Severe convective cloudburst dumping >70 mm in 1 hour onto steep, saturated mountain slopes.",
    },
    "Monsoon Sustained Downpour": {
        "rain_now": 38.0, "previous": 16.0, "soil": 0.82, "slope": 36.0,
        "elevation": 1850, "drainage": 3.8, "humidity": 92.0,
        "temp": 16.0, "river": 3.6, "catchment_id": "BASIN_02",
        "desc": "Prolonged monsoon rainfall with high antecedent soil saturation and elevated river stage.",
    },
    "Pre-Storm Watch": {
        "rain_now": 20.0, "previous": 6.0, "soil": 0.65, "slope": 32.0,
        "elevation": 1750, "drainage": 3.2, "humidity": 82.0,
        "temp": 18.0, "river": 2.2, "catchment_id": "BASIN_03",
        "desc": "Developing convective storm cells with moderate catchment wetness.",
    },
    "Dry Summer Baseflow": {
        "rain_now": 1.5, "previous": 0.5, "soil": 0.28, "slope": 22.0,
        "elevation": 2100, "drainage": 2.2, "humidity": 45.0,
        "temp": 24.0, "river": 1.1, "catchment_id": "BASIN_05",
        "desc": "Normal dry mountain conditions with strong soil absorption capacity and low river stage.",
    },
    "Conflicting Sensor Readings": {
        "rain_now": 45.0, "previous": 2.0, "soil": 0.25, "slope": 15.0,
        "elevation": 3400, "drainage": 1.8, "humidity": 50.0,
        "temp": -2.0, "river": 1.5, "catchment_id": "BASIN_04",
        "desc": "High rainfall spike paired with dry soil, sub-zero temperature, and low river gauge readings.",
    },
    "Custom Configuration": {
        "rain_now": 25.0, "previous": 5.0, "soil": 0.60, "slope": 34.0,
        "elevation": 1900, "drainage": 3.4, "humidity": 80.0,
        "temp": 17.0, "river": 2.4, "catchment_id": "BASIN_01",
        "desc": "Manually tune precipitation, saturation, geomorphology, and gauge parameters.",
    },
}


# ----------------- Sidebar Command Controls -----------------
with st.sidebar:
    render_html(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-eyebrow">⛰️ Early Warning Command</div>
            <div class="sidebar-brand-title">HILLGUARD-AI v2</div>
            <div class="sidebar-brand-sub">Terrain-Aware Mountain Flash-Flood Intelligence &amp; Uncertainty Engine</div>
        </div>
        """
    )

    render_html('<div class="sidebar-section-label">1. Scenario &amp; Catchment</div>')
    preset_choice = st.selectbox(
        "Select Scenario Preset",
        options=list(SCENARIO_PRESETS.keys()),
        index=0,
    )
    current_preset = SCENARIO_PRESETS[preset_choice]
    render_html(f'<div class="preset-desc-box">{html.escape(current_preset["desc"])}</div>')

    target_basin = st.selectbox(
        "Monitored Mountain Basin",
        options=list(KNOWN_CATCHMENTS.keys()),
        format_func=lambda k: KNOWN_CATCHMENTS[k]["name"],
        index=list(KNOWN_CATCHMENTS.keys()).index(current_preset.get("catchment_id", "BASIN_01")),
    )
    basin_meta = KNOWN_CATCHMENTS[target_basin]

    render_html('<div class="sidebar-section-label">2. Safety &amp; Abstention Policy</div>')
    policy_preset = st.selectbox("Policy Rigor Preset", list(WARNING_PRESETS.keys()), index=0)
    policy_vals = WARNING_PRESETS[policy_preset]

    entropy_threshold = st.slider(
        "Entropy Abstention Limit",
        min_value=0.20,
        max_value=0.95,
        value=policy_vals["entropy_limit"],
        step=0.01,
        help="Normalized Shannon entropy above this threshold withholds automated broadcast for human verification.",
    )
    disagreement_threshold = st.slider(
        "Ensemble Disagreement Limit",
        min_value=0.05,
        max_value=0.40,
        value=policy_vals["disagreement_limit"],
        step=0.01,
        help="Inter-model probability spread above this threshold triggers UNCERTAIN — VERIFY.",
    )

    render_html(
        f"""
        <div class="policy-pill-row">
            <div class="policy-pill">
                <div class="policy-pill-label">Entropy Cap</div>
                <div class="policy-pill-val">{entropy_threshold:.2f}</div>
            </div>
            <div class="policy-pill">
                <div class="policy-pill-label">Spread Cap</div>
                <div class="policy-pill-val">{disagreement_threshold:.2f}</div>
            </div>
        </div>
        """
    )

    render_html('<div class="sidebar-section-label">3. Hydrological Parameters</div>')
    with st.expander("Fine-Tune Sensor & Terrain Inputs", expanded=(preset_choice == "Custom Configuration")):
        rain_now_val = st.slider("Latest Hourly Rainfall (mm/h)", 0.0, 120.0, float(current_preset["rain_now"]), 0.5)
        rain_prior_val = st.slider("Prior 6h Mean Rainfall (mm/h)", 0.0, 40.0, float(current_preset["previous"]), 0.5)
        soil_val = st.slider("Soil Moisture Saturation (0-1)", 0.05, 0.98, float(current_preset["soil"]), 0.01)
        slope_val = st.slider("Catchment Slope (°)", 5.0, 65.0, float(basin_meta.get("slope_deg", current_preset["slope"])), 0.5)
        elevation_val = st.slider("Elevation (m)", 400, 4500, int(basin_meta.get("elevation_m", current_preset["elevation"])), 50)
        drainage_val = st.slider("Drainage Density (km/km²)", 0.5, 6.0, float(basin_meta.get("drainage_density", current_preset["drainage"])), 0.1)
        river_val = st.slider("Current River Stage (m)", 0.2, 12.0, float(current_preset["river"]), 0.1)
        temp_val = st.slider("Ambient Temperature (°C)", -5.0, 40.0, float(current_preset["temp"]), 0.5)
        humidity_val = st.slider("Relative Humidity (%)", 20.0, 100.0, float(current_preset["humidity"]), 1.0)


# ----------------- Precompute Active Scenario State -----------------
active_config = {
    "catchment_id": target_basin,
    "rain_now": rain_now_val,
    "previous": rain_prior_val,
    "soil": soil_val,
    "slope": slope_val,
    "elevation": elevation_val,
    "drainage": drainage_val,
    "river": river_val,
    "temp": temp_val,
    "humidity": humidity_val,
}

seq_df = build_single_scenario_features(active_config)
latest_feat = seq_df.tail(1)
probs, entropy, disagreement = ensemble_predict(models, latest_feat)
breakdown = predict_model_breakdown(models, latest_feat)
decision = warning_decision(
    probs[0],
    entropy[0],
    disagreement[0],
    entropy_limit=entropy_threshold,
    disagreement_limit=disagreement_threshold,
    catchment_id=target_basin,
)

st.session_state["latest_decision"] = decision
st.session_state["latest_feat"] = latest_feat
st.session_state["latest_probs"] = probs[0]
st.session_state["latest_breakdown"] = breakdown


# ----------------- Top Hero Command Header -----------------
render_html(
    f"""
    <div class="hero-banner">
        <div class="hero-left">
            <div class="hero-eyebrow">⛰️ REAL-TIME HYDROLOGICAL RISK INTELLIGENCE • 3-MODEL ENSEMBLE</div>
            <div class="hero-title">HILLGUARD Flash-Flood Monitoring</div>
            <div class="hero-subtitle">
                Terrain-aware risk classification combining rainfall burst dynamics, antecedent soil memory,
                explainable attribution, and uncertainty-gated safety abstention.
            </div>
        </div>
        <div class="hero-right">
            <div class="hero-live-pill" style="background:{risk_gradient(decision['color'])};">
                <span class="pulse-dot"></span>
                {html.escape(decision['status'])}
            </div>
            <div class="hero-meta-strip">
                <span class="hero-meta-chip">📍 {html.escape(basin_meta['name'])}</span>
                <span class="hero-meta-chip">🌧️ {active_config['rain_now']:.1f} mm/h</span>
                <span class="hero-meta-chip">🎯 {decision['confidence']*100:.1f}% Score</span>
            </div>
        </div>
    </div>
    """
)

render_html(
    """
    <div class="prototype-notice">
        <span class="prototype-tag">Research Prototype</span>
        <span>
            Illustrative risk modelling evaluated on synthetic mountain hydro-meteorological data.
            Operational deployment requires live meteorological radar, calibrated physical gauges, and civil defense authority oversight.
        </span>
    </div>
    """
)


# ----------------- Main Navigation Tabs -----------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🗺️ Basin Map",
    "🌧️ Simulator",
    "🔍 Risk XAI",
    "⚖️ Compare",
    "🚨 Bulletin",
    "📂 Batch CSV",
    "📊 Research",
])


# =========================================================================
# TAB 1: GIS Catchment Command Map
# =========================================================================
with tab1:
    render_html(
        '<div class="section-heading">Mountain Basin Risk Monitoring</div>'
        '<div class="section-caption">Live geospatial overview across 6 monitored Himalayan and Western Ghats catchments.</div>'
    )

    map_rows = []
    for cid, meta in KNOWN_CATCHMENTS.items():
        bg = BASIN_BACKGROUND_CONDITIONS.get(cid, {"rain_now": 18.0, "previous": 6.0, "soil": 0.60, "river": 2.1})
        is_selected = cid == target_basin
        b_scen = {
            "catchment_id": cid,
            "rain_now": active_config["rain_now"] if is_selected else bg["rain_now"],
            "previous": active_config["previous"] if is_selected else bg["previous"],
            "soil": active_config["soil"] if is_selected else bg["soil"],
            "slope": active_config["slope"] if is_selected else meta["slope_deg"],
            "elevation": active_config["elevation"] if is_selected else meta["elevation_m"],
            "drainage": active_config["drainage"] if is_selected else meta["drainage_density"],
            "river": active_config["river"] if is_selected else bg["river"],
            "temp": active_config["temp"] if is_selected else 16.0,
            "humidity": active_config["humidity"] if is_selected else 80.0,
        }
        b_feat = build_single_scenario_features(b_scen)
        b_probs, b_ent, b_dis = ensemble_predict(models, b_feat.tail(1))
        b_dec = warning_decision(
            b_probs[0],
            b_ent[0],
            b_dis[0],
            entropy_limit=entropy_threshold,
            disagreement_limit=disagreement_threshold,
            catchment_id=cid,
        )

        map_rows.append(
            {
                "Catchment": cid,
                "Name": meta["name"],
                "Region": meta["region"],
                "Latitude": meta["lat"],
                "Longitude": meta["lon"],
                "Risk Class": b_dec["risk"] if not b_dec["abstain"] else "Uncertain",
                "Status": b_dec["status"],
                "Confidence": f"{b_dec['confidence']*100:.1f}%",
                "Rainfall (mm/h)": round(b_scen["rain_now"], 1),
                "River Stage (m)": round(b_scen["river"], 2),
                "Elevation (m)": int(meta["elevation_m"]),
                "MarkerSize": max(14.0, b_scen["rain_now"] + (18.0 if is_selected else 8.0)),
                "Color": b_dec["color"],
            }
        )

    map_df = pd.DataFrame(map_rows)

    high_alert_count = int(map_df["Risk Class"].isin(["High", "Severe"]).sum())
    uncertain_count = int((map_df["Risk Class"] == "Uncertain").sum())
    max_rain_row = map_df.loc[map_df["Rainfall (mm/h)"].idxmax()]

    render_kpi_cards(
        [
            {
                "label": "Monitored Catchments",
                "value": f"{len(map_df)} Basins",
                "sub": "Himalayas & Western Ghats",
                "accent": "#2563EB",
            },
            {
                "label": "High / Severe Alerts",
                "value": f"{high_alert_count} Active",
                "sub": f"{uncertain_count} flagged for human review",
                "accent": "#DC2626" if high_alert_count > 0 else "#10B981",
            },
            {
                "label": "Peak Catchment Rain",
                "value": f"{max_rain_row['Rainfall (mm/h)']:.1f} mm/h",
                "sub": max_rain_row["Name"],
                "accent": "#0EA5E9",
            },
            {
                "label": "Active Basin Status",
                "value": decision["risk"] if not decision["abstain"] else "Uncertain",
                "sub": f"{basin_meta['name']} • {decision['confidence']*100:.1f}%",
                "accent": decision["color"],
            },
        ],
        cols=4,
    )

    col_map, col_details = st.columns([1.45, 1.0], gap="medium")
    with col_map:
        hover_spec = {
            "Catchment": True,
            "Region": True,
            "Status": True,
            "Confidence": True,
            "Rainfall (mm/h)": ":.1f",
            "River Stage (m)": ":.2f",
            "Elevation (m)": True,
            "Latitude": False,
            "Longitude": False,
            "MarkerSize": False,
        }
        map_kwargs = dict(
            lat="Latitude",
            lon="Longitude",
            color="Risk Class",
            color_discrete_map=CLASS_COLORS,
            size="MarkerSize",
            size_max=32,
            hover_name="Name",
            hover_data=hover_spec,
            zoom=3.35,
            center={"lat": 22.0, "lon": 81.0},
            title="Monitored Indian Mountain Catchments",
        )
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(map_df, map_style="carto-positron", **map_kwargs)
        else:
            fig_map = px.scatter_mapbox(map_df, mapbox_style="carto-positron", **map_kwargs)

        fig_map.update_layout(
            **PLOTLY_LAYOUT_BASE,
            margin={"r": 6, "t": 46, "l": 6, "b": 6},
            height=460,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor="#E2E8F0",
                borderwidth=1,
            ),
        )
        st.plotly_chart(fig_map, width="stretch")

    with col_details:
        render_html(
            f"""
            <div class="surface-card" style="padding:16px 18px; margin-bottom:12px;">
                <div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:#2563EB;">
                    Selected Catchment Profile • {html.escape(target_basin)}
                </div>
                <div style="font-size:1.14rem; font-weight:800; color:#0F172A; margin-top:3px;">
                    {html.escape(basin_meta['name'])}
                </div>
                <div style="font-size:0.82rem; color:#475569; margin-top:4px; line-height:1.4;">
                    <strong>Region:</strong> {html.escape(basin_meta['region'])}<br/>
                    <strong>River:</strong> {html.escape(basin_meta['river_name'])}
                </div>
            </div>
            """
        )

        render_kpi_cards(
            [
                {
                    "label": "Elevation",
                    "value": f"{int(basin_meta['elevation_m']):,} m",
                    "sub": "Basin centroid altitude",
                    "accent": "#0EA5E9",
                },
                {
                    "label": "Mean Slope",
                    "value": f"{basin_meta['slope_deg']:.1f}°",
                    "sub": "Terrain gradient",
                    "accent": "#F97316",
                },
                {
                    "label": "Drainage",
                    "value": f"{basin_meta['drainage_density']:.1f} km/km²",
                    "sub": "Channel network density",
                    "accent": "#10B981",
                },
                {
                    "label": "Critical Stage",
                    "value": f"{basin_meta['critical_river_stage_m']:.1f} m",
                    "sub": f"Current: {active_config['river']:.2f} m",
                    "accent": "#DC2626" if active_config["river"] >= basin_meta["critical_river_stage_m"] else "#6366F1",
                },
            ],
            cols=2,
        )

        render_html(
            f"""
            <div class="surface-card" style="padding:14px 16px;">
                <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748B;">
                    Active Warning Action
                </div>
                <div style="font-size:0.85rem; color:#0F172A; font-weight:600; margin-top:5px; line-height:1.45;">
                    {html.escape(decision['action_directive'])}
                </div>
            </div>
            """
        )

    # Full-width summary table below map so zero columns clip
    st.markdown("##### All Monitored Catchments — Live Status Overview")
    summary_df = map_df[
        ["Catchment", "Name", "Region", "Risk Class", "Confidence", "Rainfall (mm/h)", "River Stage (m)", "Elevation (m)"]
    ].copy()
    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Catchment": st.column_config.TextColumn("ID", width="small"),
            "Name": st.column_config.TextColumn("Catchment Name"),
            "Region": st.column_config.TextColumn("Region"),
            "Risk Class": st.column_config.TextColumn("Risk", width="small"),
            "Confidence": st.column_config.TextColumn("Score", width="small"),
            "Rainfall (mm/h)": st.column_config.NumberColumn("Rain (mm/h)", format="%.1f"),
            "River Stage (m)": st.column_config.NumberColumn("Stage (m)", format="%.2f"),
            "Elevation (m)": st.column_config.NumberColumn("Elevation (m)", format="%d"),
        },
    )


# =========================================================================
# TAB 2: Scenario Simulator & Storm Playback
# =========================================================================
with tab2:
    render_html(
        '<div class="section-heading">24-Hour Catchment Storm Simulation</div>'
        '<div class="section-caption">Simulate convective storm onset and inspect causal hydrological memory and ensemble consensus.</div>'
    )

    rain_delta = active_config["rain_now"] - active_config["previous"]
    stage_ratio = (active_config["river"] / max(basin_meta["critical_river_stage_m"], 0.1)) * 100.0

    render_kpi_cards(
        [
            {
                "label": "Latest 1h Rain",
                "value": f"{active_config['rain_now']:.1f} mm/h",
                "sub": f"{'+' if rain_delta >= 0 else ''}{rain_delta:.1f} vs 6h mean",
                "accent": "#2563EB",
            },
            {
                "label": "Prior 6h Mean",
                "value": f"{active_config['previous']:.1f} mm/h",
                "sub": f"Burst ratio: {float(latest_feat['rain_burst_ratio'].iloc[0]):.2f}x",
                "accent": "#0EA5E9",
            },
            {
                "label": "Soil Saturation",
                "value": f"{active_config['soil']*100:.0f}%",
                "sub": "Antecedent wetness",
                "accent": "#10B981" if active_config["soil"] < 0.7 else "#F59E0B",
                "bar_pct": active_config["soil"] * 100.0,
            },
            {
                "label": "River Stage",
                "value": f"{active_config['river']:.2f} m",
                "sub": f"{stage_ratio:.0f}% of {basin_meta['critical_river_stage_m']:.1f} m limit",
                "accent": "#DC2626" if stage_ratio >= 95 else "#6366F1",
                "bar_pct": min(stage_ratio, 100.0),
            },
            {
                "label": "Terrain Slope",
                "value": f"{active_config['slope']:.1f}°",
                "sub": f"Runoff factor: {float(latest_feat['terrain_runoff_factor'].iloc[0]):.2f}",
                "accent": "#F97316",
            },
        ],
        cols=5,
    )

    render_html(
        f"""
        <div class="risk-alert-card" style="background:{risk_gradient(decision['color'])};">
            <div>
                <div class="risk-alert-kicker">
                    Ensemble Warning Decision • {html.escape(basin_meta['name'])}
                </div>
                <div class="risk-alert-title">{html.escape(decision['status'])}</div>
                <div class="risk-alert-msg">{html.escape(decision['message'])}</div>
            </div>
            <div class="risk-alert-action">
                <strong>Recommended Directive:</strong><br/>
                {html.escape(decision['action_directive'])}
            </div>
        </div>
        """
    )

    ent_pct = min(100.0, (float(entropy[0]) / max(entropy_threshold, 0.01)) * 100.0)
    dis_pct = min(100.0, (float(disagreement[0]) / max(disagreement_threshold, 0.01)) * 100.0)
    ent_over = float(entropy[0]) > entropy_threshold
    dis_over = float(disagreement[0]) > disagreement_threshold

    render_kpi_cards(
        [
            {
                "label": "Predicted Risk",
                "value": decision["risk"],
                "sub": "Abstained for review" if decision["abstain"] else "Consensus alert issued",
                "accent": decision["color"],
            },
            {
                "label": "Consensus Score",
                "value": f"{decision['confidence']*100:.1f}%",
                "sub": "Top class probability",
                "accent": "#2563EB",
                "bar_pct": decision["confidence"] * 100.0,
            },
            {
                "label": "Predictive Entropy",
                "value": f"{float(entropy[0]):.3f}",
                "sub": f"Cap: {entropy_threshold:.2f} ({'EXCEEDED' if ent_over else 'Within safe cap'})",
                "accent": "#DC2626" if ent_over else "#10B981",
                "bar_pct": ent_pct,
            },
            {
                "label": "Model Spread",
                "value": f"{float(disagreement[0]):.3f}",
                "sub": f"Cap: {disagreement_threshold:.2f} ({'EXCEEDED' if dis_over else 'Models aligned'})",
                "accent": "#DC2626" if dis_over else "#10B981",
                "bar_pct": dis_pct,
            },
        ],
        cols=4,
    )

    # 24-Hour Hydrograph & Hydrological Memory Response (legend placed below title cleanly)
    fig_hydro = go.Figure()
    fig_hydro.add_trace(
        go.Bar(
            x=seq_df["timestamp"],
            y=seq_df["rainfall_mm"],
            name="Hourly Rainfall (mm/h)",
            marker=dict(color="rgba(37, 99, 235, 0.85)", line=dict(color="#1D4ED8", width=1)),
            yaxis="y",
        )
    )
    fig_hydro.add_trace(
        go.Scatter(
            x=seq_df["timestamp"],
            y=seq_df["antecedent_precipitation_index"],
            name="Hydrological Memory (API)",
            mode="lines+markers",
            line=dict(color="#10B981", width=3),
            marker=dict(size=5, color="#059669"),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
            yaxis="y2",
        )
    )
    fig_hydro.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="24-Hour Rainfall Sequence & API Memory", x=0.0, y=0.97, yanchor="top"),
        hovermode="x unified",
        xaxis=dict(title="Timeline (Hour)", showgrid=False),
        yaxis=dict(title="Rainfall (mm/h)", side="left", gridcolor="#E2E8F0"),
        yaxis2=dict(title="API Index", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=370,
        margin=dict(l=44, r=44, t=82, b=46),
    )
    st.plotly_chart(fig_hydro, width="stretch")

    # Probabilities & Constituent Model Breakdown side-by-side
    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        prob_chart_df = pd.DataFrame({"Risk Class": CLASS_NAMES, "Consensus Probability": probs[0]})
        fig_prob = px.bar(
            prob_chart_df,
            x="Risk Class",
            y="Consensus Probability",
            range_y=[0, 1.12],
            color="Risk Class",
            color_discrete_map=CLASS_COLORS,
            text=prob_chart_df["Consensus Probability"].map(lambda v: f"{v*100:.1f}%"),
        )
        fig_prob.update_traces(textposition="outside", marker_line_width=0)
        fig_prob.update_layout(
            **PLOTLY_LAYOUT_BASE,
            title=dict(text="Consensus Class Probabilities", x=0.0, y=0.97, yanchor="top"),
            height=350,
            showlegend=False,
            yaxis=dict(tickformat=".0%", gridcolor="#E2E8F0", title="Probability"),
            xaxis=dict(title="", automargin=True),
            margin=dict(l=42, r=16, t=78, b=46),
        )
        st.plotly_chart(fig_prob, width="stretch")

    with p_col2:
        model_comparison = []
        for m_name, preds_arr in breakdown.items():
            for c_idx, c_name in enumerate(CLASS_NAMES):
                model_comparison.append(
                    {
                        "Model": m_name.replace("_", " ").title(),
                        "Class": c_name,
                        "Probability": preds_arr[0][c_idx],
                    }
                )
        fig_models = px.bar(
            pd.DataFrame(model_comparison),
            x="Class",
            y="Probability",
            color="Model",
            barmode="group",
            range_y=[0, 1.12],
            color_discrete_sequence=["#2563EB", "#0EA5E9", "#8B5CF6"],
        )
        fig_models.update_layout(
            **PLOTLY_LAYOUT_BASE,
            title=dict(text="Individual Model Votes", x=0.0, y=0.97, yanchor="top"),
            height=350,
            yaxis=dict(tickformat=".0%", gridcolor="#E2E8F0", title="Probability"),
            xaxis=dict(title="", automargin=True),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=""),
            margin=dict(l=42, r=16, t=78, b=46),
        )
        st.plotly_chart(fig_models, width="stretch")

    with st.expander("View All 18 Calculated Causal Hydrological Features"):
        st.dataframe(latest_feat[FEATURE_COLUMNS].round(3), hide_index=True, width="stretch")


# =========================================================================
# TAB 3: Risk Factors (Explainable AI) — Pure HTML via render_html()
# =========================================================================
with tab3:
    render_html(
        '<div class="section-heading">Explainable AI (XAI) Risk Attribution</div>'
        '<div class="section-caption">Local feature sensitivity relative to normal mountain baseline conditions, showing exactly what drove the prediction.</div>'
    )

    xai_res = explain_prediction(models, latest_feat, target_class_idx=3)

    col_esc, col_mit = st.columns(2, gap="medium")
    with col_esc:
        esc_rows = []
        for item in xai_res["top_escalators"]:
            esc_rows.append(
                f'<div class="xai-row">'
                f'<div><div class="xai-name">{html.escape(str(item["display_name"]))}</div>'
                f'<div class="xai-vals">Observed: {item["actual_value"]} &nbsp;|&nbsp; Baseline: {item["baseline_value"]}</div></div>'
                f'<span class="xai-badge-pos">+{item["contribution"]*100:.1f}%</span>'
                f"</div>"
            )
        if not esc_rows:
            esc_rows.append('<div class="xai-vals">No strong positive risk drivers under current settings.</div>')
        render_html(
            f'<div class="xai-panel" style="border-top: 3px solid #EF4444;">'
            f'<div class="xai-panel-title" style="color:#B91C1C;">🔺 Factors Raising Flash-Flood Risk</div>'
            f'{"".join(esc_rows)}'
            f"</div>"
        )

    with col_mit:
        mit_rows = []
        for item in xai_res["top_mitigators"]:
            mit_rows.append(
                f'<div class="xai-row">'
                f'<div><div class="xai-name">{html.escape(str(item["display_name"]))}</div>'
                f'<div class="xai-vals">Observed: {item["actual_value"]} &nbsp;|&nbsp; Baseline: {item["baseline_value"]}</div></div>'
                f'<span class="xai-badge-neg">{item["contribution"]*100:.1f}%</span>'
                f"</div>"
            )
        if not mit_rows:
            mit_rows.append('<div class="xai-vals">No strong mitigating factors under current settings.</div>')
        render_html(
            f'<div class="xai-panel" style="border-top: 3px solid #10B981;">'
            f'<div class="xai-panel-title" style="color:#047857;">🔻 Factors Mitigating Flash-Flood Risk</div>'
            f'{"".join(mit_rows)}'
            f"</div>"
        )

    att_df = pd.DataFrame(xai_res["all_attributions"]).head(10).copy()
    att_df["pct_contribution"] = att_df["contribution"] * 100.0
    att_df["Direction"] = att_df["contribution"].apply(lambda v: "Raises Risk" if v > 0 else "Lowers Risk")
    att_df["Label"] = att_df["pct_contribution"].apply(lambda v: f"{'+' if v > 0 else ''}{v:.1f}%")

    x_min = min(-8.0, float(att_df["pct_contribution"].min()) - 14.0)
    x_max = max(12.0, float(att_df["pct_contribution"].max()) + 16.0)

    fig_xai = px.bar(
        att_df,
        x="pct_contribution",
        y="display_name",
        orientation="h",
        color="Direction",
        color_discrete_map={"Raises Risk": "#EF4444", "Lowers Risk": "#10B981"},
        text="Label",
        labels={
            "pct_contribution": "Contribution to Severe Probability (%)",
            "display_name": "",
        },
    )
    fig_xai.add_vline(x=0, line_width=1.5, line_color="#64748B", line_dash="dot")
    fig_xai.update_traces(textposition="outside", cliponaxis=False)
    fig_xai.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text=f"Top 10 Feature Contributions — {basin_meta['name']}", x=0.0, y=0.97, yanchor="top"),
        yaxis=dict(autorange="reversed", title=""),
        xaxis=dict(range=[x_min, x_max], gridcolor="#E2E8F0", zeroline=False, title="Impact on Severe Flood Probability (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=""),
        height=430,
        margin=dict(l=20, r=50, t=80, b=46),
    )
    st.plotly_chart(fig_xai, width="stretch")


# =========================================================================
# TAB 4: Scenario Comparison
# =========================================================================
with tab4:
    render_html(
        '<div class="section-heading">Side-by-Side Scenario Stress Testing</div>'
        '<div class="section-caption">Compare two storm or saturation conditions directly to quantify how hydrology shifts warning outcomes.</div>'
    )

    comp1, comp2 = st.columns(2, gap="medium")

    def render_comparison_column(col, title_label, default_idx, key_name):
        with col:
            choice = st.selectbox(title_label, list(SCENARIO_PRESETS.keys()), index=default_idx, key=key_name)
            cfg = SCENARIO_PRESETS[choice]
            feat = build_single_scenario_features(cfg).tail(1)
            p_arr, e_arr, d_arr = ensemble_predict(models, feat)
            dec = warning_decision(
                p_arr[0],
                e_arr[0],
                d_arr[0],
                entropy_limit=entropy_threshold,
                disagreement_limit=disagreement_threshold,
                catchment_id=cfg.get("catchment_id"),
            )
            render_html(
                f'<div class="comp-card">'
                f'<div class="comp-card-header" style="background:{risk_gradient(dec["color"])};">'
                f'<span>{html.escape(choice)}</span>'
                f'<span>{html.escape(dec["risk"] if not dec["abstain"] else "UNCERTAIN")}</span>'
                f"</div>"
                f'<div class="comp-card-body">'
                f'<div style="font-size:0.84rem; color:#334155; font-weight:600; margin-bottom:10px;">{html.escape(dec["status"])}</div>'
                f'<div class="comp-mini-grid">'
                f'<div class="comp-mini-box" style="border-top-color:{dec["color"]};"><div class="comp-mini-label">Score</div><div class="comp-mini-val">{dec["confidence"]*100:.1f}%</div></div>'
                f'<div class="comp-mini-box" style="border-top-color:#0EA5E9;"><div class="comp-mini-label">Entropy</div><div class="comp-mini-val">{float(e_arr[0]):.3f}</div></div>'
                f'<div class="comp-mini-box" style="border-top-color:#8B5CF6;"><div class="comp-mini-label">Spread</div><div class="comp-mini-val">{float(d_arr[0]):.3f}</div></div>'
                f"</div>"
                f'<div class="comp-pill-strip">'
                f'<span class="comp-pill">🌧️ {cfg["rain_now"]:.1f} mm/h</span>'
                f'<span class="comp-pill">💧 {cfg["soil"]*100:.0f}% soil</span>'
                f'<span class="comp-pill">🌊 {cfg["river"]:.1f} m</span>'
                f'<span class="comp-pill">⛰️ {cfg["slope"]:.1f}°</span>'
                f"</div>"
                f"</div>"
                f"</div>"
            )
            return choice, p_arr[0]

    name_a, probs_a = render_comparison_column(comp1, "Scenario A (Baseline)", 2, "scen_a")
    name_b, probs_b = render_comparison_column(comp2, "Scenario B (Stress Test)", 0, "scen_b")

    comp_chart_df = pd.DataFrame(
        {
            "Risk Class": CLASS_NAMES * 2,
            "Probability": list(probs_a) + list(probs_b),
            "Scenario": [f"A: {name_a}"] * 4 + [f"B: {name_b}"] * 4,
        }
    )
    fig_comp = px.bar(
        comp_chart_df,
        x="Risk Class",
        y="Probability",
        color="Scenario",
        barmode="group",
        range_y=[0, 1.12],
        text=comp_chart_df["Probability"].map(lambda v: f"{v*100:.1f}%"),
        color_discrete_sequence=["#2563EB", "#F97316"],
    )
    fig_comp.update_traces(textposition="outside")
    fig_comp.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title=dict(text="Probability Shift: Scenario A vs Scenario B", x=0.0, y=0.97, yanchor="top"),
        yaxis=dict(tickformat=".0%", gridcolor="#E2E8F0", title="Probability"),
        xaxis=dict(title="", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title=""),
        height=380,
        margin=dict(l=42, r=20, t=80, b=46),
    )
    st.plotly_chart(fig_comp, width="stretch")


# =========================================================================
# TAB 5: Emergency Warning Bulletin (Pure HTML <pre> — Zero Markdown Parsing!)
# =========================================================================
with tab5:
    render_html(
        '<div class="section-heading">Civil Defense Emergency Warning Bulletin</div>'
        '<div class="section-caption">Standardized plain-text dispatch format ready for district disaster management and field responders.</div>'
    )

    cur_feat_dict = latest_feat.iloc[0].to_dict()
    bulletin_str = generate_emergency_bulletin(
        decision=decision,
        catchment_id=target_basin,
        latest_metrics=cur_feat_dict,
    )

    escaped_bulletin = html.escape(bulletin_str)
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    render_html(
        f'<div class="bulletin-shell">'
        f'<div class="bulletin-topbar">'
        f'<div class="bulletin-topbar-left">'
        f'<span style="width:10px; height:10px; border-radius:50%; background:{decision["color"]}; display:inline-block; box-shadow:0 0 8px {decision["color"]};"></span>'
        f'CIVIL DEFENSE DISPATCH TERMINAL • {html.escape(target_basin)} • {html.escape(decision["status"])}'
        f"</div>"
        f'<div class="bulletin-topbar-right">{utc_now}</div>'
        f"</div>"
        f'<pre class="bulletin-pre" style="background:#0B1220; color:#E2E8F0;">{escaped_bulletin}</pre>'
        f"</div>"
    )

    dl_col1, dl_col2 = st.columns([1.4, 2.6])
    with dl_col1:
        st.download_button(
            label="⬇️ Download Emergency Bulletin (.txt)",
            data=bulletin_str,
            file_name=f"HILLGUARD_BULLETIN_{target_basin}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
        )


# =========================================================================
# TAB 6: Batch CSV Upload & Validation
# =========================================================================
with tab6:
    render_html(
        '<div class="section-heading">Batch Sensor CSV Upload &amp; Validation</div>'
        '<div class="section-caption">Ingest multi-basin hourly sensor logs with automated schema, cadence, and range checks.</div>'
    )

    schema_cols = [
        "timestamp", "catchment_id", "rainfall_mm", "soil_moisture",
        "slope_deg", "elevation_m", "drainage_density",
        "temperature_c", "humidity_pct", "river_stage_m",
    ]
    chips_html = "".join(f'<span class="schema-chip">{c}</span>' for c in schema_cols)
    render_html(
        f'<div class="surface-card" style="padding:14px 16px;">'
        f'<div style="font-size:0.74rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748B; margin-bottom:6px;">'
        f"Required Observation Schema (10 Columns)</div>"
        f"<div>{chips_html}</div>"
        f"</div>"
    )

    up_col, sample_col = st.columns([2.2, 1.2], gap="medium")
    with up_col:
        uploaded_file = st.file_uploader("Upload Catchment Observation CSV", type=["csv"])
    with sample_col:
        render_html('<div style="height:26px;"></div>')
        sample_csv_path = ROOT / "data" / "synthetic_hourly_data.csv"
        use_sample = st.button(
            "⚡ Load Sample Dataset",
            disabled=not sample_csv_path.exists(),
            width="stretch",
            help="Run batch validation and inference on the bundled 6-basin hourly dataset.",
        )

    if use_sample and sample_csv_path.exists():
        st.session_state["batch_df"] = pd.read_csv(sample_csv_path)
        st.session_state["batch_source"] = "Bundled Sample (synthetic_hourly_data.csv)"
    elif uploaded_file is not None:
        try:
            st.session_state["batch_df"] = pd.read_csv(uploaded_file)
            st.session_state["batch_source"] = uploaded_file.name
        except Exception as exc:
            st.error(f"Error reading uploaded CSV: {exc}")

    if "batch_df" in st.session_state:
        up_df = st.session_state["batch_df"]
        st.caption(f"Loaded dataset: **{st.session_state.get('batch_source', 'CSV')}**")
        validation_rep = validate_and_report(up_df)

        if validation_rep["valid"]:
            st.success(
                f"{validation_rep['summary']} ({validation_rep['total_rows']:,} rows across {len(validation_rep['catchments'])} basins)."
            )
        else:
            st.warning(validation_rep["summary"])
            for iss in validation_rep["issues"]:
                st.write(f"- {iss}")

        if st.button("🚀 Run Multi-Basin Batch Inference", type="primary"):
            with st.spinner("Computing causal features and ensemble uncertainty..."):
                engineered_up = build_features(up_df)
                latest_up = engineered_up.sort_values("timestamp").groupby("catchment_id").tail(1)
                up_probs, up_ent, up_dis = ensemble_predict(models, latest_up)

                batch_results = []
                for i, (_, row) in enumerate(latest_up.iterrows()):
                    dec = warning_decision(
                        up_probs[i],
                        up_ent[i],
                        up_dis[i],
                        entropy_limit=entropy_threshold,
                        disagreement_limit=disagreement_threshold,
                        catchment_id=str(row["catchment_id"]),
                    )
                    batch_results.append(
                        {
                            "Catchment": row["catchment_id"],
                            "Timestamp": str(row["timestamp"]),
                            "Risk Class": dec["risk"] if not dec["abstain"] else "Uncertain (Review)",
                            "Warning Status": dec["status"],
                            "Confidence": f"{dec['confidence']*100:.1f}%",
                            "Entropy": round(float(up_ent[i]), 3),
                            "Disagreement": round(float(up_dis[i]), 3),
                            "Abstain": "YES" if dec["abstain"] else "No",
                        }
                    )

                res_df = pd.DataFrame(batch_results)
                st.dataframe(res_df, hide_index=True, width="stretch")
                st.download_button(
                    "⬇️ Download Batch Predictions CSV",
                    res_df.to_csv(index=False),
                    "hillguard_batch_predictions.csv",
                    "text/csv",
                )


# =========================================================================
# TAB 7: Research Benchmarks & Ablation
# =========================================================================
with tab7:
    render_html(
        '<div class="section-heading">Academic Evaluation &amp; Ablation Benchmarks</div>'
        '<div class="section-caption">Chronological holdout metrics, feature-group ablation study, and Leave-One-Basin-Out spatial generalization.</div>'
    )

    eval_json_path = ROOT / "reports" / "evaluation.json"
    if eval_json_path.exists():
        eval_data = json.loads(eval_json_path.read_text())
        severe_rec = eval_data.get("classification_report", {}).get("Severe", {}).get("recall", 0.0)

        render_kpi_cards(
            [
                {
                    "label": "Test Accuracy",
                    "value": f"{eval_data.get('accuracy', 0)*100:.1f}%",
                    "sub": f"{eval_data.get('split', {}).get('test_rows', 1800):,} future test hours",
                    "accent": "#2563EB",
                },
                {
                    "label": "Balanced Accuracy",
                    "value": f"{eval_data.get('balanced_accuracy', 0)*100:.1f}%",
                    "sub": "Equal weight across 4 classes",
                    "accent": "#0EA5E9",
                },
                {
                    "label": "Macro F1 Score",
                    "value": f"{eval_data.get('macro_f1', 0):.3f}",
                    "sub": "Strong multi-class balance",
                    "accent": "#10B981",
                },
                {
                    "label": "Severe Recall",
                    "value": f"{severe_rec*100:.1f}%",
                    "sub": f"Avg entropy: {eval_data.get('mean_entropy', 0):.3f}",
                    "accent": "#DC2626",
                },
            ],
            cols=4,
        )

    ablation_path = ROOT / "reports" / "ablation_results.csv"
    spatial_path = ROOT / "reports" / "spatial_ablation_results.csv"
    cm_path = ROOT / "reports" / "confusion_matrix.csv"

    r_col1, r_col2 = st.columns(2, gap="medium")

    if ablation_path.exists():
        abl_df = pd.read_csv(ablation_path)
        stage_labels = {
            "1_Baseline_Raw": "1. Raw (10)",
            "2_Plus_Burst_Dynamics": "2. + Burst (12)",
            "3_Plus_Hydrological_Memory": "3. + API (14)",
            "4_Full_HILLGUARD_v2": "4. Full v2 (18)",
        }
        abl_df["Stage"] = abl_df["experiment"].map(lambda x: stage_labels.get(x, x))

        with r_col1:
            fig_abl = go.Figure()
            fig_abl.add_trace(
                go.Bar(
                    x=abl_df["Stage"],
                    y=abl_df["macro_f1"],
                    name="Macro F1",
                    marker_color="#2563EB",
                    text=abl_df["macro_f1"].map(lambda v: f"{v:.3f}"),
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig_abl.add_trace(
                go.Bar(
                    x=abl_df["Stage"],
                    y=abl_df["severe_recall"],
                    name="Severe Recall",
                    marker_color="#EF4444",
                    text=abl_df["severe_recall"].map(lambda v: f"{v*100:.1f}%"),
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig_abl.update_layout(
                **PLOTLY_LAYOUT_BASE,
                barmode="group",
                bargap=0.26,
                bargroupgap=0.10,
                title=dict(text="Feature Ablation Study", x=0.0, y=0.97, yanchor="top"),
                yaxis=dict(range=[0.75, 1.08], gridcolor="#E2E8F0", title="Score"),
                xaxis=dict(title="", automargin=True),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                height=380,
                margin=dict(l=42, r=16, t=80, b=52),
            )
            st.plotly_chart(fig_abl, width="stretch")

    if spatial_path.exists():
        sp_df = pd.read_csv(spatial_path)
        with r_col2:
            fig_sp = go.Figure()
            fig_sp.add_trace(
                go.Bar(
                    x=sp_df["held_out_basin"],
                    y=sp_df["macro_f1"],
                    name="Macro F1",
                    marker_color="#0EA5E9",
                    text=sp_df["macro_f1"].map(lambda v: f"{v:.3f}"),
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig_sp.add_trace(
                go.Bar(
                    x=sp_df["held_out_basin"],
                    y=sp_df["severe_recall"],
                    name="Severe Recall",
                    marker_color="#10B981",
                    text=sp_df["severe_recall"].map(lambda v: f"{v*100:.0f}%"),
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
            fig_sp.update_layout(
                **PLOTLY_LAYOUT_BASE,
                barmode="group",
                bargap=0.26,
                bargroupgap=0.10,
                title=dict(text="Spatial Holdout (Unseen Basins)", x=0.0, y=0.97, yanchor="top"),
                yaxis=dict(range=[0.85, 1.09], gridcolor="#E2E8F0", title="Score"),
                xaxis=dict(title="", automargin=True),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                height=380,
                margin=dict(l=42, r=16, t=80, b=52),
            )
            st.plotly_chart(fig_sp, width="stretch")

    if cm_path.exists():
        cm_df = pd.read_csv(cm_path, index_col=0)
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        )
        fig_cm.update_layout(
            **PLOTLY_LAYOUT_BASE,
            title=dict(text="Confusion Matrix (1,800 Test Hours)", x=0.0, y=0.96),
            height=360,
            margin=dict(l=42, r=20, t=50, b=36),
        )
        st.plotly_chart(fig_cm, width="stretch")

    t_col1, t_col2 = st.columns(2, gap="medium")
    if ablation_path.exists():
        with t_col1:
            st.markdown("##### Detailed Ablation Results")
            display_abl = abl_df[["Stage", "feature_count", "macro_f1", "balanced_accuracy", "severe_recall"]].rename(
                columns={
                    "Stage": "Stage",
                    "feature_count": "Feats",
                    "macro_f1": "Macro F1",
                    "balanced_accuracy": "Bal. Acc.",
                    "severe_recall": "Severe Rec.",
                }
            )
            st.dataframe(
                display_abl,
                hide_index=True,
                width="stretch",
                column_config={
                    "Macro F1": st.column_config.NumberColumn(format="%.4f"),
                    "Bal. Acc.": st.column_config.NumberColumn(format="%.4f"),
                    "Severe Rec.": st.column_config.NumberColumn(format="%.4f"),
                },
            )
    if spatial_path.exists():
        with t_col2:
            st.markdown("##### Unseen-Basin Spatial Generalization")
            sp_table = pd.read_csv(spatial_path).rename(
                columns={
                    "held_out_basin": "Basin",
                    "test_samples": "Hours",
                    "macro_f1": "Macro F1",
                    "severe_recall": "Severe Rec.",
                }
            )
            st.dataframe(
                sp_table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Macro F1": st.column_config.NumberColumn(format="%.4f"),
                    "Severe Rec.": st.column_config.NumberColumn(format="%.4f"),
                },
            )
