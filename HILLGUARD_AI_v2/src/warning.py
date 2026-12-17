"""Uncertainty-aware warning policy and emergency protocol dispatcher.

HILLGUARD-AI combines multi-model ensemble consensus with predictive entropy
to enforce an abstention policy: when epistemic or aleatoric uncertainty exceeds
safety margins, the system abstains from issuing automated alerts and flags for
urgent human-in-the-loop expert verification.
"""
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
from .config import CLASS_NAMES, CLASS_COLORS, CLASS_SEVERITY_LEVELS, KNOWN_CATCHMENTS

def warning_decision(
    probabilities,
    entropy: float,
    disagreement: float,
    entropy_limit: float = 0.72,
    disagreement_limit: float = 0.16,
    catchment_id: Optional[str] = None
) -> Dict[str, Any]:
    """Evaluate ensemble class probabilities and uncertainty metrics to produce an actionable warning decision.
    
    Parameters
    ----------
    probabilities : array-like of shape (4,)
        Ensemble prediction probabilities for [Low, Moderate, High, Severe].
    entropy : float
        Normalized Shannon predictive entropy in [0, 1].
    disagreement : float
        Ensemble variance / standard deviation disagreement metric.
    entropy_limit : float
        Threshold above which predictive entropy triggers an abstention.
    disagreement_limit : float
        Threshold above which model disagreement triggers an abstention.
    catchment_id : str, optional
        ID of catchment for localized metadata.
        
    Returns
    -------
    dict
        Structured warning decision with risk class, status, confidence, abstention flag,
        recommended actions, and styling codes.
    """
    probs = np.asarray(probabilities, dtype=float)
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    confidence = float(probs[idx])
    ent = float(entropy)
    dis = float(disagreement)
    
    basin_info = KNOWN_CATCHMENTS.get(catchment_id, {}) if catchment_id else {}
    basin_name = basin_info.get("name", catchment_id or "Mountain Catchment")
    
    # Check abstention condition
    is_uncertain = (ent > entropy_limit) or (dis > disagreement_limit)
    
    if is_uncertain:
        reasons = []
        if ent > entropy_limit:
            reasons.append(f"Entropy ({ent:.3f} > {entropy_limit:.2f})")
        if dis > disagreement_limit:
            reasons.append(f"Model Disagreement ({dis:.3f} > {disagreement_limit:.2f})")
        reason_str = " & ".join(reasons)
        
        status = "UNCERTAIN — VERIFY"
        message = (
            f"Predictive uncertainty exceeds safety threshold [{reason_str}]. "
            "Automated alert is withheld. Dispatch emergency gauge verification and manual hydrological review."
        )
        action = CLASS_SEVERITY_LEVELS["Uncertain"]["action"]
        color = CLASS_COLORS["Uncertain"]
        badge = "purple"
        severity_level = -1
        abstain = True
    else:
        abstain = False
        color = CLASS_COLORS[label]
        badge = CLASS_SEVERITY_LEVELS[label]["badge_color"]
        action = CLASS_SEVERITY_LEVELS[label]["action"]
        severity_level = CLASS_SEVERITY_LEVELS[label]["level"]
        
        if label == "Severe":
            status = "SEVERE FLASH-FLOOD RISK"
            message = (
                f"CRITICAL: Extreme runoff surge predicted for {basin_name}. "
                "Immediate civil safety and evacuation protocols should be engaged."
            )
        elif label == "High":
            status = "HIGH FLASH-FLOOD WARNING"
            message = (
                f"Elevated rapid runoff and channel surcharge probable in {basin_name}. "
                "Activate local flood response teams and warn mountain transport corridors."
            )
        elif label == "Moderate":
            status = "HYDROLOGICAL WATCH"
            message = (
                f"Catchment soil nearing saturation in {basin_name}. "
                "River response rising. Continue automated 15-minute gauge monitoring."
            )
        else:
            status = "LOW MODELLED RISK"
            message = (
                f"Current hydrological parameters remain below alert thresholds in {basin_name}. "
                "Standard background monitoring active."
            )

    return {
        "risk": label,
        "status": status,
        "message": message,
        "confidence": round(confidence, 4),
        "abstain": abstain,
        "entropy": round(ent, 4),
        "disagreement": round(dis, 4),
        "severity_level": severity_level,
        "color": color,
        "badge_color": badge,
        "action_directive": action,
        "probabilities": [round(float(p), 4) for p in probs]
    }

def generate_emergency_bulletin(
    decision: Dict[str, Any],
    catchment_id: str,
    latest_metrics: Dict[str, Any],
    issued_time: Optional[datetime] = None
) -> str:
    """Generate a formal, publication-ready Emergency Dispatch Bulletin text."""
    now = issued_time or datetime.now()
    basin_info = KNOWN_CATCHMENTS.get(catchment_id, {})
    basin_name = basin_info.get("name", catchment_id)
    region = basin_info.get("region", "Mountain Sector")
    river = basin_info.get("river_name", "Local River Network")
    
    bulletin = f"""
================================================================================
           HILLGUARD-AI EARLY WARNING DISPATCH BULLETIN #HG-{now.strftime('%Y%m%d-%H%M')}
================================================================================
ISSUED AT       : {now.strftime('%Y-%m-%d %H:%M:%S UTC')}
TARGET CATCHMENT: {basin_name} ({catchment_id})
GEOGRAPHIC ZONE : {region}
PRIMARY CHANNEL : {river}

----------------------------- [RISK EVALUATION] -----------------------------
ALERT STATUS    : {decision['status']}
PRIMARY CLASS   : {decision['risk'].upper()}
MODEL CONFIDENCE: {decision['confidence'] * 100:.1f}%
UNCERTAINTY     : Entropy={decision['entropy']:.3f} | Disagreement={decision['disagreement']:.3f}
ABSTENTION STATE: {'YES (HUMAN-IN-THE-LOOP MANDATORY)' if decision['abstain'] else 'NO (CONSENSUS REACHED)'}

------------------------- [HYDROLOGICAL INDICATORS] -------------------------
- Hourly Rainfall        : {latest_metrics.get('rainfall_mm', latest_metrics.get('rain_1h', 0)):.1f} mm/h
- 6-Hour Accumulation    : {latest_metrics.get('rain_6h', 0):.1f} mm
- Rainfall Burst Ratio   : {latest_metrics.get('rain_burst_ratio', 1.0):.2f}x baseline
- Soil Moisture Index    : {latest_metrics.get('soil_moisture', 0.5) * 100:.1f}%
- River Stage            : {latest_metrics.get('river_stage_m', 1.0):.2f} m
- Terrain Susceptibility : {latest_metrics.get('terrain_runoff_factor', 0.5):.2f}

--------------------------- [ACTIONABLE PROTOCOL] ---------------------------
{decision['action_directive']}

DETAILED DISPATCH NOTE:
{decision['message']}
================================================================================
DISCLAIMER: Non-operational academic research prototype. Verification with
official meteorological and river monitoring agencies is mandatory.
================================================================================
"""
    return bulletin.strip()
