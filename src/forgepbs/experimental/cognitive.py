"""Operator Cognitive Load + Attention Decay + Trust Calibration.

EXPERIMENTAL — merging cognitive psychology with process control.

Cognitive Load: Miller's 7±2 meets Shannon's channel capacity.
Attention Decay: Mackworth (1948) vigilance decrement applied to SPC monitoring.
Trust Calibration: Lee & See (2004) automation trust model for alarm management.

These models predict WHEN an operator will miss a signal based on
their cognitive state, not just WHETHER a signal exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CognitiveLoadState:
    """Operator cognitive load assessment."""

    load_score: float = 0.0  # 0-1, fraction of cognitive capacity used
    capacity_remaining: float = 1.0  # 1 - load_score
    n_active_alarms: int = 0
    n_active_charts: int = 0
    n_recent_decisions: int = 0  # decisions in last 30 min
    attention_quality: float = 1.0  # modified by fatigue
    predicted_miss_rate: float = 0.0  # P(miss next real signal)
    recommendation: str = ""  # "normal", "reduce_displays", "escalate", "break_needed"


@dataclass
class AttentionState:
    """Operator attention level based on time-on-task."""

    minutes_on_task: float = 0.0
    vigilance: float = 1.0  # 1.0 = fully alert, decays over time
    detection_probability: float = 1.0  # adjusted P(detect | signal present)
    recommended_break: bool = False
    shift_phase: str = ""  # "fresh", "engaged", "fatigued", "critical"


@dataclass
class TrustState:
    """Operator-system trust level."""

    trust: float = 0.7  # 0-1, calibrated by hit/miss history
    n_true_alarms: int = 0
    n_false_alarms: int = 0
    n_missed_detections: int = 0
    n_correct_passes: int = 0
    false_alarm_rate: float = 0.0
    miss_rate: float = 0.0
    compliance_probability: float = 1.0  # P(operator acts on alarm)
    recommendation: str = ""


def cognitive_load(
    n_active_alarms: int = 0,
    n_active_charts: int = 0,
    n_recent_decisions: int = 0,
    attention_quality: float = 1.0,
    alarm_weights: list[float] | None = None,
) -> CognitiveLoadState:
    """Estimate operator cognitive load.

    Based on Miller (1956) — humans can track 7±2 independent items.
    Each active alarm, chart, and recent decision consumes capacity.
    Attention quality (from vigilance model) degrades effective capacity.

    Args:
        n_active_alarms: Currently active alarm conditions.
        n_active_charts: Charts being monitored simultaneously.
        n_recent_decisions: Decisions made in last 30 minutes.
        attention_quality: 0-1, from attention_decay model.
        alarm_weights: Per-alarm cognitive weight (default 1.0 each).
    """
    # Miller's capacity: 7 items, degraded by fatigue
    capacity = 7 * attention_quality

    # Weighted alarm load
    if alarm_weights:
        alarm_load = sum(alarm_weights)
    else:
        alarm_load = n_active_alarms * 1.0

    # Charts contribute ~0.5 items each (monitoring < active processing)
    chart_load = n_active_charts * 0.5

    # Recent decisions consume capacity (decision fatigue, Baumeister 1998)
    decision_load = min(n_recent_decisions * 0.3, 3.0)

    total_load = alarm_load + chart_load + decision_load
    load_score = min(1.0, total_load / capacity) if capacity > 0 else 1.0
    remaining = max(0, 1 - load_score)

    # Predicted miss rate: exponential increase above 70% load
    if load_score < 0.7:
        miss_rate = 0.02  # baseline 2%
    elif load_score < 0.85:
        miss_rate = 0.02 + (load_score - 0.7) * 0.6  # rapid increase
    else:
        miss_rate = min(0.5, 0.11 + (load_score - 0.85) * 2.6)  # approaching 50%

    # Recommendations
    if load_score > 0.85:
        rec = "escalate"
    elif load_score > 0.7:
        rec = "reduce_displays"
    elif attention_quality < 0.6:
        rec = "break_needed"
    else:
        rec = "normal"

    return CognitiveLoadState(
        load_score=load_score,
        capacity_remaining=remaining,
        n_active_alarms=n_active_alarms,
        n_active_charts=n_active_charts,
        n_recent_decisions=n_recent_decisions,
        attention_quality=attention_quality,
        predicted_miss_rate=miss_rate,
        recommendation=rec,
    )


def attention_decay(
    minutes_on_task: float,
    break_minutes_ago: float | None = None,
    shift_length_hours: float = 8.0,
) -> AttentionState:
    """Model operator vigilance decrement over shift.

    Based on Mackworth (1948) clock test: detection probability drops
    10-15% in first 30 minutes, stabilizes, then drops again after
    ~2 hours. Recovery occurs after breaks.

    The model: V(t) = V_base × decay(t) × recovery(break)

    Args:
        minutes_on_task: Minutes since shift start or last major break.
        break_minutes_ago: Minutes since last break (None = no break taken).
        shift_length_hours: Total shift length.
    """
    # Mackworth decay: exponential drop in first 30 min, slower after
    # V(t) = 0.85 + 0.15 × exp(-t/20) for initial period
    # Then gradual decline: V(t) = V_30 × (1 - 0.001 × (t-30))
    if minutes_on_task <= 30:
        vigilance = 0.85 + 0.15 * math.exp(-minutes_on_task / 20)
    else:
        v_30 = 0.85 + 0.15 * math.exp(-30 / 20)
        vigilance = v_30 * (1 - 0.001 * (minutes_on_task - 30))

    # Break recovery: partial restoration
    if break_minutes_ago is not None and break_minutes_ago < 60:
        recovery = 0.3 * math.exp(-break_minutes_ago / 15)  # 30% boost, decaying
        vigilance = min(1.0, vigilance + recovery)

    # End-of-shift fatigue
    shift_fraction = minutes_on_task / (shift_length_hours * 60)
    if shift_fraction > 0.75:
        vigilance *= max(0.7, 1.0 - (shift_fraction - 0.75) * 0.8)

    vigilance = max(0.3, min(1.0, vigilance))

    # Detection probability adjusted by vigilance
    # Base detection ≈ 0.95, reduced by (1 - vigilance)
    detection = 0.95 * vigilance

    # Shift phase
    if minutes_on_task < 30:
        phase = "fresh"
    elif minutes_on_task < 120:
        phase = "engaged"
    elif minutes_on_task < shift_length_hours * 60 * 0.75:
        phase = "fatigued"
    else:
        phase = "critical"

    return AttentionState(
        minutes_on_task=minutes_on_task,
        vigilance=vigilance,
        detection_probability=detection,
        recommended_break=vigilance < 0.7,
        shift_phase=phase,
    )


def trust_calibration(
    true_alarms: int = 0,
    false_alarms: int = 0,
    missed_detections: int = 0,
    correct_passes: int = 0,
    base_trust: float = 0.7,
) -> TrustState:
    """Operator-system trust calibration.

    Based on Lee & See (2004) automation trust model.
    Trust increases with true alarms and correct passes.
    Trust decreases with false alarms and missed detections.
    Compliance probability (will operator actually respond) tracks trust.

    Args:
        true_alarms: System alarmed, real problem existed (hit).
        false_alarms: System alarmed, nothing wrong (cry wolf).
        missed_detections: Real problem, system didn't alarm (miss).
        correct_passes: No alarm, no problem (correct rejection).
        base_trust: Starting trust level.
    """
    total = true_alarms + false_alarms + missed_detections + correct_passes
    if total == 0:
        return TrustState(trust=base_trust, compliance_probability=base_trust)

    # Sensitivity and specificity
    tp = true_alarms
    fp = false_alarms
    fn = missed_detections
    tn = correct_passes

    # False alarm rate
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    # Miss rate
    mr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Trust model: trust = f(sensitivity, specificity)
    # Sensitivity = P(alarm | fault)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.5
    # Specificity = P(no alarm | no fault)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.5

    # Trust is geometric mean of sensitivity and specificity
    # (both matter — system must catch faults AND not cry wolf)
    trust = math.sqrt(sensitivity * specificity)

    # Compliance probability: operators comply less when trust is low
    # Wickens (2000): P(comply) ≈ trust^0.7 (sublinear — distrust is stickier)
    compliance = trust ** 0.7

    # Recommendations
    if far > 0.3:
        rec = "reduce_sensitivity"  # too many false alarms → operator ignores
    elif mr > 0.2:
        rec = "increase_sensitivity"  # missing too many real signals
    elif trust < 0.5:
        rec = "rebuild_trust"  # operator has lost confidence in system
    elif compliance < 0.6:
        rec = "intervention_needed"  # operator may not respond to next alarm
    else:
        rec = "calibrated"

    return TrustState(
        trust=trust,
        n_true_alarms=true_alarms,
        n_false_alarms=false_alarms,
        n_missed_detections=missed_detections,
        n_correct_passes=correct_passes,
        false_alarm_rate=far,
        miss_rate=mr,
        compliance_probability=compliance,
        recommendation=rec,
    )
