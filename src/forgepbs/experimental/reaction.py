"""Reaction Fingerprinting — operator behavior modeling for SPC feedback loops.

EXPERIMENTAL — Frontier 2 (Reaction Plan Stability) meets human factors.

Track how operators respond to signals. Build per-operator reaction profiles.
Identify tampering (overreaction) vs under-reaction patterns. Compute the
loop gain of the human-in-the-loop control system.

This is the Deming funnel experiment, personalized per operator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ReactionEvent:
    """One recorded operator reaction to a signal."""

    timestamp: float  # time of signal (arbitrary units)
    signal_magnitude: float  # how far OOC the signal was
    reaction_delay: float  # time between signal and reaction
    adjustment_magnitude: float  # how much the operator adjusted
    operator_id: str = ""


@dataclass
class ReactionProfile:
    """Per-operator reaction fingerprint."""

    operator_id: str
    n_reactions: int = 0
    avg_delay: float = 0.0
    avg_gain: float = 0.0  # |adjustment| / |signal| — loop gain
    gain_std: float = 0.0
    tamper_score: float = 0.0  # 0=no tampering, 1=severe tampering
    under_react_score: float = 0.0  # 0=responsive, 1=ignores signals
    classification: str = ""  # "calibrated", "over-reactive", "under-reactive", "erratic"
    deming_rule: int = 0  # 0=good, 1-4=matches funnel experiment rule


@dataclass
class LoopStabilityResult:
    """Feedback loop stability analysis."""

    loop_gain: float = 0.0  # effective gain of human-in-the-loop
    is_stable: bool = True  # gain < 1 at critical frequency
    phase_margin_equivalent: float = 0.0  # degrees (180 = marginally unstable)
    tampering_risk: str = ""  # "none", "low", "moderate", "high"
    recommendation: str = ""


def build_reaction_profile(events: list[ReactionEvent]) -> ReactionProfile:
    """Build operator reaction profile from recorded events.

    Args:
        events: List of reaction events for one operator.

    Returns:
        ReactionProfile with behavioral classification.
    """
    if not events:
        return ReactionProfile(operator_id="", classification="insufficient_data")

    operator_id = events[0].operator_id
    n = len(events)

    delays = [e.reaction_delay for e in events]
    gains = [abs(e.adjustment_magnitude) / abs(e.signal_magnitude)
             if abs(e.signal_magnitude) > 0.01 else 0 for e in events]

    avg_delay = float(np.mean(delays))
    avg_gain = float(np.mean(gains))
    gain_std = float(np.std(gains))

    # Tamper score: high gain + low delay = overreaction
    # Deming's funnel rule 2: adjust by negative of error (gain ≈ 1)
    tamper = 0.0
    if avg_gain > 0.8:
        tamper = min(1.0, (avg_gain - 0.8) * 2.5)

    # Under-reaction: low gain or high delay
    under = 0.0
    if avg_gain < 0.2:
        under = min(1.0, (0.2 - avg_gain) * 5)
    if avg_delay > 30:  # 30+ minutes to react
        under = max(under, min(1.0, (avg_delay - 30) / 60))

    # Classification
    if avg_gain > 1.2:
        cls = "over-reactive"
        deming = 2  # funnel rule 2 (compensate)
    elif avg_gain > 0.8 and gain_std > 0.5:
        cls = "erratic"
        deming = 4  # funnel rule 4 (random walk)
    elif avg_gain < 0.15 or avg_delay > 60:
        cls = "under-reactive"
        deming = 0
    else:
        cls = "calibrated"
        deming = 1 if avg_gain < 0.5 else 0  # rule 1 = never adjust (good)

    return ReactionProfile(
        operator_id=operator_id,
        n_reactions=n,
        avg_delay=avg_delay,
        avg_gain=avg_gain,
        gain_std=gain_std,
        tamper_score=tamper,
        under_react_score=under,
        classification=cls,
        deming_rule=deming,
    )


def loop_stability(
    reaction_gain: float,
    reaction_delay: float,
    process_time_constant: float = 10.0,
) -> LoopStabilityResult:
    """Analyze stability of the human-in-the-loop SPC feedback system.

    Models the closed loop: process → chart → operator → reaction → process.
    Uses control theory stability criteria.

    The system is unstable when:
    - Loop gain > 1 at frequencies where phase shift > 180°
    - Human reaction delay adds phase lag that destabilizes

    Args:
        reaction_gain: |adjustment| / |signal| (from reaction profile).
        reaction_delay: Average operator delay (same time units as process).
        process_time_constant: Process response time to an adjustment.
    """
    # Simplified: gain margin = 1/gain, phase margin from delay
    # Critical frequency ≈ 1/(2π × process_time_constant)
    omega_c = 1 / (2 * math.pi * process_time_constant)

    # Phase lag from human delay: φ = ω × delay (in radians)
    phase_lag_rad = omega_c * reaction_delay
    phase_lag_deg = phase_lag_rad * 180 / math.pi

    # Effective loop gain at critical frequency
    # Simplified transfer function: G(s) = K × e^(-delay×s) / (1 + T×s)
    # At ω_c: |G| ≈ K / √(1 + (ω_c × T)²)
    effective_gain = reaction_gain / math.sqrt(1 + (omega_c * process_time_constant) ** 2)

    # Phase margin (distance from instability)
    # Instability at 180° phase shift; delay contributes phase_lag_deg
    phase_margin = 180 - phase_lag_deg

    # Stability classification
    is_stable = effective_gain < 1 and phase_margin > 0

    if effective_gain > 1.5:
        risk = "high"
    elif effective_gain > 1.0:
        risk = "moderate"
    elif effective_gain > 0.7:
        risk = "low"
    else:
        risk = "none"

    if not is_stable:
        rec = "Reduce reaction magnitude or increase delay before acting"
    elif risk == "high":
        rec = "Operator is over-adjusting. Review reaction plan training."
    elif risk == "moderate":
        rec = "Borderline stability. Monitor for process variance increase."
    else:
        rec = "Loop is stable. Reaction plan is appropriate."

    return LoopStabilityResult(
        loop_gain=effective_gain,
        is_stable=is_stable,
        phase_margin_equivalent=phase_margin,
        tampering_risk=risk,
        recommendation=rec,
    )
