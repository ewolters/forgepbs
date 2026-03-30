"""Tests for ForgePBS — core, charts, capability, health, experimental."""

import numpy as np

from forgepbs.core.posterior import NormalGammaPosterior
from forgepbs.charts.belief import BeliefChart
from forgepbs.charts.edetector import EDetector
from forgepbs.charts.adaptive import AdaptiveControlLimits
from forgepbs.capability.bayesian_cpk import bayesian_cpk, cpk_trajectory, taguchi_loss
from forgepbs.health.fusion import chart_genealogy, multi_stream_health, probabilistic_alarm
from forgepbs.experimental.cognitive import attention_decay, cognitive_load, trust_calibration
from forgepbs.experimental.reaction import (
    ReactionEvent, build_reaction_profile, loop_stability,
)
from forgepbs.experimental.information import (
    chart_mutual_information, compare_charts, decompose_drift,
)


class TestNormalGammaPosterior:
    def test_update_converges(self):
        post = NormalGammaPosterior(mu=0, kappa=0.01, alpha=0.01, beta=0.01)
        rng = np.random.default_rng(42)
        data = rng.normal(50, 2, 200)
        post.update(data)
        assert abs(post.mu - 50) < 1
        assert abs(post.std_estimate - 2) < 0.5

    def test_streaming_matches_batch(self):
        batch = NormalGammaPosterior(mu=0, kappa=0.01, alpha=0.01, beta=0.01)
        stream = NormalGammaPosterior(mu=0, kappa=0.01, alpha=0.01, beta=0.01)
        data = [50.1, 49.8, 50.3, 49.9, 50.0]
        batch.update(data)
        for x in data:
            stream.update_single(x)
        assert abs(batch.mu - stream.mu) < 0.1

    def test_predictive_interval(self):
        post = NormalGammaPosterior(mu=50, kappa=100, alpha=50, beta=200)
        lo, hi = post.predictive_interval(0.95)
        assert lo < 50 < hi

    def test_discount(self):
        post = NormalGammaPosterior(mu=50, kappa=100, alpha=50, beta=200)
        discounted = post.discount(0.5)
        assert discounted.kappa < post.kappa
        assert discounted.mu == post.mu  # mean preserved


class TestBeliefChart:
    def test_detects_shift(self):
        rng = np.random.default_rng(42)
        data = np.concatenate([rng.normal(50, 1, 80), rng.normal(54, 1, 80)])
        prior = NormalGammaPosterior(mu=50, kappa=10, alpha=10, beta=10)
        chart = BeliefChart(hazard_rate=1/30, signal_threshold=0.2, prior=prior)
        points = chart.process_batch(data)
        # Regime mean should shift — MAP run length should reset near index 80
        late_means = [p.regime_mean for p in points[100:]]
        assert max(late_means) > 52  # detected the new regime's higher mean

    def test_stable_process_no_signal(self):
        rng = np.random.default_rng(42)
        data = rng.normal(50, 1, 100)
        chart = BeliefChart(hazard_rate=1/200, signal_threshold=0.5)
        chart.process_batch(data)
        # Stable process — few or no signals
        assert len(chart.changepoints) <= 2

    def test_robustness_mode(self):
        chart = BeliefChart(beta_robustness=0.1)
        rng = np.random.default_rng(42)
        data = rng.normal(50, 1, 50)
        data[25] = 100  # outlier
        chart.process_batch(data)
        # Should not be destabilized by single outlier
        assert len(chart.points) == 50


class TestEDetector:
    def test_detects_shift(self):
        det = EDetector(mu_0=50, bounds=(46, 54), alpha=0.05)
        rng = np.random.default_rng(42)
        data = np.concatenate([rng.normal(50, 1, 50), rng.normal(53, 1, 50)])
        det.process_batch(data)
        # E-value should grow after shift
        max_e = max(p.log_e_upper for p in det.points[50:])
        assert max_e > 1.0  # substantial evidence

    def test_stable_no_alert(self):
        det = EDetector(mu_0=50, bounds=(40, 60))
        rng = np.random.default_rng(42)
        data = rng.normal(50, 1, 100)
        det.process_batch(data)
        alerts = [p for p in det.points if p.alert]
        assert len(alerts) <= 2


class TestAdaptiveLimits:
    def test_limits_narrow(self):
        chart = AdaptiveControlLimits()
        rng = np.random.default_rng(42)
        data = rng.normal(50, 1, 100)
        chart.process_batch(data)
        early_width = chart.points[5].width
        late_width = chart.points[95].width
        assert late_width < early_width  # limits narrow with evidence


class TestBayesianCpk:
    def test_capable_process(self):
        post = NormalGammaPosterior(mu=50, kappa=100, alpha=50, beta=200)
        result = bayesian_cpk(post, lsl=40, usl=60)
        assert result.median > 1.0
        assert result.p_above_133 > 0.3

    def test_incapable_process(self):
        post = NormalGammaPosterior(mu=50, kappa=100, alpha=50, beta=5000)
        result = bayesian_cpk(post, lsl=40, usl=60)
        assert result.median < 1.0

    def test_trajectory(self):
        rng = np.random.default_rng(42)
        data = rng.normal(50, 2, 80).tolist()
        result = cpk_trajectory(data, lsl=40, usl=60, window=20)
        assert len(result.points) > 0

    def test_taguchi_loss(self):
        post = NormalGammaPosterior(mu=51, kappa=100, alpha=50, beta=200)
        result = taguchi_loss(post, target=50, cost_at_spec=100, tolerance=10)
        assert result.expected_loss > 0
        assert result.bias_component > 0  # mean is off target


class TestHealthFusion:
    def test_healthy(self):
        streams = {"spc": 0.95, "cpk": 0.90, "gage": 0.98, "trend": 0.92}
        result = multi_stream_health(streams)
        assert result.score > 0.9

    def test_one_bad_stream(self):
        streams = {"spc": 0.95, "cpk": 0.2, "gage": 0.98}
        result = multi_stream_health(streams)
        assert result.score < 0.7  # one bad stream drags score down
        assert result.primary_driver == "cpk"

    def test_alarm_investigate(self):
        result = probabilistic_alarm(shift_probability=0.8, cost_miss=100, cost_false_alarm=10)
        assert result.action == "investigate"

    def test_alarm_ignore(self):
        result = probabilistic_alarm(shift_probability=0.05, cost_miss=100, cost_false_alarm=10)
        assert result.action == "ignore"

    def test_genealogy(self):
        parent = NormalGammaPosterior(mu=50, kappa=100, alpha=50, beta=200)
        result = chart_genealogy([parent], transfer_factors=[0.3])
        assert result.child_prior.mu == 50
        assert result.child_prior.kappa < parent.kappa


class TestCognitiveLoad:
    def test_normal(self):
        result = cognitive_load(n_active_alarms=1, n_active_charts=3)
        assert result.recommendation == "normal"
        assert result.predicted_miss_rate < 0.1

    def test_overloaded(self):
        result = cognitive_load(n_active_alarms=5, n_active_charts=8, n_recent_decisions=10)
        assert result.load_score > 0.7
        assert result.predicted_miss_rate > 0.05

    def test_attention_fresh(self):
        result = attention_decay(minutes_on_task=10)
        assert result.vigilance > 0.9
        assert result.shift_phase == "fresh"

    def test_attention_fatigued(self):
        result = attention_decay(minutes_on_task=300)
        assert result.vigilance < 0.85
        assert result.shift_phase in ("fatigued", "critical")

    def test_trust_good(self):
        result = trust_calibration(true_alarms=20, false_alarms=2, missed_detections=1, correct_passes=77)
        assert result.trust > 0.8
        assert result.recommendation == "calibrated"

    def test_trust_cry_wolf(self):
        result = trust_calibration(true_alarms=2, false_alarms=40, missed_detections=0, correct_passes=58)
        assert result.false_alarm_rate > 0.3
        assert result.recommendation == "reduce_sensitivity"


class TestReaction:
    def test_calibrated_operator(self):
        events = [
            ReactionEvent(timestamp=i, signal_magnitude=2.0, reaction_delay=5,
                          adjustment_magnitude=0.8, operator_id="op1")
            for i in range(20)
        ]
        profile = build_reaction_profile(events)
        assert profile.classification == "calibrated"
        assert profile.tamper_score < 0.3

    def test_over_reactive(self):
        events = [
            ReactionEvent(timestamp=i, signal_magnitude=1.0, reaction_delay=1,
                          adjustment_magnitude=2.0, operator_id="op2")
            for i in range(20)
        ]
        profile = build_reaction_profile(events)
        assert profile.classification == "over-reactive"
        assert profile.tamper_score > 0.5

    def test_loop_stable(self):
        result = loop_stability(reaction_gain=0.3, reaction_delay=5)
        assert result.is_stable
        assert result.tampering_risk in ("none", "low")

    def test_loop_unstable(self):
        result = loop_stability(reaction_gain=2.0, reaction_delay=1)
        assert result.tampering_risk in ("moderate", "high")


class TestInformation:
    def test_mi_increases_with_shift(self):
        mi_small = chart_mutual_information(delta=0.5, sigma=1.0)
        mi_large = chart_mutual_information(delta=2.0, sigma=1.0)
        assert mi_large.mi_per_sample > mi_small.mi_per_sample

    def test_chart_comparison(self):
        result = compare_charts(delta=1.0, sigma=1.0)
        assert len(result.scores) >= 3
        assert result.recommended != ""

    def test_drift_location(self):
        rng = np.random.default_rng(42)
        before = rng.normal(50, 1, 100)
        after = rng.normal(52, 1, 100)  # mean shift
        result = decompose_drift(before, after)
        assert result.dominant_component == "location"
        assert result.location_shift > result.scale_change

    def test_drift_scale(self):
        rng = np.random.default_rng(42)
        before = rng.normal(50, 1, 100)
        after = rng.normal(50, 3, 100)  # variance increase
        result = decompose_drift(before, after)
        assert result.scale_change > result.location_shift
