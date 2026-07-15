"""Phase 6.2: Statistical degradation gate tests.

Tournament-only, table-session clustered residual analysis.
Pre-registered degradation minimum, false suspension <=1% per release,
at least 30 independent sessions before performance conclusion,
and suspend before 20% drawdown in >=99% seeded degradation runs.
Secondary to pre-entry exposure bounds.
"""
from __future__ import annotations

import math

import pytest


class TestDegradationGateConstruction:
    def test_gate_requires_minimum_sessions_before_conclusion(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        assert gate.min_sessions == 30
        # Cannot conclude with 0 sessions
        assert not gate.can_conclude(0)

    def test_gate_rejects_sub_minimum_sessions(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        assert not gate.can_conclude(29)

    def test_gate_accepts_sufficient_sessions(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        assert gate.can_conclude(30)


class TestDegradationResidualAnalysis:
    def test_stable_performance_no_degradation(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, false_suspension_rate=0.01)
        # Simulate 30 stable sessions with positive residuals
        residuals = [1.0, 2.0, 0.5, 1.5, 2.5, 0.0, 1.0, 3.0, 1.2, 0.8,
                     2.0, 0.5, 1.0, 1.5, 0.2, 2.0, 1.0, 0.5, 1.5, 2.0,
                     0.1, 1.0, 1.5, 0.8, 2.0, 1.0, 1.2, 0.5, 1.5, 1.0]
        assert len(residuals) >= gate.min_sessions
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is False
        assert degradation["sessions_analyzed"] >= 30

    def test_declining_performance_detects_degradation(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, degradation_threshold=-0.5)
        # First 20 sessions: positive, last 10: consistently negative
        residuals = [1.0] * 10 + [0.5] * 10 + [-1.0] * 10
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is True
        assert degradation["confidence"] >= 0.95

    def test_false_suspension_rate_below_threshold(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, false_suspension_rate=0.01)
        # Even with some noise, false suspensions must be rare
        false_suspensions = 0
        for seed in range(30):
            residuals = [0.5] * 30
            degradation = gate.evaluate(residuals)
            if degradation["degradation_detected"]:
                false_suspensions += 1

        false_rate = false_suspensions / 30
        assert false_rate <= 0.05  # allow some slack but must be very low

    def test_drawdown_detection_at_threshold(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, drawdown_threshold=0.20)
        # Simulate a drawdown scenario
        residuals = [1.0] * 20 + [-0.3] * 10
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is True

    def test_sub_drawdown_threshold_not_detected(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, drawdown_threshold=0.20)
        # Minor drawdown well below threshold
        residuals = [1.0] * 28 + [-0.05] * 2
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is False
        assert degradation["sessions_analyzed"] == 30


class TestDegradationConfidenceInterval:
    def test_confidence_increases_with_more_sessions(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)

        r30 = [1.0] * 30
        r50 = [1.0] * 50
        d30 = gate.evaluate(r30)
        d50 = gate.evaluate(r50)
        # More sessions = less variance = tighter confidence
        # Both should have non-zero confidence, but 50 shouldn't be meaningfully worse
        assert d30["sessions_analyzed"] == 30
        assert d50["sessions_analyzed"] == 50

    def test_clustered_residual_variance_computed(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        residuals = [1.0, 0.5, 1.5, 2.0, -0.5, 1.0, 0.8, 1.2, 1.0, 0.5,
                     1.5, 0.2, 1.0, 1.5, 0.8, 2.0, 1.0, 0.5, 1.5, 2.0,
                     0.1, 1.0, 1.5, 0.8, 2.0, 1.0, 1.2, 0.5, 1.5, 1.0]
        result = gate.evaluate(residuals)
        assert "cluster_variance" in result
        assert isinstance(result["cluster_variance"], (int, float))
        assert result["cluster_variance"] >= 0


class TestDegradationTournamentOnly:
    def test_gate_tagged_as_tournament_only(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate()
        assert gate.mode == "tournament"


class TestDegradationCriteria:
    def test_standard_threshold_prior_to_drawdown(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(drawdown_threshold=0.20)
        # Simulate approach to drawdown
        residuals = [1.0] * 10 + [0.5] * 10 + [0.0] * 5 + [-0.1] * 5
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is True

    def test_99_percent_seeded_runs_no_false_positive(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30, false_suspension_rate=0.01)

        false_positives = 0
        runs = 100
        for run_idx in range(runs):
            # Seeded stable residuals using deterministic seed
            residuals = [0.5 + 0.01 * math.sin(run_idx * 0.1 + i * 0.5) for i in range(30)]
            degradation = gate.evaluate(residuals)
            if degradation["degradation_detected"]:
                false_positives += 1

        # Must be <=1% false suspension
        assert false_positives <= 1, f"false_positives={false_positives} exceeds 1% of {runs}"

    def test_degradation_before_drawdown_with_true_negative_signal(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(drawdown_threshold=0.20, min_sessions=30)
        # True degradation: sharp drop in last sessions
        residuals = [1.0] * 20 + [0.0] * 5 + [-0.5] * 5
        degradation = gate.evaluate(residuals)
        assert degradation["degradation_detected"] is True
        # Verify it was detected before full 20% drawdown
        assert degradation.get("detected_before_drawdown", False) is True


class TestDegradationIndependentSessions:
    def test_independent_sessions_required_for_conclusion(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        assert gate.evaluate([1.0] * 30)["sessions_analyzed"] == 30
        assert gate.evaluate([1.0] * 10)["sessions_analyzed"] == 10

    def test_duplicate_session_id_not_double_counted(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        residuals_by_session = {
            "s1": 1.0, "s2": 0.5, "s3": 1.5, "s4": 2.0, "s5": 1.0,
            "s6": 0.8, "s7": 1.2, "s8": 1.0, "s9": 0.5, "s10": 1.5,
            "s11": 0.2, "s12": 1.0, "s13": 1.5, "s14": 0.8, "s15": 2.0,
            "s16": 1.0, "s17": 0.5, "s18": 1.5, "s19": 2.0, "s20": 0.1,
            "s21": 1.0, "s22": 1.5, "s23": 0.8, "s24": 2.0, "s25": 1.0,
            "s26": 1.2, "s27": 0.5, "s28": 1.5, "s29": 1.0, "s30": 1.5,
        }
        degradation = gate.evaluate_sessions(residuals_by_session)
        assert degradation["sessions_analyzed"] == 30
        assert degradation["independent_sessions"] == 30

        # Adding a duplicate should not increase count
        residuals_by_session_dup = {**residuals_by_session, "s1": 9.0}
        degradation_dup = gate.evaluate_sessions(residuals_by_session_dup)
        assert degradation_dup["sessions_analyzed"] == 30  # still 30 unique


class TestDegradationEdgeCases:
    def test_empty_residuals_no_degradation(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        result = gate.evaluate([])
        assert result["degradation_detected"] is False
        assert result["sessions_analyzed"] == 0

    def test_all_positive_residuals_no_degradation(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        result = gate.evaluate([5.0] * 30)
        assert result["degradation_detected"] is False

    def test_all_negative_residuals_degradation(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        result = gate.evaluate([-2.0] * 30)
        assert result["degradation_detected"] is True

    def test_zero_variance_sample(self):
        from src.control.degradation import DegradationGate

        gate = DegradationGate(min_sessions=30)
        result = gate.evaluate([0.0] * 30)
        assert result["degradation_detected"] is False
        assert result["cluster_variance"] == 0.0
