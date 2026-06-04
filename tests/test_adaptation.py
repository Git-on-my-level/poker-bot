"""Tests for the adaptation pipeline — drift_detector and param_sweeper."""

import json
import os
import tempfile
from pathlib import Path

import pytest
import yaml

# ── Drift Detector Tests ─────────────────────────────────────────────────


class TestDriftDetector:
    """Test DriftDetector core functionality."""

    def _make_detector(self, tmp_path, **kwargs):
        """Create a DriftDetector with a temp history file."""
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        return DriftDetector(history_path=history, **kwargs)

    # ── Basic recording ──────────────────────────────────────────────

    def test_record_delta_increments_count(self, tmp_path):
        det = self._make_detector(tmp_path)
        assert det.total_observations == 0

        det.record_delta(2.5)
        assert det.total_observations == 1

        det.record_delta(-1.0)
        assert det.total_observations == 2

    def test_record_delta_updates_windows(self, tmp_path):
        det = self._make_detector(tmp_path)
        det.record_delta(1.0)
        det.record_delta(2.0)
        det.record_delta(3.0)

        assert det.short_window_size == 3
        assert det.medium_window_size == 3

    def test_short_window_respects_maxlen(self, tmp_path):
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(window_short=5, history_path=history)
        for i in range(10):
            det.record_delta(float(i * 10))

        assert det.short_window_size == 5
        assert det.medium_window_size == 10

    def test_medium_window_respects_maxlen(self, tmp_path):
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(window_medium=3, history_path=history)
        for i in range(10):
            det.record_delta(float(i * 10))

        assert det.medium_window_size == 3

    def test_backward_compat_record(self, tmp_path):
        """record() still works as alias for record_delta()."""
        det = self._make_detector(tmp_path)
        det.record(350.0)
        assert det.total_observations == 1

    def test_record_hand_results_bulk(self, tmp_path):
        """Bulk-record multiple deltas."""
        det = self._make_detector(tmp_path)
        det.record_hand_results([1.0, -2.0, 3.0, -0.5, 1.5])
        assert det.total_observations == 5

    # ── Rolling averages ─────────────────────────────────────────────

    def test_check_drift_no_data(self, tmp_path):
        det = self._make_detector(tmp_path)
        alert = det.check_drift()

        assert not alert.drift_detected
        assert alert.recent_50 == 0.0
        assert alert.recent_200 == 0.0
        assert alert.all_time == 0.0

    def test_check_drift_stable_performance(self, tmp_path):
        det = self._make_detector(tmp_path)
        for _ in range(20):
            det.record_delta(2.0)  # winning 2bb per hand

        alert = det.check_drift()
        assert not alert.negative_drift
        assert abs(alert.recent_50 - 2.0) < 0.01
        assert abs(alert.recent_200 - 2.0) < 0.01
        assert abs(alert.all_time - 2.0) < 0.01

    def test_check_drift_detects_negative_drift_after_consecutive(self, tmp_path):
        """Drift requires 2+ consecutive checks with drift signal."""
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(
            drift_factor=0.70,
            window_medium=20,
            min_consecutive_checks=2,
            history_path=history,
        )
        # Strong all-time baseline
        for _ in range(30):
            det.record_delta(5.0)

        # Recent hands drop significantly
        for _ in range(20):
            det.record_delta(-3.0)

        # First check — drift signal but not yet consecutive threshold
        alert1 = det.check_drift()
        # Should have drift signal (raw) but may not alert yet
        assert alert1.consecutive_drift_checks >= 1

        # Second check — now consecutive threshold met
        alert2 = det.check_drift()
        assert alert2.drift_detected
        assert alert2.negative_drift

    def test_check_drift_no_false_positive_small_sample(self, tmp_path):
        """Drift requires at least 10 observations in medium window."""
        det = self._make_detector(tmp_path)
        for _ in range(5):
            det.record_delta(50.0)
        det.record_delta(-100.0)

        alert = det.check_drift()
        assert not alert.negative_drift

    # ── Consecutive check gating ──────────────────────────────────────

    def test_consecutive_check_resets_on_no_drift(self, tmp_path):
        """If drift signal disappears, consecutive counter resets."""
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(
            drift_factor=0.70,
            window_medium=10,
            min_consecutive_checks=3,
            history_path=history,
        )
        # Good results
        for _ in range(10):
            det.record_delta(5.0)

        # Check — no drift
        alert = det.check_drift()
        assert not alert.drift_detected
        assert det.consecutive_drift_count == 0

        # Add bad results
        for _ in range(10):
            det.record_delta(-10.0)

        # First check with drift signal
        alert = det.check_drift()
        assert alert.consecutive_drift_checks == 1

        # Add good results again
        for _ in range(10):
            det.record_delta(5.0)

        # Counter should reset
        alert = det.check_drift()
        assert not alert.drift_detected
        assert det.consecutive_drift_count == 0

    def test_reset_consecutive_count(self, tmp_path):
        det = self._make_detector(tmp_path, min_consecutive_checks=2)
        det._consecutive_drift_count = 5
        det.reset_consecutive_count()
        assert det.consecutive_drift_count == 0

    # ── Drift factor 0.70 ───────────────────────────────────────────

    def test_drift_factor_is_070_by_default(self, tmp_path):
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(history_path=history)
        stats = det.get_stats()
        assert stats["drift_factor"] == 0.70

    # ── Margin check ─────────────────────────────────────────────────

    def test_margin_warning_when_close_to_cutoff(self, tmp_path):
        det = self._make_detector(tmp_path, margin_threshold=50.0)
        det.record_delta(21.2)  # only 21.2 above cutoff

        alert = det.check_drift(top25_cutoff=318.8)
        # Margin warning requires consecutive checks too
        # First check might not alert
        alert2 = det.check_drift(top25_cutoff=318.8)
        assert alert2.margin_warning
        assert alert2.margin is not None
        assert alert2.margin < 50.0

    def test_no_margin_warning_when_safe(self, tmp_path):
        det = self._make_detector(tmp_path, margin_threshold=50.0)
        det.record_delta(500.0)

        alert = det.check_drift(top25_cutoff=318.8)
        assert not alert.margin_warning

    def test_margin_skipped_when_no_cutoff(self, tmp_path):
        det = self._make_detector(tmp_path)
        det.record_delta(2.0)

        alert = det.check_drift(top25_cutoff=None)
        assert not alert.margin_warning
        assert alert.top25_cutoff is None

    # ── should_trigger_retuning ──────────────────────────────────────

    def test_trigger_retuning_on_drift(self, tmp_path):
        from src.adaptation.drift_detector import DriftDetector

        history = tmp_path / "drift_history.json"
        det = DriftDetector(
            window_medium=20,
            min_consecutive_checks=2,
            history_path=history,
        )
        for _ in range(30):
            det.record_delta(5.0)
        for _ in range(20):
            det.record_delta(-5.0)

        # First check builds consecutive count
        det.check_drift()
        # Second check triggers
        assert det.should_trigger_retuning()

    def test_no_retuning_when_stable(self, tmp_path):
        det = self._make_detector(tmp_path)
        for _ in range(20):
            det.record_delta(2.0)

        assert not det.should_trigger_retuning(top25_cutoff=318.8)

    # ── Persistence (atomic writes) ─────────────────────────────────

    def test_persistence_across_instances(self, tmp_path):
        history = tmp_path / "drift_history.json"

        from src.adaptation.drift_detector import DriftDetector

        det1 = DriftDetector(history_path=history)
        det1.record_delta(3.0)
        det1.record_delta(3.5)

        det2 = DriftDetector(history_path=history)
        assert det2.total_observations == 2
        alert = det2.check_drift()
        assert abs(alert.all_time - 3.25) < 0.01

    def test_persistence_consecutive_count(self, tmp_path):
        """Consecutive drift count should persist across instances."""
        history = tmp_path / "drift_history.json"
        from src.adaptation.drift_detector import DriftDetector

        det1 = DriftDetector(history_path=history)
        det1._consecutive_drift_count = 3
        det1.record_delta(1.0)  # triggers save

        det2 = DriftDetector(history_path=history)
        assert det2.consecutive_drift_count == 3

    def test_clear_history(self, tmp_path):
        history = tmp_path / "drift_history.json"
        from src.adaptation.drift_detector import DriftDetector

        det = DriftDetector(history_path=history)
        det.record_delta(3.5)
        det.record_delta(4.0)
        assert det.total_observations == 2

        det.clear_history()
        assert det.total_observations == 0
        assert not history.exists()

    # ── get_stats ────────────────────────────────────────────────────

    def test_get_stats(self, tmp_path):
        det = self._make_detector(tmp_path)
        for i in range(10):
            det.record_delta(float(3 + i * 0.1))

        stats = det.get_stats()
        assert stats["total_observations"] == 10
        assert "short_window" in stats
        assert "medium_window" in stats
        assert stats["short_window"]["size"] == 10
        assert stats["drift_factor"] == 0.70
        assert stats["min_consecutive_checks"] == 2

    # ── DriftAlert string ────────────────────────────────────────────

    def test_drift_alert_str_negative(self, tmp_path):
        from src.adaptation.drift_detector import DriftAlert

        alert = DriftAlert(
            drift_detected=True,
            negative_drift=True,
            recent_200=1.0,
            all_time=5.0,
            consecutive_drift_checks=2,
        )
        text = str(alert)
        assert "NEGATIVE DRIFT" in text

    def test_drift_alert_str_margin(self, tmp_path):
        from src.adaptation.drift_detector import DriftAlert

        alert = DriftAlert(
            drift_detected=True,
            margin_warning=True,
            margin=30.0,
            top25_cutoff=318.8,
        )
        text = str(alert)
        assert "MARGIN WARNING" in text

    def test_drift_alert_str_no_drift(self, tmp_path):
        from src.adaptation.drift_detector import DriftAlert

        alert = DriftAlert(drift_detected=False)
        assert "No drift detected" in str(alert)


# ── Param Sweeper Tests ──────────────────────────────────────────────────


class TestParamSweeper:
    """Test ParamSweeper config generation."""

    @pytest.fixture
    def base_config_path(self, tmp_path):
        """Create a temporary strategy_profile.yaml for testing."""
        config = {
            "version": "v1-exploit-aggressive",
            "description": "test config",
            "equity": {
                "mc_simulations": 300,
                "all_in_threshold": 0.82,
                "value_bet_threshold": 0.65,
                "call_threshold": 0.40,
                "bluff_threshold": 0.25,
            },
            "postflop": {
                "cbet_freq": {"dry": 0.75, "wet": 0.45},
                "sizing": {"jam_spr_threshold": 3.0},
            },
            "panel_exploits": {
                "default_station": {
                    "value_sizing_multiplier": 1.5,
                    "bluff_freq_modifier": 0.5,
                    "river_overbet_freq": 0.40,
                },
            },
        }
        path = tmp_path / "strategy_profile.yaml"
        with path.open("w") as f:
            yaml.dump(config, f)
        return path

    def _make_sweeper(self, base_config_path, params=None, max_variants=50):
        from src.adaptation.param_sweeper import ParamSweeper, SweepParam

        if params is None:
            params = [
                SweepParam(path="equity.all_in_threshold", low=0.78, high=0.90, steps=3),
                SweepParam(path="equity.call_threshold", low=0.30, high=0.50, steps=3),
            ]
        return ParamSweeper(
            base_config_path=base_config_path,
            sweep_params=params,
            max_variants=max_variants,
        )

    def test_sweep_param_get_values_range(self):
        from src.adaptation.param_sweeper import SweepParam
        p = SweepParam(path="x.y", low=0.5, high=1.0, steps=3)
        assert p.get_values() == [0.5, 0.75, 1.0]

    def test_sweep_param_get_values_explicit(self):
        from src.adaptation.param_sweeper import SweepParam
        p = SweepParam(path="x.y", values=[0.8, 0.82, 0.85])
        assert p.get_values() == [0.8, 0.82, 0.85]

    def test_oat_sweep_generates_variants(self, base_config_path):
        sweeper = self._make_sweeper(base_config_path)
        variants = sweeper.generate_sweep(mode="oat")
        assert len(variants) > 0

    def test_grid_sweep_cartesian_product(self, base_config_path):
        from src.adaptation.param_sweeper import SweepParam
        params = [
            SweepParam(path="equity.all_in_threshold", low=0.80, high=0.84, steps=2),
            SweepParam(path="equity.call_threshold", low=0.35, high=0.45, steps=2),
        ]
        sweeper = self._make_sweeper(base_config_path, params=params)
        variants = sweeper.generate_sweep(mode="grid")
        assert len(variants) == 4

    def test_invalid_mode_raises(self, base_config_path):
        sweeper = self._make_sweeper(base_config_path)
        with pytest.raises(ValueError, match="Invalid sweep mode"):
            sweeper.generate_sweep(mode="random")

    def test_write_variant(self, base_config_path, tmp_path):
        sweeper = self._make_sweeper(base_config_path)
        variants = sweeper.generate_sweep(mode="oat")
        if not variants:
            pytest.skip("No variants generated")
        out = tmp_path / "test-variant.yaml"
        path = sweeper.write_variant(variants[0], out)
        assert path.exists()
