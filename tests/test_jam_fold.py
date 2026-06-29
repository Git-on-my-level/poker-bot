"""Tests for the jam-or-fold decision module.

Covers:
1. SPR zone detection (is_jam_fold_zone)
2. Jam threshold computation (compute_jam_threshold)
3. EHS adjustment for draws (adjust_ehs_for_draws)
4. Core jam-or-fold decision logic (jam_or_fold)
5. Edge cases: empty cards, zero pot, all-in not available
6. Integration with decision engine
"""

import pytest
from unittest.mock import patch, MagicMock

from src.jam_fold import (
    JamFoldConfig,
    JamFoldDecision,
    compute_spr,
    is_jam_fold_zone,
    compute_jam_threshold,
    estimate_ehs,
    adjust_ehs_for_draws,
    jam_or_fold,
)


# ============================================================================
# Helpers
# ============================================================================

def _make_table_state(
    hole=None, board=None, pot=100, to_call=0, stack=200,
    max_raise=None, nplayers=2, allowed=None, current_bet=0,
):
    """Shortcut to build a table_state for jam-or-fold testing."""
    if hole is None:
        hole = ["Ah", "Ks"]
    if board is None:
        board = ["Ts", "7d", "2c"]
    if max_raise is None:
        max_raise = int(stack)
    if allowed is None:
        if to_call > 0:
            allowed = ["fold", "call", "raise", "all-in"]
        else:
            allowed = ["check", "raise", "all-in"]
    return {
        "hole_cards": hole,
        "board": board,
        "pot": pot,
        "to_call": to_call,
        "current_bet": current_bet,
        "my_stack": stack,
        "max_raise": max_raise,
        "num_players": nplayers,
        "allowed_actions": allowed,
    }


# ============================================================================
# SPR computation
# ============================================================================

class TestComputeSPR:
    def test_normal_spr(self):
        assert compute_spr(200, 100) == 2.0

    def test_zero_pot(self):
        assert compute_spr(200, 0) == float("inf")

    def test_low_spr(self):
        assert compute_spr(100, 200) == 0.5

    def test_negative_pot(self):
        assert compute_spr(200, -10) == float("inf")


class TestIsJamFoldZone:
    def test_spr_under_3_is_jam_zone(self):
        assert is_jam_fold_zone(2.5) is True

    def test_spr_under_2_is_jam_zone(self):
        assert is_jam_fold_zone(1.5) is True

    def test_spr_3_not_jam_zone(self):
        assert is_jam_fold_zone(3.0) is False

    def test_spr_over_3_not_jam_zone(self):
        assert is_jam_fold_zone(5.0) is False

    def test_spr_0_is_jam_zone(self):
        assert is_jam_fold_zone(0.0) is True

    def test_custom_threshold(self):
        cfg = JamFoldConfig(spr_threshold=4.0)
        assert is_jam_fold_zone(3.5, config=cfg) is True
        assert is_jam_fold_zone(4.0, config=cfg) is False


# ============================================================================
# Jam threshold computation
# ============================================================================

class TestComputeJamThreshold:
    def test_spr_under_2_ultra_low(self):
        threshold = compute_jam_threshold(1.5)
        assert threshold == 0.57  # T1-adjusted ultra-low threshold (was 0.55)

    def test_spr_under_3_default(self):
        threshold = compute_jam_threshold(2.5)
        assert threshold == 0.58  # T1-adjusted default threshold (was 0.60)

    def test_station_lowers_threshold(self):
        normal = compute_jam_threshold(2.5, is_station=False)
        station = compute_jam_threshold(2.5, is_station=True)
        assert station < normal  # station modifier lowers threshold

    def test_station_ultra_low(self):
        threshold = compute_jam_threshold(1.5, is_station=True)
        assert threshold < 0.57  # lower than T1 ultra-low base

    def test_custom_config(self):
        cfg = JamFoldConfig(
            jam_threshold_default=0.65,
            jam_threshold_ultra_low=0.50,
            station_threshold_modifier=-0.05,
        )
        assert compute_jam_threshold(2.5, config=cfg) == 0.65
        assert compute_jam_threshold(1.5, config=cfg) == 0.50
        assert compute_jam_threshold(1.5, is_station=True, config=cfg) == 0.45


# ============================================================================
# EHS adjustment for draws
# ============================================================================

class TestAdjustEHSForDraws:
    def test_no_draws_no_adjustment(self):
        assert adjust_ehs_for_draws(0.50, {}) == 0.50

    def test_combo_draw_boost(self):
        adjusted = adjust_ehs_for_draws(0.50, {"combo_draw": True})
        assert adjusted == 0.60  # +0.10

    def test_flush_draw_boost(self):
        adjusted = adjust_ehs_for_draws(0.50, {"flush_draw": True})
        assert adjusted == 0.55  # +0.05

    def test_straight_draw_boost(self):
        adjusted = adjust_ehs_for_draws(0.50, {"straight_draw": True})
        assert adjusted == 0.55  # +0.05

    def test_combo_draw_caps_at_1(self):
        adjusted = adjust_ehs_for_draws(0.95, {"combo_draw": True})
        assert adjusted == 1.0  # capped at 1.0

    def test_custom_boost(self):
        cfg = JamFoldConfig(combo_draw_boost=0.15, strong_draw_boost=0.08)
        assert adjust_ehs_for_draws(0.50, {"combo_draw": True}, cfg) == 0.65
        assert adjust_ehs_for_draws(0.50, {"flush_draw": True}, cfg) == 0.58


# ============================================================================
# Core jam-or-fold decision
# ============================================================================

class TestJamOrFold:
    """Test the main jam_or_fold function."""

    def test_strong_hand_jams(self):
        """With EHS well above threshold, should jam (all-in)."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.80
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 4  # STRONG

            state = _make_table_state(pot=100, to_call=0, stack=200)
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is True
            assert result.action == "all_in"
            assert result.amount == 200  # max_raise
            assert "JAM" in result.reason

    def test_weak_hand_folds_facing_bet(self):
        """With EHS below threshold and facing a bet, should fold."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.30
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 1  # TRASH

            state = _make_table_state(pot=100, to_call=50, stack=200)
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is False
            assert result.action == "fold"
            assert "FOLD" in result.reason

    def test_weak_hand_checks_when_checked_to(self):
        """With EHS below threshold and checked to, should check."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.30
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 1  # TRASH

            state = _make_table_state(pot=100, to_call=0, stack=200)
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is False
            assert result.action == "check"
            assert "CHECK" in result.reason

    def test_spr_under_2_lower_threshold(self):
        """At SPR < 2, threshold should be T1-adjusted (0.57 vs 0.58 default)."""
        # Hand with EHS 0.57 — at ultra-low threshold (exactly at boundary)
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.57
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 3  # MARGINAL

            # SPR = 1.0 (stack=100, pot=100)
            state = _make_table_state(pot=100, to_call=0, stack=100)
            result = jam_or_fold(state, is_station=False)

            assert result.should_jam is True  # 0.57 >= 0.57 (T1 ultra-low)
            assert result.jam_threshold == 0.57

    def test_spr_between_2_and_3_default_threshold(self):
        """At SPR 2-3, uses T1 default threshold (0.58)."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.57
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 3  # MARGINAL

            # SPR = 2.5 (stack=250, pot=100)
            state = _make_table_state(pot=100, to_call=0, stack=250)
            result = jam_or_fold(state, is_station=False)

            assert result.should_jam is False  # 0.57 < 0.58 (T1 default)
            assert result.jam_threshold == 0.58

    def test_station_lowers_threshold(self):
        """Against a calling station, threshold is lowered."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            # EHS = 0.56 — above station-adjusted threshold (0.55) but below T1 default (0.58)
            mock_eval.estimate_equity.return_value = 0.56
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 3  # MARGINAL

            # SPR = 2.5
            state = _make_table_state(pot=100, to_call=0, stack=250)

            # Against station: threshold = 0.58 - 0.03 = 0.55
            result_station = jam_or_fold(state, is_station=True)
            assert result_station.should_jam is True  # 0.56 > 0.55

            # Against non-station: threshold = 0.58 (T1 default)
            result_normal = jam_or_fold(state, is_station=False)
            assert result_normal.should_jam is False  # 0.56 < 0.58

    def test_combo_draw_calls_facing_bet(self):
        """Combo draw with sufficient EHS should call (not fold) facing a bet."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.42
            mock_eval.detect_draws.return_value = {
                "combo_draw": True,
                "flush_draw": True,
                "straight_draw": True,
            }
            mock_eval.classify_hand_tier.return_value = 2  # WEAK

            state = _make_table_state(pot=100, to_call=30, stack=200)
            result = jam_or_fold(state, is_station=True)

            # Combo draw should call, not fold
            assert result.action == "call"
            assert "combo draw" in result.reason.lower()

    def test_combo_draw_jams_when_ehs_high_enough(self):
        """Combo draw with high EHS (after boost) should jam heads-up."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            # EHS 0.52 + combo boost 0.10 = effective 0.62 > 0.57 (station threshold)
            mock_eval.estimate_equity.return_value = 0.52
            mock_eval.detect_draws.return_value = {
                "combo_draw": True,
                "flush_draw": True,
                "straight_draw": True,
            }
            mock_eval.classify_hand_tier.return_value = 2  # WEAK

            # SPR = 2.5, station-adjusted threshold = 0.57
            state = _make_table_state(pot=100, to_call=0, stack=250, nplayers=2)
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is True
            assert result.action in ("all_in", "raise")

    def test_multiway_gutshot_open_spot_does_not_jam_from_draw_boost(self):
        """The Playground bust shape must not become an open-jam via flat HU draw boost."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.51
            mock_eval.detect_draws.return_value = {
                "combo_draw": False,
                "flush_draw": False,
                "straight_draw": True,
            }
            mock_eval.classify_hand_tier.return_value = 2  # WEAK/draw, not made value

            state = _make_table_state(
                hole=["Ah", "Kh"], board=["5d", "Js", "Qc", "3d"],
                pot=505, to_call=0, stack=551, max_raise=551,
                nplayers=6, allowed=["check", "raise", "all-in"],
            )
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is False
            assert result.action == "check"

    def test_missing_num_players_uses_conservative_multiway_not_heads_up(self):
        """Missing player count must not silently unlock heads-up draw jams."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.51
            mock_eval.detect_draws.return_value = {"straight_draw": True}
            mock_eval.classify_hand_tier.return_value = 2

            state = _make_table_state(pot=505, to_call=0, stack=551, nplayers=2)
            state.pop("num_players")
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is False
            assert result.action == "check"
            assert "missing num_players" in result.reason

    def test_multiway_draw_boost_is_scaled_by_opponent_count(self):
        adjusted_hu = adjust_ehs_for_draws(0.50, {"straight_draw": True}, num_opponents=1)
        adjusted_multiway = adjust_ehs_for_draws(0.50, {"straight_draw": True}, num_opponents=5)

        assert adjusted_hu == 0.55
        assert adjusted_multiway < adjusted_hu
        assert adjusted_multiway == 0.51

    def test_fallback_to_raise_when_all_in_not_available(self):
        """If all-in not in allowed actions, should fall back to raise."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.80
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 4  # STRONG

            state = _make_table_state(
                pot=100, to_call=0, stack=200,
                allowed=["check", "raise", "fold"],
            )
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is True
            assert result.action == "raise"

    def test_fallback_to_call_when_cant_jam(self):
        """If jam but can only call, should call."""
        with patch("src.jam_fold._evaluator") as mock_eval:
            mock_eval.estimate_equity.return_value = 0.80
            mock_eval.detect_draws.return_value = {}
            mock_eval.classify_hand_tier.return_value = 4  # STRONG

            state = _make_table_state(
                pot=100, to_call=30, stack=200,
                allowed=["fold", "call"],
            )
            result = jam_or_fold(state, is_station=True)

            assert result.should_jam is True  # wanted to jam
            assert result.action == "call"

    def test_empty_hole_cards(self):
        """With no hole cards, should get 0 EHS and fold/check."""
        state = _make_table_state(hole=[], pot=100, to_call=50, stack=200)
        result = jam_or_fold(state, is_station=True)
        # EHS = 0, well below threshold
        assert result.should_jam is False
        assert result.action in ("fold", "check")


# ============================================================================
# Integration with decision engine
# ============================================================================

class TestDecisionEngineJamFold:
    """Test that DecisionEngine routes to jam-or-fold for low SPR."""

    def test_low_spr_routes_to_jam_fold(self):
        """With SPR < 3, engine should use jam-or-fold, not normal postflop."""
        from src.decision_engine import DecisionEngine, ActionDecision
        from src.jam_fold import JamFoldDecision

        engine = DecisionEngine()

        # Patch jam_or_fold where it's imported (in decision_engine module)
        with patch("src.decision_engine.jam_or_fold") as mock_jf:
            mock_jf.return_value = JamFoldDecision(
                should_jam=True,
                effective_ehs=0.75,
                jam_threshold=0.57,
                spr=1.5,
                reason="JAM: EHS 0.75 >= 0.57 (SPR 1.5)",
                action="all_in",
                amount=300,
                confidence=0.85,
            )

            state = {
                "street": "flop",
                "hole_cards": ["Ah", "Ks"],
                "board": ["Ts", "7d", "2c"],
                "pot": 200,
                "to_call": 0,
                "current_bet": 0,
                "my_stack": 300,
                "position": "CO",
                "num_players": 2,
                "bb": 10,
                "min_raise": 20,
                "max_raise": 300,
                "allowed_actions": ["check", "raise", "all-in"],
                "is_preflop_raiser": True,
                "actionDeadlineAt": "2099-01-01T00:00:00Z",
            }

            result = engine.decide(state)
            assert isinstance(result, ActionDecision)
            mock_jf.assert_called_once()

    def test_high_spr_uses_normal_postflop(self):
        """With SPR >= 3, engine should use normal postflop pipeline."""
        from src.decision_engine import DecisionEngine, ActionDecision

        engine = DecisionEngine()

        with patch("src.decision_engine.jam_or_fold") as mock_jf:
            # SPR = 10 (stack=1000, pot=100) — above threshold
            state = {
                "street": "flop",
                "hole_cards": ["Ah", "Ks"],
                "board": ["Ts", "7d", "2c"],
                "pot": 100,
                "to_call": 0,
                "current_bet": 0,
                "my_stack": 1000,
                "position": "CO",
                "num_players": 2,
                "bb": 10,
                "min_raise": 20,
                "max_raise": 1000,
                "allowed_actions": ["check", "raise", "all-in"],
                "is_preflop_raiser": True,
                "actionDeadlineAt": "2099-01-01T00:00:00Z",
            }

            result = engine.decide(state)
            assert isinstance(result, ActionDecision)
            mock_jf.assert_not_called()


# ============================================================================
# Strategy profile integration
# ============================================================================

class TestStrategyProfileJamFold:
    """Test that StrategyProfile has jam_fold accessors."""

    def test_jam_fold_spr_threshold(self):
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile()
        assert profile.jam_fold_spr_threshold() == 3.0

    def test_jam_fold_threshold_default(self):
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile()
        # T1-adjusted default
        assert profile.jam_fold_threshold_default() == 0.58

    def test_jam_fold_threshold_ultra_low(self):
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile()
        # T1-adjusted default (midpoint of committee 0.56-0.58 range)
        assert profile.jam_fold_threshold_ultra_low() == 0.57

    def test_jam_fold_station_modifier(self):
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile()
        assert profile.jam_fold_station_modifier() == -0.03

    def test_jam_fold_custom_override(self):
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(data={"jam_fold": {"spr_threshold": 4.0}})
        assert profile.jam_fold_spr_threshold() == 4.0
        # Other defaults should still use T1-adjusted values
        assert profile.jam_fold_threshold_default() == 0.58
