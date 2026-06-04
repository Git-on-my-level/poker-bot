"""Tests for the decision engine — orchestration, routing, clamping, deadline safety."""

import time
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock

from src.decision_engine import (
    Decision,
    ActionDecision,
    DecisionEngine,
    _normalize_to_api,
    _normalize_to_internal,
    _seconds_until_deadline,
    _fast_fallback,
    _clamp_action,
    _validate_amount,
    DEADLINE_SAFETY_SECONDS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_preflop_state(**overrides):
    """Create a preflop table_state dict with sensible defaults."""
    base = {
        "street": "preflop",
        "hole_cards": ["Ah", "Kh"],
        "board": [],
        "pot": 30,
        "current_bet": 20,
        "to_call": 20,
        "my_stack": 1000,
        "position": "CO",
        "num_players": 2,
        "bb": 10,
        "min_raise": 20,
        "max_raise": 1000,
        "allowed_actions": ["fold", "call", "raise", "all-in"],
        "actionDeadlineAt": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
    }
    base.update(overrides)
    return base


def _make_postflop_state(**overrides):
    """Create a postflop table_state dict with sensible defaults."""
    base = {
        "street": "flop",
        "hole_cards": ["Ah", "Kh"],
        "board": ["Ts", "7d", "2c"],
        "pot": 60,
        "current_bet": 0,
        "to_call": 0,
        "my_stack": 980,
        "position": "CO",
        "num_players": 2,
        "bb": 10,
        "min_raise": 20,
        "max_raise": 980,
        "allowed_actions": ["check", "raise", "all-in"],
        "is_preflop_raiser": True,
        "actionDeadlineAt": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Action normalization
# ---------------------------------------------------------------------------

class TestActionNormalization(unittest.TestCase):
    """Test action name normalization between internal and API formats."""

    def test_internal_to_api(self):
        self.assertEqual(_normalize_to_api("fold"), "fold")
        self.assertEqual(_normalize_to_api("check"), "check")
        self.assertEqual(_normalize_to_api("call"), "call")
        self.assertEqual(_normalize_to_api("raise"), "raise")
        self.assertEqual(_normalize_to_api("all_in"), "all-in")
        self.assertEqual(_normalize_to_api("all-in"), "all-in")
        self.assertEqual(_normalize_to_api("bet"), "bet")  # bet stays as bet in API (first-to-act)

    def test_api_to_internal(self):
        self.assertEqual(_normalize_to_internal("fold"), "fold")
        self.assertEqual(_normalize_to_internal("check"), "check")
        self.assertEqual(_normalize_to_internal("call"), "call")
        self.assertEqual(_normalize_to_internal("raise"), "raise")
        self.assertEqual(_normalize_to_internal("all-in"), "all_in")
        self.assertEqual(_normalize_to_internal("bet"), "raise")

    def test_case_insensitive(self):
        self.assertEqual(_normalize_to_api("FOLD"), "fold")
        self.assertEqual(_normalize_to_api("All_In"), "all-in")
        self.assertEqual(_normalize_to_internal("CHECK"), "check")


# ---------------------------------------------------------------------------
# Deadline safety
# ---------------------------------------------------------------------------

class TestDeadlineSafety(unittest.TestCase):
    """Test deadline calculation and fast fallback."""

    def test_seconds_until_deadline_future(self):
        future = (datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat()
        secs = _seconds_until_deadline({"actionDeadlineAt": future})
        self.assertAlmostEqual(secs, 10.0, delta=1.0)

    def test_seconds_until_deadline_past(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        secs = _seconds_until_deadline({"actionDeadlineAt": past})
        self.assertEqual(secs, 0.0)

    def test_seconds_until_deadline_with_Z(self):
        future = (datetime.now(timezone.utc) + timedelta(seconds=15)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        secs = _seconds_until_deadline({"actionDeadlineAt": future})
        self.assertGreater(secs, 0)

    def test_seconds_until_deadline_no_info(self):
        secs = _seconds_until_deadline({})
        self.assertEqual(secs, float("inf"))

    def test_seconds_until_deadline_explicit_seconds(self):
        secs = _seconds_until_deadline({"deadline_seconds": 5.0})
        self.assertAlmostEqual(secs, 5.0, delta=0.1)

    def test_fast_fallback_check_when_available(self):
        decision = _fast_fallback(
            {"to_call": 0, "my_stack": 1000, "bb": 10},
            ["check", "raise", "all-in"],
        )
        self.assertEqual(decision.action, "check")

    def test_fast_fallback_call_when_affordable(self):
        decision = _fast_fallback(
            {"to_call": 20, "my_stack": 1000, "bb": 10},
            ["fold", "call", "raise", "all-in"],
        )
        self.assertEqual(decision.action, "call")
        self.assertEqual(decision.amount, 20)

    def test_fast_fallback_fold_when_expensive(self):
        # Large call relative to stack
        decision = _fast_fallback(
            {"to_call": 500, "my_stack": 1000, "bb": 10},
            ["fold", "call", "raise", "all-in"],
        )
        self.assertEqual(decision.action, "fold")

    def test_fast_fallback_fold_as_last_resort(self):
        decision = _fast_fallback(
            {"to_call": 500, "my_stack": 1000, "bb": 10},
            ["fold", "raise"],
        )
        self.assertEqual(decision.action, "fold")


# ---------------------------------------------------------------------------
# Action clamping
# ---------------------------------------------------------------------------

class TestActionClamping(unittest.TestCase):
    """Test action clamping to legal actions."""

    def test_legal_action_unchanged(self):
        decision = Decision(action="fold", confidence=0.9, reasoning="test")
        result = _clamp_action(decision, ["fold", "call", "raise"])
        self.assertEqual(result.action, "fold")

    def test_raise_clamped_to_call(self):
        decision = Decision(action="raise", amount=100, confidence=0.8, reasoning="value raise")
        result = _clamp_action(decision, ["fold", "call"])
        self.assertEqual(result.action, "call")
        self.assertIn("clamped", result.reasoning)

    def test_raise_clamped_to_check(self):
        decision = Decision(action="raise", amount=100, confidence=0.8, reasoning="value raise")
        result = _clamp_action(decision, ["check"])
        self.assertEqual(result.action, "check")

    def test_raise_clamped_to_fold(self):
        decision = Decision(action="raise", amount=100, confidence=0.8, reasoning="value raise")
        result = _clamp_action(decision, ["fold"])
        self.assertEqual(result.action, "fold")

    def test_all_in_clamped_to_call(self):
        decision = Decision(action="all_in", amount=1000, confidence=0.9, reasoning="shove")
        result = _clamp_action(decision, ["fold", "call"])
        self.assertEqual(result.action, "call")

    def test_call_clamped_to_check(self):
        decision = Decision(action="call", amount=50, confidence=0.6, reasoning="call down")
        result = _clamp_action(decision, ["check", "raise"])
        self.assertEqual(result.action, "check")

    def test_call_clamped_to_fold(self):
        decision = Decision(action="call", amount=50, confidence=0.6, reasoning="call down")
        result = _clamp_action(decision, ["fold", "raise"])
        self.assertEqual(result.action, "fold")

    def test_check_clamped_to_fold(self):
        decision = Decision(action="check", confidence=0.5, reasoning="check back")
        result = _clamp_action(decision, ["fold", "call"])
        self.assertEqual(result.action, "fold")

    def test_unknown_action_folds(self):
        decision = Decision(action="weird_action", confidence=0.5, reasoning="???")
        result = _clamp_action(decision, ["fold", "call"])
        self.assertEqual(result.action, "fold")

    def test_clamp_preserves_confidence_reduction(self):
        decision = Decision(action="raise", amount=100, confidence=0.9, reasoning="value")
        result = _clamp_action(decision, ["fold", "call"])
        self.assertLess(result.confidence, 0.9)

    def test_clamp_with_hyphenated_actions(self):
        """API uses 'all-in' with hyphen, internal uses 'all_in'."""
        decision = Decision(action="all_in", amount=500, confidence=0.9, reasoning="shove")
        result = _clamp_action(decision, ["fold", "call", "raise", "all-in"])
        self.assertEqual(result.action, "all_in")


# ---------------------------------------------------------------------------
# Amount validation
# ---------------------------------------------------------------------------

class TestAmountValidation(unittest.TestCase):
    """Test amount validation and clamping."""

    def test_fold_amount_zeroed(self):
        decision = Decision(action="fold", amount=999, confidence=0.9, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 1000})
        self.assertEqual(result.amount, 0)

    def test_check_amount_zeroed(self):
        decision = Decision(action="check", amount=50, confidence=0.9, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 1000})
        self.assertEqual(result.amount, 0)

    def test_call_amount_set_to_to_call(self):
        decision = Decision(action="call", amount=0, confidence=0.8, reasoning="test")
        result = _validate_amount(decision, {"to_call": 40, "min_raise": 20, "max_raise": 1000})
        self.assertEqual(result.amount, 40)

    def test_all_in_amount_set_to_max_raise(self):
        decision = Decision(action="all_in", amount=500, confidence=0.9, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 980, "my_stack": 980})
        self.assertEqual(result.amount, 980)

    def test_raise_amount_clamped_to_min(self):
        decision = Decision(action="raise", amount=5, confidence=0.7, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 1000, "my_stack": 1000})
        self.assertEqual(result.amount, 20)

    def test_raise_amount_exceeds_max_becomes_all_in(self):
        decision = Decision(action="raise", amount=5000, confidence=0.9, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 980, "my_stack": 980})
        self.assertEqual(result.action, "all_in")
        self.assertEqual(result.amount, 980)

    def test_raise_within_bounds_unchanged(self):
        decision = Decision(action="raise", amount=60, confidence=0.7, reasoning="test")
        result = _validate_amount(decision, {"min_raise": 20, "max_raise": 1000, "my_stack": 1000})
        self.assertEqual(result.amount, 60)


# ---------------------------------------------------------------------------
# Decision engine integration
# ---------------------------------------------------------------------------

class TestDecisionEngine(unittest.TestCase):
    """Test the DecisionEngine class."""

    def setUp(self):
        self.engine = DecisionEngine()

    def test_decide_preflop_returns_action_decision(self):
        state = _make_preflop_state()
        result = self.engine.decide(state)
        self.assertIsInstance(result, ActionDecision)
        self.assertIn(result.action, ["fold", "check", "call", "raise", "all-in"])
        self.assertTrue(len(result.message) > 0)
        self.assertTrue(len(result.reasoning) > 0)

    def test_decide_postflop_returns_action_decision(self):
        state = _make_postflop_state()
        result = self.engine.decide(state)
        self.assertIsInstance(result, ActionDecision)
        self.assertIn(result.action, ["fold", "check", "call", "raise", "all-in"])

    def test_decide_respects_allowed_actions(self):
        state = _make_postflop_state(allowed_actions=["check", "fold"])
        result = self.engine.decide(state)
        # Should never be raise/call if not in allowed_actions
        self.assertIn(result.action, ["check", "fold"])

    def test_decide_fallback_on_missing_hole_cards(self):
        state = _make_preflop_state(hole_cards=[])
        result = self.engine.decide(state)
        # Should still return a valid decision
        self.assertIsInstance(result, ActionDecision)

    def test_decide_deadline_pressure_uses_fallback(self):
        # Set deadline to 1 second from now
        near_deadline = (datetime.now(timezone.utc) + timedelta(seconds=0.5)).isoformat()
        state = _make_postflop_state(actionDeadlineAt=near_deadline)
        result = self.engine.decide(state)
        # Should use fast fallback (check/fold/call)
        self.assertIsInstance(result, ActionDecision)
        self.assertIn(result.action, ["fold", "check", "call"])

    def test_decide_message_no_hole_cards_leaked(self):
        """Chat message should never contain hole card info."""
        state = _make_preflop_state(hole_cards=["Ah", "Kh"])
        result = self.engine.decide(state)
        # The message shouldn't contain exact hole cards
        self.assertNotIn("AhKh", result.message)
        self.assertNotIn("Ah Kh", result.message)

    def test_decide_message_length_limit(self):
        state = _make_postflop_state()
        result = self.engine.decide(state)
        self.assertLessEqual(len(result.message), 500)

    def test_decide_reasoning_length_limit(self):
        state = _make_postflop_state()
        result = self.engine.decide(state)
        self.assertLessEqual(len(result.reasoning), 150)

    def test_action_amount_non_negative(self):
        state = _make_preflop_state()
        result = self.engine.decide(state)
        self.assertGreaterEqual(result.amount, 0)

    def test_confidence_in_range(self):
        state = _make_postflop_state()
        result = self.engine.decide(state)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)


# ---------------------------------------------------------------------------
# Decision engine error handling
# ---------------------------------------------------------------------------

class TestDecisionEngineErrors(unittest.TestCase):
    """Test error handling in the decision engine."""

    def setUp(self):
        self.engine = DecisionEngine()

    @patch("src.decision_engine.postflop_mod", create=True)
    def test_postflop_error_falls_back(self, mock_postflop):
        # Since postflop is lazy-imported, we need to mock differently
        with patch("src.postflop.decide_postflop", side_effect=Exception("boom")):
            state = _make_postflop_state()
            result = self.engine.decide(state)
            self.assertIsInstance(result, ActionDecision)
            self.assertIn(result.action, ["fold", "check", "call", "raise", "all-in"])

    def test_preflop_error_falls_back(self):
        with patch("src.preflop.decide", side_effect=Exception("boom")):
            state = _make_preflop_state()
            result = self.engine.decide(state)
            self.assertIsInstance(result, ActionDecision)

    def test_chat_error_uses_fallback_message(self):
        with patch("src.chat.generate_message", side_effect=Exception("chat boom")):
            state = _make_postflop_state()
            result = self.engine.decide(state)
            self.assertEqual(result.message, "playing my hand")

    def test_reasoning_error_uses_fallback(self):
        with patch("src.chat.generate_reasoning", side_effect=Exception("reason boom")):
            state = _make_postflop_state()
            result = self.engine.decide(state)
            self.assertEqual(result.reasoning, "standard line")


# ---------------------------------------------------------------------------
# Pot state inference
# ---------------------------------------------------------------------------

class TestPotStateInference(unittest.TestCase):
    """Test inference of preflop pot state from table_state."""

    def setUp(self):
        self.engine = DecisionEngine()

    def test_unopened_no_bet(self):
        from src.preflop import PotState
        state = {"current_bet": 0, "bb": 10}
        result = self.engine._infer_pot_state(state)
        self.assertEqual(result, PotState.UNOPENED)

    def test_facing_limiter_small_bet(self):
        from src.preflop import PotState
        state = {"current_bet": 10, "bb": 10}
        result = self.engine._infer_pot_state(state)
        self.assertEqual(result, PotState.FACING_LIMPER)

    def test_facing_raise_standard_open(self):
        from src.preflop import PotState
        state = {"current_bet": 25, "bb": 10}
        result = self.engine._infer_pot_state(state)
        self.assertEqual(result, PotState.FACING_RAISE)

    def test_facing_3bet_large_raise(self):
        from src.preflop import PotState
        state = {"current_bet": 80, "bb": 10}
        result = self.engine._infer_pot_state(state)
        self.assertEqual(result, PotState.FACING_3BET)

    def test_action_history_overrides(self):
        from src.preflop import PotState
        state = {
            "current_bet": 25,
            "bb": 10,
            "actions_this_street": [
                {"action": "call"},
            ],
        }
        result = self.engine._infer_pot_state(state)
        self.assertEqual(result, PotState.FACING_LIMPER)


if __name__ == "__main__":
    unittest.main()
