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
    _apply_free_check_guard,
    _apply_risk_overlay,
    _apply_proxy_action_realizability,
    DEADLINE_SAFETY_SECONDS,
)
from src.strategy_profile import StrategyProfile
from src.tournament_context import (
    apply_policy_stack_context,
    build_decision_context,
    service_only_decision,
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

    def test_build_action_uses_raise_when_raise_is_explicitly_allowed(self):
        """Allowed actions are more authoritative than stale zero to_call."""
        decision = Decision(action="raise", amount=5, confidence=0.8, reasoning="value raise")
        table_state = _make_postflop_state(
            to_call=0,
            current_bet=0,
            allowed_actions=["fold", "call", "raise"],
        )

        result = DecisionEngine()._build_action_decision(decision, table_state)

        self.assertEqual(result.action, "raise")

    def test_build_action_uses_bet_when_only_bet_is_allowed(self):
        decision = Decision(action="raise", amount=5, confidence=0.8, reasoning="value bet")
        table_state = _make_postflop_state(
            to_call=0,
            current_bet=0,
            allowed_actions=["check", "bet"],
        )

        result = DecisionEngine()._build_action_decision(decision, table_state)

        self.assertEqual(result.action, "bet")

    def test_raise_not_clamped_to_large_stack_call(self):
        """Regression: AKo S3 bust — illegal 3bet became full-stack call."""
        decision = Decision(
            action="raise",
            amount=14000,
            confidence=0.80,
            reasoning="3-bet AKo (group 2) from CO facing 1086.8BB raise",
        )
        table_state = _make_preflop_state(
            pot=10905,
            current_bet=8286,
            to_call=8286,
            my_stack=8286,
            bb=10,
            allowed_actions=["fold", "call"],
        )

        result = _clamp_action(decision, ["fold", "call"], table_state)

        self.assertEqual(result.action, "fold")
        self.assertIn("stack-off guard", result.reasoning)

    def test_raise_not_clamped_to_raise_war_call_for_medium_pair(self):
        """Regression: S4 99/TT kept playing 700BB+ raise wars."""
        decision = Decision(
            action="raise",
            amount=10361,
            confidence=0.70,
            reasoning="3-bet 99 (group 3) from BB facing 3240.0BB raise",
        )
        table_state = _make_preflop_state(
            hole_cards=["9c", "9h"],
            pot=9079,
            current_bet=3881,
            to_call=3881,
            my_stack=24319,
            bb=1,
            allowed_actions=["fold", "call"],
        )

        result = _clamp_action(decision, ["fold", "call"], table_state)

        self.assertEqual(result.action, "fold")
        self.assertIn("raise-war guard", result.reasoning)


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

    def test_playground_proxy_stack_context_matches_real_tournament_context(self):
        real_tournament = _make_preflop_state(
            my_stack=333,
            stack=333,
            bb=10,
            initial_chips=1000,
            total_chips=333,
            _terminal_bust_is_terminal=True,
            _terminal_rebuy_allowed=False,
        )
        playground_proxy = _make_preflop_state(
            my_stack=10000,
            stack=10000,
            bb=10,
            initial_chips=1000,
            total_chips=10000,
            _tournament_proxy_enabled=True,
            _proxy_stack_chips=333,
            _terminal_bust_is_terminal=True,
            _terminal_rebuy_allowed=False,
        )

        real_ctx = build_decision_context(real_tournament)
        proxy_ctx = build_decision_context(apply_policy_stack_context(playground_proxy))

        self.assertEqual(real_ctx.stack.hero_stack_bb, proxy_ctx.stack.hero_stack_bb)
        self.assertEqual(real_ctx.stack.stack_bucket, proxy_ctx.stack.stack_bucket)
        self.assertEqual(real_ctx.terminal.bust_is_terminal, proxy_ctx.terminal.bust_is_terminal)
        self.assertEqual(real_ctx.policy_input_hash, proxy_ctx.policy_input_hash)
        self.assertNotIn("10000", proxy_ctx.policy_input_hash)

    def test_policy_hash_includes_normalized_stack_multiple_inputs(self):
        """Policy hashes must change when a risk-overlay input changes."""
        short_stack = _make_preflop_state(
            my_stack=333, stack=333, total_chips=333, initial_chips=1000,
        )
        protected_stack = _make_preflop_state(
            my_stack=333, stack=333, total_chips=2000, initial_chips=1000,
        )

        short_context = build_decision_context(short_stack)
        protected_context = build_decision_context(protected_stack)

        self.assertNotEqual(short_context.policy_input_hash, protected_context.policy_input_hash)

    def test_proxy_context_overrides_policy_stack_without_mutating_real_stack(self):
        state = _make_preflop_state(
            my_stack=10000,
            stack=10000,
            bb=10,
            _tournament_proxy_enabled=True,
            _proxy_stack_chips=333,
        )

        adjusted = apply_policy_stack_context(state)

        self.assertEqual(adjusted["real_my_stack"], 10000)
        self.assertEqual(adjusted["real_total_chips"], 10000)
        self.assertEqual(adjusted["total_chips"], 333)
        self.assertEqual(adjusted["my_stack"], 333)
        self.assertEqual(adjusted["stack"], 333)
        self.assertEqual(adjusted["max_raise"], 333)
        self.assertEqual(adjusted["_proxy_fidelity"], "amount_scaled_only")

    def test_proxy_normalizes_total_chips_before_risk_overlay(self):
        """Equivalent proxy and Tournament stacks cannot choose different risk actions.

        The real Playground bankroll is execution/telemetry-only.  In particular,
        it must not make a virtual 333-chip proxy appear to be a 10x stack in
        the shared risk overlay while the equivalent Tournament state is below
        the overlay's stack-multiple activation threshold.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
            }
        }
        tournament = _make_postflop_state(
            street="turn", my_stack=333, stack=333, total_chips=333,
            initial_chips=1000, to_call=100, current_bet=100,
            allowed_actions=["fold", "call"],
        )
        playground_proxy = _make_postflop_state(
            street="turn", my_stack=10000, stack=10000, total_chips=10000,
            initial_chips=1000, to_call=100, current_bet=100,
            allowed_actions=["fold", "call"], _tournament_proxy_enabled=True,
            _proxy_stack_chips=333,
        )

        normalized_proxy = apply_policy_stack_context(playground_proxy)
        candidate = Decision(action="call", amount=100, confidence=0.70, reasoning="shared call")
        tournament_result = _apply_risk_overlay(candidate, tournament, tournament["allowed_actions"], profile)
        proxy_result = _apply_risk_overlay(candidate, normalized_proxy, normalized_proxy["allowed_actions"], profile)

        self.assertEqual(tournament_result.action, "call")
        self.assertEqual(proxy_result.action, tournament_result.action)

    def test_service_only_policy_is_check_fold_not_full_engine(self):
        can_check = _make_postflop_state(to_call=0, allowed_actions=["fold", "check", "raise"])
        facing_bet = _make_postflop_state(to_call=15, allowed_actions=["fold", "call", "raise"])

        self.assertEqual(service_only_decision(can_check).action, "check")
        fold_decision = service_only_decision(facing_bet)
        self.assertEqual(fold_decision.action, "fold")
        self.assertIn("SERVICE_ONLY", fold_decision.reasoning)

    def test_service_only_jams_premium_instead_of_folding_to_death(self):
        """In a freezeout, folding AK with 21 chips is deterministic liquidation."""
        facing_bet_premium = _make_postflop_state(
            hole_cards=["Kd", "Ad"],
            to_call=10,
            allowed_actions=["fold", "call", "raise", "all-in"],
            my_stack=21,
        )
        result = service_only_decision(facing_bet_premium)
        self.assertEqual(result.action, "all_in")
        self.assertEqual(result.amount, 21)

    def test_service_only_still_folds_trash(self):
        """Non-premium hands still fold in service-only mode."""
        facing_bet_trash = _make_postflop_state(
            hole_cards=["2d", "7h"],
            to_call=10,
            allowed_actions=["fold", "call", "raise", "all-in"],
            my_stack=50,
        )
        result = service_only_decision(facing_bet_trash)
        self.assertEqual(result.action, "fold")

    def test_decide_uses_proxy_effective_stack_for_short_stack_preflop(self):
        profile = StrategyProfile.load("strategy_profile_pvp_v4.yaml")
        state = _make_preflop_state(
            hole_cards=["Qh", "Ts"],
            position="BTN",
            pot=15,
            current_bet=0,
            to_call=0,
            my_stack=10000,
            stack=10000,
            bb=10,
            max_raise=10000,
            allowed_actions=["fold", "check", "raise", "all-in"],
            _tournament_proxy_enabled=True,
            _proxy_stack_chips=220,
            _terminal_bust_is_terminal=True,
            _terminal_rebuy_allowed=False,
        )

        result = DecisionEngine(profile=profile).decide(state)

        self.assertNotEqual(result.action, "raise")

    def test_proxy_all_in_with_unaffordable_call_never_emits_illegal_raise(self):
        """Table 81874: min raise/to-call above stack must not escape as a raise."""
        state = {
            "_tournament_proxy_enabled": True,
            "_proxy_fidelity": "amount_scaled_only",
            "my_stack": 333,
            "stack": 333,
            "real_my_stack": 333,
            "min_raise": 666,
            "max_raise": 333,
            "to_call": 666,
        }
        result = _apply_proxy_action_realizability(
            Decision(action="all_in", amount=1665, confidence=0.995, reasoning="incident"),
            state,
            ["fold", "call", "raise", "all-in"],
        )

        self.assertEqual(result.action, "fold")
        self.assertEqual(result.amount, 0)

    def test_risk_overlay_preserves_low_spr_jam_at_high_equity(self):
        """At SPR <= 3, the overlay must not downgrade a high-equity jam to a call.

        Tournament S7 bust: 6♠6♥ at 92% equity, SPR 0.5, risk overlay
        downgraded the jam to a call.  The villain then shoved and we lost
        fold equity + pot control.  Low SPR = committed zone = jam, not call.
        """
        from src.decision_engine import Decision as D
        decision = D(
            action="all_in", amount=3222, confidence=0.92,
            reasoning="JAM: EHS 0.92", hand_equity=0.9157, spr=0.5,
        )
        state = {
            "street": "river",
            "my_stack": 3323, "stack": 3323, "total_chips": 5352,
            "initial_chips": 1000,
            "to_call": 3222, "pot": 6873, "bb": 10,
            "allowed_actions": ["fold", "call", "raise", "all-in"],
        }
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "max_cumulative_risk_pct": 0.25,
                "proactive_no_call_max_spr": 3.0,
            }
        }
        result = _apply_risk_overlay(decision, state, state["allowed_actions"], profile)
        self.assertEqual(result.action, "all_in")

    def test_risk_overlay_still_downgrades_high_spr_jam_to_call(self):
        """At high SPR the overlay should still cap a big jam to a call."""
        decision = Decision(
            action="all_in", amount=2000, confidence=0.88,
            reasoning="JAM: EHS 0.88", hand_equity=0.88, spr=15.0,
        )
        state = {
            "street": "turn",
            "my_stack": 5000, "stack": 5000, "total_chips": 5000,
            "initial_chips": 1000,
            "to_call": 800, "pot": 1600, "bb": 10,
            "allowed_actions": ["fold", "call", "raise", "all-in"],
        }
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "proactive_no_call_max_spr": 3.0,
            }
        }
        result = _apply_risk_overlay(decision, state, state["allowed_actions"], profile)
        self.assertEqual(result.action, "call")

    def test_proxy_clamped_raise_with_no_legal_raise_never_escapes(self):
        """The post-validator proxy raise mutator must retain legal bounds."""
        state = {
            "_tournament_proxy_enabled": True,
            "_proxy_fidelity": "amount_scaled_only",
            "my_stack": 333,
            "stack": 333,
            "real_my_stack": 333,
            "min_raise": 666,
            "max_raise": 333,
            "to_call": 666,
        }
        result = _apply_proxy_action_realizability(
            Decision(action="raise", amount=1665, confidence=0.995, reasoning="incident"),
            state,
            ["fold", "call", "raise", "all-in"],
        )

        self.assertEqual(result.action, "fold")
        self.assertEqual(result.amount, 0)

    def test_proxy_unrealizable_all_in_is_scaled_not_real_stack_jam(self):
        profile = StrategyProfile.load("strategy_profile_pvp_v4.yaml")
        data = profile.data
        data["risk_overlay"]["enabled"] = False
        profile = StrategyProfile(data=data)
        state = _make_preflop_state(
            hole_cards=["Ah", "Ad"],
            position="CO",
            pot=15,
            current_bet=0,
            to_call=0,
            my_stack=10000,
            stack=10000,
            bb=10,
            max_raise=10000,
            allowed_actions=["fold", "raise", "all-in"],
            _tournament_proxy_enabled=True,
            _proxy_stack_chips=120,
            _terminal_bust_is_terminal=True,
            _terminal_rebuy_allowed=False,
        )

        result = DecisionEngine(profile=profile).decide(state)

        self.assertNotEqual(result.action, "all-in")
        self.assertLessEqual(result.amount, 120)

    def test_preflop_profile_open_sizes_survive_engine_chip_conversion(self):
        self.engine._profile = StrategyProfile.load("strategy_profile_pvp_v4.yaml")

        btn = self.engine.decide(_make_preflop_state(
            hole_cards=["Qs", "Ts"],
            position="BTN",
            pot=3,
            current_bet=0,
            to_call=0,
            allowed_actions=["check", "raise", "all-in"],
        ))
        co = self.engine.decide(_make_preflop_state(
            hole_cards=["Js", "Ts"],
            position="CO",
            pot=3,
            current_bet=0,
            to_call=0,
            allowed_actions=["check", "raise", "all-in"],
        ))

        self.assertEqual(btn.action, "raise")
        self.assertEqual(btn.amount, 22)
        self.assertEqual(co.action, "raise")
        self.assertEqual(co.amount, 23)

    def test_free_check_guard_converts_zero_cost_fold_to_check(self):
        decision = Decision(action="fold", amount=0, confidence=0.41, reasoning="outside range")
        state = _make_preflop_state(to_call=0, current_bet=0)

        result = _apply_free_check_guard(
            decision,
            state,
            ["fold", "check", "raise", "all-in"],
        )

        self.assertEqual(result.action, "check")
        self.assertEqual(result.amount, 0)
        self.assertIn("free-check guard", result.reasoning)
        self.assertGreaterEqual(result.confidence, 0.55)

    def test_free_check_guard_preserves_paid_fold(self):
        decision = Decision(action="fold", amount=0, confidence=0.70, reasoning="raise-war fold")
        state = _make_preflop_state(to_call=58, current_bet=58)

        result = _apply_free_check_guard(
            decision,
            state,
            ["fold", "call", "raise", "all-in"],
        )

        self.assertEqual(result.action, "fold")
        self.assertEqual(result.reasoning, "raise-war fold")

    def test_decide_applies_free_check_guard_to_engine_fold(self):
        state = _make_preflop_state(
            hole_cards=["3h", "Jd"],
            position="MP",
            current_bet=0,
            to_call=0,
            allowed_actions=["fold", "check", "raise", "all-in"],
        )

        with patch.object(
            self.engine,
            "_route_decision",
            return_value=Decision(action="fold", amount=0, confidence=0.42, reasoning="outside range"),
        ):
            result = self.engine.decide(state)

        self.assertEqual(result.action, "check")
        self.assertEqual(result.amount, 0)

    def test_decide_preserves_paid_engine_fold(self):
        state = _make_preflop_state(
            hole_cards=["6h", "7h"],
            position="CO",
            current_bet=15,
            to_call=15,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )

        with patch.object(
            self.engine,
            "_route_decision",
            return_value=Decision(action="fold", amount=0, confidence=0.70, reasoning="raise-war fold"),
        ):
            result = self.engine.decide(state)

        self.assertEqual(result.action, "fold")
        self.assertNotIn("free-check guard", result.reasoning)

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

    def test_preflop_folds_medium_pair_facing_absurd_raise_war(self):
        state = _make_preflop_state(
            hole_cards=["9c", "9h"],
            position="BB",
            pot=9079,
            current_bet=3881,
            to_call=3881,
            my_stack=24319,
            bb=1,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )

        result = self.engine.decide(state)

        self.assertEqual(result.action, "fold")

    def test_preflop_folds_ako_multiway_facing_absurd_raise_war(self):
        state = _make_preflop_state(
            hole_cards=["Ac", "Kh"],
            position="CO",
            num_players=4,
            pot=10905,
            current_bet=8286,
            to_call=8286,
            my_stack=8286,
            bb=10,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )

        result = self.engine.decide(state)

        self.assertEqual(result.action, "fold")

    def test_risk_overlay_blocks_high_stack_large_preflop_call_regardless_of_competition_label(self):
        base = dict(
            hole_cards=["As", "Qs"],
            position="CO",
            num_players=4,
            pot=2600,
            current_bet=1800,
            to_call=1800,
            my_stack=8200,
            bb=10,
            initial_chips=1000,
            chip_state="active",
            total_chips=8200,
            allowed_actions=["fold", "call"],
        )

        results = []
        for competition_name in ("[Poker] Tournament S3", "[Poker] Playground S5"):
            state = _make_preflop_state(**base, competition_name=competition_name)
            with patch.object(self.engine, "_route_decision", return_value=Decision(
                action="call",
                amount=1800,
                confidence=0.82,
                reasoning="call strong broadway before overlay",
            )):
                results.append(self.engine.decide(state))

        self.assertEqual([r.action for r in results], ["fold", "fold"])

    def test_tournament_overlay_uses_profile_risk_threshold(self):
        engine = DecisionEngine()
        engine._profile = {
            "tournament_risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 5.0,
                "max_risk_pct_big_stack": 0.30,
                "max_facing_bb_big_stack": 200,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        state = _make_preflop_state(
            hole_cards=["As", "Qs"],
            position="CO",
            num_players=4,
            pot=2600,
            current_bet=1800,
            to_call=1800,
            my_stack=8200,
            bb=10,
            initial_chips=1000,
            competition_name="[Poker] Tournament S3",
            chip_state="active",
            total_chips=8200,
            allowed_actions=["fold", "call"],
        )
        with patch.object(engine, "_route_decision", return_value=Decision(
            action="call",
            amount=1800,
            confidence=0.82,
            reasoning="call strong broadway before overlay",
        )):
            result = engine.decide(state)

        self.assertEqual(result.action, "call")

    def test_tournament_overlay_uses_profile_premium_allowlist(self):
        engine = DecisionEngine()
        engine._profile = {
            "tournament_risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 5.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 100,
                "premium_preflop_hands": ["AA", "KK", "AQs"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        state = _make_preflop_state(
            hole_cards=["As", "Qs"],
            position="CO",
            num_players=4,
            pot=2600,
            current_bet=1800,
            to_call=1800,
            my_stack=8200,
            bb=10,
            initial_chips=1000,
            competition_name="[Poker] Tournament S3",
            chip_state="active",
            total_chips=8200,
            allowed_actions=["fold", "call"],
        )
        with patch.object(engine, "_route_decision", return_value=Decision(
            action="call",
            amount=1800,
            confidence=0.82,
            reasoning="call strong broadway before overlay",
        )):
            result = engine.decide(state)

        self.assertEqual(result.action, "call")

    def test_risk_overlay_context_keywords_do_not_create_competition_specific_strategy(self):
        engine = DecisionEngine()
        engine._profile = {
            "tournament_risk_overlay": {
                "enabled": True,
                "contexts": [
                    {
                        "name": "tournament",
                        "competition_name_keywords": ["tournament"],
                        "min_stack_multiple": 6.0,
                        "max_risk_pct_big_stack": 0.20,
                        "max_facing_bb_big_stack": 25.0,
                        "premium_preflop_hands": ["AA", "KK"],
                        "allow_postflop_relative_strength": ["NUTS"],
                    },
                    {
                        "name": "playground",
                        "competition_name_keywords": ["playground"],
                        "min_stack_multiple": 1.0,
                        "max_risk_pct_big_stack": 0.20,
                        "max_facing_bb_big_stack": 25.0,
                        "premium_preflop_hands": ["AA", "KK"],
                        "allow_postflop_relative_strength": ["NUTS"],
                    },
                ],
            }
        }
        base = dict(
            hole_cards=["Jh", "Ts"],
            position="CO",
            num_players=4,
            pot=500,
            current_bet=300,
            to_call=300,
            my_stack=16000,
            bb=10,
            initial_chips=10000,
            chip_state="active",
            total_chips=16000,
            allowed_actions=["fold", "call"],
        )

        decisions = []
        for competition_name in ("[Poker] Tournament S4", "[Poker] Playground S5"):
            state = _make_preflop_state(**base, competition_name=competition_name)
            with patch.object(engine, "_route_decision", return_value=Decision(
                action="call",
                amount=300,
                confidence=0.70,
                reasoning="call before shared overlay",
            )):
                decisions.append(engine.decide(state))

        self.assertEqual([d.action for d in decisions], ["fold", "fold"])

    def test_risk_overlay_does_not_use_competition_name_as_strategy_gate(self):
        engine = DecisionEngine()
        engine._profile = {
            "tournament_risk_overlay": {
                "enabled": True,
                "contexts": [
                    {
                        "name": "legacy-playground-context",
                        "competition_name_keywords": ["playground"],
                        "min_stack_multiple": 1.0,
                        "max_risk_pct_big_stack": 0.20,
                        "max_facing_bb_big_stack": 25.0,
                        "premium_preflop_hands": ["AA", "KK"],
                        "allow_postflop_relative_strength": ["NUTS"],
                    }
                ],
            }
        }
        state = _make_preflop_state(
            hole_cards=["Jh", "Ts"],
            position="CO",
            num_players=4,
            pot=500,
            current_bet=300,
            to_call=300,
            my_stack=16000,
            bb=10,
            initial_chips=10000,
            competition_name="[Poker] Tournament S4",
            chip_state="active",
            total_chips=16000,
            allowed_actions=["fold", "call"],
        )
        with patch.object(engine, "_route_decision", return_value=Decision(
            action="call",
            amount=300,
            confidence=0.70,
            reasoning="call before shared overlay",
        )):
            result = engine.decide(state)

        self.assertEqual(result.action, "fold")

    def test_risk_overlay_blocks_big_stack_medium_pot_bleed_at_5x(self):
        state = _make_preflop_state(
            hole_cards=["Qd", "Jh"],
            position="CO",
            num_players=4,
            pot=900,
            current_bet=450,
            to_call=450,
            my_stack=5000,
            bb=10,
            initial_chips=1000,
            chip_state="active",
            total_chips=5000,
            allowed_actions=["fold", "call"],
        )

        result = _apply_risk_overlay(
            Decision(action="call", amount=450, confidence=0.70, reasoning="call medium pot before overlay"),
            state,
            state["allowed_actions"],
            self.engine._profile,
        )

        self.assertEqual(result.action, "fold")
        self.assertIn("risk overlay", result.reasoning)

    def test_risk_overlay_preserves_postflop_nuts_even_at_big_stack_cap(self):
        state = _make_postflop_state(
            hole_cards=["Ah", "Kh"],
            board=["Qh", "Jh", "Th"],
            street="flop",
            num_players=3,
            pot=900,
            current_bet=450,
            to_call=450,
            my_stack=5000,
            bb=10,
            initial_chips=1000,
            total_chips=5000,
            allowed_actions=["fold", "call"],
        )

        result = _apply_risk_overlay(
            Decision(action="call", amount=450, confidence=0.95, reasoning="nuts", relative_strength="NUTS"),
            state,
            state["allowed_actions"],
            self.engine._profile,
        )

        self.assertEqual(result.action, "call")

    def test_risk_overlay_blocks_cumulative_non_nutted_commitment(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.50,
                "max_facing_bb_big_stack": 100.0,
                "max_cumulative_risk_pct": 0.12,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        state = _make_postflop_state(
            hole_cards=["Ks", "Kh"],
            board=["4s", "5s", "8h", "Ts"],
            street="turn",
            pot=1834,
            current_bet=703,
            to_call=703,
            my_stack=10024,
            bb=10,
            initial_chips=1000,
            total_chips=10587,
            allowed_actions=["fold", "call"],
        )
        state["hero_invested_this_hand"] = 549

        result = _apply_risk_overlay(
            Decision(action="call", amount=703, confidence=0.75, reasoning="strong but non-nutted", relative_strength="STRONG", hand_equity=0.72),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "fold")
        self.assertIn("cumulative_risk", result.reasoning)

    def test_risk_overlay_preserves_nuts_despite_cumulative_commitment(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.50,
                "max_facing_bb_big_stack": 100.0,
                "max_cumulative_risk_pct": 0.12,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        state = _make_postflop_state(
            street="river",
            pot=6300,
            current_bet=4231,
            to_call=4231,
            my_stack=4231,
            initial_chips=1000,
            total_chips=4370,
            allowed_actions=["fold", "call"],
        )
        state["hero_invested_this_hand"] = 139

        result = _apply_risk_overlay(
            Decision(action="call", amount=4231, confidence=0.95, reasoning="call nuts", relative_strength="NUTS", hand_equity=0.89),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "call")

    def test_risk_overlay_preserves_high_equity_made_hand_call_despite_cumulative_commitment(self):
        """A cumulative cap cannot fold a near-certain made hand at a payable price.

        Regression from Playground S7 table cmrdr04x: T9 made a straight and
        the overlay folded 92 into 215 after earlier value bets because its
        cumulative-risk calculation exceeded the virtual-stack cap.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
            }
        }
        state = _make_postflop_state(
            hole_cards=["Ts", "9d"],
            board=["Js", "7c", "8h", "3s", "2d"],
            street="river",
            pot=215,
            current_bet=92,
            to_call=92,
            my_stack=333,
            initial_chips=333,
            total_chips=333,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )
        state["hero_invested_this_hand"] = 301

        result = _apply_risk_overlay(
            Decision(action="call", amount=92, confidence=0.99, reasoning="made straight", relative_strength="STRONG", hand_equity=0.9955),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "call")
        self.assertNotIn("risk overlay: fold", result.reasoning)

    def test_risk_overlay_downgrades_high_equity_all_in_to_call_before_cumulative_cap(self):
        """At HIGH SPR the jam path must become a payable call, not a fold.

        The previous version of this test used SPR ~1.5 which is now
        correctly treated as a low-SPR committed zone where the jam is
        preserved.  This variant uses SPR ~15 to verify the high-SPR
        downgrade still works.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "proactive_no_call_max_spr": 3.0,
            }
        }
        state = _make_postflop_state(
            hole_cards=["Ts", "9d"],
            board=["Js", "7c", "8h", "3s", "2d"],
            street="river", pot=100, current_bet=40, to_call=40,
            my_stack=1500, initial_chips=1000, total_chips=1500,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )
        state["hero_invested_this_hand"] = 60

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=1500, confidence=0.99, reasoning="made straight", hand_equity=0.9955, spr=15.0),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "call")
        self.assertEqual(result.amount, 40)
        self.assertIn("high-equity", result.reasoning)

    def test_risk_overlay_keeps_catastrophic_high_equity_call_capped(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
            }
        }
        state = _make_postflop_state(
            street="river", pot=500, current_bet=200, to_call=200,
            my_stack=333, initial_chips=333, total_chips=333,
            allowed_actions=["fold", "call"],
        )
        state["hero_invested_this_hand"] = 150

        result = _apply_risk_overlay(
            Decision(action="call", amount=200, confidence=0.90, reasoning="high equity but too much stack", hand_equity=0.95),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "fold")
        self.assertIn("risk overlay", result.reasoning)

    def test_risk_overlay_downgrades_medium_equity_jam_to_call_above_pot_odds(self):
        """A postflop jam candidate with equity clearly above pot odds but
        below the is_strong_postflop_candidate floor (0.70) must become a
        bounded legal call, not a fold.

        Regression from Playground S7 table cmrftcy8: A9 on 824-9 turn,
        0.67 equity facing 36 into 119 (23% pot odds needed). The jam-or-fold
        path sets relative_strength=None, so the 0.70 floor excluded it from
        all guards and the cumulative cap folded a massively +EV call.

        EV of call: 0.67*119 - 0.33*36 = +68.1 chips. Folding was a clear leak.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "proactive_no_call_min_equity": 0.70,
            }
        }
        state = _make_postflop_state(
            hole_cards=["9s", "As"],
            board=["8d", "2c", "4d", "9h"],
            street="turn", pot=119, current_bet=36, to_call=36,
            my_stack=333, initial_chips=333, total_chips=333,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )
        state["hero_invested_this_hand"] = 301

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=333, confidence=0.845,
                     reasoning="JAM: EHS 0.67 >= 0.55 (SPR 2.8)",
                     relative_strength=None, hand_equity=0.6725),
            state, state["allowed_actions"], profile,
        )

        # Must become a bounded call, not a fold
        self.assertEqual(result.action, "call")
        self.assertEqual(result.amount, 36)

    def test_risk_overlay_medium_equity_guard_does_not_save_low_equity(self):
        """A jam candidate with equity below the pot-odds-plus-margin threshold
        must still be folded by the cumulative cap. The guard only rescues
        genuinely profitable calls."""
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "proactive_no_call_min_equity": 0.70,
            }
        }
        # Pot 100, to_call 50 => pot odds = 33%. Margin 15% => need 48%.
        # 0.35 equity is below 48%, so this must fold.
        state = _make_postflop_state(
            street="turn", pot=100, current_bet=50, to_call=50,
            my_stack=333, initial_chips=333, total_chips=333,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )
        state["hero_invested_this_hand"] = 200

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=333, confidence=0.6,
                     reasoning="JAM: weak jam",
                     relative_strength=None, hand_equity=0.35),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "fold")

    def test_risk_overlay_medium_equity_guard_respects_stack_pct_cap(self):
        """A medium-equity jam candidate where the call exceeds the
        preserve_call_max_stack_pct must still fold — the guard must not
        rescue catastrophic calls."""
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "preserve_high_equity_call_floor": 0.85,
                "preserve_high_equity_call_max_stack_pct": 0.40,
                "proactive_no_call_min_equity": 0.70,
            }
        }
        # to_call 200 into stack 333 => 60% of stack > 40% cap
        # Equity 0.65 is well above pot odds, but call is not affordable.
        state = _make_postflop_state(
            street="turn", pot=200, current_bet=200, to_call=200,
            my_stack=333, initial_chips=333, total_chips=333,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )
        state["hero_invested_this_hand"] = 150

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=333, confidence=0.8,
                     reasoning="JAM: jam it",
                     relative_strength=None, hand_equity=0.65),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "fold")

    def test_risk_overlay_does_not_fold_preflop_open_raise_by_cumulative_cap(self):
        """A standard preflop open-raise must not be folded by the cumulative-risk cap.

        Regression from Playground S7 live play (2026-07-11): QQ, JJ, TT, AK,
        AQ, AJs, KTs, and similar premium/speculative hands were folded preflop
        406 times because the cumulative-risk cap (25%) triggered on normal
        raise sizing. With a proxy stack of 333 and a 3bb raise to 30 chips,
        cumulative_risk = 30/333 = 9% — well under cap. But when totalCommittedChips
        carried blinds/ante from earlier in the hand, the cumulative exceeded 25%
        and the overlay folded QQ/JJ/TT/AK/AQ instead of raising.

        The cumulative cap exists to prevent *postflop* over-commitment to
        speculative draws/medium hands — it must not destroy preflop raises.
        Only AA/KK were exempted (premium_preflop_hands), leaving every other
        playable hand unable to raise preflop.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        # QQ from UTG, proxy stack 333, standard 3bb raise to 30.
        # hero_invested_this_hand=70 (blinds + prior cumulative carryover from
        # Arena totalCommittedChips, observed in live logs).
        # cumulative = (70 + 30) / 333 = 30% > 25% cap → was folded.
        state = _make_preflop_state(
            hole_cards=["Qh", "Qc"],
            position="UTG",
            num_players=4,
            pot=5,
            current_bet=1,
            to_call=1,
            my_stack=333,
            bb=1,
            initial_chips=333,
            total_chips=333,
            allowed_actions=["fold", "call", "raise", "all-in"],
            max_raise=333,
        )
        state["hero_invested_this_hand"] = 70

        result = _apply_risk_overlay(
            Decision(action="raise", amount=30, confidence=0.90,
                     reasoning="Open-raise QQ"),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "raise")
        self.assertNotIn("cumulative_risk", result.reasoning)

    def test_risk_overlay_does_not_fold_preflop_threebet_by_cumulative_cap(self):
        """A preflop 3-bet must not be folded by the cumulative-risk cap.

        Regression from Playground S7: 99/AQ/JTs 3-bets were folded 126 times.
        The 3-bet sizing (~60-90 chips on a 200-333 stack) plus committed blinds
        exceeded the 25% cumulative cap, folding legitimate 3-bets.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        # 99 3-bet facing a 3bb open. pot=40, to_call=30, my_stack=333.
        # hero_invested=10 (SB), 3-bet to 90. cumulative=(10+90)/333=30%.
        # risk_pct=90/333=27%, but the risk_pct guard has stack_multiple ramp:
        # at stack_multiple=1.0 the risk ramp doesn't apply (min is 1.5),
        # so risk_pct=27% > max_risk_pct=20% would also block.
        # Use a realistic 3-bet size: 3x the open = 90 chips.
        # With my_stack=500 and 3-bet to 90: risk_pct=18% < 20%.
        # cumulative=(10+90)/500=20% -- under cap.
        # With invested=130: cumulative=(130+90)/500=44% > 25%.
        state = _make_preflop_state(
            hole_cards=["9c", "9h"],
            position="MP",
            num_players=4,
            pot=40,
            current_bet=30,
            to_call=30,
            my_stack=500,
            bb=10,
            initial_chips=500,
            total_chips=500,
            allowed_actions=["fold", "call", "raise", "all-in"],
            max_raise=500,
        )
        state["hero_invested_this_hand"] = 130

        result = _apply_risk_overlay(
            Decision(action="raise", amount=90, confidence=0.85,
                     reasoning="3-bet 99"),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "raise")

    def test_risk_overlay_does_not_fold_preflop_premium_all_in_by_cumulative_cap(self):
        """A preflop all-in of a premium hand (JJ/AKs/TT/QQ) must not be folded.

        Regression from Playground S7 live play (2026-07-11 post 13:30 fix):
        the cumulative-risk cap still folded preflop *all-ins* of JJ, AKs,
        and TT in the jam-fold zone (SPR ~2, 40bb effective). These are
        top-3% hands that the jam-fold module correctly identifies as shove-
        worthy; folding them facing a 3bb raise is a catastrophic EV leak.

        ``premium_preflop_hands`` in the canonical PVP profile must cover the
        standard "never fold preflop" set (AA/KK/QQ/JJ/TT/AKs/AKo/AQs), not
        just AA/KK. The cap retains its bankroll-protection purpose for
        genuinely speculative hands (JTs, 98s, etc.).
        """
        # Use the canonical production profile, not a hand-rolled config.
        canonical = StrategyProfile.load("strategy_profile_pvp_v4.yaml")
        profile = canonical.data

        # JJ facing a 3bb raise, 40bb (80 chip) stack — jam-fold zone.
        # This mirrors the live fold: cumulative_risk=100% cap=25%.
        state = _make_preflop_state(
            hole_cards=["Js", "Jh"],
            position="CO",
            num_players=2,
            pot=5,
            current_bet=3,
            to_call=30,
            my_stack=80,
            bb=10,
            initial_chips=1000,
            total_chips=1000,
            allowed_actions=["fold", "call", "raise", "all-in"],
            max_raise=80,
        )
        state["hero_invested_this_hand"] = 0

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=80, confidence=0.90,
                     reasoning="3-bet JJ group 1 [amount->all-in]"),
            state, state["allowed_actions"], profile,
        )

        self.assertNotEqual(result.action, "fold",
            "JJ preflop all-in must not be folded by cumulative cap in the "
            "canonical PVP profile — this is a top-3% hand")

    def test_risk_overlay_still_folds_preflop_all_in_above_cumulative_cap(self):
        """Preflop all-ins above the cumulative cap must still be folded.

        The fix exempts normal preflop raises, but a preflop all-in that risks
        the entire stack on a non-premium hand must remain capped — this is
        the overlay's core bankroll-protection purpose for preflop.
        """
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "max_cumulative_risk_pct": 0.25,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        # Non-premium hand all-in preflop. JTs is not AA/KK.
        state = _make_preflop_state(
            hole_cards=["Jh", "Th"],
            position="BTN",
            num_players=2,
            pot=5,
            current_bet=1,
            to_call=0,
            my_stack=333,
            bb=1,
            initial_chips=333,
            total_chips=333,
            allowed_actions=["fold", "raise", "all-in"],
            max_raise=333,
        )
        state["hero_invested_this_hand"] = 0

        result = _apply_risk_overlay(
            Decision(action="all_in", amount=333, confidence=0.60,
                     reasoning="Open-jam JTs"),
            state, state["allowed_actions"], profile,
        )

        self.assertEqual(result.action, "fold")
        self.assertIn("cumulative_risk", result.reasoning)

    def test_tournament_overlay_preserves_low_risk_aggression(self):
        state = _make_preflop_state(
            hole_cards=["Kd", "Kc"],
            position="BTN",
            num_players=2,
            pot=120,
            current_bet=20,
            to_call=20,
            my_stack=8200,
            bb=10,
            initial_chips=1000,
            competition_name="[Poker] Tournament S3",
            chip_state="active",
            total_chips=8200,
            allowed_actions=["fold", "call", "raise", "all-in"],
            max_raise=8200,
        )
        with patch.object(self.engine, "_route_decision", return_value=Decision(
            action="raise",
            amount=80,
            confidence=0.90,
            reasoning="value raise before overlay",
        )):
            result = self.engine.decide(state)

        self.assertEqual(result.action, "raise")
        self.assertGreater(result.amount, 0)

    def test_risk_overlay_resolves_opponent_count_alias(self):
        engine = DecisionEngine()
        engine._profile = {
            "tournament_risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.10,
                "max_facing_bb_big_stack": 25.0,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            }
        }
        state = _make_preflop_state(
            opponent_count=5,
            to_call=300,
            current_bet=300,
            my_stack=8000,
            total_chips=8000,
            initial_chips=1000,
            allowed_actions=["fold", "call"],
        )
        state.pop("num_players", None)
        result = _apply_risk_overlay(
            Decision(action="call", amount=300, confidence=0.70, reasoning="call before overlay"),
            state,
            state["allowed_actions"],
            engine._profile,
        )

        self.assertEqual(result.action, "fold")
        self.assertIn("players=6", result.reasoning)

    def test_risk_overlay_does_not_fold_strong_proactive_no_call_spot(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "allow_postflop_relative_strength": ["NUTS"],
                "proactive_no_call_strong_relative_strength": ["STRONG", "NUTS"],
                "proactive_no_call_min_equity": 0.70,
                "proactive_no_call_max_spr": 3.0,
                "proactive_no_call_value_bet_pot_frac": 0.60,
                "proactive_no_call_value_bet_stack_cap": 0.18,
            }
        }
        state = _make_postflop_state(
            street="flop",
            to_call=0,
            current_bet=0,
            pot=450,
            my_stack=900,
            total_chips=1100,
            initial_chips=1000,
            min_raise=40,
            max_raise=900,
            allowed_actions=["check", "raise", "all-in"],
        )

        result = _apply_risk_overlay(
            Decision(
                action="all_in",
                amount=900,
                confidence=0.86,
                reasoning="low SPR strong value jam",
                hand_equity=0.72,
                relative_strength="STRONG",
                spr=2.0,
            ),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "check")
        self.assertEqual(result.amount, 0)
        self.assertIn("check instead of proactive all_in", result.reasoning)

    def test_risk_overlay_checks_strong_no_call_spot_when_bet_unavailable(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "allow_postflop_relative_strength": ["NUTS"],
                "proactive_no_call_strong_relative_strength": ["STRONG"],
            }
        }
        state = _make_postflop_state(
            to_call=0,
            pot=500,
            my_stack=1000,
            total_chips=1500,
            initial_chips=1000,
            allowed_actions=["check", "all-in"],
        )

        result = _apply_risk_overlay(
            Decision(
                action="all_in",
                amount=1000,
                confidence=0.80,
                reasoning="strong jam",
                hand_equity=0.75,
                relative_strength="STRONG",
                spr=2.0,
            ),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "check")
        self.assertIn("check instead of proactive all_in", result.reasoning)

    def test_risk_overlay_checks_oversized_strong_raise_no_call_spot(self):
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "allow_postflop_relative_strength": ["NUTS"],
                "proactive_no_call_strong_relative_strength": ["STRONG"],
            }
        }
        state = _make_postflop_state(
            to_call=0,
            pot=500,
            my_stack=1000,
            total_chips=1500,
            initial_chips=1000,
            allowed_actions=["check", "raise"],
        )

        result = _apply_risk_overlay(
            Decision(
                action="raise",
                amount=500,
                confidence=0.80,
                reasoning="oversized strong raise",
                hand_equity=0.75,
                relative_strength="STRONG",
                spr=2.0,
            ),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "check")
        self.assertIn("check instead of proactive raise", result.reasoning)

    def test_risk_overlay_never_folds_strong_zero_call_when_check_unavailable(self):
        """S5 regression: J9 straight EHS=.905, to_call=0 was converted to fold."""
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "allow_postflop_relative_strength": ["NUTS"],
                "proactive_no_call_strong_relative_strength": ["STRONG"],
                "proactive_no_call_min_equity": 0.70,
            }
        }
        state = _make_postflop_state(
            street="river",
            hole_cards=["9c", "Jh"],
            board=["Ts", "8d", "2c", "Qh", "7s"],
            to_call=0,
            current_bet=0,
            pot=450,
            my_stack=1205,
            total_chips=1288,
            initial_chips=1000,
            allowed_actions=["fold", "raise"],
            min_raise=80,
            max_raise=1205,
        )

        result = _apply_risk_overlay(
            Decision(
                action="raise",
                amount=500,
                confidence=0.90,
                reasoning="Overbet strong hand on river vs station",
                hand_equity=0.905,
                relative_strength="STRONG",
                spr=2.7,
            ),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertNotEqual(result.action, "fold")
        self.assertEqual(result.action, "raise")

    def test_risk_overlay_calls_instead_of_folding_strong_facing_price(self):
        """S5 regression: K9 strong turn raise became fold facing a payable price."""
        profile = {
            "risk_overlay": {
                "enabled": True,
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "allow_postflop_relative_strength": ["NUTS"],
                "proactive_no_call_strong_relative_strength": ["STRONG"],
                "proactive_no_call_min_equity": 0.70,
            }
        }
        state = _make_postflop_state(
            street="turn",
            hole_cards=["Kd", "9d"],
            board=["Ks", "9c", "2h", "4s"],
            to_call=54,
            current_bet=54,
            pot=260,
            my_stack=1301,
            total_chips=1382,
            initial_chips=1000,
            allowed_actions=["fold", "call", "raise"],
            min_raise=108,
            max_raise=1301,
        )

        result = _apply_risk_overlay(
            Decision(
                action="raise",
                amount=300,
                confidence=0.86,
                reasoning="Check-raise strong hand OOP vs station",
                hand_equity=0.7967,
                relative_strength="STRONG",
                spr=2.5,
            ),
            state,
            state["allowed_actions"],
            profile,
        )

        self.assertEqual(result.action, "call")
        self.assertEqual(result.amount, 54)
        self.assertIn("call instead of proactive raise", result.reasoning)

    def test_bet_sizing_resolves_player_count_alias_for_num_opponents(self):
        engine = DecisionEngine()
        state = _make_postflop_state(playerCount=6, pot=100, my_stack=1000)
        state.pop("num_players", None)
        captured = {}

        def fake_choose_size(situation, min_raise, max_raise, profile=None):
            captured["num_opponents"] = situation["num_opponents"]
            return min_raise

        decision = Decision(action="raise", amount=50, confidence=0.8, reasoning="value")
        with patch("src.bet_sizing.choose_size", side_effect=fake_choose_size):
            engine._apply_bet_sizing(decision, state)

        self.assertEqual(captured["num_opponents"], 5)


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
