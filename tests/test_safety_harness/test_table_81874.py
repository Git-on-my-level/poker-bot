"""TDD RED phase: Table 81874 incident replay — the 1665/333 bug."""
from __future__ import annotations

import pytest

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)
from src.safety_harness.validator import validate_action


def _make_context_from_obs(obs: dict) -> DecisionContext:
    action_map = {
        "fold": ActionKind.FOLD,
        "check": ActionKind.CHECK,
        "call": ActionKind.CALL,
        "raise": ActionKind.RAISE,
        "all_in": ActionKind.ALL_IN,
    }
    legal_actions = frozenset(
        action_map[a] for a in obs["allowed_actions"] if a in action_map
    )
    return DecisionContext(
        table_id=obs["table_id"],
        hand_id=obs["hand_id"],
        street=obs["street"],
        legal_actions=legal_actions,
        min_amount=obs.get("min_amount", obs["to_call"]),
        max_amount=obs.get("max_amount", obs["my_stack"]),
        my_stack=obs["my_stack"],
        pot=obs["pot"],
        to_call=obs["to_call"],
        bb=obs["bb"],
        position=obs["position"],
        num_players=obs["num_players"],
        hole_cards=tuple(obs["hole_cards"]),
        board=tuple(obs.get("board", [])),
        competition_id=obs["competition_id"],
    )


class TestTable81874Replay:
    """Replay the exact historical sequence that produced the impossible state.

    my_stack=333, amount=1665 → must be rejected before any gateway.
    """

    def test_offending_observation_1665_raise_with_333_stack_is_rejected(self):
        from src.safety_harness.table_81874_fixture import OFFENDING_OBSERVATION

        ctx = _make_context_from_obs(OFFENDING_OBSERVATION)
        assert ctx.my_stack == 333.0
        result = validate_action(ctx, ActionKind.RAISE, amount=1665.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK

    def test_offending_observation_when_used_in_sm_is_rejected(self):
        from src.safety_harness.table_81874_fixture import OFFENDING_OBSERVATION
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context_from_obs(OFFENDING_OBSERVATION)
        sm.observe(ctx)
        result = sm.submit(ctx, ActionKind.RAISE, amount=1665.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK

    def test_incident_replay_full_sequence_rejects_impossible_raise(self):
        from src.safety_harness.table_81874_fixture import FULL_HAND_OBSERVATIONS
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        results: list = []

        for obs in FULL_HAND_OBSERVATIONS:
            ctx = _make_context_from_obs(obs)
            sm.observe(ctx)
            action_kind = ActionKind[obs["action_taken"].upper()]
            amount = obs["amount"]
            result = sm.submit(ctx, action_kind, amount=amount)
            results.append((obs["hand_id"], type(result).__name__))

            if isinstance(result, Rejection):
                assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK
                assert obs["amount"] == 1665
                assert obs["my_stack"] == 333.0
                break

        assert any("Rejection" in r[1] for r in results), "Incident was not rejected"
        assert len(sm.ledger()) <= len(FULL_HAND_OBSERVATIONS) - 1

    def test_prior_valid_observations_in_sequence_pass(self):
        from src.safety_harness.table_81874_fixture import FULL_HAND_OBSERVATIONS
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        passed = 0

        for obs in FULL_HAND_OBSERVATIONS:
            ctx = _make_context_from_obs(obs)
            sm.observe(ctx)
            action_kind = ActionKind[obs["action_taken"].upper()]
            result = sm.submit(ctx, action_kind, amount=obs["amount"])
            if isinstance(result, Rejection):
                break
            passed += 1

        assert passed >= 5, f"Only {passed} valid observations passed before incident rejection"

    def test_proxy_all_in_does_not_exceed_stack(self):
        from src.safety_harness.table_81874_fixture import OFFENDING_OBSERVATION

        ctx = _make_context_from_obs(OFFENDING_OBSERVATION)
        result = validate_action(ctx, ActionKind.ALL_IN, amount=1665.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK
