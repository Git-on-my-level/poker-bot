"""TDD RED phase: deterministic fake Arena command state machine."""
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


def _make_context(table_id="t-1", hand_id="h-1", **overrides):
    defaults = dict(
        table_id=table_id,
        hand_id=hand_id,
        street="preflop",
        legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN]),
        min_amount=2.0,
        max_amount=100.0,
        my_stack=333.0,
        pot=50.0,
        to_call=10.0,
        bb=2.0,
        position="BTN",
        num_players=6,
        hole_cards=("Ah", "Kh"),
        board=(),
        competition_id="comp-1",
    )
    defaults.update(overrides)
    return DecisionContext(**defaults)


class TestArenaStateMachine:
    def test_initial_state_accepts_observation(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        assert sm.observe(ctx) is True

    def test_second_observation_for_same_table_hand_ok_if_stale_not_set(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx1 = _make_context(table_id="t-1", hand_id="h-1", observation_version="v1")
        assert sm.observe(ctx1) is True
        ctx2 = _make_context(table_id="t-1", hand_id="h-1", observation_version="v2", pot=60.0)
        assert sm.observe(ctx2) is True

    def test_one_command_per_observation(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        result = sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        assert isinstance(result, ActionIntent)
        # second submit with same context is rejected
        result2 = sm.submit(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(result2, Rejection)
        assert result2.reason == RejectionReason.DUPLICATE_COMMAND

    def test_stale_observation_rejected(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx1 = _make_context(table_id="t-1", hand_id="h-1", observation_version="v1")
        sm.observe(ctx1)
        sm.submit(ctx1, ActionKind.FOLD, amount=0.0)
        ctx2 = _make_context(table_id="t-1", hand_id="h-2")
        sm.observe(ctx2)
        result = sm.observe(ctx1)
        assert isinstance(result, Rejection)
        assert result.reason in (RejectionReason.STALE_OBSERVATION, RejectionReason.DUPLICATE_DELIVERY)

    def test_illegal_command_sequence_rejected(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context(legal_actions=frozenset([ActionKind.FOLD]))
        sm.observe(ctx)
        result = sm.submit(ctx, ActionKind.RAISE, amount=50.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.ILLEGAL_ACTION

    def test_command_without_observation_rejected(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        result = sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        assert isinstance(result, Rejection)

    def test_ledger_records_all_commands(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        ledger = sm.ledger()
        assert len(ledger) == 1
        assert ledger[0]["action"] == "FOLD"

    def test_ledger_is_monotonic(self):
        from src.safety_harness.arena_state_machine import ArenaStateMachine

        sm = ArenaStateMachine(seed=42)
        ctx1 = _make_context(table_id="t-1", hand_id="h-1")
        sm.observe(ctx1)
        sm.submit(ctx1, ActionKind.FOLD, amount=0.0)
        assert len(sm.ledger()) == 1
        ctx2 = _make_context(table_id="t-1", hand_id="h-2")
        sm.observe(ctx2)
        sm.submit(ctx2, ActionKind.CALL, amount=10.0)
        assert len(sm.ledger()) == 2
