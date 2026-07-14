"""TDD RED phase: extended Arena SM — duplicate delivery, restart, ambiguous transport, stale version, decision identity uniqueness."""
from __future__ import annotations

import pytest

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)
from src.safety_harness.arena_state_machine import ArenaStateMachine


def _make_context(hand_id="h-1", observation_version="v1", **overrides):
    defaults = dict(
        table_id="t-1",
        hand_id=hand_id,
        observation_version=observation_version,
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


class TestDuplicateDelivery:
    """Same observation version delivered twice → second is rejected."""

    def test_duplicate_observation_without_submit_rejected(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        assert sm.observe(ctx) is True
        result = sm.observe(ctx)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.DUPLICATE_DELIVERY

    def test_duplicate_observation_after_submit_rejected(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        result = sm.observe(ctx)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.DUPLICATE_DELIVERY

    def test_different_version_same_hand_accepted(self):
        sm = ArenaStateMachine(seed=42)
        ctx1 = _make_context(hand_id="h-1", observation_version="v1")
        assert sm.observe(ctx1) is True
        ctx2 = _make_context(hand_id="h-1", observation_version="v2", pot=60.0)
        result = sm.observe(ctx2)
        assert result is True


class TestStaleObservationVersion:
    """Stale observation by version (not just hand_id)."""

    def test_older_version_rejected_when_newer_exists(self):
        sm = ArenaStateMachine(seed=42)
        ctx_v2 = _make_context(hand_id="h-1", observation_version="v2")
        assert sm.observe(ctx_v2) is True
        sm.submit(ctx_v2, ActionKind.FOLD, amount=0.0)

        ctx_v1 = _make_context(hand_id="h-1", observation_version="v1")
        result = sm.observe(ctx_v1)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.STALE_OBSERVATION

    def test_same_hand_new_version_accepted(self):
        sm = ArenaStateMachine(seed=42)
        ctx_v1 = _make_context(hand_id="h-1", observation_version="v1")
        assert sm.observe(ctx_v1) is True
        sm.submit(ctx_v1, ActionKind.FOLD, amount=0.0)

        ctx_v2 = _make_context(hand_id="h-2", observation_version="v1")
        assert sm.observe(ctx_v2) is True

        ctx_v1b = _make_context(hand_id="h-1", observation_version="v1b", pot=60.0)
        result = sm.observe(ctx_v1b)
        assert result is True


class TestRestartReconstruction:
    """SM can be reconstructed from a ledger and correctly rejects re-dispatch."""

    def test_restart_from_ledger_rejects_known_command(self):
        sm1 = ArenaStateMachine(seed=42)
        ctx1 = _make_context(hand_id="h-1", observation_version="v1")
        sm1.observe(ctx1)
        sm1.submit(ctx1, ActionKind.FOLD, amount=0.0)

        ctx2 = _make_context(hand_id="h-2", observation_version="v1")
        sm1.observe(ctx2)
        sm1.submit(ctx2, ActionKind.CALL, amount=10.0)

        ledger = sm1.ledger()
        sm2 = ArenaStateMachine.restart_from_ledger(ledger, seed=42)

        result = sm2.observe(ctx1)
        assert isinstance(result, Rejection)
        assert result.reason in (RejectionReason.DUPLICATE_DELIVERY, RejectionReason.STALE_OBSERVATION)

        result2 = sm2.observe(ctx2)
        assert isinstance(result2, Rejection)

    def test_restart_allows_new_observation(self):
        sm1 = ArenaStateMachine(seed=42)
        ctx1 = _make_context(hand_id="h-1", observation_version="v1")
        sm1.observe(ctx1)
        sm1.submit(ctx1, ActionKind.FOLD, amount=0.0)
        ledger = sm1.ledger()

        sm2 = ArenaStateMachine.restart_from_ledger(ledger, seed=42)
        ctx2 = _make_context(hand_id="h-2", observation_version="v1")
        assert sm2.observe(ctx2) is True
        result = sm2.submit(ctx2, ActionKind.CALL, amount=10.0)
        assert isinstance(result, ActionIntent)
        assert len(sm2.ledger()) == 2

    def test_restart_preserves_ledger(self):
        sm1 = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm1.observe(ctx)
        sm1.submit(ctx, ActionKind.FOLD, amount=0.0)
        ledger = sm1.ledger()

        sm2 = ArenaStateMachine.restart_from_ledger(ledger, seed=42)
        assert len(sm2.ledger()) == 1
        assert sm2.ledger()[0]["action"] == "FOLD"


class TestAmbiguousTransport:
    """Ambiguous transport outcome — non-retryable until reconciled."""

    def test_ambiguous_submit_explicitly(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        result = sm.submit(ctx, ActionKind.CALL, amount=10.0, ambiguous=True)
        assert isinstance(result, ActionIntent)
        assert len(sm.ledger()) == 1
        assert sm.ledger()[0]["status"] == "pending"

    def test_ambiguous_command_blocks_resubmit(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.CALL, amount=10.0, ambiguous=True)

        sm2 = ArenaStateMachine.restart_from_ledger(sm.ledger(), seed=42)
        result = sm2.observe(ctx)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMBIGUOUS_COMMAND

    def test_reconcile_confirmed_unlocks_for_new_observations_only(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.CALL, amount=10.0, ambiguous=True)

        cid = sm._command_id(ctx)
        assert sm.reconcile(cid, confirmed=True) is True

        result = sm.observe(ctx)
        assert isinstance(result, Rejection)

        ctx2 = _make_context(hand_id="h-2")
        assert sm.observe(ctx2) is True

    def test_reconcile_rejected_allows_reobserve(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.CALL, amount=10.0, ambiguous=True)

        cid = sm._command_id(ctx)
        assert sm.reconcile(cid, confirmed=False) is True

        result = sm.observe(ctx)
        assert result is True
        result2 = sm.submit(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(result2, ActionIntent)

    def test_reconcile_unknown_id_returns_false(self):
        sm = ArenaStateMachine(seed=42)
        assert sm.reconcile("nonexistent", confirmed=True) is False


class TestDecisionIdentityUniqueness:
    """One decision identity produces at most one command across restart/ambiguity."""

    def test_one_command_per_identity_direct(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        r1 = sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        assert isinstance(r1, ActionIntent)

        r2 = sm.submit(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(r2, Rejection)

    def test_one_command_per_identity_after_restart(self):
        sm1 = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm1.observe(ctx)
        sm1.submit(ctx, ActionKind.FOLD, amount=0.0)

        sm2 = ArenaStateMachine.restart_from_ledger(sm1.ledger(), seed=42)
        sm2.observe(ctx)
        r = sm2.submit(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(r, Rejection)

    def test_one_command_per_identity_ambiguous_until_reconciled(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.CALL, amount=10.0, ambiguous=True)

        sm2 = ArenaStateMachine.restart_from_ledger(sm.ledger(), seed=42)
        r = sm2.observe(ctx)
        assert isinstance(r, Rejection)

        cid = sm2._command_id(ctx)
        sm2.reconcile(cid, confirmed=False)

        assert sm2.observe(ctx) is True
        r3 = sm2.submit(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(r3, ActionIntent)
        assert len(sm2.ledger()) == 2

    def test_two_contexts_same_hand_different_versions_two_commands_allowed(self):
        sm = ArenaStateMachine(seed=42)
        ctx1 = _make_context(hand_id="h-1", observation_version="v1")
        sm.observe(ctx1)
        r1 = sm.submit(ctx1, ActionKind.FOLD, amount=0.0)
        assert isinstance(r1, ActionIntent)

        ctx2 = _make_context(hand_id="h-1", observation_version="v2", pot=60.0)
        sm.observe(ctx2)
        r2 = sm.submit(ctx2, ActionKind.CALL, amount=10.0)
        assert isinstance(r2, ActionIntent)
        assert len(sm.ledger()) == 2


class TestNoStateMutation:
    """observe and submit must not mutate the context."""

    def test_observe_does_not_mutate_context(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        original_stack = ctx.my_stack
        original_pot = ctx.pot
        sm.observe(ctx)
        assert ctx.my_stack == original_stack
        assert ctx.pot == original_pot

    def test_submit_does_not_mutate_context(self):
        sm = ArenaStateMachine(seed=42)
        ctx = _make_context()
        sm.observe(ctx)
        sm.submit(ctx, ActionKind.FOLD, amount=0.0)
        assert ctx.my_stack == 333.0
        assert ctx.pot == 50.0
