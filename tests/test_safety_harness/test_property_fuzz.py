"""TDD RED phase: deterministic seeded property/fuzz tests — stdlib random only, 10k cases.

Properties:
- Legal action bounds
- Amount <= observed stack
- Check requires zero to_call
- Call exactness
- No state mutation from observe or submit
- One decision identity → at most one command
"""
from __future__ import annotations

import os
import random

import pytest

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)
from src.safety_harness.validator import validate_action
from src.safety_harness.arena_state_machine import ArenaStateMachine

PROPERTY_CASE_COUNT = 10000
SEED = 0x7AB1C99


def _make_rng(case_i: int, offset: int = 0) -> random.Random:
    rng = random.Random()
    rng.seed(SEED + case_i * 7 + offset)
    return rng


def _rand_action_kinds(rng: random.Random) -> frozenset[ActionKind]:
    all_kinds = list(ActionKind)
    count = rng.randint(1, len(all_kinds))
    return frozenset(rng.sample(all_kinds, count))


def _rand_context(rng: random.Random) -> DecisionContext:
    streets = ["preflop", "flop", "turn", "river"]
    positions = ["UTG", "MP", "HJ", "CO", "BTN", "SB", "BB"]
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
    suits = ["h", "d", "c", "s"]
    cards = [r + s for r in ranks for s in suits]

    hole = rng.sample(cards, 2)
    board_len = rng.randint(0, 5)
    board = rng.sample([c for c in cards if c not in hole], board_len)

    my_stack = round(rng.uniform(1, 20000), 2)
    to_call = round(rng.uniform(0, my_stack * 2), 2)
    pot = round(rng.uniform(1, 10000), 2)
    bb = round(rng.choice([1.0, 2.0, 2.5, 5.0, 10.0, 50.0, 100.0]), 2)

    legal_actions = _rand_action_kinds(rng)
    min_amount = round(rng.uniform(0, max(my_stack, to_call) * 2), 2)
    max_amount = round(rng.uniform(min_amount, my_stack * 2), 2)

    return DecisionContext(
        table_id=f"t-{rng.randint(0, 9999)}",
        hand_id=f"h-{rng.randint(0, 99999)}",
        observation_version=f"v{rng.randint(0, 999)}",
        street=rng.choice(streets),
        legal_actions=legal_actions,
        min_amount=min_amount,
        max_amount=max_amount,
        my_stack=my_stack,
        pot=pot,
        to_call=to_call,
        bb=bb,
        position=rng.choice(positions),
        num_players=rng.randint(2, 9),
        hole_cards=tuple(hole),
        board=tuple(board),
        competition_id=f"comp-{rng.randint(0, 999)}",
    )


def _ctx_with_legal(ctx: DecisionContext, actions: frozenset[ActionKind]) -> DecisionContext:
    return DecisionContext(
        table_id=ctx.table_id,
        hand_id=ctx.hand_id,
        observation_version=ctx.observation_version,
        street=ctx.street,
        legal_actions=actions,
        min_amount=ctx.min_amount,
        max_amount=ctx.max_amount,
        my_stack=ctx.my_stack,
        pot=ctx.pot,
        to_call=ctx.to_call,
        bb=ctx.bb,
        position=ctx.position,
        num_players=ctx.num_players,
        hole_cards=ctx.hole_cards,
        board=ctx.board,
        competition_id=ctx.competition_id,
    )


_FAILING_SEEDS: list[tuple[int, int, str]] = []


def _record_failure(case_i: int, detail: str):
    _FAILING_SEEDS.append((SEED, case_i, detail))


def _save_seed_artifact(path: str = "/workspace/poker-bot/data/failing_seeds.txt"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for seed, idx, detail in _FAILING_SEEDS:
            f.write(f"{seed}\t{idx}\t{detail}\n")


# ── Property 1: legal action bounds ──────────────────────────────────

class TestPropertyLegalBounds:
    def test_action_in_legal_set_or_rejected(self):
        failures = []
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i)
            ctx = _rand_context(rng)

            for kind in ActionKind:
                amount = round(rng.uniform(0, ctx.my_stack * 3), 2)
                result = validate_action(ctx, kind, amount)

                if not isinstance(result, (ActionIntent, Rejection)):
                    failures.append(f"Case {i}: unexpected type {type(result)}")
                elif isinstance(result, ActionIntent):
                    assert result.kind == kind, f"Case {i}: kind mismatch"

            if failures:
                _record_failure(i, "; ".join(failures))
                pytest.fail("; ".join(failures))

    def test_legal_fold_always_accepted(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 1)
            ctx = _rand_context(rng)
            ctx_with_fold = _ctx_with_legal(
                ctx, frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN])
            )
            result = validate_action(ctx_with_fold, ActionKind.FOLD, amount=0.0)
            assert isinstance(result, ActionIntent), f"Case {i}: FOLD should always be accepted when legal"
            assert result.kind == ActionKind.FOLD


# ── Property 2: amount <= stack ──────────────────────────────────────

class TestPropertyAmountStack:
    def test_amount_never_exceeds_observed_stack(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 2)
            ctx = _rand_context(rng)

            amount = round(rng.uniform(ctx.my_stack + 0.01, ctx.my_stack * 5), 2)
            for kind in (ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN):
                if kind == ActionKind.CALL and ctx.to_call != amount:
                    continue
                result = validate_action(ctx, kind, amount)
                if isinstance(result, ActionIntent):
                    assert result.amount <= ctx.my_stack, (
                        f"Case {i}: {kind.name} amount={amount} > stack={ctx.my_stack}"
                    )


# ── Property 3: check requires zero to_call ──────────────────────────

class TestPropertyCheckRequiresZeroToCall:
    def test_check_only_succeeds_when_to_call_zero(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 3)
            ctx = _rand_context(rng)
            ctx_with_check = _ctx_with_legal(
                ctx, frozenset([ActionKind.FOLD, ActionKind.CHECK, ActionKind.RAISE, ActionKind.ALL_IN])
            )
            result = validate_action(ctx_with_check, ActionKind.CHECK, amount=0.0)

            if isinstance(result, ActionIntent):
                assert ctx_with_check.to_call == 0.0, (
                    f"Case {i}: CHECK accepted but to_call={ctx_with_check.to_call}"
                )
            else:
                assert ctx_with_check.to_call > 0.0, (
                    f"Case {i}: CHECK rejected but to_call={ctx_with_check.to_call}"
                )


# ── Property 4: call exactness ───────────────────────────────────────

class TestPropertyCallExactness:
    def test_call_exactness_or_stack_exceeded(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 4)
            ctx = _rand_context(rng)
            amount = round(rng.uniform(0, ctx.my_stack * 3), 2)
            result = validate_action(ctx, ActionKind.CALL, amount)

            if isinstance(result, ActionIntent):
                assert result.amount == ctx.to_call, (
                    f"Case {i}: CALL accepted with {result.amount} != to_call {ctx.to_call}"
                )
                assert result.amount <= ctx.my_stack
            else:
                assert isinstance(result, Rejection)
                assert result.reason in (
                    RejectionReason.AMOUNT_OUT_OF_RANGE,
                    RejectionReason.AMOUNT_EXCEEDS_STACK,
                    RejectionReason.ILLEGAL_ACTION,
                ), f"Case {i}: unexpected rejection reason {result.reason}"


# ── Property 5: no state mutation ────────────────────────────────────

class TestPropertyNoStateMutation:
    def test_validate_action_does_not_mutate_context(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 5)
            ctx = _rand_context(rng)
            orig_hash = hash(ctx)

            for _ in range(rng.randint(1, 10)):
                kind = rng.choice(list(ActionKind))
                amount = round(rng.uniform(0, ctx.my_stack * 2), 2)
                validate_action(ctx, kind, amount)

            assert hash(ctx) == orig_hash, f"Case {i}: context mutated by validate_action"

    def test_sm_observe_submit_does_not_mutate_context(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 6)
            ctx = _rand_context(rng)

            orig_table_id = ctx.table_id
            orig_hand_id = ctx.hand_id
            orig_stack = ctx.my_stack
            orig_to_call = ctx.to_call

            sm = ArenaStateMachine(seed=42)
            sm.observe(ctx)
            kind = rng.choice(list(ActionKind))
            amount = round(rng.uniform(0, ctx.my_stack), 2)
            sm.submit(ctx, kind, amount)

            assert ctx.table_id == orig_table_id, f"Case {i}: table_id mutated"
            assert ctx.hand_id == orig_hand_id, f"Case {i}: hand_id mutated"
            assert ctx.my_stack == orig_stack, f"Case {i}: my_stack mutated"
            assert ctx.to_call == orig_to_call, f"Case {i}: to_call mutated"


# ── Property 6: one decision identity → at most one command ──────────

class TestPropertyDecisionIdentity:
    def test_one_decision_identity_at_most_one_command(self):
        for i in range(PROPERTY_CASE_COUNT):
            rng = _make_rng(i, 7)
            ctx = _rand_context(rng)
            ctx = _ctx_with_legal(
                ctx, frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN, ActionKind.CHECK])
            )

            sm = ArenaStateMachine(seed=42)
            sm.observe(ctx)

            kind = rng.choice([k for k in ActionKind if k in ctx.legal_actions])
            amount = round(rng.uniform(max(0, ctx.min_amount), min(ctx.my_stack, ctx.max_amount or ctx.my_stack)), 2)
            if kind == ActionKind.CALL:
                amount = ctx.to_call
            elif kind == ActionKind.FOLD:
                amount = 0.0
            elif kind == ActionKind.CHECK:
                amount = 0.0

            result1 = sm.submit(ctx, kind, amount)

            if isinstance(result1, ActionIntent):
                result2 = sm.submit(ctx, kind, amount)
                assert isinstance(result2, Rejection), (
                    f"Case {i}: second submit with same identity should reject"
                )

                sm2 = ArenaStateMachine.restart_from_ledger(sm.ledger(), seed=42)
                sm2.observe(ctx)
                result3 = sm2.submit(ctx, kind, amount)
                assert isinstance(result3, Rejection), (
                    f"Case {i}: restart submit with same identity should reject"
                )


# ── Teardown ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def _save_seeds_on_failure():
    yield
    if _FAILING_SEEDS:
        _save_seed_artifact()
