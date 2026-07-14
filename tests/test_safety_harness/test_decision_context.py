"""TDD RED phase: tests for immutable DecisionContext and ActionIntent."""
from __future__ import annotations

import pytest

from src.safety_harness.decision_context import (
    DecisionContext,
    ActionIntent,
    ActionKind,
)


class TestDecisionContext:
    def test_context_is_immutable(self):
        ctx = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE]),
            min_amount=0.0,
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
        with pytest.raises(Exception):
            ctx.my_stack = 999  # type: ignore[misc]

    def test_context_eq_and_hash(self):
        ctx1 = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL]),
            min_amount=0.0,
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
        ctx2 = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL]),
            min_amount=0.0,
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
        assert ctx1 == ctx2
        assert hash(ctx1) == hash(ctx2)

    def test_context_different_actions_not_equal(self):
        ctx1 = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD]),
            min_amount=0.0,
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
        ctx2 = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL]),
            min_amount=0.0,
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
        assert ctx1 != ctx2


class TestActionIntent:
    def test_intent_is_immutable(self):
        intent = ActionIntent(kind=ActionKind.FOLD, amount=0.0)
        with pytest.raises(Exception):
            intent.kind = ActionKind.CALL  # type: ignore[misc]

    def test_intent_from_context_rejects_illegal_action(self):
        ctx = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL]),
            min_amount=0.0,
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
        with pytest.raises(ValueError, match="not a legal action"):
            ActionIntent.from_decision(ctx, ActionKind.RAISE, amount=50.0)

    def test_intent_from_context_amount_exceeds_stack(self):
        ctx = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN]),
            min_amount=0.0,
            max_amount=500.0,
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
        with pytest.raises(ValueError, match="exceeds observed stack"):
            ActionIntent.from_decision(ctx, ActionKind.RAISE, amount=1665.0)

    def test_intent_from_context_valid(self):
        ctx = DecisionContext(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=frozenset([ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN]),
            min_amount=0.0,
            max_amount=500.0,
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
        intent = ActionIntent.from_decision(ctx, ActionKind.RAISE, amount=50.0)
        assert intent.kind == ActionKind.RAISE
        assert intent.amount == 50.0
        assert intent.context == ctx
