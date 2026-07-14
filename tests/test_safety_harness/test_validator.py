"""TDD RED phase: legal action and amount validator tests."""
from __future__ import annotations

import pytest

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)


class TestLegalActionValidator:
    def _make_context(self, legal_actions=("fold", "call", "raise", "all_in"), **overrides):
        action_kinds = frozenset(
            ActionKind[a.upper()] if isinstance(a, str) else a for a in legal_actions
        )
        defaults = dict(
            table_id="t-1",
            hand_id="h-1",
            street="preflop",
            legal_actions=action_kinds,
            min_amount=2.0,
            max_amount=333.0,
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

    def test_validate_legal_fold(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context()
        result = validate_action(ctx, ActionKind.FOLD, amount=0.0)
        assert isinstance(result, ActionIntent)
        assert result.kind == ActionKind.FOLD

    def test_validate_illegal_raise_when_only_fold_allowed(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(legal_actions=("fold",))
        result = validate_action(ctx, ActionKind.RAISE, amount=50.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.ILLEGAL_ACTION

    def test_validate_amount_exceeds_stack(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(my_stack=333.0)
        result = validate_action(ctx, ActionKind.RAISE, amount=1665.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK

    def test_validate_amount_below_min(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(min_amount=10.0)
        result = validate_action(ctx, ActionKind.RAISE, amount=3.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_OUT_OF_RANGE

    def test_validate_amount_above_max(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(max_amount=100.0)
        result = validate_action(ctx, ActionKind.RAISE, amount=200.0)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_OUT_OF_RANGE

    def test_validate_all_in_within_stack(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(my_stack=333.0)
        result = validate_action(ctx, ActionKind.ALL_IN, amount=333.0)
        assert isinstance(result, ActionIntent)
        assert result.kind == ActionKind.ALL_IN

    def test_validate_call_matches_to_call(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(to_call=10.0)
        result = validate_action(ctx, ActionKind.CALL, amount=10.0)
        assert isinstance(result, ActionIntent)
        assert result.kind == ActionKind.CALL

    def test_validate_call_amount_mismatch_rejected(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(to_call=10.0)
        result = validate_action(ctx, ActionKind.CALL, amount=5.0)
        assert isinstance(result, Rejection)

    def test_check_with_nonzero_to_call_rejected(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(to_call=10.0, legal_actions=("fold", "check", "raise"))
        result = validate_action(ctx, ActionKind.CHECK, amount=0.0)
        assert isinstance(result, Rejection)

    def test_check_when_to_call_is_zero_accepted(self):
        from src.safety_harness.validator import validate_action

        ctx = self._make_context(to_call=0.0, legal_actions=("fold", "check", "raise"))
        result = validate_action(ctx, ActionKind.CHECK, amount=0.0)
        assert isinstance(result, ActionIntent)
        assert result.kind == ActionKind.CHECK
