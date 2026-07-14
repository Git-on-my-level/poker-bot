"""TDD: runtime safety guard tests — shadow accept, shadow reject,
enforce block, valid submit once, no action/amount mutation.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.decision_engine import ActionDecision
from src.safety_harness.decision_context import (
    ActionKind,
    DecisionContext,
    RejectionReason,
)
from src.safety_harness.runtime_guard import (
    GuardEvidence,
    GuardRejectionError,
    RuntimeSafetyGuard,
    _action_amount_from_decision,
    build_context_from_table_state,
    _resolve_mode,
)


# ── Fixture: Table 81874 offending state ──────────────────────────

TABLE_81874_STATE = {
    "table_id": "cmriqiwumtl6ust8nkydbgndc",
    "hand_id": "cmriqiwu_turn_54cbfcc5",
    "street": "turn",
    "hole_cards": ["Ad", "5d"],
    "board": ["8s", "6c", "9h", "7h"],
    "bb": 2.0,
    "pot": 1358.0,
    "to_call": 666.0,
    "my_stack": 333.0,
    "allowed_actions": ["fold", "call", "raise", "all_in"],
    "min_raise": 666.0,
    "max_raise": 333.0,
    "position": "UTG",
    "num_players": 2,
    "competition_id": "cmrcbw41k02chd7tlio0dbebb",
}


def offending_decision() -> ActionDecision:
    return ActionDecision(
        action="raise",
        amount=1665,
        message=" ",
        reasoning=" ",
        confidence=0.7,
    )


VALID_PREFLOP_STATE = {
    "table_id": "t_test_1",
    "hand_id": "h_abc_preflop",
    "street": "preflop",
    "hole_cards": ["Ac", "Kc"],
    "board": [],
    "bb": 2.0,
    "pot": 3.0,
    "to_call": 2.0,
    "my_stack": 500.0,
    "allowed_actions": ["fold", "call", "raise", "all_in"],
    "min_raise": 2.0,
    "max_raise": 500.0,
    "position": "BTN",
    "num_players": 6,
    "competition_id": "c_test",
}


def valid_raise_decision() -> ActionDecision:
    return ActionDecision(
        action="raise",
        amount=6,
        message="value bet",
        reasoning="strong hand",
        confidence=0.85,
    )


# ── Unit: context builder ─────────────────────────────────────────

class TestBuildContextFromTableState:
    def test_81874_offending_state(self):
        ctx = build_context_from_table_state(TABLE_81874_STATE, "raise")
        assert ctx.my_stack == 333.0
        assert ctx.to_call == 666.0
        assert ctx.pot == 1358.0
        assert ctx.bb == 2.0
        assert ctx.street == "turn"
        assert ActionKind.RAISE in ctx.legal_actions
        assert ctx.hole_cards == ("Ad", "5d")
        assert ctx.board == ("8s", "6c", "9h", "7h")

    def test_min_gt_stack_corrected(self):
        state = dict(TABLE_81874_STATE)
        state["min_raise"] = 500.0
        state["max_raise"] = 333.0
        ctx = build_context_from_table_state(state, "raise")
        assert ctx.min_amount == 500.0
        assert ctx.max_amount == 333.0

    def test_max_clamped_to_stack(self):
        state = dict(VALID_PREFLOP_STATE)
        state["max_raise"] = 9999.0
        ctx = build_context_from_table_state(state, "raise")
        assert ctx.max_amount == 500.0

    def test_api_allowed_actions_fallback(self):
        state = {
            "table_id": "tx", "hand_id": "hx", "street": "flop",
            "api_allowed_actions": ["fold", "call"],
            "my_stack": 100.0, "pot": 10.0, "to_call": 5.0,
            "bb": 2.0, "position": "MP", "num_players": 3,
            "hole_cards": ["Ah", "Kh"], "board": ["2d", "7h", "Qs"],
            "competition_id": "cx",
        }
        ctx = build_context_from_table_state(state, "fold")
        assert ctx.legal_actions == frozenset({ActionKind.FOLD, ActionKind.CALL})

    def test_empty_board_becomes_empty_tuple(self):
        state = dict(VALID_PREFLOP_STATE)
        state["board"] = []
        ctx = build_context_from_table_state(state, "raise")
        assert ctx.board == ()


class TestActionAmountFromDecision:
    def test_raise_with_positive_amount(self):
        dec = ActionDecision(action="raise", amount=100)
        action, amount = _action_amount_from_decision(dec)
        assert action == "raise"
        assert amount == 100.0

    def test_check_with_zero_amount(self):
        dec = ActionDecision(action="check", amount=0)
        action, amount = _action_amount_from_decision(dec)
        assert action == "check"
        assert amount is None

    def test_fold_negative_amount(self):
        dec = ActionDecision(action="fold", amount=-5)
        action, amount = _action_amount_from_decision(dec)
        assert action == "fold"
        assert amount is None


# ── Shadow mode: Table 81874 ──────────────────────────────────────

class TestShadowRejectTable81874:
    def test_shadow_logs_reject_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(TABLE_81874_STATE, offending_decision())
            assert isinstance(evidence, GuardEvidence)
            assert evidence.accepted is False
            assert evidence.rejection_reason == RejectionReason.AMOUNT_EXCEEDS_STACK.name
            assert evidence.mode == "shadow"
            assert evidence.table_id == "cmriqiwumtl6ust8nkydbgndc"
            assert evidence.my_stack == 333.0
            assert evidence.amount == 1665.0

    def test_shadow_evidence_persisted_to_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(TABLE_81874_STATE, offending_decision())
            files = list(Path(tmp).glob("guard_shadow_*.json"))
            assert len(files) == 1
            content = json.loads(files[0].read_text())
            assert content["accepted"] is False
            assert content["rejection_reason"] == "AMOUNT_EXCEEDS_STACK"

    def test_shadow_returns_evidence_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            result = guard.check(TABLE_81874_STATE, offending_decision())
            assert isinstance(result, GuardEvidence)
            assert not result.accepted

    def test_shadow_never_raises_on_valid_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            result = guard.check(VALID_PREFLOP_STATE, valid_raise_decision())
            assert isinstance(result, GuardEvidence)
            assert result.accepted is True
            assert result.rejection_reason is None


# ── Enforce mode ──────────────────────────────────────────────────

class TestEnforceBlockTable81874:
    def test_enforce_raises_guard_rejection_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="enforce")
            with pytest.raises(GuardRejectionError) as exc_info:
                guard.check(TABLE_81874_STATE, offending_decision())
            assert exc_info.value.rejection.reason == RejectionReason.AMOUNT_EXCEEDS_STACK
            assert "333" in exc_info.value.rejection.detail

    def test_enforce_raises_for_illegal_action(self):
        state = dict(VALID_PREFLOP_STATE)
        state["allowed_actions"] = ["fold", "call"]
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="enforce")
            with pytest.raises(GuardRejectionError) as exc_info:
                guard.check(state, ActionDecision(action="raise", amount=10))
            assert exc_info.value.rejection.reason == RejectionReason.ILLEGAL_ACTION

    def test_enforce_passes_valid_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="enforce")
            result = guard.check(VALID_PREFLOP_STATE, valid_raise_decision())
            assert isinstance(result, GuardEvidence)
            assert result.accepted is True


# ── Valid actions submit exactly once, action/amount never mutated ─

class TestValidActionSubmitOnce:
    def test_valid_raise_returns_accepted_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(VALID_PREFLOP_STATE, valid_raise_decision())
            assert evidence.accepted
            assert evidence.action == "raise"
            assert evidence.amount == 6.0  # original amount preserved

    def test_valid_call_preserves_amount_exactly(self):
        state = dict(VALID_PREFLOP_STATE)
        state["allowed_actions"] = ["fold", "call"]
        state["to_call"] = 10.0
        dec = ActionDecision(action="call", amount=10)
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(state, dec)
            assert evidence.accepted
            assert evidence.action == "call"
            assert evidence.amount == 10.0

    def test_action_decision_not_mutated_by_check(self):
        dec = valid_raise_decision()
        original_action = dec.action
        original_amount = dec.amount
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            guard.check(VALID_PREFLOP_STATE, dec)
        assert dec.action == original_action
        assert dec.amount == original_amount

    def test_action_decision_not_mutated_after_reject(self):
        dec = offending_decision()
        original_action = dec.action
        original_amount = dec.amount
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            guard.check(TABLE_81874_STATE, dec)
        assert dec.action == original_action
        assert dec.amount == original_amount

    def test_check_with_free_check_passes(self):
        state = dict(VALID_PREFLOP_STATE)
        state["allowed_actions"] = ["fold", "check", "raise", "all_in"]
        state["to_call"] = 0.0
        dec = ActionDecision(action="check", amount=0)
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(state, dec)
            assert evidence.accepted

    def test_check_when_to_call_positive_rejects(self):
        state = dict(VALID_PREFLOP_STATE)
        state["allowed_actions"] = ["fold", "check", "raise", "all_in"]
        state["to_call"] = 5.0
        dec = ActionDecision(action="check", amount=0)
        with tempfile.TemporaryDirectory() as tmp:
            guard = RuntimeSafetyGuard(evidence_dir=tmp, mode="shadow")
            evidence = guard.check(state, dec)
            assert not evidence.accepted
            assert evidence.rejection_reason == "ILLEGAL_ACTION"


# ── Environment mode resolution ───────────────────────────────────

class TestModeResolution:
    def test_default_is_shadow(self):
        with patch.dict(os.environ, {}, clear=True):
            assert _resolve_mode() == "shadow"

    def test_env_enforce(self):
        with patch.dict(os.environ, {"SAFETY_HARNESS_MODE": "enforce"}, clear=True):
            assert _resolve_mode() == "enforce"

    def test_env_shadow_explicit(self):
        with patch.dict(os.environ, {"SAFETY_HARNESS_MODE": "shadow"}, clear=True):
            assert _resolve_mode() == "shadow"

    def test_invalid_env_falls_back_to_shadow(self):
        with patch.dict(os.environ, {"SAFETY_HARNESS_MODE": "invalid"}, clear=True):
            assert _resolve_mode() == "shadow"


# ── _submit_action integration ────────────────────────────────────

@pytest.fixture
def mock_client():
    client = MagicMock()
    client.submit_action.return_value = {"status": "ok"}
    return client


class TestSubmitActionWithGuard:
    """Prove guard integrates with _submit_action at the submission seam."""

    def test_valid_action_submits_exactly_once_with_table_state(self, mock_client):
        from src.main import _submit_action

        result = _submit_action(
            mock_client,
            "t_test_1",
            valid_raise_decision(),
            table_state=VALID_PREFLOP_STATE,
        )
        assert result["status"] == "ok"
        mock_client.submit_action.assert_called_once()
        call_kwargs = mock_client.submit_action.call_args.kwargs
        assert call_kwargs["action"] == "raise"
        assert call_kwargs["amount"] == 6

    def test_submit_without_table_state_skips_guard(
        self, mock_client,
    ):
        from src.main import _submit_action

        result = _submit_action(
            mock_client,
            "t_test_1",
            valid_raise_decision(),
            table_state=None,
        )
        assert result["status"] == "ok"
        mock_client.submit_action.assert_called_once()

    def test_shadow_mode_logs_reject_still_submits(self, mock_client):
        from src.main import _submit_action

        with patch.dict(os.environ, {"SAFETY_HARNESS_MODE": "shadow"}, clear=True):
            result = _submit_action(
                mock_client,
                TABLE_81874_STATE["table_id"],
                offending_decision(),
                table_state=TABLE_81874_STATE,
            )
        assert result["status"] == "ok"
        mock_client.submit_action.assert_called_once()
        call_kwargs = mock_client.submit_action.call_args.kwargs
        assert call_kwargs["action"] == "raise"
        assert call_kwargs["amount"] == 1665

    def test_enforce_mode_blocks_submission(self, mock_client):
        from src.main import _submit_action

        with patch.dict(os.environ, {"SAFETY_HARNESS_MODE": "enforce"}, clear=True):
            result = _submit_action(
                mock_client,
                TABLE_81874_STATE["table_id"],
                offending_decision(),
                table_state=TABLE_81874_STATE,
            )
        assert result["status"] == "guard_blocked"
        mock_client.submit_action.assert_not_called()
