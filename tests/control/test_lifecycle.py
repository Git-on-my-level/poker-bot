"""Phase 3.1: Versioned transition definition and lifecycle projection tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.control.ledger import Ledger
from src.control.lifecycle import (
    LifecycleController,
    LifecycleConflictError,
    IllegalTransitionError,
    new_controller,
)
from src.control.models import DrainReleaseProof, LifecycleState


class TestTransitionTable:
    def test_unregistered_to_available_is_legal(self):
        from src.control.transitions import is_legal
        assert is_legal(LifecycleState.UNREGISTERED, LifecycleState.AVAILABLE)

    def test_available_to_joining_is_legal(self):
        from src.control.transitions import is_legal
        assert is_legal(LifecycleState.AVAILABLE, LifecycleState.JOINING)

    def test_draining_to_available_is_illegal(self):
        from src.control.transitions import is_legal
        assert not is_legal(LifecycleState.DRAINING, LifecycleState.AVAILABLE)

    def test_busted_has_no_outgoing_transition(self):
        from src.control.transitions import transitions_from
        assert transitions_from(LifecycleState.BUSTED) == set()

    def test_completed_is_terminal(self):
        from src.control.transitions import is_terminal
        assert is_terminal(LifecycleState.COMPLETED)
        assert is_terminal(LifecycleState.BUSTED)

    def test_no_auto_reentry_from_draining(self):
        from src.control.transitions import is_legal
        assert not is_legal(LifecycleState.DRAINING, LifecycleState.AVAILABLE)
        assert not is_legal(LifecycleState.DRAINING, LifecycleState.JOINING)
        assert not is_legal(LifecycleState.DRAINING, LifecycleState.SEATED)


class TestLifecycleController:
    def test_initial_state_is_unregistered(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        state = ctrl.current_state()
        assert state.state == LifecycleState.UNREGISTERED
        assert state.state_version == 0

    def test_can_transition_unregistered_to_available(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        new_state = ctrl.transition_to_available()
        assert new_state.state == LifecycleState.AVAILABLE
        assert new_state.state_version == 1

    def test_full_registration_flow(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_hand_in_progress()
        state = ctrl.current_state()
        assert state.state == LifecycleState.HAND_IN_PROGRESS

    def test_cannot_skip_states(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        with pytest.raises(IllegalTransitionError):
            ctrl.transition_to_seated()

    def test_expected_version_conflict_detected(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        with pytest.raises(LifecycleConflictError):
            ctrl.transition_to_joining(expected_version=999)

    def test_expected_version_cas_works(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        state = ctrl.transition_to_joining(expected_version=1)
        assert state.state == LifecycleState.JOINING

    def test_busted_is_terminal(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        ctrl.transition_to_busted()
        with pytest.raises(IllegalTransitionError, match="terminal"):
            ctrl.transition_to_available()

    def test_pause_resume_flow(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_paused()
        assert ctrl.current_state().state == LifecycleState.PAUSED_NO_NEW_ENTRY
        ctrl.transition_to_available()
        assert ctrl.current_state().state == LifecycleState.AVAILABLE

    def test_recovery_requires_review_then_approval(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time=now.isoformat(), last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )
        ctrl.transition_to_review_required(proof=proof)
        assert ctrl.current_state().state == LifecycleState.REVIEW_REQUIRED
        ctrl.transition_to_recovery_approved()
        assert ctrl.current_state().state == LifecycleState.RECOVERY_APPROVED

    def test_draining_only_ends_at_completed_review_or_busted(self, tmp_path):
        ledger = Ledger(tmp_path / "lifecycle.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        # Cannot go to AVAILABLE from DRAINING
        with pytest.raises(IllegalTransitionError):
            ctrl.transition_to_available()
        # Can go to COMPLETED with proof
        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time=now.isoformat(), last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )
        ctrl.transition_to_completed(proof=proof)
        assert ctrl.current_state().state == LifecycleState.COMPLETED
