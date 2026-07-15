"""Phase 3.3: Drain semantics tests.

DRAINING ends only with a fresh Arena observation after the last action
acknowledgement proving no locked_in_play, no pending action, no active
table/hand, no join in flight, and no unresolved submission.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.control.ledger import Ledger
from src.control.lifecycle import LifecycleController, IllegalTransitionError
from src.control.models import DrainReleaseProof, LifecycleState


class TestDrainSemantics:
    def test_draining_cannot_become_available(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        with pytest.raises(IllegalTransitionError):
            ctrl.transition_to_available()

    def test_draining_to_completed_is_valid(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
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
        state = ctrl.transition_to_completed(proof=proof)
        assert state.state == LifecycleState.COMPLETED

    def test_draining_to_review_required_is_valid(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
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
        state = ctrl.transition_to_review_required(proof=proof)
        assert state.state == LifecycleState.REVIEW_REQUIRED

    def test_draining_to_busted_is_valid(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        state = ctrl.transition_to_busted()
        assert state.state == LifecycleState.BUSTED

    def test_drain_transition_logs_event(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        events = ledger.events_for_run("run-1")
        drain_events = [e for e in events if e.payload.get("to") == "DRAINING"]
        assert len(drain_events) >= 1
