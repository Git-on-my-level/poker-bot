"""Blocker #2: DrainReleaseProof — adversarial red/green tests.

DRAINING→COMPLETED or REVIEW_REQUIRED must reject without a *fresh* positive
proof newer than last action acknowledgement that: locked_in_play=False,
no pending action, no active table, no join in flight, no unresolved submission.

Proof validation is enforced inside LifecycleController._transition_proof_gated;
the DrainReleaseGate delegates, so ack_time comes from DB not caller.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.control.models import DrainReleaseProof, LifecycleState
from src.control.drain_gate import DrainReleaseGate, DrainReleaseBlockedError
from src.control.ledger import Ledger
from src.control.lifecycle import LifecycleController, IllegalTransitionError


class TestDrainReleaseProofRed:
    """Every false/stale field must raise IllegalTransitionError when
    calling through the controller's proof-gated transition."""

    def _fresh_proof(self, **overrides) -> DrainReleaseProof:
        now = datetime.now(timezone.utc)
        defaults = {
            "locked_in_play": False,
            "pending_action": False,
            "active_table": False,
            "join_in_flight": False,
            "unresolved_submission": False,
            "proof_time": now.isoformat(),
            "last_ack_time": (now - timedelta(seconds=10)).isoformat(),
        }
        defaults.update(overrides)
        return DrainReleaseProof(**defaults)

    def _draining_controller(self, tmp_path, run_id="run-1"):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, run_id)
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        return ctrl

    def test_all_clear_proof_passes_via_controller(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof()
        result = ctrl.transition_to_completed(proof=proof)
        assert result.state == LifecycleState.COMPLETED

    def test_locked_in_play_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(locked_in_play=True)
        with pytest.raises(IllegalTransitionError, match="locked_in_play"):
            ctrl.transition_to_completed(proof=proof)

    def test_pending_action_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(pending_action=True)
        with pytest.raises(IllegalTransitionError, match="pending_action"):
            ctrl.transition_to_completed(proof=proof)

    def test_active_table_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(active_table=True)
        with pytest.raises(IllegalTransitionError, match="active_table"):
            ctrl.transition_to_completed(proof=proof)

    def test_join_in_flight_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(join_in_flight=True)
        with pytest.raises(IllegalTransitionError, match="join_in_flight"):
            ctrl.transition_to_completed(proof=proof)

    def test_unresolved_submission_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(unresolved_submission=True)
        with pytest.raises(IllegalTransitionError, match="unresolved_submission"):
            ctrl.transition_to_completed(proof=proof)

    def test_stale_proof_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        now = datetime.now(timezone.utc)
        proof = self._fresh_proof(
            proof_time=(now - timedelta(seconds=90)).isoformat(),
            last_ack_time=(now - timedelta(seconds=30)).isoformat(),
        )
        with pytest.raises(IllegalTransitionError, match="not fresh"):
            ctrl.transition_to_completed(proof=proof)

    def test_proof_older_than_persisted_ack_rejects(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        now = datetime.now(timezone.utc)
        ack_time = (now - timedelta(seconds=5)).isoformat()
        ctrl.record_action_acknowledgement(ack_time)
        proof = self._fresh_proof(
            proof_time=(now - timedelta(seconds=10)).isoformat(),
            last_ack_time=(now - timedelta(seconds=15)).isoformat(),
        )
        with pytest.raises(IllegalTransitionError, match="not newer than persisted"):
            ctrl.transition_to_completed(proof=proof)

    def test_proof_newer_than_persisted_ack_succeeds(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        now = datetime.now(timezone.utc)
        ack_time = (now - timedelta(seconds=10)).isoformat()
        ctrl.record_action_acknowledgement(ack_time)
        proof = self._fresh_proof(
            proof_time=now.isoformat(),
            last_ack_time=(now - timedelta(seconds=15)).isoformat(),
        )
        result = ctrl.transition_to_completed(proof=proof)
        assert result.state == LifecycleState.COMPLETED

    def test_multiple_false_fields_all_reported(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(locked_in_play=True, pending_action=True, unresolved_submission=True)
        with pytest.raises(IllegalTransitionError) as exc_info:
            ctrl.transition_to_completed(proof=proof)
        msg = str(exc_info.value).lower()
        assert "locked_in_play" in msg
        assert "pending_action" in msg
        assert "unresolved_submission" in msg

    def test_all_true_fields_all_reported(self, tmp_path):
        ctrl = self._draining_controller(tmp_path)
        proof = self._fresh_proof(
            locked_in_play=True,
            pending_action=True,
            active_table=True,
            join_in_flight=True,
            unresolved_submission=True,
        )
        with pytest.raises(IllegalTransitionError) as exc_info:
            ctrl.transition_to_completed(proof=proof)
        msg = str(exc_info.value).lower()
        for field in ("locked_in_play", "pending_action", "active_table", "join_in_flight", "unresolved_submission"):
            assert field in msg

    def test_drain_release_proof_is_immutable(self):
        proof = self._fresh_proof()
        with pytest.raises(Exception):
            proof.locked_in_play = True
        with pytest.raises(Exception):
            proof.pending_action = True


class TestDrainReleaseProofIntegration:
    """Integration: lifecycle DRAINING→COMPLETED/REVIEW_REQUIRED rejects without valid proof."""

    def test_draining_to_completed_without_proof_rejects(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        gate = DrainReleaseGate()
        with pytest.raises(DrainReleaseBlockedError):
            gate.require_proof_before_exit("run-1", ctrl, LifecycleState.COMPLETED, None)

    def test_draining_to_completed_with_valid_proof_succeeds(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        gate = DrainReleaseGate()
        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False,
            pending_action=False,
            active_table=False,
            join_in_flight=False,
            unresolved_submission=False,
            proof_time=now.isoformat(),
            last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )
        result = gate.require_proof_before_exit("run-1", ctrl, LifecycleState.COMPLETED, proof)
        assert result.state == LifecycleState.COMPLETED

    def test_draining_to_review_required_with_valid_proof_succeeds(self, tmp_path):
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        gate = DrainReleaseGate()
        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False,
            pending_action=False,
            active_table=False,
            join_in_flight=False,
            unresolved_submission=False,
            proof_time=now.isoformat(),
            last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )
        result = gate.require_proof_before_exit("run-1", ctrl, LifecycleState.REVIEW_REQUIRED, proof)
        assert result.state == LifecycleState.REVIEW_REQUIRED

    def test_draining_to_busted_no_proof_required(self, tmp_path):
        """BUSTED is always allowed from DRAINING without proof."""
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        gate = DrainReleaseGate()
        result = gate.require_proof_before_exit("run-1", ctrl, LifecycleState.BUSTED, None)
        assert result.state == LifecycleState.BUSTED

    def test_generic_transition_from_draining_to_completed_is_blocked(self, tmp_path):
        """The generic transition(COMPLETED) from DRAINING must be blocked."""
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        with pytest.raises(IllegalTransitionError, match="DrainReleaseProof"):
            ctrl.transition_to_completed()

    def test_generic_transition_from_draining_to_review_required_is_blocked(self, tmp_path):
        """The generic transition(REVIEW_REQUIRED) from DRAINING must be blocked."""
        ledger = Ledger(tmp_path / "drain.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        with pytest.raises(IllegalTransitionError, match="DrainReleaseProof"):
            ctrl.transition_to_review_required()
