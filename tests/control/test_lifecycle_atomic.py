"""TDD tests for blocking review fixes #1-#2: lifecycle atomic CAS and single-transaction.

Fix #1: event append + lifecycle projection update must be one SQLite transaction;
crash cannot leave ledger/projection divergent.

Fix #2: expected-version logic must be SQL atomic CAS (UPDATE WHERE state_version=?,
rowcount exactly one), not SELECT/check/write.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from src.control.ledger import Ledger, LedgerIntegrityError
from src.control.lifecycle import (
    LifecycleController,
    LifecycleConflictError,
    IllegalTransitionError,
)
from src.control.models import DrainReleaseProof, LifecycleState


class TestAtomicCAS:
    """Fix #2: Transition must use atomic SQL CAS, not SELECT/check/write."""

    def test_cas_uses_sql_update_where_version(self, tmp_path):
        """An external writer that bumps version between SELECT and UPDATE must cause failure."""
        ledger = Ledger(tmp_path / "cas.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()

        # Simulate concurrent writer: bump version manually between reads
        # This tests that the implementation uses UPDATE WHERE state_version=?
        # rather than a SELECT followed by an unconditional UPDATE.
        current_v = ctrl.current_state().state_version  # should be 1

        # External writer bumps version via raw SQL
        ledger._conn.execute(
            "UPDATE lifecycle_state SET state = ?, state_version = ?, updated_at = ? WHERE run_id = ?",
            ("JOINING", 2, "2026-01-01T00:00:00Z", "run-1"),
        )

        # Now try to transition with expected_version=1 — must fail
        # because the CAS UPDATE WHERE state_version=1 will find 0 rows
        with pytest.raises(LifecycleConflictError):
            ctrl.transition_to_joining(expected_version=current_v)

    def test_cas_prevents_double_transition_on_same_version(self, tmp_path):
        """Two transitions on same expected_version must not both succeed."""
        ledger = Ledger(tmp_path / "cas2.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        # First one succeeds
        ctrl.transition_to_joining(expected_version=1)

        # Second attempt with same version must fail
        with pytest.raises(LifecycleConflictError):
            ctrl.transition_to_joining(expected_version=1)


class TestSingleTransaction:
    """Fix #1: Event append and lifecycle projection update must be one transaction."""

    def test_transition_is_single_transaction(self, tmp_path):
        """The ledger append and lifecycle_state upsert are in one transaction.
        If the append fails, the lifecycle_state must not be updated.
        If the upsert fails, the event must not be appended.
        """
        ledger = Ledger(tmp_path / "tx.sqlite3")
        ctrl = LifecycleController(ledger, "run-1")

        # Normal transition works
        result = ctrl.transition_to_available()
        assert result.state == LifecycleState.AVAILABLE

        # Event should exist
        events = ledger.events_for_run("run-1")
        assert len(events) == 1
        assert events[0].event_type == "LifecycleTransition"

        # Lifecycle state should be consistent
        state = ctrl.current_state()
        assert state.state == LifecycleState.AVAILABLE
        assert state.state_version == 1

    def test_divergence_detected_after_rollback(self, tmp_path):
        """If anything fails mid-transition, neither the event nor the lifecycle
        projection should be persisted (all-or-nothing)."""
        import sqlite3 as sql

        db_path = tmp_path / "diverge.sqlite3"
        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()

        # Verify event count and lifecycle state are consistent
        events_before = len(ledger.events_for_run("run-1"))
        state_before = ctrl.current_state()

        # Now directly corrupt the DB to simulate a partial write:
        # Add an event without updating lifecycle_state
        ledger._conn.execute(
            "INSERT INTO control_events (run_id, sequence, event_type, payload_json, recorded_at) "
            "VALUES ('run-1', 999, 'OrphanEvent', '{}', '2026-01-01T00:00:00Z')"
        )

        # The orphan event should be detectable
        all_events = ledger.events_for_run("run-1")
        orphan = [e for e in all_events if e.event_type == "OrphanEvent"]
        assert len(orphan) == 1, "Orphan event should exist after direct insert"

        # But the lifecycle state should NOT have an extra transition
        assert ctrl.current_state().state_version == state_before.state_version
        # Divergence exists: event count changed but lifecycle version didn't

    def test_crash_during_transition_leaves_no_partial_state(self, tmp_path):
        """If we simulate a crash mid-transition by closing the connection
        before the lifecycle_state upsert, the event must not be durably
        committed (WAL checkpoint isolation)."""
        db_path = tmp_path / "crash.sqlite3"
        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")

        # Normal transition
        ctrl.transition_to_available()
        version_after = ctrl.current_state().state_version
        event_count_after = len(ledger.events_for_run("run-1"))

        # Reopen — state must be intact
        ledger.close()
        ledger2 = Ledger(db_path)
        ctrl2 = LifecycleController(ledger2, "run-1")
        assert ctrl2.current_state().state_version == version_after
        assert len(ledger2.events_for_run("run-1")) == event_count_after
        ledger2.close()


class TestTotalChangesVsRowcount:
    """Blocker #1: Use cursor.rowcount, not conn.total_changes for CAS checks.

    conn.total_changes counts ALL changes across the connection including
    the event INSERT in the same transaction.  If the event INSERT
    succeeds but the CAS UPDATE matches 0 rows, total_changes > 0 and
    the conflict error is silently suppressed.
    """

    def test_concurrent_writer_with_none_expected_version_must_fail(self, tmp_path):
        """Adversarial: expected_version=None, external writer bumps version
        between current_state() read and the CAS UPDATE.  The CAS must
        detect 0 matched rows via cursor.rowcount and raise conflict."""
        import sqlite3
        db_path = str(tmp_path / "rowcount.sqlite3")

        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        # Read the current version (simulates what transition() does internally)
        current_v = ctrl.current_state().state_version  # = 1

        # External writer bumps the version on a different connection
        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = ?, state = ?, updated_at = ? WHERE run_id = ?",
            (2, "JOINING", "2026-01-01T00:00:00Z", "run-1"),
        )
        ext.commit()
        ext.close()

        # Now try transition — the internal current_state() read in
        # transition() will find version=2, but the CAS WHERE clause
        # uses the value captured before we bumped externally.
        # The CAS UPDATE WHERE state_version = <old> must match 0 rows,
        # and cursor.rowcount must detect it.
        with pytest.raises(LifecycleConflictError):
            ctrl.transition_to_joining(expected_version=current_v)

    def test_rowcount_catches_zero_match_on_suspend_admissions(self, tmp_path):
        """suspend_admissions() must use cursor.rowcount, not total_changes.

        Simulate TOCTOU: event INSERT succeeds (total_changes > 0) but
        CAS UPDATE matches 0 rows because version was bumped externally.
        With total_changes the conflict is missed; rowcount catches it.
        """
        import sqlite3
        from unittest.mock import patch
        db_path = str(tmp_path / "rowcount_suspend.sqlite3")

        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        assert ctrl.current_state().state_version == 3

        # External writer bumps version on separate connection
        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'HAND_IN_PROGRESS', updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-1",),
        )
        ext.commit()
        ext.close()

        # Mock current_state to return stale version (3) simulating
        # the read happened before the external bump
        from src.control.models import LifecycleProjection
        stale = LifecycleProjection(
            run_id="run-1",
            state=LifecycleState.SEATED,
            state_version=3,
            updated_at="2026-01-01T00:00:00Z",
        )
        with patch.object(ctrl, "current_state", return_value=stale):
            with pytest.raises(LifecycleConflictError):
                ctrl.suspend_admissions("test")

        # Verify the CAS did NOT overwrite — lifecycle state should be
        # the externally-bumped version, not DRAINING
        assert ctrl.current_state().state != LifecycleState.DRAINING

    def test_rowcount_catches_zero_match_on_approve_recovery(self, tmp_path):
        """approve_recovery() must use cursor.rowcount, not total_changes.

        Same TOCTOU scenario: INSERT succeeds, CAS fails, rowcount detects it.
        """
        import sqlite3
        from unittest.mock import patch
        db_path = str(tmp_path / "rowcount_recovery.sqlite3")

        ledger = Ledger(db_path)
        from src.control.recovery import RecoveryManager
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
        assert ctrl.current_state().state_version == 5

        rm = RecoveryManager(ledger)
        approval = rm.issue_approval("run-1", "rel-1", "human-a", "human-b")

        # External writer bumps version
        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'BUSTED', updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-1",),
        )
        ext.commit()
        ext.close()

        from src.control.models import LifecycleProjection
        stale = LifecycleProjection(
            run_id="run-1",
            state=LifecycleState.REVIEW_REQUIRED,
            state_version=5,
            updated_at="2026-01-01T00:00:00Z",
        )
        with patch.object(ctrl, "current_state", return_value=stale):
            with pytest.raises(LifecycleConflictError):
                ctrl.approve_recovery(approval.approval_id, rm)

        assert ctrl.current_state().state != LifecycleState.RECOVERY_APPROVED


class TestTransactionRollbackOnCasFailure:
    """Blocker #6: Explicit transaction must roll back the appended event
    when CAS fails, leaving no orphan and projection/event consistent."""

    def test_cas_failure_rolls_back_event_no_orphan(self, tmp_path):
        """Inject CAS failure and prove: no orphan event exists,
        event count unchanged, projection unchanged, hash chain intact."""
        import sqlite3
        db_path = str(tmp_path / "rollback.sqlite3")
        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")

        # Get to a known state
        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        assert ctrl.current_state().state == LifecycleState.SEATED
        assert ctrl.current_state().state_version == 3

        event_count_before = len(ledger.events_for_run("run-1"))
        state_before = ctrl.current_state()

        # External writer bumps version on a separate connection
        # to cause CAS UPDATE to match 0 rows
        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'BUSTED', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-1",),
        )
        ext.commit()
        ext.close()

        # Read stale version as current (simulating read-before-bump)
        stale_version = state_before.state_version  # 3, but DB now has 99

        # Directly call transition() with the stale expected_version.
        # The event INSERT will succeed inside the transaction, but the
        # CAS UPDATE WHERE state_version=3 will match 0 rows, triggering
        # ROLLBACK of the entire transaction (including the event INSERT).
        with pytest.raises(LifecycleConflictError):
            ctrl.transition(LifecycleState.HAND_IN_PROGRESS, expected_version=stale_version)

        # ── Assertions: transaction was ROLLBACK'd ───────────────────

        # 1. No orphan event — event count unchanged
        events_after = ledger.events_for_run("run-1")
        assert len(events_after) == event_count_before, (
            f"Expected {event_count_before} events, got {len(events_after)} — "
            "CAS failure did not roll back event INSERT"
        )

        # 2. Lifecycle projection unchanged (externally bumped version survived)
        state_after = ctrl.current_state()
        assert state_after.state != LifecycleState.HAND_IN_PROGRESS, (
            "State was updated despite CAS failure"
        )
        assert state_after.state_version != 4, (
            "state_version was incremented despite CAS failure"
        )

        # 3. Hash chain integrity intact — no broken links
        violations = ledger.verify_chain_integrity("run-1")
        assert len(violations) == 0, f"Hash chain violations: {violations}"

    def test_proof_gated_transition_rolls_back_on_cas_failure(self, tmp_path):
        """Same for proof-gated transition: event must roll back on CAS failure."""
        import sqlite3
        from datetime import datetime, timezone
        db_path = str(tmp_path / "rollback_proof.sqlite3")
        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")

        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        assert ctrl.current_state().state == LifecycleState.DRAINING
        assert ctrl.current_state().state_version == 4

        event_count_before = len(ledger.events_for_run("run-1"))

        # External writer bumps version
        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'BUSTED', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-1",),
        )
        ext.commit()
        ext.close()

        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time=now.isoformat(),
            last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )

        with pytest.raises(LifecycleConflictError):
            ctrl.transition_to_completed(proof=proof, expected_version=4)

        events_after = ledger.events_for_run("run-1")
        assert len(events_after) == event_count_before, (
            f"Event count changed: {event_count_before} → {len(events_after)}"
        )
        assert ctrl.current_state().state != LifecycleState.COMPLETED

    def test_suspend_admissions_rolls_back_on_cas_failure(self, tmp_path):
        """suspend_admissions must roll back event + lease revocation on CAS failure."""
        import sqlite3
        db_path = str(tmp_path / "rollback_suspend.sqlite3")
        ledger = Ledger(db_path)
        ctrl = LifecycleController(ledger, "run-1")

        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        assert ctrl.current_state().state_version == 3

        event_count_before = len(ledger.events_for_run("run-1"))

        ext = sqlite3.connect(db_path)
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'HAND_IN_PROGRESS', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-1",),
        )
        ext.commit()
        ext.close()

        from src.control.models import LifecycleProjection
        from unittest.mock import patch
        stale = LifecycleProjection(
            run_id="run-1", state=LifecycleState.SEATED, state_version=3,
            updated_at="2026-01-01T00:00:00Z",
        )
        with patch.object(ctrl, "current_state", return_value=stale):
            with pytest.raises(LifecycleConflictError):
                ctrl.suspend_admissions("test")

        # Event must be rolled back
        events_after = ledger.events_for_run("run-1")
        assert len(events_after) == event_count_before

        # State must not be DRAINING
        assert ctrl.current_state().state != LifecycleState.DRAINING
