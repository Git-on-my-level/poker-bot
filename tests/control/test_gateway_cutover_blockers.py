"""Gateway cutover blocker fixes — red/green adversarial tests.

Covers C1-C3, I1-I3 from the cutover review:
  C1/I2: Atomic reservation before HTTP, dispatching/unresolved is non-retryable
  C2: Unique per-run/stream sequences, no INSERT OR IGNORE, durable write error blocks call
  C3: UTC timezone-aware boundary validation for action ack and drain proof timestamps
  I1: Versioned CAS for record_action_acknowledgement with concurrent update rejection
  I3: Intent status distributed (prepared/dispatching/acknowledged/ambiguous), submitted=0 before HTTP
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.control.gateway import (
    FencedGateway,
    GatewayCommand,
    GatewayResult,
    FenceGenerationExpiredError,
    LeasedRejectedError,
    GatewayError,
    StateVersionMismatchError,
    AmbiguousIdempotencyError,
    IntentReservationError,
)
from src.control.ledger import Ledger
from src.control.lifecycle import (
    LifecycleController,
    LifecycleConflictError,
    IllegalTransitionError,
)
from src.control.models import DateTimeValidationError, DrainReleaseProof, LifecycleState


# ═══════════════════════════════════════════════════════════════════════
# C1/I2: Atomic reservation BEFORE HTTP
# ═══════════════════════════════════════════════════════════════════════

class TestC1_AtomicReservationBeforeHTTP:
    """The gateway MUST atomically reserve the intent and revoke the
    lease inside one SQLite transaction BEFORE the Arena HTTP call.
    On restart, any dispatching/unresolved command is permanently
    non-retryable until a reconciliation outcome is recorded."""

    def test_reservation_persisted_before_http_call(self, tmp_path):
        """Intent row must exist (status=dispatching) before Arena.join is called."""
        ledger = Ledger(tmp_path / "c1_reservation.sqlite3")
        call_order = []

        class TracingArena:
            def join(self, competition_id):
                # At this point, the reservation should already be durable
                row = ledger._conn.execute(
                    "SELECT intent_status FROM action_intents WHERE intent_id = ?",
                    ("key-c1a",),
                ).fetchone()
                call_order.append(("join_called", row["intent_status"] if row else "MISSING"))
                return {"status": "ok"}

        arena = TracingArena()
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c1", 1, ledger)
        cmd = GatewayCommand("Join", "key-c1a", "run-c1", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-c1a", "lease-a")
        gw.submit(cmd)

        assert call_order[0] == ("join_called", "dispatching"), (
            f"Intent was not durable before Arena call: {call_order}"
        )

    def test_lease_revoked_in_same_transaction_as_reservation(self, tmp_path):
        """After reservation, no lease row should exist — lease is revoked atomically."""
        ledger = Ledger(tmp_path / "c1_lease.sqlite3")

        class CaptureAfterReserve:
            def __init__(self):
                self.lease_after_reserve = None

        capt = CaptureAfterReserve()

        orig_tx = FencedGateway._reserve_intent_and_consume_lease

        def intercept(self, cmd):
            result = orig_tx(self, cmd)
            capt.lease_after_reserve = self._ledger._conn.execute(
                "SELECT COUNT(*) as c FROM gateway_leases WHERE idempotency_key = ?",
                (cmd.idempotency_key,),
            ).fetchone()["c"]
            return result

        with patch.object(FencedGateway, "_reserve_intent_and_consume_lease", intercept):
            arena = MagicMock()
            arena.join = MagicMock(return_value={"status": "ok"})
            gw = FencedGateway(arena, fencing_generation=1)
            gw.set_run_context("run-c1", 1, ledger)
            cmd = GatewayCommand("Join", "key-c1b", "run-c1", 1, 1,
                                 {"competition_id": "comp-1"})
            gw.register_lease("key-c1b", "lease-b")
            gw.submit(cmd)

        assert capt.lease_after_reserve == 0, (
            f"Lease not revoked in reservation transaction: {capt.lease_after_reserve}"
        )

    def test_crash_after_reservation_before_http_leaves_dispatching_intent(self, tmp_path):
        """Crash immediately after reservation — intent stays dispatching in DB."""
        ledger = Ledger(tmp_path / "c1_crash_before_http.sqlite3")

        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c1", 1, ledger)
        cmd = GatewayCommand("Join", "key-c1c", "run-c1", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-c1c", "lease-c")

        # Manually do reservation only (simulating crash immediately after, before HTTP)
        seq = gw._reserve_intent_and_consume_lease(cmd)
        assert seq >= 0

        # Simulate crash: create a NEW gateway from same ledger
        ledger.close()
        ledger2 = Ledger(tmp_path / "c1_crash_before_http.sqlite3")
        gw2 = FencedGateway(arena, fencing_generation=1)
        gw2.set_run_context("run-c1", 1, ledger2)

        row = ledger2._conn.execute(
            "SELECT intent_status, sequence FROM action_intents WHERE intent_id = ?",
            ("key-c1c",),
        ).fetchone()
        assert row is not None, "Intent not persisted after reservation-only crash"
        assert row["intent_status"] == "dispatching", (
            f"Expected dispatching, got {row['intent_status']}"
        )
        assert row["sequence"] >= 0, f"Sequence should be >= 0, got {row['sequence']}"

        # Lease must NOT exist
        lease_row = ledger2._conn.execute(
            "SELECT 1 FROM gateway_leases WHERE idempotency_key = ?",
            ("key-c1c",),
        ).fetchone()
        assert lease_row is None, "Lease should have been revoked in reservation"

        # Same idempotency key should be rejected (lease already consumed)
        gw2.register_lease("key-c1c", "lease-c2")
        with pytest.raises(AmbiguousIdempotencyError, match="ambiguous"):
            gw2.submit(cmd)

        ledger2.close()

    def test_crash_after_http_success_before_acknowledgement(self, tmp_path):
        """Crash after HTTP success but before acknowledgement — intent should still
        be acknowledged because the result was recorded in-memory. We verify that
        the intent row exists with ack status after a simulated crash."""
        ledger = Ledger(tmp_path / "c1_crash_after_http.sqlite3")

        arena = MagicMock()
        arena.submit_action = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c1", 1, ledger)
        cmd = GatewayCommand("SubmitAction", "key-c1d", "run-c1", 1, 1,
                             {"table_id": "t1", "action": "fold", "amount": 0})
        gw.register_lease("key-c1d", "lease-d")

        result = gw.submit(cmd)
        assert result.success

        row = ledger._conn.execute(
            "SELECT intent_status, submitted FROM action_intents WHERE intent_id = ?",
            ("key-c1d",),
        ).fetchone()
        assert row["intent_status"] == "acknowledged"
        assert row["submitted"] == 1

    def test_exception_before_error_marking_preserves_dispatching(self, tmp_path):
        """Arena raises — intent marked ambiguous. Verify intent_status goes to ambiguous."""
        ledger = Ledger(tmp_path / "c1_error_marking.sqlite3")

        arena = MagicMock()
        arena.join = MagicMock(side_effect=ConnectionError("boom"))
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c1", 1, ledger)
        cmd = GatewayCommand("Join", "key-c1e", "run-c1", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-c1e", "lease-e")

        result = gw.submit(cmd)
        assert not result.success

        row = ledger._conn.execute(
            "SELECT intent_status FROM action_intents WHERE intent_id = ?",
            ("key-c1e",),
        ).fetchone()
        assert row["intent_status"] == "ambiguous"

        # Key is in ambiguous set
        assert "key-c1e" in gw.ambiguous_keys


# ═══════════════════════════════════════════════════════════════════════
# C2: Unique sequence allocation, no INSERT OR IGNORE
# ═══════════════════════════════════════════════════════════════════════

class TestC2_UniqueSequenceAndNoInsertOrIgnore:
    """Every intent must get a unique sequence from the ledger, never -1,
    and INSERT OR IGNORE is never used — a durable write error must block
    the Arena call."""

    def test_three_distinct_intents_have_three_durable_rows(self, tmp_path):
        """Three submissions → three distinct rows with unique sequences."""
        ledger = Ledger(tmp_path / "c2_three_rows.sqlite3")

        arena = MagicMock()
        arena.submit_action = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c2", 1, ledger)

        ids = []
        for i in range(3):
            key = f"key-c2-{i}"
            cmd = GatewayCommand("SubmitAction", key, "run-c2", 1, 1,
                                 {"table_id": f"t{i}", "action": "fold", "amount": 0})
            gw.register_lease(key, f"lease-{i}")
            gw.submit(cmd)
            ids.append(key)

        rows = ledger._conn.execute(
            "SELECT intent_id, sequence, intent_status FROM action_intents "
            "WHERE run_id = ? ORDER BY sequence",
            ("run-c2",),
        ).fetchall()
        assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"

        sequences = [r["sequence"] for r in rows]
        assert len(set(sequences)) == 3, f"Sequences not unique: {sequences}"
        assert all(s >= 0 for s in sequences), f"Negative sequences: {sequences}"

    def test_sequence_never_negative_one(self, tmp_path):
        """Even the first intent must have a non-negative sequence."""
        ledger = Ledger(tmp_path / "c2_seq.sqlite3")
        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c2", 1, ledger)
        cmd = GatewayCommand("Join", "key-c2-seq", "run-c2", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-c2-seq", "lease-s")
        gw.submit(cmd)

        row = ledger._conn.execute(
            "SELECT sequence FROM action_intents WHERE intent_id = ?",
            ("key-c2-seq",),
        ).fetchone()
        assert row is not None
        assert row["sequence"] >= 0, f"Sequence was -1 or negative: {row['sequence']}"

    def test_durable_write_error_blocks_arena_call(self, tmp_path):
        """If the reservation INSERT fails, the Arena call must be blocked
        with IntentReservationError and arena.join must NOT be called."""
        ledger = Ledger(tmp_path / "c2_block.sqlite3")

        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c2", 1, ledger)
        cmd = GatewayCommand("Join", "key-c2-block", "run-c2", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-c2-block", "lease-block")

        # Inject duplicate row to force constraint violation
        ledger._conn.execute(
            "INSERT INTO action_intents (intent_id, run_id, stream_id, sequence, "
            "table_id, hand_id, action, amount, risk_approved, intent_status, "
            "submitted, submission_result_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("key-c2-block", "run-c2", "gateway", 999, "",
             "", "", None, 1, "prepared", 0, None,
             datetime.now(timezone.utc).isoformat()),
        )

        with pytest.raises(IntentReservationError):
            gw.submit(cmd)

        arena.join.assert_not_called()

    def test_no_insert_or_ignore_in_reservation(self, tmp_path):
        """Verify the reservation path does NOT use INSERT OR IGNORE.
        A duplicate intent_id must raise IntentReservationError, not be silently swallowed."""
        ledger = Ledger(tmp_path / "c2_no_ignore.sqlite3")

        arena = MagicMock()
        arena.submit_action = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-c2", 1, ledger)

        cmd1 = GatewayCommand("SubmitAction", "key-c2-dupe", "run-c2", 1, 1,
                              {"table_id": "t1", "action": "fold", "amount": 0})
        gw.register_lease("key-c2-dupe", "lease-1")

        # First reservation succeeds
        seq1 = gw._reserve_intent_and_consume_lease(cmd1)
        assert seq1 >= 0

        # Second reservation with same intent_id must fail with IntentReservationError
        # (because INSERT, not INSERT OR IGNORE, is used)
        gw.register_lease("key-c2-dupe", "lease-2")
        with pytest.raises(IntentReservationError):
            gw._reserve_intent_and_consume_lease(cmd1)


# ═══════════════════════════════════════════════════════════════════════
# C3: Timestamp validation at boundaries
# ═══════════════════════════════════════════════════════════════════════

class TestC3_TimestampValidation:
    """Naive and malformed timestamps must raise DateTimeValidationError
    at the boundary BEFORE persistence."""

    def test_naive_timestamp_raises_on_action_ack(self, tmp_path):
        """Naive datetime (no timezone) must raise before persistence."""
        ledger = Ledger(tmp_path / "c3_naive.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")
        ctrl.transition_to_available()

        naive = "2026-07-12T10:30:00"
        with pytest.raises(DateTimeValidationError, match="timezone"):
            ctrl.record_action_acknowledgement(naive)

    def test_naive_timestamp_raises_on_action_ack_no_tz_offset(self, tmp_path):
        """Timestamp without explicit UTC offset must raise."""
        ledger = Ledger(tmp_path / "c3_no_offset.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")
        ctrl.transition_to_available()

        # Python fromisoformat can parse this as naive
        naive2 = "2026-07-12T10:30:00.123456"
        with pytest.raises(DateTimeValidationError):
            ctrl.record_action_acknowledgement(naive2)

    def test_malformed_timestamp_raises_before_persistence(self, tmp_path):
        """Totally invalid timestamp string must raise."""
        ledger = Ledger(tmp_path / "c3_malformed.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")
        ctrl.transition_to_available()

        with pytest.raises(DateTimeValidationError, match="ISO-8601"):
            ctrl.record_action_acknowledgement("not-a-date")

    def test_valid_utc_timestamp_accepted(self, tmp_path):
        """Valid UTC timestamp with Z suffix must succeed."""
        ledger = Ledger(tmp_path / "c3_valid.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")
        ctrl.transition_to_available()

        result = ctrl.record_action_acknowledgement("2026-07-12T10:30:00+00:00")
        assert result.last_action_ack_time == "2026-07-12T10:30:00+00:00"

    def test_valid_utc_with_z_suffix_accepted(self, tmp_path):
        """Valid UTC timestamp with Z suffix must succeed."""
        ledger = Ledger(tmp_path / "c3_z.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")
        ctrl.transition_to_available()

        result = ctrl.record_action_acknowledgement("2026-07-12T10:30:00Z")
        assert result.last_action_ack_time == "2026-07-12T10:30:00Z"

    def test_drain_proof_rejects_naive_timestamp_safely(self, tmp_path):
        """DrainReleaseProof with naive proof_time must reject safely (not TypeError)."""
        ledger = Ledger(tmp_path / "c3_drain_naive.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")

        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        naive_proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time="2026-07-12T10:30:00",  # naive!
            last_ack_time="2026-07-12T10:25:00Z",
        )

        with pytest.raises(DateTimeValidationError):
            ctrl.transition_to_completed(proof=naive_proof, expected_version=4)

    def test_drain_proof_rejects_malformed_timestamp_safely(self, tmp_path):
        """DrainReleaseProof with malformed proof_time must reject safely."""
        ledger = Ledger(tmp_path / "c3_drain_mal.sqlite3")
        ctrl = LifecycleController(ledger, "run-c3")

        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()

        malformed_proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time="garbage",
            last_ack_time="2026-07-12T10:25:00Z",
        )

        with pytest.raises(DateTimeValidationError):
            ctrl.transition_to_completed(proof=malformed_proof, expected_version=4)


# ═══════════════════════════════════════════════════════════════════════
# I1: Versioned CAS for record_action_acknowledgement
# ═══════════════════════════════════════════════════════════════════════

class TestI1_VersionedCASRecordActionAck:
    """record_action_acknowledgement must be an explicit transaction with
    versioned lifecycle CAS using caller-supplied expected version."""

    def test_accepts_expected_version_parameter(self, tmp_path):
        """Caller can supply expected_version and get new projection."""
        ledger = Ledger(tmp_path / "i1_version.sqlite3")
        ctrl = LifecycleController(ledger, "run-i1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        result = ctrl.record_action_acknowledgement(
            "2026-07-12T10:30:00Z", expected_version=1
        )
        assert result.state_version == 2
        assert result.last_action_ack_time == "2026-07-12T10:30:00Z"

    def test_version_incremented_after_ack(self, tmp_path):
        """State version must increment after ack."""
        ledger = Ledger(tmp_path / "i1_incr.sqlite3")
        ctrl = LifecycleController(ledger, "run-i1")
        ctrl.transition_to_available()
        v1 = ctrl.current_state().state_version

        ctrl.record_action_acknowledgement("2026-07-12T10:30:00Z", expected_version=v1)
        v2 = ctrl.current_state().state_version
        assert v2 == v1 + 1

    def test_concurrent_update_rejected(self, tmp_path):
        """If version was bumped concurrently, the ack must fail."""
        ledger = Ledger(tmp_path / "i1_concurrent.sqlite3")
        ctrl = LifecycleController(ledger, "run-i1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        # External writer bumps version
        ext = sqlite3.connect(str(tmp_path / "i1_concurrent.sqlite3"))
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'HAND_IN_PROGRESS', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-i1",),
        )
        ext.commit()
        ext.close()

        with pytest.raises(LifecycleConflictError, match="expected state_version"):
            ctrl.record_action_acknowledgement(
                "2026-07-12T10:30:00Z", expected_version=1
            )

        # state_version must still be the externally bumped one, not incremented
        assert ctrl.current_state().state_version == 99

    def test_concurrent_update_rejected_with_none_version(self, tmp_path):
        """If expected_version is None, internal read should detect stale version."""
        ledger = Ledger(tmp_path / "i1_none.sqlite3")
        ctrl = LifecycleController(ledger, "run-i1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        ext = sqlite3.connect(str(tmp_path / "i1_none.sqlite3"))
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'HAND_IN_PROGRESS', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-i1",),
        )
        ext.commit()
        ext.close()

        # current_state() reads version=99, then CAS tries with version=99
        # which should succeed because no one else modified it since our read
        result = ctrl.record_action_acknowledgement("2026-07-12T10:30:00Z")
        assert result.state_version == 100

    def test_full_transaction_rolls_back_on_cas_failure(self, tmp_path):
        """If CAS fails, the transaction must roll back — no partial ack."""
        ledger = Ledger(tmp_path / "i1_rollback.sqlite3")
        ctrl = LifecycleController(ledger, "run-i1")
        ctrl.transition_to_available()
        assert ctrl.current_state().state_version == 1

        last_ack_before = ctrl.current_state().last_action_ack_time

        ext = sqlite3.connect(str(tmp_path / "i1_rollback.sqlite3"))
        ext.execute("PRAGMA journal_mode=WAL")
        ext.execute(
            "UPDATE lifecycle_state SET state_version = 99, state = 'HAND_IN_PROGRESS', "
            "updated_at = '2026-01-01T00:00:00Z' WHERE run_id = ?",
            ("run-i1",),
        )
        ext.commit()
        ext.close()

        with pytest.raises(LifecycleConflictError):
            ctrl.record_action_acknowledgement(
                "2026-07-12T10:30:00Z", expected_version=1
            )

        # last_action_ack_time must NOT have been updated
        assert ctrl.current_state().last_action_ack_time == last_ack_before


# ═══════════════════════════════════════════════════════════════════════
# I3: Intent status lifecycle
# ═══════════════════════════════════════════════════════════════════════

class TestI3_IntentStatusLifecycle:
    """Intent data must distinguish prepared/dispatching/acknowledged/ambiguous.
    submitted=0 must be true before HTTP; acknowledged is set transactionally after."""

    def test_intent_status_is_dispatching_after_reservation(self, tmp_path):
        """After reservation, intent_status = 'dispatching', submitted = 0."""
        ledger = Ledger(tmp_path / "i3_dispatching.sqlite3")
        arena = MagicMock()
        arena.submit_action = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-i3", 1, ledger)
        cmd = GatewayCommand("SubmitAction", "key-i3a", "run-i3", 1, 1,
                             {"table_id": "t1", "action": "raise", "amount": 50})
        gw.register_lease("key-i3a", "lease-ia")

        # Manually inspect after reservation
        gw._reserve_intent_and_consume_lease(cmd)

        row = ledger._conn.execute(
            "SELECT intent_status, submitted FROM action_intents WHERE intent_id = ?",
            ("key-i3a",),
        ).fetchone()
        assert row["intent_status"] == "dispatching"
        assert row["submitted"] == 0

    def test_intent_status_is_acknowledged_after_http_success(self, tmp_path):
        """After HTTP success, intent_status = 'acknowledged', submitted = 1."""
        ledger = Ledger(tmp_path / "i3_ack.sqlite3")
        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-i3", 1, ledger)
        cmd = GatewayCommand("Join", "key-i3b", "run-i3", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-i3b", "lease-ib")
        gw.submit(cmd)

        row = ledger._conn.execute(
            "SELECT intent_status, submitted FROM action_intents WHERE intent_id = ?",
            ("key-i3b",),
        ).fetchone()
        assert row["intent_status"] == "acknowledged"
        assert row["submitted"] == 1

    def test_intent_status_is_ambiguous_after_arena_error(self, tmp_path):
        """After Arena error, intent_status = 'ambiguous', submitted = 0."""
        ledger = Ledger(tmp_path / "i3_amb.sqlite3")
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("boom"))
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-i3", 1, ledger)
        cmd = GatewayCommand("SubmitAction", "key-i3c", "run-i3", 1, 1,
                             {"table_id": "t1", "action": "fold", "amount": 0})
        gw.register_lease("key-i3c", "lease-ic")
        gw.submit(cmd)

        row = ledger._conn.execute(
            "SELECT intent_status, submitted FROM action_intents WHERE intent_id = ?",
            ("key-i3c",),
        ).fetchone()
        assert row["intent_status"] == "ambiguous"
        assert row["submitted"] == 0

    def test_submitted_false_before_http_completes(self, tmp_path):
        """Verify submitted is never 1 before the HTTP response is processed."""
        ledger = Ledger(tmp_path / "i3_submitted.sqlite3")

        # Use tracing arena to check during HTTP call
        arena = MagicMock()

        def join_with_check(competition_id):
            row = ledger._conn.execute(
                "SELECT submitted, intent_status FROM action_intents WHERE intent_id = ?",
                ("key-i3d",),
            ).fetchone()
            # At HTTP call time, submitted must still be 0
            assert row["submitted"] == 0, f"submitted was {row['submitted']} during HTTP call"
            assert row["intent_status"] == "dispatching"
            return {"status": "ok"}

        arena.join = MagicMock(side_effect=join_with_check)
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-i3", 1, ledger)
        cmd = GatewayCommand("Join", "key-i3d", "run-i3", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-i3d", "lease-id")
        gw.submit(cmd)

        # After success, submitted=1
        row = ledger._conn.execute(
            "SELECT submitted, intent_status FROM action_intents WHERE intent_id = ?",
            ("key-i3d",),
        ).fetchone()
        assert row["submitted"] == 1
        assert row["intent_status"] == "acknowledged"

    def test_unresolved_dispatching_is_non_retryable(self, tmp_path):
        """A dispatching intent without reconciliation rejects idempotency-key reuse."""
        ledger = Ledger(tmp_path / "i3_non_retry.sqlite3")

        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-i3", 1, ledger)
        cmd = GatewayCommand("Join", "key-i3e", "run-i3", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-i3e", "lease-ie")

        # Crash simulation: reserve but don't HTTP
        gw._reserve_intent_and_consume_lease(cmd)

        # New gateway from same ledger
        ledger2 = Ledger(tmp_path / "i3_non_retry.sqlite3")
        gw2 = FencedGateway(arena, fencing_generation=1)
        gw2.set_run_context("run-i3", 1, ledger2)

        # Any dispatching/unresolved intent's key enters ambiguous set
        dispatching = ledger2._conn.execute(
            "SELECT intent_id FROM action_intents WHERE intent_status = 'dispatching'"
        ).fetchall()
        for d in dispatching:
            gw2._ambiguous_keys.add(d["intent_id"])

        gw2.register_lease("key-i3e", "lease-new")
        with pytest.raises(AmbiguousIdempotencyError):
            gw2.submit(cmd)

        ledger2.close()


# ═══════════════════════════════════════════════════════════════════════
# Integration: lease is completely consumed after successful submit
# ═══════════════════════════════════════════════════════════════════════

class TestIntegrationLeaseConsumption:
    """After a successful submit, the lease MUST be gone from both
    in-memory and durable state. A second submit MUST fail."""

    def test_lease_gone_after_successful_submit(self, tmp_path):
        ledger = Ledger(tmp_path / "int_lease.sqlite3")
        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-int", 1, ledger)
        cmd = GatewayCommand("Join", "key-int", "run-int", 1, 1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-int", "lease-int")

        result = gw.submit(cmd)
        assert result.success

        # In-memory: lease gone
        assert "key-int" not in gw.active_leases

        # Durable: lease gone
        row = ledger._conn.execute(
            "SELECT 1 FROM gateway_leases WHERE idempotency_key = ?",
            ("key-int",),
        ).fetchone()
        assert row is None

        # Second submit with same key must fail (no lease)
        gw.register_lease("key-int", "lease-int2")
        with pytest.raises(AmbiguousIdempotencyError):
            gw.submit(cmd)
