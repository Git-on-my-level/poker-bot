"""Single-writer lifecycle controller.

Owns all lifecycle-state transitions with atomic SQL compare-and-swap
semantics.  Event append and lifecycle projection update are one SQLite
transaction — crash cannot leave ledger/projection divergent.

Only one controller instance per host; the SQL-level CAS guard
(UPDATE … WHERE state_version = ?) prevents concurrent mutation even
if two processes share the same database file.

DRAINING→COMPLETED and DRAINING→REVIEW_REQUIRED are proof-gated:
the generic ``transition()`` rejects them from DRAINING; callers must
use the proof-accepting ``transition_to_completed(proof)`` /
``transition_to_review_required(proof)`` which validate freshness and
record proof evidence atomically in the same SQLite transaction.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .ledger import Ledger
from .models import (
    DateTimeValidationError,
    DrainReleaseProof,
    LifecycleProjection,
    LifecycleState,
    EVENT_LIFECYCLE_TRANSITION,
)
from .transitions import is_legal, is_terminal

_ISO_TZ_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?"
    r"([+-]\d{2}:\d{2}|Z)$"
)


class LifecycleConflictError(Exception):
    """Expected version mismatch — another writer may be active."""


class IllegalTransitionError(Exception):
    """Transition is not in the legal transition table."""


class LifecycleController:
    """Manages lifecycle state for a single run with SQL atomic CAS guards.

    All transitions are a single SQLite transaction (event append +
    atomic CAS upsert of lifecycle_state).  The CAS uses
    ``UPDATE … WHERE state_version = ?``, checking rowcount == 1.
    """

    def __init__(self, ledger: Ledger, run_id: str):
        self._ledger = ledger
        self._run_id = run_id

    @property
    def run_id(self) -> str:
        return self._run_id

    def current_state(self) -> LifecycleProjection:
        rows = self._ledger._conn.execute(
            "SELECT state, state_version, updated_at, last_action_ack_time "
            "FROM lifecycle_state WHERE run_id = ?",
            (self._run_id,),
        ).fetchall()
        if not rows:
            return LifecycleProjection(
                run_id=self._run_id,
                state=LifecycleState.UNREGISTERED,
                state_version=0,
                updated_at=datetime.now(timezone.utc).isoformat(),
                last_action_ack_time=None,
            )
        row = rows[0]
        return LifecycleProjection(
            run_id=self._run_id,
            state=LifecycleState[row["state"]],
            state_version=int(row["state_version"]),
            updated_at=row["updated_at"],
            last_action_ack_time=row["last_action_ack_time"],
        )

    def _check_drain_bypass(self, current: LifecycleProjection, to_state: LifecycleState) -> None:
        if current.state == LifecycleState.DRAINING and to_state in (
            LifecycleState.COMPLETED,
            LifecycleState.REVIEW_REQUIRED,
        ):
            raise IllegalTransitionError(
                f"DRAINING→{to_state.name} requires DrainReleaseProof; "
                f"use the proof-accepting transition methods"
            )

    def _validate_drain_release_proof(
        self, proof: DrainReleaseProof, current: LifecycleProjection, now: datetime
    ) -> list[str]:
        blocks: list[str] = []
        if proof.locked_in_play:
            blocks.append("locked_in_play=True")
        if proof.pending_action:
            blocks.append("pending_action=True")
        if proof.active_table:
            blocks.append("active_table=True")
        if proof.join_in_flight:
            blocks.append("join_in_flight=True")
        if proof.unresolved_submission:
            blocks.append("unresolved_submission=True")

        proof_dt = self._read_drain_proof_time(proof)
        age_seconds = (now - proof_dt).total_seconds()
        if age_seconds > 60:
            blocks.append("proof not fresh (>60s old)")

        db_ack_time = self._normalize_last_ack(current.last_action_ack_time)
        if db_ack_time is not None:
            if proof_dt <= db_ack_time:
                blocks.append("proof_time not newer than persisted last_action_ack_time")

        return blocks

    @staticmethod
    def _validate_utc_datetime(timestamp: str, field_name: str) -> None:
        """Reject naive or malformed timestamps at the boundary."""
        if not _ISO_TZ_RE.match(timestamp):
            raise DateTimeValidationError(
                f"{field_name} must be a timezone-aware ISO-8601 string: "
                f"got {timestamp!r}"
            )
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise DateTimeValidationError(
                f"{field_name} must carry an explicit UTC offset (naive "
                f"datetime rejected): {timestamp!r}"
            )

    def _read_drain_proof_time(self, proof: DrainReleaseProof) -> datetime:
        raw = proof.proof_time
        if isinstance(raw, str):
            self._validate_utc_datetime(raw, "proof_time")
            return datetime.fromisoformat(raw)
        if hasattr(raw, "tzinfo") and (raw.tzinfo is None or raw.utcoffset() is None):
            raise DateTimeValidationError(
                f"proof_time must be timezone-aware: {raw!r}"
            )
        return raw

    def _normalize_last_ack(self, raw: str | None) -> datetime | None:
        if raw is None:
            return None
        self._validate_utc_datetime(raw, "last_action_ack_time")
        return datetime.fromisoformat(raw)

    def record_action_acknowledgement(
        self, timestamp: str, expected_version: int | None = None
    ) -> LifecycleProjection:
        """Persist action ack time with versioned CAS guard.

        Returns the new LifecycleProjection on success.
        Raises DateTimeValidationError on naive/malformed timestamps.
        Raises LifecycleConflictError on CAS version mismatch.
        """
        self._validate_utc_datetime(timestamp, "timestamp")

        current = self.current_state()
        if expected_version is not None and current.state_version != expected_version:
            raise LifecycleConflictError(
                f"record_action_acknowledgement: expected state_version="
                f"{expected_version}, actual={current.state_version}"
            )

        new_version = current.state_version + 1
        now = datetime.now(timezone.utc).isoformat()

        with self._ledger.transaction():
            self._ledger.ensure_run_initialized(self._run_id)
            cur = self._ledger._conn.execute(
                "INSERT INTO lifecycle_state (run_id, state, state_version, updated_at, "
                "last_action_ack_time) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "last_action_ack_time=excluded.last_action_ack_time, "
                "state_version=excluded.state_version, "
                "updated_at=excluded.updated_at "
                "WHERE lifecycle_state.state_version = ?",
                (
                    self._run_id,
                    current.state.name,
                    new_version,
                    now,
                    timestamp,
                    current.state_version,
                ),
            )
            if cur.rowcount == 0:
                raise LifecycleConflictError(
                    f"record_action_acknowledgement: CAS version "
                    f"{current.state_version} was modified concurrently"
                )

        return LifecycleProjection(
            run_id=self._run_id,
            state=current.state,
            state_version=new_version,
            updated_at=now,
            last_action_ack_time=timestamp,
        )

    def _transition_proof_gated(
        self,
        to_state: LifecycleState,
        proof: DrainReleaseProof | None,
        expected_version: int | None,
    ) -> LifecycleProjection:
        if proof is None:
            raise IllegalTransitionError(
                f"DrainReleaseProof required for DRAINING→{to_state.name}"
            )

        current = self.current_state()

        if expected_version is not None and current.state_version != expected_version:
            raise LifecycleConflictError(
                f"expected state_version={expected_version}, actual={current.state_version}"
            )

        if is_terminal(current.state):
            raise IllegalTransitionError(
                f"cannot transition from terminal state: {current.state.name}"
            )

        if current.state != LifecycleState.DRAINING:
            raise IllegalTransitionError(
                f"proof-gated transition only from DRAINING, current={current.state.name}"
            )

        if not is_legal(current.state, to_state):
            raise IllegalTransitionError(
                f"illegal transition: {current.state.name} -> {to_state.name}"
            )

        now = datetime.now(timezone.utc)
        blocks = self._validate_drain_release_proof(proof, current, now)
        if blocks:
            raise IllegalTransitionError(
                f"run={self._run_id}: drain release blocked: {', '.join(blocks)}"
            )

        new_version = current.state_version + 1
        now_iso = now.isoformat()

        with self._ledger.transaction():
            seq = self._ledger.next_sequence(self._run_id)
            self._ledger.append_in_transaction(
                run_id=self._run_id,
                stream_id="lifecycle",
                sequence=seq,
                event_type=EVENT_LIFECYCLE_TRANSITION,
                payload={
                    "from": current.state.name,
                    "to": to_state.name,
                    "state_version": new_version,
                    "drain_release_proof": {
                        "proof_time": proof.proof_time if isinstance(proof.proof_time, str)
                        else proof.proof_time.isoformat(),
                        "locked_in_play": proof.locked_in_play,
                        "pending_action": proof.pending_action,
                        "active_table": proof.active_table,
                        "join_in_flight": proof.join_in_flight,
                        "unresolved_submission": proof.unresolved_submission,
                        "last_action_ack_time": current.last_action_ack_time,
                    },
                },
            )

            cur = self._ledger._conn.execute(
                "INSERT INTO lifecycle_state (run_id, state, state_version, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET state=excluded.state, "
                "state_version=excluded.state_version, updated_at=excluded.updated_at "
                "WHERE lifecycle_state.state_version = ?",
                (self._run_id, to_state.name, new_version, now_iso,
                 current.state_version),
            )
            if cur.rowcount == 0:
                raise LifecycleConflictError(
                    f"CAS failed: state_version {current.state_version} was modified "
                    f"concurrently for run_id={self._run_id}"
                )

        return LifecycleProjection(
            run_id=self._run_id,
            state=to_state,
            state_version=new_version,
            updated_at=now_iso,
            last_action_ack_time=current.last_action_ack_time,
        )

    def transition(
        self, to_state: LifecycleState, expected_version: int | None = None
    ) -> LifecycleProjection:
        """Execute a lifecycle transition inside a single SQLite transaction.

        The CAS guard is the atomic ``UPDATE lifecycle_state SET …
        WHERE state_version = ?`` — if zero rows are matched the
        transaction is rolled back and LifecycleConflictError is raised.
        """
        current = self.current_state()

        if expected_version is not None and current.state_version != expected_version:
            raise LifecycleConflictError(
                f"expected state_version={expected_version}, actual={current.state_version}"
            )

        if is_terminal(current.state):
            raise IllegalTransitionError(
                f"cannot transition from terminal state: {current.state.name}"
            )

        self._check_drain_bypass(current, to_state)

        if not is_legal(current.state, to_state):
            raise IllegalTransitionError(
                f"illegal transition: {current.state.name} -> {to_state.name}"
            )

        new_version = current.state_version + 1
        now = datetime.now(timezone.utc).isoformat()

        # ── Single transaction: event append + atomic CAS ──────────────
        with self._ledger.transaction():
            seq = self._ledger.next_sequence(self._run_id)
            self._ledger.append_in_transaction(
                run_id=self._run_id,
                stream_id="lifecycle",
                sequence=seq,
                event_type=EVENT_LIFECYCLE_TRANSITION,
                payload={
                    "from": current.state.name,
                    "to": to_state.name,
                    "state_version": new_version,
                },
            )

            # Atomic CAS: only succeeds if state_version hasn't changed
            cur = self._ledger._conn.execute(
                "INSERT INTO lifecycle_state (run_id, state, state_version, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET state=excluded.state, "
                "state_version=excluded.state_version, updated_at=excluded.updated_at "
                "WHERE lifecycle_state.state_version = ?",
                (self._run_id, to_state.name, new_version, now,
                 current.state_version),
            )
            if cur.rowcount == 0:
                raise LifecycleConflictError(
                    f"CAS failed: state_version {current.state_version} was modified "
                    f"concurrently for run_id={self._run_id}"
                )

        return LifecycleProjection(
            run_id=self._run_id,
            state=to_state,
            state_version=new_version,
            updated_at=now,
            last_action_ack_time=current.last_action_ack_time,
        )

    def transition_to_available(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.AVAILABLE, expected_version)

    def transition_to_joining(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.JOINING, expected_version)

    def transition_to_seated(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.SEATED, expected_version)

    def transition_to_hand_in_progress(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.HAND_IN_PROGRESS, expected_version)

    def transition_to_draining(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.DRAINING, expected_version)

    def transition_to_paused(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.PAUSED_NO_NEW_ENTRY, expected_version)

    def transition_to_review_required(
        self, proof: DrainReleaseProof | None = None, expected_version: int | None = None
    ) -> LifecycleProjection:
        if proof is not None:
            return self._transition_proof_gated(LifecycleState.REVIEW_REQUIRED, proof, expected_version)
        return self.transition(LifecycleState.REVIEW_REQUIRED, expected_version)

    def transition_to_recovery_approved(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.RECOVERY_APPROVED, expected_version)

    def transition_to_busted(self, expected_version: int | None = None) -> LifecycleProjection:
        return self.transition(LifecycleState.BUSTED, expected_version)

    def transition_to_completed(
        self, proof: DrainReleaseProof | None = None, expected_version: int | None = None
    ) -> LifecycleProjection:
        if proof is not None:
            return self._transition_proof_gated(LifecycleState.COMPLETED, proof, expected_version)
        return self.transition(LifecycleState.COMPLETED, expected_version)

    def suspend_admissions(self, reason: str) -> LifecycleProjection:
        """Atomically transition to DRAINING and revoke all unused admission leases.

        Single SQLite transaction: event append + lifecycle CAS + lease revocation.
        """
        current = self.current_state()

        if is_terminal(current.state):
            raise IllegalTransitionError(
                f"cannot suspend from terminal state: {current.state.name}"
            )
        if not is_legal(current.state, LifecycleState.DRAINING):
            raise IllegalTransitionError(
                f"cannot suspend from {current.state.name}: DRAINING not a legal transition"
            )

        new_version = current.state_version + 1
        now = datetime.now(timezone.utc).isoformat()

        with self._ledger.transaction():
            seq = self._ledger.next_sequence(self._run_id)
            self._ledger.append_in_transaction(
                run_id=self._run_id,
                stream_id="lifecycle",
                sequence=seq,
                event_type=EVENT_LIFECYCLE_TRANSITION,
                payload={
                    "from": current.state.name,
                    "to": LifecycleState.DRAINING.name,
                    "state_version": new_version,
                    "reason": reason,
                },
            )

            cur = self._ledger._conn.execute(
                "INSERT INTO lifecycle_state (run_id, state, state_version, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET state=excluded.state, "
                "state_version=excluded.state_version, updated_at=excluded.updated_at "
                "WHERE lifecycle_state.state_version = ?",
                (self._run_id, LifecycleState.DRAINING.name, new_version, now,
                 current.state_version),
            )
            if cur.rowcount == 0:
                raise LifecycleConflictError(
                    f"CAS failed: state_version {current.state_version} was modified concurrently"
                )

            self._ledger._conn.execute(
                "UPDATE admission_leases SET state = 'revoked', consumed_at = ? "
                "WHERE run_id = ? AND state = 'issued'",
                (now, self._run_id),
            )

        return LifecycleProjection(
            run_id=self._run_id,
            state=LifecycleState.DRAINING,
            state_version=new_version,
            updated_at=now,
            last_action_ack_time=current.last_action_ack_time,
        )

    def approve_recovery(self, approval_id: str, recovery_manager: Any) -> LifecycleProjection:
        """Consume a valid two-human recovery approval and transition.

        Both the approval consumption and lifecycle CAS are in one
        SQLite transaction so a crash cannot split them.
        """
        current = self.current_state()

        if current.state != LifecycleState.REVIEW_REQUIRED:
            raise IllegalTransitionError(
                f"recovery approval requires REVIEW_REQUIRED state, current={current.state.name}"
            )

        new_version = current.state_version + 1
        now = datetime.now(timezone.utc).isoformat()

        with self._ledger.transaction():
            approval = recovery_manager.consume_approval(approval_id)

            seq = self._ledger.next_sequence(self._run_id)
            self._ledger.append_in_transaction(
                run_id=self._run_id,
                stream_id="lifecycle",
                sequence=seq,
                event_type=EVENT_LIFECYCLE_TRANSITION,
                payload={
                    "from": current.state.name,
                    "to": LifecycleState.RECOVERY_APPROVED.name,
                    "state_version": new_version,
                    "approval_id": approval_id,
                },
            )

            cur = self._ledger._conn.execute(
                "INSERT INTO lifecycle_state (run_id, state, state_version, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET state=excluded.state, "
                "state_version=excluded.state_version, updated_at=excluded.updated_at "
                "WHERE lifecycle_state.state_version = ?",
                (self._run_id, LifecycleState.RECOVERY_APPROVED.name, new_version, now,
                 current.state_version),
            )
            if cur.rowcount == 0:
                raise LifecycleConflictError(
                    f"CAS failed: state_version {current.state_version} was modified concurrently"
                )

        return LifecycleProjection(
            run_id=self._run_id,
            state=LifecycleState.RECOVERY_APPROVED,
            state_version=new_version,
            updated_at=now,
            last_action_ack_time=current.last_action_ack_time,
        )


def new_controller(db_path: str, run_id: str) -> LifecycleController:
    ledger = Ledger(db_path)
    return LifecycleController(ledger, run_id)
