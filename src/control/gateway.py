"""Fenced Arena Gateway — sole side-effecting Arena client.

All Arena writes flow through typed commands with idempotency keys,
run IDs, expected lifecycle state versions, and an external FenceManager.
Stale/revoked generations are rejected before the HTTP call leaves the host.

Leases and ambiguous-key state are persisted in the ledger so a restart
does not lose safety. Intent writes are NEVER swallowed — an intent
write failure is a hard error because the call must not proceed without
a durable record of the attempt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class GatewayError(Exception):
    """Gateway-level error — no side effect was performed."""


class FenceGenerationExpiredError(GatewayError):
    """The fencing generation is stale; a newer writer has taken over."""


class LeasedRejectedError(GatewayError):
    """The lease for this command has been revoked or consumed."""


class AmbiguousIdempotencyError(GatewayError):
    """The idempotency key is ambiguous — explicit reconciliation required first."""


class StateVersionMismatchError(GatewayError):
    """The run's lifecycle state version does not match expectation."""


class IntentReservationError(GatewayError):
    """Durable intent reservation failed — submission must not proceed.

    Separate from IntentWriteError in models.py to avoid circular imports
    in modules that import GatewayError but not models.
    """
    pass


@dataclass(frozen=True)
class GatewayCommand:
    """Typed, idempotent command to the Arena gateway.

    This is the single canonical command type — ``FencedCommand`` in
    ``models.py`` is a historical alias that delegates here.
    """
    command_type: str
    idempotency_key: str
    run_id: str
    expected_state_version: int
    fencing_generation: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class GatewayResult:
    command: GatewayCommand
    success: bool
    arena_response: dict[str, Any] | None
    error: str | None


class FencedGateway:
    """Wraps an Arena client behind a fencing/lease gate.

    Only ONE gateway is the active writer per run. Any stale generation
    is rejected before the HTTP call leaves the host.

    Durability contract:
    1. Reservation: intent + lease revoke happens in ONE SQLite transaction
       BEFORE the HTTP call.  On restart, any dispatching/unresolved command
       is permanently non-retryable until reconciliation.
    2. Every intent gets a unique sequence allocated from the ledger.
    3. ``INSERT OR IGNORE`` is never used for intents — every write must
       succeed or the Arena call is blocked.
    """

    def __init__(self, arena_client: Any, fence_manager: Any | None = None,
                 fencing_generation: int = 0):
        self._arena = arena_client
        self._fence = fence_manager
        self._fencing_generation = fencing_generation
        self._active_leases: dict[str, str] = {}  # idempotency_key -> lease_id
        self._ambiguous_keys: set[str] = set()
        self._current_state_version: int | None = None
        self._current_run_id: str | None = None
        self._ledger: Any = None

    @property
    def fencing_generation(self) -> int:
        return self._fencing_generation

    @property
    def active_leases(self) -> dict[str, str]:
        return dict(self._active_leases)

    @property
    def ambiguous_keys(self) -> set[str]:
        return set(self._ambiguous_keys)

    def set_run_context(self, run_id: str, state_version: int, ledger: Any = None) -> None:
        """Set the current run and lifecycle state version to validate against.

        If a ledger is provided, reconstruct in-memory lease and ambiguity
        state from the persisted tables so a restarted gateway is safe.
        """
        self._current_run_id = run_id
        self._current_state_version = state_version
        self._ledger = ledger

        if ledger is not None:
            ledger.ensure_run_initialized(run_id)
            self._reconstruct_from_ledger(run_id)

    def _reconstruct_from_ledger(self, run_id: str) -> None:
        """Reconstruct in-memory lease and ambiguity state from durable tables."""
        if self._ledger is None:
            return

        # Reconstruct active leases
        rows = self._ledger._conn.execute(
            "SELECT idempotency_key, lease_id FROM gateway_leases WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        for row in rows:
            self._active_leases[row["idempotency_key"]] = row["lease_id"]

        # Reconstruct ambiguous keys (only unresolved ones)
        rows = self._ledger._conn.execute(
            "SELECT idempotency_key FROM gateway_ambiguous_keys "
            "WHERE run_id = ? AND reconciled = 0",
            (run_id,),
        ).fetchall()
        for row in rows:
            self._ambiguous_keys.add(row["idempotency_key"])

        # Reconstruct from dispatching/ambiguous intents that lost their lease
        rows = self._ledger._conn.execute(
            "SELECT intent_id FROM action_intents "
            "WHERE run_id = ? AND intent_status IN ('dispatching', 'ambiguous')",
            (run_id,),
        ).fetchall()
        for row in rows:
            self._ambiguous_keys.add(row["intent_id"])

    def register_lease(self, idempotency_key: str, lease_id: str) -> None:
        self._active_leases[idempotency_key] = lease_id
        if self._ledger is not None:
            self._ledger._conn.execute(
                "INSERT OR REPLACE INTO gateway_leases "
                "(idempotency_key, lease_id, run_id, created_at) VALUES (?, ?, ?, ?)",
                (idempotency_key, lease_id, self._current_run_id or "",
                 datetime.now(timezone.utc).isoformat()),
            )

    def _is_key_permanently_consumed(self, idempotency_key: str) -> bool:
        """Check if a key has been permanently consumed via reconciliation."""
        if self._ledger is None:
            return False
        row = self._ledger._conn.execute(
            "SELECT reconciled_result FROM gateway_ambiguous_keys WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return False
        return row["reconciled_result"] == "confirmed_success"

    def reconcile_ambiguous(self, idempotency_key: str, confirmed_success: bool) -> None:
        """Durably reconcile an ambiguous outcome in a single transaction.

        The gateway_ambiguous_keys INSERT/UPDATE and action_intents UPDATE
        are wrapped in a single SQLite transaction so a crash cannot split
        the reconciliation record from the intent status.

        If ``confirmed_success=True`` the command is considered permanently
        consumed — the same idempotency key can NEVER be used again.
        The reconciliation result is persisted atomically before any
        in-memory state is modified.

        If ``confirmed_success=False`` the key is cleared from ambiguity
        but the original key remains recorded as "not sent". A NEW
        idempotency key must be used for the actual retry.
        """
        now = datetime.now(timezone.utc).isoformat()

        if self._ledger is not None:
            with self._ledger.transaction():
                if confirmed_success:
                    self._ledger._conn.execute(
                        "INSERT OR REPLACE INTO gateway_ambiguous_keys "
                        "(idempotency_key, run_id, error, created_at, reconciled, "
                        "reconciled_at, reconciled_result) "
                        "VALUES (?, ?, ?, ?, 1, ?, ?)",
                        (idempotency_key, self._current_run_id or "",
                         "resolved", now, now, "confirmed_success"),
                    )
                    self._ledger._conn.execute(
                        "UPDATE action_intents SET intent_status = 'acknowledged', "
                        "reconciled = 1, reconciled_at = ?, reconciled_result = ? "
                        "WHERE intent_id = ?",
                        (now, "confirmed_success", idempotency_key),
                    )
                else:
                    self._ledger._conn.execute(
                        "INSERT OR REPLACE INTO gateway_ambiguous_keys "
                        "(idempotency_key, run_id, error, created_at, reconciled, "
                        "reconciled_at, reconciled_result) "
                        "VALUES (?, ?, ?, ?, 1, ?, ?)",
                        (idempotency_key, self._current_run_id or "",
                         "resolved", now, now, "confirmed_not_sent"),
                    )
                    self._ledger._conn.execute(
                        "UPDATE action_intents SET intent_status = 'acknowledged', "
                        "reconciled = 1, reconciled_at = ?, reconciled_result = ? "
                        "WHERE intent_id = ?",
                        (now, "confirmed_not_sent", idempotency_key),
                    )

        self._ambiguous_keys.discard(idempotency_key)

    def revoke_all_leases(self) -> int:
        count = len(self._active_leases)
        self._active_leases.clear()
        if self._ledger is not None and self._current_run_id is not None:
            self._ledger._conn.execute(
                "DELETE FROM gateway_leases WHERE run_id = ?",
                (self._current_run_id,),
            )
        return count

    def _verify_lease_durable(self, command: GatewayCommand) -> str:
        """Confirm a lease row exists in the DB and return its lease_id.

        Raises LeasedRejectedError if no active lease exists for the key.
        """
        lease_id = self._active_leases.get(command.idempotency_key)
        if lease_id is None:
            raise LeasedRejectedError(
                f"no active lease for idempotency_key={command.idempotency_key}"
            )
        if self._ledger is not None:
            row = self._ledger._conn.execute(
                "SELECT 1 FROM gateway_leases WHERE idempotency_key = ? AND run_id = ?",
                (command.idempotency_key, command.run_id),
            ).fetchone()
            if row is None:
                raise LeasedRejectedError(
                    f"lease not found in durable store: idempotency_key="
                    f"{command.idempotency_key}"
                )
        return lease_id

    def _reserve_intent_and_consume_lease(self, command: GatewayCommand) -> int:
        """Atomically reserve the intent (dispatching) and revoke the lease.

        Returns the allocated sequence number.  The entire operation is
        one SQLite transaction.  On any write failure, IntentReservationError
        is raised and the Arena call MUST NOT proceed.
        """
        if self._ledger is None:
            self._active_leases.pop(command.idempotency_key, None)
            return -1

        try:
            with self._ledger.transaction():
                # Allocate a unique per-run sequence for this intent
                seq = self._ledger.next_intent_sequence(command.run_id, "gateway")

                # Insert the intent row — NOT INSERT OR IGNORE
                now = datetime.now(timezone.utc).isoformat()
                self._ledger._conn.execute(
                    "INSERT INTO action_intents "
                    "(intent_id, run_id, stream_id, sequence, table_id, hand_id, "
                    "action, amount, risk_approved, intent_status, submitted, "
                    "submission_result_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        command.idempotency_key,
                        command.run_id,
                        "gateway",
                        seq,
                        command.payload.get("table_id", ""),
                        command.payload.get("hand_id", ""),
                        command.payload.get("action", ""),
                        command.payload.get("amount"),
                        1,            # risk_approved (pre-tested)
                        "dispatching", # intent_status
                        0,            # submitted
                        None,
                        now,
                    ),
                )

                # Revoke the lease in the SAME transaction
                self._ledger._conn.execute(
                    "DELETE FROM gateway_leases WHERE idempotency_key = ?",
                    (command.idempotency_key,),
                )

            self._active_leases.pop(command.idempotency_key, None)
            return seq

        except Exception as exc:
            raise IntentReservationError(
                f"durable intent reservation failed for "
                f"idempotency_key={command.idempotency_key}: {exc}"
            ) from exc

    def _record_submission_result(
        self, command: GatewayCommand, result_json: str, success: bool
    ) -> None:
        """Atomically record the acknowledged response after an HTTP call.

        Wrapped in Ledger.transaction() so related intent/ambiguity records
        cannot split on crash. Updates intent_status to 'acknowledged' (or
        leaves as 'dispatching' on error) and sets submission_result_json.
        """
        if self._ledger is None:
            return
        new_status = "acknowledged" if success else "dispatching"
        with self._ledger.transaction():
            self._ledger._conn.execute(
                "UPDATE action_intents SET submission_result_json = ?, intent_status = ?, "
                "submitted = ? WHERE intent_id = ?",
                (result_json, new_status, 1 if success else 0, command.idempotency_key),
            )

    def _mark_ambiguous_durable(self, command: GatewayCommand, error_str: str) -> None:
        """Atomically persist ambiguity state and in-memory set update.

        Both the gateway_ambiguous_keys INSERT and action_intents UPDATE
        happen inside a single SQLite transaction so a crash cannot leave
        them split.
        """
        self._ambiguous_keys.add(command.idempotency_key)
        if self._ledger is not None:
            with self._ledger.transaction():
                self._ledger._conn.execute(
                    "INSERT OR REPLACE INTO gateway_ambiguous_keys "
                    "(idempotency_key, run_id, error, created_at, reconciled, "
                    "reconciled_at, reconciled_result) "
                    "VALUES (?, ?, ?, ?, 0, NULL, NULL)",
                    (command.idempotency_key, command.run_id, error_str,
                     datetime.now(timezone.utc).isoformat()),
                )
                self._ledger._conn.execute(
                    "UPDATE action_intents SET intent_status = 'ambiguous' "
                    "WHERE intent_id = ?",
                    (command.idempotency_key,),
                )

    def submit(self, command: GatewayCommand) -> GatewayResult:
        # ── Validate fencing generation ────────────────────────────────
        if self._fence is not None:
            if not self._fence.is_valid(command.fencing_generation):
                raise FenceGenerationExpiredError(
                    f"fencing generation {command.fencing_generation} is "
                    f"stale/revoked (current={self._fence.current_generation})"
                )
        elif command.fencing_generation != self._fencing_generation:
            raise FenceGenerationExpiredError(
                f"fencing generation mismatch: cmd={command.fencing_generation} "
                f"gateway={self._fencing_generation}"
            )

        # ── Validate run_id ────────────────────────────────────────────
        if self._current_run_id is not None and command.run_id != self._current_run_id:
            raise GatewayError(
                f"run_id mismatch: expected={self._current_run_id}, got={command.run_id}"
            )

        # ── Validate lifecycle state version ───────────────────────────
        if (self._current_state_version is not None
                and command.expected_state_version != self._current_state_version):
            raise StateVersionMismatchError(
                f"state_version mismatch: expected={self._current_state_version}, "
                f"command={command.expected_state_version}"
            )

        # ── Validate command type ──────────────────────────────────────
        if command.command_type not in ("Join", "Rebuy", "SubmitAction"):
            raise GatewayError(f"unknown command type: {command.command_type}")

        # ── Check permanently consumed key ─────────────────────────────
        if self._is_key_permanently_consumed(command.idempotency_key):
            raise AmbiguousIdempotencyError(
                f"idempotency_key={command.idempotency_key} was permanently consumed "
                f"— cannot reissue"
            )

        # ── Check ambiguous key ─────────────────────────────────────────
        if command.idempotency_key in self._ambiguous_keys:
            raise AmbiguousIdempotencyError(
                f"idempotency_key={command.idempotency_key} is ambiguous — "
                f"reconcile before retrying"
            )

        # ── Check existing intent (idempotency guard) ───────────────────
        if self._ledger is not None:
            existing = self._ledger._conn.execute(
                "SELECT intent_status FROM action_intents WHERE intent_id = ?",
                (command.idempotency_key,),
            ).fetchone()
            if existing is not None:
                status = existing["intent_status"]
                if status == "acknowledged":
                    raise AmbiguousIdempotencyError(
                        f"idempotency_key={command.idempotency_key} was already "
                        f"acknowledged — cannot reissue"
                    )
                if status == "dispatching":
                    raise AmbiguousIdempotencyError(
                        f"idempotency_key={command.idempotency_key} is "
                        f"dispatching/unresolved — reconcile before retrying"
                    )

        # ── Verify lease exists durably ─────────────────────────────────
        self._verify_lease_durable(command)

        # ── RESERVATION: atomically reserve intent + consume lease ──────
        # This happens BEFORE any HTTP side effect. On crash/restart,
        # any dispatching/unresolved command is permanently non-retryable
        # until reconciliation.
        seq = self._reserve_intent_and_consume_lease(command)

        # ── Dispatch to Arena ──────────────────────────────────────────
        try:
            if command.command_type == "Join":
                resp = self._arena.join(command.payload.get("competition_id", ""))
            elif command.command_type == "Rebuy":
                resp = self._arena.rebuy(command.payload.get("competition_id", ""))
            elif command.command_type == "SubmitAction":
                resp = self._arena.submit_action(
                    table_id=command.payload["table_id"],
                    action=command.payload["action"],
                    amount=command.payload.get("amount"),
                    message=command.payload.get("message", ""),
                    reasoning=command.payload.get("reasoning", ""),
                )

            # HTTP succeeded — record acknowledgement
            self._record_submission_result(
                command, json.dumps(resp, default=str), success=True
            )
            return GatewayResult(command=command, success=True, arena_response=resp, error=None)

        except GatewayError:
            raise
        except Exception as exc:
            error_str = f"ambiguous: {exc}"
            self._mark_ambiguous_durable(command, error_str)
            return GatewayResult(
                command=command, success=False, arena_response=None,
                error=error_str,
            )

    def is_healthy(self) -> bool:
        if self._fence is not None:
            return self._fence.current_generation >= 0 and self._arena is not None
        return self._fencing_generation >= 0 and self._arena is not None
