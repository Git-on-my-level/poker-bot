"""Runtime migration adapter — single integration seam for Arena writes.

Wires the control-plane gateway/ledger/fence/lifecycle system into the
main bot loop through two narrow wrappers: ``join`` and ``submit_action``.

Modes:
  shadow (default) — Arena communicates through legacy client; adapter
    only records correlated lifecycle/action evidence.  No additional
    Arena side effect.
  enforce        — All Arena writes go through FencedGateway.  No
    direct client call remains.

Idempotency keys are derived deterministically from competition + run +
table + hand (or decision index) so an independent decision never reuses
the same key and a stale/restarted runtime cannot accidentally write.
"""
from __future__ import annotations

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .evidence import ShadowEvidenceStore
from .fencing import FenceManager
from .gateway import (
    FencedGateway,
    GatewayCommand,
    GatewayResult,
    GatewayError,
    FenceGenerationExpiredError,
    LeasedRejectedError,
    AmbiguousIdempotencyError,
    StateVersionMismatchError,
    IntentReservationError,
)
from .ledger import Ledger
from .lifecycle import LifecycleController
from .models import LifecycleState


class RuntimeAdapterError(Exception):
    """Adapter-level error — shadow mode never raises these externally."""


class EnforcementBlockedError(GatewayError):
    """Enforce mode blocked an Arena write — call site must abort."""


# ── Idempotency key derivation ────────────────────────────────────────

def _derive_idempotency_key(
    competition_id: str,
    run_id: str,
    table_id: str,
    hand_id: str = "",
    decision_index: int = 0,
    operation: str = "submit_action",
) -> str:
    """Deterministic idempotency key from competition/run + identity context.

    Never reuse the same key across independent decisions — the key
    includes the run_id, table_id, hand_id, and a monotonically
    increasing decision_index.  A restarted runtime with a different
    run_id produces a different key.
    """
    material = "|".join([
        competition_id,
        run_id,
        table_id,
        hand_id or "no-hand",
        str(decision_index),
        operation,
    ])
    return hashlib.sha256(material.encode()).hexdigest()[:32]


# ═══════════════════════════════════════════════════════════════════════

@dataclass
class RuntimeAdapter:
    """Single runtime seam wrapping a per-run control-plane stack.

    Created once per main-loop session.  Reconstructs durable state
    from the ledger on restart.  In shadow mode, only records evidence
    and validates the action against the risk envelope — it does not
    mutate the actual Arena interaction.  In enforce mode, every write
    must pass through the gateway.

    The caller never calls ``client.submit_action`` or ``client.join``
    directly — it calls ``adapter.submit_action(...)`` and
    ``adapter.join(...)`` instead.
    """

    competition_id: str
    db_path: str | Path
    arena_client: Any  # the legacy ArenaClient instance
    mode: str = "shadow"  # "shadow" | "enforce"
    # Risk contract (optional — used in shadow to validate action envelope)
    risk_contract: Any = None
    # Strategy ref for recording evidence (optional)
    _engine: Any = None

    # ── Built during initialise() ─────────────────────────────────────
    _run_id: str = ""
    _ledger: Ledger | None = None
    _fence: FenceManager | None = None
    _gateway: FencedGateway | None = None
    _lifecycle: LifecycleController | None = None
    _evidence_store: ShadowEvidenceStore | None = None
    _decision_counter: int = 0
    _initialized: bool = False
    _degradation_reason: str = ""

    # ── Evidence log (shadow mode, in-memory fallback) ────────────────
    _shadow_evidence: list[dict[str, Any]] = field(default_factory=list)

    # ── Per-decision correlation ──────────────────────────────────────
    _current_correlation_id: str = ""

    # ── Readiness evaluation cadence ────────────────────────────────
    _last_readiness_check: float = 0.0
    _readiness_check_interval_s: float = 30.0

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def mode_is_enforce(self) -> bool:
        return self.mode == "enforce"

    @property
    def evidence(self) -> list[dict[str, Any]]:
        return list(self._shadow_evidence)

    def initialise(self, run_id: str | None = None) -> None:
        """Create or reconstruct the per-run control stack.

        On first call (or after a fresh DB), creates a new run_id and
        initialises fence generation 1.  If the ledger already exists
        (restart), reconstructs in-memory state from durable tables.
        """
        db_path = Path(self.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self._ledger = Ledger(db_path)

        # ── Recover or create run_id ──────────────────────────────
        if run_id is None:
            run_id = self._recover_run_id_from_db(db_path) or f"run-{uuid.uuid4().hex[:12]}"

        self._run_id = run_id
        self._ledger.ensure_run_initialized(run_id)

        # ── Durable evidence store ────────────────────────────────
        self._evidence_store = ShadowEvidenceStore(db_path)

        # ── Fence: recover generation from durable store ────────
        self._fence = FenceManager()
        recovered_gen, revoked_serials = self._recover_fence_state(db_path, run_id)
        if recovered_gen > 0:
            # Reconstruct: set the fence to the recovered generation
            for _ in range(recovered_gen):
                self._fence.new_generation()
            # Re-apply revocations
            for g in revoked_serials:
                self._fence.revoke_below(g + 1)
        else:
            self._fence.new_generation()  # start at generation 1
            self._persist_fence_state()

        # ── Wire auto-persist on fence mutation ─────────────────
        _orig_new_gen = self._fence.new_generation
        _orig_revoke = self._fence.revoke_below
        _adapter_ref = self
        def _persisting_new_gen():
            g = _orig_new_gen()
            _adapter_ref._persist_fence_state()
            return g
        def _persisting_revoke(g):
            n = _orig_revoke(g)
            _adapter_ref._persist_fence_state()
            return n
        self._fence.new_generation = _persisting_new_gen  # type: ignore[method-assign]
        self._fence.revoke_below = _persisting_revoke  # type: ignore[method-assign]

        self._persist_fence_state()  # ensure durable

        self._gateway = FencedGateway(
            self.arena_client,
            fence_manager=self._fence,
            fencing_generation=self._fence.current_generation,
        )

        self._lifecycle = LifecycleController(self._ledger, run_id)

        # Reconstruct by setting run context (this calls _reconstruct_from_ledger)
        current = self._lifecycle.current_state()
        self._gateway.set_run_context(
            run_id,
            current.state_version,
            self._ledger,
        )

        self._decision_counter = self._recover_decision_counter(db_path, run_id)
        self._initialized = True

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeAdapterError(
                "RuntimeAdapter not initialised — call .initialise() first"
            )

    # ── Durability reconstruction helpers ─────────────────────────────

    @staticmethod
    def _recover_run_id_from_db(db_path: Path) -> str | None:
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT run_id FROM lifecycle_state ORDER BY state_version DESC LIMIT 1"
            ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT run_id FROM hash_chain ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT run_id FROM shadow_evidence ORDER BY recorded_at DESC LIMIT 1"
                ).fetchone()
            conn.close()
            return row["run_id"] if row else None
        except Exception:
            return None

    @staticmethod
    def _recover_fence_state(db_path: Path, run_id: str) -> tuple[int, list[int]]:
        """Recover (current_gen, revoked_serial_numbers) from durable store."""
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            conn.execute(
                """CREATE TABLE IF NOT EXISTS fence_state (
                    run_id TEXT NOT NULL PRIMARY KEY,
                    current_gen INTEGER NOT NULL DEFAULT 0,
                    revoked_gens TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
                ) STRICT"""
            )
            row = conn.execute(
                "SELECT current_gen, revoked_gens FROM fence_state WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            conn.close()
            if row:
                gen = int(row["current_gen"])
                revoked_str = row["revoked_gens"]
                revoked = [int(x) for x in revoked_str.split(",") if x.strip()]
                return gen, revoked
            return 0, []
        except Exception:
            return 0, []

    def _persist_fence_state(self) -> None:
        if self._fence is None:
            return
        try:
            gen = self._fence.current_generation
            revoked = ",".join(str(g) for g in self._fence._revoked)
            ts = datetime.now(timezone.utc).isoformat()
            conn = self._ledger._conn
            conn.execute(
                """CREATE TABLE IF NOT EXISTS fence_state (
                    run_id TEXT NOT NULL PRIMARY KEY,
                    current_gen INTEGER NOT NULL DEFAULT 0,
                    revoked_gens TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
                ) STRICT"""
            )
            conn.execute(
                "INSERT OR REPLACE INTO fence_state (run_id, current_gen, revoked_gens, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (self._run_id, gen, revoked, ts),
            )
        except Exception as exc:
            self._degradation_reason = f"fence_state persistence failed: {exc}"

    @staticmethod
    def _recover_fence_generation(db_path: Path, run_id: str) -> int:
        gen, _ = RuntimeAdapter._recover_fence_state(db_path, run_id)
        return gen

    @staticmethod
    def _recover_decision_counter(db_path: Path, run_id: str) -> int:
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM shadow_evidence "
                "WHERE run_id = ? AND operation = 'submit_action'",
                (run_id,),
            ).fetchone()
            conn.close()
            return int(row["cnt"]) if row else 0
        except Exception:
            return 0

    # ── Evidence access ───────────────────────────────────────────────

    def get_durable_evidence(self) -> list[dict[str, Any]]:
        """Return all durable evidence records from SQLite."""
        if self._evidence_store is not None:
            try:
                return self._evidence_store.get_all_for_run(self._run_id)
            except Exception:
                pass
        return list(self._shadow_evidence)

    def degradation_signal_active(self) -> bool:
        """Return True if persistence or health is degraded."""
        if self._degradation_reason:
            return True
        if self._evidence_store is None:
            self._degradation_reason = "evidence_store not initialized"
            return True
        if self._evidence_store.degraded:
            self._degradation_reason = self._evidence_store.degraded_reason
            return True
        if self._ledger is not None and not self._ledger.is_healthy():
            self._degradation_reason = "ledger unhealthy"
            return True
        return False

    def check_shadow_readiness(self, force: bool = False) -> dict[str, Any] | None:
        """Evaluate shadow readiness at bounded cadence (30s default).

        Returns a dict with verdict, flags, details on evaluation,
        or None if the cadence hasn't elapsed (no-op).

        This is read-only — zero Arena calls, no poker action, no
        mode flip, no admission change.

        When ``force=True``, evaluates immediately regardless of cadence.
        """
        from time import time

        now = time()
        if not force and (now - self._last_readiness_check) < self._readiness_check_interval_s:
            return None

        self._last_readiness_check = now

        from .readiness import ShadowReadinessEvaluator, ReadinessVerdict

        evaluator = ShadowReadinessEvaluator(self)
        report = evaluator.evaluate()

        result = {
            "verdict": report.verdict.value,
            "is_go": report.is_go,
            "flags": [f.value for f in report.flags],
            "details": report.details,
        }
        return result

    # ── Lifecycle transitions ─────────────────────────────────────────

    def _sync_gateway_version(self) -> None:
        """Update the gateway's cached lifecycle state version after a transition."""
        if self._gateway is not None and self._lifecycle is not None:
            self._gateway._current_state_version = (
                self._lifecycle.current_state().state_version
            )

    def _advance_to_joining(self) -> None:
        self._ensure_initialized()
        current = self._lifecycle.current_state()
        if current.state == LifecycleState.UNREGISTERED:
            self._lifecycle.transition_to_available()
            current = self._lifecycle.current_state()
        if current.state == LifecycleState.AVAILABLE:
            self._lifecycle.transition_to_joining()
        self._sync_gateway_version()

    def _advance_to_seated(self) -> None:
        current = self._lifecycle.current_state()
        if current.state == LifecycleState.JOINING:
            self._lifecycle.transition_to_seated()
        self._sync_gateway_version()

    def _advance_to_hand_in_progress(self) -> None:
        current = self._lifecycle.current_state()
        if current.state == LifecycleState.SEATED:
            self._lifecycle.transition_to_hand_in_progress()
        self._sync_gateway_version()

    # ── Join adapter ──────────────────────────────────────────────────

    def join(self, competition_id: str | None = None) -> dict[str, Any]:
        """Join a competition.

        Shadow mode: delegates directly to the legacy ArenaClient.join()
        and records evidence.  The gateway is NOT used for the Arena call.

        Enforce mode: routes through FencedGateway as a typed Join command
        with a deterministically derived idempotency key.
        """
        self._ensure_initialized()
        cid = competition_id or self.competition_id

        self._advance_to_joining()

        if self.mode_is_enforce:
            return self._join_enforce(cid)

        return self._join_shadow(cid)

    def _join_shadow(self, competition_id: str) -> dict[str, Any]:
        """Shadow join: legacy client call + evidence recording."""
        result = self.arena_client.join(competition_id)
        self._shadow_evidence.append({
            "operation": "join",
            "competition_id": competition_id,
            "mode": "shadow",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "result": result,
        })
        self._advance_to_seated()
        return result

    def _join_enforce(self, competition_id: str) -> dict[str, Any]:
        """Enforce join through the fenced gateway."""
        run_ctx = self._run_id
        version = self._lifecycle.current_state().state_version
        fence_gen = self._fence.current_generation

        key = _derive_idempotency_key(
            competition_id, self._run_id, "", "", 0, "join"
        )

        cmd = GatewayCommand(
            command_type="Join",
            idempotency_key=key,
            run_id=run_ctx,
            expected_state_version=version,
            fencing_generation=fence_gen,
            payload={"competition_id": competition_id},
        )

        lease_id = f"lease-join-{key[:8]}"
        self._gateway.register_lease(key, lease_id)

        try:
            result = self._gateway.submit(cmd)
        except (FenceGenerationExpiredError, LeasedRejectedError,
                StateVersionMismatchError, AmbiguousIdempotencyError,
                IntentReservationError) as exc:
            raise EnforcementBlockedError(
                f"enforce join blocked: {exc}"
            ) from exc

        if not result.success:
            raise EnforcementBlockedError(
                f"enforce join failed: {result.error}"
            )

        self._advance_to_seated()
        return result.arena_response or {}

    # ── Submit-action adapter ─────────────────────────────────────────

    def submit_action(
        self,
        table_id: str,
        action: str,
        amount: int | None = None,
        message: str = "",
        reasoning: str = "",
        hand_id: str = "",
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit a poker action.

        Shadow mode: legacy client.submit_action + risk validation +
        evidence recording.  The risk contract validates the action
        falls within the allowed envelope but does NOT reject — it only
        records whether the envelope was satisfied.  Uses real action
        context (bb, my_stack, allowed_actions) passed by the caller,
        not fabricated defaults.

        Enforce mode: routes through FencedGateway.  Action must match
        the risk-approved envelope exactly.  No post-risk mutation.
        """
        self._ensure_initialized()
        self._decision_counter += 1
        dec_idx = self._decision_counter

        self._advance_to_hand_in_progress()

        # Use real context from caller, with safe fallback
        ctx = dict(context) if context else {}

        # Validate against risk envelope (shadow records; enforce enforces)
        risk_available = self.risk_contract is not None
        if risk_available:
            try:
                self.risk_contract.approve(action, amount, ctx)
                risk_ok = True
                risk_reason = ""
            except Exception as exc:
                risk_ok = False
                risk_reason = str(exc)
                if self.mode_is_enforce:
                    raise EnforcementBlockedError(
                        f"risk rejected in enforce mode: {risk_reason}"
                    ) from exc
        else:
            risk_ok = None
            risk_reason = "risk_unavailable: no contract configured"
            # Explicit risk_unavailable — blocks promotion but never
            # changes the obligated poker action in shadow.
            ctx["_risk_unavailable"] = True

        if self.mode_is_enforce:
            return self._submit_action_enforce(
                table_id, action, amount, message, reasoning,
                hand_id, dec_idx,
            )

        return self._submit_action_shadow(
            table_id, action, amount, message, reasoning,
            hand_id, dec_idx, risk_ok, risk_reason, risk_available, ctx,
        )

    def _submit_action_shadow(
        self,
        table_id: str,
        action: str,
        amount: int | None,
        message: str,
        reasoning: str,
        hand_id: str,
        dec_idx: int,
        risk_ok: bool | None,
        risk_reason: str,
        risk_available: bool,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Shadow submit: legacy call + durable evidence recording."""
        result = self.arena_client.submit_action(
            table_id=table_id,
            action=action,
            amount=amount,
            message=message or " ",
            reasoning=reasoning or " ",
        )

        result_status = ""
        if isinstance(result, dict):
            result_status = result.get("status", "")[:200]

        # ── Durable evidence persistence ──────────────────────────
        ctx_for_evidence = dict(context)
        ctx_for_evidence["table_id"] = table_id

        if self._evidence_store is not None:
            self._evidence_store.record_submit_action(
                run_id=self._run_id,
                table_id=table_id,
                hand_id=hand_id,
                action=action,
                amount=amount,
                risk_validated=risk_ok,
                risk_reason=risk_reason,
                risk_available=risk_available,
                reasoning=reasoning,
                result_status=result_status,
                context=ctx_for_evidence,
                correlation_id=self._current_correlation_id,
            )
        else:
            # Degradation: in-memory fallback
            self._shadow_evidence.append({
                "operation": "submit_action",
                "table_id": table_id,
                "action": action,
                "amount": amount,
                "hand_id": hand_id,
                "correlation_id": self._current_correlation_id,
                "risk_validated": risk_ok,
                "risk_reason": risk_reason,
                "risk_available": risk_available,
                "dec_idx": dec_idx,
                "result_status": result_status,
                "context": ctx_for_evidence,
                "mode": "shadow",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        # ── In-memory evidence (backward compat) ──────────────────
        self._shadow_evidence.append({
            "operation": "submit_action",
            "mode": "shadow",
            "table_id": table_id,
            "action": action,
            "amount": amount,
            "decision_index": dec_idx,
            "hand_id": hand_id,
            "correlation_id": self._current_correlation_id,
            "risk_validated": risk_ok,
            "risk_reason": risk_reason,
            "risk_available": risk_available,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "result_status": result_status,
        })

        # Record lifecycle action acknowledgment
        try:
            self._lifecycle.record_action_acknowledgement(
                datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            pass  # non-fatal in shadow

        return result

    def _submit_action_enforce(
        self,
        table_id: str,
        action: str,
        amount: int | None,
        message: str,
        reasoning: str,
        hand_id: str,
        dec_idx: int,
    ) -> dict[str, Any]:
        """Enforce submit through the fenced gateway.

        No post-risk action mutation is permitted — the gateway receives
        exactly the approved action/amount.
        """
        key = _derive_idempotency_key(
            self.competition_id, self._run_id, table_id,
            hand_id, dec_idx, "submit_action",
        )

        run_ctx = self._run_id
        version = self._lifecycle.current_state().state_version
        fence_gen = self._fence.current_generation

        cmd = GatewayCommand(
            command_type="SubmitAction",
            idempotency_key=key,
            run_id=run_ctx,
            expected_state_version=version,
            fencing_generation=fence_gen,
            payload={
                "table_id": table_id,
                "action": action,
                "amount": amount,
                "message": message,
                "reasoning": reasoning,
            },
        )

        lease_id = f"lease-act-{key[:8]}"
        self._gateway.register_lease(key, lease_id)

        try:
            result = self._gateway.submit(cmd)
        except (FenceGenerationExpiredError, LeasedRejectedError,
                StateVersionMismatchError, AmbiguousIdempotencyError,
                IntentReservationError) as exc:
            raise EnforcementBlockedError(
                f"enforce submit_action blocked: {exc}"
            ) from exc

        if not result.success:
            raise EnforcementBlockedError(
                f"enforce submit_action failed: {result.error}"
            )

        try:
            self._lifecycle.record_action_acknowledgement(
                datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            pass

        return result.arena_response or {}

    # ── Shadow observation helpers ────────────────────────────────────

    def record_observation(
        self, table_id: str, hand_id: str, observation: dict[str, Any],
    ) -> None:
        """Record a pending-action observation in shadow mode.

        Generates a fresh per-decision correlation ID so evidence chain
        grouping works even when Arena provides an empty hand_id.
        Persists durably to SQLite. Does NOT produce an Arena side effect.
        """
        import uuid as _uuid
        self._current_correlation_id = f"corr-{_uuid.uuid4().hex[:12]}"

        if self._evidence_store is not None:
            self._evidence_store.record_observation(
                run_id=self._run_id,
                table_id=table_id,
                hand_id=hand_id,
                observation=observation,
                correlation_id=self._current_correlation_id,
            )
        # Always keep in-memory fallback
        self._shadow_evidence.append({
            "operation": "observe",
            "table_id": table_id,
            "hand_id": hand_id,
            "correlation_id": self._current_correlation_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "observation": observation,
        })

    def record_decision(
        self, table_id: str, action: str, amount: int | None,
        reasoning: str, confidence: float, hand_id: str = "",
    ) -> None:
        """Record the strategy decision before submission.

        Uses the correlation_id from the most recent record_observation
        to link observation→decision→submit for the same table/action cycle.
        Persists durably to SQLite. Shadow mode only — no Arena side effect.
        """
        if self._evidence_store is not None:
            self._evidence_store.record_decision(
                run_id=self._run_id,
                table_id=table_id,
                hand_id=hand_id,
                action=action,
                amount=amount,
                reasoning=reasoning,
                confidence=confidence,
                correlation_id=self._current_correlation_id,
            )
        # Always keep in-memory fallback
        self._shadow_evidence.append({
            "operation": "decide",
            "table_id": table_id,
            "action": action,
            "amount": amount,
            "reasoning": reasoning[:200] if reasoning else "",
            "confidence": confidence,
            "hand_id": hand_id,
            "correlation_id": self._current_correlation_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    # ── Durable reconstruction ────────────────────────────────────────

    @classmethod
    def reconstruct(
        cls,
        db_path: str | Path,
        arena_client: Any,
        competition_id: str = "",
        mode: str = "shadow",
        risk_contract: Any = None,
    ) -> "RuntimeAdapter":
        """Factory that reconstructs from an existing ledger.

        If the ledger exists and has state, it recovers the run_id from
        lifecycle_state.  Otherwise it falls back to creating a fresh
        adapter with a new run_id.

        This is the method main.py should call — it guarantees
        run identity stability across process restarts.
        """
        db = Path(db_path)

        if not db.exists():
            adapter = cls(
                competition_id=competition_id,
                db_path=db_path,
                arena_client=arena_client,
                mode=mode,
                risk_contract=risk_contract,
            )
            adapter.initialise()
            return adapter

        # Try to recover run_id from ledger
        run_id = cls._recover_run_id_from_db(db)

        adapter = cls(
            competition_id=competition_id,
            db_path=db_path,
            arena_client=arena_client,
            mode=mode,
            risk_contract=risk_contract,
        )
        adapter.initialise(run_id=run_id)
        return adapter

    # ── Lifecycle / introspection ─────────────────────────────────────

    def current_lifecycle(self) -> str:
        if self._lifecycle is None:
            return "UNREGISTERED"
        return self._lifecycle.current_state().state.name

    def is_healthy(self) -> bool:
        if self._gateway is None or self._ledger is None:
            return False
        return self._gateway.is_healthy() and self._ledger.is_healthy()

    def close(self) -> None:
        if self._evidence_store is not None:
            self._evidence_store.close()
        if self._ledger is not None:
            self._ledger.close()

    def __enter__(self) -> "RuntimeAdapter":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
