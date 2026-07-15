"""Durable shadow evidence persistence with degradation signalling.

Persists observation, decision, submit_action records to SQLite with
foreign-key correlation to the active run. Write failure emits a
health/degradation signal that blocks future admission promotion but
never prevents servicing an existing obligated action in shadow.

No Arena side effects — purely local durable evidence.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class EvidenceRecord:
    run_id: str
    sequence: int
    operation: str
    table_id: str
    hand_id: str
    correlation_id: str
    action: Optional[str]
    amount: Optional[int]
    risk_validated: Optional[bool]
    risk_reason: str
    risk_available: bool
    reasoning: str
    confidence: Optional[float]
    result_status: str
    context_json: str
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        ctx = {}
        try:
            ctx = json.loads(self.context_json)
        except (json.JSONDecodeError, TypeError):
            pass
        return {
            "run_id": self.run_id,
            "sequence": self.sequence,
            "operation": self.operation,
            "table_id": self.table_id,
            "hand_id": self.hand_id,
            "correlation_id": self.correlation_id,
            "action": self.action,
            "amount": self.amount,
            "risk_validated": self.risk_validated,
            "risk_reason": self.risk_reason,
            "risk_available": self.risk_available,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "result_status": self.result_status,
            "context": ctx,
            "recorded_at": self.recorded_at,
        }


_SHADOW_EVIDENCE_DDL = """
CREATE TABLE IF NOT EXISTS shadow_evidence (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    sequence        INTEGER NOT NULL,
    operation       TEXT NOT NULL,
    table_id        TEXT NOT NULL DEFAULT '',
    hand_id         TEXT NOT NULL DEFAULT '',
    correlation_id  TEXT NOT NULL DEFAULT '',
    action          TEXT,
    amount          INTEGER,
    risk_validated  INTEGER,
    risk_reason     TEXT NOT NULL DEFAULT '',
    risk_available  INTEGER NOT NULL DEFAULT 0,
    reasoning       TEXT NOT NULL DEFAULT '',
    confidence      REAL,
    result_status   TEXT NOT NULL DEFAULT '',
    context_json    TEXT NOT NULL DEFAULT '{}',
    recorded_at     TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;
"""

_CREATE_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_shadow_evidence_run
    ON shadow_evidence (run_id, recorded_at);
CREATE INDEX IF NOT EXISTS idx_shadow_evidence_operation
    ON shadow_evidence (run_id, operation);
CREATE INDEX IF NOT EXISTS idx_shadow_evidence_hand
    ON shadow_evidence (run_id, hand_id);
CREATE INDEX IF NOT EXISTS idx_shadow_evidence_correlation
    ON shadow_evidence (run_id, correlation_id);
"""

_FENCE_STATE_DDL = """
CREATE TABLE IF NOT EXISTS fence_state (
    run_id          TEXT NOT NULL PRIMARY KEY,
    current_gen     INTEGER NOT NULL DEFAULT 0,
    revoked_gens    TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES hash_chain(run_id)
) STRICT;
"""


class EvidenceDegradationError(Exception):
    """Non-fatal: evidence persistence degraded but action servicing continues."""


class ShadowEvidenceStore:
    """Persists shadow evidence records to SQLite with per-run sequence.

    Write failures are non-fatal — they signal degradation but never
    prevent the adapter from servicing existing obligations. The caller
    checks `degraded` after writes to decide whether promotion readiness
    is blocked.
    """

    def __init__(self, db_path: str | Path):
        self._db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._degraded: bool = False
        self._degraded_reason: str = ""
        self._sequence_cache: dict[str, int] = {}

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def degraded_reason(self) -> str:
        return self._degraded_reason

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SHADOW_EVIDENCE_DDL)
            # Migration: add correlation_id column if missing on existing tables
            try:
                conn.execute(
                    "ALTER TABLE shadow_evidence ADD COLUMN correlation_id TEXT NOT NULL DEFAULT ''"
                )
            except sqlite3.OperationalError:
                pass  # column already exists
            conn.executescript(_CREATE_INDEX_DDL)
            self._conn = conn
            return conn
        except Exception as exc:
            self._mark_degraded(f"evidence connection failed: {exc}")
            raise EvidenceDegradationError(str(exc)) from exc

    def _mark_degraded(self, reason: str) -> None:
        self._degraded = True
        self._degraded_reason = reason

    def record_observation(
        self,
        run_id: str,
        table_id: str,
        hand_id: str,
        observation: dict[str, Any],
        correlation_id: str = "",
    ) -> Optional[EvidenceRecord]:
        """Persist an observation event. Returns None on failure."""
        return self._write_evidence(
            run_id=run_id,
            operation="observation",
            table_id=table_id,
            hand_id=hand_id,
            correlation_id=correlation_id,
            context=observation,
        )

    def record_decision(
        self,
        run_id: str,
        table_id: str,
        hand_id: str,
        action: str,
        amount: Optional[int],
        reasoning: str,
        confidence: float,
        correlation_id: str = "",
    ) -> Optional[EvidenceRecord]:
        """Persist a decision event. Returns None on failure."""
        return self._write_evidence(
            run_id=run_id,
            operation="decision",
            table_id=table_id,
            hand_id=hand_id,
            correlation_id=correlation_id,
            action=action,
            amount=amount,
            reasoning=reasoning,
            confidence=confidence,
            context={},
        )

    def record_submit_action(
        self,
        run_id: str,
        table_id: str,
        hand_id: str,
        action: str,
        amount: Optional[int],
        risk_validated: Optional[bool],
        risk_reason: str,
        risk_available: bool,
        reasoning: str,
        result_status: str,
        context: dict[str, Any],
        correlation_id: str = "",
    ) -> Optional[EvidenceRecord]:
        """Persist a submit_action event. Returns None on failure."""
        return self._write_evidence(
            run_id=run_id,
            operation="submit_action",
            table_id=table_id,
            hand_id=hand_id,
            correlation_id=correlation_id,
            action=action,
            amount=amount,
            risk_validated=risk_validated,
            risk_reason=risk_reason,
            risk_available=risk_available,
            reasoning=reasoning,
            result_status=result_status,
            context=context,
        )

    def _write_evidence(
        self,
        run_id: str,
        operation: str,
        table_id: str = "",
        hand_id: str = "",
        correlation_id: str = "",
        action: Optional[str] = None,
        amount: Optional[int] = None,
        risk_validated: Optional[bool] = None,
        risk_reason: str = "",
        risk_available: bool = False,
        reasoning: str = "",
        confidence: Optional[float] = None,
        result_status: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> Optional[EvidenceRecord]:
        try:
            conn = self._ensure_connection()
        except EvidenceDegradationError:
            return None

        try:
            seq = self._next_sequence(run_id, conn)
            recorded_at = datetime.now(timezone.utc).isoformat()
            ctx_json = json.dumps(context or {}, sort_keys=True, separators=(",", ":"))

            rv_int = None
            if risk_validated is True:
                rv_int = 1
            elif risk_validated is False:
                rv_int = 0

            ra_int = 1 if risk_available else 0

            with conn:
                conn.execute(
                    """INSERT INTO shadow_evidence
                       (run_id, sequence, operation, table_id, hand_id, correlation_id,
                        action, amount, risk_validated, risk_reason,
                        risk_available, reasoning, confidence, result_status,
                        context_json, recorded_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id, seq, operation, table_id, hand_id, correlation_id,
                        action, amount, rv_int, risk_reason,
                        ra_int, reasoning, confidence, result_status,
                        ctx_json, recorded_at,
                    ),
                )

            return EvidenceRecord(
                run_id=run_id,
                sequence=seq,
                operation=operation,
                table_id=table_id,
                hand_id=hand_id,
                correlation_id=correlation_id,
                action=action,
                amount=amount,
                risk_validated=risk_validated,
                risk_reason=risk_reason,
                risk_available=risk_available,
                reasoning=reasoning,
                confidence=confidence,
                result_status=result_status,
                context_json=ctx_json,
                recorded_at=recorded_at,
            )
        except Exception as exc:
            self._mark_degraded(f"evidence write failed: {exc}")
            return None

    def _next_sequence(self, run_id: str, conn: sqlite3.Connection) -> int:
        if run_id in self._sequence_cache:
            self._sequence_cache[run_id] += 1
            return self._sequence_cache[run_id]
        row = conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM shadow_evidence WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        seq = int(row[0])
        self._sequence_cache[run_id] = seq
        return seq

    def get_all_for_run(self, run_id: str) -> list[dict[str, Any]]:
        """Reconstruct all evidence records for a run."""
        try:
            conn = self._ensure_connection()
        except EvidenceDegradationError:
            return []

        try:
            rows = conn.execute(
                """SELECT * FROM shadow_evidence
                   WHERE run_id = ? ORDER BY sequence""",
                (run_id,),
            ).fetchall()
        except Exception:
            return []

        results: list[dict[str, Any]] = []
        for row in rows:
            record = EvidenceRecord(
                run_id=row["run_id"],
                sequence=int(row["sequence"]),
                operation=row["operation"],
                table_id=row["table_id"],
                hand_id=row["hand_id"],
                correlation_id=row["correlation_id"] if "correlation_id" in row.keys() else "",
                action=row["action"],
                amount=row["amount"],
                risk_validated=(
                    True if row["risk_validated"] == 1
                    else False if row["risk_validated"] == 0
                    else None
                ),
                risk_reason=row["risk_reason"],
                risk_available=bool(row["risk_available"]),
                reasoning=row["reasoning"],
                confidence=row["confidence"],
                result_status=row["result_status"],
                context_json=row["context_json"],
                recorded_at=row["recorded_at"],
            )
            results.append(record.to_dict())
        return results

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
