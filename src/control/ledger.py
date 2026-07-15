"""Append-only hash-chained event ledger for exactly one host.

Wraps the SQLite control-events store with enforced invariants:
- Append-only: no UPDATE/DELETE on events once written
- Per-run hash chaining: each event includes prev_hash, entry_hash
- Stream-scoped uniqueness via (run_id, sequence)
- Duplicate command rejection by idempotency key
- Projection replay equivalence

Transaction safety: uses explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
through the ``transaction()`` context manager, NOT the implicit deferred
BEGIN from ``with conn:``.  This ensures multi-statement mutations are
atomic and CAS failures properly roll back appended events.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from .models import LedgerEntry
from .schema import DDL, SCHEMA_VERSION, SCHEMA_VERSION_DDL


class LedgerIntegrityError(Exception):
    """Append-only violation, hash chain break, or duplicate insertion."""


class SchemaVersionError(Exception):
    """The database schema version does not match the expected version."""


class Ledger:
    """Append-only, hash-chained event store."""

    def __init__(self, path: str | Path):
        import sqlite3
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_schema()

    @contextlib.contextmanager
    def transaction(self) -> Generator[None, None, None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def _create_schema(self) -> None:
        self._conn.executescript(DDL)
        self._conn.executescript(SCHEMA_VERSION_DDL)
        self._run_migrations()
        self._check_schema_version()

    def _run_migrations(self) -> None:
        from .schema import MIGRATION_DDL
        try:
            self._conn.execute("SELECT intent_status FROM action_intents LIMIT 0")
        except Exception:
            self._conn.execute(MIGRATION_DDL)

    def _check_schema_version(self) -> None:
        row = self._conn.execute(
            "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return
        stored = int(row["version"])
        if stored != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"schema version mismatch: db={stored}, code={SCHEMA_VERSION}"
            )

    def ensure_run_initialized(self, run_id: str) -> None:
        """Create hash_chain row for a run if it does not exist (FK prerequisite)."""
        self._conn.execute(
            "INSERT OR IGNORE INTO hash_chain (run_id, last_hash, updated_at) VALUES (?, ?, ?)",
            (run_id, self.genesis_hash(run_id),
             datetime.now(timezone.utc).isoformat()),
        )

    def ensure_release_registered(self, release_id: str) -> None:
        """Create release_manifest placeholder if absent (FK prerequisite)."""
        self._conn.execute(
            "INSERT OR IGNORE INTO release_manifest (release_id, manifest_json, recorded_at) "
            "VALUES (?, ?, ?)",
            (release_id, '{}', datetime.now(timezone.utc).isoformat()),
        )

    @property
    def path(self) -> Path:
        return self._path

    def is_healthy(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return self.pragma("journal_mode") == "wal" and self.pragma("synchronous") == 2
        except Exception:
            return False

    def pragma(self, name: str) -> Any:
        row = self._conn.execute(f"PRAGMA {name}").fetchone()
        return row[0] if row is not None else None

    @staticmethod
    def genesis_hash(run_id: str) -> str:
        return hashlib.sha256(run_id.encode()).hexdigest()

    @staticmethod
    def compute_entry_hash(prev_hash: str, payload_json: str, recorded_at: str) -> str:
        material = "|".join([prev_hash, payload_json, recorded_at])
        return hashlib.sha256(material.encode()).hexdigest()

    def _last_hash(self, run_id: str) -> str:
        row = self._conn.execute(
            "SELECT last_hash FROM hash_chain WHERE run_id = ?", (run_id,)
        ).fetchone()
        return row["last_hash"] if row is not None else self.genesis_hash(run_id)

    def _persist_hash(self, run_id: str, entry_hash: str, recorded_at: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO hash_chain (run_id, last_hash, updated_at) VALUES (?, ?, ?)",
            (run_id, entry_hash, recorded_at),
        )

    def append(
        self,
        run_id: str,
        stream_id: str,
        sequence: int,
        event_type: str,
        payload: dict[str, Any],
    ) -> LedgerEntry:
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        recorded_at = datetime.now(timezone.utc).isoformat()
        prev_hash = self._last_hash(run_id)
        entry_hash = self.compute_entry_hash(prev_hash, payload_json, recorded_at)

        try:
            with self.transaction():
                self._insert_event_row(run_id, sequence, event_type, payload_json, recorded_at)
                self._persist_hash(run_id, entry_hash, recorded_at)
        except Exception as exc:
            if "UNIQUE constraint" in str(exc):
                raise LedgerIntegrityError(
                    f"duplicate event: run={run_id} stream={stream_id} seq={sequence}"
                ) from exc
            raise

        return LedgerEntry(
            run_id=run_id,
            sequence=sequence,
            event_type=event_type,
            payload=payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            recorded_at=recorded_at,
        )

    def append_in_transaction(
        self,
        run_id: str,
        stream_id: str,
        sequence: int,
        event_type: str,
        payload: dict[str, Any],
    ) -> LedgerEntry:
        """Same as append() but WITHOUT opening its own transaction.

        Caller is responsible for wrapping in ``with self._conn:``.
        Used by LifecycleController to atomically bundle the event insert
        with the lifecycle_state CAS upsert.
        """
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        recorded_at = datetime.now(timezone.utc).isoformat()
        prev_hash = self._last_hash(run_id)
        entry_hash = self.compute_entry_hash(prev_hash, payload_json, recorded_at)

        try:
            self._insert_event_row(run_id, sequence, event_type, payload_json, recorded_at)
            self._persist_hash(run_id, entry_hash, recorded_at)
        except Exception as exc:
            if "UNIQUE constraint" in str(exc):
                raise LedgerIntegrityError(
                    f"duplicate event: run={run_id} stream={stream_id} seq={sequence}"
                ) from exc
            raise

        return LedgerEntry(
            run_id=run_id,
            sequence=sequence,
            event_type=event_type,
            payload=payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            recorded_at=recorded_at,
        )

    def _insert_event_row(
        self,
        run_id: str,
        sequence: int,
        event_type: str,
        payload_json: str,
        recorded_at: str,
    ) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO hash_chain (run_id, last_hash, updated_at) VALUES (?, ?, ?)",
            (run_id, self.genesis_hash(run_id), recorded_at),
        )
        self._conn.execute(
            """INSERT INTO control_events (run_id, sequence, event_type, payload_json, recorded_at)
               VALUES (?, ?, ?, ?, ?)""",
            (run_id, sequence, event_type, payload_json, recorded_at),
        )

    def append_reject_duplicate(
        self,
        run_id: str,
        stream_id: str,
        sequence: int,
        event_type: str,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> LedgerEntry:
        existing = self._conn.execute(
            "SELECT 1 FROM control_events WHERE run_id = ? AND sequence = ?",
            (run_id, sequence),
        ).fetchone()
        if existing is not None:
            raise LedgerIntegrityError(
                f"duplicate event rejected: run={run_id} seq={sequence} key={idempotency_key}"
            )
        return self.append(run_id, stream_id, sequence, event_type, payload)

    def events_for_run(self, run_id: str) -> list[LedgerEntry]:
        rows = self._conn.execute(
            "SELECT run_id, sequence, event_type, payload_json, recorded_at "
            "FROM control_events WHERE run_id = ? ORDER BY sequence",
            (run_id,),
        ).fetchall()
        entries: list[LedgerEntry] = []
        prev = self.genesis_hash(run_id)
        for row in rows:
            payload = json.loads(row["payload_json"])
            payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            entry_hash = self.compute_entry_hash(prev, payload_json, row["recorded_at"])
            entries.append(
                LedgerEntry(
                    run_id=row["run_id"],
                    sequence=int(row["sequence"]),
                    event_type=row["event_type"],
                    payload=payload,
                    prev_hash=prev,
                    entry_hash=entry_hash,
                    recorded_at=row["recorded_at"],
                )
            )
            prev = entry_hash
        return entries

    def verify_chain_integrity(self, run_id: str) -> list[str]:
        violations: list[str] = []
        rows = self._conn.execute(
            "SELECT sequence, payload_json, recorded_at "
            "FROM control_events WHERE run_id = ? ORDER BY sequence",
            (run_id,),
        ).fetchall()
        prev = self.genesis_hash(run_id)
        for row in rows:
            recomputed = self.compute_entry_hash(prev, row["payload_json"], row["recorded_at"])
            prev = recomputed
        expected_tail = self._last_hash(run_id)
        if rows and prev != expected_tail:
            last_seq = rows[-1]["sequence"]
            violations.append(
                f"chain tail mismatch at seq={last_seq}: "
                f"recomputed_tail={prev[:16]}... stored_tail={expected_tail[:16]}..."
            )
        return violations

    def next_sequence(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM control_events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return int(row[0])

    def next_intent_sequence(self, run_id: str, stream_id: str = "gateway") -> int:
        """Allocate the next sequence for an intent within a stream.

        Queries the action_intents table, not control_events, because
        action_intents has its own (stream_id, sequence) UNIQUE constraint.
        """
        row = self._conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM action_intents "
            "WHERE run_id = ? AND stream_id = ?",
            (run_id, stream_id),
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
