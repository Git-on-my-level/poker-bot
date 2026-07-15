"""Single-host SQLite persistence for the replacement control plane.

This module deliberately owns no Arena side effects and no poker-policy logic.
It provides a small append-only event store that is durable enough for a
single-host controller: SQLite WAL mode, FULL synchronous commits, foreign keys,
and explicit transactions.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StoredEvent:
    run_id: str
    sequence: int
    event_type: str
    payload: dict[str, Any]
    recorded_at: str


class ControlPlaneStore:
    """Append-only local control-plane event store for exactly one host."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._create_schema()

    def _configure(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def _create_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS control_events (
                run_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                PRIMARY KEY (run_id, sequence)
            )
            """
        )

    def pragma(self, name: str) -> Any:
        row = self._conn.execute(f"PRAGMA {name}").fetchone()
        return row[0] if row is not None else None

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any]) -> StoredEvent:
        """Serialize and append one event with a per-run monotonic sequence."""
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        recorded_at = datetime.now(timezone.utc).isoformat()
        with self._conn:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM control_events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            sequence = int(row[0])
            self._conn.execute(
                """
                INSERT INTO control_events (run_id, sequence, event_type, payload_json, recorded_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, sequence, event_type, payload_json, recorded_at),
            )
        return StoredEvent(run_id, sequence, event_type, payload, recorded_at)

    def events_for(self, run_id: str) -> list[StoredEvent]:
        rows = self._conn.execute(
            """
            SELECT run_id, sequence, event_type, payload_json, recorded_at
            FROM control_events WHERE run_id = ? ORDER BY sequence
            """,
            (run_id,),
        ).fetchall()
        return [
            StoredEvent(
                run_id=row["run_id"],
                sequence=int(row["sequence"]),
                event_type=row["event_type"],
                payload=json.loads(row["payload_json"]),
                recorded_at=row["recorded_at"],
            )
            for row in rows
        ]
