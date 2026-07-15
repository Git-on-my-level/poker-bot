"""Local fsynced intent log that flushes before an Arena action.

Blocking admission when the central ledger or local WAL is unhealthy.
Existing obligations proceed with one surviving durable sink and
backfill later. Never replaces an audit failure with a fold policy.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class IntentWAL:
    """Fsynced write-ahead log for action intents before Arena submission.

    Every intent is fsynced before the corresponding Arena HTTP call.
    This ensures at-least-once durability even if the process crashes
    after persisting but before receiving the HTTP response.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def write_intent(self, intent: dict[str, Any]) -> None:
        record = {
            **intent,
            "wal_recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(str(self._path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def read_all_intents(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        intents: list[dict[str, Any]] = []
        with open(self._path) as f:
            for line in f:
                line = line.strip()
                if line:
                    intents.append(json.loads(line))
        return intents

    def reconcile(self, ledger_sequences: set[int]) -> list[dict[str, Any]]:
        """Return intents whose sequences are not yet in the ledger."""
        return [i for i in self.read_all_intents() if i.get("sequence") not in ledger_sequences]

    def is_healthy(self) -> bool:
        try:
            probe_path = self._path.parent / f".wal_health_probe_{os.getpid()}"
            fd = os.open(str(probe_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, b"wal_health_probe\n")
                os.fsync(fd)
            finally:
                os.close(fd)
            result = probe_path.exists() and probe_path.stat().st_size > 0
            probe_path.unlink(missing_ok=True)
            return result
        except (OSError, PermissionError):
            return False
