"""JSONL hand-log replay loader.

Loads records from daily hand-log files, filters by table_id, and feeds
them through the legacy adapter into the harness replay runner.
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional


def _hand_log_files(log_dir: str) -> list[str]:
    """Return sorted list of run_*.jsonl files in the log directory."""
    if not os.path.isdir(log_dir):
        return []
    files = sorted(
        f for f in os.listdir(log_dir) if f.startswith("run_") and f.endswith(".jsonl")
    )
    return [os.path.join(log_dir, f) for f in files]


def load_records_by_table(
    log_dir: str,
    table_id: str,
) -> list[dict[str, Any]]:
    """Load all JSONL records for a specific table_id across all daily logs.

    Returns records in chronological order (sorted by file, then line order).
    Records are parsed as dicts — no adapter translation yet.
    """
    records: list[dict[str, Any]] = []
    for filepath in _hand_log_files(log_dir):
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("table_id") == table_id:
                    records.append(rec)
    return records


def load_records(
    log_dir: str,
    *,
    table_id: Optional[str] = None,
    competition_id: Optional[str] = None,
    hand_id_prefix: Optional[str] = None,
    max_records: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Load JSONL records with optional filters.

    At least one filter must be provided.
    """
    records: list[dict[str, Any]] = []
    for filepath in _hand_log_files(log_dir):
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if table_id is not None and rec.get("table_id") != table_id:
                    continue
                if competition_id is not None and rec.get("competition_id") != competition_id:
                    continue
                if hand_id_prefix is not None:
                    hid = rec.get("hand_id", "")
                    if not hid.startswith(hand_id_prefix):
                        continue

                records.append(rec)
                if max_records is not None and len(records) >= max_records:
                    return records

    return records
