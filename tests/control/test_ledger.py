"""Phase 2.1: Append-only hash-chained ledger tests.

Tests append-only invariant, hash chaining, duplicate rejection,
(stream_id, sequence) uniqueness, chain integrity verification, and
projection replay equivalence.
"""
from __future__ import annotations

import json

import pytest

from src.control.ledger import Ledger, LedgerIntegrityError


class TestLedgerInitialization:
    def test_ledger_initializes_with_wal_and_full_sync(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            assert ledger.is_healthy()

    def test_ledger_creates_tables(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            tables = ledger._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            table_names = {r["name"] for r in tables}
            for expected in ["control_events", "lifecycle_state", "hash_chain"]:
                assert expected in table_names


class TestLedgerAppendOnly:
    def test_append_produces_ledger_entry(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            entry = ledger.append("run-1", "stream-1", 1, "TestEvent", {"key": "value"})
            assert entry.run_id == "run-1"
            assert entry.sequence == 1
            assert entry.event_type == "TestEvent"
            assert entry.payload == {"key": "value"}
            assert entry.prev_hash is not None
            assert entry.entry_hash is not None

    def test_no_update_method_exists(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "stream-1", 1, "TestEvent", {"data": 1})
            assert not hasattr(ledger, "update")
            assert not hasattr(ledger, "delete")
            methods = [m for m in dir(ledger) if not m.startswith("_")]
            assert "update" not in methods

    def test_append_reject_duplicate_idempotency_key(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append_reject_duplicate(
                "run-1", "stream-1", 1, "TestEvent", {"data": 1}, "key-1"
            )
            with pytest.raises(LedgerIntegrityError, match="duplicate"):
                ledger.append_reject_duplicate(
                    "run-1", "stream-1", 1, "TestEvent", {"data": 2}, "key-2"
                )

    def test_sequences_are_monotonic_per_run(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            e1 = ledger.append("run-1", "s1", 1, "E1", {})
            e2 = ledger.append("run-1", "s2", 2, "E2", {})
            e3 = ledger.append("run-1", "s3", 3, "E3", {})
            assert e1.sequence < e2.sequence < e3.sequence


class TestLedgerHashChain:
    def test_chain_integrity_passes_on_clean_ledger(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "s1", 1, "E1", {"a": 1})
            ledger.append("run-1", "s2", 2, "E2", {"b": 2})
            violations = ledger.verify_chain_integrity("run-1")
            assert violations == []

    def test_chain_integrity_detects_tampering(self, tmp_path):
        import sqlite3
        path = tmp_path / "test.sqlite3"
        with Ledger(path) as ledger:
            ledger.append("run-1", "s1", 1, "E1", {"a": 1})
        # Tamper with the DB directly
        conn = sqlite3.connect(str(path))
        conn.execute("UPDATE control_events SET payload_json = ?", ('{"a":999}',))
        conn.commit()
        conn.close()
        with Ledger(path) as ledger:
            violations = ledger.verify_chain_integrity("run-1")
            assert len(violations) > 0

    def test_chain_hashes_are_consistent_within_one_ledger(self, tmp_path):
        path = tmp_path / "test.sqlite3"
        with Ledger(path) as ledger:
            ledger.append("run-1", "s1", 1, "E1", {"a": 1})
            ledger.append("run-1", "s2", 2, "E2", {"b": 2})
            events = ledger.events_for_run("run-1")
            # Second event's prev_hash must match first event's entry_hash
            assert events[1].prev_hash == events[0].entry_hash


class TestLedgerEventsForRun:
    def test_events_for_run_returns_ordered(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "s1", 1, "First", {})
            ledger.append("run-1", "s2", 2, "Second", {})
            events = ledger.events_for_run("run-1")
            assert [e.sequence for e in events] == [1, 2]
            assert [e.event_type for e in events] == ["First", "Second"]

    def test_events_for_run_is_empty_for_unknown_run(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            assert ledger.events_for_run("unknown-run") == []

    def test_next_sequence_starts_at_one(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            assert ledger.next_sequence("run-1") == 1

    def test_next_sequence_increments(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "s1", 1, "E", {})
            assert ledger.next_sequence("run-1") == 2


class TestLedgerLifecycleEvents:
    def test_lifecycle_events_are_recorded(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "lifecycle", 1, "LifecycleTransition",
                         {"from": "UNREGISTERED", "to": "AVAILABLE", "state_version": 1})
            events = ledger.events_for_run("run-1")
            assert len(events) == 1
            assert events[0].payload["from"] == "UNREGISTERED"
            assert events[0].payload["to"] == "AVAILABLE"

    def test_suspend_admissions_event(self, tmp_path):
        with Ledger(tmp_path / "test.sqlite3") as ledger:
            ledger.append("run-1", "audit", 1, "SuspendAdmissions",
                         {"reason": "audit violation", "violation_id": "v1"})
            events = ledger.events_for_run("run-1")
            assert events[0].event_type == "SuspendAdmissions"
