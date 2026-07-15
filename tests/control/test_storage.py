"""Tests for the lightweight SQLite control-plane store."""

import sqlite3

from src.control.storage import ControlPlaneStore


def test_store_enables_wal_full_sync_and_foreign_keys(tmp_path):
    store = ControlPlaneStore(tmp_path / "control.sqlite3")

    assert store.pragma("journal_mode").lower() == "wal"
    assert store.pragma("synchronous") == 2  # SQLite FULL
    assert store.pragma("foreign_keys") == 1


def test_store_appends_events_atomically_with_monotonic_sequence(tmp_path):
    store = ControlPlaneStore(tmp_path / "control.sqlite3")

    first = store.append_event("run-1", "LifecycleStarted", {"state": "UNREGISTERED"})
    second = store.append_event("run-1", "AdmissionSuspended", {"reason": "test"})

    assert (first.sequence, second.sequence) == (1, 2)
    assert [event.event_type for event in store.events_for("run-1")] == [
        "LifecycleStarted",
        "AdmissionSuspended",
    ]


def test_store_reopens_with_persisted_event_history(tmp_path):
    path = tmp_path / "control.sqlite3"
    ControlPlaneStore(path).append_event("run-1", "LifecycleStarted", {"state": "UNREGISTERED"})

    reopened = ControlPlaneStore(path)

    assert [(event.sequence, event.event_type) for event in reopened.events_for("run-1")] == [
        (1, "LifecycleStarted"),
    ]


def test_store_rejects_non_json_event_payload(tmp_path):
    store = ControlPlaneStore(tmp_path / "control.sqlite3")

    try:
        store.append_event("run-1", "BadPayload", {"not_json": {1, 2}})
    except TypeError:
        pass
    else:
        raise AssertionError("non-JSON payload was accepted")

    assert store.events_for("run-1") == []
