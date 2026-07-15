"""Temporary Oracle Phase 0 admission-containment regression tests.

This gate is containment only. It blocks new join/rebuy side effects and must not
interfere with pending-action servicing for already locked tables.
"""

import json

import pytest

from src.arena_client import ArenaClient, ConflictError, _admission_paused


@pytest.fixture
def credentials_file(tmp_path):
    path = tmp_path / ".arena-credentials"
    path.write_text(json.dumps({"apiKey": "test-key", "agentId": "test-agent"}))
    return str(path)


@pytest.fixture
def gate_file(tmp_path, monkeypatch):
    path = tmp_path / "admission_pause.json"
    monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(path))
    return path


def test_absent_admission_gate_allows_admission(gate_file):
    assert _admission_paused("new-competition") == (False, "")


def test_paused_admission_gate_blocks_join_before_http(credentials_file, gate_file, monkeypatch):
    gate_file.write_text(json.dumps({"paused": True, "reason": "Oracle Phase 0 containment"}))
    client = ArenaClient(credentials_path=credentials_file)
    calls = []
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(ConflictError, match="admission paused"):
        client.join("new-competition")

    assert calls == []


def test_paused_admission_gate_blocks_rebuy_before_http(credentials_file, gate_file, monkeypatch):
    gate_file.write_text(json.dumps({"paused": True, "reason": "Oracle Phase 0 containment"}))
    client = ArenaClient(credentials_path=credentials_file)
    calls = []
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: calls.append((args, kwargs)))

    with pytest.raises(ConflictError, match="(?i)admission paused"):
        client.rebuy("new-competition")

    assert calls == []


def test_corrupt_admission_gate_fails_closed(gate_file):
    gate_file.write_text("not-json")
    paused, reason = _admission_paused("new-competition")
    assert paused is True
    assert "unreadable" in reason


def test_pending_actions_are_not_an_admission_operation(credentials_file, gate_file, monkeypatch):
    """A live locked table may still be polled while new admission is suspended."""
    gate_file.write_text(json.dumps({"paused": True, "reason": "Oracle Phase 0 containment"}))
    client = ArenaClient(credentials_path=credentials_file)
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: {"tables": []})

    assert client.pending_actions("already-locked-competition") == {"tables": []}
