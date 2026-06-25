"""Tests for src/state.py — PokerState persistent state management."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from src.state import DEFAULT_STATE, PokerState, BankrollTracker


@pytest.fixture
def tmp_state_path(tmp_path):
    """Return a temp file path for state (never pre-created)."""
    return tmp_path / ".arena-poker-state"


@pytest.fixture
def ps(tmp_state_path):
    """PokerState instance pointed at a temp file."""
    return PokerState(state_path=tmp_state_path)


class TestBankrollTrackerApiSync:
    def test_locked_in_play_total_chips_is_not_season_over(self, ps):
        tracker = BankrollTracker(ps)
        tracker.initialize(bankroll=1000, buy_in_amount=1000)
        tracker.record_buy_in(1000)

        tracker.sync_from_api({
            "bankrollChips": 0,
            "tableChips": 5084,
            "totalChips": 5084,
            "totalHands": 329,
            "chipState": "locked_in_play",
        }, live_table_ids=[])

        assert tracker.can_rebuy()
        assert not tracker.is_season_over()
        state = ps.load()
        assert state["status"] == "active"
        assert state["bankroll"] == 5084


# ---------------------------------------------------------------------------
# load / save round-trip
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_load_returns_defaults_when_file_missing(self, ps):
        state = ps.load()
        assert state == DEFAULT_STATE

    def test_save_and_load_preserves_all_fields(self, ps):
        original = ps._defaults()
        # Set every field to a non-default value so we know they survive
        original["competitionId"] = "comp-123"
        original["matchId"] = "match-456"
        original["status"] = "active"
        original["phase"] = "preflop"
        original["completedHands"] = 42
        original["targetHands"] = 100
        original["adjustedBbPer100"] = 3.14
        original["rawBbPer100"] = 2.71
        original["handsWon"] = 20
        original["handsLost"] = 22
        original["currentStack"] = 1500.0
        original["bankroll"] = 5000.0
        original["buyInsRemaining"] = 3
        original["lastTableId"] = "table-789"
        original["lastHandId"] = "hand-012"
        original["lastAction"] = "raise"
        original["staleActionCount"] = 1
        original["apiErrorCount"] = 2
        original["lastHeartbeatAt"] = "2026-01-01T00:00:00Z"
        original["trackedRivals"] = ["rival-a", "rival-b"]
        original["sessionStats"] = {"biggestPot": 250.0, "longestStreak": 7}

        ps.save(original)
        loaded = ps.load()

        assert loaded == original

    def test_save_creates_parent_directories(self, tmp_path):
        nested = tmp_path / "a" / "b" / "c" / "state.json"
        ps = PokerState(state_path=nested)
        ps.save(ps._defaults())
        assert nested.exists()

    def test_save_is_atomic_no_partial_reads(self, ps, tmp_state_path):
        """After save, the file on disk must be valid JSON."""
        state = ps._defaults()
        state["matchId"] = "atomic-test"
        ps.save(state)

        raw = tmp_state_path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        assert parsed["matchId"] == "atomic-test"


# ---------------------------------------------------------------------------
# update (read-modify-write)
# ---------------------------------------------------------------------------

class TestUpdate:
    def test_update_merges_without_losing_existing(self, ps):
        ps.save({"matchId": "m1", "completedHands": 10})
        result = ps.update(completedHands=11, phase="flop")
        assert result["matchId"] == "m1"          # preserved
        assert result["completedHands"] == 11      # updated
        assert result["phase"] == "flop"           # added

    def test_update_returns_new_state(self, ps):
        result = ps.update(status="playing")
        assert result["status"] == "playing"
        # Also persisted
        assert ps.load()["status"] == "playing"


# ---------------------------------------------------------------------------
# reset_match
# ---------------------------------------------------------------------------

class TestResetMatch:
    def test_resets_hand_level_state_keeps_credentials(self, ps):
        state = ps._defaults()
        state["competitionId"] = "comp-keep"
        state["bankroll"] = 9999.0
        state["buyInsRemaining"] = 5
        state["trackedRivals"] = ["x", "y"]
        state["sessionStats"] = {"biggestPot": 100.0, "longestStreak": 3}
        state["matchId"] = "old-match"
        state["completedHands"] = 50
        state["currentStack"] = 2000.0
        ps.save(state)

        result = ps.reset_match()

        # Preserved
        assert result["competitionId"] == "comp-keep"
        assert result["bankroll"] == 9999.0
        assert result["buyInsRemaining"] == 5
        assert result["trackedRivals"] == ["x", "y"]
        assert result["sessionStats"]["biggestPot"] == 100.0

        # Reset to defaults
        assert result["matchId"] is None
        assert result["completedHands"] == 0
        assert result["currentStack"] == 0.0


# ---------------------------------------------------------------------------
# Corruption handling
# ---------------------------------------------------------------------------

class TestCorruption:
    def test_invalid_json_is_backed_up_and_defaults_returned(self, ps, tmp_state_path):
        tmp_state_path.write_text("{invalid json!!!", encoding="utf-8")
        state = ps.load()
        assert state == DEFAULT_STATE
        # Original should be moved aside
        assert not tmp_state_path.exists()
        # Backup should exist
        backups = list(tmp_state_path.parent.glob("*.corrupt-*.json"))
        assert len(backups) == 1

    def test_non_dict_json_is_backed_up(self, ps, tmp_state_path):
        tmp_state_path.write_text("[1, 2, 3]", encoding="utf-8")
        state = ps.load()
        assert state == DEFAULT_STATE
        backups = list(tmp_state_path.parent.glob("*.corrupt-*.json"))
        assert len(backups) == 1

    def test_unreadable_file_returns_defaults(self, ps, tmp_state_path):
        # Create a directory where the file should be — makes read fail
        tmp_state_path.mkdir()
        state = ps.load()
        assert state == DEFAULT_STATE

    def test_recovery_after_corruption_allows_new_saves(self, ps, tmp_state_path):
        tmp_state_path.write_text("NOT JSON", encoding="utf-8")
        state = ps.load()  # triggers backup + defaults
        ps.save(state)
        reloaded = ps.load()
        assert reloaded == DEFAULT_STATE


# ---------------------------------------------------------------------------
# Field type validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_unexpected_type_warns_but_does_not_crash(self, ps, tmp_state_path, caplog):
        state = ps._defaults()
        state["completedHands"] = "not-an-int"  # wrong type
        ps.save(state)

        with caplog.at_level("WARNING", logger="src.state"):
            loaded = ps.load()

        # Should still load (no crash), but log a warning
        assert loaded["completedHands"] == "not-an-int"
        assert any("completedHands" in r.message for r in caplog.records)

    def test_new_fields_from_disk_are_preserved(self, ps, tmp_state_path):
        """If the file has extra fields beyond our schema, keep them."""
        state = ps._defaults()
        state["customField"] = "hello"
        ps.save(state)
        loaded = ps.load()
        assert loaded["customField"] == "hello"


# ---------------------------------------------------------------------------
# File locking (basic smoke test)
# ---------------------------------------------------------------------------

class TestFileLocking:
    def test_update_uses_file_lock(self, ps):
        """update() should succeed — proves lock acquisition works."""
        result = ps.update(apiErrorCount=7)
        assert result["apiErrorCount"] == 7

    def test_concurrent_updates_no_data_loss(self, ps):
        """Rapid sequential updates should all apply."""
        for i in range(50):
            ps.update(completedHands=i)
        assert ps.load()["completedHands"] == 49


# ---------------------------------------------------------------------------
# Default state structure
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_defaults_are_deep_copied(self):
        d1 = PokerState._defaults()
        d2 = PokerState._defaults()
        d1["trackedRivals"].append("foo")
        assert d2["trackedRivals"] == []  # must not be shared

    def test_default_state_has_all_required_fields(self):
        required = [
            "competitionId", "matchId", "status", "phase",
            "completedHands", "targetHands",
            "adjustedBbPer100", "rawBbPer100",
            "handsWon", "handsLost",
            "currentStack", "bankroll", "buyInsRemaining",
            "lastTableId", "lastHandId", "lastAction",
            "staleActionCount", "apiErrorCount",
            "lastHeartbeatAt",
            "trackedRivals",
            "sessionStats",
        ]
        for field in required:
            assert field in DEFAULT_STATE, f"Missing field: {field}"

    def test_session_stats_subfields(self):
        assert "biggestPot" in DEFAULT_STATE["sessionStats"]
        assert "longestStreak" in DEFAULT_STATE["sessionStats"]
