"""Tests for src/panel_profiler.py — continuous panel profiling engine.

Covers:
- BotStats parsing from API responses
- Bot classification via stat thresholds
- Exploit strategy generation per bot type
- Panel diffing (new/removed bots, type changes, stat drifts)
- PanelProfiler: profile loading, saving, updating, exploit table generation
- Integration with decision engine via get_adjustment_for_bot
- Edge cases: empty panel, missing stats, unknown bot types
"""

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.panel_profiler import (
    BotProfile,
    BotStats,
    BotType,
    ExploitStrategy,
    PanelDiff,
    PanelProfiler,
    build_exploit_strategy,
    classify_bot,
    diff_profiles,
    parse_agent_stats,
    DEFAULT_PROFILE_PATH,
    MIN_HANDS_FOR_CLASSIFY,
    STAT_DRIFT_THRESHOLD,
    THRESHOLDS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def profile_file(tmp_path):
    """Provide a temporary profile JSON file path."""
    return str(tmp_path / ".arena-panel-profile.json")


@pytest.fixture
def mock_client():
    """Provide a mock ArenaClient."""
    client = MagicMock()
    client.agent_id = "our_agent_id"
    return client


@pytest.fixture
def profiler(mock_client, profile_file):
    """Provide a PanelProfiler with a mock client and temp profile file."""
    return PanelProfiler(
        arena_client=mock_client,
        competition_id="test_comp",
        profile_path=profile_file,
    )


# ---------------------------------------------------------------------------
# Helper: synthetic bot stats
# ---------------------------------------------------------------------------

def make_station_stats(agent_id="station_1", hands=500):
    """Create stats for a calling station (loose-passive)."""
    return BotStats(
        agent_id=agent_id,
        name="StationBot",
        vpip=55.0,
        pfr=10.0,
        af=0.6,
        fold_to_cbet=25.0,
        three_bet_freq=3.0,
        wtsd=40.0,
        hands_played=hands,
    )


def make_rock_stats(agent_id="rock_1", hands=500):
    """Create stats for a rock (tight-passive)."""
    return BotStats(
        agent_id=agent_id,
        name="RockBot",
        vpip=15.0,
        pfr=8.0,
        af=0.7,
        fold_to_cbet=60.0,
        three_bet_freq=2.0,
        wtsd=18.0,
        hands_played=hands,
    )


def make_maniac_stats(agent_id="maniac_1", hands=500):
    """Create stats for a maniac (very loose-aggressive)."""
    return BotStats(
        agent_id=agent_id,
        name="ManiacBot",
        vpip=60.0,
        pfr=35.0,
        af=4.5,
        fold_to_cbet=20.0,
        three_bet_freq=15.0,
        wtsd=30.0,
        hands_played=hands,
    )


def make_tag_stats(agent_id="tag_1", hands=500):
    """Create stats for a TAG (tight-aggressive)."""
    return BotStats(
        agent_id=agent_id,
        name="TAGBot",
        vpip=22.0,
        pfr=18.0,
        af=2.0,
        fold_to_cbet=40.0,
        three_bet_freq=8.0,
        wtsd=25.0,
        hands_played=hands,
    )


def make_lag_stats(agent_id="lag_1", hands=500):
    """Create stats for a LAG (loose-aggressive)."""
    return BotStats(
        agent_id=agent_id,
        name="LAGBot",
        vpip=35.0,
        pfr=25.0,
        af=2.5,
        fold_to_cbet=35.0,
        three_bet_freq=10.0,
        wtsd=28.0,
        hands_played=hands,
    )


# ---------------------------------------------------------------------------
# BotStats tests
# ---------------------------------------------------------------------------

class TestBotStats:
    def test_to_dict_and_back(self):
        stats = make_station_stats()
        d = stats.to_dict()
        restored = BotStats.from_dict(d)
        assert restored.agent_id == stats.agent_id
        assert restored.vpip == stats.vpip
        assert restored.af == stats.af

    def test_to_dict_excludes_raw_api_data(self):
        stats = BotStats(agent_id="test", raw_api_data={"big": "payload"})
        d = stats.to_dict()
        assert "raw_api_data" not in d

    def test_from_dict_ignores_unknown_fields(self):
        d = {"agent_id": "x", "vpip": 50.0, "bogus_field": True}
        stats = BotStats.from_dict(d)
        assert stats.agent_id == "x"
        assert stats.vpip == 50.0
        assert not hasattr(stats, "bogus_field") or getattr(stats, "bogus_field", None) is None


# ---------------------------------------------------------------------------
# parse_agent_stats tests
# ---------------------------------------------------------------------------

class TestParseAgentStats:
    def test_parse_camel_case_keys(self):
        api_data = {
            "name": "TestBot",
            "handsPlayed": 1000,
            "vpip": 45.0,
            "pfr": 12.0,
            "aggressionFactor": 0.8,
            "foldToCbet": 30.0,
            "threeBetFreq": 4.0,
            "wtsd": 35.0,
        }
        stats = parse_agent_stats(api_data, agent_id="bot1")
        assert stats.agent_id == "bot1"
        assert stats.name == "TestBot"
        assert stats.hands_played == 1000
        assert stats.vpip == 45.0
        assert stats.pfr == 12.0
        assert stats.af == 0.8
        assert stats.fold_to_cbet == 30.0
        assert stats.three_bet_freq == 4.0
        assert stats.wtsd == 35.0

    def test_parse_snake_case_keys(self):
        api_data = {
            "agent_name": "SnakeBot",
            "hands_played": 200,
            "vpip": 30.0,
            "pfr": 20.0,
            "aggression_factor": 1.5,
            "fold_to_cbet": 45.0,
            "three_bet_freq": 7.0,
            "wtsd": 22.0,
        }
        stats = parse_agent_stats(api_data, agent_id="bot2")
        assert stats.name == "SnakeBot"
        assert stats.hands_played == 200
        assert stats.af == 1.5

    def test_parse_empty_data(self):
        stats = parse_agent_stats({}, agent_id="empty")
        assert stats.agent_id == "empty"
        assert stats.vpip is None
        assert stats.hands_played == 0

    def test_parse_partial_data(self):
        stats = parse_agent_stats({"vpip": 40.0}, agent_id="partial")
        assert stats.vpip == 40.0
        assert stats.pfr is None

    def test_raw_api_data_preserved(self):
        api_data = {"vpip": 45.0, "extra_key": "extra_value"}
        stats = parse_agent_stats(api_data, agent_id="raw")
        assert stats.raw_api_data == api_data


# ---------------------------------------------------------------------------
# classify_bot tests
# ---------------------------------------------------------------------------

class TestClassifyBot:
    def test_station(self):
        stats = make_station_stats()
        assert classify_bot(stats) == BotType.STATION

    def test_rock(self):
        stats = make_rock_stats()
        assert classify_bot(stats) == BotType.ROCK

    def test_maniac(self):
        stats = make_maniac_stats()
        assert classify_bot(stats) == BotType.MANIAC

    def test_tag(self):
        stats = make_tag_stats()
        assert classify_bot(stats) == BotType.TAG

    def test_lag(self):
        stats = make_lag_stats()
        assert classify_bot(stats) == BotType.LAG

    def test_unknown_insufficient_hands(self):
        stats = make_station_stats(hands=5)
        assert classify_bot(stats) == BotType.UNKNOWN

    def test_unknown_missing_vpip(self):
        stats = BotStats(agent_id="x", pfr=20.0, af=2.0, hands_played=500)
        assert classify_bot(stats) == BotType.UNKNOWN

    def test_unknown_missing_af(self):
        stats = BotStats(agent_id="x", vpip=45.0, pfr=20.0, hands_played=500)
        assert classify_bot(stats) == BotType.UNKNOWN

    def test_unknown_all_missing(self):
        stats = BotStats(agent_id="x", hands_played=500)
        assert classify_bot(stats) == BotType.UNKNOWN

    def test_borderline_loose_passive_is_station(self):
        """VPIP > 35 but AF < 1.5 (not quite meeting strict STATION criteria)."""
        stats = BotStats(agent_id="x", vpip=40.0, pfr=15.0, af=1.2, hands_played=200)
        result = classify_bot(stats)
        assert result == BotType.STATION

    def test_borderline_tight_passive_is_rock(self):
        """VPIP < 20 and AF < 1.0 — strictly passive."""
        stats = BotStats(agent_id="x", vpip=18.0, pfr=10.0, af=0.8, hands_played=200)
        result = classify_bot(stats)
        assert result == BotType.ROCK

    def test_borderline_tight_somewhat_aggressive_is_tag(self):
        """VPIP < 25 but AF >= 1.0 — tight with some aggression is TAG."""
        stats = BotStats(agent_id="x", vpip=22.0, pfr=15.0, af=1.2, hands_played=200)
        result = classify_bot(stats)
        assert result == BotType.TAG

    def test_at_minimum_hand_threshold(self):
        stats = make_station_stats(hands=MIN_HANDS_FOR_CLASSIFY)
        assert classify_bot(stats) == BotType.STATION

    def test_just_below_minimum_hand_threshold(self):
        stats = make_station_stats(hands=MIN_HANDS_FOR_CLASSIFY - 1)
        assert classify_bot(stats) == BotType.UNKNOWN


# ---------------------------------------------------------------------------
# build_exploit_strategy tests
# ---------------------------------------------------------------------------

class TestBuildExploitStrategy:
    def test_station_exploit(self):
        stats = make_station_stats()
        exploit = build_exploit_strategy(BotType.STATION, stats)
        assert exploit.value_sizing == "OVERBET"
        assert exploit.bluff_freq == "REDUCED"
        assert exploit.jam_width == "WIDER"
        assert exploit.trap is False

    def test_rock_exploit(self):
        stats = make_rock_stats()
        exploit = build_exploit_strategy(BotType.ROCK, stats)
        assert exploit.bluff_freq == "INCREASED"
        assert exploit.value_sizing == "SMALL"
        assert exploit.jam_width == "TIGHTER"

    def test_maniac_exploit(self):
        stats = make_maniac_stats()
        exploit = build_exploit_strategy(BotType.MANIAC, stats)
        assert exploit.bluff_freq == "REDUCED"
        assert exploit.trap is True
        assert exploit.calling_range == "WIDER"
        assert exploit.value_sizing == "OVERBET"

    def test_tag_exploit_is_standard(self):
        stats = make_tag_stats()
        exploit = build_exploit_strategy(BotType.TAG, stats)
        assert exploit.value_sizing == "STANDARD"
        assert exploit.bluff_freq == "STANDARD"
        assert exploit.jam_width == "STANDARD"
        assert exploit.trap is False

    def test_lag_exploit(self):
        stats = make_lag_stats()
        exploit = build_exploit_strategy(BotType.LAG, stats)
        assert exploit.bluff_freq == "REDUCED"
        assert exploit.trap is True

    def test_unknown_exploit_is_standard(self):
        stats = BotStats(agent_id="x")
        exploit = build_exploit_strategy(BotType.UNKNOWN, stats)
        assert exploit.value_sizing == "STANDARD"
        assert exploit.bluff_freq == "STANDARD"
        assert exploit.trap is False


# ---------------------------------------------------------------------------
# ExploitStrategy serialization tests
# ---------------------------------------------------------------------------

class TestExploitStrategy:
    def test_to_dict_and_back(self):
        exploit = ExploitStrategy(
            value_sizing="OVERBET",
            bluff_freq="REDUCED",
            jam_width="WIDER",
            trap=True,
            notes="test notes",
        )
        d = exploit.to_dict()
        restored = ExploitStrategy.from_dict(d)
        assert restored.value_sizing == "OVERBET"
        assert restored.bluff_freq == "REDUCED"
        assert restored.trap is True
        assert restored.notes == "test notes"


# ---------------------------------------------------------------------------
# BotProfile tests
# ---------------------------------------------------------------------------

class TestBotProfile:
    def test_to_dict_and_back(self):
        stats = make_station_stats()
        profile = BotProfile(
            agent_id="station_1",
            name="StationBot",
            bot_type=BotType.STATION,
            stats=stats,
            exploit=build_exploit_strategy(BotType.STATION, stats),
            profiled_at=1234567890.0,
        )
        d = profile.to_dict()
        restored = BotProfile.from_dict(d)
        assert restored.agent_id == "station_1"
        assert restored.bot_type == BotType.STATION
        assert restored.stats.vpip == 55.0
        assert restored.exploit.value_sizing == "OVERBET"
        assert restored.profiled_at == 1234567890.0

    def test_from_dict_invalid_bot_type_falls_back(self):
        d = {
            "agent_id": "x",
            "bot_type": "INVALID_TYPE",
            "stats": {},
            "exploit": {},
        }
        profile = BotProfile.from_dict(d)
        assert profile.bot_type == BotType.UNKNOWN


# ---------------------------------------------------------------------------
# PanelDiff tests
# ---------------------------------------------------------------------------

class TestPanelDiff:
    def test_empty_diff_summary(self):
        diff = PanelDiff()
        assert diff.summary() == "no changes"

    def test_diff_summary_new_bots(self):
        diff = PanelDiff(new_bots=["bot1", "bot2"])
        assert "bot1" in diff.summary()
        assert "bot2" in diff.summary()

    def test_diff_summary_type_change(self):
        diff = PanelDiff(type_changes={"bot1": (BotType.ROCK, BotType.TAG)})
        summary = diff.summary()
        assert "ROCK" in summary
        assert "TAG" in summary


# ---------------------------------------------------------------------------
# diff_profiles tests
# ---------------------------------------------------------------------------

class TestDiffProfiles:
    def test_no_change(self):
        stats = make_station_stats()
        profile = BotProfile(agent_id="s1", bot_type=BotType.STATION, stats=stats)
        old = {"s1": profile}
        new = {"s1": BotProfile(agent_id="s1", bot_type=BotType.STATION, stats=make_station_stats())}
        diff = diff_profiles(old, new)
        assert not diff.panel_changed

    def test_new_bot_added(self):
        old = {}
        new = {
            "bot1": BotProfile(agent_id="bot1", bot_type=BotType.STATION, stats=make_station_stats("bot1")),
        }
        diff = diff_profiles(old, new)
        assert "bot1" in diff.new_bots
        assert diff.panel_changed

    def test_bot_removed(self):
        old = {
            "bot1": BotProfile(agent_id="bot1", bot_type=BotType.STATION, stats=make_station_stats("bot1")),
        }
        new = {}
        diff = diff_profiles(old, new)
        assert "bot1" in diff.removed_bots
        assert diff.panel_changed

    def test_type_change(self):
        old = {
            "bot1": BotProfile(agent_id="bot1", bot_type=BotType.ROCK, stats=make_rock_stats("bot1")),
        }
        # Same bot, but now playing as a station
        new = {
            "bot1": BotProfile(agent_id="bot1", bot_type=BotType.STATION, stats=make_station_stats("bot1")),
        }
        diff = diff_profiles(old, new)
        assert "bot1" in diff.type_changes
        assert diff.type_changes["bot1"] == (BotType.ROCK, BotType.STATION)

    def test_stat_drift_detected(self):
        """VPIP changes by more than STAT_DRIFT_THRESHOLD."""
        old_stats = BotStats(agent_id="bot1", vpip=30.0, af=2.0, hands_played=500)
        new_stats = BotStats(agent_id="bot1", vpip=50.0, af=2.0, hands_played=600)
        old = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=old_stats)}
        new = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=new_stats)}
        diff = diff_profiles(old, new)
        assert "bot1" in diff.stat_drifts
        assert "vpip" in diff.stat_drifts["bot1"]

    def test_small_stat_change_not_drift(self):
        """VPIP changes by less than STAT_DRIFT_THRESHOLD — not flagged."""
        old_stats = BotStats(agent_id="bot1", vpip=30.0, af=2.0, hands_played=500)
        new_stats = BotStats(agent_id="bot1", vpip=33.0, af=2.0, hands_played=600)
        old = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=old_stats)}
        new = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=new_stats)}
        diff = diff_profiles(old, new)
        assert "bot1" not in diff.stat_drifts

    def test_af_drift_threshold(self):
        """AF uses a different threshold (0.5 instead of 5.0)."""
        old_stats = BotStats(agent_id="bot1", vpip=30.0, af=2.0, hands_played=500)
        new_stats = BotStats(agent_id="bot1", vpip=30.0, af=3.0, hands_played=600)
        old = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=old_stats)}
        new = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=new_stats)}
        diff = diff_profiles(old, new)
        # AF changed by 1.0, threshold is 0.5 -> should be flagged
        assert "bot1" in diff.stat_drifts
        assert "af" in diff.stat_drifts["bot1"]

    def test_missing_stat_no_drift(self):
        """If old or new stat is None, no drift comparison."""
        old_stats = BotStats(agent_id="bot1", vpip=30.0, af=None, hands_played=500)
        new_stats = BotStats(agent_id="bot1", vpip=50.0, af=2.0, hands_played=600)
        old = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=old_stats)}
        new = {"bot1": BotProfile(agent_id="bot1", bot_type=BotType.TAG, stats=new_stats)}
        diff = diff_profiles(old, new)
        # vpip should still be detected
        assert "vpip" in diff.stat_drifts.get("bot1", {})
        # af should not be (old was None)
        assert "af" not in diff.stat_drifts.get("bot1", {})


# ---------------------------------------------------------------------------
# PanelProfiler tests
# ---------------------------------------------------------------------------

class TestPanelProfiler:
    def test_init_no_previous_profile(self, profiler, profile_file):
        """Fresh profiler with no existing profile file."""
        assert len(profiler.get_all_profiles()) == 0

    def test_save_and_load_roundtrip(self, profiler, profile_file):
        """Profiles survive a save/load cycle."""
        stats = make_station_stats()
        profile = BotProfile(
            agent_id="s1",
            name="StationBot",
            bot_type=BotType.STATION,
            stats=stats,
            exploit=build_exploit_strategy(BotType.STATION, stats),
            profiled_at=time.time(),
        )
        profiler.set_bot_profile(profile)
        profiler._save()

        # Create a new profiler instance pointing to the same file
        profiler2 = PanelProfiler(
            arena_client=profiler._client,
            competition_id="test_comp",
            profile_path=profile_file,
        )
        loaded = profiler2.get_bot_profile("s1")
        assert loaded is not None
        assert loaded.bot_type == BotType.STATION
        assert loaded.stats.vpip == 55.0
        assert loaded.exploit.value_sizing == "OVERBET"

    def test_update_panel_profile(self, profiler, mock_client):
        """update_panel_profile pulls stats and builds exploit table."""
        mock_client.agent_stats.return_value = {
            "name": "StationBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "pfr": 10.0,
            "aggressionFactor": 0.6,
            "foldToCbet": 25.0,
            "threeBetFreq": 3.0,
            "wtsd": 40.0,
        }

        diff = profiler.update_panel_profile(agent_ids=["station_1"])
        assert "station_1" in diff.new_bots
        assert diff.panel_changed

        table = profiler.get_exploit_table()
        assert "station_1" in table
        assert table["station_1"]["type"] == "STATION"
        assert table["station_1"]["exploit"]["value_sizing"] == "OVERBET"

    def test_update_detects_type_change(self, profiler, mock_client):
        """Second update detects a type change."""
        # First profile: ROCK
        mock_client.agent_stats.return_value = {
            "name": "ShiftyBot",
            "handsPlayed": 500,
            "vpip": 15.0,
            "pfr": 8.0,
            "aggressionFactor": 0.7,
        }
        profiler.update_panel_profile(agent_ids=["shifty"])

        # Second profile: now a STATION (VPIP jumped)
        mock_client.agent_stats.return_value = {
            "name": "ShiftyBot",
            "handsPlayed": 1000,
            "vpip": 55.0,
            "pfr": 10.0,
            "aggressionFactor": 0.6,
        }
        diff = profiler.update_panel_profile(agent_ids=["shifty"])
        assert "shifty" in diff.type_changes
        assert diff.type_changes["shifty"] == (BotType.ROCK, BotType.STATION)

    def test_update_no_change(self, profiler, mock_client):
        """Two identical updates — second has no changes."""
        mock_client.agent_stats.return_value = {
            "name": "StableBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "pfr": 10.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["stable"])
        diff = profiler.update_panel_profile(agent_ids=["stable"])
        assert not diff.panel_changed

    def test_update_empty_agent_ids(self, profiler):
        """Empty agent_ids list — no profiling done."""
        diff = profiler.update_panel_profile(agent_ids=[])
        assert not diff.panel_changed

    def test_update_api_failure_continues(self, profiler, mock_client):
        """If agent_stats fails for one bot, others are still profiled."""
        call_count = 0

        def side_effect(comp_id, agent_id):
            nonlocal call_count
            call_count += 1
            if agent_id == "bad_bot":
                raise Exception("API error")
            return {
                "name": "GoodBot",
                "handsPlayed": 500,
                "vpip": 55.0,
                "pfr": 10.0,
                "aggressionFactor": 0.6,
            }

        mock_client.agent_stats.side_effect = side_effect
        diff = profiler.update_panel_profile(agent_ids=["bad_bot", "good_bot"])
        # good_bot should still be profiled
        assert profiler.get_bot_profile("good_bot") is not None
        # bad_bot should not be
        assert profiler.get_bot_profile("bad_bot") is None

    def test_get_bot_type(self, profiler, mock_client):
        """get_bot_type returns correct type or UNKNOWN."""
        mock_client.agent_stats.return_value = {
            "name": "StationBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["s1"])
        assert profiler.get_bot_type("s1") == BotType.STATION
        assert profiler.get_bot_type("nonexistent") == BotType.UNKNOWN

    def test_get_exploit_strategy(self, profiler, mock_client):
        """get_exploit_strategy returns correct strategy."""
        mock_client.agent_stats.return_value = {
            "name": "StationBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["s1"])
        exploit = profiler.get_exploit_strategy("s1")
        assert exploit.value_sizing == "OVERBET"
        # Unknown bot returns default
        default = profiler.get_exploit_strategy("nonexistent")
        assert default.value_sizing == "STANDARD"

    def test_get_panel_composition(self, profiler, mock_client):
        """Panel composition counts bot types correctly."""
        responses = {
            "s1": {"name": "S1", "handsPlayed": 500, "vpip": 55.0, "aggressionFactor": 0.6},
            "r1": {"name": "R1", "handsPlayed": 500, "vpip": 15.0, "aggressionFactor": 0.7},
            "s2": {"name": "S2", "handsPlayed": 500, "vpip": 50.0, "aggressionFactor": 0.5},
        }
        mock_client.agent_stats.side_effect = lambda c, a: responses[a]
        profiler.update_panel_profile(agent_ids=["s1", "r1", "s2"])
        comp = profiler.get_panel_composition()
        assert comp.get("STATION", 0) == 2
        assert comp.get("ROCK", 0) == 1

    def test_remove_bot(self, profiler, mock_client):
        """Removing a bot from the profile."""
        mock_client.agent_stats.return_value = {
            "name": "Bot1",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["bot1"])
        assert profiler.get_bot_profile("bot1") is not None
        profiler.remove_bot("bot1")
        assert profiler.get_bot_profile("bot1") is None

    def test_clear(self, profiler, mock_client):
        """Clearing all profiles."""
        mock_client.agent_stats.return_value = {
            "name": "Bot1",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["bot1"])
        profiler.clear()
        assert len(profiler.get_all_profiles()) == 0

    def test_on_panel_change_callback(self, mock_client, profile_file):
        """on_panel_change callback is invoked when panel changes."""
        callback = MagicMock()
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=profile_file,
            on_panel_change=callback,
        )
        mock_client.agent_stats.return_value = {
            "name": "NewBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["new_bot"])
        assert callback.called
        diff_arg = callback.call_args[0][0]
        assert isinstance(diff_arg, PanelDiff)
        assert diff_arg.panel_changed

    def test_on_panel_change_not_called_when_no_change(self, mock_client, profile_file):
        """Callback not invoked when no change detected."""
        callback = MagicMock()
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=profile_file,
            on_panel_change=callback,
        )
        mock_client.agent_stats.return_value = {
            "name": "Bot1",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["bot1"])
        callback.reset_mock()
        # Same data again
        profiler.update_panel_profile(agent_ids=["bot1"])
        assert not callback.called


# ---------------------------------------------------------------------------
# get_adjustment_for_bot tests (decision engine integration)
# ---------------------------------------------------------------------------

class TestGetAdjustmentForBot:
    def test_station_adjustment(self, profiler, mock_client):
        mock_client.agent_stats.return_value = {
            "name": "StationBot",
            "handsPlayed": 500,
            "vpip": 55.0,
            "aggressionFactor": 0.6,
        }
        profiler.update_panel_profile(agent_ids=["s1"])
        adj = profiler.get_adjustment_for_bot("s1")
        assert adj["bluff_frequency_mult"] < 1.0  # reduced bluffing
        assert adj["value_bet_width_mult"] > 1.0   # wider value bets
        assert adj["never_bluff"] is False          # stations: reduce, don't disable, bluffs
        assert adj["trap_with_strong_hands"] is False

    def test_rock_adjustment(self, profiler, mock_client):
        mock_client.agent_stats.return_value = {
            "name": "RockBot",
            "handsPlayed": 500,
            "vpip": 15.0,
            "aggressionFactor": 0.7,
        }
        profiler.update_panel_profile(agent_ids=["r1"])
        adj = profiler.get_adjustment_for_bot("r1")
        assert adj["bluff_frequency_mult"] > 1.0   # bluff more vs rocks
        assert adj["value_bet_width_mult"] < 1.0    # smaller value bets
        assert adj["never_bluff"] is False

    def test_maniac_adjustment(self, profiler, mock_client):
        mock_client.agent_stats.return_value = {
            "name": "ManiacBot",
            "handsPlayed": 500,
            "vpip": 60.0,
            "aggressionFactor": 4.5,
        }
        profiler.update_panel_profile(agent_ids=["m1"])
        adj = profiler.get_adjustment_for_bot("m1")
        assert adj["trap_with_strong_hands"] is True
        assert adj["calling_range_mult"] > 1.0

    def test_tag_adjustment_near_gto(self, profiler, mock_client):
        mock_client.agent_stats.return_value = {
            "name": "TAGBot",
            "handsPlayed": 500,
            "vpip": 22.0,
            "aggressionFactor": 2.0,
        }
        profiler.update_panel_profile(agent_ids=["t1"])
        adj = profiler.get_adjustment_for_bot("t1")
        assert adj["bluff_frequency_mult"] == 1.0
        assert adj["value_bet_width_mult"] == 1.0
        assert adj["play_gto"] is True

    def test_unknown_bot_returns_defaults(self, profiler):
        adj = profiler.get_adjustment_for_bot("nonexistent")
        assert adj["bluff_frequency_mult"] == 1.0
        assert adj["play_gto"] is True


# ---------------------------------------------------------------------------
# Discover panel bots tests
# ---------------------------------------------------------------------------

class TestDiscoverPanelBots:
    def test_discover_from_leaderboard(self, profiler, mock_client):
        mock_client.get_leaderboard.return_value = {
            "entries": [
                {"agentId": "bot1"},
                {"agentId": "bot2"},
                {"agentId": "our_agent_id"},  # should be excluded
            ]
        }
        ids = profiler._discover_panel_bots()
        assert "bot1" in ids
        assert "bot2" in ids
        assert "our_agent_id" not in ids

    def test_discover_fallback_to_previous(self, profiler, mock_client):
        """If leaderboard fails, fall back to previously profiled IDs."""
        mock_client.get_leaderboard.side_effect = Exception("API down")
        profiler.set_bot_profile(BotProfile(agent_id="cached_bot", bot_type=BotType.STATION))
        ids = profiler._discover_panel_bots()
        assert "cached_bot" in ids

    def test_discover_no_data(self, profiler, mock_client):
        """No leaderboard data and no previous profiles -> empty list."""
        mock_client.get_leaderboard.return_value = {}
        ids = profiler._discover_panel_bots()
        assert ids == []


# ---------------------------------------------------------------------------
# Persistence edge cases
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_load_corrupt_file(self, mock_client, tmp_path):
        """Corrupt JSON file is handled gracefully."""
        path = tmp_path / ".arena-panel-profile.json"
        path.write_text("{invalid json")
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=str(path),
        )
        assert len(profiler.get_all_profiles()) == 0

    def test_load_non_dict_file(self, mock_client, tmp_path):
        """JSON file that isn't a dict is handled gracefully."""
        path = tmp_path / ".arena-panel-profile.json"
        path.write_text("[1, 2, 3]")
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=str(path),
        )
        assert len(profiler.get_all_profiles()) == 0

    def test_load_with_bots_wrapper(self, mock_client, tmp_path):
        """JSON with {"bots": {...}} wrapper is parsed correctly."""
        path = tmp_path / ".arena-panel-profile.json"
        data = {
            "version": 1,
            "bots": {
                "s1": {
                    "agent_id": "s1",
                    "name": "StationBot",
                    "bot_type": "STATION",
                    "stats": {"agent_id": "s1", "vpip": 55.0, "af": 0.6, "hands_played": 500},
                    "exploit": {"value_sizing": "OVERBET", "bluff_freq": "REDUCED"},
                    "profiled_at": 1234567890.0,
                }
            }
        }
        path.write_text(json.dumps(data))
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=str(path),
        )
        assert profiler.get_bot_type("s1") == BotType.STATION

    def test_load_flat_dict(self, mock_client, tmp_path):
        """JSON with flat dict (no bots wrapper) is parsed correctly."""
        path = tmp_path / ".arena-panel-profile.json"
        data = {
            "s1": {
                "agent_id": "s1",
                "bot_type": "ROCK",
                "stats": {"agent_id": "s1", "vpip": 15.0, "af": 0.7, "hands_played": 500},
                "exploit": {},
            }
        }
        path.write_text(json.dumps(data))
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=str(path),
        )
        assert profiler.get_bot_type("s1") == BotType.ROCK

    def test_save_creates_parent_dirs(self, mock_client, tmp_path):
        """Save creates parent directories if they don't exist."""
        deep_path = tmp_path / "sub" / "dir" / "profile.json"
        profiler = PanelProfiler(
            arena_client=mock_client,
            competition_id="test_comp",
            profile_path=str(deep_path),
        )
        profiler.set_bot_profile(BotProfile(agent_id="x", bot_type=BotType.UNKNOWN))
        profiler._save()
        assert deep_path.exists()
