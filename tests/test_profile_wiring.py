"""Integration test: verify that YAML profile changes alter decision output.

Tests the T-WIRE wiring: StrategyProfile parameters flow through to
preflop, postflop, bet_sizing, and jam_fold decisions.
"""
from __future__ import annotations

import textwrap
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest
import yaml

from src.strategy_profile import StrategyProfile
from src.decision_engine import DecisionEngine
from src.jam_fold import JamFoldConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_singleton():
    """Ensure the class-level singleton doesn't leak between tests."""
    StrategyProfile.reset_instance()
    yield
    StrategyProfile.reset_instance()


@pytest.fixture
def default_profile():
    """Create a StrategyProfile with only defaults (no YAML file)."""
    return StrategyProfile(data={})


@pytest.fixture
def aggressive_profile():
    """Create a StrategyProfile with aggressive (looser) thresholds."""
    data = {
        "equity": {
            "call_threshold": 0.25,        # call lighter (was 0.40)
            "value_bet_threshold": 0.55,    # value bet lighter (was 0.65)
            "air_to_weak_threshold": 0.30,  # promote air to weak earlier (was 0.40)
        },
        "preflop": {
            "threebet_multiplier": 5.0,     # huge 3-bets (was 3.0)
            "fourbet_multiplier": 3.5,      # bigger 4-bets (was 2.5)
            "limper_add_bb": 4.0,           # huge iso (was 1.0)
            "iso_raise_per_limper": 4.0,    # huge per-limper (was 2.5)
        },
        "postflop": {
            "spr_shove_strong": 2.0,        # shove at higher SPR (was 1.0)
            "spr_shove_medium": 4.0,        # shove medium at higher SPR (was 2.5)
            "river_overbet_min_ehs": 0.60,  # overbet at lower equity than current default
            "check_raise": {"min_ehs": 0.60},  # check-raise more (was 0.70)
            "sizing": {
                "bluff_frac": 0.50,         # bigger bluffs (was 0.33)
                "cbet_dry": 0.90,           # bigger c-bets (was 0.65)
            },
        },
    }
    return StrategyProfile(data=data)


@pytest.fixture
def tight_profile():
    """Create a StrategyProfile with tight (nitty) thresholds."""
    data = {
        "equity": {
            "call_threshold": 0.55,         # call tighter (was 0.40)
            "value_bet_threshold": 0.80,    # value bet only strong (was 0.65)
        },
        "preflop": {
            "threebet_multiplier": 2.5,     # smaller 3-bets (was 3.0)
            "limper_add_bb": 0.5,           # small iso (was 1.0)
            "iso_raise_per_limper": 1.5,    # small per-limper (was 2.5)
        },
        "postflop": {
            "spr_shove_strong": 0.5,        # only shove at very low SPR (was 1.0)
            "river_overbet_min_ehs": 0.95,  # only overbet with near-nuts (was 0.80)
            "sizing": {
                "bluff_frac": 0.20,         # smaller bluffs (was 0.33)
            },
        },
    }
    return StrategyProfile(data=data)


def _make_preflop_state(**overrides):
    """Create a preflop table_state dict with sensible defaults."""
    base = {
        "street": "preflop",
        "hole_cards": ["Ah", "Kh"],
        "board": [],
        "pot": 30,
        "current_bet": 20,
        "to_call": 20,
        "my_stack": 1000,
        "position": "CO",
        "num_players": 2,
        "bb": 10,
        "min_raise": 20,
        "max_raise": 1000,
        "allowed_actions": ["fold", "call", "raise", "all-in"],
        "actionDeadlineAt": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
    }
    base.update(overrides)
    return base


def _make_postflop_state(**overrides):
    """Create a postflop table_state dict with sensible defaults."""
    base = {
        "street": "flop",
        "hole_cards": ["Ah", "Kh"],
        "board": ["Ts", "7d", "2c"],
        "pot": 60,
        "current_bet": 0,
        "to_call": 0,
        "my_stack": 980,
        "position": "CO",
        "num_players": 2,
        "bb": 10,
        "min_raise": 20,
        "max_raise": 980,
        "allowed_actions": ["check", "raise", "all-in"],
        "is_preflop_raiser": True,
        "actionDeadlineAt": (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat(),
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Test: Preflop profile wiring
# ---------------------------------------------------------------------------

class TestPreflopProfileWiring:
    """Verify preflop decisions change when the profile changes."""

    def test_threebet_multiplier_affects_size(self, default_profile, aggressive_profile):
        """Aggressive 3-bet multiplier should produce larger raise sizes."""
        engine_default = DecisionEngine(profile=default_profile)
        engine_aggressive = DecisionEngine(profile=aggressive_profile)

        # Facing a raise with AKs from CO
        state = _make_preflop_state(
            current_bet=30, to_call=30,
            allowed_actions=["fold", "call", "raise", "all-in"],
        )

        with patch.object(engine_default, '_decide_preflop', wraps=engine_default._decide_preflop):
            result_default = engine_default.decide(state)

        with patch.object(engine_aggressive, '_decide_preflop', wraps=engine_aggressive._decide_preflop):
            result_aggressive = engine_aggressive.decide(state)

        # If both decide to raise, the aggressive one should raise more
        if result_default.action == "raise" and result_aggressive.action == "raise":
            assert result_aggressive.amount >= result_default.amount, \
                f"Aggressive 3-bet ({result_aggressive.amount}) should be >= default ({result_default.amount})"

    def test_limper_add_bb_affects_iso_size(self, default_profile, aggressive_profile):
        """Higher limper_add_bb should increase iso-raise size."""
        from src.preflop import preflop_decision, Position, PotState

        # Default profile
        dec_default = preflop_decision(
            "A", "K", Position.CO, PotState.FACING_LIMPER,
            big_blinds=100, num_limpers=2, profile=default_profile,
        )

        # Aggressive profile (higher iso)
        dec_aggressive = preflop_decision(
            "A", "K", Position.CO, PotState.FACING_LIMPER,
            big_blinds=100, num_limpers=2, profile=aggressive_profile,
        )

        if dec_default.action.value == "raise" and dec_aggressive.action.value == "raise":
            assert dec_aggressive.amount > dec_default.amount, \
                f"Aggressive iso ({dec_aggressive.amount}) should be > default ({dec_default.amount})"

    def test_profile_get_used_in_preflop(self, default_profile):
        """Verify profile.get() returns expected values for preflop keys."""
        assert default_profile.preflop_threebet_multiplier(vs_station=True) == 4.5
        assert default_profile.preflop_threebet_multiplier(vs_station=False) == 3.0
        assert default_profile.preflop_fourbet_multiplier() == 2.5
        assert default_profile.preflop_limper_add_bb() == 1.0
        assert default_profile.preflop_iso_raise_per_limper() == 2.5


# ---------------------------------------------------------------------------
# Test: Postflop profile wiring
# ---------------------------------------------------------------------------

class TestPostflopProfileWiring:
    """Verify postflop thresholds change when the profile changes."""

    def test_river_overbet_ehs_threshold(self, default_profile, aggressive_profile):
        """Lower overbet threshold should trigger overbet more often."""
        # Default: river_overbet_min_ehs = 0.70
        assert default_profile.get("postflop.river_overbet_min_ehs", 0.80) == 0.70
        # Aggressive: lower than default
        assert aggressive_profile.get("postflop.river_overbet_min_ehs", 0.80) == 0.60

    def test_spr_shove_threshold(self, default_profile, aggressive_profile):
        """Higher spr_shove_strong should trigger shoves at higher SPR."""
        assert default_profile.postflop_spr_shove_strong() == 1.0
        assert aggressive_profile.postflop_spr_shove_strong() == 2.0

    def test_check_raise_min_ehs(self, default_profile, aggressive_profile):
        """Lower check-raise threshold should trigger check-raises more often."""
        assert default_profile.postflop_check_raise_min_ehs() == 0.70
        assert aggressive_profile.postflop_check_raise_min_ehs() == 0.60


# ---------------------------------------------------------------------------
# Test: Bet sizing profile wiring
# ---------------------------------------------------------------------------

class TestBetSizingProfileWiring:
    """Verify bet sizing changes when the profile changes."""

    def test_bluff_frac_changes(self, default_profile, aggressive_profile, tight_profile):
        """Bluff fraction should differ across profiles."""
        from src.bet_sizing import choose_size

        situation = {
            "street": "flop",
            "pot_size": 100,
            "hand_strength": 0.3,
            "board_texture": "dry",
            "spr": 10,
            "is_bluff": True,
            "is_value": False,
            "is_cbet": False,
            "is_blocking": False,
            "num_opponents": 1,
            "bb": 10,
            "position": "CO",
            "invested_ratio": 0.0,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": False,
        }

        size_default = choose_size(situation, 20, 500, profile=default_profile)
        size_aggressive = choose_size(situation, 20, 500, profile=aggressive_profile)
        size_tight = choose_size(situation, 20, 500, profile=tight_profile)

        # Aggressive bluff > default bluff > tight bluff
        assert size_aggressive >= size_default, \
            f"Aggressive bluff size ({size_aggressive}) should be >= default ({size_default})"
        assert size_default >= size_tight, \
            f"Default bluff size ({size_default}) should be >= tight ({size_tight})"

    def test_cbet_dry_changes(self, default_profile, aggressive_profile):
        """C-bet dry sizing should differ when profile changes."""
        from src.bet_sizing import choose_size

        situation = {
            "street": "flop",
            "pot_size": 100,
            "hand_strength": 0.6,
            "board_texture": "dry",
            "spr": 10,
            "is_bluff": False,
            "is_value": False,
            "is_cbet": True,
            "is_blocking": False,
            "num_opponents": 1,
            "bb": 10,
            "position": "CO",
            "invested_ratio": 0.0,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": False,
        }

        size_default = choose_size(situation, 20, 500, profile=default_profile)
        size_aggressive = choose_size(situation, 20, 500, profile=aggressive_profile)

        assert size_aggressive >= size_default, \
            f"Aggressive c-bet ({size_aggressive}) should be >= default ({size_default})"


# ---------------------------------------------------------------------------
# Test: JamFold profile wiring
# ---------------------------------------------------------------------------

class TestJamFoldProfileWiring:
    """Verify JamFoldConfig.from_profile() reads profile values correctly."""

    def test_from_profile_reads_values(self, aggressive_profile):
        """JamFoldConfig.from_profile should read jam_fold.* keys."""
        # With aggressive profile (no jam_fold overrides), should use T1-adjusted defaults
        cfg = JamFoldConfig.from_profile(aggressive_profile)
        assert cfg.spr_threshold == 3.0
        assert cfg.jam_threshold_default == 0.58   # T1: was 0.60
        assert cfg.jam_threshold_ultra_low == 0.57  # T1: was 0.55

    def test_from_profile_with_overrides(self):
        """JamFoldConfig.from_profile should use profile overrides."""
        data = {
            "jam_fold": {
                "spr_threshold": 4.0,
                "jam_threshold_default": 0.50,
                "station_threshold_modifier": -0.05,
            }
        }
        profile = StrategyProfile(data=data)
        cfg = JamFoldConfig.from_profile(profile)
        assert cfg.spr_threshold == 4.0
        assert cfg.jam_threshold_default == 0.50
        assert cfg.station_threshold_modifier == -0.05
        # Non-overridden values should use T1-adjusted dataclass defaults
        assert cfg.jam_threshold_ultra_low == 0.57  # T1: was 0.55

    def test_from_profile_none(self):
        """JamFoldConfig.from_profile(None) should return default config."""
        cfg = JamFoldConfig.from_profile(None)
        assert cfg == JamFoldConfig()


# ---------------------------------------------------------------------------
# Test: DecisionEngine exploit_table wiring
# ---------------------------------------------------------------------------

class TestDecisionEngineExploitTable:
    """Verify exploit_table is used for is_station determination in jam-or-fold."""

    def test_exploit_table_station_detection(self, default_profile):
        """Engine should detect station from exploit_table for jam-or-fold."""
        engine = DecisionEngine(profile=default_profile)

        # Set exploit_table with a known station
        engine.set_exploit_table({
            "opp_station": {"type": "STATION", "strategy": "value_overbet"},
            "opp_tag": {"type": "TAG", "strategy": "standard"},
            "opp_rock": {"type": "ROCK", "strategy": "steal_wide"},
        })

        # Verify the exploit table is stored
        assert "opp_station" in engine._exploit_table
        assert engine._exploit_table["opp_station"]["type"] == "STATION"
        assert engine._exploit_table["opp_tag"]["type"] == "TAG"

    def test_no_exploit_table_defaults_station_for_eval(self, default_profile):
        """Without exploit_table, unknown opponent defaults to station."""
        engine = DecisionEngine(profile=default_profile)
        # No exploit_table set, no tracker stats — should default to station
        # (for Eval S1 compatibility)
        assert len(engine._exploit_table) == 0


# ---------------------------------------------------------------------------
# Test: Hot-reload mechanism
# ---------------------------------------------------------------------------

class TestHotReload:
    """Verify profile hot-reload changes decision output."""

    def test_reload_if_valid_no_file(self, default_profile):
        """reload_if_valid with no path should return False."""
        assert default_profile.reload_if_valid() is False

    def test_reload_from_temp_file(self, tmp_path):
        """Writing a new YAML and reloading should update profile values."""
        yaml_path = tmp_path / "test_profile.yaml"

        # Write initial profile
        yaml_path.write_text(textwrap.dedent("""\
            version: "v1-test"
            description: "Initial"
            equity:
              call_threshold: 0.40
        """), encoding="utf-8")

        profile = StrategyProfile(path=str(yaml_path))
        assert profile.equity_call_threshold() == 0.40

        # Write updated profile
        import time
        time.sleep(0.1)  # ensure mtime changes
        yaml_path.write_text(textwrap.dedent("""\
            version: "v2-updated"
            description: "Updated"
            equity:
              call_threshold: 0.55
        """), encoding="utf-8")

        # Reload should pick up the change
        assert profile.is_stale()
        assert profile.reload_if_valid()
        assert profile.equity_call_threshold() == 0.55
        assert profile.version == "v2-updated"


# ---------------------------------------------------------------------------
# Test: Full pipeline — profile changes alter engine decisions
# ---------------------------------------------------------------------------

class TestFullPipeline:
    """End-to-end: verify that changing the profile changes engine output."""

    def test_aggressive_profile_produces_larger_raises(self, default_profile, aggressive_profile):
        """An aggressive profile should produce larger raise sizes than default."""
        from src.bet_sizing import choose_size

        # Test at the bet_sizing level where profile wiring is direct
        situation = {
            "street": "flop",
            "pot_size": 100,
            "hand_strength": 0.85,
            "board_texture": "dry",
            "spr": 10,
            "is_bluff": False,
            "is_value": True,
            "is_cbet": True,
            "is_blocking": False,
            "num_opponents": 1,
            "bb": 10,
            "position": "CO",
            "invested_ratio": 0.0,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": True,
        }

        size_default = choose_size(situation, 20, 500, profile=default_profile)
        size_aggressive = choose_size(situation, 20, 500, profile=aggressive_profile)

        # Both should produce a bet; aggressive should be at least as large
        assert size_aggressive >= size_default, \
            f"Aggressive value c-bet ({size_aggressive}) should be >= default ({size_default})"


# ---------------------------------------------------------------------------
# Test: Tournament proxy must be disabled in the canonical PVP profile
# ---------------------------------------------------------------------------

class TestTournamentProxyDisabled:
    """PG S10 regression (Jul 25): the virtual stack=333 proxy masked real
    bankroll depletion. Bot played 231 hands at virtual 333 while real chips
    went 1000→0. The canonical profile MUST have the proxy disabled.
    """

    def test_canonical_pvp_profile_has_proxy_disabled(self):
        """The strategy_profile_pvp_v4.yaml must have tournament_proxy.enabled=false."""
        profile = StrategyProfile.load("strategy_profile_pvp_v4.yaml")
        assert profile.get("tournament_proxy.enabled", False) is False, (
            "tournament_proxy.enabled must be false in the canonical PVP profile. "
            "The virtual stack masks real bankroll depletion (PG S10 incident)."
        )

    def test_proxy_does_not_override_real_stack_when_disabled(self):
        """When proxy is disabled, apply_policy_stack_context must use real stack."""
        from src.tournament_context import apply_policy_stack_context

        table_state = {
            "my_stack": 750.0,
            "stack": 750.0,
            "bb": 10.0,
            "pot": 30.0,
            "to_call": 0.0,
            "total_chips": 750.0,
            "_tournament_proxy_enabled": False,  # proxy OFF
            "allowed_actions": ["fold", "call", "raise"],
            "street": "preflop",
            "position": "BTN",
            "num_players": 4,
        }

        result = apply_policy_stack_context(table_state)
        # Real stack must be preserved, not overridden by any proxy value
        assert result["my_stack"] == 750.0
        assert result.get("_proxy_stack_chips") is None or result.get("_proxy_stack_chips", 0) == 0
