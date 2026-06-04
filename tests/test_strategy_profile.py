"""Tests for strategy_profile.py — hot-reloadable YAML config system."""

from __future__ import annotations

import os
import tempfile
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from src.strategy_profile import StrategyProfile, DEFAULTS, _deep_merge, _validate_ranges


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
def tmp_yaml(tmp_path):
    """Return a Path to a temporary strategy_profile.yaml."""
    p = tmp_path / "strategy_profile.yaml"
    return p


@pytest.fixture
def full_yaml(tmp_yaml):
    """Write a complete strategy_profile.yaml and return its path."""
    content = textwrap.dedent("""\
        version: "v1-test"
        description: "Test profile"
        equity:
          mc_simulations: 500
          mc_min_simulations: 60
          all_in_threshold: 0.90
          jam_threshold_spr3: 0.65
          jam_threshold_spr2: 0.60
          value_bet_threshold: 0.70
          call_threshold: 0.35
          bluff_threshold: 0.10
          min_bluff_freq: 0.05
        preflop:
          open_sizes:
            UTG: 3.0
            MP: 2.8
            CO: 2.5
            BTN: 2.2
            SB: 3.0
            BB: 0
          threebet_multiplier: 3.5
          fourbet_multiplier: 2.8
        postflop:
          cbet_freq:
            dry: 0.80
            wet: 0.40
          sizing:
            jam_spr_threshold: 4.0
          check_raise:
            enabled: true
            min_ehs: 0.75
            multiplier: 3.0
        spr:
          low_threshold: 5.0
          high_threshold: 12.0
    """)
    tmp_yaml.write_text(content, encoding="utf-8")
    return tmp_yaml


@pytest.fixture
def partial_yaml(tmp_yaml):
    """Write a partial YAML — only overrides one key."""
    content = textwrap.dedent("""\
        version: "v1-partial"
        equity:
          all_in_threshold: 0.95
    """)
    tmp_yaml.write_text(content, encoding="utf-8")
    return tmp_yaml


# ---------------------------------------------------------------------------
# Deep merge tests
# ---------------------------------------------------------------------------

class TestDeepMerge:
    def test_empty_override(self):
        result = _deep_merge({"a": 1, "b": 2}, {})
        assert result == {"a": 1, "b": 2}

    def test_flat_override(self):
        result = _deep_merge({"a": 1, "b": 2}, {"b": 99})
        assert result == {"a": 1, "b": 99}

    def test_nested_override(self):
        base = {"equity": {"all_in": 0.82, "call": 0.40}}
        override = {"equity": {"all_in": 0.90}}
        result = _deep_merge(base, override)
        assert result == {"equity": {"all_in": 0.90, "call": 0.40}}

    def test_new_key_added(self):
        result = _deep_merge({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_deep_nested(self):
        base = {"x": {"y": {"z": 1, "w": 2}}}
        override = {"x": {"y": {"z": 99}}}
        result = _deep_merge(base, override)
        assert result == {"x": {"y": {"z": 99, "w": 2}}}

    def test_does_not_mutate_inputs(self):
        base = {"a": {"b": 1}}
        override = {"a": {"c": 2}}
        _deep_merge(base, override)
        assert base == {"a": {"b": 1}}
        assert override == {"a": {"c": 2}}

    def test_override_dict_with_scalar(self):
        result = _deep_merge({"a": {"b": 1}}, {"a": 42})
        assert result == {"a": 42}

    def test_override_scalar_with_dict(self):
        result = _deep_merge({"a": 42}, {"a": {"b": 1}})
        assert result == {"a": {"b": 1}}


# ---------------------------------------------------------------------------
# Loading tests
# ---------------------------------------------------------------------------

class TestLoading:
    def test_load_from_full_yaml(self, full_yaml):
        profile = StrategyProfile(path=str(full_yaml))
        assert profile.version == "v1-test"
        assert profile.equity_all_in_threshold() == 0.90
        assert profile.equity_value_bet_threshold() == 0.70
        assert profile.equity_call_threshold() == 0.35
        assert profile.equity_mc_simulations() == 500
        assert profile.equity_mc_min_simulations() == 60
        assert profile.preflop_open_size("UTG") == 3.0
        assert profile.preflop_threebet_multiplier() == 3.5
        assert profile.postflop_cbet_freq("dry") == 0.80
        assert profile.postflop_cbet_freq("wet") == 0.40
        assert profile.postflop_jam_spr_threshold() == 4.0
        assert profile.spr_low_threshold() == 5.0
        assert profile.spr_high_threshold() == 12.0

    def test_load_partial_yaml_fills_defaults(self, partial_yaml):
        profile = StrategyProfile(path=str(partial_yaml))
        assert profile.version == "v1-partial"
        # Overridden value
        assert profile.equity_all_in_threshold() == 0.95
        # Missing values should come from defaults
        assert profile.equity_value_bet_threshold() == DEFAULTS["equity"]["value_bet_threshold"]
        assert profile.equity_call_threshold() == DEFAULTS["equity"]["call_threshold"]
        assert profile.equity_mc_simulations() == DEFAULTS["equity"]["mc_simulations"]
        assert profile.preflop_open_size("UTG") == DEFAULTS["preflop"]["open_sizes"]["UTG"]

    def test_load_nonexistent_path_uses_defaults(self):
        profile = StrategyProfile(path="/nonexistent/strategy_profile.yaml")
        assert profile.version == DEFAULTS["version"]
        assert profile.equity_all_in_threshold() == DEFAULTS["equity"]["all_in_threshold"]

    def test_load_no_path_uses_defaults(self):
        profile = StrategyProfile()
        assert profile.version == DEFAULTS["version"]
        assert profile.equity_all_in_threshold() == DEFAULTS["equity"]["all_in_threshold"]

    def test_load_from_data_dict(self):
        data = {"version": "v1-inline", "equity": {"all_in_threshold": 0.88}}
        profile = StrategyProfile(data=data)
        assert profile.version == "v1-inline"
        assert profile.equity_all_in_threshold() == 0.88
        # Defaults still apply for missing keys
        assert profile.equity_call_threshold() == DEFAULTS["equity"]["call_threshold"]

    def test_load_class_method(self, full_yaml):
        profile = StrategyProfile.load(str(full_yaml))
        assert profile.version == "v1-test"
        # Second call returns same instance
        profile2 = StrategyProfile.load(str(full_yaml))
        assert profile is profile2

    def test_load_empty_yaml(self, tmp_yaml):
        tmp_yaml.write_text("", encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == DEFAULTS["version"]

    def test_load_non_dict_yaml(self, tmp_yaml):
        tmp_yaml.write_text("- just\n- a\n- list\n", encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == DEFAULTS["version"]


# ---------------------------------------------------------------------------
# Reload tests
# ---------------------------------------------------------------------------

class TestReload:
    def test_reload_detects_change(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1-original"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == "v1-original"

        time.sleep(0.05)
        tmp_yaml.write_text(yaml.dump({"version": "v2-reloaded"}), encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        reloaded = profile.reload(force=False)
        assert reloaded is True
        assert profile.version == "v2-reloaded"

    def test_reload_force(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == "v1"

        tmp_yaml.write_text(yaml.dump({"version": "v1-updated"}), encoding="utf-8")

        reloaded = profile.reload(force=True)
        assert reloaded is True
        assert profile.version == "v1-updated"

    def test_reload_no_path(self):
        profile = StrategyProfile()
        assert profile.reload() is False

    def test_reload_nonexistent_path(self):
        profile = StrategyProfile(path="/nonexistent.yaml")
        assert profile.reload() is False

    def test_is_stale(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.is_stale() is False

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 10))

        assert profile.is_stale() is True


# ---------------------------------------------------------------------------
# reload_if_valid tests
# ---------------------------------------------------------------------------

class TestReloadIfValid:
    def test_valid_reload_applies(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1-original"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == "v1-original"

        time.sleep(0.05)
        tmp_yaml.write_text(yaml.dump({"version": "v2-valid", "equity": {"all_in_threshold": 0.88}}), encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        result = profile.reload_if_valid(force=False)
        assert result is True
        assert profile.version == "v2-valid"

    def test_invalid_reload_keeps_old(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1-original"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))
        assert profile.version == "v1-original"

        time.sleep(0.05)
        # Write invalid config: inverted thresholds
        bad_config = {
            "version": "v2-bad",
            "equity": {
                "call_threshold": 0.90,
                "value_bet_threshold": 0.30,
            }
        }
        tmp_yaml.write_text(yaml.dump(bad_config), encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        result = profile.reload_if_valid(force=False)
        assert result is False
        # Old config should be preserved
        assert profile.version == "v1-original"

    def test_invalid_threshold_out_of_range_keeps_old(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1-original"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))

        time.sleep(0.05)
        bad_config = {
            "version": "v2-bad-range",
            "equity": {
                "all_in_threshold": 1.5,  # out of [0, 1]
            }
        }
        tmp_yaml.write_text(yaml.dump(bad_config), encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        result = profile.reload_if_valid(force=False)
        assert result is False
        assert profile.version == "v1-original"

    def test_negative_multiplier_keeps_old(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1-original"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))

        time.sleep(0.05)
        bad_config = {
            "version": "v2-bad-mult",
            "preflop": {
                "threebet_multiplier": -2.0,  # multiplier must be > 0
            }
        }
        tmp_yaml.write_text(yaml.dump(bad_config), encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        result = profile.reload_if_valid(force=False)
        assert result is False
        assert profile.version == "v1-original"

    def test_reload_if_valid_no_path(self):
        profile = StrategyProfile()
        assert profile.reload_if_valid() is False

    def test_reload_if_valid_non_dict_rejected(self, tmp_yaml):
        tmp_yaml.write_text(yaml.dump({"version": "v1"}), encoding="utf-8")
        profile = StrategyProfile(path=str(tmp_yaml))

        time.sleep(0.05)
        tmp_yaml.write_text("- just\n- a\n- list\n", encoding="utf-8")

        mtime = os.path.getmtime(str(tmp_yaml))
        atime = os.path.getatime(str(tmp_yaml))
        os.utime(str(tmp_yaml), (atime, mtime + 1))

        result = profile.reload_if_valid(force=True)
        assert result is False


# ---------------------------------------------------------------------------
# Dotted key accessor tests
# ---------------------------------------------------------------------------

class TestDottedAccess:
    def test_top_level_key(self):
        profile = StrategyProfile()
        assert profile.get("version") == DEFAULTS["version"]

    def test_nested_key(self):
        profile = StrategyProfile()
        assert profile.get("equity.all_in_threshold") == DEFAULTS["equity"]["all_in_threshold"]

    def test_deeply_nested_key(self):
        profile = StrategyProfile()
        assert profile.get("postflop.cbet_freq.dry") == 0.75

    def test_missing_key_returns_default(self):
        profile = StrategyProfile()
        assert profile.get("nonexistent.key", "fallback") == "fallback"

    def test_missing_key_no_default(self):
        profile = StrategyProfile()
        assert profile.get("nonexistent.key") is None

    def test_dict_valued_key_returns_copy(self):
        profile = StrategyProfile()
        d1 = profile.get("equity")
        d2 = profile.get("equity")
        assert d1 == d2
        assert d1 is not d2

    def test_list_valued_key_returns_copy(self):
        profile = StrategyProfile()
        l1 = profile.get("postflop.sizing.value")
        l2 = profile.get("postflop.sizing.value")
        assert l1 == l2
        assert l1 is not l2


# ---------------------------------------------------------------------------
# Section accessor tests
# ---------------------------------------------------------------------------

class TestSectionAccess:
    def test_equity_section(self):
        profile = StrategyProfile()
        sec = profile.section("equity")
        assert sec == DEFAULTS["equity"]

    def test_unknown_section_returns_empty(self):
        profile = StrategyProfile()
        sec = profile.section("nonexistent")
        assert sec == {}

    def test_section_returns_copy(self):
        profile = StrategyProfile()
        s1 = profile.section("equity")
        s2 = profile.section("equity")
        assert s1 == s2
        assert s1 is not s2


# ---------------------------------------------------------------------------
# Typed accessor tests
# ---------------------------------------------------------------------------

class TestTypedAccessors:
    def test_all_equity_accessors(self):
        profile = StrategyProfile()
        assert profile.equity_mc_simulations() == 300
        assert profile.equity_mc_min_simulations() == 50
        assert profile.equity_all_in_threshold() == 0.82
        assert profile.equity_jam_threshold_spr3() == 0.60
        assert profile.equity_jam_threshold_spr2() == 0.55
        assert profile.equity_value_bet_threshold() == 0.65
        assert profile.equity_call_threshold() == 0.40
        assert profile.equity_bluff_threshold() == 0.15
        assert profile.equity_min_bluff_freq() == 0.03
        assert profile.equity_premium_override() == 0.85
        assert profile.equity_strong_override() == 0.75
        assert profile.equity_weak_floor() == 0.20

    def test_all_preflop_accessors(self):
        profile = StrategyProfile()
        assert profile.preflop_open_size("UTG") == 3.0
        assert profile.preflop_open_size("MP") == 2.75
        assert profile.preflop_open_size("BTN") == 2.2
        assert profile.preflop_open_size("SB") == 2.5
        assert profile.preflop_open_size("BB") == 0
        assert profile.preflop_threebet_multiplier() == 3.0
        assert profile.preflop_threebet_multiplier(vs_station=True) == 4.5
        assert profile.preflop_fourbet_multiplier() == 2.5
        assert profile.preflop_iso_raise_per_limper() == 2.5
        assert profile.preflop_limper_add_bb() == 1.0
        assert profile.preflop_short_stack_threshold() == 20
        assert profile.preflop_deep_stack_threshold() == 50
        assert profile.preflop_short_stack_max_group() == 4
        assert profile.preflop_deep_stack_max_group() == 6

    def test_all_postflop_accessors(self):
        profile = StrategyProfile()
        assert profile.postflop_cbet_freq("dry") == 0.75
        assert profile.postflop_cbet_freq("wet") == 0.45
        assert profile.postflop_jam_spr_threshold() == 3.0
        assert profile.postflop_spr_shove_strong() == 1.0
        assert profile.postflop_committed_ratio() == 0.70
        assert profile.postflop_check_raise_enabled() is True
        assert profile.postflop_check_raise_min_ehs() == 0.70
        assert profile.postflop_check_raise_multiplier() == 2.5

    def test_bluff_prob_calculation(self):
        profile = StrategyProfile()
        prob = profile.postflop_bluff_prob(heads_up=True, is_wet=False, is_river=False)
        assert prob == pytest.approx(0.12, abs=0.01)

        prob = profile.postflop_bluff_prob(heads_up=False, is_wet=False, is_river=False)
        assert prob == pytest.approx(0.05, abs=0.01)

        prob = profile.postflop_bluff_prob(heads_up=True, is_wet=True, is_river=False)
        assert prob == pytest.approx(0.12 * 0.5, abs=0.01)

        prob = profile.postflop_bluff_prob(heads_up=True, is_wet=False, is_river=True)
        assert prob == pytest.approx(0.12 * 1.3, abs=0.01)

    def test_spr_accessors(self):
        profile = StrategyProfile()
        assert profile.spr_low_threshold() == 6.0
        assert profile.spr_high_threshold() == 13.0
        assert profile.spr_committed_strength() == 0.50
        assert profile.spr_marginal_strength() == 0.65
        assert profile.spr_uncommitted_strength() == 0.80

    def test_decision_engine_accessors(self):
        profile = StrategyProfile()
        assert profile.de_raise_threshold_no_bet() == 0.70
        assert profile.de_raise_threshold_facing() == 0.65
        assert profile.de_call_threshold_facing() == 0.35

    def test_panel_exploit_known_type(self):
        profile = StrategyProfile()
        exploit = profile.panel_exploit("STATION")
        assert exploit["value_sizing_multiplier"] == 1.5
        assert exploit["bluff_freq_modifier"] == 0.3

    def test_panel_exploit_legacy_type(self):
        profile = StrategyProfile()
        exploit = profile.panel_exploit("default_station")
        assert exploit["value_sizing_multiplier"] == 1.5

    def test_panel_exploit_unknown_type(self):
        profile = StrategyProfile()
        exploit = profile.panel_exploit("unknown_bot")
        assert exploit == {}

    def test_preflop_open_size_unknown_position(self):
        profile = StrategyProfile()
        assert profile.preflop_open_size("UNKNOWN") == 2.5  # default


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_defaults_no_warnings(self):
        warnings = _validate_ranges(DEFAULTS)
        assert warnings == []

    def test_inverted_thresholds_warn(self):
        data = _deep_merge(DEFAULTS, {
            "equity": {
                "call_threshold": 0.70,
                "value_bet_threshold": 0.40,
            }
        })
        warnings = _validate_ranges(data)
        assert any("call_threshold" in w and "value_bet_threshold" in w for w in warnings)

    def test_spr_inverted_warns(self):
        data = _deep_merge(DEFAULTS, {"spr": {"low_threshold": 20, "high_threshold": 10}})
        warnings = _validate_ranges(data)
        assert any("spr" in w for w in warnings)

    def test_negative_bluff_prob_warns(self):
        data = _deep_merge(DEFAULTS, {"postflop": {"bluff": {"base_prob_heads_up": -0.1}}})
        warnings = _validate_ranges(data)
        assert any("base_prob_heads_up" in w for w in warnings)

    def test_zero_open_size_warns(self):
        data = _deep_merge(DEFAULTS, {"preflop": {"open_sizes": {"UTG": 0}}})
        warnings = _validate_ranges(data)
        assert any("UTG" in w for w in warnings)

    def test_threshold_out_of_range_warns(self):
        data = _deep_merge(DEFAULTS, {"equity": {"all_in_threshold": 1.5}})
        warnings = _validate_ranges(data)
        assert any("all_in_threshold" in w and "[0, 1]" in w for w in warnings)

    def test_negative_threshold_warns(self):
        data = _deep_merge(DEFAULTS, {"equity": {"call_threshold": -0.1}})
        warnings = _validate_ranges(data)
        assert any("call_threshold" in w for w in warnings)

    def test_negative_multiplier_warns(self):
        data = _deep_merge(DEFAULTS, {"preflop": {"threebet_multiplier": -1.0}})
        warnings = _validate_ranges(data)
        assert any("threebet_multiplier" in w and "> 0" in w for w in warnings)

    def test_panel_exploit_negative_multiplier_warns(self):
        data = _deep_merge(DEFAULTS, {"panel_exploits": {"STATION": {"value_sizing_multiplier": -0.5}}})
        warnings = _validate_ranges(data)
        assert any("value_sizing_multiplier" in w for w in warnings)

    def test_validate_method_returns_warnings(self):
        data = {"equity": {"call_threshold": 0.90, "value_bet_threshold": 0.30}}
        profile = StrategyProfile(data=data)
        warnings = profile.validate()
        assert len(warnings) > 0

    def test_bb_zero_open_size_ok(self):
        """BB open size of 0 (check option) should not warn."""
        data = _deep_merge(DEFAULTS, {"preflop": {"open_sizes": {"BB": 0}}})
        warnings = _validate_ranges(data)
        bb_warnings = [w for w in warnings if "BB" in w]
        assert len(bb_warnings) == 0


# ---------------------------------------------------------------------------
# Data property tests
# ---------------------------------------------------------------------------

class TestDataProperty:
    def test_data_returns_deep_copy(self):
        profile = StrategyProfile()
        d1 = profile.data
        d2 = profile.data
        assert d1 == d2
        assert d1 is not d2

    def test_data_mutation_does_not_affect_profile(self):
        profile = StrategyProfile()
        d = profile.data
        d["equity"]["all_in_threshold"] = 0.00
        assert profile.equity_all_in_threshold() == DEFAULTS["equity"]["all_in_threshold"]


# ---------------------------------------------------------------------------
# Repr test
# ---------------------------------------------------------------------------

class TestRepr:
    def test_repr_with_path(self, full_yaml):
        profile = StrategyProfile(path=str(full_yaml))
        r = repr(profile)
        assert "v1-test" in r
        assert str(full_yaml) in r

    def test_repr_defaults(self):
        profile = StrategyProfile()
        r = repr(profile)
        assert "defaults-only" in r
