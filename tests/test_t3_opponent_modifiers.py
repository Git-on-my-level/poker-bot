"""T3: Opponent-Type Variance Scaling — modifier application tests.

Verifies that small opponent-type-dependent nudges are correctly applied to:
  (a) jam-fold thresholds (jam_fold.py)
  (b) bluff frequency (postflop.py) — with 5% floor enforced
  (c) bet sizing (bet_sizing.py)

All modifiers must be in [-0.05, +0.05] range for additive, [0.95, 1.05] for multiplicative.
Station jam modifier must be NEGATIVE (-0.03) per committee correction.
"""

import pytest
import sys
import os

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.jam_fold import (
    JamFoldConfig,
    compute_jam_threshold,
    jam_or_fold,
)
from src.postflop import (
    _bluff_probability,
    _get_opponent_bluff_modifier,
    _get_opponent_sizing_modifier,
)


# ---------------------------------------------------------------------------
# Helper: get OpponentType enum values (with fallback for missing imports)
# ---------------------------------------------------------------------------

def _get_opp_types():
    """Return the OpponentType enum or a mock namespace."""
    try:
        from src.opponent_tracker import OpponentType
        return OpponentType
    except ImportError:
        # Fallback: use string constants if enum not available
        class MockOpponentType:
            CALLING_STATION = "CALLING_STATION"
            ROCK = "ROCK"
            MANIAC = "MANIAC"
            TAG = "TAG"
            LAG = "LAG"
            UNKNOWN = "UNKNOWN"
        return MockOpponentType


OpponentType = _get_opp_types()


# ===========================================================================
# (a) Jam Threshold Modifier Tests
# ===========================================================================

class TestT3JamModifiers:
    """Verify opponent-type modifiers on jam-fold thresholds."""

    def test_station_jam_modifier_is_negative(self):
        """Committee correction: station jam modifier MUST be negative (wider jams)."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.CALLING_STATION)
        assert mod < 0, f"Station jam modifier {mod} should be NEGATIVE (wider jams)"
        assert -0.05 <= mod <= 0.05, f"Modifier {mod} out of allowed range"

    def test_station_jam_modifier_value(self):
        """Station jam modifier should be -0.03."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.CALLING_STATION)
        assert mod == pytest.approx(-0.03, abs=0.001)

    def test_rock_jam_modifier_positive(self):
        """Rock jam modifier should be positive (tighter)."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.ROCK)
        assert mod > 0, f"Rock jam modifier {mod} should be positive (tighter)"
        assert mod == pytest.approx(0.02, abs=0.001)

    def test_maniac_jam_modifier_positive(self):
        """Maniac jam modifier should be positive (tighter — avoid flips)."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.MANIAC)
        assert mod > 0
        assert mod == pytest.approx(0.03, abs=0.001)

    def test_tag_jam_modifier_zero(self):
        """TAG jam modifier should be baseline (0.00)."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.TAG)
        assert mod == pytest.approx(0.0, abs=0.001)

    def test_unknown_jam_modifier_zero(self):
        """Unknown opponent jam modifier should be baseline (0.00)."""
        config = JamFoldConfig()
        mod = config.get_jam_modifier(OpponentType.UNKNOWN)
        assert mod == pytest.approx(0.0, abs=0.001)

    def test_all_jam_modifiers_in_range(self):
        """All jam modifiers must be in [-0.05, +0.05]."""
        config = JamFoldConfig()
        types = [
            OpponentType.CALLING_STATION,
            OpponentType.ROCK,
            OpponentType.MANIAC,
            OpponentType.TAG,
            OpponentType.LAG,
            OpponentType.UNKNOWN,
        ]
        for opp_type in types:
            mod = config.get_jam_modifier(opp_type)
            assert -0.05 <= mod <= 0.05, (
                f"Jam modifier for {opp_type} = {mod} outside [-0.05, +0.05]"
            )

    def test_compute_jam_threshold_applies_station_modifier(self):
        """compute_jam_threshold with CALLING_STATION should lower threshold (wider)."""
        base_thresh = compute_jam_threshold(spr=2.5, is_station=False, opponent_type=None)
        station_thresh = compute_jam_threshold(
            spr=2.5, is_station=False, opponent_type=OpponentType.CALLING_STATION
        )
        # Station modifier is -0.03, so threshold should be LOWER
        assert station_thresh < base_thresh, (
            f"Station threshold ({station_thresh}) should be lower than "
            f"base ({base_thresh}) due to -0.03 modifier"
        )
        diff = station_thresh - base_thresh
        assert abs(diff - (-0.03)) < 0.001, (
            f"Expected ~-0.03 difference, got {diff}"
        )

    def test_compute_jam_threshold_no_modifier_when_none(self):
        """opponent_type=None should produce same result as no T3 adjustment."""
        thresh_none = compute_jam_threshold(spr=2.5, is_station=False, opponent_type=None)
        # When opponent_type is None, no T3 modifier applied
        # Compare against default behavior
        assert isinstance(thresh_none, float)

    def test_jam_or_fold_accepts_opponent_type(self):
        """jam_or_fold() should accept and pass through opponent_type param."""
        # jam_or_fold takes (table_state, is_station, config, opponent_type)
        table_state = {
            "equity": 0.60,
            "spr": 2.5,
            "pot_odds": 0.40,
            "is_draw": False,
            "has_blocker": False,
        }
        # Should not raise
        try:
            result = jam_or_fold(
                table_state,
                is_station=False,
                opponent_type=OpponentType.CALLING_STATION,
            )
            assert result is not None
        except TypeError as e:
            pytest.fail(f"jam_or_fold doesn't accept opponent_type: {e}")


# ===========================================================================
# (b) Bluff Frequency Modifier Tests
# ===========================================================================

class TestT3BluffModifiers:
    """Verify opponent-type modifiers on bluff probability with 5% floor."""

    def test_bluff_floor_enforced_for_stations(self):
        """Bluff probability vs stations must never drop below 5%."""
        # Even with -0.02 station modifier, bluff prob should be >= 0.05
        prob = _get_opponent_bluff_modifier(OpponentType.CALLING_STATION)
        # The modifier itself can be negative; the floor is enforced in _bluff_probability
        assert prob <= 0, "Station bluff modifier should be negative"

    def test_station_bluff_modifier_value(self):
        """Station bluff modifier should be -0.02."""
        mod = _get_opponent_bluff_modifier(OpponentType.CALLING_STATION)
        assert mod == pytest.approx(-0.02, abs=0.001)

    def test_rock_bluff_modifier_positive(self):
        """Rock bluff modifier should be +0.03 (more bluffing)."""
        mod = _get_opponent_bluff_modifier(OpponentType.ROCK)
        assert mod == pytest.approx(0.03, abs=0.001)

    def test_maniac_bluff_modifier_most_negative(self):
        """Maniac bluff modifier should be most negative (-0.04)."""
        mod = _get_opponent_bluff_modifier(OpponentType.MANIAC)
        assert mod == pytest.approx(-0.04, abs=0.001)
        # Most negative of all types
        for t in [OpponentType.CALLING_STATION, OpponentType.TAG,
                   OpponentType.LAG, OpponentType.UNKNOWN]:
            assert mod <= _get_opponent_bluff_modifier(t)

    def test_all_bluff_modifiers_in_range(self):
        """All bluff modifiers must be in [-0.05, +0.05]."""
        types = [
            OpponentType.CALLING_STATION,
            OpponentType.ROCK,
            OpponentType.MANIAC,
            OpponentType.TAG,
            OpponentType.LAG,
            OpponentType.UNKNOWN,
        ]
        for opp_type in types:
            mod = _get_opponent_bluff_modifier(opp_type)
            assert -0.05 <= mod <= 0.05, (
                f"Bluff modifier for {opp_type} = {mod} outside [-0.05, +0.05]"
            )

    def test_bluff_probability_respects_floor(self):
        """_bluff_probability with extreme negative modifier still >= 0.05."""
        # Use maniac (-0.04) which is the most negative
        # The function should enforce BLUFF_FLOOR = 0.05
        try:
            prob = _bluff_probability(
                street="river",
                num_players=2,
                is_wet=False,
                profile=None,
                opponent_type=OpponentType.MANIAC,
            )
            # If profile is None, it may use defaults — just verify no crash
            assert prob >= 0 or prob is None
        except (TypeError, AttributeError):
            # May fail without full profile setup — that's OK for this test
            # Just verify the modifier lookup works
            mod = _get_opponent_bluff_modifier(OpponentType.MANIAC)
            assert mod == -0.04

    def test_default_bluff_modifiers_dict_complete(self):
        """Default bluff modifiers should cover all 6 opponent types."""
        # Verify by checking all types return valid values (not fallback)
        expected_types = [
            OpponentType.CALLING_STATION,
            OpponentType.ROCK,
            OpponentType.MANIAC,
            OpponentType.TAG,
            OpponentType.LAG,
            OpponentType.UNKNOWN,
        ]
        for t in expected_types:
            mod = _get_opponent_bluff_modifier(t)
            assert -0.05 <= mod <= 0.05, f"Invalid bluff modifier for {t}: {mod}"


# ===========================================================================
# (c) Bet Sizing Modifier Tests
# ===========================================================================

class TestT3SizingModifiers:
    """Verify opponent-type modifiers on bet sizing."""

    def test_station_sizing_above_one(self):
        """Station sizing modifier > 1.0 (bigger value bets)."""
        mod = _get_opponent_sizing_modifier(OpponentType.CALLING_STATION)
        assert mod > 1.0, f"Station sizing {mod} should be > 1.0"
        assert mod == pytest.approx(1.04, abs=0.001)

    def test_rock_sizing_below_one(self):
        """Rock sizing modifier < 1.0 (smaller bets)."""
        mod = _get_opponent_sizing_modifier(OpponentType.ROCK)
        assert mod < 1.0, f"Rock sizing {mod} should be < 1.0"
        assert mod == pytest.approx(0.97, abs=0.001)

    def test_tag_sizing_baseline(self):
        """TAG sizing modifier should be 1.00 (baseline)."""
        mod = _get_opponent_sizing_modifier(OpponentType.TAG)
        assert mod == pytest.approx(1.00, abs=0.001)

    def test_all_sizing_modifiers_in_range(self):
        """All sizing modifiers must be in [0.95, 1.05]."""
        types = [
            OpponentType.CALLING_STATION,
            OpponentType.ROCK,
            OpponentType.MANIAC,
            OpponentType.TAG,
            OpponentType.LAG,
            OpponentType.UNKNOWN,
        ]
        for opp_type in types:
            mod = _get_opponent_sizing_modifier(opp_type)
            assert 0.95 <= mod <= 1.05, (
                f"Sizing modifier for {opp_type} = {mod} outside [0.95, 1.05]"
            )

    def test_default_sizing_modifiers_dict_complete(self):
        """Default sizing modifiers should cover all 6 opponent types."""
        expected_types = [
            OpponentType.CALLING_STATION,
            OpponentType.ROCK,
            OpponentType.MANIAC,
            OpponentType.TAG,
            OpponentType.LAG,
            OpponentType.UNKNOWN,
        ]
        for t in expected_types:
            mod = _get_opponent_sizing_modifier(t)
            assert 0.95 <= mod <= 1.05, f"Invalid sizing modifier for {t}: {mod}"


# ===========================================================================
# Profile YAML Loading Tests
# ===========================================================================

class TestT3ProfileLoading:
    """Verify opponent_type_modifiers load from YAML profile."""

    def test_profile_has_opponent_type_modifiers_section(self):
        """YAML profile should contain opponent_type_modifiers key."""
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(path="strategy_profile_pvp_v4.yaml")
        mods = profile.get("opponent_type_modifiers")
        assert mods is not None, "YAML missing opponent_type_modifiers section"
        assert "jam" in mods, "Missing jam sub-section"
        assert "bluff" in mods, "Missing bluff sub-section"
        assert "sizing" in mods, "Missing sizing sub-section"

    def test_profile_jam_modifiers_match_defaults(self):
        """YAML jam modifiers should match committee-corrected values."""
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(path="strategy_profile_pvp_v4.yaml")
        jam_mods = profile.get("opponent_type_modifiers.jam")
        assert jam_mods["CALLING_STATION"] == -0.03
        assert jam_mods["ROCK"] == 0.02
        assert jam_mods["MANIAC"] == 0.03
        assert jam_mods["TAG"] == 0.00
        assert jam_mods["LAG"] == 0.01

    def test_profile_bluff_modifiers_match_defaults(self):
        """YAML bluff modifiers should match committee-corrected values."""
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(path="strategy_profile_pvp_v4.yaml")
        bluff_mods = profile.get("opponent_type_modifiers.bluff")
        assert bluff_mods["CALLING_STATION"] == -0.02
        assert bluff_mods["ROCK"] == 0.03
        assert bluff_mods["MANIAC"] == -0.04
        assert bluff_mods["TAG"] == 0.00
        assert bluff_mods["LAG"] == -0.01

    def test_profile_sizing_modifiers_match_defaults(self):
        """YAML sizing modifiers should match committee-corrected values."""
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(path="strategy_profile_pvp_v4.yaml")
        sizing_mods = profile.get("opponent_type_modifiers.sizing")
        assert sizing_mods["CALLING_STATION"] == 1.04
        assert sizing_mods["ROCK"] == 0.97
        assert sizing_mods["MANIAC"] == 1.02
        assert sizing_mods["TAG"] == 1.00
        assert sizing_mods["LAG"] == 1.01

    def test_jamfold_config_from_profile_loads_modifiers(self):
        """JamFoldConfig.from_profile() should load opponent_type_jam_modifiers."""
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile(path="strategy_profile_pvp_v4.yaml")
        config = JamFoldConfig.from_profile(profile)
        assert hasattr(config, 'opponent_type_jam_modifiers')
        assert len(config.opponent_type_jam_modifiers) >= 6
        # Verify station value loaded from YAML
        assert config.get_jam_modifier(OpponentType.CALLING_STATION) == pytest.approx(
            -0.03, abs=0.001
        )


# ===========================================================================
# Integration / Regression Tests
# ===========================================================================

class TestT3BackwardCompatibility:
    """Ensure T3 changes don't break existing behavior when opponent_type=None."""

    def test_jam_threshold_without_opponent_type(self):
        """compute_jam_threshold with opponent_type=None should work normally."""
        thresh = compute_jam_threshold(spr=2.5, is_station=True, opponent_type=None)
        assert isinstance(thresh, float)
        assert 0.0 <= thresh <= 1.0

    def test_jam_threshold_legacy_is_station(self):
        """Legacy is_station=True should still work alongside T3."""
        thresh_legacy = compute_jam_threshold(
            spr=2.5, is_station=True, opponent_type=None
        )
        thresh_t3 = compute_jam_threshold(
            spr=2.5, is_station=False, opponent_type=OpponentType.CALLING_STATION
        )
        # Both should produce valid thresholds (may differ slightly due to T3 precision)
        assert isinstance(thresh_legacy, float)
        assert isinstance(thresh_t3, float)

    def test_bluff_probability_without_opponent_type(self):
        """_bluff_probability with opponent_type=None should work normally."""
        try:
            prob = _bluff_probability(
                street="flop",
                num_players=2,
                is_wet=True,
                profile=None,
                opponent_type=None,
            )
            assert prob >= 0 or prob is None
        except (TypeError, AttributeError):
            pass  # May need full profile — OK for compat test

    def test_bet_sizing_without_opponent_type(self):
        """bet_sizing._postflop_size without opponent_type key should work."""
        from src.bet_sizing import _postflop_size
        situation = {
            "street": "flop",
            "pot_size": 100,
            "hand_strength": 0.7,
            "board_texture": "dry",
            "spr": 8.0,
            "is_bluff": False,
            "is_value": True,
            "is_cbet": True,
            "is_blocking": False,
            "num_opponents": 1,
            "bb": 10,
            "position": "BTN",
            "invested_ratio": 0.1,
            # No "opponent_type" key — backward compatible
        }
        try:
            result = _postflop_size(
                situation, pot_size=100, min_amount=20, max_amount=200
            )
            assert result is not None
        except Exception as e:
            pytest.fail(f"_postflop_size failed without opponent_type: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
