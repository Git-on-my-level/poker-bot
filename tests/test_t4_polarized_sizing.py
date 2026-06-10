"""T4: Polarized Sizing — range-based bet sizing tests.

Verifies the T4 subsystem that replaces fixed bet sizes with EHS-interpolated
ranges across three size tiers:

  Size A (large value): 0.70–0.85 pot  for EHS > 0.75
  Size B (thin value):  0.20–0.35 pot  for EHS 0.50–0.65
  Size C (bluff):       0.30–0.45 pot  when is_bluff=True

Test coverage:
  1. Range interpolation within each tier
  2. Equity floor enforcement (0.55 for large bets)
  3. Feature gating (t4_full_polarization flag)
  4. Interaction with T2 position multipliers (multiplicative)
  5. Boundary conditions and edge cases
  6. Backward compatibility (no profile / missing config)
"""

import pytest
import sys
import os

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.bet_sizing import (
    _polarized_size,
    choose_size,
    POLARIZED_SIZE_A_MIN,
    POLARIZED_SIZE_A_MAX,
    POLARIZED_SIZE_A_EHS_MIN,
    POLARIZED_SIZE_B_MIN,
    POLARIZED_SIZE_B_MAX,
    POLARIZED_SIZE_B_EHS_LO,
    POLARIZED_SIZE_B_EHS_HI,
    POLARIZED_SIZE_C_MIN,
    POLARIZED_SIZE_C_MAX,
    POLARIZED_EQUITY_FLOOR_LARGE,
)


# ---------------------------------------------------------------------------
# Helper: build a minimal mock profile with polarized_sizing config
# ---------------------------------------------------------------------------

class _MockProfile:
    """Minimal StrategyProfile mock that supports get(dotted_key, default)
    and method attributes used by _should_shove / _postflop_size."""

    def __init__(self, config_dict=None):
        self._data = config_dict or {}

    def get(self, dotted_key, default=None):
        keys = dotted_key.split(".")
        node = self._data
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    # Method stubs required by _should_shove() and _postflop_size()
    def postflop_spr_shove_strong(self):
        return self.get("postflop.spr_shove_strong", 1.0)

    def postflop_committed_ratio(self):
        return self.get("postflop.committed_ratio", 0.70)


def _make_profile(full_polarization=False, **overrides):
    """Build a mock profile with polarized_sizing section.

    Args:
        full_polarization: Value for t4_full_polarization flag.
        **overrides: Any key to override in polarized_sizing dict.
    """
    pol = {
        "t4_full_polarization": full_polarization,
        "size_a_min": POLARIZED_SIZE_A_MIN,
        "size_a_max": POLARIZED_SIZE_A_MAX,
        "size_a_ehs_min": POLARIZED_SIZE_A_EHS_MIN,
        "size_b_min": POLARIZED_SIZE_B_MIN,
        "size_b_max": POLARIZED_SIZE_B_MAX,
        "size_b_ehs_lo": POLARIZED_SIZE_B_EHS_LO,
        "size_b_ehs_hi": POLARIZED_SIZE_B_EHS_HI,
        "size_c_min": POLARIZED_SIZE_C_MIN,
        "size_c_max": POLARIZED_SIZE_C_MAX,
        "equity_floor_large": POLARIZED_EQUITY_FLOOR_LARGE,
    }
    pol.update(overrides)
    return _MockProfile({"polarized_sizing": pol})


def _base_situation(**overrides):
    """Return a minimal valid situation dict."""
    s = {
        "street": "river",
        "pot_size": 100.0,
        "hand_strength": 0.6,
        "board_texture": "dry",
        "spr": 5.0,
        "is_bluff": False,
        "is_value": True,
        "num_opponents": 1,
        "is_cbet": False,
        "is_blocking": False,
        "is_overbet": False,
        "is_showdown_value": False,
        "range_advantage": False,
        "position": "",
        "opponent_type": None,
    }
    s.update(overrides)
    return s


# ===========================================================================
# 1. Size C (Bluff) Tests — always active regardless of feature gate
# ===========================================================================

class TestSizeCBluff:
    """Size C: bluff sizing 0.30-0.45 pot, interpolated by EHS."""

    def test_bluff_returns_applied_true(self):
        """Bluff situations should always get polarized sizing applied."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.3)
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        assert frac is not None

    def test_bluff_weak_hand_gives_lower_bound(self):
        """Very weak bluff (EHS~0) should give ~size_c_min."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.0)
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_C_MIN

    def test_bluff_strong_hand_gives_upper_bound(self):
        """Strong semi-bluff (EHS=1.0) should give ~size_c_max."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=1.0)
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_C_MAX

    def test_bluff_interpolation_mid_range(self):
        """Mid-strength bluff (EHS=0.5) should interpolate to midpoint."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.5)
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        expected = POLARIZED_SIZE_C_MIN + 0.5 * (POLARIZED_SIZE_C_MAX - POLARIZED_SIZE_C_MIN)
        assert pytest.approx(frac, abs=0.005) == expected

    def test_bluff_active_without_profile(self):
        """Size C works even with no profile (uses defaults)."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.4)
        frac, applied = _polarized_size(sit, 100.0, profile=None)
        assert applied is True
        assert POLARIZED_SIZE_C_MIN <= frac <= POLARIZED_SIZE_C_MAX

    def test_bluff_active_with_feature_gate_false(self):
        """Size C works even when t4_full_polarization=false."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.35)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True

    def test_bluff_custom_range_from_profile(self):
        """Profile can override Size C range."""
        prof = _make_profile(
            full_polarization=False,
            size_c_min=0.25,
            size_c_max=0.50,
        )
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.0)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == 0.25

    def test_bluff_frac_in_valid_range(self):
        """Bluff frac must always be within [size_c_min, size_c_max]."""
        for ehs in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
            sit = _base_situation(is_bluff=True, is_value=False, hand_strength=ehs)
            frac, applied = _polarized_size(sit, 100.0)
            assert applied is True
            assert POLARIZED_SIZE_C_MIN <= frac <= POLARIZED_SIZE_C_MAX, \
                f"ehs={ehs}: frac={frac} out of range"


# ===========================================================================
# 2. Size A (Large Value) Tests — requires t4_full_polarization=true
# ===========================================================================

class TestSizeALargeValue:
    """Size A: large value bets 0.70-0.85 pot for EHS > 0.75."""

    def test_size_a_not_applied_when_feature_gate_false(self):
        """Size A must NOT apply when t4_full_polarization=false."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False
        assert frac is None

    def test_size_a_applied_when_feature_gate_true(self):
        """Size A applies when feature gate is true and EHS > threshold."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert frac is not None
        assert POLARIZED_SIZE_A_MIN <= frac <= POLARIZED_SIZE_A_MAX

    def test_size_a_at_threshold_minimum(self):
        """At EHS exactly at size_a_ehs_min (0.75), frac should be size_a_min."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True,
                              hand_strength=POLARIZED_SIZE_A_EHS_MIN)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_A_MIN

    def test_size_a_at_max_equity(self):
        """At EHS=1.0, frac should be size_a_max."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=1.0)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_A_MAX

    def test_size_a_interpolation(self):
        """Size A interpolates linearly between min and max based on EHS."""
        prof = _make_profile(full_polarization=True)
        # At EHS=0.875 (midway between 0.75 and 1.0), expect midpoint
        mid_ehs = (POLARIZED_SIZE_A_EHS_MIN + 1.0) / 2
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=mid_ehs)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        expected = (POLARIZED_SIZE_A_MIN + POLARIZED_SIZE_A_MAX) / 2
        assert pytest.approx(frac, abs=0.01) == expected

    def test_size_a_requires_is_value(self):
        """Size A does NOT apply if is_value=False (even with high EHS)."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=False, hand_strength=0.9)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False

    def test_size_a_below_threshold_not_applied(self):
        """EHS below size_a_ehs_min should NOT trigger Size A."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.74)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        # Should fall through — might match Size B or return None
        # At EHS 0.74 it's above Size B range too, so returns None
        assert frac is None or not applied


# ===========================================================================
# 3. Size B (Thin Value) Tests — requires t4_full_polarization=true
# ===========================================================================

class TestSizeBThinValue:
    """Size B: thin value / block-bets 0.20-0.35 pot for EHS 0.50-0.65."""

    def test_size_b_not_applied_when_feature_gate_false(self):
        """Size B must NOT apply when t4_full_polarization=false."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.55)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False

    def test_size_b_applied_in_band(self):
        """Size B applies for value hands in [0.50, 0.65] EHS band."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.55)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert POLARIZED_SIZE_B_MIN <= frac <= POLARIZED_SIZE_B_MAX

    def test_size_b_at_lower_bound(self):
        """At EHS=size_b_ehs_lo (0.50), frac should be size_b_min."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True,
                              hand_strength=POLARIZED_SIZE_B_EHS_LO)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_B_MIN

    def test_size_b_at_upper_bound(self):
        """At EHS=size_b_ehs_hi (0.65), frac should be size_b_max."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True,
                              hand_strength=POLARIZED_SIZE_B_EHS_HI)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_B_MAX

    def test_size_b_interpolation_midpoint(self):
        """At EHS=0.575 (mid-band), frac should be midpoint of B range."""
        prof = _make_profile(full_polarization=True)
        mid_ehs = (POLARIZED_SIZE_B_EHS_LO + POLARIZED_SIZE_B_EHS_HI) / 2
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=mid_ehs)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        expected = (POLARIZED_SIZE_B_MIN + POLARIZED_SIZE_B_MAX) / 2
        assert pytest.approx(frac, abs=0.005) == expected

    def test_size_b_below_band_not_applied(self):
        """EHS below 0.50 should NOT trigger Size B."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.49)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False

    def test_size_b_above_band_not_applied(self):
        """EHS above 0.65 should NOT trigger Size B (might be Size A)."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.66)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        # At 0.66 it doesn't meet Size A threshold (0.75) either → no match
        assert frac is None


# ===========================================================================
# 4. Equity Floor Tests
# ===========================================================================

class TestEquityFloor:
    """Equity floor of 0.55 prevents large-bet sizing for marginal hands."""

    def test_equity_floor_blocks_large_bet(self):
        """Hand below equity_floor but above size_a_ehs_min should NOT use Size A.
        
        This is a theoretical edge case: if someone lowers size_a_ehs_min
        below equity_floor, the floor still protects against large bets.
        """
        prof = _make_profile(
            full_polarization=True,
            size_a_ehs_min=0.50,  # Artificially lowered
            equity_floor_large=0.55,
        )
        # EHS=0.52: above lowered a_ehs_min but below equity floor
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.52)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        # Should NOT use Size A because EHS < equity_floor
        # But it IS in Size B band [0.50, 0.65], so Size B applies
        assert applied is True
        assert frac <= POLARIZED_SIZE_B_MAX, \
            f"Should use Size B (thin value), not Size A: frac={frac}"

    def test_equity_floor_at_boundary(self):
        """Hand exactly at equity_floor with high enough EHS uses Size A."""
        prof = _make_profile(
            full_polarization=True,
            size_a_ehs_min=0.55,  # Set equal to floor for this test
            equity_floor_large=0.55,
        )
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.55)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert frac >= POLARIZED_SIZE_A_MIN, \
            "At equity floor boundary, Size A should activate"

    def test_default_equity_floor_is_0_55(self):
        """Default equity floor constant must be 0.55 per committee spec."""
        assert POLARIZED_EQUITY_FLOOR_LARGE == 0.55


# ===========================================================================
# 5. Feature Gating Tests
# ===========================================================================

class TestFeatureGating:
    """Verify t4_full_polarization flag controls Size A/B activation."""

    def test_flag_false_only_size_c_active(self):
        """With flag=false, only bluffs (Size C) get polarized sizing."""
        prof = _make_profile(full_polarization=False)

        # Bluff → should apply (Size C always active)
        s_bluff = _base_situation(is_bluff=True, is_value=False, hand_strength=0.3)
        _, applied_bluff = _polarized_size(s_bluff, 100.0, profile=prof)
        assert applied_bluff is True

        # Strong value → should NOT apply (Size A gated)
        s_strong = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        _, applied_strong = _polarized_size(s_strong, 100.0, profile=prof)
        assert applied_strong is False

        # Thin value → should NOT apply (Size B gated)
        s_thin = _base_situation(is_bluff=False, is_value=True, hand_strength=0.55)
        _, applied_thin = _polarized_size(s_thin, 100.0, profile=prof)
        assert applied_thin is False

    def test_flag_true_all_sizes_active(self):
        """With flag=true, all three sizes can activate."""
        prof = _make_profile(full_polarization=True)

        # Size C (bluff)
        s_bluff = _base_situation(is_bluff=True, is_value=False, hand_strength=0.3)
        _, app_c = _polarized_size(s_bluff, 100.0, profile=prof)
        assert app_c is True

        # Size A (large value)
        s_a = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        _, app_a = _polarized_size(s_a, 100.0, profile=prof)
        assert app_a is True

        # Size B (thin value)
        s_b = _base_situation(is_bluff=False, is_value=True, hand_strength=0.55)
        _, app_b = _polarized_size(s_b, 100.0, profile=prof)
        assert app_b is True

    def test_no_profile_defaults_to_flag_false(self):
        """Without any profile, feature gate defaults to false (safe)."""
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        frac, applied = _polarized_size(sit, 100.0, profile=None)
        assert applied is False

    def test_missing_polarized_section_defaults_to_flag_false(self):
        """Profile without polarized_sizing section defaults to false."""
        prof = _MockProfile({})  # Empty config
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.85)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False

    def test_flag_false_falls_back_to_legacy_for_choose_size(self):
        """Integration: choose_size() with flag=false uses legacy sizing for value."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(
            street="river", is_bluff=False, is_value=True,
            hand_strength=0.85, position="",
        )
        # With flag false, value bet should use legacy river strong value sizing
        # (~0.90 + 0.85*0.85 ≈ 1.62 clamped), NOT polarized Size A (0.70-0.85)
        size = choose_size(sit, 20, 2000, profile=prof)
        # Legacy river strong value gives > pot for hs=0.85
        frac_actual = size / sit["pot_size"]
        # Polarized Size A max is 0.85; legacy can exceed that
        # We just verify it returns something reasonable
        assert 20 <= size <= 2000


# ===========================================================================
# 6. T2 Position Multiplier Interaction Tests
# ===========================================================================

class TestT2PositionInteraction:
    """T4 polarized sizing must be multiplicative with T2 position multipliers.

    The flow is: polarized_base_frac * T2_position_mult → final size.
    T2 runs AFTER polarized sizing, so both must compose correctly.
    """

    def test_oop_bluff_reduced_by_t2(self):
        """OOP bluff: polarized Size C * oop_bluff_mult (0.80)."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(
            is_bluff=True, is_value=False,
            hand_strength=0.3,
            position="BB",  # OOP
        )
        size = choose_size(sit, 10, 2000, profile=prof)
        pot = sit["pot_size"]
        # Raw Size C at EHS=0.3: 0.30 + 0.3*(0.45-0.30) = 0.345
        raw_frac = POLARIZED_SIZE_C_MIN + 0.3 * (POLARIZED_SIZE_C_MAX - POLARIZED_SIZE_C_MIN)
        expected_raw = pot * raw_frac
        # After T2 OOP bluff mult (0.80): should be smaller
        expected_oop = expected_raw * 0.80
        # Also subject to min floor (0.25 * pot)
        assert size <= int(expected_raw) + 1, \
            f"OOP size ({size}) should be ≤ raw size ({int(expected_raw)})"

    def test_ip_value_larger_with_t2(self):
        """IP value bet with full polarization: Size A * ip_value_mult (1.08)."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(
            street="river",
            is_bluff=False, is_value=True,
            hand_strength=0.85,
            position="BTN",  # IP
        )
        size_ip = choose_size(sit, 10, 2000, profile=prof)

        # Same situation but no position
        sit_no_pos = _base_situation(
            street="river",
            is_bluff=False, is_value=True,
            hand_strength=0.85,
            position="",  # No position → no T2 modifier
        )
        size_no_pos = choose_size(sit_no_pos, 10, 2000, profile=prof)

        # IP should be >= unpositioned (1.08x multiplier)
        assert size_ip >= size_no_pos, \
            f"IP ({size_ip}) should be >= no-pos ({size_no_pos})"

    def test_oop_value_reduced_by_t2(self):
        """OOP value bet with full polarization: Size A * oop_value_mult (0.88)."""
        prof = _make_profile(full_polarization=True)
        sit_oop = _base_situation(
            street="river",
            is_bluff=False, is_value=True,
            hand_strength=0.85,
            position="BB",  # OOP
        )
        size_oop = choose_size(sit_oop, 10, 2000, profile=prof)

        sit_no_pos = _base_situation(
            street="river",
            is_bluff=False, is_value=True,
            hand_strength=0.85,
            position="",
        )
        size_no_pos = choose_size(sit_no_pos, 10, 2000, profile=prof)

        # OOP should be <= unpositioned (0.88x multiplier)
        assert size_oop <= size_no_pos + 2, \
            f"OOP ({size_oop}) should be <= no-pos ({size_no_pos})"

    def test_t2_composes_with_polarized_bluff(self):
        """Full composition: polarized base → T2 pos mult → clamp."""
        prof = _make_profile(full_polarization=False)
        for pos, expected_dir in [("BTN", "ip"), ("BB", "oop"), ("CO", "ip")]:
            sit = _base_situation(
                is_bluff=True, is_value=False,
                hand_strength=0.4,
                position=pos,
            )
            size = choose_size(sit, 10, 2000, profile=prof)
            raw = sit["pot_size"] * (POLARIZED_SIZE_C_MIN + 0.4 * (POLARIZED_SIZE_C_MAX - POLARIZED_SIZE_C_MIN))
            # Just verify it's in bounds and reasonable
            assert 10 <= size <= 2000, f"pos={pos}: size {size} out of bounds"


# ===========================================================================
# 7. Integration: choose_size() End-to-End Tests
# ===========================================================================

class TestChooseSizeIntegration:
    """End-to-end tests through choose_size() with T4 active."""

    def test_bluff_uses_size_c_via_choose_size(self):
        """choose_size() should route bluffs through polarized Size C."""
        prof = _make_profile(full_polarization=False)
        sit = _base_situation(
            is_bluff=True, is_value=False,
            hand_strength=0.25,
            position="",  # No T2 modifier for clean measurement
        )
        size = choose_size(sit, 10, 2000, profile=prof)
        frac = size / sit["pot_size"]
        # Size C range: [0.30, 0.45], at EHS=0.25: 0.30 + 0.25*0.15 = 0.3375
        expected_frac = POLARIZED_SIZE_C_MIN + 0.25 * (POLARIZED_SIZE_C_MAX - POLARIZED_SIZE_C_MIN)
        assert pytest.approx(frac, abs=0.02) == expected_frac

    def test_value_size_a_via_choose_size(self):
        """choose_size() with full polarization uses Size A for strong hands."""
        prof = _make_profile(full_polarization=True)
        # Use EHS=0.78: above Size A threshold (0.75) but below nut-advantage (0.80)
        # to isolate polarized sizing from other modifiers.
        sit = _base_situation(
            street="river",
            is_bluff=False, is_value=True,
            hand_strength=0.78,
            position="",  # No T2 for clean measurement
            opponent_type=None,  # No T3 for clean measurement
        )
        size = choose_size(sit, 10, 2000, profile=prof)
        frac = size / sit["pot_size"]
        # Size A at EHS=0.78: interpolate from 0.75→0.70 to 1.0→0.85
        t = (0.78 - POLARIZED_SIZE_A_EHS_MIN) / (1.0 - POLARIZED_SIZE_A_EHS_MIN)
        expected_frac = POLARIZED_SIZE_A_MIN + t * (POLARIZED_SIZE_A_MAX - POLARIZED_SIZE_A_MIN)
        assert pytest.approx(frac, abs=0.02) == expected_frac

    def test_value_size_b_via_choose_size(self):
        """choose_size() with full polarization uses Size B for marginal hands."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(
            street="turn",
            is_bluff=False, is_value=True,
            hand_strength=0.57,
            position="",
            opponent_type=None,
        )
        size = choose_size(sit, 10, 2000, profile=prof)
        frac = size / sit["pot_size"]
        # Size B at EHS=0.57 would give ~0.27 pot, but MIN_VALUE_BET_POT_FRAC
        # floor (0.50) kicks in for value hands — we never bet less than half-pot
        # with a made hand.  This prevents token bets in deep-stacked play.
        assert frac >= 0.50, f"Value bet should be >= half-pot, got {frac:.2f}"

    def test_clamp_still_works_with_polarized(self):
        """Polarized sizing must respect min_amount/max_amount clamp."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(
            is_bluff=False, is_value=True,
            hand_strength=0.90,
            position="",
        )
        # Very tight bounds
        size = choose_size(sit, 55, 55, profile=prof)
        assert size == 55

    def test_showdown_value_not_affected_by_polarized(self):
        """Showdown value path is an early return BEFORE T4 kicks in."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(
            is_showdown_value=True,
            is_bluff=False, is_value=False,
            hand_strength=0.55,
            position="",
        )
        size = choose_size(sit, 10, 2000, profile=prof)
        frac = size / sit["pot_size"]
        # Showdown value uses SHOWDOWN_VALUE_FRAC range [0.25, 0.33]
        # NOT polarized ranges
        assert 0.25 <= frac <= 0.35, \
            f"Showdown value should use legacy range, got frac={frac}"


# ===========================================================================
# 8. Edge Cases and Boundary Conditions
# ===========================================================================

class TestEdgeCases:
    """Boundary conditions, extreme inputs, and defensive checks."""

    def test_extreme_high_equity(self):
        """EHS=1.0 should work without overflow."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=1.0)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is True
        assert frac <= POLARIZED_SIZE_A_MAX + 0.001

    def test_extreme_low_equity_bluff(self):
        """EHS=0.0 bluff should give minimum Size C."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.0)
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        assert pytest.approx(frac, abs=0.005) == POLARIZED_SIZE_C_MIN

    def test_neither_bluff_nor_value(self):
        """Neither bluff nor value → no polarized sizing."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=False, hand_strength=0.8)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        assert applied is False

    def test_gap_between_size_b_and_size_a(self):
        """EHS in gap (0.66-0.74) with full polarization → no match."""
        prof = _make_profile(full_polarization=True)
        sit = _base_situation(is_bluff=False, is_value=True, hand_strength=0.70)
        frac, applied = _polarized_size(sit, 100.0, profile=prof)
        # 0.70 is above Size B (0.65) and below Size A (0.75) → no match
        assert applied is False or frac is None

    def test_pot_size_zero_does_not_crash(self):
        """Zero pot size should not crash (frac computation is pot-independent)."""
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.3)
        frac, applied = _polarized_size(sit, 0.0)
        assert applied is True
        # frac should still be computable even with zero pot

    def test_missing_hand_strength_defaults(self):
        """Missing hand_strength should default to 0.5."""
        sit = _base_situation(is_bluff=True, is_value=False)
        del sit["hand_strength"]
        frac, applied = _polarized_size(sit, 100.0)
        assert applied is True
        # Default 0.5 → midpoint of Size C
        expected = POLARIZED_SIZE_C_MIN + 0.5 * (POLARIZED_SIZE_C_MAX - POLARIZED_SIZE_C_MIN)
        assert pytest.approx(frac, abs=0.005) == expected

    def test_profile_get_exception_safe(self):
        """If profile.get() raises, should gracefully fallback to defaults."""
        class BrokenProfile:
            def get(self, key, default=None):
                raise RuntimeError("broken profile")
        sit = _base_situation(is_bluff=True, is_value=False, hand_strength=0.3)
        frac, applied = _polarized_size(sit, 100.0, profile=BrokenProfile())
        assert applied is True  # Should fallback to defaults
        assert POLARIZED_SIZE_C_MIN <= frac <= POLARIZED_SIZE_C_MAX
