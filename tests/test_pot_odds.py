"""Tests for pot_odds module."""

import math

import pytest

from src.pot_odds import (
    Commitment,
    calculate_pot_odds,
    calculate_spr,
    equity_needed,
    implied_odds_adjustment,
    spr_commitment_threshold,
)


# ---------------------------------------------------------------------------
# calculate_pot_odds
# ---------------------------------------------------------------------------

class TestCalculatePotOdds:

    def test_basic_ratio(self):
        """pot=300, to_call=100 → 3.0:1"""
        assert calculate_pot_odds(300, 100) == 3.0

    def test_even_money(self):
        """pot=100, to_call=100 → 1.0:1"""
        assert calculate_pot_odds(100, 100) == 1.0

    def test_small_pot_large_call(self):
        """pot=50, to_call=100 → 0.5:1"""
        assert calculate_pot_odds(50, 100) == 0.5

    def test_large_pot_small_call(self):
        """pot=1000, to_call=50 → 20.0:1"""
        assert calculate_pot_odds(1000, 50) == 20.0

    def test_zero_call_raises(self):
        with pytest.raises(ValueError):
            calculate_pot_odds(100, 0)

    def test_negative_call_raises(self):
        with pytest.raises(ValueError):
            calculate_pot_odds(100, -10)


# ---------------------------------------------------------------------------
# equity_needed
# ---------------------------------------------------------------------------

class TestEquityNeeded:

    def test_basic(self):
        """pot=300, to_call=100 → 100/400 = 0.25"""
        assert equity_needed(300, 100) == pytest.approx(0.25)

    def test_even_money(self):
        """pot=100, to_call=100 → 100/200 = 0.50"""
        assert equity_needed(100, 100) == pytest.approx(0.50)

    def test_large_pot(self):
        """pot=900, to_call=100 → 100/1000 = 0.10"""
        assert equity_needed(900, 100) == pytest.approx(0.10)

    def test_small_pot(self):
        """pot=50, to_call=100 → 100/150 ≈ 0.667"""
        assert equity_needed(50, 100) == pytest.approx(0.6667, abs=0.001)

    def test_zero_call_raises(self):
        with pytest.raises(ValueError):
            equity_needed(100, 0)

    def test_negative_pot_raises(self):
        with pytest.raises(ValueError):
            equity_needed(-10, 100)

    def test_consistency_with_pot_odds(self):
        """equity_needed = 1 / (pot_odds + 1)"""
        pot, to_call = 300, 100
        ratio = calculate_pot_odds(pot, to_call)
        eq = equity_needed(pot, to_call)
        assert eq == pytest.approx(1 / (ratio + 1))


# ---------------------------------------------------------------------------
# implied_odds_adjustment
# ---------------------------------------------------------------------------

class TestImpliedOddsAdjustment:

    def test_no_implied_odds(self):
        """Zero estimated winnings → no adjustment."""
        base = 0.25
        result = implied_odds_adjustment(base, 500, 300, 0)
        assert result == base

    def test_positive_implied_reduces_equity(self):
        """Expected future winnings should reduce equity needed."""
        base = 0.25
        result = implied_odds_adjustment(base, 500, 300, 300)
        assert result < base

    def test_large_implied_significantly_reduces(self):
        """Large implied winnings → much less equity needed."""
        base = 0.33
        result = implied_odds_adjustment(base, 1000, 100, 900)
        # adjustment_factor = 100 / (100 + 900) = 0.1
        # adjusted = 0.33 * 0.1 = 0.033
        assert result < 0.05

    def test_clamped_to_zero(self):
        """Result should never go below 0."""
        result = implied_odds_adjustment(0.01, 1000, 100, 10000)
        assert result >= 0.0

    def test_clamped_to_one(self):
        """Result should never exceed 1."""
        result = implied_odds_adjustment(0.99, 100, 100, 0)
        assert result <= 1.0

    def test_zero_stack_no_adjustment(self):
        """No stack behind → can't realize implied odds."""
        base = 0.25
        result = implied_odds_adjustment(base, 0, 300, 300)
        assert result == base


# ---------------------------------------------------------------------------
# calculate_spr
# ---------------------------------------------------------------------------

class TestCalculateSPR:

    def test_basic(self):
        """stack=300, pot=100 → SPR=3.0"""
        assert calculate_spr(300, 100) == 3.0

    def test_deep_stacked(self):
        """stack=1000, pot=50 → SPR=20.0"""
        assert calculate_spr(1000, 50) == 20.0

    def test_short_stacked(self):
        """stack=30, pot=100 → SPR=0.3"""
        assert calculate_spr(30, 100) == pytest.approx(0.3)

    def test_zero_pot(self):
        """No pot → SPR = inf."""
        assert calculate_spr(100, 0) == float("inf")

    def test_equal_stack_pot(self):
        """stack=100, pot=100 → SPR=1.0"""
        assert calculate_spr(100, 100) == 1.0


# ---------------------------------------------------------------------------
# spr_commitment_threshold
# ---------------------------------------------------------------------------

class TestSPRCommitment:

    # --- Low SPR (0-6) ---
    def test_low_spr_strong_hand_committed(self):
        """SPR=4, top pair (0.65) → COMMITTED."""
        assert spr_commitment_threshold(4, 0.65) == Commitment.COMMITTED

    def test_low_spr_moderate_hand_committed(self):
        """SPR=3, any pair (0.50) → COMMITTED."""
        assert spr_commitment_threshold(3, 0.50) == Commitment.COMMITTED

    def test_low_spr_weak_hand_marginal(self):
        """SPR=5, weak (0.40) → MARGINAL."""
        assert spr_commitment_threshold(5, 0.40) == Commitment.MARGINAL

    def test_low_spr_very_weak_not_committed(self):
        """SPR=4, nothing (0.20) → NOT_COMMITTED."""
        assert spr_commitment_threshold(4, 0.20) == Commitment.NOT_COMMITTED

    # --- Medium SPR (6-13) ---
    def test_mid_spr_two_pair_committed(self):
        """SPR=10, two pair (0.75) → COMMITTED."""
        assert spr_commitment_threshold(10, 0.75) == Commitment.COMMITTED

    def test_mid_spr_top_pair_marginal(self):
        """SPR=8, top pair (0.65) → MARGINAL."""
        assert spr_commitment_threshold(8, 0.65) == Commitment.MARGINAL

    def test_mid_spr_weak_pair_not_committed(self):
        """SPR=10, weak pair (0.50) → NOT_COMMITTED."""
        assert spr_commitment_threshold(10, 0.50) == Commitment.NOT_COMMITTED

    # --- High SPR (13+) ---
    def test_high_spr_flush_committed(self):
        """SPR=20, flush (0.90) → COMMITTED."""
        assert spr_commitment_threshold(20, 0.90) == Commitment.COMMITTED

    def test_high_spr_two_pair_marginal(self):
        """SPR=15, two pair (0.75) → MARGINAL."""
        assert spr_commitment_threshold(15, 0.75) == Commitment.MARGINAL

    def test_high_spr_top_pair_not_committed(self):
        """SPR=20, top pair (0.65) → NOT_COMMITTED."""
        assert spr_commitment_threshold(20, 0.65) == Commitment.NOT_COMMITTED

    # --- Boundary values ---
    def test_spr_boundary_6(self):
        """SPR=6 exactly → low SPR rules."""
        # At SPR=6, 0.50 → COMMITTED (low zone)
        assert spr_commitment_threshold(6, 0.50) == Commitment.COMMITTED

    def test_spr_boundary_13(self):
        """SPR=13 exactly → mid SPR rules."""
        assert spr_commitment_threshold(13, 0.75) == Commitment.COMMITTED

    def test_zero_spr(self):
        """SPR=0 → low zone, even weak hand committed."""
        assert spr_commitment_threshold(0, 0.50) == Commitment.COMMITTED

    def test_negative_spr_raises(self):
        with pytest.raises(ValueError):
            spr_commitment_threshold(-1, 0.5)

    def test_hand_strength_out_of_range(self):
        with pytest.raises(ValueError):
            spr_commitment_threshold(5, 1.5)
        with pytest.raises(ValueError):
            spr_commitment_threshold(5, -0.1)
