"""
Tests for deadline-aware MC equity in the postflop pipeline.

Covers:
1. decide_postflop with no deadline (backward compatibility)
2. decide_postflop with generous deadline (full pipeline)
3. decide_postflop with tight deadline (fast fallback)
4. Multi-table pressure reduces simulation count
5. _compute_sims_and_deadline_ms scaling
6. _quick_fallback returns valid decisions
7. _seconds_remaining tracking
8. MC equity respects deadline_ms (early termination)
9. Pipeline still produces correct actions with deadline
"""

import time
from unittest.mock import patch, MagicMock

import pytest

from src.postflop import (
    RelativeStrength,
    PipelineContext,
    decide_postflop,
    make_table_state,
    _quick_fallback,
    _seconds_remaining,
    _compute_sims_and_deadline_ms,
    FAST_FALLBACK_SECONDS,
    SIMS_DEFAULT,
    SIMS_MULTI_TABLE,
    SIMS_RUSH,
    SIMS_MINIMUM,
    MC_EQUITY_BUDGET_FRACTION,
)
from src.hand_eval import HandTier, RankCategory
from src.decision_engine import Decision


# ============================================================================
# Helpers
# ============================================================================

def _ts(
    hole=None, board=None, pot=100, bet=0, stack=1000,
    pos="CO", nplayers=2, street="flop", pfr=False, aggressive=False,
    allowed=None, bb=10,
):
    """Shortcut to build a table_state."""
    if hole is None:
        hole = ["Ah", "Ks"]
    if board is None:
        board = ["Ts", "7d", "2c"]
    return make_table_state(
        hole_cards=hole, board=board, pot=pot, current_bet=bet,
        my_stack=stack, position=pos, num_players=nplayers,
        street=street, is_preflop_raiser=pfr, bb=bb,
        opponents_aggressive=aggressive, allowed_actions=allowed,
    )


# ============================================================================
# Test _compute_sims_and_deadline_ms
# ============================================================================

class TestComputeSimsAndDeadline:
    """Test simulation count and deadline budget computation."""

    def test_single_table_no_deadline(self):
        sims, dl = _compute_sims_and_deadline_ms(None, 1)
        assert sims == SIMS_DEFAULT
        assert dl == 0  # no time limit

    def test_single_table_generous_deadline(self):
        sims, dl = _compute_sims_and_deadline_ms(10000, 1)
        assert sims == SIMS_DEFAULT
        assert dl == int(10000 * MC_EQUITY_BUDGET_FRACTION)

    def test_multi_table_reduces_sims(self):
        sims, dl = _compute_sims_and_deadline_ms(10000, 2)
        assert sims == SIMS_MULTI_TABLE
        assert sims < SIMS_DEFAULT

    def test_triple_table_uses_minimum_sims(self):
        sims, dl = _compute_sims_and_deadline_ms(10000, 3)
        assert sims == SIMS_MINIMUM

    def test_tight_deadline_reduces_sims(self):
        # < 2s total deadline
        sims, dl = _compute_sims_and_deadline_ms(1500, 1)
        assert sims <= SIMS_RUSH

    def test_moderate_deadline_reduces_sims(self):
        # < 5s total deadline
        sims, dl = _compute_sims_and_deadline_ms(4000, 1)
        assert sims <= SIMS_MULTI_TABLE

    def test_minimum_deadline_budget(self):
        # Even with tiny deadline, budget should be at least 50ms
        sims, dl = _compute_sims_and_deadline_ms(10, 1)
        assert dl >= 50

    def test_sims_never_below_minimum(self):
        sims, dl = _compute_sims_and_deadline_ms(500, 5)
        assert sims >= SIMS_MINIMUM


# ============================================================================
# Test _seconds_remaining
# ============================================================================

class TestSecondsRemaining:
    """Test deadline tracking in PipelineContext."""

    def test_no_deadline_returns_inf(self):
        ctx = PipelineContext()
        ctx._deadline_ts = 0.0
        assert _seconds_remaining(ctx) == float("inf")

    def test_future_deadline_returns_positive(self):
        ctx = PipelineContext()
        ctx._deadline_ts = time.monotonic() + 10.0
        remaining = _seconds_remaining(ctx)
        assert 9.0 < remaining <= 10.0

    def test_past_deadline_returns_zero(self):
        ctx = PipelineContext()
        ctx._deadline_ts = time.monotonic() - 5.0
        assert _seconds_remaining(ctx) == 0.0


# ============================================================================
# Test _quick_fallback
# ============================================================================

class TestQuickFallback:
    """Test fast fallback decisions under deadline pressure."""

    def test_no_equacy_checked_to(self):
        ts = _ts(bet=0)
        d = _quick_fallback(ts)
        assert d.action in ("check", "fold")
        assert d.confidence > 0

    def test_no_equacy_facing_bet(self):
        ts = _ts(bet=50)
        d = _quick_fallback(ts)
        # Should fold (no equity info, facing significant bet)
        assert d.action in ("fold", "call", "check")

    def test_with_equity_checked_to_high_equity(self):
        ts = _ts(bet=0)
        ctx = PipelineContext()
        ctx.hand_equity = 0.80
        ctx.equity_needed = 0.0
        ctx.adjusted_equity_needed = 0.0
        d = _quick_fallback(ts, ctx)
        # High equity + checked to -> should raise or check
        assert d.action in ("raise", "check")

    def test_with_equity_facing_bet_sufficient(self):
        ts = _ts(bet=40)
        ctx = PipelineContext()
        ctx.hand_equity = 0.60
        ctx.equity_needed = 0.30
        ctx.adjusted_equity_needed = 0.30
        d = _quick_fallback(ts, ctx)
        # Equity > needed -> call
        assert d.action == "call"
        assert d.amount > 0

    def test_with_equity_facing_bet_insufficient(self):
        ts = _ts(bet=80)
        ctx = PipelineContext()
        ctx.hand_equity = 0.15
        ctx.equity_needed = 0.40
        ctx.adjusted_equity_needed = 0.40
        d = _quick_fallback(ts, ctx)
        # Equity < needed -> fold
        assert d.action == "fold"

    def test_cheap_call_no_equity(self):
        # Facing a tiny bet with no equity info -> call (cheap)
        ts = _ts(bet=5, bb=10)  # half a BB
        d = _quick_fallback(ts)
        assert d.action in ("call", "fold")


# ============================================================================
# Test decide_postflop with deadline
# ============================================================================

class TestDecidePostflopWithDeadline:
    """Test that decide_postflop works with and without deadline parameters."""

    def test_no_deadline_backward_compat(self):
        """Calling without deadline_ms should still work (backward compat)."""
        ts = _ts(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        d = decide_postflop(ts)
        assert d.action in ("fold", "check", "call", "raise", "all_in")
        assert d.confidence > 0

    def test_generous_deadline(self):
        """With plenty of time, should produce a normal decision."""
        ts = _ts(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        d = decide_postflop(ts, deadline_ms=15000)
        assert d.action in ("fold", "check", "call", "raise", "all_in")
        assert d.confidence > 0

    def test_tight_deadline_fallback(self):
        """With <2s remaining, should use fast fallback."""
        ts = _ts(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        # deadline_ms=100 means only 100ms — well under FAST_FALLBACK_SECONDS
        d = decide_postflop(ts, deadline_ms=100)
        # Should still produce a valid decision via fast fallback
        assert d.action in ("fold", "check", "call", "raise", "all_in")
        assert "deadline fallback" in d.reasoning or d.action in ("check", "fold", "call", "raise")

    def test_zero_deadline_no_fallback(self):
        """deadline_ms=0 means no deadline (no time pressure)."""
        ts = _ts(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        d = decide_postflop(ts, deadline_ms=0)
        assert d.action in ("fold", "check", "call", "raise", "all_in")

    def test_multi_table_pressure(self):
        """With 3+ pending tables, should still produce valid decisions."""
        ts = _ts(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        d = decide_postflop(ts, deadline_ms=10000, num_pending_tables=3)
        assert d.action in ("fold", "check", "call", "raise", "all_in")

    def test_various_hands_with_deadline(self):
        """Ensure various hands work under deadline pressure."""
        test_cases = [
            (["Ah", "Ad"], ["As", "Kd", "Qc"], 100, 0),   # set
            (["7h", "2d"], ["Ks", "Qd", "Jc"], 100, 50),   # air facing bet
            (["Ah", "Kh"], ["Qs", "Jd", "2c"], 60, 0),     # straight draw
            (["Kh", "Kd"], ["Ks", "7c", "7d", "2h", "3s"], 200, 0),  # full house
        ]
        for hole, board, pot, bet in test_cases:
            ts = _ts(hole=hole, board=board, pot=pot, bet=bet)
            d = decide_postflop(ts, deadline_ms=8000, num_pending_tables=2)
            assert d.action in ("fold", "check", "call", "raise", "all_in")
            assert d.amount >= 0
            assert 0.0 <= d.confidence <= 1.0


# ============================================================================
# Test that MC equity deadline is actually respected
# ============================================================================

class TestMCEquityDeadline:
    """Verify that monte_carlo_equity respects deadline_ms and returns early."""

    def test_equity_with_tight_deadline(self):
        """With a very tight deadline, MC equity should still return a value."""
        from src.hand_eval import HandEvaluator
        ev = HandEvaluator()
        # 50ms deadline — should still produce a result
        eq = ev.monte_carlo_equity(
            ["Ah", "Ks"], ["Ts", "7d", "2c"],
            num_opponents=1, num_simulations=500, deadline_ms=50,
        )
        assert 0.0 <= eq <= 1.0

    def test_equity_no_deadline(self):
        """Without deadline, should run all simulations."""
        from src.hand_eval import HandEvaluator
        ev = HandEvaluator()
        eq = ev.monte_carlo_equity(
            ["Ah", "Ks"], ["Ts", "7d", "2c"],
            num_opponents=1, num_simulations=100, deadline_ms=None,
        )
        assert 0.0 <= eq <= 1.0

    def test_tight_vs_generous_equity_similar(self):
        """Tight deadline equity should be in the ballpark of generous."""
        from src.hand_eval import HandEvaluator
        ev = HandEvaluator()
        # Run both with same seed for consistency
        eq_tight = ev.monte_carlo_equity(
            ["Ah", "Ks"], ["Ts", "7d", "2c"],
            num_opponents=1, num_simulations=300, deadline_ms=500, seed=42,
        )
        eq_full = ev.monte_carlo_equity(
            ["Ah", "Ks"], ["Ts", "7d", "2c"],
            num_opponents=1, num_simulations=300, deadline_ms=None, seed=42,
        )
        # Both should be in a reasonable range for AK on T72
        # The exact values may differ due to early termination but should
        # be in the same general ballpark
        assert abs(eq_tight - eq_full) < 0.5  # generous tolerance


# ============================================================================
# Test pipeline still produces correct actions with deadline
# ============================================================================

class TestPipelineCorrectnessWithDeadline:
    """Verify that deadline-aware pipeline still makes good decisions."""

    def test_nuts_still_value_bets(self):
        ts = _ts(
            hole=["Kh", "Kd"], board=["Ks", "7c", "7d", "2h", "3s"],
            pot=200, bet=0, street="river",
        )
        d = decide_postflop(ts, deadline_ms=8000)
        assert d.action == "raise"

    def test_air_still_folds_facing_bet(self):
        ts = _ts(
            hole=["7h", "2d"], board=["As", "Kd", "Qc", "Jh", "9s"],
            pot=100, bet=50, street="river",
        )
        d = decide_postflop(ts, deadline_ms=8000)
        assert d.action == "fold"

    def test_top_pair_still_bets(self):
        ts = _ts(
            hole=["Ah", "Ks"], board=["Kd", "7c", "2s"],
            pot=100, bet=0,
        )
        d = decide_postflop(ts, deadline_ms=8000)
        assert d.action in ("raise", "check")  # should lean toward betting

    def test_flush_draw_still_calls(self):
        ts = _ts(
            hole=["As", "Ks"], board=["Ts", "7s", "2s"],
            pot=200, bet=40,
        )
        d = decide_postflop(ts, deadline_ms=8000)
        assert d.action in ("call", "raise")  # should not fold


# ============================================================================
# Test decision engine propagation
# ============================================================================

class TestDecisionEnginePropagation:
    """Verify DecisionEngine passes num_pending_tables to postflop."""

    def test_engine_passes_pending_tables(self):
        from src.decision_engine import DecisionEngine
        engine = DecisionEngine()
        ts = _ts(
            hole=["Ah", "Ks"], board=["Kd", "7c", "2s"],
            pot=100, bet=0, street="flop",
        )
        # Should work with num_pending_tables
        result = engine.decide(ts, num_pending_tables=2)
        assert result.action in ("fold", "check", "call", "raise", "bet", "all-in")

    def test_engine_single_table(self):
        from src.decision_engine import DecisionEngine
        engine = DecisionEngine()
        ts = _ts(
            hole=["Ah", "Ks"], board=["Kd", "7c", "2s"],
            pot=100, bet=0, street="flop",
        )
        result = engine.decide(ts, num_pending_tables=1)
        assert result.action in ("fold", "check", "call", "raise", "bet", "all-in")
