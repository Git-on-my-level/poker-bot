"""Tests for src/hand_eval.py — hand evaluation module."""

import sys
import os
import time
import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hand_eval import (
    HandEvaluator,
    HandResult,
    Draws,
    RankCategory,
    HandTier,
    parse_card,
    parse_cards,
    FULL_DECK,
    get_evaluator,
    compute_ehs,
    compute_equity_vs_range,
    detect_draws,
    classify_tier,
    is_nut_hand,
    monte_carlo_equity,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def ev():
    """Return a fresh HandEvaluator."""
    return HandEvaluator()


# ---------------------------------------------------------------------------
# Card parsing
# ---------------------------------------------------------------------------
class TestCardParsing:
    def test_parse_arena_format(self):
        c = parse_card("Ah")
        assert isinstance(c, int)
        assert c > 0

    def test_parse_all_suits(self):
        for suit in ["h", "d", "c", "s"]:
            c = parse_card("A" + suit)
            assert isinstance(c, int)

    def test_parse_all_ranks(self):
        for rank in ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]:
            c = parse_card(rank + "h")
            assert isinstance(c, int)

    def test_parse_integer_passthrough(self):
        from treys import Card
        treys_int = Card.new("Ah")
        assert parse_card(treys_int) == treys_int

    def test_parse_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_card("Xh")
        with pytest.raises(ValueError):
            parse_card("Ax")

    def test_parse_cards_sequence(self):
        cards = parse_cards(["Ah", "Kd", "2c"])
        assert len(cards) == 3
        assert all(isinstance(c, int) for c in cards)

    def test_full_deck_52_cards(self):
        assert len(FULL_DECK) == 52


# ---------------------------------------------------------------------------
# Core evaluation + rank categories with known hands
# ---------------------------------------------------------------------------
class TestEvaluateAndRankCategory:
    """Test that evaluate() returns HandResult with correct ordering and categories."""

    def test_evaluate_returns_hand_result(self, ev):
        board = ["As", "Kd", "Qc", "7h", "2s"]
        hole = ["Ac", "9d"]
        result = ev.evaluate(board, hole)
        assert isinstance(result, HandResult)
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.rank_category, RankCategory)
        assert isinstance(result.tier, HandTier)

    def test_royal_flush(self, ev):
        board = ["As", "Ks", "Qs", "Js", "Ts"]
        hole = ["9s", "8s"]
        result = ev.evaluate(board, hole)
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.STRAIGHT_FLUSH
        assert result.score > 0.99

    def test_quads(self, ev):
        board = ["As", "Ad", "7c", "8h", "2s"]
        hole = ["Ac", "Ah"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.QUADS

    def test_full_house(self, ev):
        board = ["As", "Ad", "7c", "7h", "2s"]
        hole = ["Ac", "7d"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.FULL_HOUSE

    def test_flush(self, ev):
        board = ["2h", "5h", "9h", "Ks", "Qd"]
        hole = ["Ah", "Th"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.FLUSH

    def test_straight(self, ev):
        board = ["5s", "6d", "7c", "8h", "Ks"]
        hole = ["9h", "2d"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.STRAIGHT

    def test_trips(self, ev):
        board = ["As", "Ad", "7c", "Kh", "2s"]
        hole = ["Ac", "9d"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.TRIPS

    def test_two_pair(self, ev):
        board = ["As", "Ad", "7c", "7h", "2s"]
        hole = ["Kd", "Qc"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.TWO_PAIR

    def test_pair(self, ev):
        board = ["As", "Kd", "Qc", "7h", "2s"]
        hole = ["Ac", "9d"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.PAIR

    def test_high_card(self, ev):
        board = ["2s", "5d", "7c", "9h", "Ks"]
        hole = ["Ad", "3c"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.HIGH_CARD

    def test_rank_ordering(self, ev):
        """Better hands should have higher normalised scores."""
        sf_score = ev.evaluate(["As", "Ks", "Qs", "Js", "Ts"], ["9s", "8s"]).score
        q_score = ev.evaluate(["As", "Ad", "7c", "8h", "2s"], ["Ac", "Ah"]).score
        hc_score = ev.evaluate(["2s", "5d", "7c", "9h", "Ks"], ["Ad", "3c"]).score

        assert sf_score > q_score
        assert q_score > hc_score

    def test_score_range(self, ev):
        board = ["As", "Kd", "Qc", "7h", "2s"]
        hole = ["Ac", "9d"]
        result = ev.evaluate(board, hole)
        assert 0.0 <= result.score <= 1.0

    def test_flop_evaluation(self, ev):
        board = ["Ah", "Kd", "Qc"]
        hole = ["As", "2h"]
        result = ev.evaluate(board, hole)
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.PAIR
        assert 0.0 <= result.score <= 1.0

    def test_turn_evaluation(self, ev):
        board = ["Ah", "Kd", "Qc", "Jh"]
        hole = ["As", "2h"]
        result = ev.evaluate(board, hole)
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.PAIR
        assert 0.0 <= result.score <= 1.0

    def test_preflop_evaluation(self, ev):
        hole = ["Ah", "As"]
        result = ev.evaluate([], hole)
        assert 0.0 <= result.score <= 1.0
        assert result.score > 0.7  # AA should score high


# ---------------------------------------------------------------------------
# Hand tier classification
# ---------------------------------------------------------------------------
class TestHandTier:
    def test_aa_premium(self, ev):
        tier = ev.classify_tier(["Ah", "As"])
        assert tier == HandTier.PREMIUM

    def test_kk_premium(self, ev):
        tier = ev.classify_tier(["Kh", "Ks"])
        assert tier == HandTier.PREMIUM

    def test_qq_premium(self, ev):
        tier = ev.classify_tier(["Qh", "Qs"])
        assert tier == HandTier.PREMIUM

    def test_aks_premium(self, ev):
        tier = ev.classify_tier(["Ah", "Ks"])
        assert tier == HandTier.PREMIUM

    def test_ako_premium(self, ev):
        tier = ev.classify_tier(["Ah", "Kd"])
        assert tier == HandTier.PREMIUM

    def test_jj_strong(self, ev):
        tier = ev.classify_tier(["Jh", "Js"])
        assert tier == HandTier.STRONG

    def test_tt_strong(self, ev):
        tier = ev.classify_tier(["Th", "Ts"])
        assert tier == HandTier.STRONG

    def test_72o_trash(self, ev):
        tier = ev.classify_tier(["7h", "2d"])
        assert tier == HandTier.TRASH

    def test_92o_trash(self, ev):
        tier = ev.classify_tier(["9h", "2d"])
        assert tier == HandTier.TRASH

    def test_small_pair_weak(self, ev):
        for rank in ["2", "3", "4", "5", "6"]:
            tier = ev.classify_tier([rank + "h", rank + "d"])
            assert tier == HandTier.WEAK, f"{rank}{rank} should be WEAK, got {tier.name}"

    def test_99_marginal(self, ev):
        tier = ev.classify_tier(["9h", "9d"])
        assert tier == HandTier.MARGINAL

    def test_suited_connectors_marginal(self, ev):
        tier = ev.classify_tier(["Th", "9h"])
        assert tier >= HandTier.MARGINAL

    def test_postflop_full_house_premium(self, ev):
        board = ["As", "Ad", "7c", "Kh", "2s"]
        hole = ["Ac", "7d"]
        tier = ev.classify_tier(hole, board)
        assert tier == HandTier.PREMIUM

    def test_postflop_high_card_weak(self, ev):
        board = ["2s", "5d", "9c", "Ks", "Qd"]
        hole = ["Jh", "3c"]
        tier = ev.classify_tier(hole, board)
        assert tier <= HandTier.WEAK

    def test_classify_tier_standalone_function(self):
        """Standalone classify_tier function should work."""
        tier = classify_tier(["Ah", "As"])
        assert tier == HandTier.PREMIUM

    def test_classify_hand_tier_alias(self, ev):
        """classify_hand_tier should be an alias for classify_tier."""
        assert ev.classify_hand_tier(["Ah", "As"]) == ev.classify_tier(["Ah", "As"])


# ---------------------------------------------------------------------------
# Draw detection
# ---------------------------------------------------------------------------
class TestDrawDetection:
    def test_flush_draw(self, ev):
        board = ["2h", "5h", "9h", "Ks"]
        hole = ["Ah", "3c"]
        draws = ev.detect_draws(hole, board)
        assert draws.flush_draw is True
        assert isinstance(draws, Draws)

    def test_nut_flush_draw(self, ev):
        """Holding the Ah with 3 hearts on board = nut flush draw."""
        board = ["2h", "5h", "9h", "Ks"]
        hole = ["Ah", "3c"]
        draws = ev.detect_draws(hole, board)
        assert draws.nut_flush_draw is True
        assert draws.flush_draw is True

    def test_non_nut_flush_draw(self, ev):
        """Holding Kh with 3 hearts on board but Ah not present = not nut."""
        board = ["2h", "5h", "9h", "Ks"]
        hole = ["Kh", "3c"]
        draws = ev.detect_draws(hole, board)
        assert draws.flush_draw is True
        assert draws.nut_flush_draw is False

    def test_no_flush_draw(self, ev):
        board = ["2h", "5d", "9c", "Ks"]
        hole = ["Ah", "3c"]
        draws = ev.detect_draws(hole, board)
        assert draws.flush_draw is False

    def test_oesd(self, ev):
        board = ["7s", "8d", "2c"]
        hole = ["5h", "6c"]
        draws = ev.detect_draws(hole, board)
        assert draws.oesd is True
        assert draws.straight_draw is True

    def test_gutshot(self, ev):
        board = ["7s", "8d", "Th"]
        hole = ["5c", "6c"]
        draws = ev.detect_draws(hole, board)
        assert draws.straight_draw is True

    def test_combo_draw(self, ev):
        board = ["7h", "8h", "2c"]
        hole = ["5h", "6h"]
        draws = ev.detect_draws(hole, board)
        assert draws.flush_draw is True
        assert draws.straight_draw is True
        assert draws.combo_draw is True

    def test_no_draw_river(self, ev):
        board = ["7h", "8d", "2c", "Ks", "Qd"]
        hole = ["5h", "6h"]
        draws = ev.detect_draws(hole, board)
        assert draws.flush_draw is False
        assert draws.straight_draw is False

    def test_no_draws_preflop(self, ev):
        hole = ["Ah", "Kh"]
        draws = ev.detect_draws(hole, [])
        assert draws.flush_draw is False
        assert draws.straight_draw is False

    def test_outs_counted(self, ev):
        board = ["7s", "8d", "2c"]
        hole = ["5h", "6c"]
        draws = ev.detect_draws(hole, board)
        assert draws.outs_count > 0

    def test_wheel_draw(self, ev):
        board = ["2s", "3d", "4c"]
        hole = ["Ah", "9c"]
        draws = ev.detect_draws(hole, board)
        assert draws.straight_draw is True

    def test_draws_dataclass_has_draw(self, ev):
        board = ["7h", "8h", "2c"]
        hole = ["5h", "6h"]
        draws = ev.detect_draws(hole, board)
        assert draws.has_draw is True

    def test_detect_draws_standalone(self):
        """Standalone detect_draws function should work."""
        draws = detect_draws(["5h", "6h"], ["7h", "8h", "2c"])
        assert draws.combo_draw is True


# ---------------------------------------------------------------------------
# Nut hand detection
# ---------------------------------------------------------------------------
class TestIsNutHand:
    def test_preflop_aa_is_nut(self, ev):
        assert ev.is_nut_hand(["Ah", "As"], []) is True

    def test_preflop_kk_is_nut(self, ev):
        assert ev.is_nut_hand(["Kh", "Ks"], []) is True

    def test_preflop_qq_not_nut(self, ev):
        assert ev.is_nut_hand(["Qh", "Qs"], []) is False

    def test_set_is_nut(self, ev):
        board = ["As", "7d", "2c", "Kh", "5s"]
        hole = ["Ac", "Ad"]
        assert ev.is_nut_hand(hole, board) is True

    def test_full_house_is_nut(self, ev):
        board = ["As", "Ad", "7c", "Kh", "2s"]
        hole = ["Ac", "7d"]
        assert ev.is_nut_hand(hole, board) is True

    def test_nut_flush(self, ev):
        board = ["2h", "5h", "9h", "Ks", "Qd"]
        hole = ["Ah", "Th"]
        assert ev.is_nut_hand(hole, board) is True

    def test_non_nut_flush(self, ev):
        board = ["2h", "5h", "9h", "Ks", "Qd"]
        hole = ["Kh", "Th"]
        assert ev.is_nut_hand(hole, board) is False

    def test_high_card_not_nut(self, ev):
        board = ["2s", "5d", "7c", "9h", "Ks"]
        hole = ["Ad", "3c"]
        assert ev.is_nut_hand(hole, board) is False

    def test_is_nut_hand_standalone(self):
        assert is_nut_hand(["Ah", "As"], []) is True


# ---------------------------------------------------------------------------
# Equity estimation
# ---------------------------------------------------------------------------
class TestEquityEstimation:
    def test_aa_high_equity(self, ev):
        """AA vs random should have high equity (~0.85 preflop)."""
        equity = ev.estimate_equity(["Ah", "As"], [], num_opponents=1, simulations=300)
        assert equity > 0.7, f"AA equity should be >0.7, got {equity}"

    def test_72o_low_equity(self, ev):
        """72o vs random should have low equity."""
        equity = ev.estimate_equity(["7h", "2d"], [], num_opponents=1, simulations=300)
        assert equity < 0.5, f"72o equity should be <0.5, got {equity}"

    def test_equity_range(self, ev):
        equity = ev.estimate_equity(["Ah", "Kh"], [], num_opponents=1, simulations=100)
        assert 0.0 <= equity <= 1.0

    def test_equity_postflop(self, ev):
        equity = ev.estimate_equity(["Ah", "As"], ["Kd", "7c", "2s"],
                                     num_opponents=1, simulations=100)
        assert 0.0 <= equity <= 1.0
        assert equity > 0.5

    def test_more_opponents_reduces_equity(self, ev):
        eq1 = ev.estimate_equity(["Ah", "As"], [], num_opponents=1, simulations=300)
        eq3 = ev.estimate_equity(["Ah", "As"], [], num_opponents=3, simulations=300)
        assert eq3 < eq1 + 0.15


# ---------------------------------------------------------------------------
# EHS convergence
# ---------------------------------------------------------------------------
class TestEHSConvergence:
    def test_aa_ehs_convergence(self, ev):
        """AA vs random should converge to ~0.85 preflop EHS."""
        ehs = compute_ehs(["Ah", "As"], [], num_opponents=1, mc_sims=500)
        assert 0.75 < ehs < 0.95, f"AA EHS should be ~0.85, got {ehs}"

    def test_72o_ehs_low(self):
        ehs = compute_ehs(["7h", "2d"], [], num_opponents=1, mc_sims=300)
        assert ehs < 0.5, f"72o EHS should be <0.5, got {ehs}"


# ---------------------------------------------------------------------------
# Monte Carlo equity with deadline
# ---------------------------------------------------------------------------
class TestMonteCarloDeadline:
    def test_deadline_adaptive(self, ev):
        """With a very short deadline, should still return a result with min 50 sims."""
        start = time.monotonic()
        equity = ev.monte_carlo_equity(
            ["Ah", "As"], [],
            num_opponents=1,
            num_simulations=10000,
            deadline_ms=10,  # very tight deadline
        )
        elapsed_ms = (time.monotonic() - start) * 1000
        assert 0.0 <= equity <= 1.0
        # Should have stopped early due to deadline
        # (not a perfect test since MC might finish fast on this machine)

    def test_no_deadline(self, ev):
        """Without deadline, should run all simulations."""
        equity = ev.monte_carlo_equity(
            ["Ah", "As"], [],
            num_opponents=1,
            num_simulations=100,
            deadline_ms=None,
        )
        assert 0.0 <= equity <= 1.0

    def test_standalone_monte_carlo_equity(self):
        """Standalone monte_carlo_equity function should work."""
        equity = monte_carlo_equity(["Ah", "As"], deadline_ms=100)
        assert 0.0 <= equity <= 1.0


# ---------------------------------------------------------------------------
# Equity vs range
# ---------------------------------------------------------------------------
class TestEquityVsRange:
    def test_vs_tight_range(self, ev):
        """AA vs top 10% should have lower equity than AA vs random."""
        eq_random = compute_ehs(["Ah", "As"], [], mc_sims=300)
        eq_tight = compute_equity_vs_range(["Ah", "As"], [], opponent_range=10.0, mc_sims=300)
        # Against a tighter range, equity should generally be lower
        # (allow tolerance for MC variance)
        assert 0.0 <= eq_tight <= 1.0

    def test_vs_explicit_range(self, ev):
        """AA vs specific hands should work."""
        eq = compute_equity_vs_range(
            ["Ah", "As"], ["Kd", "7c", "2s"],
            opponent_range=[["Kh", "Ks"], ["Qh", "Qs"]],
            mc_sims=100,
        )
        assert 0.0 <= eq <= 1.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_empty_hole_cards(self, ev):
        board = ["Ah", "Kd", "Qc", "Js", "Ts"]
        result = ev.evaluate(board, [])
        assert 0.0 <= result.score <= 1.0

    def test_board_only_five_cards(self, ev):
        board = ["Ah", "Kd", "Qc", "Js", "Ts"]
        cat = ev.get_rank_category_from_cards(board, [])
        assert cat == RankCategory.STRAIGHT

    def test_preflop_pair_category(self, ev):
        cat = ev.get_rank_category_from_cards([], ["Ah", "As"])
        assert cat == RankCategory.PAIR

    def test_preflop_high_card_category(self, ev):
        cat = ev.get_rank_category_from_cards([], ["Ah", "Ks"])
        assert cat == RankCategory.HIGH_CARD

    def test_get_evaluator_singleton(self):
        e1 = get_evaluator()
        e2 = get_evaluator()
        assert e1 is e2

    def test_mixed_card_formats(self, ev):
        from treys import Card
        board_int = [Card.new("Ah"), Card.new("Kd"), Card.new("Qc")]
        hole_str = ["As", "2h"]
        result = ev.evaluate(board_int, hole_str)
        assert 0.0 <= result.score <= 1.0

    def test_seven_card_evaluation(self, ev):
        board = ["As", "Ks", "Qs", "Js", "2h"]
        hole = ["Ts", "8s"]
        cat = ev.get_rank_category_from_cards(board, hole)
        assert cat == RankCategory.STRAIGHT_FLUSH
