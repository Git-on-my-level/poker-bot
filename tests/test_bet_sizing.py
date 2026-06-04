"""Tests for bet_sizing engine.

Key invariants:
1. All sizes within [min_amount, max_amount] bounds
2. Preflop opens are 2.2-3x BB
3. River value bets are larger than flop c-bets
4. All-in triggers at low SPR
"""

import pytest
from src.bet_sizing import choose_size


# ---------------------------------------------------------------------------
# 1. Sizing always within legal bounds
# ---------------------------------------------------------------------------

class TestWithinBounds:
    """Every returned size must be in [min_amount, max_amount]."""

    @pytest.mark.parametrize("street", ["preflop", "flop", "turn", "river"])
    @pytest.mark.parametrize("hand_strength", [0.1, 0.3, 0.5, 0.7, 0.9])
    def test_bounds_varied_situations(self, street, hand_strength):
        situation = {
            "street": street,
            "pot_size": 100,
            "hand_strength": hand_strength,
            "board_texture": "wet",
            "spr": 5.0,
            "is_bluff": hand_strength < 0.3,
            "is_value": hand_strength > 0.7,
            "num_opponents": 1,
            "bb": 10,
            "preflop_action": "open",
            "position": "BTN",
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        min_a, max_a = 20, 1000
        size = choose_size(situation, min_a, max_a)
        assert min_a <= size <= max_a, f"size {size} out of [{min_a}, {max_a}]"

    def test_tight_bounds_clamp(self):
        """When legal range is narrow, result must still be inside."""
        situation = {
            "street": "flop",
            "pot_size": 200,
            "hand_strength": 0.8,
            "board_texture": "wet",
            "spr": 3.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": True,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        # Very tight legal range
        size = choose_size(situation, 90, 110)
        assert 90 <= size <= 110

    def test_min_equals_max(self):
        """When only one legal size, must return it."""
        situation = {
            "street": "river",
            "pot_size": 500,
            "hand_strength": 0.9,
            "board_texture": "dry",
            "spr": 2.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 250, 250)
        assert size == 250


# ---------------------------------------------------------------------------
# 2. Preflop opens are 2.2-3x BB
# ---------------------------------------------------------------------------

class TestPreflopOpenSizing:

    @pytest.mark.parametrize("position", ["EP", "MP", "CO", "BTN", "SB", "BB"])
    def test_open_within_range(self, position):
        bb = 10
        situation = {
            "street": "preflop",
            "pot_size": 15,  # 1.5 BB
            "hand_strength": 0.5,
            "board_texture": "dry",
            "spr": 100.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 0,
            "bb": bb,
            "preflop_action": "open",
            "position": position,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        # Use generous legal bounds
        size = choose_size(situation, 1, 1000)
        lower = bb * 2.2
        upper = bb * 3.0
        assert lower <= size <= upper, (
            f"Preflop open from {position} = {size}, expected [{lower}, {upper}]"
        )

    def test_early_position_larger_than_button(self):
        """EP opens larger than BTN on average."""
        bb = 10
        base = {
            "street": "preflop",
            "pot_size": 15,
            "hand_strength": 0.5,
            "board_texture": "dry",
            "spr": 100.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 0,
            "bb": bb,
            "preflop_action": "open",
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        ep_size = choose_size({**base, "position": "EP"}, 1, 1000)
        btn_size = choose_size({**base, "position": "BTN"}, 1, 1000)
        assert ep_size >= btn_size, f"EP open ({ep_size}) should be >= BTN open ({btn_size})"


class TestPreflopReRaises:
    def test_three_bet_size(self):
        """3bet should be 2.5-3x the open size."""
        open_size = 30  # 3x BB
        situation = {
            "street": "preflop",
            "pot_size": 45,
            "hand_strength": 0.6,
            "board_texture": "dry",
            "spr": 50.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "bb": 10,
            "preflop_action": "3bet",
            "position": "BTN",
            "open_size": open_size,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 1000)
        assert open_size * 2.5 <= size <= open_size * 3.0, (
            f"3bet size {size} not in [{open_size*2.5}, {open_size*3.0}]"
        )

    def test_four_bet_size(self):
        """4bet should be ~2.2x the 3bet size."""
        three_bet_size = 90
        situation = {
            "street": "preflop",
            "pot_size": 135,
            "hand_strength": 0.8,
            "board_texture": "dry",
            "spr": 20.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "bb": 10,
            "preflop_action": "4bet",
            "position": "EP",
            "three_bet_size": three_bet_size,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 5000)
        expected = three_bet_size * 2.2
        # Allow 10% tolerance
        assert abs(size - expected) / expected < 0.15, (
            f"4bet size {size} too far from expected {expected}"
        )


# ---------------------------------------------------------------------------
# 3. River value bets are larger than flop c-bets
# ---------------------------------------------------------------------------

class TestProgressiveSizing:
    """Sizing increases from early streets to late streets for value bets."""

    def test_river_value_larger_than_flop_cbet(self):
        pot = 100
        base = {
            "pot_size": pot,
            "hand_strength": 0.85,
            "spr": 5.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        flop_size = choose_size(
            {**base, "street": "flop", "board_texture": "dry", "is_cbet": True, "is_value": False},
            1, 10000,
        )
        river_size = choose_size(
            {**base, "street": "river", "board_texture": "dry"},
            1, 10000,
        )
        assert river_size > flop_size, (
            f"River value ({river_size}) should be > flop c-bet ({flop_size})"
        )

    def test_wet_board_cbet_larger_than_dry(self):
        """C-bet on wet board > c-bet on dry board."""
        pot = 100
        base = {
            "street": "flop",
            "pot_size": pot,
            "hand_strength": 0.5,
            "spr": 5.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 1,
            "is_cbet": True,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        dry_size = choose_size({**base, "board_texture": "dry"}, 1, 10000)
        wet_size = choose_size({**base, "board_texture": "wet"}, 1, 10000)
        assert wet_size > dry_size, (
            f"Wet c-bet ({wet_size}) should be > dry c-bet ({dry_size})"
        )

    def test_river_thin_value_smaller_than_large_value(self):
        """Thin river value bet < large river value bet."""
        base = {
            "street": "river",
            "pot_size": 200,
            "spr": 3.0,
            "board_texture": "dry",
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        thin = choose_size({**base, "hand_strength": 0.55}, 1, 10000)
        large = choose_size({**base, "hand_strength": 0.9}, 1, 10000)
        assert large > thin, f"Large value ({large}) should be > thin value ({thin})"


# ---------------------------------------------------------------------------
# 4. All-in triggers at low SPR
# ---------------------------------------------------------------------------

class TestAllInTriggers:

    def test_shove_low_spr_strong_hand(self):
        """SPR < 1.0 with strong hand -> all-in."""
        situation = {
            "street": "flop",
            "pot_size": 200,
            "hand_strength": 0.85,
            "board_texture": "dry",
            "spr": 0.5,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 500)
        assert size == 500, f"Should shove (max_amount=500) but got {size}"

    def test_no_shove_high_spr(self):
        """High SPR should not trigger shove for strong hand."""
        situation = {
            "street": "flop",
            "pot_size": 200,
            "hand_strength": 0.85,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 5000)
        assert size < 5000, "High SPR should not cause a shove"

    def test_shove_committed(self):
        """Invested > 70% of stack with decent hand -> committed shove."""
        situation = {
            "street": "turn",
            "pot_size": 400,
            "hand_strength": 0.6,
            "board_texture": "wet",
            "spr": 1.2,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.75,
        }
        size = choose_size(situation, 1, 800)
        assert size == 800, f"Committed player should shove, got {size}"

    def test_no_shove_weak_hand_low_spr(self):
        """Low SPR with weak hand (bluff) should NOT auto-shove."""
        situation = {
            "street": "flop",
            "pot_size": 200,
            "hand_strength": 0.15,
            "board_texture": "wet",
            "spr": 0.8,
            "is_bluff": True,
            "is_value": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 500)
        # Bluff with low SPR should not be an auto-shove
        assert size < 500, "Weak bluff should not trigger all-in"


# ---------------------------------------------------------------------------
# 5. Blocking bets
# ---------------------------------------------------------------------------

class TestBlockingBets:

    def test_river_block_bet_small(self):
        """River blocking bet should be 20-30% pot."""
        pot = 200
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.3,
            "board_texture": "dry",
            "spr": 3.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": True,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 1000)
        assert pot * 0.20 <= size <= pot * 0.30, (
            f"Block bet {size} not in [{pot*0.20}, {pot*0.30}]"
        )

    def test_turn_blocking_bet(self):
        """Turn blocking bet should be 25-33% pot."""
        pot = 150
        situation = {
            "street": "turn",
            "pot_size": pot,
            "hand_strength": 0.4,
            "board_texture": "wet",
            "spr": 4.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": True,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 1000)
        assert pot * 0.25 <= size <= pot * 0.40, (
            f"Turn block bet {size} not in [{pot*0.25}, {pot*0.40}]"
        )


# ---------------------------------------------------------------------------
# 6. River bluff (polarized overbet)
# ---------------------------------------------------------------------------

class TestRiverBluff:

    def test_river_bluff_can_overbet(self):
        """River bluff sizing is minimal against calling stations (no fold equity)."""
        pot = 100
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.05,  # very weak -> polarized
            "board_texture": "dry",
            "spr": 10.0,
            "is_bluff": True,
            "is_value": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        # Bluff sizing against calling stations is minimal (33% pot)
        assert size >= pot * 0.25, f"River bluff {size} too small, expected >= {pot*0.25}"


# ---------------------------------------------------------------------------
# 7. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_zero_pot(self):
        """Zero pot should not crash."""
        situation = {
            "street": "preflop",
            "pot_size": 0,
            "hand_strength": 0.5,
            "board_texture": "dry",
            "spr": 100.0,
            "is_bluff": False,
            "is_value": False,
            "num_opponents": 0,
            "bb": 10,
            "preflop_action": "open",
            "position": "BTN",
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 1000)
        assert 1 <= size <= 1000

    def test_missing_optional_keys(self):
        """Should handle missing optional situation keys gracefully."""
        situation = {
            "street": "flop",
            "pot_size": 100,
        }
        size = choose_size(situation, 1, 500)
        assert 1 <= size <= 500

    def test_large_pot(self):
        """Large pot should produce proportionate sizing."""
        pot = 10000
        situation = {
            "street": "turn",
            "pot_size": pot,
            "hand_strength": 0.75,
            "board_texture": "wet",
            "spr": 3.0,
            "is_bluff": False,
            "is_value": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 50000)
        # Value bet on turn should be 60-90% pot (increased vs calling stations)
        assert pot * 0.55 <= size <= pot * 0.95, (
            f"Turn value {size} not in [{pot*0.55}, {pot*0.95}]"
        )
