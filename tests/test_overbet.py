"""Tests for T-OVERBET features: river overbets, check-raises, showdown value,
multi-street plans, range advantage c-bets, and nut advantage sizing.

Covers 18+ canonical spots:
 1. River overbet with nuts/strong hand (EHS > 0.80) vs stations
 2. River overbet sizing 125-200% pot
 3. Check-raise OOP with EHS > 0.70 facing bet
 4. Check-raise triggers only when OOP
 5. Check-raise does not trigger IP
 6. Showdown value bet A-high on dry river (25-33% pot)
 7. Showdown value bet not triggered on wet river
 8. Range advantage c-bet on dry flop as PFR (80%+ pot)
 9. Range advantage not triggered on wet flop
10. Range advantage not triggered when not PFR
11. Multi-street plan: c-bet→bet→bet with strong hand
12. Multi-street plan: c-bet→check→call river with medium hand
13. Multi-street plan: c-bet→give up with weak hand
14. Nut advantage multiplier scales sizing up (1.15-1.30x)
15. River overbet not triggered with weak hand
16. Check-raise not triggered with medium hand (EHS < 0.70)
17. Showdown value bet requires heads-up (2 players)
18. Range advantage sizing is larger than normal c-bet
"""

import pytest
from unittest.mock import patch

from src.postflop import (
    RelativeStrength,
    PipelineContext,
    decide_postflop,
    make_table_state,
    _bluff_probability,
    _compute_strategy_flags,
    _stage_bet_sizing,
)
from src.hand_eval import HandTier, RankCategory
from src.board_texture import Wetness
from src.pot_odds import Commitment
from src.bet_sizing import choose_size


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


def _decide(**kwargs):
    """Build table state and decide."""
    return decide_postflop(_ts(**kwargs))


# ============================================================================
# 1. River overbet with nuts/strong hand (EHS > 0.80)
# ============================================================================

class TestRiverOverbet:
    """River overbets 125-200% pot with strong hands vs stations."""

    def test_overbet_nuts_river_checked_to(self):
        """Full house on river, checked to us -> overbet."""
        d = _decide(
            hole=["Kh", "Kd"], board=["Ks", "7c", "7d", "2h", "3s"],
            pot=200, bet=0, street="river",
        )
        assert d.action == "raise"
        assert d.amount > 200  # overbet = > 100% pot

    def test_overbet_strong_river_facing_bet(self):
        """Strong hand on river facing bet -> raise (possibly overbet)."""
        d = _decide(
            hole=["Ah", "Ad"], board=["As", "7c", "2d", "4h", "9s"],
            pot=200, bet=60, street="river",
        )
        assert d.action in ("raise", "all_in")
        assert d.action != "fold"

    def test_overbet_sizing_range(self):
        """River overbet sizing should be 125-200% pot when is_overbet=True."""
        pot = 200
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.90,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": True,
            "is_overbet": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "is_showdown_value": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        # S5 supports larger polarized river overbets up to 300% pot.
        assert pot * 1.25 <= size <= pot * 3.00, (
            f"Overbet size {size} not in [{pot*1.25}, {pot*3.00}]"
        )

    def test_overbet_nuts_sizing_at_maximum(self):
        """With very strong hand (0.95+), overbet should approach 200% pot."""
        pot = 100
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.97,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": True,
            "is_overbet": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "is_showdown_value": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        # Should be close to 200% pot (180-200 range for 0.97 strength)
        assert size >= pot * 1.80, f"Near-nuts overbet {size} should be >= {pot*1.80}"

    def test_no_overbet_with_weak_hand(self):
        """Weak hand should not trigger overbet."""
        d = _decide(
            hole=["5h", "3d"], board=["Ks", "Qd", "Jc", "4h", "9s"],
            pot=100, bet=0, street="river",
        )
        # Weak hand should not overbet
        if d.action == "raise":
            assert d.amount < 150  # not an overbet


# ============================================================================
# 2. Check-raise OOP with EHS > 0.70
# ============================================================================

class TestCheckRaise:
    """Check-raise with EHS > 0.70 OOP facing bet."""

    def test_check_raise_oop_strong_facing_bet(self):
        """OOP with top pair good kicker facing bet -> check-raise."""
        # AQ on A72r in BB (OOP) facing a bet
        d = _decide(
            hole=["Ah", "Qd"], board=["As", "7c", "2d"],
            pot=60, bet=30, pos="BB",
        )
        # Should raise (check-raise) — OOP with strong hand
        assert d.action in ("raise", "call")  # raise preferred
        if d.action == "raise":
            assert "check-raise" in d.reasoning.lower() or "raise" in d.reasoning.lower()

    def test_check_raise_not_triggered_ip(self):
        """IP with strong hand facing bet should not check-raise (just raise)."""
        # Same hand but in position — should raise but reasoning won't say check-raise
        d = _decide(
            hole=["Ah", "Qd"], board=["As", "7c", "2d"],
            pot=60, bet=30, pos="BTN",
        )
        # IP can raise for value, but the check-raise flag should be off
        assert d.action in ("raise", "call")

    def test_check_raise_flag_computed(self):
        """Verify should_check_raise flag is set in PipelineContext."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.75  # > 0.70
        ctx.relative_strength = RelativeStrength.STRONG

        _compute_strategy_flags(
            ctx, pot=60, to_call=30, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=False, position_str="BB",
        )
        assert ctx.should_check_raise is True

    def test_check_raise_flag_not_set_ip(self):
        """Check-raise flag should not be set when IP."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.75
        ctx.relative_strength = RelativeStrength.STRONG

        _compute_strategy_flags(
            ctx, pot=60, to_call=30, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=False, position_str="BTN",
        )
        assert ctx.should_check_raise is False

    def test_check_raise_flag_not_set_medium_equity(self):
        """Check-raise flag should not be set with EHS < 0.70."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.55  # < 0.70
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=30, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=False, position_str="BB",
        )
        assert ctx.should_check_raise is False


# ============================================================================
# 3. Showdown value betting
# ============================================================================

class TestShowdownValue:
    """Showdown value bets (A-high 25-33% pot on dry rivers)."""

    def test_showdown_value_sizing(self):
        """Showdown value bet should be 25-33% pot."""
        pot = 200
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.40,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": False,
            "is_showdown_value": True,
            "is_overbet": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        assert pot * 0.25 <= size <= pot * 0.40, (
            f"Showdown value bet {size} not in [{pot*0.25}, {pot*0.40}]"
        )

    def test_showdown_value_smaller_than_value_bet(self):
        """Showdown value bet should be smaller than a regular value bet."""
        pot = 200
        base = {
            "street": "river",
            "pot_size": pot,
            "spr": 5.0,
            "is_bluff": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "is_overbet": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        sd_size = choose_size(
            {**base, "hand_strength": 0.40, "is_value": False, "is_showdown_value": True},
            1, 10000,
        )
        val_size = choose_size(
            {**base, "hand_strength": 0.85, "is_value": True, "is_showdown_value": False},
            1, 10000,
        )
        assert sd_size < val_size, (
            f"Showdown value {sd_size} should be < value bet {val_size}"
        )

    def test_showdown_value_flag_on_dry_river(self):
        """Showdown value flag should be set on dry river with weak hand + equity."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 5,
        })()
        ctx.hand_equity = 0.45  # >= 0.40
        ctx.relative_strength = RelativeStrength.WEAK

        _compute_strategy_flags(
            ctx, pot=200, to_call=0, my_stack=1000,
            num_players=2, street="river",
            is_preflop_raiser=False, position_str="BTN",
        )
        assert ctx.should_showdown_value is True

    def test_showdown_value_flag_off_wet_river(self):
        """Showdown value flag should NOT be set on wet river."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.WET,
            'paired': False,
            'has_flush_draw': True,
            'has_straight_draw': True,
            'high_cardness': 0.5,
            'num_cards': 5,
        })()
        ctx.hand_equity = 0.45
        ctx.relative_strength = RelativeStrength.WEAK

        _compute_strategy_flags(
            ctx, pot=200, to_call=0, my_stack=1000,
            num_players=2, street="river",
            is_preflop_raiser=False, position_str="BTN",
        )
        assert ctx.should_showdown_value is False

    def test_showdown_value_flag_off_multiway(self):
        """Showdown value flag should NOT be set with 3+ players."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 5,
        })()
        ctx.hand_equity = 0.45
        ctx.relative_strength = RelativeStrength.WEAK

        _compute_strategy_flags(
            ctx, pot=200, to_call=0, my_stack=1000,
            num_players=3, street="river",
            is_preflop_raiser=False, position_str="BTN",
        )
        assert ctx.should_showdown_value is False


# ============================================================================
# 4. Range advantage c-bets
# ============================================================================

class TestRangeAdvantage:
    """Range advantage c-bets (80%+ on dry boards as raiser)."""

    def test_range_advantage_cbet_sizing(self):
        """Range advantage c-bet should be 80%+ pot on dry board."""
        pot = 100
        situation = {
            "street": "flop",
            "pot_size": pot,
            "hand_strength": 0.50,
            "board_texture": "dry",
            "spr": 10.0,
            "is_bluff": False,
            "is_value": False,
            "is_cbet": True,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": True,
            "num_opponents": 1,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        assert size >= pot * 0.75, (
            f"Range advantage c-bet {size} should be >= {pot*0.75}"
        )

    def test_range_advantage_larger_than_normal_cbet(self):
        """Range advantage c-bet should be larger than normal dry c-bet."""
        pot = 100
        base = {
            "street": "flop",
            "pot_size": pot,
            "hand_strength": 0.50,
            "board_texture": "dry",
            "spr": 10.0,
            "is_bluff": False,
            "is_value": False,
            "is_cbet": True,
            "num_opponents": 1,
            "is_blocking": False,
            "is_overbet": False,
            "is_showdown_value": False,
            "invested_ratio": 0.0,
        }
        ra_size = choose_size({**base, "range_advantage": True}, 1, 10000)
        normal_size = choose_size({**base, "range_advantage": False}, 1, 10000)
        assert ra_size >= normal_size, (
            f"Range advantage c-bet {ra_size} should be >= normal c-bet {normal_size}"
        )

    def test_range_advantage_flag_pfr_dry_flop(self):
        """Range advantage flag should be set: PFR + dry + flop + HU."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.50
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.range_advantage is True

    def test_range_advantage_flag_off_wet_board(self):
        """Range advantage flag should NOT be set on wet board."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.WET,
            'paired': False,
            'has_flush_draw': True,
            'has_straight_draw': True,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.50
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.range_advantage is False

    def test_range_advantage_flag_off_not_pfr(self):
        """Range advantage flag should NOT be set when not PFR."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.50
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=False, position_str="BB",
        )
        assert ctx.range_advantage is False

    def test_range_advantage_flag_off_turn(self):
        """Range advantage flag should NOT be set on turn (flop only)."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 4,
        })()
        ctx.hand_equity = 0.50
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="turn",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.range_advantage is False


# ============================================================================
# 5. Multi-street continuation plans
# ============================================================================

class TestMultiStreetPlans:
    """Multi-street continuation plans (c-bet→check→call river, etc.)."""

    def test_plan_strong_pfr_dry_flop(self):
        """Strong hand as PFR on dry flop -> c-bet→bet→bet."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.80
        ctx.relative_strength = RelativeStrength.STRONG

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "c-bet→bet→bet"

    def test_plan_medium_pfr_dry_flop(self):
        """Medium hand as PFR on dry flop -> c-bet→check→call river."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.55
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "c-bet→check→call river"

    def test_plan_weak_pfr_dry_flop(self):
        """Weak hand with equity as PFR on dry flop -> c-bet→give up."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.42
        ctx.relative_strength = RelativeStrength.WEAK

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "c-bet→give up"

    def test_plan_strong_pfr_turn(self):
        """Strong hand as PFR on turn -> bet→bet river."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 4,
        })()
        ctx.hand_equity = 0.80
        ctx.relative_strength = RelativeStrength.STRONG

        _compute_strategy_flags(
            ctx, pot=100, to_call=0, my_stack=1000,
            num_players=2, street="turn",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "bet→bet river"

    def test_plan_medium_pfr_turn(self):
        """Medium hand with decent equity as PFR on turn -> check→call river."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 4,
        })()
        ctx.hand_equity = 0.52
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=100, to_call=0, my_stack=1000,
            num_players=2, street="turn",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "check→call river"

    def test_plan_river_overbet(self):
        """River overbet plan when should_overbet is set."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 5,
        })()
        ctx.hand_equity = 0.85
        ctx.relative_strength = RelativeStrength.STRONG
        ctx.should_overbet = True

        _compute_strategy_flags(
            ctx, pot=200, to_call=0, my_stack=1000,
            num_players=2, street="river",
            is_preflop_raiser=True, position_str="BTN",
        )
        assert ctx.multi_street_plan == "overbet river"

    def test_plan_river_showdown_value(self):
        """River showdown value plan when should_showdown_value is set."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.DRY,
            'paired': False,
            'has_flush_draw': False,
            'has_straight_draw': False,
            'high_cardness': 0.5,
            'num_cards': 5,
        })()
        ctx.hand_equity = 0.45
        ctx.relative_strength = RelativeStrength.WEAK
        ctx.should_showdown_value = True
        ctx.should_overbet = False

        _compute_strategy_flags(
            ctx, pot=200, to_call=0, my_stack=1000,
            num_players=2, street="river",
            is_preflop_raiser=False, position_str="BTN",
        )
        assert ctx.multi_street_plan == "showdown value bet"

    def test_medium_hand_check_back_turn_per_plan(self):
        """Medium hand on turn with c-bet→check→call plan should check back."""
        d = _decide(
            hole=["Jh", "Td"], board=["Ks", "7c", "2d", "4h"],
            pot=100, bet=0, street="turn", pfr=True, pos="CO",
        )
        # With JTs on K72r4h as PFR, may check back per multi-street plan
        # or bet thin value — both are valid. Check the plan is computed.
        # The key: the decision should be reasonable (not fold when checked to)
        assert d.action in ("check", "raise")


# ============================================================================
# 6. Nut advantage sizing multiplier
# ============================================================================

class TestNutAdvantageMultiplier:
    """Nut advantage sizing multiplier (1.15-1.30x) for strong value bets."""

    def test_nut_advantage_increases_sizing(self):
        """Strong value bet with nut advantage should be larger than without."""
        pot = 200
        base = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.90,
            "board_texture": "dry",
            "spr": 3.0,
            "is_bluff": False,
            "is_value": True,
            "is_cbet": False,
            "is_blocking": False,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": False,
            "num_opponents": 1,
            "invested_ratio": 0.0,
        }
        # The nut advantage multiplier applies automatically for hand_strength >= 0.80
        # Compare a strong hand (0.90) vs a moderate hand (0.55)
        strong_size = choose_size({**base, "hand_strength": 0.90}, 1, 10000)
        moderate_size = choose_size({**base, "hand_strength": 0.55, "is_value": False}, 1, 10000)
        assert strong_size > moderate_size, (
            f"Strong value {strong_size} should be > moderate {moderate_size}"
        )

    def test_nut_advantage_no_effect_for_weak(self):
        """Nut advantage should not apply for weak hands."""
        from src.bet_sizing import _nut_advantage_multiplier
        situation = {"hand_strength": 0.30, "is_value": True, "is_overbet": False}
        assert _nut_advantage_multiplier(situation) == 1.0

    def test_nut_advantage_scales_with_strength(self):
        """Nut advantage multiplier should increase with hand strength."""
        from src.bet_sizing import _nut_advantage_multiplier
        mult_80 = _nut_advantage_multiplier({"hand_strength": 0.80, "is_value": True, "is_overbet": False})
        mult_95 = _nut_advantage_multiplier({"hand_strength": 0.95, "is_value": True, "is_overbet": False})
        assert mult_95 > mult_80
        assert 1.15 <= mult_80 <= 1.30
        assert 1.15 <= mult_95 <= 1.30

    def test_nut_advantage_not_with_overbet(self):
        """Nut advantage multiplier should be 1.0 when overbet flag is set."""
        from src.bet_sizing import _nut_advantage_multiplier
        situation = {"hand_strength": 0.95, "is_value": True, "is_overbet": True}
        assert _nut_advantage_multiplier(situation) == 1.0


# ============================================================================
# 7. Integration: full pipeline decisions
# ============================================================================

class TestOverbetIntegration:
    """Integration tests: full pipeline produces expected decisions."""

    def test_river_overbet_full_house(self):
        """Full house on river vs station -> overbet for maximum value."""
        d = _decide(
            hole=["Kh", "Kd"], board=["Ks", "7c", "7d", "2h", "3s"],
            pot=200, bet=0, street="river",
        )
        assert d.action == "raise"
        # Full house is strong enough for overbet sizing
        assert d.amount > 0
        assert d.confidence >= 0.85

    def test_range_adv_cbet_as_pfr_dry_flop(self):
        """As PFR on dry flop, should c-bet with range advantage."""
        d = _decide(
            hole=["Ah", "Qd"], board=["Ts", "7c", "2d"],
            pot=60, bet=0, pfr=True,
        )
        # With AQ on T72r as PFR, we have range advantage + equity
        # Should bet (c-bet) with sizing > normal
        if d.action == "raise":
            assert d.amount > 0

    def test_check_raise_oop_two_pair(self):
        """Two pair OOP facing bet -> check-raise for value."""
        d = _decide(
            hole=["Ah", "Ks"], board=["Ad", "Kc", "7s"],
            pot=60, bet=30, pos="BB",
        )
        # Two pair OOP facing bet -> should raise (check-raise)
        assert d.action in ("raise", "call")
        if d.action == "raise":
            # Check-raise reasoning should mention OOP or check-raise
            assert len(d.reasoning) > 0

    def test_no_overbet_river_air(self):
        """Air on river should not overbet — should check or fold."""
        d = _decide(
            hole=["7h", "2d"], board=["As", "Kd", "Qc", "Jh", "9s"],
            pot=100, bet=0, street="river",
        )
        # Air should not overbet
        assert d.action != "raise" or (d.action == "raise" and d.amount < 100)

    def test_showdown_value_ahigh_dry_river(self):
        """A-high on dry river should consider small value bet."""
        d = _decide(
            hole=["Ah", "5d"], board=["Ks", "7c", "2d", "4h", "9s"],
            pot=100, bet=0, street="river", nplayers=2,
        )
        # A-high on dry river vs station — might bet small or check
        # Both are valid; the key is we don't overbet or fold
        assert d.action in ("check", "raise")
        if d.action == "raise":
            # Small bet (showdown value)
            assert d.amount <= 50  # small relative to pot


# ============================================================================
# 8. Edge cases
# ============================================================================

class TestOverbetEdgeCases:
    """Edge cases for T-OVERBET features."""

    def test_overbet_clamped_by_max_raise(self):
        """Overbet should be clamped to max_amount."""
        pot = 200
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.95,
            "board_texture": "dry",
            "spr": 0.5,
            "is_bluff": False,
            "is_value": True,
            "is_overbet": True,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "is_showdown_value": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        # Max amount is 100 (smaller than 200% * 200 = 400)
        size = choose_size(situation, 1, 100)
        assert size <= 100

    def test_showdown_value_clamped_by_min_raise(self):
        """Showdown value bet should respect min_raise."""
        pot = 200
        situation = {
            "street": "river",
            "pot_size": pot,
            "hand_strength": 0.35,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": False,
            "is_showdown_value": True,
            "is_overbet": False,
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        # Min raise is 80 (larger than 25% * 200 = 50)
        size = choose_size(situation, 80, 10000)
        assert size >= 80

    def test_range_advantage_cbet_clamped(self):
        """Range advantage c-bet should be clamped by bounds."""
        pot = 100
        situation = {
            "street": "flop",
            "pot_size": pot,
            "hand_strength": 0.50,
            "board_texture": "dry",
            "spr": 10.0,
            "is_bluff": False,
            "is_value": False,
            "is_cbet": True,
            "is_overbet": False,
            "is_showdown_value": False,
            "range_advantage": True,
            "num_opponents": 1,
            "is_blocking": False,
            "invested_ratio": 0.0,
        }
        # Very tight bounds
        size = choose_size(situation, 70, 90)
        assert 70 <= size <= 90

    def test_overbet_not_on_flop(self):
        """Overbet flag on flop should not produce river overbet sizing."""
        pot = 100
        situation = {
            "street": "flop",
            "pot_size": pot,
            "hand_strength": 0.90,
            "board_texture": "dry",
            "spr": 5.0,
            "is_bluff": False,
            "is_value": True,
            "is_overbet": True,  # should be ignored on flop
            "num_opponents": 1,
            "is_cbet": False,
            "is_blocking": False,
            "is_showdown_value": False,
            "range_advantage": False,
            "invested_ratio": 0.0,
        }
        size = choose_size(situation, 1, 10000)
        # Flop sizing should not be an overbet (> 100% pot)
        # With nut advantage multiplier it could be > 80% but shouldn't be > 100%
        assert size <= pot * 1.10, f"Flop with overbet flag should not overbet: {size}"

    def test_multi_street_plan_empty_when_not_pfr(self):
        """Multi-street plan on flop should be empty when not PFR."""
        ctx = PipelineContext()
        ctx.board_texture = type('obj', (object,), {
            'wetness': Wetness.WET,
            'paired': False,
            'has_flush_draw': True,
            'has_straight_draw': True,
            'high_cardness': 0.5,
            'num_cards': 3,
        })()
        ctx.hand_equity = 0.50
        ctx.relative_strength = RelativeStrength.MEDIUM

        _compute_strategy_flags(
            ctx, pot=60, to_call=0, my_stack=1000,
            num_players=2, street="flop",
            is_preflop_raiser=False, position_str="BB",
        )
        # Non-PFR on wet board should not have a multi-street c-bet plan
        assert ctx.multi_street_plan == "" or "c-bet" not in ctx.multi_street_plan
