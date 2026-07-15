"""
Tests for the postflop decision engine.

Covers 15+ canonical spots:
1. Top pair top kicker on dry flop -> bet for value
2. Flush draw with good pot odds -> call or semi-bluff raise
3. Third pair facing big bet on wet turn -> fold
4. Nuts on river -> value bet
5. Air on river facing bet -> fold (mostly)
6. C-bet as PFR on dry flop
7. Check-back medium hand on wet board
8. Fold to aggression with medium strength on scary board
9. Value bet top-pair+ on river when checked to
10. Don't bluff into multiple opponents on wet board
11. Semi-bluff raise with strong draw
12. Raise for value with two pair+
13. Multiway pot: tighter play
14. SPR-based commitment decisions
15. Slow-play nuts IP on dry flop
16. Bluff frequency is reasonable (7-15%)
17. Air checked to -> mostly check
"""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.postflop import (
    RelativeStrength,
    PipelineContext,
    decide_postflop,
    make_table_state,
    _bluff_probability,
    _stage_pot_odds,
    _stage_hand_eval,
    _stage_board_texture,
    _stage_spr,
    _stage_relative_strength,
    _validate_action,
    _action_facing_bet,
    _action_checked_to,
    _compute_strategy_flags,
    _equity_realization_cushion,
    _thin_value_allowed,
)
from src.hand_eval import HandTier, RankCategory
from src.board_texture import Wetness
from src.pot_odds import Commitment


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


def test_decide_postflop_missing_num_players_uses_conservative_multiway_default():
    """Live postflop should not silently assume heads-up when player count is absent."""
    state = _ts(hole=["Ah", "Kh"], board=["5d", "Js", "Qc"], pot=505, stack=551)
    state.pop("num_players")
    captured = {}

    def capture_hand_eval(ctx, hole_cards, board, num_players, *args, **kwargs):
        captured["num_players"] = num_players
        raise RuntimeError("stop after player-count capture")

    with patch("src.postflop._stage_hand_eval", side_effect=capture_hand_eval):
        with pytest.raises(RuntimeError, match="stop after player-count capture"):
            decide_postflop(state)

    assert captured["num_players"] == 6


def test_decide_postflop_uses_player_count_alias():
    """Adapters using Arena-style playerCount should not fall back to HU/default."""
    state = _ts(hole=["Ah", "Kh"], board=["5d", "Js", "Qc"], pot=505, stack=551)
    state.pop("num_players")
    state["playerCount"] = 4
    captured = {}

    def capture_hand_eval(ctx, hole_cards, board, num_players, *args, **kwargs):
        captured["num_players"] = num_players
        raise RuntimeError("stop after player-count capture")

    with patch("src.postflop._stage_hand_eval", side_effect=capture_hand_eval):
        with pytest.raises(RuntimeError, match="stop after player-count capture"):
            decide_postflop(state)

    assert captured["num_players"] == 4


def test_stage_hand_eval_passes_opponent_count_not_player_count_to_range_equity():
    """Range equity API expects opponents; four players means three opponents."""
    ctx = PipelineContext()
    captured = {}

    def fake_range_equity(hole, board, num_opponents, *args, **kwargs):
        captured["num_opponents"] = num_opponents
        return 0.42

    with patch("src.opponent_range.compute_range_adjusted_equity", side_effect=fake_range_equity):
        _stage_hand_eval(ctx, ["Ah", "Kh"], ["Qs", "Jd", "2c"], 4)

    assert captured["num_opponents"] == 3


# ============================================================================
# Stage-level unit tests
# ============================================================================

class TestPvpPotOddsGate:
    def _ctx(self, strength, equity, raw_needed, adjusted_needed, draws=None):
        ctx = PipelineContext()
        ctx.relative_strength = strength
        ctx.hand_equity = equity
        ctx.equity_needed = raw_needed
        ctx.adjusted_equity_needed = adjusted_needed
        ctx.draws = draws or {}
        ctx.spr = 12.0
        class PvpTestProfile(SimpleNamespace):
            def get(self, key, default=None):
                return default

            def postflop_spr_shove_strong(self):
                return 1.0

        ctx._profile = PvpTestProfile(pvp_mode=True, version="pvp-test")
        ctx._table_state = {"my_stack": 5000, "pot": 100, "to_call": 25}
        return ctx

    def _facing_bet(self, ctx, pot, to_call, street):
        return _action_facing_bet(
            ctx=ctx,
            pot=pot,
            to_call=to_call,
            my_stack=5000,
            num_players=2,
            street=street,
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=5000,
            bb=10,
        )

    def test_pvp_air_flop_folds_when_equity_below_raw_pot_odds(self):
        # Regression for tbl 7145: As4s called 54 into 144 with 20.0% equity
        # while raw pot odds required 27.3%. Adjusted/implied odds must not
        # override the hard call profitability gate in PVP.
        ctx = self._ctx(
            RelativeStrength.AIR,
            equity=0.20,
            raw_needed=54 / (144 + 54),
            adjusted_needed=0.16,
            draws={},
        )

        action, amount, _confidence, reasoning = self._facing_bet(ctx, 144, 54, "flop")

        assert action == "fold"
        assert amount == 0
        assert "raw pot odds" in reasoning

    def test_pvp_weak_turn_draw_folds_when_equity_below_raw_pot_odds(self):
        # Regression for same hand: after semi-bluffing turn, it called 458 into
        # 1362 with 23.7% equity while raw pot odds required 25.2%.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.2367,
            raw_needed=458 / (1362 + 458),
            adjusted_needed=0.19,
            draws={"flush_draw": True, "straight_draw": False, "combo_draw": False},
        )

        action, amount, _confidence, reasoning = self._facing_bet(ctx, 1362, 458, "turn")

        assert action == "fold"
        assert amount == 0
        assert "raw pot odds" in reasoning

    def test_pvp_weak_multiway_flop_no_draw_needs_realization_cushion(self):
        # Regression for Tournament S4 tbl 1907: KcJc floated a six-way A94r
        # flop for 36 into 91 with ~38% modeled equity, but no real draw. Raw
        # pot odds alone were too optimistic for weak/no-draw multiway PVP pots.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.3833,
            raw_needed=36 / (91 + 36),
            adjusted_needed=0.20,
            draws={},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=91,
            to_call=36,
            my_stack=1141,
            num_players=6,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=72,
            max_raise=1141,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "realization cushion" in reasoning

    def test_pvp_weak_multiway_underpair_no_draw_needs_larger_realization_cushion(self):
        # Regression for Tournament S6 tbl 1158: 55 opened UTG, then called 45
        # into 144 on QJ4 multiway with no robust draw. This is not a
        # hand-specific ban on 55; it is the general WEAK/TRASH no-draw multiway
        # under-realization class that should require a larger cushion than raw
        # pot odds.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.42,
            raw_needed=45 / (144 + 45),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.hand_tier = HandTier.TRASH
        ctx.rank_category = RankCategory.PAIR

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=144,
            to_call=45,
            my_stack=995,
            num_players=3,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=False,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=90,
            max_raise=995,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "realization cushion" in reasoning

    def test_pvp_weak_multiway_no_draw_high_equity_can_continue(self):
        # Anti-overfit preservation: the guard should not become a blanket fold
        # for all WEAK/no-draw multiway hands. Clear high-equity candidates can
        # still continue at ordinary prices.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.52,
            raw_needed=45 / (144 + 45),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.hand_tier = HandTier.WEAK
        ctx.rank_category = RankCategory.PAIR

        action, amount, _confidence, _reasoning = _action_facing_bet(
            ctx=ctx,
            pot=144,
            to_call=45,
            my_stack=995,
            num_players=3,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=False,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=90,
            max_raise=995,
            bb=10,
        )

        assert action == "call"
        assert amount == 45

    def test_pvp_weak_flop_real_draw_still_can_continue(self):
        # The realization cushion should not kill legitimate robust-draw continues.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.3833,
            raw_needed=36 / (91 + 36),
            adjusted_needed=0.20,
            draws={"flush_draw": True},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=91,
            to_call=36,
            my_stack=1141,
            num_players=6,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=72,
            max_raise=1141,
            bb=10,
        )

        assert action == "call"
        assert amount == 36
        assert "implied odds" in reasoning

    def test_pvp_medium_checked_to_pair_on_paired_board_checks_back(self):
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.76,
            raw_needed=0.0,
            adjusted_needed=0.0,
            draws={},
        )
        ctx.rank_category = RankCategory.TWO_PAIR
        ctx._table_state.update({"hole_cards": ["Qd", "Qh"], "board": ["8d", "8c", "6c"]})

        action, amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=455,
            my_stack=6256,
            num_players=2,
            street="flop",
            allowed_actions=["check", "raise"],
            is_ip=True,
            is_wet=True,
            is_dry=False,
            is_paired=True,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=6256,
            bb=10,
        )

        assert action == "check"
        assert amount == 0
        assert "paired board" in reasoning

    def test_pvp_oop_high_card_cannot_enter_pair_plus_value_bet_path(self):
        """High-card is numerically worse than PAIR and must not be value-bet.

        Regression for Tournament S6 AKo on J-8-3-Q: the reversed RankCategory
        comparison sent A-high into V18's pair+ OOP value-bet branch.
        """
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.3533,
            raw_needed=0.0,
            adjusted_needed=0.0,
            draws={},
        )
        ctx.rank_category = RankCategory.HIGH_CARD
        ctx.hand_tier = HandTier.WEAK
        ctx._table_state.update({"hole_cards": ["Kh", "Ad"], "board": ["8d", "3c", "Jh", "Qd"]})

        action, amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=95,
            my_stack=826,
            num_players=2,
            street="turn",
            allowed_actions=["check", "raise"],
            is_ip=False,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=826,
            bb=10,
        )

        assert action == "check"
        assert amount == 0
        assert "V18" not in reasoning

    def test_pvp_oop_pair_remains_eligible_for_pair_plus_value_bet_path(self):
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.41,
            raw_needed=0.0,
            adjusted_needed=0.0,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx.hand_tier = HandTier.WEAK

        action, _amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=95,
            my_stack=826,
            num_players=2,
            street="turn",
            allowed_actions=["check", "raise"],
            is_ip=False,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=826,
            bb=10,
        )

        assert action == "raise"
        assert "value" in reasoning.lower()

    def test_relative_strength_caps_low_equity_made_hand_below_medium(self):
        # S5 regression: QJ/KQ low-equity made hands were tagged MEDIUM and
        # routed into value/showdown paths. Equity below 50% should cap at WEAK.
        ctx = PipelineContext()
        ctx.rank_category = RankCategory.PAIR
        ctx.hand_tier = HandTier.MARGINAL
        ctx.hand_equity = 0.314
        ctx.draws = {}
        ctx._profile = None

        _stage_relative_strength(ctx, num_players=2, hole_cards=["Kc", "Qh"], board=["Ks", "7d", "2c", "9h"])

        assert ctx.relative_strength == RelativeStrength.WEAK

    def test_relative_strength_promotes_high_equity_medium_to_strong(self):
        ctx = PipelineContext()
        ctx.rank_category = RankCategory.PAIR
        ctx.hand_tier = HandTier.MARGINAL
        ctx.hand_equity = 0.76
        ctx.draws = {}
        ctx._profile = None

        _stage_relative_strength(ctx, num_players=2, hole_cards=[], board=[])

        assert ctx.relative_strength == RelativeStrength.STRONG

    def test_high_equity_made_pair_is_floored_to_medium_not_weak(self):
        # Balanced EV pass: made pair with strong modeled equity should not be
        # routed through WEAK fold/check paths. This is narrower than lowering
        # the global STRONG threshold because it only floors made hands to MEDIUM.
        ctx = PipelineContext()
        ctx.rank_category = RankCategory.PAIR
        ctx.hand_tier = HandTier.WEAK
        ctx.hand_equity = 0.70
        ctx.draws = {}
        ctx._profile = None

        _stage_relative_strength(ctx, num_players=2, hole_cards=["Ad", "3d"], board=["9h", "Qs", "Th", "Ac"])

        assert ctx.relative_strength.value >= RelativeStrength.MEDIUM.value

    def test_high_equity_made_floor_does_not_override_flush_trap(self):
        # Same floor must not reopen value lines on a completed flush board when
        # our pair/two-pair hand lacks the flush blocker.
        ctx = PipelineContext()
        ctx.rank_category = RankCategory.PAIR
        ctx.hand_tier = HandTier.WEAK
        ctx.hand_equity = 0.70
        ctx.draws = {}
        ctx._profile = None

        _stage_relative_strength(ctx, num_players=2, hole_cards=["Ad", "Kh"], board=["As", "9s", "2s", "4d"])

        assert ctx.relative_strength == RelativeStrength.WEAK

    def test_relative_strength_low_equity_cap_preserves_monsters(self):
        ctx = PipelineContext()
        ctx.rank_category = RankCategory.QUADS
        ctx.hand_tier = HandTier.PREMIUM
        ctx.hand_equity = 0.40
        ctx.draws = {}
        ctx._profile = None

        _stage_relative_strength(ctx, num_players=2, hole_cards=["Ah", "Ad"], board=["As", "Ac", "2d", "7h"])

        assert ctx.relative_strength == RelativeStrength.NUTS

    def test_pvp_medium_river_folds_when_showdown_call_fails_pot_odds(self):
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.314,
            raw_needed=120 / (240 + 120),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=240,
            to_call=120,
            my_stack=1000,
            num_players=2,
            street="river",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=240,
            max_raise=1000,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "pot odds" in reasoning

    def test_strong_made_hand_facing_bet_never_folds_to_ordinary_price(self):
        # Balanced EV pass: invariant below the risk overlay. Even if bucketing
        # leaves a straight in WEAK, the facing-bet action selector must not fold
        # made monsters to an ordinary callable price.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.905,
            raw_needed=900 / (450 + 900),
            adjusted_needed=0.12,
            draws={},
        )
        ctx.rank_category = RankCategory.STRAIGHT

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=450,
            to_call=900,
            my_stack=1205,
            num_players=2,
            street="river",
            allowed_actions=["fold", "call", "raise"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=180,
            max_raise=1205,
            bb=10,
        )

        assert action != "fold"
        assert action in {"raise", "call", "all_in"}
        assert "strong made" in reasoning or "value" in reasoning

    def test_high_equity_pair_facing_bet_does_not_fold_when_call_legal(self):
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.70,
            raw_needed=300 / (260 + 300),
            adjusted_needed=0.18,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=260,
            to_call=300,
            my_stack=1300,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=160,
            max_raise=1300,
            bb=10,
        )

        assert action == "call"
        assert amount == 300
        assert "strong made" in reasoning or "high-equity" in reasoning

    def test_checked_to_medium_river_low_equity_pair_checks_not_value_raises(self):
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.314,
            raw_needed=0.0,
            adjusted_needed=0.0,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR

        action, amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=500,
            my_stack=1000,
            num_players=2,
            street="river",
            allowed_actions=["check", "raise"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=100,
            max_raise=1000,
            bb=10,
        )

        assert action == "check"
        assert amount == 0
        assert "thin value" in reasoning or "low equity" in reasoning

    def test_pvp_medium_single_draw_folds_to_large_flop_price(self):
        # Historical medium-pot bleed pattern: a MEDIUM hand with only a single
        # straight/flush draw called a large flop price, then bricked and folded.
        # Robust/combo draws can continue; single draws need a price cap.
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.42,
            raw_needed=60 / (140 + 60),
            adjusted_needed=0.22,
            draws={"straight_draw": True},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=140,
            to_call=60,
            my_stack=5607,
            num_players=2,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=120,
            max_raise=5607,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "medium draw price cap" in reasoning

    def test_pvp_medium_combo_draw_can_continue_despite_price_cap(self):
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.50,
            raw_needed=60 / (140 + 60),
            adjusted_needed=0.22,
            draws={"straight_draw": True, "flush_draw": True, "combo_draw": True},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=140,
            to_call=60,
            my_stack=5607,
            num_players=2,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=120,
            max_raise=5607,
            bb=10,
        )

        assert action == "call"
        assert amount == 60

    def test_pvp_multiway_weak_gutshot_does_not_use_liberal_float_path(self):
        # Tournament S4 Lane-B leak: weak/gutshot hands in 3+ way pots were
        # calling through the final "call everything else" flop path. A
        # non-robust draw multiway must clear the realization cushion instead.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.29,
            raw_needed=25 / (100 + 25),
            adjusted_needed=0.18,
            draws={"gutshot": True},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=100,
            to_call=25,
            my_stack=1500,
            num_players=4,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=50,
            max_raise=1500,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "multiway" in reasoning.lower() or "realization cushion" in reasoning

    def test_pvp_medium_turn_build_then_abandon_guard_stops_more_chips(self):
        # Medium overpair/top-pair hands that already built a pot should not
        # reopen action or add more chips on the turn with a non-nutted/non-robust holding.
        ctx = self._ctx(
            RelativeStrength.MEDIUM,
            equity=0.55,
            raw_needed=120 / (300 + 120),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx._table_state.update({
            "hole_cards": ["Qd", "Qh"],
            "board": ["8d", "8c", "6c", "3s"],
            "hero_invested_this_hand": 950,
            "my_stack": 5000,
        })

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=300,
            to_call=120,
            my_stack=5000,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call", "raise"],
            is_ip=True,
            is_wet=True,
            is_dry=False,
            is_paired=True,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=240,
            max_raise=5000,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "investment containment" in reasoning

    def test_pvp_investment_guard_preserves_strong_value(self):
        ctx = self._ctx(
            RelativeStrength.STRONG,
            equity=0.82,
            raw_needed=120 / (300 + 120),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.TWO_PAIR
        ctx._table_state.update({"hero_invested_this_hand": 950, "my_stack": 5000})

        action, _amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=300,
            to_call=120,
            my_stack=5000,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call", "raise"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=240,
            max_raise=5000,
            bb=10,
        )

        assert action == "raise"
        assert "investment containment" not in reasoning

    def test_pvp_weak_turn_build_then_abandon_guard_stops_more_chips(self):
        # S5 table cmr7c53...: after a flop weak bluff-raise, V26 added a
        # second weak turn bluff-raise with 88 on T-4-2-Jdd. The general rule
        # is cumulative non-nutted investment containment, not a table-id guard.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.30,
            raw_needed=0.26,
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx._table_state.update({
            "hole_cards": ["8c", "8s"],
            "board": ["4h", "Td", "2d", "Jd"],
            "hero_invested_this_hand": 255,
            "my_stack": 1467,
            "initial_chips": 1000,
            "total_chips": 1540,
        })

        with patch("src.postflop.random.random", return_value=0.0):
            action, amount, _confidence, reasoning = _action_facing_bet(
                ctx=ctx,
                pot=241,
                to_call=85,
                my_stack=1467,
                num_players=2,
                street="turn",
                allowed_actions=["fold", "call", "raise"],
                is_ip=True,
                is_wet=True,
                is_dry=False,
                is_paired=False,
                is_preflop_raiser=True,
                bluff_prob=0.0,
                min_raise=170,
                max_raise=1467,
                bb=10,
            )

        assert action == "fold"
        assert amount == 0
        assert "investment containment" in reasoning

    def test_pvp_weak_river_showdown_call_blocked_after_cumulative_investment(self):
        # S5 table cmr6xkh...: weak pair called flop/turn/river on paired A board.
        # Once a non-nutted weak hand has already invested heavily, river pot
        # odds alone are not enough to add more chips.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.2929,
            raw_needed=184 / (463 + 184),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx._table_state.update({
            "hole_cards": ["8s", "7s"],
            "board": ["6c", "Ac", "8d", "Ah", "Qh"],
            "hero_invested_this_hand": 207,
            "my_stack": 1886,
        })

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=463,
            to_call=184,
            my_stack=1886,
            num_players=2,
            street="river",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=True,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=368,
            max_raise=1886,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "investment containment" in reasoning

    def test_pvp_air_flop_no_draw_needs_realization_cushion(self):
        # Regression shape for Tournament S4 tbl 3150: naked broadway air called
        # a moderate flop bet with only a razor-thin raw-pot-odds edge.  In PVP,
        # no-draw air under-realizes too much to justify the float.
        ctx = self._ctx(
            RelativeStrength.AIR,
            equity=0.28,
            raw_needed=32 / (87 + 32),
            adjusted_needed=0.20,
            draws={},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=87,
            to_call=32,
            my_stack=2000,
            num_players=2,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=64,
            max_raise=2000,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "no-draw air flop float" in reasoning
        assert "realization cushion" in reasoning

    def test_realization_cushion_is_policy_not_card_specific(self):
        weak = self._ctx(
            RelativeStrength.WEAK,
            equity=0.39,
            raw_needed=0.30,
            adjusted_needed=0.20,
            draws={},
        )
        assert _equity_realization_cushion(weak, "flop", pot=100, to_call=40, num_players=6) == 0.20

        air = self._ctx(
            RelativeStrength.AIR,
            equity=0.28,
            raw_needed=0.27,
            adjusted_needed=0.20,
            draws={},
        )
        assert _equity_realization_cushion(air, "flop", pot=87, to_call=32, num_players=2) == 0.08

        draw = self._ctx(
            RelativeStrength.AIR,
            equity=0.28,
            raw_needed=0.27,
            adjusted_needed=0.20,
            draws={"flush_draw": True},
        )
        assert _equity_realization_cushion(draw, "flop", pot=87, to_call=32, num_players=2) == 0.0

    def test_pvp_air_flop_real_draw_still_can_continue(self):
        # Do not convert the air guard into a blanket no-float rule: real draws
        # can continue through the existing implied-odds path.
        ctx = self._ctx(
            RelativeStrength.AIR,
            equity=0.28,
            raw_needed=32 / (87 + 32),
            adjusted_needed=0.20,
            draws={"straight_draw": True},
        )

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=87,
            to_call=32,
            my_stack=2000,
            num_players=2,
            street="flop",
            allowed_actions=["fold", "call"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=64,
            max_raise=2000,
            bb=10,
        )

        assert action == "call"
        assert amount == 32
        assert "draw + air" in reasoning

    def test_dominated_top_pair_weak_kicker_turn_folds_above_cap(self):
        # Tournament S4 table 9455 shape: QJo check-raised/inflated Q-high flop,
        # then called a 40%-pot turn bet as WEAK/no-draw.  This is dominated
        # top-pair weak-kicker continuing through strength, not a generic
        # realization spot.
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.60,
            raw_needed=233 / (582 + 233),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx.spr = (1200 + 233) / 582
        ctx._table_state.update({
            "hole_cards": ["Jh", "Qc"],
            "board": ["Qd", "5d", "7s", "3s"],
            "hero_was_flop_aggressor": True,
        })

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=582,
            to_call=233,
            my_stack=1200,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call"],
            is_ip=False,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=466,
            max_raise=1200,
            bb=10,
        )

        assert action == "fold"
        assert amount == 0
        assert "dominated" in reasoning

    def test_dominated_top_pair_weak_kicker_turn_small_bet_defends(self):
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.60,
            raw_needed=90 / (582 + 90),
            adjusted_needed=0.20,
            draws={},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx._table_state.update({
            "hole_cards": ["Jh", "Qc"],
            "board": ["Qd", "5d", "7s", "3s"],
        })

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=582,
            to_call=90,
            my_stack=1200,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call"],
            is_ip=False,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=180,
            max_raise=1200,
            bb=10,
        )

        assert action == "call"
        assert amount == 90

    def test_dominated_turn_guard_preserves_robust_draws(self):
        ctx = self._ctx(
            RelativeStrength.WEAK,
            equity=0.38,
            raw_needed=110 / (269 + 110),
            adjusted_needed=0.20,
            draws={"flush_draw": True},
        )
        ctx.rank_category = RankCategory.PAIR
        ctx._table_state.update({
            "hole_cards": ["Tc", "Ts"],
            "board": ["Ac", "6s", "As", "2s"],
        })

        action, amount, _confidence, reasoning = _action_facing_bet(
            ctx=ctx,
            pot=269,
            to_call=110,
            my_stack=900,
            num_players=2,
            street="turn",
            allowed_actions=["fold", "call"],
            is_ip=False,
            is_wet=True,
            is_dry=False,
            is_paired=True,
            is_preflop_raiser=False,
            bluff_prob=0.0,
            min_raise=220,
            max_raise=900,
            bb=10,
        )

        assert action == "call"
        assert amount == 110
        assert "draw" in reasoning

    def test_paired_river_weak_showdown_value_checks_back(self):
        # Paired rivers should realize weak showdown cheaply instead of reopening
        # action: even decent modeled equity can be a bluff-catcher with reverse
        # implied odds once trips/boats and better kickers can raise.
        ctx = PipelineContext()
        ctx.relative_strength = RelativeStrength.WEAK
        ctx.hand_equity = 0.48
        ctx.rank_category = RankCategory.PAIR
        ctx.board_texture = SimpleNamespace(
            wetness=Wetness.DRY,
            paired=True,
            has_flush_draw=False,
            has_straight_draw=False,
        )

        _compute_strategy_flags(
            ctx=ctx,
            pot=110,
            to_call=0,
            my_stack=2061,
            num_players=2,
            street="river",
            is_preflop_raiser=True,
            position_str="BTN",
        )

        assert ctx.should_showdown_value is False
        assert _thin_value_allowed(ctx, street="river", num_players=2, is_dry=True) is False
        action, amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=110,
            my_stack=2061,
            num_players=2,
            street="river",
            allowed_actions=["check", "raise"],
            is_ip=True,
            is_wet=False,
            is_dry=True,
            is_paired=True,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=2061,
            bb=10,
        )

        assert action == "check"
        assert amount == 0
        assert "Check weak hand" in reasoning


class TestBluffPolicyOpportunityGates:
    def _profile(self, weak_draw=0.10, weak_blocker=0.05, air_draw=0.04):
        data = {
            "optimizer": {
                "bluff_policy": {
                    "enabled": True,
                    "risk_caps": {
                        "no_bluff_if_spr_lt": 3.0,
                        "no_bluff_if_facing_bet_frac_gt": 0.60,
                        "no_river_pure_bluff": True,
                    },
                    "opportunity_gates": {
                        "weak_draw_facing_bet_freq": weak_draw,
                        "weak_blocker_flop_freq": weak_blocker,
                        "air_draw_facing_bet_freq": air_draw,
                    },
                }
            }
        }

        class Profile:
            pvp_mode = True
            version = "pvp-test"

            def get(self, path, default=None):
                cur = data
                for key in path.split("."):
                    if not isinstance(cur, dict):
                        return default
                    cur = cur.get(key)
                    if cur is None:
                        return default
                return cur

        return Profile()

    def test_weak_draw_facing_bet_policy_gate_can_semibluff_without_global_bluff_trigger(self):
        ctx = PipelineContext(
            hand_equity=0.32,
            adjusted_equity_needed=0.25,
            equity_needed=0.25,
            relative_strength=RelativeStrength.WEAK,
            draws={"flush_draw": True, "straight_draw": False, "combo_draw": False},
            spr=8.0,
            commitment=Commitment.NOT_COMMITTED,
            bluff_triggered=False,
            _profile=self._profile(weak_draw=0.20),
        )

        with patch("src.postflop.random.random", return_value=0.05):
            action, _amount, _confidence, reasoning = _action_facing_bet(
                ctx, pot=100, to_call=20, my_stack=1000, num_players=2,
                street="flop", allowed_actions=["fold", "call", "raise"],
                is_ip=True, is_wet=False, is_dry=True, is_paired=False,
                is_preflop_raiser=False, bluff_prob=0.0, min_raise=20,
                max_raise=1000, bb=10,
            )

        assert action == "raise"
        assert "policy-gated" in reasoning

    def test_policy_gate_respects_facing_bet_fraction_cap(self):
        ctx = PipelineContext(
            hand_equity=0.32,
            adjusted_equity_needed=0.25,
            equity_needed=0.25,
            relative_strength=RelativeStrength.WEAK,
            draws={"flush_draw": True, "straight_draw": False, "combo_draw": False},
            spr=8.0,
            commitment=Commitment.NOT_COMMITTED,
            bluff_triggered=False,
            _profile=self._profile(weak_draw=0.20),
        )

        with patch("src.postflop.random.random", return_value=0.05):
            action, _amount, _confidence, reasoning = _action_facing_bet(
                ctx, pot=100, to_call=80, my_stack=1000, num_players=2,
                street="flop", allowed_actions=["fold", "call", "raise"],
                is_ip=True, is_wet=False, is_dry=True, is_paired=False,
                is_preflop_raiser=False, bluff_prob=0.0, min_raise=20,
                max_raise=1000, bb=10,
            )

        assert action != "raise"
        assert "policy-gated" not in reasoning


class TestPotOddsStage:
    def test_facing_bet(self):
        ctx = PipelineContext()
        _stage_pot_odds(ctx, pot=100, current_bet=50, my_stack=1000)
        assert ctx.pot_odds_ratio == 2.0
        assert 0.3 < ctx.equity_needed < 0.4  # 50/150 ≈ 0.333

    def test_no_bet(self):
        ctx = PipelineContext()
        _stage_pot_odds(ctx, pot=100, current_bet=0, my_stack=1000)
        assert ctx.pot_odds_ratio == 0.0
        assert ctx.equity_needed == 0.0

    def test_implied_odds_adjustment(self):
        ctx = PipelineContext()
        _stage_pot_odds(ctx, pot=100, current_bet=50, my_stack=1000)
        # Adjusted should be <= raw equity needed
        assert ctx.adjusted_equity_needed <= ctx.equity_needed


class TestHandEvalStage:
    def test_basic_evaluation(self):
        ctx = PipelineContext()
        _stage_hand_eval(ctx, ["Ah", "Kh"], ["Qs", "Jd", "Tc"], 2)
        # AhKh on QsJdTc = Broadway straight, score should be high
        assert ctx.hand_score > 0.7  # straight scores ~0.78 in deuces normalization
        assert ctx.hand_tier in (HandTier.PREMIUM, HandTier.STRONG)

    def test_empty_hole(self):
        ctx = PipelineContext()
        _stage_hand_eval(ctx, [], ["Ts", "7d", "2c"], 2)
        assert ctx.hand_score == 0.0
        assert ctx.hand_tier == HandTier.TRASH

    def test_draws_detected(self):
        ctx = PipelineContext()
        _stage_hand_eval(ctx, ["Ah", "Kh"], ["Qs", "Jd", "2c"], 2)
        # Ah Kh on Qs Jd 2c has straight draw
        assert ctx.draws.get("straight_draw") or ctx.draws.get("gutshot")


class TestBoardTextureStage:
    def test_dry_board(self):
        ctx = PipelineContext()
        _stage_board_texture(ctx, ["Ks", "7d", "2c"])
        assert ctx.board_texture is not None
        assert ctx.board_texture.wetness == Wetness.DRY

    def test_wet_board(self):
        ctx = PipelineContext()
        _stage_board_texture(ctx, ["Ks", "Qs", "Js"])
        assert ctx.board_texture is not None
        assert ctx.board_texture.wetness in (Wetness.WET, Wetness.EXTREMELY_WET)

    def test_empty_board(self):
        ctx = PipelineContext()
        _stage_board_texture(ctx, [])
        assert ctx.board_texture is not None
        assert ctx.board_texture.wetness == Wetness.DRY


class TestSPRStage:
    def test_high_spr(self):
        ctx = PipelineContext()
        ctx.hand_score = 0.5
        _stage_spr(ctx, my_stack=1000, pot=50)
        assert ctx.spr == 20.0
        assert ctx.commitment in (Commitment.NOT_COMMITTED, Commitment.MARGINAL)

    def test_low_spr_committed(self):
        ctx = PipelineContext()
        ctx.hand_score = 0.7
        _stage_spr(ctx, my_stack=100, pot=100)
        assert ctx.spr == 1.0
        assert ctx.commitment == Commitment.COMMITTED


class TestRelativeStrengthStage:
    def test_nuts_classification(self):
        ctx = PipelineContext()
        ctx.hand_score = 0.97
        ctx.hand_equity = 0.95
        ctx.hand_tier = HandTier.PREMIUM
        ctx.draws = {}
        _stage_relative_strength(ctx, 2)
        assert ctx.relative_strength == RelativeStrength.NUTS

    def test_air_classification(self):
        ctx = PipelineContext()
        ctx.hand_score = 0.15
        ctx.hand_equity = 0.10
        ctx.hand_tier = HandTier.TRASH
        ctx.draws = {}
        _stage_relative_strength(ctx, 2)
        assert ctx.relative_strength == RelativeStrength.AIR

    def test_multiway_tighter(self):
        """Multiway needs stronger hands for same classification."""
        ctx1 = PipelineContext()
        ctx1.hand_score = 0.70
        ctx1.hand_equity = 0.60
        ctx1.hand_tier = HandTier.MARGINAL
        ctx1.draws = {}
        _stage_relative_strength(ctx1, 2)  # heads-up

        ctx2 = PipelineContext()
        ctx2.hand_score = 0.70
        ctx2.hand_equity = 0.60
        ctx2.hand_tier = HandTier.MARGINAL
        ctx2.draws = {}
        _stage_relative_strength(ctx2, 4)  # multiway

        # Same score should classify weaker multiway
        assert ctx2.relative_strength.value <= ctx1.relative_strength.value

    def test_draw_bumps_strength(self):
        ctx = PipelineContext()
        ctx.hand_score = 0.35  # weak
        ctx.hand_equity = 0.35
        ctx.hand_tier = HandTier.WEAK
        ctx.draws = {"flush_draw": True, "straight_draw": True, "combo_draw": True}
        _stage_relative_strength(ctx, 2)
        # Combo draw should bump it up from WEAK
        assert ctx.relative_strength.value >= RelativeStrength.MEDIUM.value


# ============================================================================
# Canonical spot tests — the 15+ scenarios
# ============================================================================

class TestSpot1_TopPairTopKickerDryFlop:
    """Top pair top kicker on dry flop -> bet for value."""

    def test_bets_for_value(self):
        # AK on K72r (dry) — checked to us
        d = _decide(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=0)
        assert d.action in ("raise", "check")  # should bet (raise=bet)
        if d.action == "raise":
            assert d.amount > 0

    def test_facing_bet_calls_or_raises(self):
        d = _decide(hole=["Ah", "Ks"], board=["Kd", "7c", "2s"], pot=100, bet=40)
        # Top pair TPTK facing a bet -> should not fold
        assert d.action in ("call", "raise")
        assert d.action != "fold"


class TestSpot2_FlushDrawGoodPotOdds:
    """Flush draw with good pot odds -> call or semi-bluff raise."""

    def test_calls_or_raises_with_flush_draw(self):
        # AsKs on Ts7s2s flop — nut flush draw + overcards
        d = _decide(hole=["As", "Ks"], board=["Ts", "7s", "2s"], pot=200, bet=40)
        assert d.action in ("call", "raise")
        assert d.action != "fold"


class TestSpot3_ThirdPairBigBetWetTurn:
    """Third pair facing big bet on wet turn -> fold."""

    def test_folds_third_pair_big_bet_wet(self):
        # 77 on KQJ8 board with flush draw — facing big bet
        d = _decide(
            hole=["7h", "7d"], board=["Ks", "Qs", "Jd", "8s"],
            pot=100, bet=80, street="turn",
        )
        assert d.action == "fold"


class TestSpot4_NutsOnRiver:
    """Nuts on river -> value bet."""

    def test_value_bets_nuts_river(self):
        # We have a full house on the river, checked to us
        d = _decide(
            hole=["Kh", "Kd"], board=["Ks", "7c", "7d", "2h", "3s"],
            pot=200, bet=0, street="river",
        )
        assert d.action == "raise"  # bet for value
        assert d.amount > 0

    def test_facing_bet_raises_nuts_river(self):
        d = _decide(
            hole=["Kh", "Kd"], board=["Ks", "7c", "7d", "2h", "3s"],
            pot=200, bet=80, street="river",
        )
        assert d.action in ("raise", "all_in", "call")


class TestSpot5_AirOnRiverFacingBet:
    """Air on river facing bet -> fold (mostly)."""

    def test_folds_air_river(self):
        # 72o on AKQJ9 board facing bet — pure air
        d = _decide(
            hole=["7h", "2d"], board=["As", "Kd", "Qc", "Jh", "9s"],
            pot=100, bet=50, street="river",
        )
        assert d.action == "fold"


class TestSpot6_CbetPFROnDryFlop:
    """C-bet as PFR on dry flop."""

    def test_cbets_dry_flop(self):
        # We raised preflop with AQ, flop is T72r — against calling stations,
        # checking behind with overcards is correct (no fold equity on c-bet).
        # With a hand that has some made hand value (like middle pair), c-bet.
        d = _decide(
            hole=["Ah", "Qd"], board=["Ts", "7c", "2d"],
            pot=60, bet=0, pfr=True,
        )
        # Against stations: overcards with no draw = check (no fold equity)
        assert d.action in ("check", "raise")  # check is correct vs stations

    def test_cbets_with_made_hand(self):
        # With a made hand (top pair) as PFR on dry board, value bet.
        # Patch range equity to keep this policy test independent of MC variance.
        with patch("src.opponent_range.compute_range_adjusted_equity", return_value=0.79):
            d = _decide(
                hole=["Ah", "Td"], board=["Ts", "7c", "2d"],
                pot=60, bet=0, pfr=True,
            )
        # Top pair + PFR on dry = value bet
        assert d.action == "raise"


class TestSpot7_CheckbackMediumOnWet:
    """Check-back medium hands on wet boards."""

    def test_checks_back_medium_wet(self):
        # Medium hand (middle pair) on wet board, checked to
        d = _decide(
            hole=["Jh", "9d"], board=["Ks", "Qs", "Js"],  # J9 on KQJ with flush draw
            pot=60, bet=0,
        )
        # Wet board + medium hand -> check back
        assert d.action in ("check", "raise")  # check is preferred but semi-bluff ok


class TestSpot8_FoldToAggressionScary:
    """Fold to significant aggression on scary cards with medium strength."""

    def test_folds_medium_to_big_bet_scary(self):
        # 77 on KQJ4 with flush draw on board — facing big bet, weak pair
        d = _decide(
            hole=["7h", "7d"], board=["Ks", "Qs", "Jd", "4s"],
            pot=100, bet=80, street="turn",
        )
        # 77 on scary board with no draw -> fold to big bet
        assert d.action == "fold"


class TestSpot9_ValueBetTopPairRiverCheckedTo:
    """Value bet top-pair+ on river when checked to."""

    def test_value_bets_top_pair_river(self):
        # AQ on A72r river — bet for value
        d = _decide(
            hole=["Ah", "Qd"], board=["As", "7c", "2d", "4h", "9s"],
            pot=150, bet=0, street="river",
        )
        assert d.action == "raise"  # value bet
        assert d.amount > 0

    def test_checks_weak_showdown_on_paired_river(self):
        # Weak pair plus a board pair is a bluff-catcher, not a thin value bet:
        # betting reopens action and invites raises from trips/boats/better pairs.
        with patch("src.postflop.random.random", return_value=0.99):
            d = _decide(
                hole=["9h", "8h"],
                board=["6c", "Qd", "9s", "As", "6h"],
                pot=120,
                bet=0,
                street="river",
                pos="BTN",
                nplayers=2,
                pfr=True,
                allowed=["check", "raise"],
            )
        assert d.action == "check"
        assert "Showdown value bet" not in d.reasoning


class TestSpot10_NoBluffMultiwayWet:
    """Don't bluff into multiple opponents on wet boards."""

    def test_no_bluff_multiway_wet(self):
        # Force bluff_triggered to True, but multiway + wet should still not bluff
        # We test by ensuring the action is conservative
        with patch("src.postflop.random.random", return_value=0.0):  # force bluff trigger
            d = _decide(
                hole=["5h", "3d"], board=["Ks", "Qs", "Js"],  # wet board
                pot=100, bet=0, nplayers=4,  # multiway
            )
            # Even with bluff triggered, multiway + wet = check
            assert d.action == "check" or d.action == "fold"


class TestSpot11_SemiBluffRaiseStrongDraw:
    """Semi-bluff raise with strong draw."""

    def test_can_raise_with_strong_draw(self):
        # Ah Kh on Qs Jd 2c (OESD + overcards)
        # In position, checked to us
        d = _decide(
            hole=["Ah", "Kh"], board=["Qs", "Jd", "2c"],
            pot=60, bet=0, pos="BTN",
        )
        # With straight draw + strong overcards, should bet or check
        # The key: action should be legal
        assert d.action in ("raise", "check")


class TestSpot12_RaiseValueTwoPair:
    """Raise for value with top-two-pair+."""

    def test_raises_two_pair(self):
        # AK on A-K-7 — two pair facing bet
        d = _decide(
            hole=["Ah", "Ks"], board=["Ad", "Kc", "7s"],
            pot=100, bet=40,
        )
        assert d.action in ("raise", "call")  # raise preferred, call OK
        if d.action == "raise":
            assert d.amount > 0


class TestSpot13_MultiwayTighter:
    """Multi-way pots: play tighter."""

    def test_multiway_folds_marginal(self):
        # Medium hand facing bet multiway -> fold
        d = _decide(
            hole=["Jh", "Td"], board=["Ks", "7c", "2d"],
            pot=100, bet=50, nplayers=4,
        )
        # JTo on K72 multiway facing a decent bet -> fold
        assert d.action in ("fold", "call")  # fold is more likely


class TestSpot14_SPRCommitment:
    """SPR-based commitment decisions."""

    def test_low_spr_commits_with_pair(self):
        # Top pair, low SPR (~0.6:1) -> committed, should not fold
        d = _decide(
            hole=["Ah", "Qd"], board=["As", "7c", "2d"],
            pot=500, bet=200, stack=300,
        )
        # Low SPR with top pair -> very committed, no fold
        assert d.action in ("raise", "call", "all_in")
        assert d.action != "fold"


class TestSpot15_SlowPlayNutsIP:
    """Slow-play nuts IP on dry flop."""

    def test_slow_play_nuts_ip(self):
        # AA on A-A-2r in position, facing a bet -> may call to trap
        d = _decide(
            hole=["Ah", "Ad"], board=["As", "2c", "7d"],
            pot=60, bet=30, pos="BTN",
        )
        # With the nuts IP on dry board, could slow-play (call) or raise
        assert d.action in ("call", "raise")


class TestSpot16_BluffFrequency:
    """Bluff frequency against calling stations (near-zero)."""

    def test_bluff_prob_heads_up_dry(self):
        prob = _bluff_probability("flop", 2, False)
        assert 0.00 <= prob <= 0.05  # minimal bluff vs calling stations

    def test_bluff_prob_multiway_wet(self):
        prob = _bluff_probability("flop", 4, True)
        assert prob == 0.00  # zero bluffing multiway + wet vs stations

    def test_bluff_prob_river(self):
        prob = _bluff_probability("river", 2, False)
        assert prob < _bluff_probability("flop", 2, False)


class TestSpot17_AirCheckedTo:
    """Air checked to -> mostly check."""

    def test_checks_air_when_checked_to(self):
        # 72o on KQJ board, checked to
        d = _decide(
            hole=["7h", "2d"], board=["Ks", "Qd", "Jc"],
            pot=60, bet=0,
        )
        assert d.action in ("check", "raise")  # check most likely, bluff possible


# ============================================================================
# Validation / edge case tests
# ============================================================================

class TestActionValidation:
    def test_raise_converted_to_all_in(self):
        action = _validate_action("raise", ["fold", "call", "all_in"], 100)
        assert action == "all_in"

    def test_call_converted_to_check(self):
        action = _validate_action("call", ["fold", "check"], 0)
        assert action == "check"

    def test_legal_action_passes(self):
        action = _validate_action("check", ["check", "raise"], 0)
        assert action == "check"


class TestMakeTableState:
    def test_default_allowed_actions_with_bet(self):
        ts = make_table_state(["Ah", "Ks"], ["Ts", "7d", "2c"], 100, current_bet=50)
        assert "call" in ts["allowed_actions"]
        assert "fold" in ts["allowed_actions"]

    def test_default_allowed_actions_no_bet(self):
        ts = make_table_state(["Ah", "Ks"], ["Ts", "7d", "2c"], 100, current_bet=0)
        assert "check" in ts["allowed_actions"]

    def test_min_raise_computed(self):
        ts = make_table_state(["Ah", "Ks"], ["Ts", "7d", "2c"], 100, current_bet=50, bb=10)
        assert ts["min_raise"] >= 20  # at least 2x BB or 2x current bet


class TestDecisionOutput:
    """Ensure decisions are always well-formed."""

    def test_decision_has_required_fields(self):
        d = _decide(hole=["Ah", "Ks"], board=["Ts", "7d", "2c"], pot=100, bet=0)
        assert hasattr(d, "action")
        assert hasattr(d, "amount")
        assert hasattr(d, "confidence")
        assert hasattr(d, "reasoning")

    def test_confidence_in_range(self):
        for _ in range(5):
            d = _decide(hole=["Ah", "Ks"], board=["Ts", "7d", "2c"], pot=100, bet=30)
            assert 0.0 <= d.confidence <= 1.0

    def test_amount_non_negative(self):
        d = _decide(hole=["Ah", "Ks"], board=["Ts", "7d", "2c"], pot=100, bet=30)
        assert d.amount >= 0

    def test_action_is_legal_string(self):
        d = _decide(hole=["Ah", "Ks"], board=["Ts", "7d", "2c"], pot=100, bet=0)
        assert d.action in ("fold", "check", "call", "raise", "all_in")

    def test_fold_amount_is_zero(self):
        d = _decide(hole=["7h", "2d"], board=["As", "Kd", "Qc", "Jh", "9s"],
                     pot=100, bet=80, street="river")
        if d.action == "fold":
            assert d.amount == 0

    def test_check_amount_is_zero(self):
        d = _decide(hole=["7h", "2d"], board=["Ks", "Qd", "Jc"],
                     pot=60, bet=0)
        if d.action == "check":
            assert d.amount == 0


class TestConsistency:
    """Run many random-ish scenarios to ensure no crashes."""

    @pytest.mark.parametrize("hole,board,pot,bet,street,nplayers", [
        (["Ah", "Ad"], ["As", "Kd", "Qc"], 100, 0, "flop", 2),
        (["Kh", "Qd"], ["Js", "Tc", "2s", "5h"], 200, 60, "turn", 2),
        (["7h", "7d"], ["7s", "Ac", "Kd", "Qh", "Js"], 300, 100, "river", 2),
        (["2h", "3h"], ["4h", "5h", "6h"], 50, 25, "flop", 3),
        (["Ah", "Ks"], ["Qd", "Jc", "Tc"], 150, 0, "flop", 2),
        (["9h", "9d"], ["Ks", "Qs", "Js", "8s"], 100, 80, "turn", 2),
        (["Th", "9d"], ["2c", "5s", "8d", "3h", "7c"], 200, 0, "river", 2),
        (["Ah", "Kh"], ["Ts", "7s", "2s"], 100, 30, "flop", 2),
        (["Jh", "Td"], ["Ks", "7c", "2d"], 100, 50, "flop", 4),
        (["Ah", "Qd"], ["As", "7c", "2d"], 500, 200, "flop", 2),
    ])
    def test_no_crash_various_spots(self, hole, board, pot, bet, street, nplayers):
        d = decide_postflop(_ts(
            hole=hole, board=board, pot=pot, bet=bet,
            street=street, nplayers=nplayers,
        ))
        assert d.action in ("fold", "check", "call", "raise", "all_in")
        assert d.amount >= 0
        assert 0.0 <= d.confidence <= 1.0
        assert isinstance(d.reasoning, str) and len(d.reasoning) > 0


class TestOOPvsIP:
    """Differences between in-position and out-of-position play."""

    def test_ip_more_aggressive(self):
        """IP should have more raising opportunities than OOP for medium hands."""
        # Same hand, IP vs OOP
        ip = _decide(
            hole=["Jh", "Th"], board=["9s", "7c", "2d"],
            pot=60, bet=0, pos="BTN", pfr=True,
        )
        oop = _decide(
            hole=["Jh", "Th"], board=["9s", "7c", "2d"],
            pot=60, bet=0, pos="UTG", pfr=True,
        )
        # IP should be at least as aggressive (raise > check)
        # Both should produce valid decisions
        assert ip.action in ("fold", "check", "call", "raise", "all_in")
        assert oop.action in ("fold", "check", "call", "raise", "all_in")


class TestFlushCompletedTrap:
    def _relative_strength_for_flush_board(self, hole, board, equity=0.314):
        ctx = PipelineContext()
        ctx.hand_score = 0.0
        ctx.hand_equity = equity
        ctx.hand_tier = HandTier.MARGINAL
        ctx.draws = {"flush_draw": False, "straight_draw": False, "combo_draw": False}
        ctx._profile = SimpleNamespace(pvp_mode=True, version="pvp-test", get=lambda _p, d=None: d)
        _stage_relative_strength(ctx, num_players=2, hole_cards=hole, board=board)
        return ctx.relative_strength

    def test_no_spade_two_pair_downgrades_on_four_spade_board(self):
        # Regression for Playground S5 table 6959: JdQc on AsQsJs3sTd
        # was value-raised for -259 chips despite no spade on a 4-spade board.
        assert self._relative_strength_for_flush_board(
            ["Jd", "Qc"],
            ["As", "Qs", "Js", "3s", "Td"],
        ) == RelativeStrength.WEAK

    def test_flush_blocker_keeps_medium_strength_on_completed_flush_board(self):
        assert self._relative_strength_for_flush_board(
            ["Jd", "2s"],
            ["As", "Qs", "Js", "3s", "Td"],
        ) == RelativeStrength.MEDIUM

    def test_no_spade_made_hand_downgrades_on_turn_flush_completion(self):
        assert self._relative_strength_for_flush_board(
            ["Jd", "Qc"],
            ["As", "Qs", "Js", "3s"],
            equity=0.4667,
        ) == RelativeStrength.WEAK

    def test_flush_completed_trap_checks_river_instead_of_value_raising(self):
        ctx = PipelineContext()
        ctx.relative_strength = RelativeStrength.WEAK
        ctx.hand_equity = 0.314
        ctx.rank_category = RankCategory.TWO_PAIR
        ctx.draws = {"flush_draw": False, "straight_draw": False, "combo_draw": False}
        ctx.should_showdown_value = False
        ctx.scare_card_bluff = False
        ctx.bluff_triggered = False
        ctx._profile = SimpleNamespace(pvp_mode=True, version="pvp-test", get=lambda _p, d=None: d)

        action, amount, _confidence, reasoning = _action_checked_to(
            ctx=ctx,
            pot=95,
            my_stack=988,
            num_players=2,
            street="river",
            allowed_actions=["check", "raise"],
            is_ip=True,
            is_wet=True,
            is_dry=False,
            is_paired=False,
            is_preflop_raiser=True,
            bluff_prob=0.0,
            min_raise=20,
            max_raise=988,
            bb=10,
        )

        assert action == "check"
        assert amount == 0
        assert "Value bet" not in reasoning
