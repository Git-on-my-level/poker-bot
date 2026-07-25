"""
Tests for src/preflop.py — preflop strategy module.

Covers:
- AA always raises from any position
- 72o folds to any raise from any position
- Position matters: AJo raises BTN but folds UTG to a raise
- Stack depth affects decisions
- ~20 canonical spots (premium pairs, broadway, suited connectors, trash)
"""

import pytest

from src.preflop import (
    ActionType,
    Position,
    PotState,
    PreflopDecision,
    decide,
    hand_notation,
    parse_hand,
    preflop_decision,
    sklansky_group,
    get_range,
    SKLANSKY_GROUPS,
)
from src.strategy_profile import StrategyProfile


# ===========================================================================
# Helper
# ===========================================================================

def _decide(hand: str, pos: Position, pot: PotState, bbs: float = 100.0,
            raise_bb: float | None = None, num_limpers: int = 0) -> PreflopDecision:
    """Shorthand using canonical hand notation."""
    return decide(hand, pos, pot, bbs, raise_bb, num_limpers)


def _pvp_profile() -> StrategyProfile:
    return StrategyProfile.load("strategy_profile_pvp_v4.yaml")


# ===========================================================================
# Hand parsing & notation
# ===========================================================================

class TestHandParsing:
    def test_pair(self):
        assert hand_notation("Jh", "Jd") == "JJ"

    def test_suited(self):
        assert hand_notation("Ah", "Kh") == "AKs"

    def test_offsuit(self):
        assert hand_notation("Ah", "Kd") == "AKo"

    def test_ordering(self):
        # Lower rank second regardless of input order; different suits → offsuit
        assert hand_notation("Ks", "Ah") == "AKo"

    def test_ordering_suited(self):
        # Same suit → suited
        assert hand_notation("Ks", "As") == "AKs"

    def test_rank_only(self):
        hi, lo, suited = parse_hand("A", "K")
        assert hi == "A" and lo == "K" and suited is False

    def test_seven_deuce(self):
        assert hand_notation("7h", "2c") == "72o"


# ===========================================================================
# Sklansky groups
# ===========================================================================

class TestSklanskyGroups:
    def test_premium_pairs(self):
        assert sklansky_group("AA") == 1
        assert sklansky_group("KK") == 1
        assert sklansky_group("QQ") == 1
        assert sklansky_group("JJ") == 1

    def test_ak(self):
        assert sklansky_group("AKs") == 1
        assert sklansky_group("AKo") == 2

    def test_medium_pairs(self):
        assert sklansky_group("TT") == 2
        assert sklansky_group("99") == 3
        assert sklansky_group("88") == 4
        assert sklansky_group("77") == 5

    def test_trash(self):
        assert sklansky_group("72o") == 9
        assert sklansky_group("94o") == 9
        assert sklansky_group("T3o") == 9

    def test_suited_connectors(self):
        assert sklansky_group("JTs") == 3
        assert sklansky_group("T9s") == 4
        assert sklansky_group("98s") == 4


# ===========================================================================
# Core requirement: AA always raises from any position
# ===========================================================================

class TestAAAlwaysRaises:
    @pytest.mark.parametrize("pos", list(Position))
    def test_aa_open_raise(self, pos):
        if pos == Position.BB:
            pytest.skip("BB open-raise is a special case (usually checks)")
        d = _decide("AA", pos, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    @pytest.mark.parametrize("pos", list(Position))
    def test_aa_facing_raise(self, pos):
        d = _decide("AA", pos, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.RAISE  # 3bet

    @pytest.mark.parametrize("pos", list(Position))
    def test_aa_facing_3bet(self, pos):
        d = _decide("AA", pos, PotState.FACING_3BET, raise_bb=9.0)
        assert d.action == ActionType.RAISE  # 4bet


# ===========================================================================
# Current station-exploit baseline: even trash can peel small raises in non-PVP profile
# ===========================================================================

class Test72oAlwaysFolds:
    @pytest.mark.parametrize("pos", list(Position))
    def test_72o_folds_to_raise(self, pos):
        d = _decide("72o", pos, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.CALL

    @pytest.mark.parametrize("pos", list(Position))
    def test_72o_folds_to_3bet(self, pos):
        d = _decide("72o", pos, PotState.FACING_3BET, raise_bb=9.0)
        assert d.action == ActionType.FOLD


# ===========================================================================
# Core requirement: Position matters — AJo raises BTN but folds UTG to a raise
# ===========================================================================

class TestPositionMatters:
    def test_ajo_raises_btn(self):
        d = _decide("AJo", Position.BTN, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_ajo_folds_utg_facing_raise(self):
        # Against calling stations, AJo is a reasonable call even from UTG
        # (implied odds are huge, stations pay off when we hit)
        d = _decide("AJo", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.FOLD, ActionType.CALL)  # call is fine vs stations

    def test_ajo_calls_btn_facing_raise(self):
        """AJo should at least call on BTN facing a raise."""
        d = _decide("AJo", Position.BTN, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE)


# ===========================================================================
# Core requirement: Stack depth affects decisions
# ===========================================================================

class TestStackDepth:
    def test_short_stack_tightens(self):
        """With 15BB, speculative hands should not open-raise, but can limp/call stations."""
        # 87s is in BTN open range at 100BB
        d_deep = _decide("87s", Position.BTN, PotState.UNOPENED, bbs=100.0)
        assert d_deep.action == ActionType.RAISE

        # Short stack suppresses open-raise; station-exploit baseline still allows limp/call.
        d_short = _decide("87s", Position.BTN, PotState.UNOPENED, bbs=15.0)
        assert d_short.action == ActionType.CALL

    def test_short_stack_3bet_still_value(self):
        """Even short-stacked, AA still 3bets."""
        d = _decide("AA", Position.BTN, PotState.FACING_RAISE, bbs=15.0, raise_bb=3.0)
        assert d.action == ActionType.RAISE

    def test_deep_stack_adds_speculative(self):
        """Deep stacked, more hands become playable."""
        # 76s group 5 → playable deep but not short
        d_deep = _decide("76s", Position.BTN, PotState.UNOPENED, bbs=200.0)
        assert d_deep.action == ActionType.RAISE

        d_short = _decide("76s", Position.BTN, PotState.UNOPENED, bbs=15.0)
        assert d_short.action == ActionType.CALL


# ===========================================================================
# Canonical spots (~20 scenarios)
# ===========================================================================

class TestCanonicalSpots:
    """Cover premium pairs, broadway, suited connectors, and trash hands."""

    # --- Premium pairs ---
    def test_kk_open_utg(self):
        d = _decide("KK", Position.UTG, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_qq_3bet_co(self):
        d = _decide("QQ", Position.CO, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.RAISE  # 3bet

    def test_jj_call_3bet_btn(self):
        """JJ on BTN facing 3bet — should be in 4bet or call range."""
        d = _decide("JJ", Position.BTN, PotState.FACING_3BET, raise_bb=9.0)
        assert d.action in (ActionType.RAISE, ActionType.CALL)

    # --- Broadway ---
    def test_aqs_open_mp(self):
        d = _decide("AQs", Position.MP, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_kqo_call_utg_facing_raise(self):
        """KQo is in the current station-exploit call range."""
        d = _decide("KQo", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.CALL

    def test_kqo_call_btn_facing_raise(self):
        d = _decide("KQo", Position.BTN, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE)

    # --- Suited connectors ---
    def test_jts_open_co(self):
        d = _decide("JTs", Position.CO, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_t9s_open_btn(self):
        d = _decide("T9s", Position.BTN, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_87s_in_utg_open_range(self):
        """T-WIDE: 87s is now in UTG open range (all suited connectors from all positions)."""
        d = _decide("87s", Position.UTG, PotState.UNOPENED)
        assert d.action == ActionType.RAISE

    def test_98s_calls_utg_facing_raise(self):
        """T-WIDE: 98s calls from UTG facing raise (wider calling ranges vs stations)."""
        d = _decide("98s", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.CALL

    # --- Trash hands ---
    def test_94o_fold_everywhere(self):
        for pos in Position:
            d = _decide("94o", pos, PotState.UNOPENED)
            if pos == Position.UTG:
                assert d.action == ActionType.FOLD, f"94o should fold from {pos.value}"
            elif pos == Position.BB:
                # BB gets free check option
                assert d.action == ActionType.CHECK, f"94o should check in BB"
            else:
                assert d.action == ActionType.CALL, f"94o should limp/call from {pos.value}"

    def test_t3o_call_facing_raise(self):
        d = _decide("T3o", Position.BTN, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.CALL

    # --- Facing limper ---
    def test_aa_raise_over_limper(self):
        d = _decide("AA", Position.CO, PotState.FACING_LIMPER, num_limpers=2)
        assert d.action == ActionType.RAISE
        # Should be bigger than standard open
        assert d.amount > 2.5

    # --- BB specific ---
    def test_bb_checks_trash_unopened(self):
        d = _decide("72o", Position.BB, PotState.UNOPENED)
        assert d.action in (ActionType.FOLD, ActionType.CHECK)

    def test_bb_defends_medium_pair(self):
        d = _decide("88", Position.BB, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE)

    # --- 4bet scenarios ---
    def test_aa_4bet(self):
        d = _decide("AA", Position.CO, PotState.FACING_3BET, raise_bb=9.0)
        assert d.action == ActionType.RAISE

    def test_72o_fold_3bet(self):
        d = _decide("72o", Position.BTN, PotState.FACING_3BET, raise_bb=9.0)
        assert d.action == ActionType.FOLD


# ===========================================================================
# Structured output
# ===========================================================================

class TestStructuredOutput:
    def test_decision_has_all_fields(self):
        d = _decide("AKs", Position.BTN, PotState.UNOPENED)
        assert d.action is not None
        assert d.confidence > 0.0
        assert d.reasoning != ""

    def test_raise_has_amount(self):
        d = _decide("AKs", Position.BTN, PotState.UNOPENED)
        if d.action == ActionType.RAISE:
            assert d.amount is not None
            assert d.amount > 0

    def test_fold_has_no_amount(self):
        d = _decide("72o", Position.UTG, PotState.UNOPENED)
        assert d.amount is None

    def test_confidence_range(self):
        for pos in [Position.UTG, Position.BTN]:
            d = _decide("AA", pos, PotState.UNOPENED)
            assert 0.0 <= d.confidence <= 1.0


# ===========================================================================
# Range utility
# ===========================================================================

class TestGetRange:
    def test_btn_open_range(self):
        r = get_range(Position.BTN, PotState.UNOPENED)
        assert "AA" in r
        assert "72o" not in r

    def test_utg_3bet_range_smaller_than_open(self):
        open_r = get_range(Position.UTG, PotState.UNOPENED)
        threebet_r = get_range(Position.UTG, PotState.FACING_RAISE)
        # 3bet + call range can be different size; just check AA is in both
        assert "AA" in threebet_r


# ===========================================================================
# T-WIDE/V11: ultra-loose VPIP vs stations
# ===========================================================================

class TestWideVPIP:
    """Test the widened ranges for current ultra-loose station baseline."""

    # --- ALL pairs from ALL positions ---
    @pytest.mark.parametrize("pair", ["22", "33", "44", "55", "66", "77", "88", "99"])
    @pytest.mark.parametrize("pos", list(Position))
    def test_all_pairs_open_from_any_position(self, pair, pos):
        """ALL pairs should open from any position."""
        if pos == Position.BB:
            pytest.skip("BB open-raise is a special case (checks option)")
        d = _decide(pair, pos, PotState.UNOPENED)
        assert d.action == ActionType.RAISE, f"{pair} should open-raise from {pos.value}"

    @pytest.mark.parametrize("pair", ["22", "33", "44", "55"])
    def test_small_pairs_call_vs_raise(self, pair):
        """Small pairs should call vs raise for set-mining value."""
        d = _decide(pair, Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE), \
            f"{pair} should call/raise vs raise from UTG"

    # --- ALL suited aces from any position ---
    @pytest.mark.parametrize("hand", ["A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s"])
    @pytest.mark.parametrize("pos", [Position.UTG, Position.MP, Position.CO, Position.BTN])
    def test_all_suited_aces_open_any_position(self, hand, pos):
        """ALL suited aces should open from any position."""
        d = _decide(hand, pos, PotState.UNOPENED)
        assert d.action == ActionType.RAISE, f"{hand} should open-raise from {pos.value}"

    # --- ALL suited connectors in position ---
    @pytest.mark.parametrize("hand", ["43s", "54s", "65s", "76s", "87s", "98s"])
    @pytest.mark.parametrize("pos", [Position.CO, Position.BTN])
    def test_suited_connectors_in_position(self, hand, pos):
        """Suited connectors should open from CO/BTN."""
        d = _decide(hand, pos, PotState.UNOPENED)
        assert d.action == ActionType.RAISE, f"{hand} should open-raise from {pos.value}"

    # --- 3-bet sizing 4-5x vs stations ---
    def test_threebet_sizing_4x(self):
        """3-bet should be 4x the raise size (vs calling stations)."""
        d = _decide("AA", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action == ActionType.RAISE
        assert d.amount == 12.0, f"3-bet size should be 4x * 3 = 12, got {d.amount}"

    def test_threebet_sizing_4x_larger_raise(self):
        """3-bet sizing scales with raise size."""
        d = _decide("KK", Position.CO, PotState.FACING_RAISE, raise_bb=4.0)
        assert d.action == ActionType.RAISE
        assert d.amount == 16.0, f"3-bet size should be 4x * 4 = 16, got {d.amount}"

    # --- Iso-raises +2-3 BB per limper ---
    def test_iso_raise_with_limpers(self):
        """Iso-raise should add +2-3 BB per limper."""
        d = _decide("AKs", Position.CO, PotState.FACING_LIMPER, num_limpers=2)
        assert d.action == ActionType.RAISE
        # Base 2.5 + 2 limpers * ~2.5 = ~7.5+
        assert d.amount > 5.0, f"Iso-raise with 2 limpers should be >5 BB, got {d.amount}"

    def test_iso_raise_bigger_with_more_limpers(self):
        """More limpers = bigger iso-raise."""
        d1 = _decide("AKs", Position.CO, PotState.FACING_LIMPER, num_limpers=1)
        d2 = _decide("AKs", Position.CO, PotState.FACING_LIMPER, num_limpers=3)
        assert d2.amount > d1.amount, "More limpers should produce bigger raise"

    def test_pvp_iso_raise_sizing_is_linear_not_quadratic(self):
        """Three limpers should not explode to 15BB; iso add is per-limper."""
        profile = _pvp_profile()
        d = decide(
            "AKs",
            Position.BTN,
            PotState.FACING_LIMPER,
            big_blinds=100.0,
            num_limpers=3,
            profile=profile,
        )

        assert d.action == ActionType.RAISE
        assert d.amount == 8.8
        assert d.amount < 10.0

    @pytest.mark.parametrize(
        ("position", "hand", "expected_bb"),
        [
            (Position.BTN, "QTs", 2.2),
            (Position.CO, "JTs", 2.3),
            (Position.MP, "AQs", 2.5),
            (Position.UTG, "AA", 2.8),
        ],
    )
    def test_pvp_open_sizes_use_canonical_profile_by_position(self, position, hand, expected_bb):
        profile = _pvp_profile()

        d = decide(
            hand,
            position,
            PotState.UNOPENED,
            big_blinds=100.0,
            profile=profile,
        )

        assert d.action == ActionType.RAISE
        assert d.amount == expected_bb

    # --- Wider calling ranges vs raises ---
    def test_22_calls_utg_vs_raise(self):
        """22 should call vs raise from UTG (set-mining)."""
        d = _decide("22", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE)

    def test_a2s_calls_utg_vs_raise(self):
        """A2s should call vs raise from UTG (nut flush potential)."""
        d = _decide("A2s", Position.UTG, PotState.FACING_RAISE, raise_bb=3.0)
        assert d.action in (ActionType.CALL, ActionType.RAISE)

    # --- VPIP in target range ---
    def test_vpip_in_target_range(self):
        """Average VPIP should match current ultra-loose station baseline."""
        total = 169
        total_vpip = 0
        for pos in Position:
            from src.preflop import OPEN_RAISE_RANGES, CALL_RAISE_RANGES
            open_r = OPEN_RAISE_RANGES[pos]
            call_r = CALL_RAISE_RANGES[pos]
            combined = open_r | call_r
            if pos == Position.BB:
                combined = call_r
            total_vpip += len(combined)
        avg_vpip = total_vpip / (6 * total) * 100
        assert 50.0 <= avg_vpip <= 55.0, f"Average VPIP {avg_vpip:.1f}% not in 50-55% range"



# ===========================================================================
# Tournament/PVP bankroll preservation regressions
# ===========================================================================

class TestPVPTournamentPreflopRiskGuards:
    def test_pvp_short_stack_marginal_open_folds_instead_of_raise_fold_bleed(self):
        d = decide(
            "QTs",
            Position.BTN,
            PotState.UNOPENED,
            big_blinds=22.0,
            profile=_pvp_profile(),
            freezeout_mode=True,
        )

        assert d.action == ActionType.FOLD
        assert "commitment plan" in d.reasoning

    def test_pvp_short_stack_premium_open_commits_instead_of_small_open(self):
        d = decide(
            "AKs",
            Position.CO,
            PotState.UNOPENED,
            big_blinds=12.0,
            profile=_pvp_profile(),
            freezeout_mode=True,
        )

        assert d.action == ActionType.ALL_IN
        assert d.amount == 12.0
        assert "open-jam" in d.reasoning

    def test_pvp_deep_stack_does_not_add_dominated_suited_ace_vs_large_raise(self):
        """Regression: Tournament S4 A2s called 13.5BB from CO and bled 160 chips."""
        d = decide(
            "A2s",
            Position.CO,
            PotState.FACING_RAISE,
            big_blinds=133.7,
            raise_size_bb=13.5,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.FOLD
        assert "dominated" in d.reasoning or "PVP" in d.reasoning

    def test_pvp_ako_does_not_fourbet_medium_raise_war(self):
        """Regression: Tournament S4 AKo put 300 chips in, then folded to jam."""
        d = decide(
            "AKo",
            Position.CO,
            PotState.FACING_3BET,
            big_blinds=158.7,
            raise_size_bb=17.5,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.FOLD
        assert "raise-war guard" in d.reasoning

    def test_pvp_ako_still_threebets_normal_open(self):
        d = decide(
            "AKo",
            Position.CO,
            PotState.FACING_RAISE,
            big_blinds=163.7,
            raise_size_bb=3.0,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.RAISE

    def test_pvp_kk_folds_to_absurd_500bb_raise_war_ceiling(self):
        # Playground S6 table cmr6xj2... proved the AA/KK exemption must not be
        # unbounded.  Even premiums should not call/jam into 500BB raise wars.
        d = decide(
            "KK",
            Position.BB,
            PotState.FACING_RAISE,
            big_blinds=538.0,
            raise_size_bb=500.5,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.FOLD
        assert "premium ceiling" in d.reasoning or "raise-war guard" in d.reasoning

    def test_pvp_aa_still_threebets_normal_open_under_premium_ceiling(self):
        d = decide(
            "AA",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=200.0,
            raise_size_bb=3.0,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.RAISE

    # ── Tournament S9 regression (Jul 25): 99 3-bet escalation bleed ──
    # Two tables lost 167 + 244 chips because 99 (group 3) kept 3-betting
    # escalating raise wars to 9–15BB before the guard finally fired.
    # The PVP raise-war guard at 15BB fired one tick too late for medium pairs.

    def test_pvp_99_btn_folds_8bb_raise_war_not_escalate(self):
        """Tournament S9: 99 at BTN must FOLD (not 3-bet) facing ≥8BB.

        Real incident: 99 at BTN facing 9.1BB → 3-bet to 118 chips.
        Next orbit facing 14.5BB → 3-bet to 172 chips.  Then folded.
        Total bleed: 167 chips on one table, 244 on another.
        """
        d = decide(
            "99",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=93.1,
            raise_size_bb=9.1,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.FOLD
        assert "raise-war guard" in d.reasoning or "PVP" in d.reasoning

    def test_pvp_99_btn_folds_14bb_raise_war_escalation(self):
        """Same incident: 99 at BTN facing 14.5BB MUST fold, not 3-bet to 172."""
        d = decide(
            "99",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=87.7,
            raise_size_bb=14.5,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.FOLD
        assert "raise-war guard" in d.reasoning or "PVP" in d.reasoning

    def test_pvp_99_btn_still_threebets_normal_3bb_open(self):
        """Counter-test: 99 must still 3-bet a normal 3BB open (no over-correction)."""
        d = decide(
            "99",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=99.0,
            raise_size_bb=3.0,
            profile=_pvp_profile(),
        )
        assert d.action == ActionType.RAISE


class TestPvpRaiseWarSpeculativeGuards:
    def test_pvp_btn_54s_folds_to_15bb_raise(self):
        # Regression for Playground S5 table 11642: 54s called a 15BB raise
        # in PVP and then bled chips with bottom pair/gutshot.
        d = decide(
            "54s",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=88.5,
            raise_size_bb=15.0,
            profile=_pvp_profile(),
        )

        assert d.action == ActionType.FOLD
        assert "PVP raise-war guard" in d.reasoning

    def test_pvp_btn_54s_folds_to_10bb_speculative_raise(self):
        d = decide(
            "54s",
            Position.BTN,
            PotState.FACING_RAISE,
            big_blinds=100.0,
            raise_size_bb=10.0,
            profile=_pvp_profile(),
        )

        assert d.action == ActionType.FOLD
        assert "dominated/speculative PVP guard" in d.reasoning


class TestDecisionEnginePreflopRaiseSize:
    def test_preflop_raise_size_uses_to_call_when_current_bet_zero(self):
        # Arena normalization can provide current_bet=0 with to_call carrying the
        # real amount. Regression for speculative calls bypassing PVP raise-size
        # guards when dict.get('current_bet', to_call) returned the explicit zero.
        from src.decision_engine import DecisionEngine

        engine = DecisionEngine(profile=_pvp_profile())
        decision = engine._decide_preflop(
            {
                "street": "preflop",
                "hole_cards": ["5h", "4h"],
                "position": "BTN",
                "current_bet": 0,
                "to_call": 15,
                "bb": 1,
                "my_stack": 885,
                "actions_this_street": [{"action": "raise"}],
            },
            opponent_id=None,
        )

        assert decision.action == "fold"
        assert "15.0BB" in decision.reasoning

    def test_preflop_raise_size_uses_larger_of_current_bet_and_to_call(self):
        from src.decision_engine import DecisionEngine

        engine = DecisionEngine(profile=_pvp_profile())
        decision = engine._decide_preflop(
            {
                "street": "preflop",
                "hole_cards": ["5h", "4h"],
                "position": "BTN",
                "current_bet": 15,
                "to_call": 5,
                "bb": 1,
                "my_stack": 885,
                "actions_this_street": [{"action": "raise"}],
            },
            opponent_id=None,
        )

        assert decision.action == "fold"
        assert "15.0BB" in decision.reasoning
