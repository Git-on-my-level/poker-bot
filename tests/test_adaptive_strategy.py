"""Tests for src/adaptive_strategy.py — adaptive meta/opponent strategy (TDD slice).

Shadow-mode only: this module produces *recommendations* and never mutates
live decisions. These tests verify the pure-function classification pipeline
and the bounded ``PolicyAdjustment`` objects emitted by
``AdaptiveStrategyAdvisor``.

Coverage areas:
- ``classify_opponent_behavior`` for every archetype + small-sample robustness
- ``build_table_meta`` aggregation across a table of profiles
- ``classify_bot_regime`` for stack/trend/leak scenarios
- ``PolicyAdjustment`` bound enforcement and module-name tagging
- ``AdaptiveStrategyAdvisor.recommend`` end-to-end (shadow mode, no mutation)
"""

from __future__ import annotations

import math

import pytest

from src.opponent_tracker import OpponentStats

from src.adaptive_strategy import (
    MODULE_NAMES,
    DEFENSIVE_MODULE_NAMES,
    RISK_CAP_PCT,
    STREETS,
    AdvisoryAction,
    DecisionContext,
    AdaptiveDecisionAdvice,
    OpponentBehaviorType,
    TableAggression,
    TableLooseness,
    StackStatus,
    TrendDirection,
    BotRegimeType,
    OpponentBehaviorProfile,
    TableMetaProfile,
    BotRegime,
    PolicyAdjustment,
    AdaptiveRecommendation,
    AdaptiveStrategyAdvisor,
    classify_opponent_behavior,
    build_table_meta,
    classify_bot_regime,
    anti_build_pot_then_fold,
    drawdown_tighten,
    anti_pressure_reg,
)


# ---------------------------------------------------------------------------
# Helpers: synthetic OpponentStats archetypes
# ---------------------------------------------------------------------------

def _stats(
    hands: int = 40,
    *,
    vpip_pct: float = 30.0,
    af_ratio: float = 1.5,
    fold_cbet_pct: float | None = 40.0,
    three_bet_pct: float | None = 6.0,
    wtsd_pct: float | None = 28.0,
    agent_id: str = "test_opp",
) -> OpponentStats:
    """Build an OpponentStats matching target observable percentages."""
    faced_cbet = max(10, int(hands * 0.5)) if fold_cbet_pct is not None else 0
    fold_cbet_count = int(faced_cbet * fold_cbet_pct / 100.0) if fold_cbet_pct is not None else 0
    # Use a large opportunity pool so integer truncation preserves the target
    # percentage closely enough for threshold-based classification tests.
    three_opp = max(10, hands) if three_bet_pct is not None else 0
    three_count = int(three_opp * three_bet_pct / 100.0) if three_bet_pct is not None else 0
    saw_flop = max(10, int(hands * 0.3)) if wtsd_pct is not None else 0
    wtsd_count = int(saw_flop * wtsd_pct / 100.0) if wtsd_pct is not None else 0

    # Derive af-compatible postflop counts: af = bor / call
    call = max(2, int(hands * 0.5))
    bor = max(0, int(round(call * af_ratio)))

    return OpponentStats(
        agent_id=agent_id,
        hands_played=hands,
        vpip_opportunities=hands,
        vpip_count=int(hands * vpip_pct / 100.0),
        pfr_opportunities=hands,
        pfr_count=int(hands * vpip_pct / 100.0 * 0.8),
        three_bet_opportunities=three_opp,
        three_bet_count=three_count,
        postflop_bet_or_raise=bor,
        postflop_call=call,
        faced_cbet_count=faced_cbet,
        fold_to_cbet_count=fold_cbet_count,
        saw_flop_count=saw_flop,
        went_to_showdown=wtsd_count,
    )


def make_overfolder_stats(hands: int = 40) -> OpponentStats:
    # folds to cbets a lot, passive, low WTSD
    return _stats(hands, vpip_pct=28.0, af_ratio=0.8, fold_cbet_pct=70.0,
                  three_bet_pct=4.0, wtsd_pct=15.0, agent_id="overfolder")


def make_overbluffer_stats(hands: int = 40) -> OpponentStats:
    # very aggressive but rarely reaches showdown (bluffs, then gives up)
    return _stats(hands, vpip_pct=32.0, af_ratio=4.5, fold_cbet_pct=45.0,
                  three_bet_pct=8.0, wtsd_pct=15.0, agent_id="overbluffer")


def make_pressure_reg_stats(hands: int = 40) -> OpponentStats:
    # disciplined high-3bet aggressor
    return _stats(hands, vpip_pct=26.0, af_ratio=2.8, fold_cbet_pct=35.0,
                  three_bet_pct=12.0, wtsd_pct=28.0, agent_id="pressure_reg")


def make_maniac_stats(hands: int = 40) -> OpponentStats:
    # very loose + very aggressive, goes to showdown a lot
    return _stats(hands, vpip_pct=55.0, af_ratio=4.0, fold_cbet_pct=10.0,
                  three_bet_pct=20.0, wtsd_pct=28.0, agent_id="maniac")


def make_calling_station_stats(hands: int = 40) -> OpponentStats:
    # loose + passive
    return _stats(hands, vpip_pct=50.0, af_ratio=0.5, fold_cbet_pct=10.0,
                  three_bet_pct=1.0, wtsd_pct=30.0, agent_id="station")


def make_rock_stats(hands: int = 40) -> OpponentStats:
    # tight + passive
    return _stats(hands, vpip_pct=15.0, af_ratio=0.6, fold_cbet_pct=55.0,
                  three_bet_pct=1.0, wtsd_pct=20.0, agent_id="rock")


def make_lag_stats(hands: int = 40) -> OpponentStats:
    # loose + aggressive, but loose enough to not be a pressure reg
    return _stats(hands, vpip_pct=35.0, af_ratio=2.5, fold_cbet_pct=25.0,
                  three_bet_pct=7.0, wtsd_pct=25.0, agent_id="lag")


def make_tag_stats(hands: int = 40) -> OpponentStats:
    # tight + aggressive
    return _stats(hands, vpip_pct=24.0, af_ratio=2.0, fold_cbet_pct=40.0,
                  three_bet_pct=7.0, wtsd_pct=26.0, agent_id="tag")


# ===========================================================================
# 1. classify_opponent_behavior
# ===========================================================================

class TestClassifyOpponentBehavior:
    """Verify per-archetype classification and small-sample robustness."""

    @pytest.mark.parametrize("factory,expected", [
        (make_overfolder_stats, OpponentBehaviorType.OVERFOLDER),
        (make_overbluffer_stats, OpponentBehaviorType.OVERBLUFFER),
        (make_pressure_reg_stats, OpponentBehaviorType.PRESSURE_REG),
        (make_maniac_stats, OpponentBehaviorType.MANIAC),
        (make_calling_station_stats, OpponentBehaviorType.CALLING_STATION),
        (make_rock_stats, OpponentBehaviorType.ROCK),
        (make_lag_stats, OpponentBehaviorType.LAG),
        (make_tag_stats, OpponentBehaviorType.TAG),
    ])
    def test_archetype_classified(self, factory, expected):
        profile = classify_opponent_behavior(factory(40))
        assert profile.behavior_type == expected
        assert profile.agent_id == factory(40).agent_id
        assert 0.0 <= profile.confidence <= 1.0

    def test_unknown_below_min_hands(self):
        profile = classify_opponent_behavior(make_rock_stats(5))
        assert profile.behavior_type == OpponentBehaviorType.UNKNOWN
        assert profile.confidence == 0.0

    def test_missing_vpip_returns_unknown(self):
        # hands_played >= 10 but vpip_opportunities below threshold -> vpip None
        stats = OpponentStats(agent_id="x", hands_played=40,
                              vpip_opportunities=2, vpip_count=1)
        profile = classify_opponent_behavior(stats)
        assert profile.behavior_type == OpponentBehaviorType.UNKNOWN

    def test_missing_af_returns_unknown(self):
        # no postflop action observed -> af None
        stats = OpponentStats(agent_id="x", hands_played=40,
                              vpip_opportunities=40, vpip_count=12)
        profile = classify_opponent_behavior(stats)
        assert profile.behavior_type == OpponentBehaviorType.UNKNOWN

    def test_confidence_ramps_with_sample_size(self):
        small = classify_opponent_behavior(make_tag_stats(12))
        large = classify_opponent_behavior(make_tag_stats(60))
        assert small.confidence > 0.0
        assert large.confidence > small.confidence
        assert large.confidence == pytest.approx(1.0, abs=1e-6)

    def test_profile_carries_observable_stats(self):
        profile = classify_opponent_behavior(make_maniac_stats(40))
        assert profile.vpip is not None
        assert profile.af is not None
        assert profile.hands_observed == 40
        assert profile.vpip > 50.0

    def test_no_live_mutation_of_input_stats(self):
        stats = make_calling_station_stats(40)
        before = (stats.hands_played, stats.vpip_count, stats.postflop_call)
        classify_opponent_behavior(stats)
        after = (stats.hands_played, stats.vpip_count, stats.postflop_call)
        assert before == after


# ===========================================================================
# 2. build_table_meta
# ===========================================================================

class TestBuildTableMeta:
    """Verify aggregate table-dynamics profiling."""

    def test_composition_counts_by_archetype(self):
        profiles = {
            "a": classify_opponent_behavior(make_rock_stats(40)),
            "b": classify_opponent_behavior(make_rock_stats(40)),
            "c": classify_opponent_behavior(make_calling_station_stats(40)),
            "d": classify_opponent_behavior(make_tag_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=6)
        assert meta.composition[OpponentBehaviorType.ROCK] == 2
        assert meta.composition[OpponentBehaviorType.CALLING_STATION] == 1
        assert meta.composition[OpponentBehaviorType.TAG] == 1

    def test_avg_metrics_computed(self):
        profiles = {
            "a": classify_opponent_behavior(make_tag_stats(40)),
            "b": classify_opponent_behavior(make_lag_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=6)
        assert meta.avg_vpip is not None
        assert meta.avg_af is not None
        assert 20.0 < meta.avg_vpip < 40.0

    def test_loose_passive_table_classified(self):
        profiles = {
            "a": classify_opponent_behavior(make_calling_station_stats(40)),
            "b": classify_opponent_behavior(make_calling_station_stats(40)),
            "c": classify_opponent_behavior(make_calling_station_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=4)
        assert meta.looseness == TableLooseness.LOOSE
        assert meta.aggression == TableAggression.PASSIVE

    def test_aggressive_table_classified(self):
        profiles = {
            "a": classify_opponent_behavior(make_maniac_stats(40)),
            "b": classify_opponent_behavior(make_lag_stats(40)),
            "c": classify_opponent_behavior(make_pressure_reg_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=4)
        assert meta.aggression == TableAggression.AGGRESSIVE

    def test_empty_profiles_safe(self):
        meta = build_table_meta({}, num_players=2)
        assert meta.num_players == 2
        assert meta.avg_vpip is None
        assert meta.avg_af is None
        assert meta.confidence == 0.0

    def test_unknowns_excluded_from_averages(self):
        profiles = {
            "unk": classify_opponent_behavior(make_rock_stats(3)),  # UNKNOWN
            "tag": classify_opponent_behavior(make_tag_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=3)
        # avg should ignore the UNKNOWN profile
        assert meta.avg_vpip is not None
        assert meta.avg_vpip == pytest.approx(24.0, abs=2.0)

    def test_confidence_reflects_classified_fraction(self):
        profiles = {
            "unk": classify_opponent_behavior(make_rock_stats(3)),
            "tag": classify_opponent_behavior(make_tag_stats(40)),
        }
        meta = build_table_meta(profiles, num_players=3)
        assert 0.0 < meta.confidence < 1.0


# ===========================================================================
# 3. classify_bot_regime
# ===========================================================================

class TestClassifyBotRegime:
    """Verify the bot's own regime classification."""

    def test_survival_when_critical_short_stack(self):
        regime = classify_bot_regime(
            stack=80, bb_size=10, num_players=6,
            high_water=1000, rolling_deltas=[10, -5, 8],
            build_pot_then_fold_rate=0.05,
        )
        assert regime.regime == BotRegimeType.SURVIVAL
        assert regime.stack_status == StackStatus.CRITICAL
        assert 0.0 <= regime.confidence <= 1.0

    def test_short_stack_status(self):
        regime = classify_bot_regime(
            stack=160, bb_size=10, num_players=6, high_water=200,
        )
        assert regime.stack_status == StackStatus.SHORT

    def test_grind_when_build_pot_then_fold_leak(self):
        regime = classify_bot_regime(
            stack=1000, bb_size=10, num_players=6, high_water=1200,
            rolling_deltas=[5, -3, 4], build_pot_then_fold_rate=0.25,
        )
        assert regime.regime == BotRegimeType.GRIND
        assert regime.build_pot_then_fold_rate == pytest.approx(0.25)

    def test_grind_on_large_drawdown_from_high_water(self):
        regime = classify_bot_regime(
            stack=600, bb_size=10, num_players=6, high_water=1200,
            rolling_deltas=[-20, -10, -15], build_pot_then_fold_rate=0.05,
        )
        assert regime.regime == BotRegimeType.GRIND
        assert regime.high_water_drawdown > 0.4
        assert regime.trend == TrendDirection.DECLINING

    def test_accumulate_default_healthy(self):
        # Healthy stack (20-35bb) with no leaks -> ACCUMULATE, not PUSH
        # (PUSH requires a DEEP stack >= 35bb).
        regime = classify_bot_regime(
            stack=300, bb_size=10, num_players=6, high_water=320,
            rolling_deltas=[5, -2, 6, 3], build_pot_then_fold_rate=0.08,
        )
        assert regime.regime == BotRegimeType.ACCUMULATE
        assert regime.stack_status == StackStatus.HEALTHY

    def test_push_when_deep_and_climbing(self):
        regime = classify_bot_regime(
            stack=4500, bb_size=10, num_players=6, high_water=4200,
            rolling_deltas=[40, 25, 30, 15], build_pot_then_fold_rate=0.05,
        )
        assert regime.regime == BotRegimeType.PUSH
        assert regime.stack_status == StackStatus.DEEP
        assert regime.trend == TrendDirection.CLIMBING

    def test_robust_to_missing_optional_data(self):
        regime = classify_bot_regime(stack=1000, bb_size=10, num_players=6)
        assert regime.regime in BotRegimeType
        assert regime.high_water_drawdown == 0.0
        # confidence lower without optional signals
        assert regime.confidence < 1.0

    def test_invalid_bb_size_raises(self):
        with pytest.raises(ValueError):
            classify_bot_regime(stack=1000, bb_size=0, num_players=6)


# ===========================================================================
# 4. PolicyAdjustment bounds
# ===========================================================================

class TestPolicyAdjustment:
    """PolicyAdjustment must enforce bounds and tag a module name."""

    def test_suggested_clamped_to_upper_bound(self):
        adj = PolicyAdjustment(
            module="preflop", param="steal_attempt_mult",
            current=1.0, suggested=5.0,
            lower_bound=0.5, upper_bound=1.6, reason="x",
        )
        assert adj.suggested == 1.6

    def test_suggested_clamped_to_lower_bound(self):
        adj = PolicyAdjustment(
            module="postflop", param="value_bet_width_mult",
            current=1.0, suggested=-1.0,
            lower_bound=0.4, upper_bound=1.6, reason="x",
        )
        assert adj.suggested == 0.4

    def test_invalid_bounds_raise(self):
        with pytest.raises(ValueError):
            PolicyAdjustment(
                module="preflop", param="x",
                current=1.0, suggested=1.0,
                lower_bound=1.6, upper_bound=0.5, reason="x",
            )

    def test_module_must_be_known(self):
        with pytest.raises(ValueError):
            PolicyAdjustment(
                module="nonexistent_module", param="x",
                current=1.0, suggested=1.0,
                lower_bound=0.0, upper_bound=2.0, reason="x",
            )

    def test_known_module_names_present(self):
        # module name set must cover the strategy modules we adjust
        for mod in ("preflop", "postflop", "bet_sizing", "decision_engine",
                    "jam_fold", "opponent_tracker"):
            assert mod in MODULE_NAMES


# ===========================================================================
# 5. AdaptiveStrategyAdvisor.recommend (shadow mode)
# ===========================================================================

class TestAdaptiveStrategyAdvisor:
    """End-to-end recommendation: shadow-only, bounded, tagged by module."""

    def test_recommend_returns_adaptive_recommendation(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={"a": make_tag_stats(40)},
            num_players=6, bot_stack=1000, bb_size=10,
        )
        assert isinstance(rec, AdaptiveRecommendation)
        assert rec.shadow_mode is True
        assert isinstance(rec.regime, BotRegime)
        assert isinstance(rec.table_meta, TableMetaProfile)
        assert "a" in rec.per_opponent

    def test_recommend_classifies_each_opponent(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={
                "rock": make_rock_stats(40),
                "station": make_calling_station_stats(40),
            },
            num_players=4, bot_stack=1000, bb_size=10,
        )
        assert rec.per_opponent["rock"].behavior_type == OpponentBehaviorType.ROCK
        assert rec.per_opponent["station"].behavior_type == OpponentBehaviorType.CALLING_STATION

    def test_recommend_includes_bot_regime(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={}, num_players=6,
            bot_stack=80, bb_size=10,
        )
        assert rec.regime.regime == BotRegimeType.SURVIVAL

    def test_recommend_adjustments_tagged_with_module_names(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={
                "of": make_overfolder_stats(40),
                "st": make_calling_station_stats(40),
            },
            num_players=4, bot_stack=1000, bb_size=10,
        )
        assert len(rec.policy_adjustments) >= 1
        for adj in rec.policy_adjustments:
            assert adj.module in MODULE_NAMES
            assert adj.lower_bound <= adj.suggested <= adj.upper_bound

    def test_recommend_overfolders_trigger_preflop_steal_adjustment(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={
                "of1": make_overfolder_stats(40),
                "of2": make_overfolder_stats(40),
            },
            num_players=4, bot_stack=1000, bb_size=10,
        )
        steal = [a for a in rec.policy_adjustments
                 if a.module == "preflop" and "steal" in a.param]
        assert len(steal) == 1
        assert steal[0].suggested > 1.0  # steal more vs folders

    def test_recommend_adjustments_are_bounded(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={"m": make_maniac_stats(40)},
            num_players=4, bot_stack=1000, bb_size=10,
        )
        for adj in rec.policy_adjustments:
            assert adj.lower_bound < adj.upper_bound
            assert adj.lower_bound <= adj.suggested <= adj.upper_bound

    def test_recommend_no_mutation_of_inputs(self):
        advisor = AdaptiveStrategyAdvisor()
        stats = make_tag_stats(40)
        snapshot = stats.to_dict()
        advisor.recommend(
            opponent_stats={"a": stats},
            num_players=6, bot_stack=1000, bb_size=10,
        )
        assert stats.to_dict() == snapshot

    def test_recommend_empty_inputs_safe(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(num_players=2, bot_stack=500, bb_size=10)
        assert rec.shadow_mode is True
        assert rec.per_opponent == {}
        assert isinstance(rec.policy_adjustments, list)
        assert isinstance(rec.narrative, str) and rec.narrative

    def test_recommend_accepts_precomputed_profiles(self):
        advisor = AdaptiveStrategyAdvisor()
        profiles = {
            "a": classify_opponent_behavior(make_overbluffer_stats(40)),
        }
        rec = advisor.recommend(
            opponent_profiles=profiles, num_players=4,
            bot_stack=1000, bb_size=10,
        )
        assert rec.per_opponent["a"].behavior_type == OpponentBehaviorType.OVERBLUFFER

    def test_narrative_mentions_regime_and_table(self):
        advisor = AdaptiveStrategyAdvisor()
        rec = advisor.recommend(
            opponent_stats={"a": make_maniac_stats(40)},
            num_players=4, bot_stack=80, bb_size=10,
        )
        assert rec.regime.regime.value in rec.narrative


# ===========================================================================
# Slice 2 helpers: DecisionContext + BotRegime + OpponentBehaviorProfile
# builders for the defensive, decision-context modules (S4 leak).
# ===========================================================================

def _ctx(
    *,
    street: str = "flop",
    action: str = "raise",
    amount: int = 0,
    pot: int = 100,
    to_call: int = 0,
    stack: int = 1000,
    hand_equity: float | None = None,
    hand_tier: str | None = None,
    relative_strength: str | None = None,
    board=(),
    num_players: int = 2,
    opponent_id: str | None = None,
) -> DecisionContext:
    return DecisionContext(
        street=street,
        action=action,
        amount=amount,
        pot=pot,
        to_call=to_call,
        stack=stack,
        hand_equity=hand_equity,
        hand_tier=hand_tier,
        relative_strength=relative_strength,
        board=board,
        num_players=num_players,
        opponent_id=opponent_id,
    )


def _grind_regime(
    *,
    drawdown: float = 0.0,
    declining: bool = False,
    build_pot_rate: float = 0.0,
    stack_bb: float = 30.0,
    confidence: float = 0.85,
) -> BotRegime:
    return BotRegime(
        regime=BotRegimeType.GRIND,
        stack_status=StackStatus.HEALTHY,
        trend=TrendDirection.DECLINING if declining else TrendDirection.STABLE,
        stack_bb=stack_bb,
        high_water_drawdown=drawdown,
        build_pot_then_fold_rate=build_pot_rate,
        rolling_delta_bb_per_hand=-0.5 if declining else None,
        confidence=confidence,
    )


def _healthy_regime() -> BotRegime:
    return BotRegime(
        regime=BotRegimeType.ACCUMULATE,
        stack_status=StackStatus.HEALTHY,
        trend=TrendDirection.STABLE,
        stack_bb=30.0,
        high_water_drawdown=0.0,
        build_pot_then_fold_rate=0.05,
        confidence=0.9,
    )


def _pressure_reg_profile(confidence: float = 0.9) -> OpponentBehaviorProfile:
    return OpponentBehaviorProfile(
        agent_id="pr",
        behavior_type=OpponentBehaviorType.PRESSURE_REG,
        confidence=confidence,
        hands_observed=50,
        vpip=26.0,
        af=2.8,
    )


def _station_profile() -> OpponentBehaviorProfile:
    return OpponentBehaviorProfile(
        agent_id="st",
        behavior_type=OpponentBehaviorType.CALLING_STATION,
        confidence=0.9,
        hands_observed=50,
    )


# ===========================================================================
# 6. DecisionContext
# ===========================================================================

class TestDecisionContext:
    """Verify the per-decision observation dataclass for the defensive modules."""

    def test_defaults_are_sensible(self):
        ctx = DecisionContext()
        assert ctx.street == "preflop"
        assert ctx.action == "check"
        assert ctx.amount == 0
        assert ctx.board == ()
        assert ctx.num_players == 2
        assert ctx.hand_equity is None
        assert ctx.relative_strength is None
        assert ctx.hand_tier is None

    def test_street_normalized_and_validated(self):
        ctx = DecisionContext(street="FLOP", action="check")
        assert ctx.street == "flop"
        assert ctx.is_postflop
        assert not ctx.is_preflop

        ctx_pre = DecisionContext(street="preflop", action="check")
        assert ctx_pre.is_preflop
        assert not ctx_pre.is_preflop is False  # sanity

    def test_invalid_street_raises(self):
        with pytest.raises(ValueError):
            DecisionContext(street="riverx", action="check")

    def test_action_normalized(self):
        # all-in and all_in both normalize to all_in
        ctx = DecisionContext(street="flop", action="all-in")
        assert ctx.action == "all_in"
        ctx2 = DecisionContext(street="flop", action="RAISE")
        assert ctx2.action == "raise"

    def test_is_pot_building_detection(self):
        for act in ("raise", "bet", "all_in", "all-in"):
            assert DecisionContext(street="flop", action=act).is_pot_building is True
        for act in ("check", "call", "fold"):
            assert DecisionContext(street="flop", action=act).is_pot_building is False

    def test_risk_pct_uses_amount_when_pot_building(self):
        # betting 250 into a 1000-stack → 25% at risk
        ctx = _ctx(action="raise", amount=250, stack=1000)
        assert ctx.risk_pct == pytest.approx(0.25, abs=1e-6)

    def test_risk_pct_uses_to_call_when_calling(self):
        ctx = _ctx(action="call", amount=0, to_call=150, stack=1000)
        assert ctx.risk_pct == pytest.approx(0.15, abs=1e-6)

    def test_risk_pct_clamped_at_one(self):
        # all-in for more than stack is clamped
        ctx = _ctx(action="all_in", amount=2000, stack=1000)
        assert ctx.risk_pct == 1.0

    def test_risk_pct_zero_when_no_chips_at_risk(self):
        ctx = _ctx(action="check", amount=0, to_call=0, stack=1000)
        assert ctx.risk_pct == 0.0

    def test_risk_pct_safe_when_stack_zero(self):
        # Avoid divide-by-zero: empty stack → fully committed (1.0) if risking anything
        ctx = _ctx(action="call", to_call=50, stack=0)
        assert ctx.risk_pct == 1.0

    def test_board_normalized_to_tuple(self):
        ctx = _ctx(street="flop", board=["Ah", "Kd", "2c"])
        assert isinstance(ctx.board, tuple)
        assert ctx.board == ("Ah", "Kd", "2c")

    def test_strength_and_tier_canonicalized(self):
        ctx = _ctx(relative_strength="strong", hand_tier="premium")
        assert ctx.relative_strength == "STRONG"
        assert ctx.hand_tier == "PREMIUM"

    def test_equity_clamped_to_unit_interval(self):
        ctx = _ctx(hand_equity=1.5)
        assert ctx.hand_equity == 1.0
        ctx2 = _ctx(hand_equity=-0.2)
        assert ctx2.hand_equity == 0.0


# ===========================================================================
# 7. AdvisoryAction enum
# ===========================================================================

class TestAdvisoryAction:
    """Verify the shadow-mode advisory action enum exposes the required set."""

    def test_all_required_advisory_actions_present(self):
        expected = {
            "SHADOW_CHECK_INSTEAD",
            "SHADOW_FOLD_EARLIER",
            "SHADOW_CONTINUE_STRONG_VALUE",
            "SHADOW_TIGHTEN_PREFLOP",
            "SHADOW_NO_CHANGE",
        }
        actual = {a.name for a in AdvisoryAction}
        assert expected.issubset(actual)

    def test_each_value_is_a_stable_string_for_backtesting(self):
        for a in AdvisoryAction:
            assert isinstance(a.value, str)
            assert a.value == a.name


# ===========================================================================
# 8. AdaptiveDecisionAdvice
# ===========================================================================

class TestAdaptiveDecisionAdvice:
    """Verify the advice dataclass is shadow-only and backtesting-friendly."""

    def test_defaults_are_shadow_only_no_change(self):
        adv = AdaptiveDecisionAdvice()
        assert adv.shadow_only is True
        assert adv.advisory_action == AdvisoryAction.SHADOW_NO_CHANGE
        assert adv.module == "default"
        assert adv.reason_code == "NO_CHANGE"
        assert adv.confidence == 0.0
        assert adv.base_action == ""

    def test_confidence_clamped_to_unit_interval(self):
        adv = AdaptiveDecisionAdvice(confidence=5.0)
        assert adv.confidence == 1.0
        adv2 = AdaptiveDecisionAdvice(confidence=-1.0)
        assert adv2.confidence == 0.0

    def test_module_name_must_be_known(self):
        with pytest.raises(ValueError):
            AdaptiveDecisionAdvice(module="bogus_module")

    def test_known_defensive_module_names_present(self):
        for mod in ("anti_build_pot_then_fold", "drawdown_tighten",
                    "anti_pressure_reg", "risk_cap", "default"):
            assert mod in DEFENSIVE_MODULE_NAMES


# ===========================================================================
# 9. anti_build_pot_then_fold module (S4 leak)
# ===========================================================================

class TestAntiBuildPotThenFold:
    """Defensive module: don't bloat the pot with medium/draw hands that fold to pressure."""

    def test_medium_postflop_raise_advises_check_instead(self):
        ctx = _ctx(street="flop", action="raise", amount=120,
                   relative_strength="MEDIUM", hand_tier="MARGINAL",
                   hand_equity=0.35)
        adv = anti_build_pot_then_fold(ctx)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CHECK_INSTEAD
        assert adv.module == "anti_build_pot_then_fold"
        assert adv.reason_code.startswith("ANTI_BPF_")

    def test_weak_air_postflop_bet_advises_check_instead(self):
        ctx = _ctx(street="turn", action="bet", amount=80,
                   relative_strength="AIR", hand_tier="TRASH",
                   hand_equity=0.12)
        adv = anti_build_pot_then_fold(ctx)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CHECK_INSTEAD
        assert adv.reason_code == "ANTI_BPF_DRAW_NO_EQUITY"

    def test_strong_raise_is_not_flagged(self):
        # STRONG/NUTS hands are fine to build the pot — value betting intended
        ctx = _ctx(street="flop", action="raise", amount=200,
                   relative_strength="STRONG", hand_tier="STRONG",
                   hand_equity=0.78)
        assert anti_build_pot_then_fold(ctx) is None

    def test_premium_tier_not_flagged(self):
        ctx = _ctx(street="flop", action="raise", amount=200,
                   relative_strength="MEDIUM", hand_tier="PREMIUM",
                   hand_equity=0.70)
        assert anti_build_pot_then_fold(ctx) is None

    def test_high_equity_medium_not_flagged(self):
        # medium hand but with enough equity to continue → not a leak
        ctx = _ctx(street="flop", action="raise", amount=100,
                   relative_strength="MEDIUM", hand_equity=0.62)
        assert anti_build_pot_then_fold(ctx) is None

    def test_check_action_not_flagged(self):
        # non-pot-building actions are not in scope
        ctx = _ctx(street="flop", action="check",
                   relative_strength="AIR", hand_equity=0.10)
        assert anti_build_pot_then_fold(ctx) is None

    def test_preflop_not_flagged(self):
        # preflop betting is governed by drawdown_tighten / preflop module
        ctx = _ctx(street="preflop", action="raise", amount=60,
                   relative_strength="WEAK", hand_tier="WEAK",
                   hand_equity=0.30)
        assert anti_build_pot_then_fold(ctx) is None

    def test_confidence_saturates_when_regime_detects_leak(self):
        leaky = _grind_regime(build_pot_rate=0.30)  # above BUILD_POT_FOLD_LEAK
        ctx = _ctx(street="flop", action="raise", amount=120,
                   relative_strength="MEDIUM", hand_equity=0.35)
        adv = anti_build_pot_then_fold(ctx, regime=leaky)
        assert adv is not None
        assert adv.confidence == pytest.approx(1.0, abs=1e-6)

    def test_advice_carries_risk_pct(self):
        ctx = _ctx(street="flop", action="raise", amount=300, stack=1000,
                   relative_strength="WEAK", hand_equity=0.20)
        adv = anti_build_pot_then_fold(ctx)
        assert adv is not None
        assert adv.risk_pct == pytest.approx(0.30, abs=1e-6)


# ===========================================================================
# 10. drawdown_tighten module
# ===========================================================================

class TestDrawdownTighten:
    """Defensive module: cut speculative preflop during drawdown / declining trend."""

    def test_declining_trend_tightens_speculative_preflop(self):
        regime = _grind_regime(declining=True)
        ctx = _ctx(street="preflop", action="raise", amount=40,
                   relative_strength="WEAK", hand_tier="WEAK")
        adv = drawdown_tighten(ctx, regime=regime)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_TIGHTEN_PREFLOP
        assert adv.module == "drawdown_tighten"
        assert adv.reason_code == "DRAWDOWN_TIGHTEN_DECLINING"

    def test_large_drawdown_tightens_speculative_preflop(self):
        regime = _grind_regime(drawdown=0.40)  # > HIGH_WATER_DRAWDOWN
        ctx = _ctx(street="preflop", action="call", to_call=20,
                   relative_strength="AIR", hand_tier="TRASH")
        adv = drawdown_tighten(ctx, regime=regime)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_TIGHTEN_PREFLOP
        assert adv.reason_code == "DRAWDOWN_TIGHTEN_LARGE_DD"

    def test_healthy_regime_does_not_tighten(self):
        ctx = _ctx(street="preflop", action="raise", amount=40,
                   relative_strength="WEAK")
        adv = drawdown_tighten(ctx, regime=_healthy_regime())
        assert adv is None

    def test_missing_regime_does_not_tighten(self):
        ctx = _ctx(street="preflop", action="raise", amount=40,
                   relative_strength="WEAK")
        assert drawdown_tighten(ctx, regime=None) is None

    def test_postflop_not_tightened(self):
        # drawdown_tighten only applies to preflop speculative opens
        regime = _grind_regime(declining=True, drawdown=0.40)
        ctx = _ctx(street="flop", action="raise",
                   relative_strength="WEAK", hand_equity=0.20)
        assert drawdown_tighten(ctx, regime=regime) is None

    def test_strong_preflop_not_tightened(self):
        # PREMIUM/STRONG/NUTS hands are not "speculative"
        regime = _grind_regime(declining=True)
        ctx = _ctx(street="preflop", action="raise", amount=60,
                   relative_strength="STRONG", hand_tier="PREMIUM")
        assert drawdown_tighten(ctx, regime=regime) is None


# ===========================================================================
# 11. anti_pressure_reg module
# ===========================================================================

class TestAntiPressureReg:
    """Defensive module: vs PRESSURE_REG, drop air cbets but continue robust value."""

    def test_air_cbet_vs_pressure_reg_advises_check(self):
        opp = _pressure_reg_profile()
        ctx = _ctx(street="flop", action="raise", amount=100,
                   relative_strength="AIR", hand_tier="TRASH")
        adv = anti_pressure_reg(ctx, opponent_profile=opp)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CHECK_INSTEAD
        assert adv.module == "anti_pressure_reg"
        assert adv.reason_code == "ANTI_PRESS_REG_AIR_CBET"

    def test_overpair_continues_vs_pressure_reg(self):
        # PREMIUM tier = overpair/TPTK → continue for value
        opp = _pressure_reg_profile()
        ctx = _ctx(street="flop", action="raise", amount=150, stack=1000,
                   relative_strength="MEDIUM", hand_tier="PREMIUM")
        adv = anti_pressure_reg(ctx, opponent_profile=opp)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE
        assert adv.reason_code == "ANTI_PRESS_REG_CONTINUE_VALUE"

    def test_strong_continues_vs_pressure_reg(self):
        opp = _pressure_reg_profile()
        ctx = _ctx(street="turn", action="call", to_call=100, stack=1000,
                   relative_strength="STRONG", hand_tier="STRONG")
        adv = anti_pressure_reg(ctx, opponent_profile=opp)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE

    def test_nuts_continues_vs_pressure_reg(self):
        opp = _pressure_reg_profile()
        ctx = _ctx(street="river", action="raise", amount=400, stack=1000,
                   relative_strength="NUTS", hand_tier="PREMIUM")
        adv = anti_pressure_reg(ctx, opponent_profile=opp)
        assert adv is not None
        assert adv.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE

    def test_non_pressure_reg_opponent_no_advice(self):
        opp = _station_profile()
        ctx = _ctx(street="flop", action="raise", amount=100,
                   relative_strength="AIR")
        assert anti_pressure_reg(ctx, opponent_profile=opp) is None

    def test_missing_opponent_profile_no_advice(self):
        ctx = _ctx(street="flop", action="raise", amount=100,
                   relative_strength="AIR")
        assert anti_pressure_reg(ctx, opponent_profile=None) is None

    def test_confidence_inherits_opponent_confidence(self):
        opp = _pressure_reg_profile(confidence=0.6)
        ctx = _ctx(street="flop", action="raise", amount=100,
                   relative_strength="AIR", hand_tier="TRASH")
        adv = anti_pressure_reg(ctx, opponent_profile=opp)
        assert adv is not None
        assert adv.confidence == pytest.approx(0.6, abs=1e-6)


# ===========================================================================
# 12. recommend_for_decision — risk cap (S4 requirement 7)
# ===========================================================================

class TestRecommendForDecisionRiskCap:
    """No advice to continue if risk_pct > 0.25 unless relative_strength NUTS."""

    def test_risk_cap_blocks_continue_above_threshold(self):
        # STRONG vs PRESSURE_REG, but risking 40% of stack → no continue advice
        opp = _pressure_reg_profile()
        ctx = _ctx(street="flop", action="raise", amount=400, stack=1000,
                   relative_strength="STRONG", hand_tier="STRONG")
        # risk_pct = 0.40 > RISK_CAP_PCT
        assert ctx.risk_pct > RISK_CAP_PCT
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, opponent_profile=opp,
        )
        assert adv.advisory_action != AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE
        assert adv.advisory_action == AdvisoryAction.SHADOW_NO_CHANGE
        assert adv.module == "risk_cap"
        assert adv.reason_code == "RISK_CAP_BLOCKED"

    def test_risk_cap_allows_continue_for_nuts(self):
        opp = _pressure_reg_profile()
        ctx = _ctx(street="river", action="raise", amount=500, stack=1000,
                   relative_strength="NUTS", hand_tier="PREMIUM")
        assert ctx.risk_pct > RISK_CAP_PCT
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, opponent_profile=opp,
        )
        assert adv.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE

    def test_risk_cap_allows_continue_below_threshold(self):
        opp = _pressure_reg_profile()
        ctx = _ctx(street="flop", action="call", to_call=150, stack=1000,
                   relative_strength="STRONG", hand_tier="STRONG")
        assert ctx.risk_pct <= RISK_CAP_PCT
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, opponent_profile=opp,
        )
        assert adv.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE

    def test_risk_cap_threshold_is_25_pct(self):
        assert RISK_CAP_PCT == pytest.approx(0.25, abs=1e-9)


# ===========================================================================
# 13. recommend_for_decision — integration (shadow-only, never mutates)
# ===========================================================================

class TestRecommendForDecisionIntegration:
    """End-to-end advisor.recommend_for_decision: shadow-only, never mutates action."""

    def test_returns_adaptive_decision_advice(self):
        ctx = _ctx(street="flop", action="check")
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert isinstance(adv, AdaptiveDecisionAdvice)
        assert adv.shadow_only is True

    def test_default_no_change_when_no_signals(self):
        # STRONG postflop check, no opponent, no regime → no defensive trigger
        ctx = _ctx(street="flop", action="check",
                   relative_strength="STRONG", hand_tier="STRONG")
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert adv.advisory_action == AdvisoryAction.SHADOW_NO_CHANGE
        assert adv.module == "default"
        assert adv.reason_code == "NO_CHANGE"

    def test_anti_bpf_routes_through_recommend_for_decision(self):
        ctx = _ctx(street="flop", action="raise", amount=120,
                   relative_strength="MEDIUM", hand_tier="MARGINAL",
                   hand_equity=0.32)
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert adv.advisory_action == AdvisoryAction.SHADOW_CHECK_INSTEAD
        assert adv.module == "anti_build_pot_then_fold"
        assert adv.reason_code.startswith("ANTI_BPF_")

    def test_drawdown_tighten_routes_through_recommend_for_decision(self):
        regime = _grind_regime(declining=True)
        ctx = _ctx(street="preflop", action="raise", amount=40,
                   relative_strength="WEAK", hand_tier="WEAK")
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, regime=regime,
        )
        assert adv.advisory_action == AdvisoryAction.SHADOW_TIGHTEN_PREFLOP
        assert adv.module == "drawdown_tighten"

    def test_never_mutates_context_or_base_action(self):
        ctx = _ctx(street="flop", action="raise", amount=200,
                   relative_strength="MEDIUM", hand_equity=0.30)
        before = (ctx.action, ctx.amount, ctx.relative_strength, ctx.hand_tier)
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(
            base_action="raise", context=ctx,
        )
        after = (ctx.action, ctx.amount, ctx.relative_strength, ctx.hand_tier)
        assert before == after
        # base_action is preserved on the advice, never rewritten
        assert adv.base_action == "raise"
        # advisory differs from base_action — it's a SUGGESTION, not a mutation
        assert adv.advisory_action != AdvisoryAction.SHADOW_NO_CHANGE or adv.base_action == "raise"

    def test_base_action_falls_back_to_context_action(self):
        ctx = _ctx(street="flop", action="bet", amount=60,
                   relative_strength="AIR", hand_equity=0.15)
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert adv.base_action == "bet"
        assert adv.base_amount == 60

    def test_backtesting_fields_populated(self):
        # module + reason_code + confidence + risk_pct + context snapshot
        ctx = _ctx(street="flop", action="raise", amount=120, stack=1000,
                   relative_strength="MEDIUM", hand_tier="MARGINAL",
                   hand_equity=0.32, opponent_id="opp_7")
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert adv.module in DEFENSIVE_MODULE_NAMES
        assert isinstance(adv.reason_code, str) and adv.reason_code
        assert 0.0 <= adv.confidence <= 1.0
        assert adv.risk_pct == pytest.approx(0.12, abs=1e-6)
        snap = adv.context_snapshot
        assert snap["street"] == "flop"
        assert snap["action"] == "raise"
        assert snap["relative_strength"] == "MEDIUM"
        assert snap["opponent_id"] == "opp_7"
        assert "risk_pct" in snap

    def test_priority_is_deterministic_when_multiple_modules_could_fire(self):
        # AIR postflop raise vs PRESSURE_REG: both anti_pressure_reg and
        # anti_build_pot_then_fold would suggest CHECK_INSTEAD. Result must be
        # stable across calls and a single, module-tagged reason_code.
        opp = _pressure_reg_profile()
        ctx = _ctx(street="flop", action="raise", amount=100, stack=1000,
                   relative_strength="AIR", hand_tier="TRASH", hand_equity=0.12)
        a1 = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, opponent_profile=opp,
        )
        a2 = AdaptiveStrategyAdvisor().recommend_for_decision(
            context=ctx, opponent_profile=opp,
        )
        assert a1.advisory_action == a2.advisory_action
        assert a1.module == a2.module
        assert a1.reason_code == a2.reason_code
        # Whatever module won, it must be one of the two relevant ones
        assert a1.module in {"anti_build_pot_then_fold", "anti_pressure_reg"}

    def test_streets_constant_covers_required_streets(self):
        for s in ("preflop", "flop", "turn", "river"):
            assert s in STREETS

    def test_recommend_for_decision_handles_missing_optional_inputs(self):
        # No regime, no table_meta, no opponent_profile — must not crash.
        ctx = _ctx(street="flop", action="check", relative_strength="MEDIUM")
        adv = AdaptiveStrategyAdvisor().recommend_for_decision(context=ctx)
        assert isinstance(adv, AdaptiveDecisionAdvice)
        assert adv.shadow_only is True
