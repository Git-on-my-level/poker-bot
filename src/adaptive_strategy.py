"""Adaptive meta/opponent strategy advisor (shadow-mode TDD slice).

This module is intentionally *pure*: it produces dataclass-based observations
and bounded, non-mutating recommendations. Nothing here changes a live
decision. The pipeline is:

    OpponentStats ──▶ classify_opponent_behavior ──▶ OpponentBehaviorProfile
                                                       │
    Dict[profile] ──▶ build_table_meta ──▶ TableMetaProfile
                                                       │
    stack / deltas ──▶ classify_bot_regime ──▶ BotRegime
                                                       │
              AdaptiveStrategyAdvisor.recommend ──▶ AdaptiveRecommendation
                                                       (PolicyAdjustment list)

Everything emitted by :meth:`AdaptiveStrategyAdvisor.recommend` is flagged
``shadow_mode=True`` and is meant to be logged/audited, never applied
directly to the decision engine in this slice.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src.opponent_tracker import OpponentStats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

MIN_HANDS_BASIC = 10     # below this we never classify — robust to small samples
MIN_HANDS_RELIABLE = 30  # at/above this confidence saturates at 1.0

# Strategy modules that PolicyAdjustment may target. These mirror the live
# src modules so a downstream applier can route a suggestion to its owner.
MODULE_NAMES = frozenset({
    "preflop",
    "postflop",
    "bet_sizing",
    "decision_engine",
    "jam_fold",
    "opponent_tracker",
})

# --- Bot regime thresholds (in big blinds) ---------------------------------
SURVIVAL_BB = 12.0      # below this stack the bot is in survival mode
SHORT_BB = 20.0         # below this (but >= SURVIVAL_BB) stack is "short"
DEEP_BB = 35.0          # at/above this stack is "deep"

# --- Table meta thresholds -------------------------------------------------
LOOSE_VPIP = 35.0       # avg VPIP at/above this is a "loose" table
TIGHT_VPIP = 24.0       # avg VPIP below this is a "tight" table
AGGRESSIVE_AF = 2.0     # avg AF at/above this is an "aggressive" table
PASSIVE_AF = 1.2        # avg AF below this is a "passive" table

# --- Regime leak / trend thresholds ----------------------------------------
BUILD_POT_FOLD_LEAK = 0.18   # build-pot-then-fold rate triggering GRIND
HIGH_WATER_DRAWDOWN = 0.25   # drawdown from peak triggering GRIND
POSITIVE_TREND_BB = 2.0      # avg bb/hand above this counts as "climbing"
NEGATIVE_TREND_BB = -2.0     # avg bb/hand below this counts as "declining"


# ---------------------------------------------------------------------------
# Decision-context (slice 2) constants — defensive, shadow-mode advice for S4
# ---------------------------------------------------------------------------

# Canonical streets (mirrors src/postflop.py / src/decision_engine.py).
STREETS = frozenset({"preflop", "flop", "turn", "river"})

# Actions that grow the pot. "bet" is folded into "raise" internally by the
# decision engine; we treat both (plus all-in) as pot-building here.
_POT_BUILDING_ACTIONS = frozenset({"raise", "bet", "all_in"})

# Canonical relative-strength / hand-tier strings (see src/postflop.py:
# RelativeStrength.AIR..NUTS, hand_eval.HandTier.PREMIUM..TRASH).
_VALID_STRENGTHS = frozenset({"AIR", "WEAK", "MEDIUM", "STRONG", "NUTS"})
_VALID_TIERS = frozenset({"PREMIUM", "STRONG", "MARGINAL", "WEAK", "TRASH"})
_STRONG_STRENGTHS = frozenset({"STRONG", "NUTS"})
_SPECULATIVE_STRENGTHS = frozenset({"MEDIUM", "WEAK", "AIR"})

# Bounded risk cap (requirement 7): never advise to continue above this share
# of the stack unless relative_strength is NUTS.
RISK_CAP_PCT = 0.25

# Equity threshold at which a medium/draw hand is considered strong enough to
# continue building the pot. Below this, anti_build_pot_then_fold fires.
CONTINUE_EQUITY_THRESHOLD = 0.50

# Strategy modules that the defensive advisor may attribute advice to. These
# are stable strings for backtest joins; "default" covers the no-op case.
DEFENSIVE_MODULE_NAMES = frozenset({
    "anti_build_pot_then_fold",
    "drawdown_tighten",
    "anti_pressure_reg",
    "risk_cap",
    "default",
})


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

import enum


class OpponentBehaviorType(enum.Enum):
    """Observable opponent archetypes used by the adaptive advisor."""

    UNKNOWN = "UNKNOWN"
    OVERFOLDER = "OVERFOLDER"            # folds too much postflop
    CALLING_STATION = "CALLING_STATION"  # loose-passive, calls down light
    PRESSURE_REG = "PRESSURE_REG"        # disciplined high-3bet aggressor
    OVERBLUFFER = "OVERBLUFFER"          # aggressive but rarely reaches showdown
    ROCK = "ROCK"                        # tight-passive
    TAG = "TAG"                          # tight-aggressive
    LAG = "LAG"                          # loose-aggressive
    MANIAC = "MANIAC"                    # very loose + very aggressive


class TableAggression(enum.Enum):
    PASSIVE = "PASSIVE"
    MODERATE = "MODERATE"
    AGGRESSIVE = "AGGRESSIVE"


class TableLooseness(enum.Enum):
    TIGHT = "TIGHT"
    MODERATE = "MODERATE"
    LOOSE = "LOOSE"


class StackStatus(enum.Enum):
    CRITICAL = "CRITICAL"
    SHORT = "SHORT"
    HEALTHY = "HEALTHY"
    DEEP = "DEEP"


class TrendDirection(enum.Enum):
    DECLINING = "DECLINING"
    STABLE = "STABLE"
    CLIMBING = "CLIMBING"


class BotRegimeType(enum.Enum):
    SURVIVAL = "SURVIVAL"        # critically short — preserve chips
    GRIND = "GRIND"              # leak risk / drawdown — plug leaks, play solid
    ACCUMULATE = "ACCUMULATE"    # healthy — normal value/aggression
    PUSH = "PUSH"                # deep + climbing — press advantages


class AdvisoryAction(enum.Enum):
    """Shadow-mode advisory actions for the decision-context modules.

    These are observations, never mutations. Each value is a stable string so
    that backtests can group/attribute advice without referencing enum members.
    """

    SHADOW_CHECK_INSTEAD = "SHADOW_CHECK_INSTEAD"            # don't bloat the pot
    SHADOW_FOLD_EARLIER = "SHADOW_FOLD_EARLIER"              # get out cheap now
    SHADOW_CONTINUE_STRONG_VALUE = "SHADOW_CONTINUE_STRONG_VALUE"  # robust value, ok to continue
    SHADOW_TIGHTEN_PREFLOP = "SHADOW_TIGHTEN_PREFLOP"        # drop speculative opens
    SHADOW_NO_CHANGE = "SHADOW_NO_CHANGE"                    # no defensive trigger


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OpponentBehaviorProfile:
    """Result of classifying a single opponent's observable behavior."""

    agent_id: str
    behavior_type: OpponentBehaviorType = OpponentBehaviorType.UNKNOWN
    confidence: float = 0.0
    hands_observed: int = 0
    vpip: Optional[float] = None
    af: Optional[float] = None
    fold_to_cbet: Optional[float] = None
    three_bet_freq: Optional[float] = None
    wtsd: Optional[float] = None


@dataclass
class TableMetaProfile:
    """Aggregate dynamics across the table's classified opponents."""

    num_players: int = 0
    avg_vpip: Optional[float] = None
    avg_af: Optional[float] = None
    avg_fold_to_cbet: Optional[float] = None
    composition: Dict[OpponentBehaviorType, int] = field(default_factory=dict)
    aggression: TableAggression = TableAggression.MODERATE
    looseness: TableLooseness = TableLooseness.MODERATE
    confidence: float = 0.0


@dataclass
class BotRegime:
    """Snapshot of the bot's own regime given stack/trend/leak signals."""

    regime: BotRegimeType = BotRegimeType.ACCUMULATE
    stack_status: StackStatus = StackStatus.HEALTHY
    trend: TrendDirection = TrendDirection.STABLE
    stack_bb: float = 0.0
    high_water_drawdown: float = 0.0
    build_pot_then_fold_rate: float = 0.0
    rolling_delta_bb_per_hand: Optional[float] = None
    confidence: float = 0.0


@dataclass
class PolicyAdjustment:
    """One bounded, module-tagged strategy suggestion (shadow-mode only).

    ``suggested`` is clamped to ``[lower_bound, upper_bound]`` in
    ``__post_init__`` so consumers can never receive an out-of-range value.
    """

    module: str
    param: str
    suggested: float
    lower_bound: float
    upper_bound: float
    reason: str = ""
    current: Optional[float] = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.module not in MODULE_NAMES:
            raise ValueError(
                f"unknown module {self.module!r}; expected one of {sorted(MODULE_NAMES)}"
            )
        if self.lower_bound > self.upper_bound:
            raise ValueError(
                f"lower_bound ({self.lower_bound}) > upper_bound ({self.upper_bound}) "
                f"for {self.module}.{self.param}"
            )
        # Clamp the suggested value into bounds.
        if self.suggested < self.lower_bound:
            self.suggested = self.lower_bound
        elif self.suggested > self.upper_bound:
            self.suggested = self.upper_bound


@dataclass
class AdaptiveRecommendation:
    """Top-level shadow-mode output of the adaptive advisor."""

    shadow_mode: bool = True
    regime: Optional[BotRegime] = None
    table_meta: Optional[TableMetaProfile] = None
    per_opponent: Dict[str, OpponentBehaviorProfile] = field(default_factory=dict)
    policy_adjustments: List[PolicyAdjustment] = field(default_factory=list)
    narrative: str = ""
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Slice 2: decision-context dataclasses (defensive, shadow-mode advice)
# ---------------------------------------------------------------------------

def _normalize_action(action: str) -> str:
    """Lower-case + collapse ``all-in`` to ``all_in`` (engine convention)."""
    a = (action or "").lower().strip()
    if a == "all-in":
        return "all_in"
    return a


def _canonicalize_strength(value) -> Optional[str]:
    """Return the canonical uppercase strength string, or ``None`` if unknown.

    Accepts either a string (``"strong"`` / ``"STRONG"``) or an enum exposing
    a ``.name`` attribute (e.g. ``postflop.RelativeStrength.STRONG``).
    """
    if value is None:
        return None
    if isinstance(value, str):
        u = value.upper().strip()
        return u if u in _VALID_STRENGTHS else None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name.upper() in _VALID_STRENGTHS:
        return name.upper()
    return None


def _canonicalize_tier(value) -> Optional[str]:
    """Return the canonical uppercase hand-tier string, or ``None`` if unknown."""
    if value is None:
        return None
    if isinstance(value, str):
        u = value.upper().strip()
        return u if u in _VALID_TIERS else None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name.upper() in _VALID_TIERS:
        return name.upper()
    return None


@dataclass
class DecisionContext:
    """Immutable-after-init snapshot of the decision being evaluated.

    This is a *read-only observation* — the defensive advisor never mutates
    any field. All numeric/string fields are normalized in ``__post_init__``
    so downstream modules can compare against canonical constants without
    re-normalizing.

    Field semantics:
      - ``street``: one of ``preflop``/``flop``/``turn``/``river``
      - ``action``: engine-internal action name (``raise`` absorbs ``bet``)
      - ``amount``: total chips the action puts in (0 for check/call)
      - ``to_call``: chips required to call (facing a bet)
      - ``stack``: bot's remaining stack before the action
      - ``hand_equity``: 0..1 equity estimate, or ``None`` if unknown
      - ``hand_tier``: ``PREMIUM``/``STRONG``/``MARGINAL``/``WEAK``/``TRASH``
      - ``relative_strength``: ``AIR``/``WEAK``/``MEDIUM``/``STRONG``/``NUTS``
      - ``board``: tuple of card strings (empty preflop)
      - ``num_players``: players dealt in the hand
      - ``opponent_id``: agent id of the relevant opponent, if any
    """

    street: str = "preflop"
    action: str = "check"
    amount: int = 0
    pot: int = 0
    to_call: int = 0
    stack: int = 0
    hand_equity: Optional[float] = None
    hand_tier: Optional[str] = None
    relative_strength: Optional[str] = None
    board: tuple = field(default_factory=tuple)
    num_players: int = 2
    opponent_id: Optional[str] = None

    def __post_init__(self) -> None:
        street = (self.street or "").lower().strip()
        if street not in STREETS:
            raise ValueError(
                f"unknown street {self.street!r}; expected one of {sorted(STREETS)}"
            )
        self.street = street

        self.action = _normalize_action(self.action)
        self.amount = int(self.amount or 0)
        self.pot = int(self.pot or 0)
        self.to_call = int(self.to_call or 0)
        self.stack = int(self.stack or 0)
        np = int(self.num_players or 2)
        self.num_players = np if np >= 1 else 1
        self.board = tuple(self.board) if self.board is not None else ()
        self.hand_tier = _canonicalize_tier(self.hand_tier)
        self.relative_strength = _canonicalize_strength(self.relative_strength)
        if self.hand_equity is not None:
            self.hand_equity = max(0.0, min(1.0, float(self.hand_equity)))

    @property
    def is_preflop(self) -> bool:
        return self.street == "preflop"

    @property
    def is_postflop(self) -> bool:
        return self.street in {"flop", "turn", "river"}

    @property
    def is_pot_building(self) -> bool:
        """True for raise / bet / all_in (actions that grow the pot)."""
        return self.action in _POT_BUILDING_ACTIONS

    @property
    def risk_pct(self) -> float:
        """Share of the stack put at risk by taking this action.

        Uses ``amount`` for pot-building actions and ``to_call`` otherwise.
        Clamped to ``[0, 1]`` and safe for ``stack == 0`` (returns 1.0 if any
        chips are at risk, since the bot is fully committed).
        """
        risk_amount = self.amount if self.amount > 0 else self.to_call
        if risk_amount <= 0:
            return 0.0
        return min(1.0, risk_amount / max(1, self.stack))


@dataclass
class AdaptiveDecisionAdvice:
    """Shadow-only advice for a single decision. Never mutates the action.

    Fields are stable for backtesting: ``module`` identifies the defensive
    module that produced the advice, ``reason_code`` is a machine-readable
    short string, and ``context_snapshot`` captures the inputs that triggered
    it so post-hoc analysis can replay the decision.
    """

    shadow_only: bool = True
    advisory_action: AdvisoryAction = AdvisoryAction.SHADOW_NO_CHANGE
    module: str = "default"
    reason_code: str = "NO_CHANGE"
    reason: str = ""
    confidence: float = 0.0
    risk_pct: float = 0.0
    base_action: str = ""
    base_amount: int = 0
    context_snapshot: Dict[str, object] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.module not in DEFENSIVE_MODULE_NAMES:
            raise ValueError(
                f"unknown defensive module {self.module!r}; "
                f"expected one of {sorted(DEFENSIVE_MODULE_NAMES)}"
            )
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.risk_pct = max(0.0, min(1.0, float(self.risk_pct)))


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _sample_weight(hands_played: int) -> float:
    """Confidence weight in [0, 1] ramping from MIN_HANDS_BASIC to RELIABLE."""
    if hands_played < MIN_HANDS_BASIC:
        return 0.0
    if hands_played >= MIN_HANDS_RELIABLE:
        return 1.0
    return (hands_played - MIN_HANDS_BASIC) / (MIN_HANDS_RELIABLE - MIN_HANDS_BASIC)


def _safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


# ---------------------------------------------------------------------------
# classify_opponent_behavior
# ---------------------------------------------------------------------------

def classify_opponent_behavior(stats: OpponentStats) -> OpponentBehaviorProfile:
    """Classify an opponent's observable behavior from OpponentStats.

    Robust to small/missing samples: returns ``UNKNOWN`` with ``confidence=0``
    when there are fewer than ``MIN_HANDS_BASIC`` hands or when the core
    signals (VPIP / AF) are unavailable. Specialized archetypes
    (OVERFOLDER / OVERBLUFFER / PRESSURE_REG) are checked before the classic
    VPIP/AF grid, and each requires its own additional observable signal.
    """
    agent_id = getattr(stats, "agent_id", "") or ""
    hands = getattr(stats, "hands_played", 0)

    profile = OpponentBehaviorProfile(
        agent_id=agent_id,
        behavior_type=OpponentBehaviorType.UNKNOWN,
        confidence=0.0,
        hands_observed=hands,
        vpip=stats.vpip,
        af=stats.af,
        fold_to_cbet=stats.fold_to_cbet,
        three_bet_freq=stats.three_bet_freq,
        wtsd=stats.wtsd,
    )

    # Small-sample guard: not enough to say anything yet.
    if hands < MIN_HANDS_BASIC:
        return profile

    vpip = stats.vpip
    af = stats.af
    if vpip is None or af is None:
        # Cannot place them on the tight/loose or passive/aggressive axes.
        return profile

    fold_cbet = stats.fold_to_cbet
    three_bet = stats.three_bet_freq
    wtsd = stats.wtsd

    # --- Specialized archetypes (require extra observable signals) ---------

    # OVERFOLDER: passive player who folds to cbets far too often.
    if fold_cbet is not None and fold_cbet > 60.0 and af < 1.5:
        profile.behavior_type = OpponentBehaviorType.OVERFOLDER
        profile.confidence = _sample_weight(hands)
        return profile

    # OVERBLUFFER: very aggressive but rarely reaches showdown.
    if af > 3.5 and wtsd is not None and wtsd < 22.0:
        profile.behavior_type = OpponentBehaviorType.OVERBLUFFER
        profile.confidence = _sample_weight(hands)
        return profile

    # PRESSURE_REG: disciplined aggressor with a high 3-bet frequency.
    if (three_bet is not None and three_bet > 9.0
            and af >= 2.0 and 18.0 <= vpip <= 30.0):
        profile.behavior_type = OpponentBehaviorType.PRESSURE_REG
        profile.confidence = _sample_weight(hands)
        return profile

    # --- Classic VPIP/AF grid ---------------------------------------------

    if vpip > 45.0 and af > 3.0:
        profile.behavior_type = OpponentBehaviorType.MANIAC
    elif vpip > 40.0 and af < 1.0:
        profile.behavior_type = OpponentBehaviorType.CALLING_STATION
    elif vpip < 20.0 and af < 1.5:
        profile.behavior_type = OpponentBehaviorType.ROCK
    elif vpip > 30.0 and af >= 2.0:
        profile.behavior_type = OpponentBehaviorType.LAG
    elif vpip <= 30.0 and af >= 1.3:
        profile.behavior_type = OpponentBehaviorType.TAG
    else:
        profile.behavior_type = OpponentBehaviorType.UNKNOWN

    profile.confidence = _sample_weight(hands) if profile.behavior_type != OpponentBehaviorType.UNKNOWN else 0.0
    return profile


# ---------------------------------------------------------------------------
# build_table_meta
# ---------------------------------------------------------------------------

def build_table_meta(
    opponent_profiles: Dict[str, OpponentBehaviorProfile],
    num_players: int,
) -> TableMetaProfile:
    """Aggregate per-opponent profiles into a table-dynamics snapshot.

    UNKNOWN profiles are excluded from the averages (they carry no signal)
    but still counted toward the population for confidence scoring.
    """
    meta = TableMetaProfile(num_players=num_players)

    classified: List[OpponentBehaviorProfile] = []
    composition: Dict[OpponentBehaviorType, int] = {}
    for prof in opponent_profiles.values():
        composition[prof.behavior_type] = composition.get(prof.behavior_type, 0) + 1
        if prof.behavior_type != OpponentBehaviorType.UNKNOWN:
            classified.append(prof)
    meta.composition = composition

    if not classified:
        meta.confidence = 0.0
        return meta

    # Confidence: fraction of known opponents that are classified, weighted
    # lightly by table fill (more players seen => more confidence).
    total = max(1, len(opponent_profiles))
    classified_fraction = len(classified) / total
    fill_factor = min(1.0, total / max(1, num_players))
    meta.confidence = round(classified_fraction * fill_factor, 4)

    vpips = [p.vpip for p in classified if p.vpip is not None]
    afs = [p.af for p in classified if p.af is not None]
    folds = [p.fold_to_cbet for p in classified if p.fold_to_cbet is not None]

    meta.avg_vpip = _safe_mean(vpips)
    meta.avg_af = _safe_mean(afs)
    meta.avg_fold_to_cbet = _safe_mean(folds)

    # Looseness from average VPIP.
    if meta.avg_vpip is not None:
        if meta.avg_vpip >= LOOSE_VPIP:
            meta.looseness = TableLooseness.LOOSE
        elif meta.avg_vpip < TIGHT_VPIP:
            meta.looseness = TableLooseness.TIGHT
        else:
            meta.looseness = TableLooseness.MODERATE

    # Aggression from average AF.
    if meta.avg_af is not None:
        if meta.avg_af >= AGGRESSIVE_AF:
            meta.aggression = TableAggression.AGGRESSIVE
        elif meta.avg_af < PASSIVE_AF:
            meta.aggression = TableAggression.PASSIVE
        else:
            meta.aggression = TableAggression.MODERATE

    return meta


# ---------------------------------------------------------------------------
# classify_bot_regime
# ---------------------------------------------------------------------------

def classify_bot_regime(
    *,
    stack: int,
    bb_size: int = 10,
    num_players: int = 6,
    start_stack: Optional[int] = None,
    high_water: Optional[int] = None,
    rolling_deltas: Optional[Sequence[float]] = None,
    build_pot_then_fold_rate: Optional[float] = None,
) -> BotRegime:
    """Classify the bot's own regime from stack / trend / leak signals.

    All optional signals default to "unknown"; the classifier degrades
    gracefully and lowers its confidence when data is missing.
    """
    if bb_size <= 0:
        raise ValueError("bb_size must be positive")

    stack_bb = stack / bb_size
    regime = BotRegime()

    regime.stack_bb = stack_bb
    regime.build_pot_then_fold_rate = float(build_pot_then_fold_rate) if build_pot_then_fold_rate is not None else 0.0

    # --- Stack status ------------------------------------------------------
    if stack_bb < SURVIVAL_BB:
        regime.stack_status = StackStatus.CRITICAL
    elif stack_bb < SHORT_BB:
        regime.stack_status = StackStatus.SHORT
    elif stack_bb >= DEEP_BB:
        regime.stack_status = StackStatus.DEEP
    else:
        regime.stack_status = StackStatus.HEALTHY

    # --- Drawdown from peak ------------------------------------------------
    if high_water is not None and high_water > 0:
        regime.high_water_drawdown = max(0.0, (high_water - stack) / high_water)
    else:
        regime.high_water_drawdown = 0.0

    # --- Rolling trend (in bb/hand) ----------------------------------------
    if rolling_deltas:
        deltas_bb = [d / bb_size for d in rolling_deltas]
        avg_bb = sum(deltas_bb) / len(deltas_bb)
        regime.rolling_delta_bb_per_hand = avg_bb
        if avg_bb >= POSITIVE_TREND_BB / 10.0:  # per-hand bb threshold
            regime.trend = TrendDirection.CLIMBING
        elif avg_bb <= NEGATIVE_TREND_BB / 10.0:
            regime.trend = TrendDirection.DECLINING
        else:
            regime.trend = TrendDirection.STABLE
    else:
        regime.rolling_delta_bb_per_hand = None
        regime.trend = TrendDirection.STABLE

    # --- Regime decision ---------------------------------------------------
    # Order matters: survival first, then leak/drawdown grind, then push,
    # with accumulate as the healthy default.
    climbing = regime.trend == TrendDirection.CLIMBING
    leaky = regime.build_pot_then_fold_rate >= BUILD_POT_FOLD_LEAK
    deep_drawdown = regime.high_water_drawdown >= HIGH_WATER_DRAWDOWN

    if regime.stack_status == StackStatus.CRITICAL:
        regime.regime = BotRegimeType.SURVIVAL
    elif leaky or deep_drawdown or regime.stack_status == StackStatus.SHORT:
        regime.regime = BotRegimeType.GRIND
    elif (regime.stack_status == StackStatus.DEEP and climbing
          and regime.build_pot_then_fold_rate < BUILD_POT_FOLD_LEAK):
        regime.regime = BotRegimeType.PUSH
    else:
        regime.regime = BotRegimeType.ACCUMULATE

    # --- Confidence from available signals ---------------------------------
    conf = 0.5  # stack is always present
    if high_water is not None:
        conf += 0.2
    if rolling_deltas:
        conf += 0.15
    if build_pot_then_fold_rate is not None:
        conf += 0.15
    regime.confidence = min(1.0, conf)

    return regime


# ---------------------------------------------------------------------------
# Slice 2: defensive decision-context modules (S4 leak)
# ---------------------------------------------------------------------------
#
# Each module is a pure function returning an Optional[AdaptiveDecisionAdvice]:
#   * ``None`` → no defensive trigger; baseline play
#   * advice   → shadow-only suggestion tagged with a stable module/reason_code
#
# All modules are robust to missing optional signals (regime / table_meta /
# opponent_profile may be ``None``) and never mutate ``context``.

def anti_build_pot_then_fold(
    context: DecisionContext,
    regime: Optional[BotRegime] = None,
    table_meta: Optional[TableMetaProfile] = None,
    opponent_profile: Optional[OpponentBehaviorProfile] = None,
) -> Optional[AdaptiveDecisionAdvice]:
    """S4 leak fix: don't bloat the pot with medium/draw hands that fold to pressure.

    Triggers on *postflop* pot-building actions (raise / bet / all-in) when the
    hand is not strong enough to bet for value AND cannot continue to a raise.
    "Strong enough" = STRONG/NUTS relative strength or PREMIUM hand tier; "can
    continue" = equity at/above ``CONTINUE_EQUITY_THRESHOLD``.

    When the bot's own ``build_pot_then_fold_rate`` is at/above the leak
    threshold, confidence saturates at 1.0 — we *know* this is a leak pattern.
    """
    if not context.is_postflop or not context.is_pot_building:
        return None

    strength = context.relative_strength
    tier = context.hand_tier

    # No signal at all → can't classify; defer to baseline.
    if strength is None and tier is None:
        return None

    # Strong / nutted hands (or premium tier like overpair/TPTK) may bet for value.
    if strength in _STRONG_STRENGTHS or tier == "PREMIUM":
        return None

    # Equity high enough to continue → not a build-pot-then-fold leak.
    if context.hand_equity is not None and context.hand_equity >= CONTINUE_EQUITY_THRESHOLD:
        return None

    # Remaining cases: MEDIUM / WEAK / AIR (with or without a tier signal) and
    # equity below continue threshold. Marginal → "medium build pot", else the
    # weak/draw-without-equity reason.
    if strength == "MEDIUM" or tier == "MARGINAL":
        reason_code = "ANTI_BPF_MEDIUM_BUILD_POT"
        reason = "medium-strength pot-build — prefer check to avoid bloat"
    else:
        reason_code = "ANTI_BPF_DRAW_NO_EQUITY"
        reason = "weak/draw pot-build without equity to continue — prefer check"

    confidence = 0.85 if context.hand_equity is not None else 0.60
    if regime is not None and regime.build_pot_then_fold_rate >= BUILD_POT_FOLD_LEAK:
        confidence = 1.0

    return AdaptiveDecisionAdvice(
        advisory_action=AdvisoryAction.SHADOW_CHECK_INSTEAD,
        module="anti_build_pot_then_fold",
        reason_code=reason_code,
        reason=reason,
        confidence=confidence,
        risk_pct=context.risk_pct,
    )


def drawdown_tighten(
    context: DecisionContext,
    regime: Optional[BotRegime] = None,
    table_meta: Optional[TableMetaProfile] = None,
    opponent_profile: Optional[OpponentBehaviorProfile] = None,
) -> Optional[AdaptiveDecisionAdvice]:
    """Cut speculative preflop hands when the bot is in a drawdown / decline.

    Triggers only on the preflop street when the bot regime shows a large
    drawdown from peak OR a declining trend, AND the hand is speculative
    (MEDIUM/WEAK/AIR strength, not PREMIUM/STRONG tier). Strong / nutted hands
    are never "speculative" and pass through.
    """
    if not context.is_preflop or regime is None:
        return None

    large_dd = regime.high_water_drawdown >= HIGH_WATER_DRAWDOWN
    declining = regime.trend == TrendDirection.DECLINING
    if not (large_dd or declining):
        return None

    strength = context.relative_strength
    tier = context.hand_tier
    if strength is None and tier is None:
        return None

    # Premium / strong hands are not speculative — keep playing them.
    if strength in _STRONG_STRENGTHS or tier in {"PREMIUM", "STRONG"}:
        return None

    if large_dd:
        reason_code = "DRAWDOWN_TIGHTEN_LARGE_DD"
        reason = (
            f"large drawdown ({regime.high_water_drawdown:.0%}) — "
            "tighten speculative preflop"
        )
    else:
        reason_code = "DRAWDOWN_TIGHTEN_DECLINING"
        reason = "declining trend — tighten speculative preflop"

    return AdaptiveDecisionAdvice(
        advisory_action=AdvisoryAction.SHADOW_TIGHTEN_PREFLOP,
        module="drawdown_tighten",
        reason_code=reason_code,
        reason=reason,
        confidence=regime.confidence,
        risk_pct=context.risk_pct,
    )


def anti_pressure_reg(
    context: DecisionContext,
    regime: Optional[BotRegime] = None,
    table_meta: Optional[TableMetaProfile] = None,
    opponent_profile: Optional[OpponentBehaviorProfile] = None,
) -> Optional[AdaptiveDecisionAdvice]:
    """Vs PRESSURE_REG: drop air cbets, but continue robust value under capped risk.

    Two sub-cases:
      * **Air cbet** — a pot-building action with AIR strength vs a pressure
        reg gets raised off its hand; advise SHADOW_CHECK_INSTEAD.
      * **Robust value** — overpair / TPTK (PREMIUM tier) or STRONG/NUTS
        strength can withstand pressure; advise SHADOW_CONTINUE_STRONG_VALUE.
        This advice is gated downstream by the risk cap (requirement 7) so we
        never recommend continuing above ``RISK_CAP_PCT`` of the stack unless
        the hand is NUTS.
    """
    if opponent_profile is None or opponent_profile.behavior_type != OpponentBehaviorType.PRESSURE_REG:
        return None

    strength = context.relative_strength
    tier = context.hand_tier

    # Sub-case A: air cbet / air barrel — drop it.
    if context.is_pot_building and strength == "AIR":
        return AdaptiveDecisionAdvice(
            advisory_action=AdvisoryAction.SHADOW_CHECK_INSTEAD,
            module="anti_pressure_reg",
            reason_code="ANTI_PRESS_REG_AIR_CBET",
            reason="vs PRESSURE_REG — skip air cbet/barrel, avoid getting raised off hand",
            confidence=opponent_profile.confidence,
            risk_pct=context.risk_pct,
        )

    # Sub-case B: robust value hand (overpair / TPTK = PREMIUM, or STRONG+).
    is_robust = strength in _STRONG_STRENGTHS or tier == "PREMIUM"
    if is_robust:
        return AdaptiveDecisionAdvice(
            advisory_action=AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE,
            module="anti_pressure_reg",
            reason_code="ANTI_PRESS_REG_CONTINUE_VALUE",
            reason=(
                "vs PRESSURE_REG — continue with robust value hand "
                "(overpair/TPTK/STRONG+)"
            ),
            confidence=opponent_profile.confidence,
            risk_pct=context.risk_pct,
        )

    return None


# Defensive modules evaluated in priority order by ``recommend_for_decision``.
# (Listed in spec order; first non-None result — after the risk cap gate — wins.)
_DEFENSIVE_MODULES = (
    anti_build_pot_then_fold,
    drawdown_tighten,
    anti_pressure_reg,
)


def _risk_cap_blocks(context: DecisionContext) -> bool:
    """True iff the risk cap forbids a continue recommendation here."""
    return (
        context.risk_pct > RISK_CAP_PCT
        and context.relative_strength != "NUTS"
    )


# ---------------------------------------------------------------------------
# AdaptiveStrategyAdvisor
# ---------------------------------------------------------------------------

class AdaptiveStrategyAdvisor:
    """Pure, shadow-mode advisor.

    :meth:`recommend` never mutates any decision. It observes opponent stats
    and bot regime signals, then returns an :class:`AdaptiveRecommendation`
    containing bounded :class:`PolicyAdjustment` objects tagged with the
    strategy module they would apply to.
    """

    def recommend(
        self,
        *,
        opponent_stats: Optional[Dict[str, OpponentStats]] = None,
        opponent_profiles: Optional[Dict[str, OpponentBehaviorProfile]] = None,
        num_players: int = 6,
        bot_stack: int = 1000,
        bb_size: int = 10,
        bot_start_stack: Optional[int] = None,
        bot_high_water: Optional[int] = None,
        rolling_deltas: Optional[Sequence[float]] = None,
        build_pot_then_fold_rate: Optional[float] = None,
    ) -> AdaptiveRecommendation:
        """Produce a shadow-mode recommendation. No live mutation occurs."""
        # 1. Classify opponents (prefer precomputed profiles, fall back to stats).
        per_opponent: Dict[str, OpponentBehaviorProfile] = {}
        if opponent_profiles:
            per_opponent.update(opponent_profiles)
        if opponent_stats:
            for agent_id, stats in opponent_stats.items():
                if agent_id not in per_opponent:
                    per_opponent[agent_id] = classify_opponent_behavior(stats)

        # 2. Aggregate table dynamics.
        table_meta = build_table_meta(per_opponent, num_players=num_players)

        # 3. Classify bot regime.
        regime = classify_bot_regime(
            stack=bot_stack,
            bb_size=bb_size,
            num_players=num_players,
            start_stack=bot_start_stack,
            high_water=bot_high_water,
            rolling_deltas=rolling_deltas,
            build_pot_then_fold_rate=build_pot_then_fold_rate,
        )

        # 4. Generate bounded, module-tagged adjustments (shadow only).
        adjustments = self._build_adjustments(regime, table_meta, per_opponent)

        # 5. Narrative for logging/audit.
        narrative = self._build_narrative(regime, table_meta, per_opponent, adjustments)

        return AdaptiveRecommendation(
            shadow_mode=True,
            regime=regime,
            table_meta=table_meta,
            per_opponent=per_opponent,
            policy_adjustments=adjustments,
            narrative=narrative,
        )

    # -- Per-decision defensive advice (slice 2, S4 leak) -------------------

    def recommend_for_decision(
        self,
        *,
        base_action: Optional[str] = None,
        context: DecisionContext,
        regime: Optional[BotRegime] = None,
        table_meta: Optional[TableMetaProfile] = None,
        opponent_profile: Optional[OpponentBehaviorProfile] = None,
    ) -> AdaptiveDecisionAdvice:
        """Produce a shadow-only, defensive advisory for a single decision.

        Runs the defensive modules (anti_build_pot_then_fold,
        drawdown_tighten, anti_pressure_reg) in priority order and returns the
        first non-None result. ``SHADOW_CONTINUE_STRONG_VALUE`` is gated by
        the risk cap (requirement 7): if ``context.risk_pct > RISK_CAP_PCT``
        and the hand is not NUTS, the continue advice is suppressed and the
        advisor falls through to the next module (or to a stable NO_CHANGE
        tagged with module=``risk_cap`` / reason_code=``RISK_CAP_BLOCKED``).

        This method **never mutates** ``context``, ``base_action``, or any
        input. The returned advice carries a snapshot of the inputs for
        backtesting.
        """
        base = _normalize_action(base_action) if base_action is not None else context.action

        chosen: Optional[AdaptiveDecisionAdvice] = None
        blocked_by_risk_cap = False

        for module_fn in _DEFENSIVE_MODULES:
            candidate = module_fn(
                context, regime, table_meta, opponent_profile,
            )
            if candidate is None:
                continue
            if candidate.advisory_action == AdvisoryAction.SHADOW_CONTINUE_STRONG_VALUE:
                if _risk_cap_blocks(context):
                    blocked_by_risk_cap = True
                    continue  # fall through to the next module
            chosen = candidate
            break

        if chosen is None:
            if blocked_by_risk_cap:
                chosen = AdaptiveDecisionAdvice(
                    advisory_action=AdvisoryAction.SHADOW_NO_CHANGE,
                    module="risk_cap",
                    reason_code="RISK_CAP_BLOCKED",
                    reason=(
                        f"risk_pct {context.risk_pct:.0%} > {RISK_CAP_PCT:.0%} cap "
                        "and not NUTS — no continue advice"
                    ),
                    confidence=0.0,
                    risk_pct=context.risk_pct,
                )
            else:
                chosen = AdaptiveDecisionAdvice(
                    advisory_action=AdvisoryAction.SHADOW_NO_CHANGE,
                    module="default",
                    reason_code="NO_CHANGE",
                    reason="no defensive trigger — baseline play",
                    confidence=0.0,
                    risk_pct=context.risk_pct,
                )

        # Attach base-action + immutable context snapshot for backtesting.
        chosen.base_action = base
        chosen.base_amount = context.amount
        chosen.context_snapshot = {
            "street": context.street,
            "action": context.action,
            "amount": context.amount,
            "pot": context.pot,
            "to_call": context.to_call,
            "stack": context.stack,
            "hand_equity": context.hand_equity,
            "hand_tier": context.hand_tier,
            "relative_strength": context.relative_strength,
            "num_players": context.num_players,
            "opponent_id": context.opponent_id,
            "risk_pct": context.risk_pct,
            "is_pot_building": context.is_pot_building,
        }
        return chosen

    # -- Adjustment generation ---------------------------------------------

    def _build_adjustments(
        self,
        regime: BotRegime,
        table_meta: TableMetaProfile,
        per_opponent: Dict[str, OpponentBehaviorProfile],
    ) -> List[PolicyAdjustment]:
        adjustments: List[PolicyAdjustment] = []
        comp = table_meta.composition

        # Opponent-driven adjustments.
        folders = comp.get(OpponentBehaviorType.OVERFOLDER, 0)
        rocks = comp.get(OpponentBehaviorType.ROCK, 0)
        steal_targets = folders + rocks
        if steal_targets > 0:
            suggested = min(1.0 + 0.15 * steal_targets, 1.6)
            adjustments.append(PolicyAdjustment(
                module="preflop",
                param="steal_attempt_mult",
                current=1.0,
                suggested=suggested,
                lower_bound=0.5,
                upper_bound=1.6,
                reason=f"{steal_targets} overfolding/tight opponent(s) — raise steal frequency",
                confidence=min(1.0, 0.4 + 0.2 * steal_targets),
            ))

        stations = comp.get(OpponentBehaviorType.CALLING_STATION, 0)
        if stations > 0:
            suggested = min(1.0 + 0.2 * stations, 1.6)
            adjustments.append(PolicyAdjustment(
                module="postflop",
                param="value_bet_width_mult",
                current=1.0,
                suggested=suggested,
                lower_bound=0.6,
                upper_bound=1.6,
                reason=f"{stations} calling station(s) — widen value betting",
                confidence=min(1.0, 0.4 + 0.2 * stations),
            ))

        bluffers = comp.get(OpponentBehaviorType.OVERBLUFFER, 0) + comp.get(OpponentBehaviorType.MANIAC, 0)
        if bluffers > 0:
            suggested = min(1.0 + 0.15 * bluffers, 1.5)
            adjustments.append(PolicyAdjustment(
                module="postflop",
                param="calling_range_mult",
                current=1.0,
                suggested=suggested,
                lower_bound=0.7,
                upper_bound=1.5,
                reason=f"{bluffers} over-aggressive opponent(s) — call down wider",
                confidence=min(1.0, 0.4 + 0.2 * bluffers),
            ))

        # Regime-driven adjustments.
        if regime.regime == BotRegimeType.SURVIVAL:
            adjustments.append(PolicyAdjustment(
                module="preflop",
                param="open_range_width_mult",
                current=1.0,
                suggested=0.8,
                lower_bound=0.5,
                upper_bound=1.0,
                reason="survival regime — tighten open ranges to preserve chips",
                confidence=regime.confidence,
            ))
            adjustments.append(PolicyAdjustment(
                module="decision_engine",
                param="bluff_frequency_mult",
                current=1.0,
                suggested=0.5,
                lower_bound=0.2,
                upper_bound=1.0,
                reason="survival regime — reduce bluff frequency",
                confidence=regime.confidence,
            ))
        elif regime.regime == BotRegimeType.PUSH:
            adjustments.append(PolicyAdjustment(
                module="bet_sizing",
                param="value_bet_sizing_mult",
                current=1.0,
                suggested=1.15,
                lower_bound=0.8,
                upper_bound=1.3,
                reason="push regime — larger value bets to extract at depth",
                confidence=regime.confidence,
            ))

        if regime.build_pot_then_fold_rate >= BUILD_POT_FOLD_LEAK:
            adjustments.append(PolicyAdjustment(
                module="postflop",
                param="fold_to_pressure_mult",
                current=1.0,
                suggested=max(0.7, 1.0 - 0.5 * regime.build_pot_then_fold_rate),
                lower_bound=0.5,
                upper_bound=1.0,
                reason="build-pot-then-fold leak detected — fold earlier, avoid bloating",
                confidence=regime.confidence,
            ))

        if regime.high_water_drawdown >= HIGH_WATER_DRAWDOWN:
            adjustments.append(PolicyAdjustment(
                module="decision_engine",
                param="risk_appetite_mult",
                current=1.0,
                suggested=0.85,
                lower_bound=0.6,
                upper_bound=1.0,
                reason=f"large drawdown from peak ({regime.high_water_drawdown:.0%}) — reduce variance",
                confidence=regime.confidence,
            ))

        return adjustments

    # -- Narrative ----------------------------------------------------------

    @staticmethod
    def _build_narrative(
        regime: BotRegime,
        table_meta: TableMetaProfile,
        per_opponent: Dict[str, OpponentBehaviorProfile],
        adjustments: List[PolicyAdjustment],
    ) -> str:
        parts: List[str] = []
        parts.append(
            f"Shadow recommendation: bot regime={regime.regime.value} "
            f"(stack {regime.stack_bb:.1f}bb, trend {regime.trend.value})."
        )
        parts.append(
            f"Table: {table_meta.num_players}h, "
            f"looseness={table_meta.looseness.value}, "
            f"aggression={table_meta.aggression.value}, "
            f"meta_conf={table_meta.confidence:.2f}."
        )
        if per_opponent:
            type_counts: Dict[str, int] = {}
            for p in per_opponent.values():
                type_counts[p.behavior_type.value] = type_counts.get(p.behavior_type.value, 0) + 1
            summary = ", ".join(f"{k}:{v}" for k, v in sorted(type_counts.items()))
            parts.append(f"Opponents: {summary}.")
        if adjustments:
            mod_summary = ", ".join(
                f"{a.module}.{a.param}={a.suggested:.2f}" for a in adjustments
            )
            parts.append(f"Adjustments: {mod_summary}.")
        else:
            parts.append("No policy adjustments proposed (baseline play).")
        return " ".join(parts)
