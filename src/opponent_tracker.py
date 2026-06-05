"""Opponent tracking and PVP strategy adaptation.

OpponentTracker models opponents for PVP (Playground S1) by collecting
per-hand statistics, classifying opponent types, and producing strategy
adjustments that downstream decision modules can consume.

Persistence is via the shared .arena-poker-state file under the 'opponents' key,
using PokerState for atomic writes.
"""

from __future__ import annotations

import enum
import logging
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from src.state import PokerState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_HANDS_BASIC = 10    # minimum hands before any stat-based adjustment
MIN_HANDS_RELIABLE = 30 # minimum hands for reliable classification

# ---------------------------------------------------------------------------
# Opponent classification enum
# ---------------------------------------------------------------------------

class OpponentType(enum.Enum):
    """Opponent play-style categories."""
    ROCK = "ROCK"                       # tight-passive
    MANIAC = "MANIAC"                   # loose-aggressive
    CALLING_STATION = "CALLING_STATION" # loose-passive
    TAG = "TAG"                         # tight-aggressive
    LAG = "LAG"                         # loose-aggressive (moderate)
    UNKNOWN = "UNKNOWN"                 # insufficient data


# ---------------------------------------------------------------------------
# Per-opponent stats dataclass
# ---------------------------------------------------------------------------

@dataclass
class OpponentStats:
    """Running statistics for a single opponent."""

    agent_id: str = ""
    hands_played: int = 0

    # Preflop stats (counts)
    vpip_opportunities: int = 0   # hands where they could put money in preflop
    vpip_count: int = 0           # hands where they actually put money in preflop
    pfr_opportunities: int = 0    # hands where they could raise preflop
    pfr_count: int = 0            # hands where they raised preflop
    three_bet_opportunities: int = 0  # hands where they faced a raise preflop
    three_bet_count: int = 0          # hands where they 3-bet

    # Postflop stats (counts)
    postflop_bet_or_raise: int = 0    # aggressive postflop actions
    postflop_call: int = 0            # passive postflop actions

    # Facing cbet stats
    faced_cbet_count: int = 0     # times facing a cbet
    fold_to_cbet_count: int = 0   # times folding to a cbet

    # Showdown stats
    saw_flop_count: int = 0       # hands where they saw the flop
    went_to_showdown: int = 0     # hands where they went to showdown

    # ------------------------------------------------------------------
    # Derived percentages (0-100 scale, None if insufficient data)
    # ------------------------------------------------------------------

    @property
    def vpip(self) -> Optional[float]:
        """Voluntarily Put $ In Pot — percentage of hands where they put money in preflop."""
        if self.vpip_opportunities < MIN_HANDS_BASIC:
            return None
        return (self.vpip_count / self.vpip_opportunities) * 100.0

    @property
    def pfr(self) -> Optional[float]:
        """Pre-Flop Raise — percentage of hands where they raised preflop."""
        if self.pfr_opportunities < MIN_HANDS_BASIC:
            return None
        return (self.pfr_count / self.pfr_opportunities) * 100.0

    @property
    def af(self) -> Optional[float]:
        """Aggression Factor — (bet+raise) / call postflop."""
        if self.postflop_call == 0 and self.postflop_bet_or_raise == 0:
            return None
        if self.postflop_call == 0:
            return float(self.postflop_bet_or_raise)  # all aggression, no calls
        return self.postflop_bet_or_raise / self.postflop_call

    @property
    def fold_to_cbet(self) -> Optional[float]:
        """Fold rate when facing a continuation bet."""
        if self.faced_cbet_count < MIN_HANDS_BASIC:
            return None
        return (self.fold_to_cbet_count / self.faced_cbet_count) * 100.0

    @property
    def three_bet_freq(self) -> Optional[float]:
        """3-bet frequency when facing a raise preflop."""
        if self.three_bet_opportunities < MIN_HANDS_BASIC:
            return None
        return (self.three_bet_count / self.three_bet_opportunities) * 100.0

    @property
    def wtsd(self) -> Optional[float]:
        """Went To ShowDown — percentage of flops seen that went to showdown."""
        if self.saw_flop_count < MIN_HANDS_BASIC:
            return None
        return (self.went_to_showdown / self.saw_flop_count) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict for JSON persistence."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OpponentStats:
        """Deserialize from a plain dict."""
        # Only take fields that exist in the dataclass
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Strategy adjustment dataclass
# ---------------------------------------------------------------------------

@dataclass
class StrategyAdjustment:
    """Adjustments to apply based on opponent classification.

    These are multipliers or flags that the decision engine uses to
    modify its baseline (GTO) strategy.
    """

    bluff_frequency_mult: float = 1.0    # multiplier on bluff frequency
    value_bet_width_mult: float = 1.0    # multiplier on value betting range width
    calling_range_mult: float = 1.0      # multiplier on calling range width
    steal_attempt_mult: float = 1.0      # multiplier on steal attempt frequency
    c_bet_frequency_mult: float = 1.0    # multiplier on cbet frequency
    trap_with_strong_hands: bool = False  # slow-play strong hands
    never_bluff: bool = False            # disable bluffs entirely
    play_gto: bool = True               # use default balanced play


# ---------------------------------------------------------------------------
# Classification thresholds and strategy mappings
# ---------------------------------------------------------------------------

def classify_opponent(stats: OpponentStats, min_hands: int = MIN_HANDS_RELIABLE) -> OpponentType:
    """Classify an opponent based on their accumulated statistics.

    Args:
        min_hands: Minimum hands to attempt classification. Defaults to
            MIN_HANDS_RELIABLE (30). Set to MIN_HANDS_BASIC (10) for
            preliminary classification used in blending.

    Returns UNKNOWN if insufficient data (< min_hands) or key stats unavailable.
    """
    if stats.hands_played < min_hands:
        return OpponentType.UNKNOWN

    vpip = stats.vpip
    af = stats.af

    # If we don't have enough data for key stats, stay unknown
    if vpip is None or af is None:
        return OpponentType.UNKNOWN

    # ROCK: tight-passive — VPIP<20, AF<1.0
    if vpip < 20 and af < 1.0:
        return OpponentType.ROCK

    # MANIAC: loose-aggressive — VPIP>45, AF>3.0
    if vpip > 45 and af > 3.0:
        return OpponentType.MANIAC

    # CALLING_STATION: loose-passive — VPIP>40, AF<1.0
    if vpip > 40 and af < 1.0:
        return OpponentType.CALLING_STATION

    # TAG: tight-aggressive — VPIP 20-28, AF 1.5-2.5
    if 20 <= vpip <= 28 and 1.5 <= af <= 2.5:
        return OpponentType.TAG

    # LAG: loose-aggressive — VPIP 28-40, AF 2.0-3.0
    if 28 <= vpip <= 40 and 2.0 <= af <= 3.0:
        return OpponentType.LAG

    # Fallback: if we have enough hands but don't fit neatly, use heuristics
    # Tight player with some aggression
    if vpip < 25 and af >= 1.0:
        return OpponentType.TAG

    # Loose player with aggression
    if vpip > 30 and af >= 2.0:
        return OpponentType.LAG

    # Loose player, passive
    if vpip > 30 and af < 1.5:
        return OpponentType.CALLING_STATION

    # Tight player, passive
    if vpip < 25 and af < 1.5:
        return OpponentType.ROCK

    # Default to UNKNOWN if nothing matches cleanly
    return OpponentType.UNKNOWN


def get_strategy_adjustment(opp_type: OpponentType) -> StrategyAdjustment:
    """Return the strategy adjustment for a given opponent type.

    Multipliers > 1.0 increase the relevant behavior; < 1.0 decreases it.
    """
    adjustments = {
        OpponentType.ROCK: StrategyAdjustment(
            bluff_frequency_mult=1.8,    # bluff more — they fold too much
            value_bet_width_mult=0.9,    # value bet slightly narrower — they're tight
            calling_range_mult=0.8,      # call less — they only bet with strong hands
            steal_attempt_mult=1.6,      # steal more — they fold their blinds
            c_bet_frequency_mult=1.4,    # cbet more — they fold postflop
            trap_with_strong_hands=False,
            never_bluff=False,
            play_gto=False,
        ),
        OpponentType.MANIAC: StrategyAdjustment(
            bluff_frequency_mult=0.4,    # bluff less — they call/raise too much
            value_bet_width_mult=1.3,    # value bet wider — they pay off with weak hands
            calling_range_mult=1.4,      # call more — let them hang themselves
            steal_attempt_mult=0.6,      # steal less — they 3bet/defend aggressively
            c_bet_frequency_mult=0.6,    # cbet less — they raise cbets frequently
            trap_with_strong_hands=True,  # slow-play — let them bet into us
            never_bluff=False,
            play_gto=False,
        ),
        OpponentType.CALLING_STATION: StrategyAdjustment(
            bluff_frequency_mult=0.6,    # V8: was 0.1 — stations DO fold to multi-barrel + scare cards (target 20-38% bluff per top agents)
            value_bet_width_mult=1.5,    # value bet very wide — they call with worse
            calling_range_mult=0.9,      # call at normal rate
            steal_attempt_mult=0.7,      # steal less — they don't fold preflop
            c_bet_frequency_mult=1.2,    # cbet for value — they call too much
            trap_with_strong_hands=False,
            never_bluff=False,           # V8: was True — CRITICAL FIX: removing this unblocks bluffs that were all being suppressed by decision_engine
            play_gto=False,
        ),
        OpponentType.TAG: StrategyAdjustment(
            bluff_frequency_mult=1.0,    # balanced — they'll catch excessive bluffs
            value_bet_width_mult=1.0,    # standard value range
            calling_range_mult=1.0,      # standard calling range
            steal_attempt_mult=1.0,      # standard steal frequency
            c_bet_frequency_mult=1.0,    # standard cbet frequency
            trap_with_strong_hands=False,
            never_bluff=False,
            play_gto=True,
        ),
        OpponentType.LAG: StrategyAdjustment(
            bluff_frequency_mult=0.8,    # slightly less bluffing — they play back
            value_bet_width_mult=1.1,    # value bet a bit wider
            calling_range_mult=1.2,      # call a bit more — they're aggressive
            steal_attempt_mult=0.9,      # steal a bit less — they 3bet light
            c_bet_frequency_mult=0.9,    # cbet a bit less — they raise cbets
            trap_with_strong_hands=True,  # occasionally trap
            never_bluff=False,
            play_gto=False,
        ),
        OpponentType.UNKNOWN: StrategyAdjustment(
            bluff_frequency_mult=1.0,
            value_bet_width_mult=1.0,
            calling_range_mult=1.0,
            steal_attempt_mult=1.0,
            c_bet_frequency_mult=1.0,
            trap_with_strong_hands=False,
            never_bluff=False,
            play_gto=True,
        ),
    }
    return adjustments[opp_type]


# ---------------------------------------------------------------------------
# Confidence weighting
# ---------------------------------------------------------------------------

def sample_weight(hands_played: int) -> float:
    """Return a confidence weight [0, 1] based on sample size.

    Returns 0 for < MIN_HANDS_BASIC, ramps to 1.0 by MIN_HANDS_RELIABLE.
    Used to blend GTO adjustments with opponent-specific ones.
    """
    if hands_played < MIN_HANDS_BASIC:
        return 0.0
    if hands_played >= MIN_HANDS_RELIABLE:
        return 1.0
    # Linear ramp between MIN_HANDS_BASIC and MIN_HANDS_RELIABLE
    return (hands_played - MIN_HANDS_BASIC) / (MIN_HANDS_RELIABLE - MIN_HANDS_BASIC)


# ---------------------------------------------------------------------------
# Main OpponentTracker class
# ---------------------------------------------------------------------------

class OpponentTracker:
    """Track opponents and produce strategy adjustments.

    Usage:
        tracker = OpponentTracker()
        tracker.record_hand(agent_id, hand_data)
        adj = tracker.get_adjustment(agent_id)
        # adj is a StrategyAdjustment with multipliers for the decision engine
    """

    def __init__(self, state_path: Optional[str] = None) -> None:
        """Initialize tracker.

        Args:
            state_path: Path to .arena-poker-state file. Defaults to ~/.
        """
        self._poker_state = PokerState(state_path)
        self._opponents: Dict[str, OpponentStats] = {}
        self._load()

    # -- Persistence --------------------------------------------------------

    def _load(self) -> None:
        """Load opponent data from the shared state file."""
        state = self._poker_state.load()
        opponents_data = state.get("opponents", {})
        if not isinstance(opponents_data, dict):
            logger.warning("opponents key in state file is not a dict — resetting")
            opponents_data = {}

        self._opponents = {}
        for agent_id, stats_dict in opponents_data.items():
            if isinstance(stats_dict, dict):
                self._opponents[agent_id] = OpponentStats.from_dict(stats_dict)

    def _save(self) -> None:
        """Persist opponent data to the shared state file."""
        opponents_data = {
            agent_id: stats.to_dict()
            for agent_id, stats in self._opponents.items()
        }
        self._poker_state.update(opponents=opponents_data)

    # -- Public API ---------------------------------------------------------

    def record_hand(
        self,
        agent_id: str,
        hand_data: Dict[str, Any],
    ) -> OpponentStats:
        """Record observations from a single hand for an opponent.

        Args:
            agent_id: Unique identifier for the opponent.
            hand_data: Dict with observed actions for this hand. Expected keys:
                - vpip_opportunity (bool): could they put money in preflop?
                - vpip (bool): did they put money in preflop?
                - pfr_opportunity (bool): could they raise preflop?
                - pfr (bool): did they raise preflop?
                - three_bet_opportunity (bool): did they face a raise preflop?
                - three_bet (bool): did they 3-bet?
                - postflop_bet_or_raise (int): aggressive postflop actions
                - postflop_call (int): passive postflop actions
                - faced_cbet (bool): did they face a cbet?
                - folded_to_cbet (bool): did they fold to the cbet?
                - saw_flop (bool): did they see the flop?
                - went_to_showdown (bool): did they go to showdown?

        Returns:
            Updated OpponentStats for this opponent.
        """
        if agent_id not in self._opponents:
            self._opponents[agent_id] = OpponentStats(agent_id=agent_id)

        stats = self._opponents[agent_id]
        stats.hands_played += 1

        # Preflop stats
        if hand_data.get("vpip_opportunity", False):
            stats.vpip_opportunities += 1
            if hand_data.get("vpip", False):
                stats.vpip_count += 1

        if hand_data.get("pfr_opportunity", False):
            stats.pfr_opportunities += 1
            if hand_data.get("pfr", False):
                stats.pfr_count += 1

        if hand_data.get("three_bet_opportunity", False):
            stats.three_bet_opportunities += 1
            if hand_data.get("three_bet", False):
                stats.three_bet_count += 1

        # Postflop stats
        stats.postflop_bet_or_raise += hand_data.get("postflop_bet_or_raise", 0)
        stats.postflop_call += hand_data.get("postflop_call", 0)

        # Facing cbet
        if hand_data.get("faced_cbet", False):
            stats.faced_cbet_count += 1
            if hand_data.get("folded_to_cbet", False):
                stats.fold_to_cbet_count += 1

        # Showdown
        if hand_data.get("saw_flop", False):
            stats.saw_flop_count += 1
            if hand_data.get("went_to_showdown", False):
                stats.went_to_showdown += 1

        self._save()
        return stats

    def record_hand_raw(
        self,
        agent_id: str,
        *,
        vpip_opportunity: bool = False,
        vpip: bool = False,
        pfr_opportunity: bool = False,
        pfr: bool = False,
        three_bet_opportunity: bool = False,
        three_bet: bool = False,
        postflop_bet_or_raise: int = 0,
        postflop_call: int = 0,
        faced_cbet: bool = False,
        folded_to_cbet: bool = False,
        saw_flop: bool = False,
        went_to_showdown: bool = False,
    ) -> OpponentStats:
        """Convenience wrapper: record a hand using keyword arguments.

        Useful when constructing observations programmatically rather than
        from a parsed API response dict.
        """
        return self.record_hand(agent_id, {
            "vpip_opportunity": vpip_opportunity,
            "vpip": vpip,
            "pfr_opportunity": pfr_opportunity,
            "pfr": pfr,
            "three_bet_opportunity": three_bet_opportunity,
            "three_bet": three_bet,
            "postflop_bet_or_raise": postflop_bet_or_raise,
            "postflop_call": postflop_call,
            "faced_cbet": faced_cbet,
            "folded_to_cbet": folded_to_cbet,
            "saw_flop": saw_flop,
            "went_to_showdown": went_to_showdown,
        })

    def get_stats(self, agent_id: str) -> Optional[OpponentStats]:
        """Return stats for an opponent, or None if never seen."""
        return self._opponents.get(agent_id)

    def classify(self, agent_id: str) -> OpponentType:
        """Classify an opponent. Returns UNKNOWN if insufficient data."""
        stats = self._opponents.get(agent_id)
        if stats is None:
            return OpponentType.UNKNOWN
        return classify_opponent(stats)

    def get_adjustment(self, agent_id: str) -> StrategyAdjustment:
        """Get the strategy adjustment for an opponent.

        The adjustment is weighted by sample confidence — if we have few
        hands, we blend toward GTO (identity multipliers).
        """
        stats = self._opponents.get(agent_id)
        if stats is None:
            return StrategyAdjustment()  # default GTO

        # Use preliminary classification (10+ hands) for blending,
        # full classification (30+ hands) is what classify() returns publicly
        opp_type = classify_opponent(stats, min_hands=MIN_HANDS_BASIC)
        raw_adj = get_strategy_adjustment(opp_type)
        weight = sample_weight(stats.hands_played)

        if weight >= 1.0:
            return raw_adj

        # Blend with GTO defaults
        gto = StrategyAdjustment()
        return StrategyAdjustment(
            bluff_frequency_mult=_blend(gto.bluff_frequency_mult, raw_adj.bluff_frequency_mult, weight),
            value_bet_width_mult=_blend(gto.value_bet_width_mult, raw_adj.value_bet_width_mult, weight),
            calling_range_mult=_blend(gto.calling_range_mult, raw_adj.calling_range_mult, weight),
            steal_attempt_mult=_blend(gto.steal_attempt_mult, raw_adj.steal_attempt_mult, weight),
            c_bet_frequency_mult=_blend(gto.c_bet_frequency_mult, raw_adj.c_bet_frequency_mult, weight),
            trap_with_strong_hands=raw_adj.trap_with_strong_hands and weight >= 0.5,
            never_bluff=raw_adj.never_bluff and weight >= 0.5,
            play_gto=weight < 0.5 or raw_adj.play_gto,
        )

    def get_all_opponents(self) -> Dict[str, OpponentType]:
        """Return classification for all tracked opponents."""
        return {aid: classify_opponent(s) for aid, s in self._opponents.items()}

    def forget(self, agent_id: str) -> None:
        """Remove tracking data for an opponent."""
        self._opponents.pop(agent_id, None)
        self._save()

    def reset(self) -> None:
        """Clear all opponent tracking data."""
        self._opponents.clear()
        self._save()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blend(default: float, adjusted: float, weight: float) -> float:
    """Linearly blend between default and adjusted value by weight."""
    return default * (1.0 - weight) + adjusted * weight
