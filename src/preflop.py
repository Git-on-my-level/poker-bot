"""
Preflop strategy module — position-aware preflop decision making.

Implements:
- Sklansky-Karlsson hand groups (1-9) for hand strength classification
- Position-aware ranges for UTG, MP, CO, BTN, SB, BB
- Action-ahead logic: unopened, facing limper(s), facing raise, facing 3bet
- Stack-depth adjustments
- Wide VPIP (35-45%) strategy vs calling-station panel (Range Foundry E13 style)
- Structured decision output: {action, amount, confidence, reasoning}

Strategy notes (T-WIDE: Range Foundry E13 approach):
- Open ALL pairs from ALL positions (set-mining vs stations that overpay)
- ALL suited aces from any position (nut flush draw + wheel potential)
- ALL suited connectors in position (cheap flops, huge implied odds vs stations)
- 3-bet sizing 4-5x vs stations (they don't fold, so charge them more)
- Iso-raises +2-3 BB per limper (thin the field, play HU with position)
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _profile_get(profile: Any, path: str, default=None):
    """Read dotted config from StrategyProfile-like objects or dicts."""
    if profile is None:
        return default
    if hasattr(profile, "get"):
        try:
            return profile.get(path, default)
        except TypeError:
            pass
    if isinstance(profile, dict):
        cur = profile
        for key in path.split("."):
            if not isinstance(cur, dict):
                return default
            cur = cur.get(key)
            if cur is None:
                return default
        return cur
    return default


# ---------------------------------------------------------------------------
# Enums & data structures
# ---------------------------------------------------------------------------

class Position(enum.Enum):
    """Table positions, ordered from earliest (UTG) to latest (BB)."""
    UTG = "UTG"
    MP = "MP"
    CO = "CO"
    BTN = "BTN"
    SB = "SB"
    BB = "BB"


class ActionType(enum.Enum):
    RAISE = "RAISE"
    CALL = "CALL"
    FOLD = "FOLD"
    CHECK = "CHECK"  # BB option when unraised
    ALL_IN = "ALL_IN"


class PotState(enum.Enum):
    """What has happened before it's our turn."""
    UNOPENED = "UNOPENED"          # No action yet
    FACING_LIMPER = "FACING_LIMPER"  # One or more limpers, no raise
    FACING_RAISE = "FACING_RAISE"    # Someone open-raised
    FACING_3BET = "FACING_3BET"     # Someone 3-bet


@dataclass
class PreflopDecision:
    action: ActionType
    amount: Optional[int]  # raise size in big blinds (None for FOLD/CHECK)
    confidence: float      # 0.0 - 1.0
    reasoning: str


# ---------------------------------------------------------------------------
# Card / Hand helpers
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
RANK_VALUE = {r: i for i, r in enumerate(RANKS, 2)}  # '2'→2, 'A'→14
SUITES = "schd"


def _hand_key(rank1: str, rank2: str, suited: bool) -> str:
    """
    Normalize a two-card hand to a canonical key like 'AKs', 'T9o', 'JJ'.
    Higher rank first, 's' for suited, 'o' for offsuit.
    """
    r1_val, r2_val = RANK_VALUE[rank1.upper()], RANK_VALUE[rank2.upper()]
    if r1_val < r2_val:
        r1_val, r2_val = r2_val, r1_val
    hi = next(r for r, v in RANK_VALUE.items() if v == r1_val)
    lo = next(r for r, v in RANK_VALUE.items() if v == r2_val)
    if r1_val == r2_val:
        return f"{hi}{hi}"  # pocket pair
    suffix = "s" if suited else "o"
    return f"{hi}{lo}{suffix}"


def parse_hand(card1: str, card2: str) -> tuple[str, str, bool]:
    """
    Parse two card strings like 'Ah', 'Ks' → (rank_hi, rank_lo, suited).
    Accepts 'Ah Ks', individual strings, or rank-only like 'A', 'K'.
    """
    def _parse(c: str) -> tuple[str, str]:
        c = c.strip()
        if len(c) == 2:
            return c[0].upper(), c[1].lower()
        elif len(c) == 1:
            return c.upper(), "x"  # unknown suit
        raise ValueError(f"Invalid card: {c}")

    r1, s1 = _parse(card1)
    r2, s2 = _parse(card2)
    suited = (s1 != "x" and s2 != "x" and s1 == s2)
    v1, v2 = RANK_VALUE[r1], RANK_VALUE[r2]
    if v1 < v2:
        r1, r2 = r2, r1
    return r1, r2, suited


def hand_notation(card1: str, card2: str) -> str:
    """Return canonical hand notation like 'AKs', '72o', 'JJ'."""
    hi, lo, suited = parse_hand(card1, card2)
    return _hand_key(hi, lo, suited)



SKLANSKY_GROUPS: dict[str, int] = {}

# Group 1
for h in ["AA", "KK", "QQ", "JJ", "AKs"]:
    SKLANSKY_GROUPS[h] = 1
# Group 2
for h in ["TT", "AQs", "AJs", "KQs", "AKo"]:
    SKLANSKY_GROUPS[h] = 2
# Group 3
for h in ["99", "JTs", "QJs", "KJs", "ATs", "AQo"]:
    SKLANSKY_GROUPS[h] = 3
# Group 4
for h in ["T9s", "KQo", "88", "QTs", "98s", "J9s", "AJo", "KTs"]:
    SKLANSKY_GROUPS[h] = 4
# Group 5
for h in [
    "77", "87s", "Q9s", "T8s", "KJo", "QJo", "JTo",
    "76s", "97s", "A7s", "A8s", "A6s", "A5s", "A4s", "A3s", "A2s", "65s",
]:
    SKLANSKY_GROUPS[h] = 5
# Group 6
for h in ["66", "ATo", "55", "86s", "KTo", "QTo", "54s", "K9s", "J8s", "75s"]:
    SKLANSKY_GROUPS[h] = 6
# Group 7
for h in [
    "44", "J9o", "43s", "64s", "33", "98o", "85s", "J7s", "53s", "22",
    "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s", "T7o", "Q8s",
]:
    SKLANSKY_GROUPS[h] = 7
# Group 8
for h in [
    "87o", "53o", "A9o", "Q9o", "76o", "97o", "42s", "32s",
    "96s", "85s", "J8o", "J6s", "J5s", "J4s", "J3s", "J2s", "T6o", "T5s",
]:
    SKLANSKY_GROUPS[h] = 8


def sklansky_group(hand: str) -> int:
    """
    Return the Sklansky group (1-9) for a hand in canonical notation.
    9 = not in any group (trash).
    """
    return SKLANSKY_GROUPS.get(hand, 9)


OPEN_RAISE_RANGES: dict[Position, set[str]] = {
    Position.UTG: {
        # ALL pairs from ALL positions
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Suited broadway + connectors + one-gappers + two-gappers
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s",
        "JTs", "J9s", "J8s", "J7s",
        "T9s", "T8s", "T7s", "T6s",
        "98s", "97s", "87s", "86s", "76s", "65s", "54s", "43s",
        # V3: WIDENED — almost all offsuit aces (A-high has showdown value vs stations)
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o",
        # Offsuit broadway + connectors
        "KQo", "KJo", "KTo", "K9o",
        "QJo", "QTo", "Q9o",
        "JTo", "J9o",
        "T9o", "T8o",
        "98o", "97o",
    },
    Position.MP: {
        # ALL pairs from ALL positions
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces from any position
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Suited broadway + connectors + gappers (V3: widened)
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s",
        "JTs", "J9s", "J8s", "J7s",
        "T9s", "T8s", "T7s", "T6s",
        "98s", "97s", "87s", "86s", "76s", "65s", "54s", "43s",
        # V3: WIDENED — all offsuit aces
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o",
        # Offsuit broadway + connectors (V3: widened)
        "KQo", "KJo", "KTo", "K9o", "K8o",
        "QJo", "QTo", "Q9o", "Q8o",
        "JTo", "J9o", "J8o",
        "T9o", "T8o", "T7o",
        "98o", "97o", "87o", "76o",
    },
    Position.CO: {
        # ALL pairs from ALL positions
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces from any position
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # ALL suited connectors in position (V3: widened)
        "43s", "54s", "65s", "76s", "87s", "98s", "T9s", "JTs", "QJs", "KQs",
        # Suited one-gappers + broadway + K/Q/J/Txs
        "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s",
        "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s",
        "J9s", "J8s", "J7s", "J6s",
        "T8s", "T7s", "T6s",
        "97s", "96s",
        "86s", "75s", "64s", "53s",
        # Offsuit — V3: ULTRA WIDE CO opening (~70%+ of hands)
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o",
        "QJo", "QTo", "Q9o", "Q8o", "Q7o",
        "JTo", "J9o", "J8o", "J7o",
        "T9o", "T8o", "T7o", "T6o",
        "98o", "97o", "96o", "87o",
    },
    Position.BTN: {
        # ALL pairs from ALL positions
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces from any position
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # ALL suited connectors in position (including tiny)
        "32s", "43s", "54s", "65s", "76s", "87s", "98s", "T9s", "JTs", "QJs", "KQs",
        # Suited one-gappers + broadway + K/Q/J/T/9xs
        "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s",
        "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s",
        "J9s", "J8s", "J7s", "J6s",
        "T8s", "T7s", "T6s",
        "97s", "96s",
        "86s", "75s", "64s", "53s", "42s",
        # V3: ULTRA WIDE BTN — offsuit (~80%+ of hands)
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "K6o", "K5o",
        "QJo", "QTo", "Q9o", "Q8o", "Q7o", "Q6o",
        "JTo", "J9o", "J8o", "J7o", "J6o",
        "T9o", "T8o", "T7o", "T6o",
        "98o", "97o", "96o", "87o", "86o", "76o",
    },
    Position.SB: {
        # ALL pairs from ALL positions
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces from any position
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # ALL suited connectors (V3: widened)
        "54s", "65s", "76s", "87s", "98s", "T9s", "JTs", "QJs", "KQs",
        # Suited broadway + one-gappers
        "KJs", "KTs", "K9s", "K8s", "K7s", "K6s",
        "QTs", "Q9s", "Q8s", "Q7s",
        "J9s", "J8s",
        "T8s", "T7s",
        "97s", "86s", "75s", "64s",
        # V3: WIDENED SB offsuit
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o",
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o",
        "QJo", "QTo", "Q9o", "Q8o",
        "JTo", "J9o", "J8o",
        "T9o", "T8o", "T7o",
        "98o", "97o",
    },
    Position.BB: {
        # BB open-raise: wider than before (V3)
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s",
        "AKo", "AQo", "AJo", "ATo", "A9o",
        "KQs", "KJs", "KTs", "K9s",
        "QJs", "QTs", "Q9s",
        "JTs", "J9s", "T9s", "98s", "87s", "76s",
        "KQo", "KJo", "KTo", "QJo", "QTo", "JTo",
    },
}

PVP_OPEN_RAISE_RANGES: dict[Position, set[str]] = {
    Position.UTG: {
        # V19: Tightened to ~14% (was ~19%, producing 61% VPIP)
        # Pairs ALL pairs (set mining + made hand value)
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s",
        # Suited broadway + connectors (playable postflop OOP)
        "KQs", "KJs", "KTs",
        "QJs", "QTs",
        "JTs", "T9s",
        "98s", "87s", "76s",
        # Offsuit broadway + AJo only (raw strength OOP)
        "AKo", "AQo", "AJo", "KQo",
    },
    Position.MP: {
        # V19: Tightened to ~20% (was ~30%)
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # Suited aces A4s+
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s",
        # Suited broadway + connectors
        "KQs", "KJs", "KTs", "K9s",
        "QJs", "QTs", "Q9s",
        "JTs", "J9s",
        "T9s", "T8s",
        "98s", "87s", "76s", "65s",
        # Offsuit broadway + strong connectors
        "AKo", "AQo", "AJo", "ATo",
        "KQo", "KJo", "KTo",
        "QJo", "QTo",
        "JTo",
    },
    Position.CO: {
        # V19: Tightened to ~24% (was ~31%)
        # ALL pairs (set mining is huge in 6-max)
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # Suited aces A5s+ (keep wheel suited aces for IP play)
        "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Suited broadway + connectors (position advantage)
        "KQs", "KJs", "KTs", "K9s",
        "QJs", "QTs", "Q9s",
        "JTs", "J9s",
        "T9s", "T8s",
        "98s", "87s", "76s", "65s", "54s",
        # Offsuit broadway + strong connectors (IP = can realize equity)
        "AKo", "AQo", "AJo", "ATo",
        "KQo", "KJo", "KTo",
        "QJo", "QTo",
        "JTo", "J9o",
        "T9o",
    },
    Position.BTN: {
        # V19: Tightened to ~38% (was 50% — biggest VPIP contributor)
        # ALL pairs (steal with any pair)
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # Suited aces ALL suited aces (suited = big edge IP)
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Suited broadway + connectors (remove weak gappers K6s-, Q6s-, J6s-, T6s, 96s-, 75s-, 43s)
        "KQs", "KJs", "KTs", "K9s", "K8s",
        "QJs", "QTs", "Q9s", "Q8s",
        "JTs", "J9s", "J8s",
        "T9s", "T8s", "T7s",
        "98s", "97s", "87s", "86s", "76s", "65s", "54s",
        # Offsuit — tightened steal range (~45% of offsuit, was ~70%)
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o",
        "KQo", "KJo", "KTo", "K9o",
        "QJo", "QTo", "Q9o",
        "JTo", "J9o",
        "T9o", "T8o",
    },
    Position.SB: {
        # V19: Slightly tightened to ~22% (was ~24%)
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # Suited aces A5s+ (broad but not trash)
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s",
        # Suited broadway + connectors
        "KQs", "KJs", "KTs", "K9s",
        "QJs", "QTs", "Q9s",
        "JTs", "J9s", "T9s", "98s", "87s",
        # Offsuit broadway only (OOP, no positional edge)
        "AKo", "AQo", "AJo", "ATo",
        "KQo", "KJo", "KTo",
        "QJo", "QTo",
        "JTo",
    },
    Position.BB: {
        # V19: Tightened defend to ~36% (was ~50%+ — massive over-defend)
        # Pairs all pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # Suited aces A5s+ (good implied odds)
        "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Suited broadway + connectors (remove weakest gappers)
        "KQs", "KJs", "KTs", "K9s", "K8s",
        "QJs", "QTs", "Q9s", "Q8s",
        "JTs", "J9s", "J8s",
        "T9s", "T8s",
        "98s", "97s", "87s", "86s", "76s", "65s", "54s",
        # Offsuit — defend broadway + strong connectors only
        "AKo", "AQo", "AJo", "ATo", "A9o",
        "KQo", "KJo", "KTo", "K9o",
        "QJo", "QTo",
        "JTo", "J9o",
        "T9o",
    },
}

# PVP mode V3: Wider calling ranges for 6-max (defend more vs aggression)
# Target: defend ~45-55% of hands in position, ~35% OOP
PVP_CALL_RAISE_RANGES: dict[Position, set[str]] = {
    Position.UTG: {"AA", "KK", "QQ", "JJ", "TT", "AKs", "AKo", "AQs", "AQo", "AJs"},
    Position.MP: {"TT+", "AKs", "AQs", "AJs", "AKo", "AQo", "KQs"},
    Position.CO: {"88+", "AKs", "AQs", "AJs", "ATs", "AKo", "AQo", "AJo", "KQs", "KJs"},
    Position.BTN: {"55+", "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "AKo", "AQo", "AJo", "ATo", "KQs", "KJs", "QJs", "JTs"},
    Position.SB: {"88+", "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "AKo", "AQo", "AJo", "ATo", "KQs", "KJs", "QJs", "JTs", "T9s", "99", "88"},
    Position.BB: {"22+", "A2s+", "AKo", "AQo", "AJo", "ATo", "A9o", "KQo", "KJo", "QJo", "JTo", "KQs", "QJs", "JTs", "T9s", "98s"},
}

# Calling range when facing a raise (cold call)
# WIDENED vs calling stations — implied odds are huge.
# They pay us off when we hit sets, flushes, straights.
CALL_RAISE_RANGES: dict[Position, set[str]] = {
    Position.UTG: {
        # ALL pairs (set-mine vs stations)
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces (nut flush potential)
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Top offsuit + suited broadway
        "AKo", "AQo", "AJo",
        "KQs", "KJs",
        "QJs",
        "JTs", "T9s", "98s",
    },
    Position.MP: {
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Offsuit + suited broadway/connectors
        "AKo", "AQo", "AJo", "ATo",
        "KQs", "KJs", "KTs",
        "KQo", "KJo",
        "QJs", "QTs",
        "JTs", "J9s", "T9s",
        "98s", "87s", "76s",
    },
    Position.CO: {
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Offsuit + suited broadway/connectors
        "AKo", "AQo", "AJo", "ATo", "A9o",
        "KQs", "KJs", "KTs", "K9s",
        "KQo", "KJo", "KTo",
        "QJs", "QTs", "Q9s",
        "JTs", "J9s",
        "T9s", "T8s",
        "98s", "97s", "87s", "76s", "65s",
    },
    Position.BTN: {
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Offsuit + suited — position + implied odds vs stations
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o",
        "KQs", "KJs", "KTs", "K9s", "K8s",
        "KQo", "KJo", "KTo", "K9o",
        "QJs", "QTs", "Q9s", "Q8s",
        "QJo", "QTo",
        "JTs", "J9s", "J8s",
        "JTo",
        "T9s", "T8s", "T7s",
        "T9o",
        "98s", "97s", "96s",
        "87s", "86s",
        "76s", "65s",
    },
    Position.SB: {
        # ALL pairs
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces
        "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
        # Offsuit + suited
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o",
        "KQs", "KJs", "KTs", "K9s", "K8s",
        "KQo", "KJo", "KTo", "K9o",
        "QJs", "QTs", "Q9s", "Q8s",
        "QJo", "QTo",
        "JTs", "J9s", "J8s",
        "JTo",
        "T9s", "T8s", "T7s",
        "T9o",
        "98s", "97s", "87s", "86s",
        "76s", "75s", "65s", "54s",
    },
    Position.BB: {
        # V3: ULTRA WIDE BB defense — defend ~85%+ vs stations
        # They overpay when we hit; implied odds are massive
        # ALL pairs (set-mining is hugely +EV)
        "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
        # ALL suited aces (nut flush potential)
        "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
        # ALL offsuit aces (A-high has showdown value vs stations)
        "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
        # ALL suited broadway + connectors + gappers
        "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s",
        "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s",
        "JTs", "J9s", "J8s", "J7s", "J6s",
        "T9s", "T8s", "T7s", "T6s",
        "98s", "97s", "96s", "87s", "86s", "76s", "65s", "54s", "43s",
        # Offsuit broadway + connectors + many gappers
        "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "K6o",
        "QJo", "QTo", "Q9o", "Q8o", "Q7o",
        "JTo", "J9o", "J8o", "J7o",
        "T9o", "T8o", "T7o",
        "98o", "97o", "96o", "87o", "86o", "76o", "75o", "65o",
        # Even more offsuit hands — V3: defend almost everything
        "J6o", "T6o", "T5o", "98o", "85o", "74o", "64o", "54o", "53o",
    },
}

# 3-betting ranges
# Against calling stations: value-heavy 3bets (they don't fold to 3bets),
# but we 3bet for value with strong hands since they call with worse.
# Sizing 4-5x to charge their wide calls.
THREEBET_RANGES: dict[Position, set[str]] = {
    Position.UTG: {
        "AA", "KK", "QQ", "JJ", "TT",
        "AKs", "AQs", "AKo",
    },
    Position.MP: {
        "AA", "KK", "QQ", "JJ", "TT", "99",
        "AKs", "AQs", "AJs",
        "AKo", "AQo",
    },
    Position.CO: {
        "AA", "KK", "QQ", "JJ", "TT", "99",
        "AKs", "AQs", "AJs", "ATs",
        "AKo", "AQo", "AJo",
        "KQs",
    },
    Position.BTN: {
        "AA", "KK", "QQ", "JJ", "TT", "99", "88",
        "AKs", "AQs", "AJs", "ATs", "A5s",
        "AKo", "AQo", "AJo", "ATo",
        "KQs", "KJs", "QJs",
        "JTs",
    },
    Position.SB: {
        "AA", "KK", "QQ", "JJ", "TT",
        "AKs", "AQs", "AJs",
        "AKo", "AQo",
        "KQs",
    },
    Position.BB: {
        "AA", "KK", "QQ", "JJ", "TT", "99",
        "AKs", "AQs", "AJs", "ATs",
        "AKo", "AQo", "AJo",
        "KQs", "KJs", "QJs",
    },
}

# 4-betting ranges (value-heavy, very tight)
FOURBET_RANGES: dict[Position, set[str]] = {
    Position.UTG: {"AA", "KK", "AKs", "AKo"},
    Position.MP: {"AA", "KK", "QQ", "AKs", "AKo"},
    Position.CO: {"AA", "KK", "QQ", "AKs", "AKo"},
    Position.BTN: {"AA", "KK", "QQ", "JJ", "AKs", "AKo"},
    Position.SB: {"AA", "KK", "QQ", "AKs", "AKo"},
    Position.BB: {"AA", "KK", "QQ", "JJ", "AKs", "AKo"},
}


# ---------------------------------------------------------------------------
# Sizing helpers
# ---------------------------------------------------------------------------

# Default open-raise sizes by position (in big blinds)
OPEN_RAISE_SIZES: dict[Position, float] = {
    Position.UTG: 2.5,
    Position.MP: 2.5,
    Position.CO: 2.5,
    Position.BTN: 2.5,
    Position.SB: 3.0,
    Position.BB: 3.0,
}

# Multiplier over previous bet for 3bet / 4bet
# T-WIDE: 3-bet sizing 4-5x vs stations (they don't fold, so charge more)
THREEBET_MULTIPLIER = 4.0  # 4x the raise (was 3x)
FOURBET_MULTIPLIER = 2.5   # 2.5x the 3bet


# ---------------------------------------------------------------------------
# Stack depth adjustments
# ---------------------------------------------------------------------------

def _stack_depth_category(big_blinds: float) -> str:
    if big_blinds < 20:
        return "short"
    elif big_blinds < 50:
        return "medium"
    else:
        return "deep"


def _adjust_range_for_stack(
    base_range: set[str],
    stack_category: str,
    hand: str,
) -> set[str]:
    """
    Adjust a range based on stack depth.
    - Short stack: tighten — drop speculative hands (suited connectors, small pairs, weak aces)
    - Deep stack: widen — add suited connectors, small pairs, suited aces
    """
    if stack_category == "short":
        # Remove hands with group >= 5 (speculative)
        return {h for h in base_range if sklansky_group(h) <= 4}
    elif stack_category == "deep":
        # Add some speculative hands from group 5-6
        extras = set()
        group = sklansky_group(hand)
        if group <= 6:
            extras.add(hand)
        return base_range | extras
    return base_range


# ---------------------------------------------------------------------------
# Main decision function
# ---------------------------------------------------------------------------

def preflop_decision(
    card1: str,
    card2: str,
    position: Position,
    pot_state: PotState,
    big_blinds: float = 100.0,
    raise_size_bb: Optional[float] = None,   # size of the raise we're facing (if any)
    num_limpers: int = 0,
    profile: Any = None,
    freezeout_mode: bool = False,
) -> PreflopDecision:
    """
    Make a preflop decision.

    Args:
        card1, card2: Card strings like 'Ah', 'Ks' or rank-only 'A', 'K'
        position: Our seat position
        pot_state: What's happened before us
        big_blinds: Our stack in big blinds
        raise_size_bb: Size of raise/3bet we're facing (in BBs), if applicable
        num_limpers: Number of limpers ahead (for UNOPENED/FACING_LIMPER)

    Returns:
        PreflopDecision with action, amount, confidence, reasoning
    """
    hi, lo, suited = parse_hand(card1, card2)
    hand = _hand_key(hi, lo, suited)
    group = sklansky_group(hand)
    stack_cat = _stack_depth_category(big_blinds)

    # --- Detect PVP mode from profile ---
    is_pvp = False
    if profile is not None:
        try:
            # Handle both StrategyProfile objects (attr) and raw dicts (key)
            prof_version = getattr(profile, 'version', None)
            if prof_version is None and isinstance(profile, dict):
                prof_version = profile.get('version', '')
            prof_version = prof_version or ''
            if isinstance(prof_version, str) and ('pvp' in prof_version.lower()):
                is_pvp = True
            else:
                # Also check for explicit pvp_mode flag
                pv_mode = getattr(profile, 'pvp_mode', None)
                if pv_mode is None and isinstance(profile, dict):
                    pv_mode = profile.get('pvp_mode', False)
                is_pvp = bool(pv_mode)
        except Exception as e:
            logger.debug("Silent error in _detect_pvp_mode: %s", e)

    # Select ranges based on mode
    if is_pvp:
        open_ranges = PVP_OPEN_RAISE_RANGES
        call_raise_ranges = PVP_CALL_RAISE_RANGES
    else:
        open_ranges = OPEN_RAISE_RANGES
        call_raise_ranges = CALL_RAISE_RANGES  # noqa: F821 — defined below

    # --- Unopened pot (or just limpers) ---
    if pot_state == PotState.UNOPENED or pot_state == PotState.FACING_LIMPER:
        # Unified Tournament/freezeout pressure rule: the strategy does not care
        # whether this context came from real Tournament or Playground proxy.
        # It only sees effective BB.  At short stacks, non-all-in raise/fold
        # lines are illegal unless the hand has a continuation plan; implement
        # the conservative side of that invariant here.
        #
        # This guard is gated on ``freezeout_mode`` because raise-fold bleed is
        # a tournament/freezeout survival problem.  In cash-like contexts (with
        # rebuys, chip-EV utility), standard open-raising is correct poker.
        no_open_fold_bb = float(_profile_get(profile, "preflop.short_stack_no_open_fold_bb", 25.0) or 25.0)
        premium_commit_group = int(_profile_get(profile, "preflop.short_stack_open_jam_max_group", 2) or 2)
        if is_pvp and freezeout_mode and big_blinds <= no_open_fold_bb:
            if group <= premium_commit_group:
                return PreflopDecision(
                    action=ActionType.ALL_IN,
                    amount=round(float(big_blinds), 1),
                    confidence=max(_confidence_from_group(group, position, "raise"), 0.86),
                    reasoning=(f"PVP short-stack commitment plan: open-jam {hand} "
                               f"(group {group}) from {position.value} at {big_blinds:.1f}BB"),
                )
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=max(_confidence_from_group(group, position, "fold"), 0.78),
                reasoning=(f"PVP short-stack commitment plan: fold {hand} "
                           f"(group {group}) from {position.value}; no raise/fold bleed at {big_blinds:.1f}BB"),
            )

        base_range = set(open_ranges[position])
        if stack_cat == "short":
            adjusted_range = {h for h in base_range if sklansky_group(h) <= 4}
        elif stack_cat == "deep" and position in (Position.CO, Position.BTN, Position.BB, Position.SB):
            # Deep stack: add speculative hands from late positions only
            if sklansky_group(hand) <= 6:
                adjusted_range = base_range | {hand}
            else:
                adjusted_range = base_range
        else:
            adjusted_range = base_range

        if hand in adjusted_range:
            # Use profile for open size when available, else hardcoded default
            if profile is not None:
                size = profile.preflop_open_size(position.value)
            else:
                size = OPEN_RAISE_SIZES[position]
            # T-WIDE: Iso-raises — use linear per-limper sizing.
            # Previous formula multiplied a growing per-limper add by the
            # number of limpers, causing quadratic blow-ups (e.g. BTN vs
            # 3 limpers -> 14.8BB). `iso_per_limper` is a per-limper add.
            iso_per_limper = profile.preflop_iso_raise_per_limper() if profile else 2.5
            size += num_limpers * iso_per_limper
            # Return size in BBs (decision_engine multiplies by bb later)
            confidence = _confidence_from_group(group, position, "raise")
            return PreflopDecision(
                action=ActionType.RAISE,
                amount=round(size, 1),
                confidence=confidence,
                reasoning=f"Open-raise {hand} (group {group}) from {position.value}",
            )
        else:
            # --- PVP MODE: Tight — fold hands not in range ---
            if is_pvp:
                if pot_state == PotState.UNOPENED and position == Position.BB:
                    return PreflopDecision(
                        action=ActionType.CHECK,
                        amount=None,
                        confidence=0.5,
                        reasoning=f"Check option with {hand} (group {group}) in BB [PVP]",
                    )
                # PVP: Fold everything not in our tight range
                return PreflopDecision(
                    action=ActionType.FOLD,
                    amount=None,
                    confidence=_confidence_from_group(group, position, "fold"),
                    reasoning=f"Fold {hand} (group {group}) from {position.value} — outside PVP range",
                )

            # --- EVAL MODE: Ultra loose vs calling stations (V11) ---
            # BB can check if unopened (free flop, always take it)
            if pot_state == PotState.UNOPENED and position == Position.BB:
                return PreflopDecision(
                    action=ActionType.CHECK,
                    amount=None,
                    confidence=0.5,
                    reasoning=f"Check option with {hand} (group {group}) in BB",
                )
            # V11: Almost NEVER fold preflop vs stations (only 5% max fold rate)
            # Top agents have 95%+ VPIP. Implied odds are massive — any two can hit.
            # Only fold pure offsuit trash from UTG facing a raise (and even then, rarely)
            is_garbage = (group == 9 and not suited and position in (Position.UTG, Position.MP)
                          and hi not in ('A', 'K') and lo not in ('A', 'K'))
            if is_garbage and pot_state == PotState.UNOPENED:
                # V11: Was 30% limp, now 85% limp — only fold 15% of absolute worst hands
                import hashlib
                seed_val = int(hashlib.md5(f"{hand}{position}".encode()).hexdigest()[:8], 16)
                if seed_val % 100 < 85:  # 85% of garbage hands get limped (was 30%)
                    return PreflopDecision(
                        action=ActionType.CALL,
                        amount=None,
                        confidence=0.25,
                        reasoning=f"Limp {hand} (group {group}) from {position.value} — V11 ultra-loose",
                    )
                return PreflopDecision(
                    action=ActionType.FOLD,
                    amount=None,
                    confidence=_confidence_from_group(group, position, "fold"),
                    reasoning=f"Fold {hand} (group {group}) from {position.value} — pure garbage",
                )
            # All other hands: LIMP (call the blind to see a flop)
            return PreflopDecision(
                action=ActionType.CALL,
                amount=None,
                confidence=0.35,
                reasoning=f"Limp/call {hand} (group {group}) from {position.value} — V4 ultra-loose vs station",
            )

    # --- Facing a raise ---
    elif pot_state == PotState.FACING_RAISE:
        # Decide: 3bet, call, or fold
        threebet_range = set(THREEBET_RANGES[position])
        call_range = set(call_raise_ranges[position])

        # Stack adjustments
        if stack_cat == "short":
            threebet_range = {h for h in threebet_range if sklansky_group(h) <= 3}
            call_range = {h for h in call_range if sklansky_group(h) <= 3}
        elif (not is_pvp) and stack_cat == "deep" and position in (Position.CO, Position.BTN, Position.BB):
            # Deep stack: only widen from late positions
            if sklansky_group(hand) <= 6:
                call_range = call_range | {hand}

        # V23/V31: Preflop raise-war / stack-off guard.
        # Normal 3-bet ranges are not valid once the prior raise is absurdly
        # large. S3 busted with AKo facing 1086BB; S4 lost 6.5k with 99 facing
        # 3240BB. Initially AA/KK were exempt forever; S6 proved KK can still
        # be a bankroll-destroying call/jam facing 500BB.  Cap even premiums by
        # an absolute facing size so the guard is general, not hand-history based.
        facing_amt = raise_size_bb or 3.0
        premium_ceiling = float(_profile_get(profile, "preflop.absolute_max_facing_bb_for_premium", 30.0) or 30.0)
        premium_allowed = hand in {"AA", "KK"} and facing_amt < premium_ceiling
        if is_pvp and facing_amt >= premium_ceiling and hand in {"AA", "KK"}:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.88,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — PVP premium ceiling raise-war guard"),
            )
        if is_pvp and facing_amt >= 15.0 and not premium_allowed:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.86,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — PVP raise-war guard"),
            )
        # Tournament S9 (Jul 25): 99 (group 3) 3-bet escalation bled 411 chips
        # across two tables — kept re-raising 9–15BB wars instead of folding.
        # Group ≤4 (premiums/speculative pairs) must also fold at ≥8BB facing.
        if is_pvp and facing_amt >= 8.0 and group <= 4 and not premium_allowed:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.84,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — PVP pair/speculative raise-war guard"),
            )
        if is_pvp and facing_amt >= 10.0 and group >= 5:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.82,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — dominated/speculative PVP guard"),
            )
        if facing_amt >= 100.0 and not premium_allowed:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.85,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — raise-war guard"),
            )
        if facing_amt >= 50.0 and group >= 3:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.80,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_amt:.1f}BB raise — raise-war guard"),
            )

        if hand in threebet_range:
            facing = facing_amt
            # T-WIDE: 3-bet sizing from profile (4-5x vs stations, they don't fold)
            threebet_mult = profile.preflop_threebet_multiplier(vs_station=True) if profile else THREEBET_MULTIPLIER
            size = round(facing * threebet_mult, 1)
            return PreflopDecision(
                action=ActionType.RAISE,
                amount=size,
                confidence=_confidence_from_group(group, position, "3bet"),
                reasoning=f"3-bet {hand} (group {group}) from {position.value} facing {facing}BB raise",
            )
        if hand in call_range:
            return PreflopDecision(
                action=ActionType.CALL,
                amount=None,
                confidence=_confidence_from_group(group, position, "call"),
                reasoning=f"Call {hand} (group {group}) from {position.value} facing raise",
            )
        # V4: ULTRA WIDE calling vs stations
        # Vs calling stations we call MUCH wider than normal — they pay off when we hit
        # Only fold if: huge raise size AND pure trash hand
        facing_amt = raise_size_bb or 3.0
        is_pure_trash = (group >= 8 and not suited
                         and hi not in ('A', 'K') and lo not in ('A', 'K'))
        # Fold only when facing a big raise with trash from bad position
        should_fold = (facing_amt >= 10 and is_pure_trash
                       and position in (Position.UTG, Position.MP))
        if should_fold:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=_confidence_from_group(group, position, "fold"),
                reasoning=f"Fold {hand} (group {group}) from {position.value} facing {facing_amt}BB — too much with trash",
            )
        # Everything else: CALL (vs stations we call wide for implied odds)
        # But in PVP mode: fold hands not in our tight call range
        if is_pvp:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=_confidence_from_group(group, position, "fold"),
                reasoning=f"Fold {hand} (group {group}) from {position.value} facing raise — outside PVP call range",
            )
        return PreflopDecision(
            action=ActionType.CALL,
            amount=None,
            confidence=0.35,
            reasoning=f"Call {hand} (group {group}) from {position.value} facing {facing_amt}BB — V4 wide call vs station",
        )

    # --- Facing a 3bet ---
    elif pot_state == PotState.FACING_3BET:
        fourbet_range = FOURBET_RANGES[position]
        call_range = set(call_raise_ranges[position])
        facing_3bet_amt = raise_size_bb or 9.0

        # V23/V31: Same raise-war guard for 3bet/4bet branches. The engine classifies
        # repeated same-street raise wars as FACING_3BET, so the FACING_RAISE
        # guard alone does not protect us.
        premium_ceiling = float(_profile_get(profile, "preflop.absolute_max_facing_bb_for_premium", 30.0) or 30.0)
        premium_allowed = hand in {"AA", "KK"} and facing_3bet_amt < premium_ceiling
        if is_pvp and facing_3bet_amt >= premium_ceiling and hand in {"AA", "KK"}:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.88,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_3bet_amt:.1f}BB 3bet — PVP premium ceiling raise-war guard"),
            )
        if facing_3bet_amt >= 100.0 and not premium_allowed:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.85,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_3bet_amt:.1f}BB 3bet — raise-war guard"),
            )
        if facing_3bet_amt >= 50.0 and group >= 3:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.80,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_3bet_amt:.1f}BB 3bet — raise-war guard"),
            )

        # Stack: short → only 4bet premium, tighten calls; deep → can call wider
        if stack_cat == "short":
            fourbet_range = {h for h in fourbet_range if sklansky_group(h) <= 2}
            call_range = {h for h in call_range if sklansky_group(h) <= 2}
        elif (not is_pvp) and stack_cat == "deep":
            call_range = call_range | {h for h in {hand} if sklansky_group(hand) <= 5}

        if is_pvp and facing_3bet_amt >= 15.0 and not premium_allowed:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.86,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_3bet_amt:.1f}BB 3bet — PVP raise-war guard"),
            )
        if is_pvp and facing_3bet_amt >= 10.0 and group >= 5:
            return PreflopDecision(
                action=ActionType.FOLD,
                amount=None,
                confidence=0.82,
                reasoning=(f"Fold {hand} (group {group}) from {position.value} "
                           f"facing {facing_3bet_amt:.1f}BB 3bet — dominated/speculative PVP guard"),
            )

        if hand in fourbet_range:
            facing = raise_size_bb or 9.0
            fourbet_mult = profile.preflop_fourbet_multiplier() if profile else FOURBET_MULTIPLIER
            size = round(facing * fourbet_mult, 1)
            return PreflopDecision(
                action=ActionType.RAISE,
                amount=size,
                confidence=_confidence_from_group(group, position, "4bet"),
                reasoning=f"4-bet {hand} (group {group}) from {position.value} facing {facing}BB 3bet",
            )
        if hand in call_range:
            return PreflopDecision(
                action=ActionType.CALL,
                amount=None,
                confidence=_confidence_from_group(group, position, "call_3bet"),
                reasoning=f"Call {hand} (group {group}) from {position.value} facing 3bet",
            )
        # V4: Wide call vs stations even when facing 3bets
        # Stations don't 3bet light, so their range is strong — but we still call
        # with any pair (set mine), suited hand (flush draw), or broadway
        has_set_value = (hi == lo)  # any pair
        has_draw_value = suited or (hi == 'A') or group <= 6
        if has_set_value or has_draw_value:
            return PreflopDecision(
                action=ActionType.CALL,
                amount=None,
                confidence=0.30,
                reasoning=f"Call {hand} (group {group}) from {position.value} facing 3bet — V4 implied odds vs station",
            )
        return PreflopDecision(
            action=ActionType.FOLD,
            amount=None,
            confidence=_confidence_from_group(group, position, "fold"),
            reasoning=f"Fold {hand} (group {group}) from {position.value} facing 3bet — too weak",
        )

    # Shouldn't reach here
    return PreflopDecision(
        action=ActionType.FOLD,
        amount=None,
        confidence=0.0,
        reasoning="Unknown pot state",
    )


# ---------------------------------------------------------------------------
# Confidence estimation
# ---------------------------------------------------------------------------

def _confidence_from_group(group: int, position: Position, action_type: str) -> float:
    """
    Rough confidence based on hand strength and action type.
    Premium hands → high confidence; marginal → lower.
    """
    base = {
        "raise": 0.85,
        "3bet": 0.80,
        "4bet": 0.90,
        "call": 0.55,
        "call_3bet": 0.50,
        "fold": 0.75,
        "check": 0.50,
    }.get(action_type, 0.5)

    # Adjust by group: group 1 adds confidence, group 8+ subtracts
    group_adj = (5 - group) * 0.03  # group 1 → +0.12, group 5 → 0, group 9 → -0.12

    # Position adjustment: later position = slightly less confident marginal hands
    pos_idx = list(Position).index(position)
    pos_adj = (3 - pos_idx) * 0.01  # early pos → slightly more confident (we're tighter)

    return round(max(0.1, min(1.0, base + group_adj + pos_adj)), 2)


# ---------------------------------------------------------------------------
# Utility: list hands in a range for a position
# ---------------------------------------------------------------------------

def get_range(position: Position, pot_state: PotState) -> set[str]:
    """Return the set of hands for a given position and pot state."""
    if pot_state in (PotState.UNOPENED, PotState.FACING_LIMPER):
        return OPEN_RAISE_RANGES[position]
    elif pot_state == PotState.FACING_RAISE:
        return THREEBET_RANGES[position] | CALL_RAISE_RANGES[position]
    elif pot_state == PotState.FACING_3BET:
        return FOURBET_RANGES[position] | CALL_RAISE_RANGES[position]
    return set()


# ---------------------------------------------------------------------------
# Convenience: decide from hand notation directly
# ---------------------------------------------------------------------------

def decide(
    hand_notation: str,
    position: Position,
    pot_state: PotState,
    big_blinds: float = 100.0,
    raise_size_bb: Optional[float] = None,
    num_limpers: int = 0,
    profile: Any = None,
    freezeout_mode: bool = False,
) -> PreflopDecision:
    """
    Make a preflop decision using canonical hand notation like 'AKs', '72o', 'JJ'.

    Splits into rank1, rank2, suited and delegates to preflop_decision().
    """
    hn = hand_notation.upper()
    if len(hn) == 2:
        # Pocket pair like 'JJ'
        return preflop_decision(hn[0], hn[1], position, pot_state,
                                big_blinds, raise_size_bb, num_limpers,
                                profile=profile, freezeout_mode=freezeout_mode)
    elif len(hn) == 3:
        r1, r2, s = hn[0], hn[1], hn[2]
        suited = (s == "S")
        # Pass suited info by constructing suited card strings
        card1 = r1 + "s" if suited else r1 + "h"
        card2 = r2 + "s" if suited else r2 + "d"
        return preflop_decision(card1, card2, position, pot_state,
                                big_blinds, raise_size_bb, num_limpers,
                                profile=profile, freezeout_mode=freezeout_mode)
    else:
        raise ValueError(f"Invalid hand notation: {hand_notation}")
