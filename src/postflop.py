"""
Postflop decision engine — the core postflop decision pipeline.

Takes a table_state dict and returns a structured Decision through
a modular pipeline of analysis stages:

  1. Calculate pot odds (need X% equity to call)
  2. Estimate current hand equity (via hand_eval module — deadline-aware MC)
  3. Classify board texture (dry/wet, paired, monotone, connected)
  4. Compute SPR (Stack-to-Pot Ratio) for commitment decisions
  5. Determine relative hand strength (nuts, strong, medium, weak, air)
  6. Select base action type (fold/check/call/bet/raise/all-in)
  7. Choose bet size (delegated to bet_sizing module)

Heuristics implemented:
  - C-bet ~60% on dry boards as preflop raiser
  - Check-back medium hands on wet boards
  - Fold to significant aggression on scary cards with medium strength
  - Value bet top-pair+ on river when checked to
  - Bluff 7-15% of the time balanced across streets
  - Don't bluff into multiple opponents on wet boards
  - Raise for value with top-two-pair+, raise as semi-bluff with strong draws

Supports both in-position and out-of-position play.
Handles multi-way pots tighter than heads-up.

Deadline awareness:
  - Pipeline checks remaining time between stages; short-circuits to a
    quick heuristic decision when time is running out.
  - MC equity respects deadline_ms — stops simulations early when budget
    is exhausted, returning the best estimate so far.
  - Under multi-table pressure (num_pending_tables > 1), simulation count
    and deadline budgets are scaled down to avoid auto-folds.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict
from src.hand_eval import HandEvaluator, HandTier, RankCategory
from src.pot_odds import (
    calculate_pot_odds,
    equity_needed,
    calculate_spr,
    spr_commitment_threshold,
    Commitment,
    implied_odds_adjustment,
)
from src.bet_sizing import choose_size
from src.decision_engine import Decision
from src.board_texture import board_from_strings, BoardTexture, Wetness
from src.player_count import resolve_num_players

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deadline-aware pipeline constants
# ---------------------------------------------------------------------------

# Minimum seconds remaining to continue the full pipeline.
# If less than this remains, we skip expensive stages and use a fast heuristic.
FAST_FALLBACK_SECONDS = 2.0

# How many milliseconds of the remaining budget to allocate to MC equity.
# The rest is reserved for downstream stages (action selection, sizing).
MC_EQUITY_BUDGET_FRACTION = 0.70  # 70% of remaining time for MC sims

# Default simulation counts (scaled down under multi-table pressure)
SIMS_DEFAULT = 300           # single table, plenty of time
SIMS_MULTI_TABLE = 150       # 2+ pending tables
SIMS_RUSH = 50               # <5s remaining, still doing full equity
SIMS_MINIMUM = 30            # absolute floor — anything less is noise


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RelativeStrength(Enum):
    """Relative hand strength classification — ordered from weakest to strongest."""
    AIR = 1
    WEAK = 2
    MEDIUM = 3
    STRONG = 4
    NUTS = 5


class Position(Enum):
    """Simplified positional classification for postflop."""
    IP = "ip"    # In position (BTN, CO vs earlier)
    OOP = "oop"  # Out of position (UTG, MP, SB, BB vs later)


# ---------------------------------------------------------------------------
# PVP MODE DETECTION (mirrors preflop.py logic)
# ---------------------------------------------------------------------------

def _is_pvp_mode(profile) -> bool:
    """Detect if we're running in PVP mode based on profile."""
    if profile is None:
        return False
    try:
        prof_version = getattr(profile, 'version', '') or ''
        if isinstance(prof_version, str) and ('pvp' in prof_version.lower()):
            return True
        return bool(getattr(profile, 'pvp_mode', False))
    except Exception:
        return False


def _pvp_invested_ratio(table_state: Dict[str, Any]) -> float:
    """Calculate how much of our stack we've invested in this pot.
    
    Returns ratio 0-1 of stack committed.
    """
    my_stack = float(table_state.get("my_stack", table_state.get("stack", 1000)))
    pot = float(table_state.get("pot", 0))
    to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)))
    
    spr = (my_stack + to_call) / pot if pot > 0 else 999.0
    if spr <= 1.0:
        return 0.90
    elif spr <= 2.0:
        return 0.70
    elif spr <= 4.0:
        return 0.40
    else:
        return 0.15


def _pvp_should_not_fold(
    ctx, equity: float, eq_needed: float,
    strength, street: str, to_call: float, pot: float
) -> bool:
    """PVP pot commitment rule: don't fold when heavily invested.
    
    Returns True if we should NOT fold (i.e., call or raise instead).
    """
    invested = _pvp_invested_ratio(ctx._table_state)
    
    if invested >= 0.85:
        if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG):
            return True
        if strength == RelativeStrength.MEDIUM and equity >= 0.20:
            return True
        if strength == RelativeStrength.WEAK and street != "river" and equity >= 0.15:
            # V31: do not let sunk-cost logic force weak/no-robust-draw hands to
            # keep adding chips. This path caused build-then-abandon losses.
            if _has_robust_draw(ctx.draws):
                return True
            return False
    
    if invested >= 0.60:
        if street == "river":
            if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG, RelativeStrength.MEDIUM):
                return True
            if strength == RelativeStrength.WEAK and equity >= 0.25:
                return True
        else:
            if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG, RelativeStrength.MEDIUM):
                return True
            has_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
            if has_draw or ctx.draws.get("combo_draw", False):
                return True
    
    if invested >= 0.50 and to_call <= pot * 0.33 and equity >= eq_needed * 0.7:
        return True
    
    return False


# ---------------------------------------------------------------------------
# Action helpers — handle API "bet" vs internal "raise" consistently
# ---------------------------------------------------------------------------

def _can_bet(allowed_actions: list) -> bool:
    """Check if betting/raising is allowed.

    The API uses 'bet' when no prior bet exists and 'raise' when facing a bet.
    Internally we use 'raise' for both. This helper checks either form so
    postflop action selection doesn't miss value-bet opportunities when
    the API provides 'bet' instead of 'raise'.

    CRITICAL FIX (V14): Without this, 750+ strong/nut hands per benchmark
    were checking back because postflop only checked for 'raise' in
    allowed_actions, but the API sends 'bet' when checked to.
    """
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)
    return "raise" in allowed_lower or "bet" in allowed_lower


def _can_shove(allowed_actions: list) -> bool:
    """Check if all-in/shoving is allowed."""
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)
    return "all_in" in allowed_lower or "all-in" in allowed_lower


def _profile_get(profile, path: str, default=None):
    """Read a dotted StrategyProfile/dict path without coupling tests to implementation."""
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


def _has_robust_draw(draws: Dict[str, Any]) -> bool:
    """True for draws that can realize equity beyond raw overcards/backdoors.

    This is intentionally a strategy concept, not an incident-specific guard:
    robust draws can continue through implied-odds paths, while naked AIR/WEAK
    hands need an equity-realization cushion before calling.
    """
    return bool(
        draws.get("flush_draw", False)
        or draws.get("straight_draw", False)
        or draws.get("oesd", False)
        or draws.get("open_ended", False)
        or draws.get("combo_draw", False)
    )


_RANK_VALUE = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}


def _card_rank_value(card: Any) -> int:
    if not isinstance(card, str) or not card:
        return 0
    rank = card[0].upper()
    if rank == "1" and card.startswith("10"):
        rank = "T"
    return _RANK_VALUE.get(rank, 0)


def _is_dominated_no_draw_turn_hand(ctx: PipelineContext) -> bool:
    """Observable-state guard for dominated made hands on the turn.

    This catches top-pair weak-kicker / underpair spots where raw equity can look
    acceptable but the hand under-realizes badly once villain continues pressure.
    Robust draws are intentionally excluded by the caller.
    """
    if ctx.relative_strength != RelativeStrength.WEAK:
        return False
    if ctx.rank_category != RankCategory.PAIR:
        return False
    table_state = ctx._table_state or {}
    hole = table_state.get("hole_cards") or table_state.get("holeCards") or []
    board = table_state.get("board") or []
    if len(hole) < 2 or len(board) < 4:
        return False

    hole_ranks = [_card_rank_value(c) for c in hole]
    board_ranks = [_card_rank_value(c) for c in board]
    if not all(hole_ranks) or not all(board_ranks):
        return False

    board_high = max(board_ranks)
    board_counts = {r: board_ranks.count(r) for r in set(board_ranks)}
    board_paired = any(count >= 2 for count in board_counts.values())

    # Top pair with a non-premium kicker: QJ on Q-high, AT on A-high, etc.
    # K+ kickers are usually strong enough to keep normal realization logic.
    if board_high in hole_ranks:
        kicker = min(hole_ranks) if max(hole_ranks) == board_high else max(hole_ranks)
        strong_kicker_min = int(_profile_get(ctx._profile, "postflop.realization.top_pair_strong_kicker_min_rank", 13) or 13)
        return kicker < strong_kicker_min

    # Pocket underpair to one or more board overcards.
    if hole_ranks[0] == hole_ranks[1] and hole_ranks[0] < board_high:
        return True

    # Bottom/low pair on paired boards is a bluff-catcher, not a hand to keep
    # improving with no draw against meaningful turn pressure.
    if board_paired and max(hole_ranks) < board_high:
        return True

    return False


def _dominated_turn_call_cap(ctx: PipelineContext, pot: float, to_call: float, my_stack: float) -> float:
    profile = ctx._profile
    cap = float(_profile_get(profile, "postflop.realization.dominated_nodraw_turn_cap", 0.30) or 0.30)
    cap = max(0.05, min(cap, 0.50))
    table_state = ctx._table_state or {}
    hero_inflated = bool(
        table_state.get("hero_was_flop_aggressor")
        or table_state.get("hero_raised_flop")
        or table_state.get("flop_check_raise")
        or table_state.get("check_raised_flop")
    )
    if hero_inflated:
        factor = float(_profile_get(profile, "postflop.realization.dominated_nodraw_inflated_pot_factor", 0.75) or 0.75)
        cap *= max(0.25, min(factor, 1.0))

    spr_commit = float(_profile_get(profile, "postflop.realization.dominated_nodraw_spr_commit_threshold", 1.5) or 1.5)
    pot_after_call = pot + (2 * to_call)
    stack_after_call = max(0.0, my_stack - to_call)
    spr_after_call = stack_after_call / pot_after_call if pot_after_call > 0 else 999.0
    if spr_after_call <= spr_commit:
        cap = min(cap, 0.20)
    return cap


def _equity_realization_cushion(ctx: PipelineContext, street: str, pot: float, to_call: float, num_players: int) -> float:
    """Additional equity needed above raw pot odds for under-realizing calls.

    General PVP policy:
    - AIR/WEAK no-draw flop/turn calls under-realize raw equity.
    - Robust draws are exempt because their equity realizes better and can win
      large future pots.
    - Multiway weak-hand floats can add extra protection via profile config.

    Returns an additive equity cushion (e.g. 0.08 means raw_odds + 8pp).
    """
    if street not in ("flop", "turn") or to_call <= 0 or pot <= 0:
        return 0.0
    if _has_robust_draw(ctx.draws):
        return 0.0

    bet_frac = to_call / pot
    profile = ctx._profile
    strength = ctx.relative_strength
    if strength == RelativeStrength.AIR and street == "flop" and bet_frac >= 0.25:
        return float(_profile_get(profile, "postflop.realization.air_no_draw_flop_cushion", 0.08) or 0.0)
    if strength == RelativeStrength.WEAK and (bet_frac >= 0.35 or num_players >= 3):
        base = float(_profile_get(profile, "postflop.realization.weak_no_draw_cushion", 0.12) or 0.0)
        if num_players >= 3:
            raw_extra = _profile_get(profile, "postflop.realization.multiway_weak_extra_cushion", 0.08)
            try:
                extra = float(raw_extra) if isinstance(raw_extra, (int, float, str)) else 0.08
            except (TypeError, ValueError):
                extra = 0.08
            base += extra
        return base
    return 0.0


def _hero_invested_this_hand(ctx: PipelineContext, my_stack: float) -> float:
    """Best-effort explicit chips already put in by hero this hand.

    Prefer live/adaptor fields over the legacy SPR approximation used by
    _pvp_should_not_fold. This guard is for risk containment before adding new
    chips, so an absent field means "no explicit containment signal".
    """
    table_state = ctx._table_state or {}
    for key in (
        "hero_invested_this_hand",
        "heroInvestedThisHand",
        "invested_this_hand",
        "our_total_invested",
        "our_current_bet",
    ):
        if key in table_state:
            try:
                return max(0.0, float(table_state.get(key) or 0.0))
            except (TypeError, ValueError):
                return 0.0
    ratio = table_state.get("invested_ratio")
    if ratio is not None:
        try:
            return max(0.0, float(ratio)) * max(float(my_stack), 1.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _should_contain_non_nutted_investment(
    ctx: PipelineContext,
    my_stack: float,
    to_call: float = 0.0,
    proposed_raise: float = 0.0,
    cap_ratio: float = 0.18,
) -> bool:
    """True when another aggressive/calling chip should be avoided.

    Preserves NUTS/STRONG value and robust draws; contains medium/weak/air
    hands that have already built a pot and can still be forced to abandon.
    """
    if ctx.relative_strength in (RelativeStrength.NUTS, RelativeStrength.STRONG):
        return False
    if _has_robust_draw(ctx.draws):
        return False
    invested = _hero_invested_this_hand(ctx, my_stack)
    if invested <= 0:
        return False
    return (
        invested + max(float(to_call), 0.0) + max(float(proposed_raise), 0.0)
    ) / max(float(my_stack), 1.0) >= cap_ratio


def _thin_value_allowed(ctx: PipelineContext, street: str, num_players: int, is_dry: bool) -> bool:
    """Whether marginal showdown hands may reopen action for thin value.

    General PVP policy: WEAK hands on paired rivers are bluff-catchers, not thin
    value bets. They should realize showdown cheaply instead of inviting raises
    from trips/boats or better pairs/kickers.
    """
    if street != "river" or not is_dry or num_players > 2:
        return False
    if ctx.relative_strength != RelativeStrength.WEAK:
        return False
    is_paired = bool(ctx.board_texture and ctx.board_texture.paired)
    if is_paired and bool(_profile_get(ctx._profile, "postflop.thin_value.disable_weak_on_paired_river", True)):
        return False
    showdown_min_ehs = float(_profile_get(ctx._profile, "postflop.showdown_value_min_ehs", 0.40) or 0.40)
    return ctx.hand_equity >= showdown_min_ehs


def _bluff_policy_gate_triggered(
    ctx: PipelineContext,
    gate_name: str,
    pot: float,
    to_call: float,
    street: str,
    *,
    my_stack: float = 0.0,
    equity: float = 0.0,
    raw_eq_needed: float = 0.0,
    proposed_raise: float = 0.0,
) -> bool:
    """Risk-bounded extra bluff opportunity gate.

    Competition-agnostic on purpose: Playground is where we test the same
    tournament profile, not a separate risk overlay. This only adds tiny-frequency
    bluff attempts when the spot itself is low-risk (SPR/facing-bet caps).
    """
    profile = ctx._profile
    if _profile_get(profile, "optimizer.bluff_policy.enabled", True) is False:
        return False

    gate = float(_profile_get(profile, f"optimizer.bluff_policy.opportunity_gates.{gate_name}", 0.0) or 0.0)
    if gate <= 0:
        return False

    spr_min = float(_profile_get(profile, "optimizer.bluff_policy.risk_caps.no_bluff_if_spr_lt", 3.0) or 0.0)
    if ctx.spr < spr_min:
        return False

    max_bet_frac = float(_profile_get(
        profile,
        "optimizer.bluff_policy.risk_caps.no_bluff_if_facing_bet_frac_gt",
        0.60,
    ) or 1.0)
    bet_frac = to_call / pot if pot > 0 and to_call > 0 else 0.0
    if bet_frac > max_bet_frac:
        return False

    if raw_eq_needed > 0 and equity < raw_eq_needed:
        return False

    if my_stack > 0 and _should_contain_non_nutted_investment(ctx, my_stack, to_call, proposed_raise):
        return False

    table_state = ctx._table_state or {}
    initial = float(table_state.get("initial_chips", table_state.get("initialChips", 0)) or 0)
    total = float(table_state.get("total_chips", table_state.get("totalChips", 0)) or 0)
    no_bluff_stack_multiple = float(_profile_get(
        profile,
        "optimizer.bluff_policy.risk_caps.no_bluff_if_stack_multiple_ge",
        0.0,
    ) or 0.0)
    if initial > 0 and total > 0 and no_bluff_stack_multiple > 0:
        if (total / initial) >= no_bluff_stack_multiple:
            return False

    max_stack_risk = float(_profile_get(
        profile,
        "optimizer.bluff_policy.risk_caps.max_stack_at_risk_per_bluff",
        0.0,
    ) or 0.0)
    if my_stack > 0 and max_stack_risk > 0:
        invested = _hero_invested_this_hand(ctx, my_stack)
        if (invested + max(to_call, 0.0) + max(proposed_raise, 0.0)) / max(my_stack, 1.0) >= max_stack_risk:
            return False

    no_river_pure = bool(_profile_get(profile, "optimizer.bluff_policy.risk_caps.no_river_pure_bluff", True))
    if no_river_pure and street == "river":
        return False

    return random.random() < min(max(gate, 0.0), 0.30)


# ---------------------------------------------------------------------------
# Pipeline context — accumulates analysis results
# ---------------------------------------------------------------------------

@dataclass
class PipelineContext:
    """Accumulated analysis from each pipeline stage."""
    # Stage 1: pot odds
    pot_odds_ratio: float = 0.0
    equity_needed: float = 0.0
    adjusted_equity_needed: float = 0.0

    # Stage 2: hand equity
    hand_score: float = 0.0
    hand_equity: float = 0.0
    hand_tier: HandTier = HandTier.TRASH
    rank_category: RankCategory = RankCategory.HIGH_CARD
    draws: Dict[str, Any] = field(default_factory=dict)
    equity_sims_used: int = 0   # how many MC sims actually ran

    # Stage 3: board texture
    board_texture: Optional[BoardTexture] = None

    # Stage 4: SPR
    spr: float = 999.0
    commitment: Commitment = Commitment.NOT_COMMITTED

    # Stage 5: relative strength
    relative_strength: RelativeStrength = RelativeStrength.AIR

    # Computed flags
    is_preflop_raiser: bool = False
    facing_aggression: bool = False
    is_checked_to: bool = False
    bluff_triggered: bool = False

    # T-OVERBET strategy flags
    should_check_raise: bool = False   # OOP with EHS > 0.70 facing bet
    should_overbet: bool = False       # River overbet 125-200% pot
    should_showdown_value: bool = False # A-high thin value on dry river
    range_advantage: bool = False      # PFR on dry board has range advantage
    multi_street_plan: str = ""        # c-bet→check→call, etc.

    # S1: Selective scare-card bluff flag
    scare_card_bluff: bool = False     # Bluff AIR/WEAK on scare-card river

    # S2: Multi-street check-raise trap
    trap_active: bool = False          # Called flop with strong hand OOP, trap on turn

    # T3: Opponent type for variance scaling
    _opponent_type: Any = None         # OpponentType enum or string from tracker

    # V19: Opponent range estimate for logging/debugging
    _opponent_range_pct: float = 100.0  # 100 = random (no narrowing)
    _opponent_range_src: str = ""       # Human-readable range source

    # Strategy profile for parameterized thresholds
    _profile: Any = None

    # Reference to table_state for cross-street detection (S2 trap, etc.)
    _table_state: Any = None

    # Deadline tracking (set by decide_postflop, checked between stages)
    _deadline_ts: float = 0.0   # monotonic timestamp of the absolute deadline
    _pipeline_start: float = 0.0  # monotonic timestamp when pipeline began


# ---------------------------------------------------------------------------
# The main postflop decision function
# ---------------------------------------------------------------------------

# Singleton evaluator — reuse across calls
_evaluator = HandEvaluator()


def _seconds_remaining(ctx: PipelineContext) -> float:
    """Return seconds remaining until deadline using monotonic clock."""
    if ctx._deadline_ts <= 0:
        return float("inf")
    return max(0.0, ctx._deadline_ts - time.monotonic())


def _compute_sims_and_deadline_ms(
    deadline_ms: Optional[int],
    num_pending_tables: int,
) -> Tuple[int, int]:
    """Choose simulation count and MC deadline_ms based on pressure.

    Returns (num_simulations, mc_deadline_ms).
    """
    # Determine base simulation count based on multi-table pressure
    if num_pending_tables >= 3:
        base_sims = SIMS_MINIMUM
    elif num_pending_tables >= 2:
        base_sims = SIMS_MULTI_TABLE
    else:
        base_sims = SIMS_DEFAULT

    # If deadline is unknown, use base_sims with no time limit
    if deadline_ms is None or deadline_ms <= 0:
        return base_sims, 0

    # Under extreme time pressure, reduce sims further
    if deadline_ms < 2000:   # < 2s total
        base_sims = min(base_sims, SIMS_RUSH)
    elif deadline_ms < 5000:  # < 5s total
        base_sims = min(base_sims, SIMS_MULTI_TABLE)

    # Allocate a fraction of the remaining budget to MC equity
    mc_budget_ms = max(50, int(deadline_ms * MC_EQUITY_BUDGET_FRACTION))

    return max(SIMS_MINIMUM, base_sims), mc_budget_ms


def decide_postflop(
    table_state: Dict[str, Any],
    deadline_ms: Optional[int] = None,
    num_pending_tables: int = 1,
    profile: Any = None,
) -> Decision:
    """Make a postflop decision given the current table state.

    Args:
        table_state: Dict with keys (see docstring below for full list).
        deadline_ms: Optional time budget in milliseconds for the entire
            decision.  The MC equity estimator and pipeline stages respect
            this; under pressure, stages are skipped or use fast heuristics.
            If None, runs without time pressure.
        num_pending_tables: Number of tables awaiting action (including this
            one).  When > 1, simulation counts are scaled down so the bot
            doesn't auto-fold on other tables while thinking here.

    The table_state dict should contain:
        - hole_cards: list of 2 card strings e.g. ['Ah', 'Ks']
        - board: list of 3-5 community card strings e.g. ['Ts', '7d', '2c']
        - pot: current pot size (float or int)
        - current_bet: the current bet to call (0 if checked to us)
        - my_stack: our remaining stack
        - position: str ('UTG','MP','CO','BTN','SB','BB')
        - num_players: number of active players in the hand
        - street: str ('flop','turn','river')
        - allowed_actions: list of allowed action strings
          e.g. ['fold','check','call','raise','all_in']
        - is_preflop_raiser: bool (were we the preflop raiser?)
        - bb: big blind size (default 10)
        - min_raise: minimum legal raise amount
        - max_raise: maximum legal raise amount (stack cap)
        - opponents_aggressive: bool (has opponent shown aggression?)

    Returns:
        Decision with action, amount, confidence, reasoning
    """
    ctx = PipelineContext()
    ctx._pipeline_start = time.monotonic()
    # Resolve profile: explicit param > table_state injection > default
    from src.strategy_profile import StrategyProfile
    if profile is None:
        profile = table_state.get("_strategy_profile")
    if profile is None:
        profile = StrategyProfile()
    ctx._profile = profile
    ctx._table_state = table_state

    # T3: Extract opponent type from table_state (set by decision_engine)
    ctx._opponent_type = table_state.get("_opponent_type", None)

    # Set absolute deadline as a monotonic timestamp for easy checking
    if deadline_ms is not None and deadline_ms > 0:
        ctx._deadline_ts = time.monotonic() + deadline_ms / 1000.0
    else:
        ctx._deadline_ts = 0.0  # no deadline

    # --- Fast fallback: if we're already out of time, decide immediately ---
    if _seconds_remaining(ctx) < FAST_FALLBACK_SECONDS:
        logger.warning("Postflop: only %.1fs remaining, fast fallback",
                       _seconds_remaining(ctx))
        return _quick_fallback(table_state)

    # Extract table state with defaults
    hole_cards = table_state.get("hole_cards", [])
    board = table_state.get("board", [])
    pot = float(table_state.get("pot", 0))
    current_bet = float(table_state.get("current_bet", 0))
    to_call = float(table_state.get("to_call", current_bet))  # amount WE need to add
    my_stack = float(table_state.get("my_stack", 1000))
    position_str = table_state.get("position", "MP")
    num_players = resolve_num_players(table_state, fallback=6)
    street = table_state.get("street", "flop")
    allowed_actions = table_state.get("allowed_actions", ["fold", "check", "call", "raise", "all_in"])
    is_preflop_raiser = table_state.get("is_preflop_raiser", False)
    bb = float(table_state.get("bb", 10))
    min_raise = int(table_state.get("min_raise", int(bb * 2)))
    max_raise = int(table_state.get("max_raise", int(my_stack)))
    opponents_aggressive = table_state.get("opponents_aggressive", False)

    # Compute MC simulation budget
    num_sims, mc_deadline_ms = _compute_sims_and_deadline_ms(
        deadline_ms, num_pending_tables,
    )

    # --- Pipeline stage 1: Pot odds ---
    _stage_pot_odds(ctx, pot, to_call, my_stack)

    # Deadline check after cheap stage
    if _seconds_remaining(ctx) < FAST_FALLBACK_SECONDS:
        logger.warning("Postflop: deadline after stage 1, fast fallback")
        return _quick_fallback(table_state, ctx)

    # --- Pipeline stage 2: Hand evaluation (deadline-aware MC) ---
    # V19 (Jun 18): Pass betting context for opponent-range-adjusted equity.
    # This is the architectural fix for the "call down too light" bust pattern.
    # Equity is now computed vs opponent's likely range, not random hands.
    _stage_hand_eval(
        ctx, hole_cards, board, num_players, num_sims, mc_deadline_ms,
        to_call=to_call, pot=pot, street=street,
        opponents_aggressive=opponents_aggressive,
    )

    # Deadline check after the expensive stage
    if _seconds_remaining(ctx) < FAST_FALLBACK_SECONDS:
        logger.warning("Postflop: deadline after stage 2, fast fallback with equity=%.2f",
                       ctx.hand_equity)
        return _quick_fallback(table_state, ctx)

    # --- Pipeline stage 3: Board texture ---
    _stage_board_texture(ctx, board)

    # --- Pipeline stage 4: SPR ---
    _stage_spr(ctx, my_stack, pot)

    # --- Pipeline stage 5: Relative strength ---
    _stage_relative_strength(ctx, num_players, hole_cards=hole_cards, board=board)

    # --- Computed flags ---
    ctx.is_preflop_raiser = is_preflop_raiser
    ctx.facing_aggression = to_call > 0 or opponents_aggressive
    ctx.is_checked_to = to_call == 0 and current_bet == 0

    # --- T-OVERBET strategy flag computation ---
    _compute_strategy_flags(
        ctx, pot, to_call, my_stack, num_players, street,
        is_preflop_raiser, position_str,
    )

    # Deadline check before action selection (cheap but worth checking)
    if _seconds_remaining(ctx) < FAST_FALLBACK_SECONDS:
        logger.warning("Postflop: deadline before action selection, fast fallback")
        return _quick_fallback(table_state, ctx)

    # --- Pipeline stage 6: Select action ---
    action, amount, confidence, reasoning = _stage_select_action(
        ctx, pot, current_bet, to_call, my_stack, num_players, street,
        allowed_actions, is_preflop_raiser, position_str,
        min_raise, max_raise, bb,
    )

    # --- Pipeline stage 7: Bet sizing ---
    if action in ("raise", "all_in") and amount == 0:
        amount = _stage_bet_sizing(
            ctx, action, pot, current_bet, my_stack, street,
            min_raise, max_raise, bb, num_players,
            position_str,  # T2: pass real position for position-aware sizing
        )

    # Validate action is legal
    action = _validate_action(action, allowed_actions, current_bet)

    return Decision(
        action=action,
        amount=amount,
        confidence=round(confidence, 3),
        reasoning=reasoning,
        hand_equity=round(ctx.hand_equity, 4) if ctx.hand_equity else None,
        hand_tier=ctx.hand_tier.name if ctx.hand_tier else None,
        relative_strength=ctx.relative_strength.name if ctx.relative_strength else None,
        spr=round(ctx.spr, 2) if ctx.spr else None,
    )


# ---------------------------------------------------------------------------


def _fast_hand_check(hole_cards: list, board: list, street: str = "flop") -> bool:
    """V21: Ultra-fast hand evaluation for deadline fallback.
    Returns True if we have at least a pair, draw, or two overcards.
    Prevents calling off chips with KQ on paired boards under time pressure.
    """
    if not hole_cards or len(hole_cards) < 2:
        return False

    # Preflop (no board) — always "have something" (any two cards can win preflop)
    if not board or len(board) < 3:
        return True

    rank_map = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
                "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}

    hole_ranks = []
    hole_suits = []
    for c in hole_cards:
        r = c[:-1] if len(c) > 1 else c
        hole_ranks.append(rank_map.get(r, 0))
        hole_suits.append(c[-1])

    board_ranks = []
    board_suits = []
    for c in board:
        r = c[:-1] if len(c) > 1 else c
        board_ranks.append(rank_map.get(r, 0))
        board_suits.append(c[-1])

    # Check for pair: hole card matches board card
    for hr in hole_ranks:
        if hr in board_ranks:
            return True  # At least one pair

    # Check for pocket pair
    if hole_ranks[0] == hole_ranks[1]:
        return True

    # Check for flush draw (2 hole + 2+ board of same suit)
    for suit in hole_suits:
        suit_count = sum(1 for bs in board_suits if bs == suit)
        if suit_count >= 2:
            return True  # Flush draw

    # Check for straight draw — our hole cards must participate
    # AND we must not be on the river (draws are dead on river)
    if street != "river":
        all_cards = sorted(set(hole_ranks + board_ranks))
        for window_start in range(len(all_cards) - 2):
            window = all_cards[window_start:window_start + 5]
            if len(window) < 3:
                continue
            span = window[-1] - window[0]
            if span <= 4:  # 3+ cards within a 5-rank span = straight possible
                # At least one of our hole cards must be in this window
                if any(hr in window for hr in hole_ranks):
                    return True

    # Two overcards (both hole cards higher than all board cards)
    # BUT: if board is paired, overcards are weaker (board-pair trap)
    max_board = max(board_ranks) if board_ranks else 0
    if hole_ranks[0] > max_board and hole_ranks[1] > max_board:
        # V21: Don't count overcards as "having something" on paired boards
        # — our overcard is just a kicker, not a real draw
        if not _is_board_paired_trap(hole_cards, board):
            return True  # Two overcards — has equity on unpaired board

    return False  # No pair, no draw, no overcards — pure trash


def _is_board_paired_trap(hole_cards: list, board: list) -> bool:
    """V21: Detect if our apparent "made hand" is actually a board-pair trap.

    Returns True when:
    - Board has a pair (two+ cards of same rank)
    - Our hole cards do NOT contain the paired rank
    - Our "hand" is just playing the board pair + kicker

    Example: KQ on 7-T-7-9-T → we have "two pair" TT77K, but it's entirely
    from the board. Anyone with A, T, 7, or pocket pair beats us.
    This should be classified much weaker than a normal two pair.
    """
    if not board or len(board) < 3:
        return False

    rank_map = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
                "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}

    # Count board ranks
    from collections import Counter
    board_rank_counts = Counter()
    for c in board:
        r = c[:-1] if len(c) > 1 else c
        board_rank_counts[rank_map.get(r, 0)] += 1

    # Find paired ranks on board
    paired_ranks = {r for r, count in board_rank_counts.items() if count >= 2}
    if not paired_ranks:
        return False

    # Get our hole card ranks
    hole_ranks = set()
    for c in hole_cards:
        r = c[:-1] if len(c) > 1 else c
        hole_ranks.add(rank_map.get(r, 0))

    # If we DON'T hold any of the paired ranks, our "pair" is from the board
    if not hole_ranks & paired_ranks:
        return True

    return False


def _flush_completed_without_blocker(hole_cards: list, board: list) -> bool:
    """Detect flush-completed boards where hero holds none of the flush suit.

    On 3+ board cards of one suit, any opponent holding that suit can have a
    flush. Made hands like two pair without that suit should be treated as
    bluff-catchers, not automatic value bets.  This protects spots such as
    JdQc on As-Qs-Js-3s-Td.
    """
    if not board or len(board) < 3:
        return False

    from collections import Counter
    board_suits = [c[-1].lower() for c in board if isinstance(c, str) and len(c) >= 2]
    suit_counts = Counter(board_suits)
    completed_suits = {suit for suit, count in suit_counts.items() if count >= 3}
    if not completed_suits:
        return False

    hole_suits = {c[-1].lower() for c in hole_cards or [] if isinstance(c, str) and len(c) >= 2}
    return not bool(hole_suits & completed_suits)


# ---------------------------------------------------------------------------
# Quick fallback under deadline pressure
# ---------------------------------------------------------------------------

def _quick_fallback(
    table_state: Dict[str, Any],
    ctx: Optional[PipelineContext] = None,
) -> Decision:
    """Make a fast heuristic decision when there isn't enough time for
    the full pipeline.

    If we already have equity info from a partial pipeline run (ctx is not
    None), use it. Otherwise fall back to basic heuristics.
    """
    to_call = float(table_state.get("to_call",
                    table_state.get("current_bet", 0)))
    allowed_actions = table_state.get("allowed_actions",
                                       ["fold", "check", "call", "raise", "all_in"])
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)

    # If we have partial equity from a cut-short pipeline, use it
    if ctx is not None and ctx.hand_equity > 0:
        eq = ctx.hand_equity
        eq_needed = ctx.adjusted_equity_needed or ctx.equity_needed or 0.5

        if to_call == 0:
            # Checked to us
            if eq >= 0.65 and _can_bet(allowed_actions):
                return Decision(action="raise", confidence=0.5,
                                reasoning="deadline fallback: raise with equity")
            if "check" in allowed_lower:
                return Decision(action="check", confidence=0.5,
                                reasoning="deadline fallback: check")
        else:
            # Facing a bet
            if eq >= eq_needed:
                if "call" in allowed_lower:
                    return Decision(action="call", amount=int(to_call),
                                    confidence=0.5,
                                    reasoning="deadline fallback: call (equity sufficient)")
            # Equity insufficient — fold
            if "fold" in allowed_lower:
                return Decision(action="fold", confidence=0.6,
                                reasoning="deadline fallback: fold (insufficient equity)")

    # No equity info — let the Arena timeout handle it (V22).
    # The old code ran a crude 30-sim MC that made bad calls under deadline pressure.
    # The Arena's timeout default (fold to bet, check when checked to) is strictly
    # safer: a timeout fold costs 0 chips. A crude-MC "call" with wrong equity costs chips.
    # This path almost never fires (pipeline finishes in time), and when it does fire
    # (API latency spikes, process restarts), letting the Arena fold us is the safe play.
    if to_call == 0:
        if "check" in allowed_lower:
            return Decision(action="check", confidence=0.3,
                            reasoning="deadline: check (no equity data, safe default)")
    if "fold" in allowed_lower:
        return Decision(action="fold", confidence=0.5,
                        reasoning="deadline: fold (no equity data, safer than blind call)")

    # Ultimate fallback
    if "check" in allowed_lower:
        return Decision(action="check", confidence=0.3,
                        reasoning="deadline fallback: check (ultimate)")
    if "fold" in allowed_lower:
        return Decision(action="fold", confidence=0.3,
                        reasoning="deadline fallback: fold (ultimate)")
    return Decision(action="fold", confidence=0.2,
                    reasoning="deadline fallback: no legal action found")


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def _stage_pot_odds(ctx: PipelineContext, pot: float, current_bet: float, my_stack: float) -> None:
    """Stage 1: Calculate pot odds and equity needed to call."""
    if current_bet > 0:
        ctx.pot_odds_ratio = calculate_pot_odds(pot, current_bet)
        ctx.equity_needed = equity_needed(pot, current_bet)
        # Adjust for implied odds when we have drawing hands
        p = ctx._profile
        pot_frac = p.get("pot_odds.implied_odds_pot_fraction", 0.5) if p else 0.5
        stack_frac = p.get("pot_odds.implied_odds_stack_fraction", 0.3) if p else 0.3
        estimated_extra = min(pot * pot_frac, my_stack * stack_frac)
        ctx.adjusted_equity_needed = implied_odds_adjustment(
            ctx.equity_needed, my_stack, pot, estimated_extra
        )
    else:
        ctx.pot_odds_ratio = 0.0
        ctx.equity_needed = 0.0
        ctx.adjusted_equity_needed = 0.0


def _stage_hand_eval(
    ctx: PipelineContext,
    hole_cards: list,
    board: list,
    num_players: int,
    num_sims: int = 300,
    mc_deadline_ms: int = 0,
    to_call: float = 0.0,
    pot: float = 0.0,
    street: str = "flop",
    opponents_aggressive: bool = False,
) -> None:
    """Stage 2: Evaluate hand strength, tier, draws, and equity.

    V19 (Jun 18): Now computes opponent-range-adjusted equity instead of
    equity vs random hands. When facing a bet, opponent range is narrowed
    based on bet size and multi-street aggression. This gives realistic
    equity estimates that prevent the "call down too light" bust pattern.

    Uses monte_carlo_equity() with deadline support instead of the
    older estimate_equity().  The mc_deadline_ms parameter controls
    how long the MC simulation may run; it returns early if the budget
    is exhausted (with at least SIMS_MINIMUM samples).

    Args:
        ctx: Pipeline context to populate.
        hole_cards: Player's hole cards.
        board: Community cards on the board.
        num_players: Number of active players.
        num_sims: Max number of MC simulations to run.
        mc_deadline_ms: Time budget for MC equity in ms. 0 = no time limit.
        to_call: Amount to call (0 = checked to us). For range estimation.
        pot: Current pot size. For range estimation.
        street: Current street. For range estimation.
        opponents_aggressive: Whether opponent showed aggression. For range.
    """
    if not hole_cards or len(hole_cards) < 2:
        ctx.hand_score = 0.0
        ctx.hand_equity = 0.0
        ctx.hand_tier = HandTier.TRASH
        ctx.rank_category = RankCategory.HIGH_CARD
        ctx.draws = {}
        return

    # Evaluate hand — evaluate() returns a HandResult with .score, .rank_category, .tier
    if board and len(board) >= 3:
        result = _evaluator.evaluate(board, hole_cards)
        ctx.hand_score = result.score if hasattr(result, 'score') else float(result)
        ctx.rank_category = result.rank_category if hasattr(result, 'rank_category') else _evaluator.get_rank_category_from_cards(board, hole_cards)
        # Use tier from HandResult; fall back to classify_tier / classify_hand_tier
        if hasattr(result, 'tier') and result.tier is not None:
            ctx.hand_tier = result.tier
        elif hasattr(_evaluator, 'classify_tier'):
            ctx.hand_tier = _evaluator.classify_tier(hole_cards, board)
        else:
            ctx.hand_tier = _evaluator.classify_hand_tier(hole_cards, board)
    else:
        # Not enough board cards — use preflop heuristic
        result = _evaluator.evaluate([], hole_cards)
        ctx.hand_score = result.score if hasattr(result, 'score') else float(result)
        ctx.rank_category = RankCategory.HIGH_CARD
        # Use classify_tier if available (new API), else fall back
        if hasattr(_evaluator, 'classify_tier'):
            ctx.hand_tier = _evaluator.classify_tier(hole_cards, board)
        else:
            ctx.hand_tier = _evaluator.classify_hand_tier(hole_cards, board)

    # Detect draws — detect_draws() returns a Draws dataclass
    draws_result = _evaluator.detect_draws(hole_cards, board)
    if isinstance(draws_result, dict):
        ctx.draws = draws_result
    else:
        # Draws dataclass — convert to dict for compatibility with downstream code
        ctx.draws = {
            "flush_draw": getattr(draws_result, 'flush_draw', False),
            "nut_flush_draw": getattr(draws_result, 'nut_flush_draw', False),
            "straight_draw": getattr(draws_result, 'oesd', False) or getattr(draws_result, 'gutshot', False),
            "oesd": getattr(draws_result, 'oesd', False),
            "gutshot": getattr(draws_result, 'gutshot', False),
            "combo_draw": getattr(draws_result, 'combo_draw', False),
            "outs": getattr(draws_result, 'outs_count', 0),
        }

    # Estimate equity via deadline-aware Monte Carlo
    # V19 (Jun 18): Use opponent-range-adjusted equity instead of random.
    # This is the core architectural fix — equity vs betting range, not random.
    deadline_arg = mc_deadline_ms if mc_deadline_ms > 0 else None

    try:
        from src.opponent_range import (
            estimate_opponent_range,
            compute_range_adjusted_equity,
        )
        _range_est = estimate_opponent_range(
            to_call=to_call, pot=pot, street=street,
            opponents_aggressive=opponents_aggressive,
            num_players=num_players,
        )
        ctx.hand_equity = compute_range_adjusted_equity(
            hole_cards, board, max(1, num_players - 1), num_sims,
            deadline_arg, _range_est,
        )
        # Store range info for logging/debugging
        ctx._opponent_range_pct = _range_est.percentile
        ctx._opponent_range_src = _range_est.source
    except Exception as e:
        logger.warning("Range equity failed (%s), falling back to random MC", e)
        ctx.hand_equity = _evaluator.monte_carlo_equity(
            hole_cards, board,
            num_opponents=max(1, num_players - 1),
            num_simulations=num_sims,
            deadline_ms=deadline_arg,
        )
    ctx.equity_sims_used = num_sims  # approximate; actual may be fewer due to deadline


def _stage_board_texture(ctx: PipelineContext, board: list) -> None:
    """Stage 3: Classify board texture."""
    if board and len(board) >= 3:
        ctx.board_texture = board_from_strings(board)
    else:
        # Default to dry for insufficient board
        ctx.board_texture = BoardTexture(
            wetness=Wetness.DRY,
            paired=False,
            has_flush_draw=False,
            has_straight_draw=False,
            high_cardness=0.5,
            num_cards=len(board) if board else 0,
        )


def _stage_spr(ctx: PipelineContext, my_stack: float, pot: float) -> None:
    """Stage 4: Compute SPR and commitment level."""
    effective_stack = my_stack  # simplified; in practice use min(active stacks)
    ctx.spr = calculate_spr(effective_stack, pot)
    ctx.commitment = spr_commitment_threshold(ctx.spr, ctx.hand_score, profile=ctx._profile)


def _stage_relative_strength(ctx: PipelineContext, num_players: int,
                             hole_cards: list = None, board: list = None) -> None:
    """Stage 5: Determine relative hand strength.

    Uses hand_tier (which accounts for draws and board context) as the
    primary signal, supplemented by hand_score and hand_equity for fine
    distinctions. Adjusts thresholds tighter for multiway pots.
    """
    score = ctx.hand_score
    equity = ctx.hand_equity
    tier = ctx.hand_tier
    has_strong_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
    has_combo_draw = ctx.draws.get("combo_draw", False)

    # Primary classification using hand_tier, which already accounts for draws.
    # HandTier is: PREMIUM(5), STRONG(4), MARGINAL(3), WEAK(2), TRASH(1)
    # We map to RelativeStrength with multiway adjustments.
    if num_players >= 3:
        # Multiway: bump requirements up one tier
        tier_map = {
            HandTier.PREMIUM: RelativeStrength.STRONG,   # premium -> strong (not nuts multiway)
            HandTier.STRONG: RelativeStrength.MEDIUM,     # strong -> medium
            HandTier.MARGINAL: RelativeStrength.WEAK,     # marginal -> weak
            HandTier.WEAK: RelativeStrength.WEAK,
            HandTier.TRASH: RelativeStrength.AIR,
        }
    else:
        tier_map = {
            HandTier.PREMIUM: RelativeStrength.NUTS,
            HandTier.STRONG: RelativeStrength.STRONG,
            HandTier.MARGINAL: RelativeStrength.MEDIUM,
            HandTier.WEAK: RelativeStrength.WEAK,
            HandTier.TRASH: RelativeStrength.AIR,
        }

    base_strength = tier_map.get(tier, RelativeStrength.AIR)

    # Refinements using equity and score:
    p = ctx._profile
    premium_equity = p.get("equity.premium_equity_override", 0.85) if p else 0.85
    strong_equity = p.get("equity.strong_equity_override", 0.75) if p else 0.75
    weak_floor = p.get("equity.weak_equity_floor", 0.20) if p else 0.20
    medium_equity_floor = p.get("equity.medium_equity_floor", 0.50) if p else 0.50
    high_equity_made_floor = p.get("equity.high_equity_made_floor", 0.68) if p else 0.68

    # 1. Absolute monster hand classes are never downgraded into bluff-catchers.
    # Quads/straight flushes can face large bets without the generic risk overlay
    # treating them like ordinary premium one-pair/two-pair value hands.
    if ctx.rank_category in (RankCategory.STRAIGHT_FLUSH, RankCategory.QUADS):
        base_strength = RelativeStrength.NUTS

    # 1b. Premium tier in heads-up with very high equity -> NUTS even multiway
    if tier == HandTier.PREMIUM and equity >= premium_equity:
        base_strength = RelativeStrength.NUTS

    # 2. Combo draws bump marginal/weak up to medium
    if has_combo_draw and base_strength in (RelativeStrength.WEAK, RelativeStrength.AIR):
        base_strength = RelativeStrength.MEDIUM

    # 3. Strong draw bumps weak up
    if has_strong_draw and base_strength == RelativeStrength.WEAK:
        base_strength = RelativeStrength.MEDIUM

    # 4. High equity overrides — if Monte Carlo says we're >75% to win,
    #    at least STRONG regardless of deuces score
    if equity >= strong_equity and base_strength.value < RelativeStrength.STRONG.value:
        base_strength = RelativeStrength.STRONG

    # 5. Very low equity overrides — if equity < 20%, at best WEAK
    if equity < weak_floor and base_strength.value > RelativeStrength.WEAK.value:
        base_strength = RelativeStrength.WEAK

    # 5b. Low-equity made-hand cap. Marginal pairs/top-pair shapes can look
    # MEDIUM by hand class while range equity says they are not value hands.
    # Keep them as bluff-catchers/check-backs until they clear a real 50% floor.
    from collections import Counter
    board_suits = [c[-1].lower() for c in (board or []) if isinstance(c, str) and len(c) >= 2]
    completed_suits = {suit for suit, count in Counter(board_suits).items() if count >= 3}
    flush_completed_with_blocker = bool(completed_suits) and not _flush_completed_without_blocker(hole_cards or [], board or [])
    if (
        equity < medium_equity_floor
        and base_strength.value > RelativeStrength.WEAK.value
        and not has_combo_draw
        and not has_strong_draw
        and not flush_completed_with_blocker
        and ctx.rank_category not in (
            RankCategory.STRAIGHT_FLUSH,
            RankCategory.QUADS,
            RankCategory.FULL_HOUSE,
        )
    ):
        base_strength = RelativeStrength.WEAK

    # 5c. High-equity made-hand floor. This is the narrow inverse of the
    # low-equity cap above: do not route pair+ hands with strong modeled equity
    # through WEAK fold/check paths, but only floor to MEDIUM (not STRONG) so
    # we avoid the reverted broad global-strong-threshold aggression shift.
    if (
        equity >= high_equity_made_floor
        and base_strength.value < RelativeStrength.MEDIUM.value
        and ctx.rank_category != RankCategory.HIGH_CARD
    ):
        base_strength = RelativeStrength.MEDIUM

    # 6. Moderate equity with overcards/backdoor — bump AIR up to WEAK
    #    Overcards like AQ on T72r have ~50% equity but look like "high card"
    #    to the tier classifier. With 40%+ equity, they're not complete air.
    air_to_weak_threshold = p.get("equity.air_to_weak_threshold", 0.40) if p else 0.40
    if equity >= air_to_weak_threshold and base_strength == RelativeStrength.AIR:
        base_strength = RelativeStrength.WEAK

    # V21 (Jun 21): Board-paired trap detection
    # When the board has a pair and our hole cards don't contain the paired rank,
    # our apparent "made hand" (two pair, etc.) is actually just playing the board.
    # Example: KQ on 7-T-7-9-T → "two pair" TT77K, but anyone with Ax/Tx/7x beats us.
    # Downgrade strength by one tier to reflect reverse implied odds.
    if _is_board_paired_trap(hole_cards, board):
        if base_strength.value > RelativeStrength.WEAK.value:
            old = base_strength
            base_strength = RelativeStrength(base_strength.value - 1)
            logger.debug(
                "V21: Board-paired trap detected — downgrading %s → %s "
                "(board pair without our hole card)",
                old.name, base_strength.name,
            )

    # V25: Flush-completed trap detection.
    # A pair/two-pair hand without the board's completed flush suit has poor
    # reverse implied odds and must not be treated as a value-bet candidate.
    if (
        ctx.rank_category not in (RankCategory.STRAIGHT_FLUSH, RankCategory.QUADS, RankCategory.FULL_HOUSE)
        and _flush_completed_without_blocker(hole_cards, board)
    ):
        if base_strength.value > RelativeStrength.WEAK.value:
            old = base_strength
            base_strength = RelativeStrength(base_strength.value - 1)
            logger.debug(
                "V25: Flush-completed trap detected — downgrading %s → %s "
                "(completed board flush without blocker)",
                old.name, base_strength.name,
            )

    ctx.relative_strength = base_strength


# ---------------------------------------------------------------------------
# S1: River scare-card detection
# ---------------------------------------------------------------------------

def _is_river_scare_card(board_texture: Optional[BoardTexture]) -> bool:
    """Check if the river board has scare cards.

    A scare card makes it likely that a draw completed:
    - 3+ cards of the same suit (flush possible/completed)
    - Connected straight cards (3+ ranks within a 5-rank span)

    Used by S1 selective bluffing to identify profitable bluff spots
    where the opponent may fold a medium-strength hand fearing a
    completed draw.
    """
    if board_texture is None:
        return False
    return board_texture.has_flush_draw or board_texture.has_straight_draw


# ---------------------------------------------------------------------------
# T-OVERBET: Strategy flag computation
# ---------------------------------------------------------------------------

def _compute_strategy_flags(
    ctx: PipelineContext,
    pot: float,
    to_call: float,
    my_stack: float,
    num_players: int,
    street: str,
    is_preflop_raiser: bool,
    position_str: str,
) -> None:
    """Compute T-OVERBET strategy flags from the pipeline context.

    These flags are used by the action selection and bet sizing stages
    to implement:
      - Check-raise OOP with EHS > 0.70 facing bet
      - River overbets 125-300% pot with strong hands vs stations
      - Showdown value betting (A-high 25-33% pot on dry rivers)
      - Range advantage c-bets (80%+ on dry boards as raiser)
      - Multi-street continuation plans (c-bet→check→call river)
      - S1: Selective scare-card bluffing on dry rivers as PFR
      - S2: Multi-street check-raise trap (flop call → turn raise)
    """
    is_ip = position_str in ("BTN", "CO")
    is_oop = not is_ip
    is_dry = ctx.board_texture and ctx.board_texture.wetness == Wetness.DRY
    is_paired = bool(ctx.board_texture and ctx.board_texture.paired)
    is_wet = ctx.board_texture and ctx.board_texture.wetness in (Wetness.WET, Wetness.EXTREMELY_WET)
    equity = ctx.hand_equity
    strength = ctx.relative_strength
    facing_bet = to_call > 0
    p = ctx._profile  # StrategyProfile for parameterized thresholds

    check_raise_min_ehs = p.postflop_check_raise_min_ehs() if p else 0.70
    check_raise_enabled = p.postflop_check_raise_enabled() if p else True
    if (
        check_raise_enabled
        and is_oop
        and facing_bet
        and equity >= check_raise_min_ehs
        and strength.value >= RelativeStrength.STRONG.value
        and num_players <= 2
    ):
        ctx.should_check_raise = True

    river_overbet_ehs = p.get("postflop.river_overbet_min_ehs", 0.70) if p else 0.70
    if (
        street == "river"
        and equity >= river_overbet_ehs
        and strength.value >= RelativeStrength.STRONG.value
    ):
        ctx.should_overbet = True

    # --- Showdown value: A-high or weak pair on dry river ---
    # On dry rivers, A-high beats many of the station's calling range.
    # We bet 25-33% pot to extract from worse high cards and small pairs.
    # V28: Do not thin-value bet WEAK hands on paired rivers. A board pair
    # sharply reduces fold/call clarity: our "weak showdown" hand is often a
    # bluff-catcher with reverse implied odds, and betting reopens the action
    # against trips/boats or better kickers. Prefer checking back and realizing.
    if _thin_value_allowed(ctx, street=street, num_players=num_players, is_dry=bool(is_dry)):
        ctx.should_showdown_value = True

    # --- Range advantage: PFR on dry board has range advantage ---
    # As the preflop raiser, our range is stronger on dry boards.
    # We should c-bet at high frequency (80%+) with large sizing.
    if (
        is_preflop_raiser
        and is_dry
        and street == "flop"
        and num_players <= 2
    ):
        ctx.range_advantage = True

    # --- Multi-street continuation plan ---
    # Determine the intended multi-street plan based on current state.
    # This informs whether we should c-bet now with the intention of
    # checking back the turn, or betting multiple streets.
    if is_preflop_raiser and street == "flop" and is_dry:
        if strength.value >= RelativeStrength.STRONG.value:
            ctx.multi_street_plan = "c-bet→bet→bet"  # 3 streets of value
        elif strength == RelativeStrength.MEDIUM:
            ctx.multi_street_plan = "c-bet→check→call river"  # 1 street + bluff-catch
        elif strength == RelativeStrength.WEAK and equity >= 0.40:
            ctx.multi_street_plan = "c-bet→give up"  # one-and-done
        else:
            ctx.multi_street_plan = "check→give up"
    elif is_preflop_raiser and street == "turn":
        if strength.value >= RelativeStrength.STRONG.value:
            ctx.multi_street_plan = "bet→bet river"  # continue value
        elif strength == RelativeStrength.MEDIUM and equity >= 0.50:
            ctx.multi_street_plan = "check→call river"  # pot control
        else:
            ctx.multi_street_plan = "check→give up"
    elif street == "river":
        if ctx.should_overbet:
            ctx.multi_street_plan = "overbet river"
        elif ctx.should_showdown_value:
            ctx.multi_street_plan = "showdown value bet"
        elif strength.value >= RelativeStrength.MEDIUM.value and not facing_bet:
            ctx.multi_street_plan = "value bet river"
        elif strength.value >= RelativeStrength.WEAK.value and facing_bet and equity >= 0.40:
            ctx.multi_street_plan = "bluff-catch river"
        else:
            ctx.multi_street_plan = ""

    flop_was_dry = False
    ts = ctx._table_state or {}
    board_cards = ts.get("board", [])
    if street == "river" and board_cards and len(board_cards) >= 3:
        # Analyze just the first 3 board cards (the flop) for dryness
        try:
            flop_texture = board_from_strings(board_cards[:3])
            flop_was_dry = flop_texture.wetness == Wetness.DRY
        except Exception:
            # Fallback: if flop texture can't be determined, use full board
            flop_was_dry = is_dry

    scare_card_freq = p.get("postflop.bluff.scare_card_freq", 0.25) if p else 0.25
    if (
        street == "river"
        and num_players <= 2
        and is_preflop_raiser
        and flop_was_dry
        and _is_river_scare_card(ctx.board_texture)
        and strength in (RelativeStrength.AIR, RelativeStrength.WEAK)
        and random.random() < scare_card_freq
    ):
        ctx.scare_card_bluff = True
        logger.debug("S1: Scare-card bluff triggered (freq=%.2f, flop_was_dry=%s)", scare_card_freq, flop_was_dry)

    if (
        street == "turn"
        and is_oop
        and strength.value >= RelativeStrength.STRONG.value
        and equity >= check_raise_min_ehs
        and check_raise_enabled
    ):
        trap_detected = False
        ts = ctx._table_state or {}

        # Check recentEvents / actions_this_street for our flop call
        recent = ts.get("recentEvents", ts.get("actions_this_street", []))
        if isinstance(recent, list):
            for evt in recent:
                if isinstance(evt, dict):
                    if (evt.get("street") == "flop"
                        and evt.get("action") == "call"
                        and evt.get("is_us", False)):
                        trap_detected = True
                        break
                elif isinstance(evt, str) and "call" in evt.lower() and "flop" in evt.lower():
                    trap_detected = True
                    break

        # Check direct flop_action key
        if ts.get("flop_action") == "call":
            trap_detected = True

        # Heuristic fallback: if no action history available, assume trap is
        # active when we have a strong hand OOP on the turn facing a bet.
        # This is reasonable because we'd normally raise a strong hand on the
        # flop; calling suggests a deliberate trap.
        if not trap_detected and not ts.get("recentEvents") and not ts.get("flop_action"):
            if facing_bet:
                trap_detected = True

        if trap_detected:
            ctx.trap_active = True
            logger.debug("S2: Check-raise trap active on turn (EHS=%.2f)", equity)


# ---------------------------------------------------------------------------
# Pipeline stages (continued)
# ---------------------------------------------------------------------------

def _stage_select_action(
    ctx: PipelineContext,
    pot: float,
    current_bet: float,
    to_call: float,
    my_stack: float,
    num_players: int,
    street: str,
    allowed_actions: list,
    is_preflop_raiser: bool,
    position_str: str,
    min_raise: int,
    max_raise: int,
    bb: float,
) -> Tuple[str, int, float, str]:
    """Stage 6: Select the base action type.

    Args:
        current_bet: The highest bet on the table (for reference)
        to_call: The amount WE need to add to call (the important one)

    Returns (action, amount, confidence, reasoning).
    """
    is_ip = position_str in ("BTN", "CO")
    is_wet = ctx.board_texture and ctx.board_texture.wetness in (Wetness.WET, Wetness.EXTREMELY_WET)
    is_dry = ctx.board_texture and ctx.board_texture.wetness == Wetness.DRY
    is_paired = ctx.board_texture and ctx.board_texture.paired if ctx.board_texture else False
    strength = ctx.relative_strength

    # Bluff probability (near-zero against calling stations)
    # T3: Pass opponent_type for per-opponent-type bluff modifier
    _opp_type = getattr(ctx, '_opponent_type', None)
    bluff_base_prob = _bluff_probability(street, num_players, is_wet, profile=ctx._profile,
                                          opponent_type=_opp_type)
    ctx.bluff_triggered = random.random() < bluff_base_prob

    # V10 DIAGNOSTIC: Log bluff probability for debugging 0% bluff issue
    if strength in (RelativeStrength.WEAK, RelativeStrength.AIR):
        logger.info(
            "V10-DBG: street=%s num_players=%s is_wet=%s strength=%s "
            "bluff_base_prob=%.3f bluff_triggered=%s",
            street, num_players, is_wet, strength.name,
            bluff_base_prob, ctx.bluff_triggered,
        )

    # ----- Facing a bet (must call, raise, or fold) -----
    if to_call > 0:
        return _action_facing_bet(
            ctx, pot, to_call, my_stack, num_players, street,
            allowed_actions, is_ip, is_wet, is_dry, is_paired,
            is_preflop_raiser, bluff_base_prob, min_raise, max_raise, bb,
        )

    # ----- Checked to us (can check or bet/raise) -----
    return _action_checked_to(
        ctx, pot, my_stack, num_players, street,
        allowed_actions, is_ip, is_wet, is_dry, is_paired,
        is_preflop_raiser, bluff_base_prob, min_raise, max_raise, bb,
    )


def _action_facing_bet(
    ctx: PipelineContext,
    pot: float,
    to_call: float,
    my_stack: float,
    num_players: int,
    street: str,
    allowed_actions: list,
    is_ip: bool,
    is_wet: bool,
    is_dry: bool,
    is_paired: bool,
    is_preflop_raiser: bool,
    bluff_prob: float,
    min_raise: int,
    max_raise: int,
    bb: float,
) -> Tuple[str, int, float, str]:
    """Select action when facing a bet."""
    strength = ctx.relative_strength
    equity = ctx.hand_equity
    eq_needed = ctx.adjusted_equity_needed
    has_strong_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
    has_combo_draw = ctx.draws.get("combo_draw", False)
    p = ctx._profile

    strong_equity = p.get("equity.strong_equity_override", 0.75) if p else 0.75
    high_equity_made_floor = p.get("equity.high_equity_made_floor", 0.68) if p else 0.68
    ai_threshold = p.get("decision_engine.all_in_threshold_facing", 0.55) if p else 0.55
    call_pct_of_stack = to_call / (my_stack + to_call) if (my_stack + to_call) > 0 else 1.0
    catastrophic_call = call_pct_of_stack >= 0.85 and equity < ai_threshold
    is_made_hand = ctx.rank_category != RankCategory.HIGH_CARD
    is_monster_made = ctx.rank_category in (
        RankCategory.STRAIGHT,
        RankCategory.FLUSH,
        RankCategory.FULL_HOUSE,
        RankCategory.QUADS,
        RankCategory.STRAIGHT_FLUSH,
    )
    is_high_equity_made = is_made_hand and equity >= high_equity_made_floor
    if to_call > 0 and not catastrophic_call and (is_monster_made or is_high_equity_made):
        if _can_bet(allowed_actions) and (is_monster_made or equity >= strong_equity):
            return ("raise", 0, 0.78, "Raise strong made hand/high-equity value hand cannot fold facing bet")
        if "call" in allowed_actions:
            return ("call", int(to_call), 0.72, "Call high-equity made hand; no fold facing ordinary price")
        if _can_shove(allowed_actions) and (is_monster_made or equity >= strong_equity):
            return ("all_in", int(my_stack), 0.76, "All-in with strong made hand when call unavailable")

    # --- NUTS: Raise for value — IRON VIPER: NEVER slowplay, always fast-play ---
    if strength == RelativeStrength.NUTS:
        # AGAINST STATIONS: NEVER slowplay — always raise/jam. They pay off regardless.
        # (Disabled S2 trap — giving free cards costs more than the extra bet on turn)
        if street == "river" or ctx.commitment == Commitment.COMMITTED:
            # River or committed: raise/shove for value (overbet if flagged)
            if ctx.should_overbet and _can_bet(allowed_actions):
                return ("raise", 0, 0.95, "Overbet the nuts on river vs station")
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.95, "Raise with the nuts for value")
            if _can_shove(allowed_actions):
                return ("all_in", int(my_stack), 0.95, "All-in with the nuts")
        # Against stations, ALWAYS fast-play the nuts — no slowplay
        if _can_bet(allowed_actions):
            return ("raise", 0, 0.95, "Raise the nuts (stations pay off)")
        if "call" in allowed_actions:
            return ("call", int(to_call), 0.85, "Call with the nuts (raise not available)")

    # --- STRONG: Raise/shove for value against stations (with S2 trap) ---
    if strength == RelativeStrength.STRONG:
        p = ctx._profile

        # T-OVERBET: Check-raise OOP with EHS > threshold
        if ctx.should_check_raise and _can_bet(allowed_actions):
            return ("raise", 0, 0.85, "Check-raise strong hand OOP vs station (EHS > threshold)")

        # T-OVERBET: River overbet with strong hand
        # Overbet 125-200% pot — stations call with the same range regardless.
        if ctx.should_overbet and _can_bet(allowed_actions):
            return ("raise", 0, 0.90, "Overbet strong hand on river vs station")

        # Against calling stations: always raise/bet with strong hands.
        # If SPR < threshold, just go all-in — stations call with much worse.
        spr_shove_strong = p.postflop_spr_shove_strong() if p else 1.0
        if ctx.spr < spr_shove_strong * 4 and _can_shove(allowed_actions):
            return ("all_in", int(my_stack), 0.85, "All-in with strong hand (low SPR vs station)")

        # Raise for value with two-pair+
        if ctx.rank_category in (
            RankCategory.TWO_PAIR, RankCategory.TRIPS, RankCategory.STRAIGHT,
            RankCategory.FLUSH, RankCategory.FULL_HOUSE, RankCategory.QUADS,
            RankCategory.STRAIGHT_FLUSH,
        ):
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.85, f"Raise for value with {ctx.rank_category.name}")
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.8, f"Call with {ctx.rank_category.name}")

        # Top pair good kicker or overpair: raise on any street
        if _can_bet(allowed_actions):
            return ("raise", 0, 0.80, "Raise strong hand for value vs station")
        # Strong hand facing bet: default to call
        if "call" in allowed_actions:
            return ("call", int(to_call), 0.75, "Call with strong hand facing bet")

    # --- MEDIUM: Street-aware calling, fold marginal on turn/river ---
    # V9: Added raise-for-value paths — MEDIUM hands (top-pair+) should RAISE
    # stations for value, not just call. This was a major AF killer.
    if strength == RelativeStrength.MEDIUM:
        p = ctx._profile
        contain_investment = _should_contain_non_nutted_investment(ctx, my_stack, to_call)

        # V5 FIX: All-in call threshold — prevent calling off entire stack
        # with weak medium hands (like 55). This was a DEAD PARAMETER (0.0)
        # that is now activated.
        if to_call > 0 and my_stack > 0:
            call_pct_of_stack = to_call / (my_stack + to_call)
            ai_threshold = p.get("decision_engine.all_in_threshold_facing", 0.55)
            if call_pct_of_stack >= 0.85:  # Effective all-in shove
                if equity < ai_threshold:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.60,
                                f"V5: Fold medium hand to all-in "
                                f"(EHS {equity:.2f} < threshold {ai_threshold:.2f}, "
                                f"call={call_pct_of_stack:.0%} of stack)")
                    # Can't fold? Call with very low confidence (will hit clamp guard)
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.30,
                                "V5: Reluctant all-in call below threshold "
                                "(cannot fold, low confidence)")

        # Use raw equity_needed on river (no implied odds — no future streets)
        # On flop/turn, adjusted_equity_needed is OK (implied odds exist)
        if street == "river":
            effective_eq_needed = ctx.equity_needed  # raw pot odds, no implied discount
        else:
            effective_eq_needed = eq_needed  # adjusted for implied odds

        if street == "river" and to_call > 0 and equity < effective_eq_needed:
            if "fold" in allowed_actions:
                return ("fold", 0, 0.62,
                        f"PVP medium river fold below raw pot odds "
                        f"(EHS {equity:.2f} < needed {effective_eq_needed:.2f})")

        # Against stations with low SPR: shove with any medium hand
        # (they call with worse, and we avoid being outplayed later)
        spr_shove_medium = p.get("postflop.spr_shove_medium", 2.5) if p else 2.5
        if ctx.spr < spr_shove_medium and _can_shove(allowed_actions):
            return ("all_in", int(my_stack), 0.70, "All-in with medium hand (very low SPR vs station)")

        # V17→V18: RAISE medium hands on river more often (AF boost)
        # V17 had 0.70 threshold — too high, caused AF=0.62 overall.
        # V18: 0.50 threshold — top pair, good second pair all raise for thin value.
        # Smart bots in PVP call with worse (second pair, A-high) enough to justify.
        if street == "river" and equity >= 0.50:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.75, "V18: Raise medium hand on river (thin value TP/2P)")
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.65, "Call medium value hand on river")

        # V17→V18: RAISE medium hands on turn IP more often (AF boost)
        # V17 had 0.72 — barely any hands qualified. V18: 0.55 — top pair + draws raise.
        if street == "turn" and equity >= 0.55 and is_ip and not contain_investment:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.70, "V18: Raise medium hand on turn IP (value/protection)")

        # With strong draws: semi-bluff raise or call
        if has_combo_draw:
            if _can_bet(allowed_actions) and num_players <= 2:
                return ("raise", 0, 0.65, "Semi-bluff raise with combo draw")
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.70, "Call with combo draw + medium made hand")

        if has_strong_draw:
            # Call with good draws — stations don't fold so implied odds are great
            # (but only on flop/turn — on river draws are worthless). A single
            # straight/flush draw is not enough to call large medium-pot prices;
            # reserve those continues for combo/robust draws to avoid build-then-
            # abandon bleed when the turn bricks.
            if street != "river":
                raw_draw_price_cap = _profile_get(
                    p,
                    "postflop.realization.medium_single_draw_call_pot_frac_cap",
                    0.40,
                )
                try:
                    draw_price_cap = float(raw_draw_price_cap) if isinstance(raw_draw_price_cap, (int, float, str)) else 0.40
                except (TypeError, ValueError):
                    draw_price_cap = 0.40
                bet_frac = to_call / pot if pot > 0 else 1.0
                if not has_combo_draw and bet_frac > draw_price_cap:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.61,
                                f"PVP medium draw price cap: fold single draw above cap "
                                f"(bet_frac={bet_frac:.2f} cap={draw_price_cap:.2f})")
                call_equity_mult_draw = p.get("postflop.call_equity_mult_draw", 0.75) if p else 0.75
                if equity >= effective_eq_needed * call_equity_mult_draw:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.65, "Call with strong draw + medium hand vs station")
                # Semi-bluff raise in position
                if is_ip and num_players <= 2 and _can_bet(allowed_actions):
                    return ("raise", 0, 0.55, "Semi-bluff raise with strong draw in position")
            # On river, draws are dead — treat as pure medium made hand below

        # Medium made hand without draw (or on river where draws don't matter)
        # RIVER: V3 AGGRESSIVE — call down medium hands (smart bots can bluff too!)
        #       Old PVP folded to >50% pot with <55% equity — way too tight.
        #       New: only fold to genuine overbets with clearly insufficient equity.
        if street == "river":
            # PVP override: aggressive calling (V3 style)
            if _is_pvp_mode(ctx._profile):
                bet_size_relative = to_call / pot if pot > 0 else 1.0
                # Only fold to genuine overbets (1.2x+ pot) with <45% equity
                if bet_size_relative > 1.2 and equity < 0.45:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.58, "PVP-V3: Fold medium river overbet (insufficient equity)")
                # Call everything else — medium hands have showdown value
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.55, "PVP-V3: Call medium hand on river (showdown value)")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.52, "Fold medium hand on river")
            
            # EVAL mode (vs stations): original V3 logic
            bet_size_relative = to_call / pot if pot > 0 else 1.0
            # V3: Only fold to huge overbets with clearly insufficient equity
            if equity < effective_eq_needed * 0.7 and bet_size_relative > 1.5:
                # Insufficient equity on river + big bet → fold
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60, "V3: Fold medium hand to river overbet (low equity)")
            # V3: Call most other bets (stations show up with worse often)
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on river (station target WTSD)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on river")

        # TURN: V3→V18 AGGRESSIVE — call OR raise medium hands
        #       Old PVP folded to >65% pot on wet, >85% pot otherwise — too tight.
        #       V3: Only fold to genuine overbets. V18: ALSO RAISE small bets (AF boost!)
        bet_size_relative = to_call / pot if pot > 0 else 1.0
        if street == "turn":
            # PVP override: aggressive play
            if _is_pvp_mode(ctx._profile):
                contain_investment = _should_contain_non_nutted_investment(ctx, my_stack, to_call)
                # V18 NEW: Raise small turn bets with decent equity (AF boost!)
                if to_call > 0 and _can_bet(allowed_actions) and not contain_investment:
                    bet_frac = to_call / pot if pot > 0 else 1.0
                    # Facing ≤50% pot with ≥50% equity → raise for value/protection
                    if bet_frac <= 0.50 and equity >= 0.50:
                        return ("raise", 0, 0.65, "V18: Raise medium hand vs small turn bet")
                    # Facing moderate bet IP with good equity → raise
                    if bet_frac <= 0.70 and is_ip and equity >= 0.55:
                        return ("raise", 0, 0.58, "V18: Raise medium hand IP vs moderate turn bet")

                # Only fold to genuine overbets on wet boards
                if is_wet and bet_size_relative > 1.0 and equity < effective_eq_needed * 0.85:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.55, "PVP-V3: Fold medium turn overbet wet board")
                # Only fold to huge overbets (1.5x+) with low equity
                if bet_size_relative > 1.5 and equity < effective_eq_needed * 0.80:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.53, "PVP-V3: Fold medium turn huge overbet")
                # Call everything else — we have a real made hand unless the
                # build-then-abandon guard says the hand already exceeded its
                # non-nutted investment cap. In containment, calling is still
                # adding chips; fold rather than leak more into a medium-pot line.
                if contain_investment and "fold" in allowed_actions:
                    return ("fold", 0, 0.57, "PVP investment containment: fold medium hand after non-nutted investment cap")
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.55, "PVP-V3: Call medium hand on turn")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.52, "Fold medium hand on turn")
            
            # EVAL mode (vs stations): original V3 logic
            # V3: Only fold to very large bets on wet boards
            if is_wet and bet_size_relative > 0.80:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.55, "V3: Fold medium hand to big bet on wet turn")
            # V3: Fold to huge overbets (1.5x pot+) with low equity
            if bet_size_relative > 1.5 and equity < effective_eq_needed * 0.8:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "V3: Fold medium to huge turn overbet")
            # V3: Call most other bets vs stations
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on turn (station target)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on turn")

        # FLOP: V3→V18 AGGRESSIVE — raise or call medium hands
        #       Old PVP folded to >40% pot with <85% eq_needed — folded almost everything.
        #       V3: Call liberally. V18: RAISE small bets for value/protection + fold equity.
        #       Smart bots fold to aggression; calling stations get value-raised.
        if _is_pvp_mode(ctx._profile):
            contain_investment = _should_contain_non_nutted_investment(ctx, my_stack, to_call)
            # V18 NEW: Raise small-moderate flop bets with decent equity (AF boost!)
            # When facing ≤50% pot bet and we have ≥40% equity → RAISE for value/protection
            # This is the single biggest AF fix: medium hands were 100% call/fold on flop.
            if to_call > 0 and _can_bet(allowed_actions) and not contain_investment:
                bet_frac = to_call / pot if pot > 0 else 1.0
                if bet_frac <= 0.50 and equity >= 0.40:
                    return ("raise", 0, 0.65, "V18: Raise medium hand vs small flop bet (value/protection)")
                # Even facing moderate bets: raise IP with good equity
                if bet_frac <= 0.75 and is_ip and equity >= 0.48:
                    return ("raise", 0, 0.58, "V18: Raise medium hand IP vs moderate flop bet")

            # Only fold to genuine overbets on wet boards without draw
            if is_wet and bet_size_relative > 1.2:
                has_draw_f = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if not has_draw_f and equity < effective_eq_needed * 0.80:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.50, "PVP-V3: Fold medium to huge wet flop overbet (no draw)")
            # Call everything else — medium made hands deserve to see turns
            # unless the non-nutted investment cap has already been exceeded.
            # Containment means no additional calling chips, not merely no raise.
            if contain_investment and "fold" in allowed_actions:
                return ("fold", 0, 0.57, "PVP investment containment: fold medium flop after non-nutted investment cap")
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "PVP-V3: Call medium hand on flop (showdown + implied value)")
            elif to_call <= pot * 0.15 and "call" in allowed_actions:
                return ("call", int(to_call), 0.45, "PVP-V3: Call tiny flop bet")
            else:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.48, "PVP-V3: Fold medium hand — can't call")
        else:
            # Only fold to enormous bets on wet boards
            if is_wet and bet_size_relative > 1.2:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "V3: Fold medium to huge bet on wet flop")
            # V3: Call with almost any equity on flop (implied odds are massive)
            call_mult_high = p.get("postflop.call_equity_mult_medium_high", 0.70) if p else 0.70  # V3: was 0.85
            call_mult_low = p.get("postflop.call_equity_mult_medium_low", 0.55) if p else 0.55  # V3: was 0.75
            if equity >= effective_eq_needed * call_mult_high:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.60, "V3: Call medium hand vs station (sufficient equity)")
            elif equity >= effective_eq_needed * call_mult_low and to_call <= pot * 0.75:  # V3: was pot * 0.5
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.50, "V3: Call medium hand vs station (close equity)")
            else:
                # V3: Still call small bets even with low equity (implied odds)
                if to_call <= pot * 0.25 and "call" in allowed_actions:
                    return ("call", int(to_call), 0.40, "V3: Call tiny bet on flop (implied odds)")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "Fold medium hand — insufficient equity")

    # --- WEAK: V3 AGGRESSIVE — call down more (smart bots bluff too!) ---
    # --- Old PVP folded weak to ANY bet > 25% pot on turn — way too tight.
    # --- New: call small-moderate bets, only fold to big bets without draws/equity.
    if strength == RelativeStrength.WEAK:
        # PVP MODE: Aggressive calling with weak hands
        if _is_pvp_mode(ctx._profile):
            # V20: BLUFF-RAISE PATH FACING A BET (structural fix for 3% bluffPct)
            # Root cause: bluff_triggered only worked in _action_checked_to.
            # ~90% of bluff opportunities are facing a bet, not checked-to.
            # Guards: PVP only (smart bots fold), heads-up, SPR>3 (not committed),
            # bet_frac<=0.60 (fold equity), semi-bluff preferred.
            if ctx.bluff_triggered and num_players <= 2 and _can_bet(allowed_actions):
                if ctx.spr > 3.0:
                    _bet_frac_fb = to_call / pot if pot > 0 else 1.0
                    if _bet_frac_fb <= 0.60:
                        if has_strong_draw or has_combo_draw:
                            logger.info("V20: SEMI-BLUFF RAISE (WEAK+draw, facing bet) spr=%.1f bet_frac=%.2f",
                                        ctx.spr, _bet_frac_fb)
                            return ("raise", 0, 0.60,
                                    "V20: Semi-bluff raise with weak hand + draw facing bet (PVP fold equity)")
                        # Pure bluff-raise on flop/turn only (river has no improvement potential)
                        if street in ("flop", "turn") and equity >= 0.22:
                            logger.info("V20: BLUFF-RAISE (WEAK+blocker, facing bet) spr=%.1f bet_frac=%.2f",
                                        ctx.spr, _bet_frac_fb)
                            return ("raise", 0, 0.50,
                                    "V20: Bluff-raise weak hand facing bet (PVP fold equity + blocker)")

            # V26: Controlled bluff-policy gates. These add narrowly bounded
            # bluff attempts even when the global bluff trigger missed, but only
            # in low-risk facing-bet spots and with the same tournament profile.
            if num_players <= 2 and _can_bet(allowed_actions):
                if has_strong_draw or has_combo_draw:
                    if _bluff_policy_gate_triggered(
                        ctx,
                        "weak_draw_facing_bet_freq",
                        pot,
                        to_call,
                        street,
                        my_stack=my_stack,
                        equity=equity,
                        raw_eq_needed=ctx.equity_needed or eq_needed,
                        proposed_raise=max(float(min_raise or 0), pot * 0.60),
                    ):
                        logger.info("V26: POLICY SEMI-BLUFF RAISE (WEAK+draw, facing bet) spr=%.1f", ctx.spr)
                        return ("raise", 0, 0.58,
                                "V26: policy-gated semi-bluff raise with weak hand + draw facing bet")
                elif street in ("flop", "turn") and equity >= 0.22:
                    if _bluff_policy_gate_triggered(
                        ctx,
                        "weak_blocker_flop_freq",
                        pot,
                        to_call,
                        street,
                        my_stack=my_stack,
                        equity=equity,
                        raw_eq_needed=ctx.equity_needed or eq_needed,
                        proposed_raise=max(float(min_raise or 0), pot * 0.60),
                    ):
                        logger.info("V26: POLICY BLUFF RAISE (WEAK blocker, facing bet) spr=%.1f", ctx.spr)
                        return ("raise", 0, 0.48,
                                "V26: policy-gated bluff-raise weak hand facing bet")

            # V22: Hard raw-pot-odds gate for PVP WEAK calls.
            # Root cause tbl 7145: implied-odds/balance logic called with equity
            # below the actual price, bloating the pot into a catastrophic loss.
            # Semibluff raises above may still use fold equity; calls may not.
            raw_eq_needed = ctx.equity_needed or eq_needed
            if to_call > 0 and raw_eq_needed > 0 and equity < raw_eq_needed:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.70,
                            f"V22: Fold weak hand below raw pot odds "
                            f"(EHS {equity:.2f} < needed {raw_eq_needed:.2f})")

            # Cumulative containment has priority over generic realization: once
            # a non-nutted WEAK hand has already built a pot, do not add chips
            # just because the next call is individually close.
            if to_call > 0 and _should_contain_non_nutted_investment(ctx, my_stack, to_call, cap_ratio=0.18):
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.66, f"V31: Fold weak {street} after investment containment")

            # General realization policy for marginal/no-draw calls.
            # Raw pot odds are not enough for PVP AIR/WEAK no-draw floats because
            # modeled equity often under-realizes. Robust draws remain eligible
            # for the existing implied-odds paths.
            cushion = _equity_realization_cushion(ctx, street, pot, to_call, num_players)
            if to_call > 0 and raw_eq_needed > 0 and cushion > 0:
                if equity < raw_eq_needed + cushion:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.62,
                                f"V29: Fold {strength.name.lower()} no-draw call without realization cushion "
                                f"(EHS {equity:.2f} < needed {raw_eq_needed + cushion:.2f})")

            # V30: Dominated no-draw made hands need a hard turn cap.  Top-pair
            # weak-kicker / underpair spots can have enough modeled equity to
            # clear raw pot odds, but after turn pressure they are reverse-
            # implied-odds bluff catchers rather than hands that "can improve".
            if street == "turn" and to_call > 0 and not _has_robust_draw(ctx.draws):
                if _is_dominated_no_draw_turn_hand(ctx):
                    bet_frac = to_call / pot if pot > 0 else 1.0
                    cap = _dominated_turn_call_cap(ctx, pot, to_call, my_stack)
                    if bet_frac > cap and "fold" in allowed_actions:
                        return ("fold", 0, 0.68,
                                f"V30: Fold dominated no-draw turn hand above cap "
                                f"(bet_frac={bet_frac:.2f} cap={cap:.2f})")

            # River: fold only to big bets (small bets = showdown value)
            if street == "river":
                if to_call > 0:
                    bet_frac = to_call / pot if pot > 0 else 1.0
                    # Only fold to big bets (>75% pot) or overbets
                    if bet_frac > 0.75:
                        if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.55, "PVP-V3: Fold weak river to big bet")
                    # Call small-moderate bets (showdown value)
                    elif "call" in allowed_actions:
                        if _should_contain_non_nutted_investment(ctx, my_stack, to_call, cap_ratio=0.18):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.66, "V31: Fold weak river after investment containment")
                        return ("call", int(to_call), 0.45, "PVP-V3: Call weak river (showdown value)")
                # Checked to us: check (don't bluff weak)
                if "check" in allowed_actions:
                    return ("check", 0, 0.45, "PVP-V3: Check weak hand on river")

            # Turn: call small-moderate bets, fold only to big ones without draws
            if street == "turn":
                has_draw_w = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if to_call > 0 and not has_draw_w:
                    bet_frac = to_call / pot if pot > 0 else 1.0
                    # Fold to genuine big bets (>80% pot) without draws
                    if bet_frac > 0.80:
                        if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.55, "PVP-V3: Fold weak turn to big bet (no draw)")
                    # Call moderate bets (up to 80% pot) — can improve
                    elif "call" in allowed_actions:
                        if _should_contain_non_nutted_investment(ctx, my_stack, to_call, cap_ratio=0.18):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.66, "V31: Fold weak turn after investment containment")
                        return ("call", int(to_call), 0.42, "PVP-V3: Call weak turn (can improve)")
                # With draws: always call reasonable bets
                elif to_call > 0 and has_draw_w and "call" in allowed_actions:
                    if _should_contain_non_nutted_investment(ctx, my_stack, to_call, cap_ratio=0.25):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.62, "V31: Fold weak draw turn after investment containment")
                    return ("call", int(to_call), 0.50, "PVP-V3: Call weak turn with draw")

            # Flop: only fold to huge bets without robust draws; moderate weak
            # marginal/no-draw floats are handled by the V27 realization guard.
            if street == "flop":
                has_draw_f = (
                    ctx.draws.get("flush_draw", False)
                    or ctx.draws.get("straight_draw", False)
                    or ctx.draws.get("oesd", False)
                    or ctx.draws.get("gutshot", False)
                    or ctx.draws.get("combo_draw", False)
                )
                if to_call > pot * 1.2 and not has_draw_f and equity < eq_needed * 0.70:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.50, "PVP-V3: Fold weak to huge flop bet (no draw)")
                # Call everything else — implied odds + can hit
                if to_call > 0 and "call" in allowed_actions:
                    if _should_contain_non_nutted_investment(ctx, my_stack, to_call, cap_ratio=0.22):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.60, "V31: Fold weak flop after investment containment")
                    return ("call", int(to_call), 0.40, "PVP-V3: Call weak flop (implied odds)")

        p = ctx._profile
        # V14: Read call thresholds from strategy profile (was hardcoded dead params)
        ct_base = _get_call_threshold(p, "equity.call_threshold", 0.18)
        ct_facing = _get_call_threshold(p, "decision_engine.call_threshold_facing", 0.15)

        # On river: V3 — call down MUCH lighter than before
        # Vs stations, weak showdown value (A-high, small pairs) wins often enough
        # Target: reach 80%+ WTSD by calling most river bets with weak hands
        if street == "river":
            # V3.1: Fold the absolute worst hands below call_threshold to any bet — improves WSD
            # These hands have virtually no showdown value and drag down win rate
            if equity < ct_base and to_call > 0:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.65, "V3.1: Fold trash weak hand on river (boost WSD)")
            # V3: Call any bet up to half-pot if we have 25%+ equity (showdown value)
            river_weak_call_frac = p.get("postflop.river_weak_call_pot_frac", 0.50) if p else 0.50
            if equity >= 0.25 and to_call <= pot * river_weak_call_frac:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.45, "V3: Call weak hand on river (showdown value vs station)")
            # V3: Call pot-sized bet with 35%+ equity
            if equity >= 0.35 and to_call <= pot * 1.0:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.40, "V3: Call weak hand on river (decent equity vs station)")
            # Only fold to huge overbets with very low equity
            if to_call > pot * 1.5 and equity < 0.30:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.65, "Fold weak hand to river overbet (low equity)")
            # Default: call (ultra-station style)
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.35, "V3: Call weak hand on river (station target WTSD)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.65, "Fold weak hand on river")

        # On turn: V3 — call down lighter than before
        if street == "turn":
            # V3.1/V14: Fold pure trash below call_threshold_facing to any significant bet on turn
            if equity < ct_facing and to_call > pot * 0.4:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60, "V3.1: Fold trash weak hand on turn (save chips)")
            # With strong draws: always call reasonable bets
            if has_strong_draw or has_combo_draw:
                call_equity_mult_weak = p.get("postflop.call_equity_mult_weak_draw", 0.80) if p else 0.80
                if equity >= eq_needed * call_equity_mult_weak:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.50, "Call with strong draw vs station (weak made hand)")
                # Even without great odds, call with combo draw vs station
                if has_combo_draw and to_call <= pot * 0.75:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.45, "V3: Call combo draw on turn vs station")
            # V3: Without draws — still call moderate bets (implied odds vs stations)
            if not has_strong_draw and not has_combo_draw:
                turn_weak_call_frac = p.get("postflop.turn_weak_call_pot_frac", 0.60) if p else 0.60
                if equity >= 0.20 and to_call <= pot * turn_weak_call_frac:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.40, "V3: Call weak hand on turn (implied odds vs station)")
                # Fold only to large bets on wet boards with very low equity
                if is_wet and to_call > pot * 0.8 and equity < 0.20:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.60, "Fold weak hand to big bet on wet turn")
                # Default: call vs station
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.35, "V3: Call weak hand on turn (station target)")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60, "Fold weak hand on turn")

        # FLOP: V3 — call very light vs stations (massive implied odds)
        if has_strong_draw or has_combo_draw:
            call_equity_mult_weak = p.get("postflop.call_equity_mult_weak_draw", 0.75) if p else 0.75
            if equity >= eq_needed * call_equity_mult_weak:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.50, "Call with strong draw vs station (weak made hand)")

        # V3: On flop without draws, still call small bets (stations pay off when we hit)
        tiny_bet_frac = p.get("postflop.tiny_bet_fraction", 0.4) if p else 0.4  # V3: was 0.2
        if equity >= eq_needed * 0.8 and to_call <= pot * tiny_bet_frac:
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.40, "V3: Call weak hand on flop (implied odds vs station)")

        # V11: ULTRA-LIBERAL FLOP CALL vs stations (boost WTSD from 62%→80%)
        # Stations pay off when we hit — implied odds are massive.
        # Top agents achieve WTSD 80-85% by almost never folding the flop with any equity.
        # Call any bet up to 2/3 pot if we have 18%+ equity (almost any overcard, gutshot, backdoor)
        if street == "flop" and equity >= 0.18 and to_call <= pot * 0.67:
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.35,
                        "V11: Ultra-liberal weak hand flop call (station WTSD target 80%)")

        # V11: Call moderate flop bets (pot-sized) with 25%+ equity (any pair draw, overcards)
        if street == "flop" and equity >= 0.25 and to_call <= pot * 1.0:
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.30,
                        "V11: Liberal weak hand flop call (equity + implied odds)")

        if "fold" in allowed_actions:
            return ("fold", 0, 0.65, "Fold weak hand facing bet")

    # --- AIR: V3 AGGRESSIVE — call light on early streets (implied odds + balance) ---
    # V12 KEY CHANGE: Stations call with ANY pair, so implied odds are massive.
    # When we have air (A-high, overcards), we can hit top pair and get 3 streets of value.
    # Top agents achieve WTSD 80-85% by calling very light on early streets.
    if strength == RelativeStrength.AIR:
        # === PVP MODE: Call light on flop/turn (not as loose as EVAL but still liberal) ===
        if _is_pvp_mode(ctx._profile):
            # V20: BLUFF-RAISE PATH FACING A BET (AIR — semi-bluff only)
            # Tighter than WEAK: air has no made-hand backup, so pure bluff-raise
            # facing a bet is too risky. Semi-bluff with draws only.
            # Guards: PVP, heads-up, SPR>3, bet_frac<=0.50 (tighter), draw required.
            if ctx.bluff_triggered and num_players <= 2 and _can_bet(allowed_actions):
                if ctx.spr > 3.0:
                    _bet_frac_fb = to_call / pot if pot > 0 else 1.0
                    if _bet_frac_fb <= 0.50:
                        if has_strong_draw or has_combo_draw:
                            logger.info("V20: SEMI-BLUFF RAISE (AIR+draw, facing bet) spr=%.1f bet_frac=%.2f",
                                        ctx.spr, _bet_frac_fb)
                            return ("raise", 0, 0.55,
                                    "V20: Semi-bluff raise with air + draw facing bet (PVP fold equity)")

            if num_players <= 2 and _can_bet(allowed_actions) and (has_strong_draw or has_combo_draw):
                if _bluff_policy_gate_triggered(
                    ctx,
                    "air_draw_facing_bet_freq",
                    pot,
                    to_call,
                    street,
                    my_stack=my_stack,
                    equity=equity,
                    raw_eq_needed=ctx.equity_needed or eq_needed,
                    proposed_raise=max(float(min_raise or 0), pot * 0.60),
                ):
                    logger.info("V26: POLICY SEMI-BLUFF RAISE (AIR+draw, facing bet) spr=%.1f", ctx.spr)
                    return ("raise", 0, 0.52,
                            "V26: policy-gated semi-bluff raise with air + draw facing bet")

            # V22: Hard raw-pot-odds gate for PVP AIR calls.
            # No implied-odds/balance override when the immediate call is priced
            # below raw pot odds. This specifically blocks the tbl 7145 As4s leak.
            raw_eq_needed = ctx.equity_needed or eq_needed
            if to_call > 0 and raw_eq_needed > 0 and equity < raw_eq_needed:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.85,
                            f"V22: Fold air below raw pot odds "
                            f"(EHS {equity:.2f} < needed {raw_eq_needed:.2f})")

            # General realization policy for no-draw AIR flop floats.
            # Raw pot odds alone are too optimistic for naked high-card/backdoor
            # equity; robust draws remain eligible for the existing liberal path.
            cushion = _equity_realization_cushion(ctx, street, pot, to_call, num_players)
            if to_call > 0 and raw_eq_needed > 0 and cushion > 0:
                if equity < raw_eq_needed + cushion:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.72,
                                f"V29: Fold no-draw air flop float without realization cushion "
                                f"(EHS {equity:.2f} < needed {raw_eq_needed + cushion:.2f})")

            # River: fold air facing any bet (draws dead)
            if street == "river":
                if to_call > 0:
                    # Only call tiny bets with A-high+ (blocker + occasional showdown)
                    if to_call <= pot * 0.15 and equity >= 0.20:
                        if "call" in allowed_actions:
                            return ("call", int(to_call), 0.28,
                                    "PVP-V3: Call tiny river bet with high-card air")
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.85, "PVP-V3: Fold air on river")
                if "check" in allowed_actions:
                    return ("check", 0, 0.35, "PVP-V3: Check air on river")

            # Turn: call small bets with any draw or decent equity
            if street == "turn":
                has_draw_t = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if has_draw_t and equity >= eq_needed * 0.7:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.35,
                                "PVP-V3: Call with draw + air on turn")
                # Call small bets even without draws (high-card value)
                if to_call <= pot * 0.35 and equity >= 0.18:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.25,
                                "PVP-V3: Call small turn bet with air (high-card value)")

            # Flop: VERY liberal calling — implied odds are real even vs smart bots
            if street == "flop":
                has_draw_f = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                # With any draw: call
                if has_draw_f and equity >= eq_needed * 0.65:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.32,
                                "PVP-V3: Call with draw + air on flop (implied odds)")
                # Call any bet up to half-pot with 18%+ equity (gutshot, overcards, backdoor)
                if to_call <= pot * 0.50 and equity >= 0.18:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.25,
                                "PVP-V3: Liberal air call on flop (implied odds + balance)")
                # Call pot-sized with 22%+ equity
                if to_call <= pot * 1.0 and equity >= 0.22:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.20,
                                "PVP-V3: Air call pot-sized flop (decent equity)")

        # === EVAL mode (vs stations): original V12 ultra-station logic ===
        # V14: Read call threshold from profile (was hardcoded)
        p = ctx._profile
        ct_base = _get_call_threshold(p, "equity.call_threshold", 0.18)
        ct_facing = _get_call_threshold(p, "decision_engine.call_threshold_facing", 0.15)

        # On river: always fold air facing a bet (draws are dead)
        if street == "river":
            # V12: Call small river bets with A-high or better air (blocker + showdown value)
            if to_call <= pot * 0.25 and equity >= ct_facing:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.30,
                            "V12: Call small river bet with high-card air (showdown value)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.90, "Fold air on river facing bet")

        # On turn: V12 — call light with any overcard or gutshot (implied odds)
        if street == "turn":
            # With any draw: call
            if has_strong_draw:
                if equity >= eq_needed * 0.8:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.40,
                                "V12: Call with draw + air on turn (implied odds)")
            # V14: Call small turn bets even without draws (A-high can win at showdown)
            if to_call <= pot * 0.40 and equity >= ct_facing:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.28,
                            "V12: Call small turn bet with air (high-card showdown value)")

        # On flop: V12 — VERY liberal calling (stations pay off when we hit)
        if street == "flop":
            # With any draw: call
            if has_strong_draw or has_combo_draw:
                if equity >= eq_needed * 0.7:
                    if "call" in allowed_actions:
                        return ("call", int(to_call), 0.35,
                                "V12: Call with draw + air on flop (massive implied odds)")
            # V12/V14: Call ANY bet up to half-pot with equity >= call_threshold
            # This is the key WTSD booster: we see more turns and can hit big hands
            if to_call <= pot * 0.50 and equity >= ct_base:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.25,
                            "V14: Ultra-liberal air call on flop (station implied odds, ct={:.2f})".format(ct_base))
            # V12/V14: Call pot-sized bets with 22%+ equity (gutshot + overcards)
            if to_call <= pot * 1.0 and equity >= ct_base + 0.04:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.20,
                            "V12: Liberal air call on flop (decent equity + implied odds)")

        # Against calling stations: never bluff-raise when facing a bet
        if "fold" in allowed_actions:
            return ("fold", 0, 0.90, "Fold air facing bet (no bluff vs station)")

    # Fallback: call only if equity clearly justifies it, else fold
    if "call" in allowed_actions and equity >= eq_needed * 1.05:
        return ("call", int(to_call), 0.40, "Call (fallback)")
    if "fold" in allowed_actions:
        return ("fold", 0, 0.50, "Fold (fallback)")


def _action_checked_to(
    ctx: PipelineContext,
    pot: float,
    my_stack: float,
    num_players: int,
    street: str,
    allowed_actions: list,
    is_ip: bool,
    is_wet: bool,
    is_dry: bool,
    is_paired: bool,
    is_preflop_raiser: bool,
    bluff_prob: float,
    min_raise: int,
    max_raise: int,
    bb: float,
) -> Tuple[str, int, float, str]:
    """Select action when checked to us."""
    strength = ctx.relative_strength
    has_strong_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
    has_combo_draw = ctx.draws.get("combo_draw", False)

    # --- NUTS: Always bet/raise ---
    if strength == RelativeStrength.NUTS:
        if street == "river":
            # T-OVERBET: Overbet the nuts on river vs stations
            if ctx.should_overbet and _can_bet(allowed_actions):
                return ("raise", 0, 0.95, "Overbet the nuts on river vs station")
            # Value bet the river
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.95, "Value bet the nuts on river")
            if "check" in allowed_actions:
                return ("check", 0, 0.80, "Check the nuts (can't bet)")
        # Earlier streets: bet for value
        if _can_bet(allowed_actions):
            return ("raise", 0, 0.90, "Bet the nuts for value")
        if "check" in allowed_actions:
            return ("check", 0, 0.70, "Check the nuts (can't bet)")

    # --- STRONG: Bet for value ALWAYS against stations ---
    if strength == RelativeStrength.STRONG:
        p = ctx._profile
        # Against stations: always bet strong hands.
        # If SPR < threshold, just go all-in — they call with anything.
        spr_shove_strong = p.postflop_spr_shove_strong() if p else 1.0
        if ctx.spr < spr_shove_strong * 4 and _can_shove(allowed_actions):
            return ("all_in", int(my_stack), 0.85, "All-in strong hand (low SPR vs station)")

        # Value bet top-pair+ on river when checked to
        if street == "river":
            # T-OVERBET: River overbet with strong hand (EHS > 0.80)
            if ctx.should_overbet and _can_bet(allowed_actions):
                return ("raise", 0, 0.90, "Overbet strong hand on river vs station")
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.90, "Value bet strong hand on river vs station")
            if "check" in allowed_actions:
                return ("check", 0, 0.70, "Check strong hand on river")
        # Flop/turn: bet for value
        if _can_bet(allowed_actions):
            return ("raise", 0, 0.85, "Bet strong hand for value vs station")
        if "check" in allowed_actions:
            return ("check", 0, 0.65, "Check strong hand")

    # --- MEDIUM: Value bet against stations (they call with worse) ---
    # In PVP mode: bet MORE often for fold equity (smart bots fold to aggression)
    if strength == RelativeStrength.MEDIUM:
        p = ctx._profile
        is_pvp = _is_pvp_mode(p)

        table_state = ctx._table_state or {}
        board_cards_for_pair = table_state.get("board") or table_state.get("boardCards") or []
        board_ranks_for_pair = [_card_rank_value(c) for c in board_cards_for_pair]
        board_paired_fallback = any(
            r and board_ranks_for_pair.count(r) >= 2 for r in set(board_ranks_for_pair)
        )
        if (
            (is_paired or board_paired_fallback)
            and ctx.rank_category in (RankCategory.PAIR, RankCategory.TWO_PAIR)
            and not has_combo_draw
            and not has_strong_draw
            and "check" in allowed_actions
        ):
            return ("check", 0, 0.64, "Check medium pair on paired board; avoid non-nutted pot inflation")

        if ctx.rank_category in (
            RankCategory.PAIR, RankCategory.TWO_PAIR, RankCategory.TRIPS,
            RankCategory.STRAIGHT, RankCategory.FLUSH,
            RankCategory.FULL_HOUSE, RankCategory.QUADS,
            RankCategory.STRAIGHT_FLUSH,
        ):
            if street == "river":
                if ctx.hand_equity < 0.50 and "check" in allowed_actions:
                    return ("check", 0, 0.63, "Check medium river hand below thin value equity floor")
                if ctx.should_overbet and _can_bet(allowed_actions):
                    return ("raise", 0, 0.85, "V16: Overbet made hand (TP+) on river")
                if _can_bet(allowed_actions):
                    return ("raise", 0, 0.85, "V16: Value bet made hand (TP+) on river")
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.78, "V16: Value bet made hand (TP+) for value")

        # Against stations with low SPR: shove with any medium hand
        spr_shove_medium = p.get("postflop.spr_shove_medium", 2.5) if p else 2.5
        if ctx.spr < spr_shove_medium and _can_shove(allowed_actions):
            tag = "PVP" if is_pvp else "station"
            return ("all_in", int(my_stack), 0.70, f"All-in medium hand (low SPR vs {tag})")
        
        # PVP: C-bet MORE aggressively as PFR — smart bots fold to aggression
        if is_pvp and is_preflop_raiser and street == "flop" and num_players <= 2:
            # C-bet ALL mediums on dry boards (not just some)
            if is_dry and _can_bet(allowed_actions):
                return ("raise", 0, 0.78, "PVP: Aggressive c-bet medium on dry flop (fold equity)")
            # C-bet most mediums on wet boards too (polarized range)
            if is_wet and ctx.hand_equity >= 0.45 and _can_bet(allowed_actions):
                return ("raise", 0, 0.65, "PVP: C-bet medium with equity on wet flop")

        # T-OVERBET: Range advantage c-bet (80%+ on dry boards as PFR)
        if ctx.range_advantage and street == "flop" and num_players <= 2:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.80, "Range advantage c-bet on dry flop as PFR vs station")

        # Against calling stations, bet medium hands for value on ALL streets
        # C-bet as preflop raiser ~80% on dry boards
        if is_preflop_raiser and is_dry and street == "flop" and num_players <= 2:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.75, "C-bet medium hand on dry flop as preflop raiser vs station")

        # Multi-street plan: c-bet→check→call river
        if (
            is_preflop_raiser
            and street == "turn"
            and ctx.multi_street_plan == "check→call river"
            and not is_wet
        ):
            if "check" in allowed_actions:
                return ("check", 0, 0.60, "Check-back turn per multi-street plan (c-bet→check→call river)")

        # Value bet medium hands on the river — stations call with much worse
        if street == "river" and num_players <= 3 and ctx.hand_equity >= 0.50:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.70, "Thin value bet medium hand on river vs station")
            if "check" in allowed_actions:
                return ("check", 0, 0.60, "Check medium river hand (bet unavailable)")
        if street == "river" and ctx.hand_equity < 0.50 and "check" in allowed_actions:
            return ("check", 0, 0.60, "Check medium river hand below thin value equity floor")

        # Value bet medium hands on turn — stations call with worse
        # V16: Lowered threshold from 60% to 45%. V15 was an over-correction that
        # dropped AF from 1.39 to 0.7. Top pair / overpair should ALWAYS bet turn.
        if street == "turn" and num_players <= 2 and is_ip and ctx.hand_equity >= 0.45:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.65, "V16: Value bet medium hand on turn (equity>=45%)")

        # Check-back medium hands on wet boards without draws
        if is_wet and not has_strong_draw:
            if "check" in allowed_actions:
                return ("check", 0, 0.60, "Check-back medium hand on wet board")

        # With strong draws: bet as semi-bluff (has backup equity)
        if has_combo_draw or has_strong_draw:
            if is_ip and num_players <= 2 and _can_bet(allowed_actions):
                return ("raise", 0, 0.60, "Semi-bluff bet with strong draw")

        # Bet medium hands in position on dry boards (stations call with worse)
        # V16: Lowered from 55% to 40%. V15 was an over-correction — AQo on KJ4
        # (top pair!) has ~50% equity vs a calling range and MUST bet for value.
        # The 55% threshold caused top-pair-good-kicker to fall through to check.
        if is_ip and not is_wet and ctx.hand_equity >= 0.40 and _can_bet(allowed_actions):
            return ("raise", 0, 0.65, "V16: Value bet medium hand IP dry board (equity>=40%)")

        # V16: OOP with medium hand — DON'T auto-check anymore.
        # V15's "always check OOP medium" dropped AF to 0.7. Now we bet top-pair+
        # hands even OOP (they're value hands, not showdown traps).
        if not is_ip and not is_wet and ctx.hand_equity >= 0.45 and _can_bet(allowed_actions):
            return ("raise", 0, 0.58, "V16: Value bet medium hand OOP dry board (equity>=45%)")

        # V18: Donk-bet medium hands OOP more often (AF boost!)
        # When OOP with a made hand (pair+) and checked to → DONK BET
        # Smart bots check back too much; we extract value + deny equity.
        is_pvp_ct = _is_pvp_mode(ctx._profile)
        if not is_ip and is_pvp_ct and ctx.hand_equity >= 0.35 and _can_bet(allowed_actions):
            # Made hand (pair+): donk-bet flop/turn for value
            # RankCategory is ordered strongest-to-weakest (PAIR=8,
            # HIGH_CARD=9), so pair-or-better uses <= rather than >=.
            # Keep this shared hand-category invariant independent of venue;
            # table size/effective stack are handled by the surrounding policy.
            if ctx.rank_category.value <= RankCategory.PAIR.value:
                if street in ("flop", "turn"):
                    return ("raise", 0, 0.55, "V18: Donk-bet medium made hand OOP (value)")
                if street == "river":
                    return ("raise", 0, 0.60, "V18: Donk-bet medium made hand OOP river (thin value)")

    # --- WEAK: Check mostly, only bet with draws against stations ---
    if strength == RelativeStrength.WEAK:
        # T-OVERBET: Showdown value bet (A-high 25-33% pot on dry river)
        # On dry rivers, A-high beats enough of the station's calling range
        # to justify a small value bet. They call with worse high cards and
        # small pairs that they refuse to fold.
        if ctx.should_showdown_value and _can_bet(allowed_actions):
            return ("raise", 0, 0.55, "Showdown value bet (A-high) on dry river vs station")

        # S1: Selective scare-card bluff — 60-75% pot on dry river with scare card
        # When the river completes a draw, opponents may fold medium hands.
        # Only heads-up, PFR on dry board, river scare card present.
        if ctx.scare_card_bluff and _can_bet(allowed_actions):
            bluff_size = int(pot * random.uniform(0.60, 0.75))
            bluff_size = max(min_raise, min(bluff_size, max_raise))
            return ("raise", bluff_size, 0.55,
                    "S1: Scare-card bluff with weak hand on dry river (60-75% pot)")

        # C-bet as preflop raiser on dry flop (but less often with weak hand)
        # Against stations, only c-bet if we have some equity
        if is_preflop_raiser and is_dry and street == "flop" and num_players <= 2:
            if has_strong_draw and _can_bet(allowed_actions):
                return ("raise", 0, 0.55, "C-bet with weak hand + draw on dry flop as PFR")

        # With draws: bet as semi-bluff
        if has_strong_draw and num_players <= 2:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.50, "Semi-bluff bet with draw")

        # V9: RE-ENABLE pure bluffs — top agents run 20-38% bluff.
        # Stations DO fold sometimes (especially to multi-barrel + big bets).
        # Removing all bluffs dropped us from +243 to -47. Costly mistake.
        # V9: Confidence raised to 0.70 — well clear of any suppression threshold.
        if ctx.bluff_triggered and num_players <= 2:
            if _can_bet(allowed_actions):
                logger.info("V10-DBG: TAKING BLUFF ACTION (WEAK hand, checked-to)")
                return ("raise", 0, 0.70, "Pure bluff with weak hand (bluff_triggered) [V9]")
            else:
                logger.info("V10-DBG: BLUFF BLOCKED (WEAK): raise not in allowed_actions=%s", allowed_actions)

        if "check" in allowed_actions:
            return ("check", 0, 0.75, "Check weak hand")

    # --- AIR: Check almost always vs stations (no bluffing) ---
    if strength == RelativeStrength.AIR:
        # S1: Selective scare-card bluff — 60-75% pot on dry river with scare card
        # When the river completes a draw, opponents may fold medium hands.
        # Only heads-up, PFR on dry board, river scare card present.
        if ctx.scare_card_bluff and _can_bet(allowed_actions):
            bluff_size = int(pot * random.uniform(0.60, 0.75))
            bluff_size = max(min_raise, min(bluff_size, max_raise))
            return ("raise", bluff_size, 0.45,
                    "S1: Scare-card bluff with air on dry river (60-75% pot)")

        # C-bet bluff as preflop raiser
        # VS STATIONS: skip — they don't fold (pass below)
        # VS SMART BOTS (PVP): c-bet bluff! Smart bots fold to aggression on dry boards.
        if is_preflop_raiser and street == "flop" and num_players <= 2:
            is_pvp_air = _is_pvp_mode(ctx._profile)
            if is_pvp_air and is_dry and _can_bet(allowed_actions):
                # V18: C-bet bluff air on dry flops in PVP (smart bots fold ~40-50%)
                return ("raise", 0, 0.55, "V18: PVP c-bet bluff air on dry flop (fold equity)")
            if is_pvp_air and ctx.hand_equity >= 0.20 and _can_bet(allowed_actions):
                # Even on wet boards: semi-bluff with any backdoor equity
                return ("raise", 0, 0.45, "V18: PVP c-bet semi-bluff air with equity")
            # Against stations: skip c-bet bluffs — they don't fold
            pass

        # Bet with draw backing only (semi-bluff has equity)
        if has_strong_draw and num_players <= 2:
            if _can_bet(allowed_actions):
                return ("raise", 0, 0.40, "Bet with draw backing")

        # V9: RE-ENABLE pure bluffs for air — top agents run 20-38% bluff.
        # Even vs stations, occasional bluffs on scare cards / dry boards work.
        # Removing all bluffs dropped us from +243 (40% bluff) to -47 (0% bluff).
        # V9: Confidence raised to 0.70 — well clear of any suppression threshold.
        if ctx.bluff_triggered and num_players <= 2:
            if _can_bet(allowed_actions):
                logger.info("V10-DBG: TAKING BLUFF ACTION (AIR hand, checked-to)")
                return ("raise", 0, 0.70, "Pure bluff with air (bluff_triggered) [V9]")
            else:
                logger.info("V10-DBG: BLUFF BLOCKED (AIR): raise not in allowed_actions=%s", allowed_actions)

        # No pure bluffs against stations — they call everything

        if "check" in allowed_actions:
            return ("check", 0, 0.90, "Check air (no bluff vs station)")

    # Fallback
    if "check" in allowed_actions:
        return ("check", 0, 0.50, "Check (fallback)")
    if "fold" in allowed_actions:
        return ("fold", 0, 0.50, "Fold (fallback)")


# ---------------------------------------------------------------------------
# Bet sizing (delegates to bet_sizing module)
# ---------------------------------------------------------------------------

def _stage_bet_sizing(
    ctx: PipelineContext,
    action: str,
    pot: float,
    current_bet: float,
    my_stack: float,
    street: str,
    min_raise: int,
    max_raise: int,
    bb: float,
    num_players: int,
    position_str: str = "MP",   # T2: pass real position for position-aware sizing
) -> int:
    """Stage 7: Choose bet size using the bet_sizing module."""
    if action == "all_in":
        return int(my_stack)

    # Build situation dict for bet_sizing.choose_size
    is_bluff = ctx.bluff_triggered and ctx.relative_strength in (RelativeStrength.WEAK, RelativeStrength.AIR)
    # V3.2: Include MEDIUM in value sizing — we bet medium hands for value vs stations
    is_value = ctx.relative_strength in (RelativeStrength.NUTS, RelativeStrength.STRONG, RelativeStrength.MEDIUM)
    is_cbet = ctx.is_preflop_raiser and street == "flop" and ctx.is_checked_to
    is_blocking = ctx.relative_strength == RelativeStrength.MEDIUM and not is_value

    board_tex = ctx.board_texture
    texture_str = "dry"
    if board_tex:
        if board_tex.wetness in (Wetness.WET, Wetness.EXTREMELY_WET):
            texture_str = "wet"

    situation = {
        "street": street,
        "pot_size": pot,
        "hand_strength": ctx.hand_equity,  # V3.2: was ctx.hand_score — use MC equity for sizing
        "board_texture": texture_str,
        "spr": ctx.spr,
        "is_bluff": is_bluff,
        "is_value": is_value,
        "is_cbet": is_cbet,
        "is_blocking": is_blocking,
        "num_opponents": num_players - 1,
        "bb": bb,
        "position": position_str,  # T2: use real position for position-aware sizing
        "invested_ratio": 0.0,  # simplified
        # T-OVERBET flags
        "is_overbet": ctx.should_overbet,
        "is_showdown_value": ctx.should_showdown_value,
        "range_advantage": ctx.range_advantage,
    }

    size = choose_size(situation, min_raise, max_raise, profile=ctx._profile)
    return size


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_call_threshold(profile: Any, key: str, default: float) -> float:
    """Read a call threshold from the strategy profile.

    V14 CRITICAL FIX: Previously, postflop.py used entirely hardcoded equity
    thresholds (0.18, 0.15, 0.25, etc.) for call/fold decisions.
    The strategy_profile.yaml values for equity.call_threshold (0.18) and
    decision_engine.call_threshold_facing (0.15) were DEAD PARAMETERS —
    adjusted by introspect.py but never read by the decision logic.

    This helper wires the profile into the decision pipeline so introspect
    adjustments actually affect bot behavior.
    """
    if profile is not None:
        try:
            val = profile.get(key, default)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        except Exception as e:
            logger.debug("profile_float fallback: %s", e)
    return default


def _bluff_probability(street: str, num_players: int, is_wet: bool,
                       profile: Any = None,
                       opponent_type: Any = None) -> float:
    """Calculate bluff probability based on context.

    Uses profile.postflop_bluff_prob() when available, otherwise falls back
    to the near-zero station-adjusted heuristic.

    T3: Applies small opponent-type-dependent additive modifier in [-0.05, +0.05].
    Enforces a minimum bluff floor of 5% (0.05) regardless of opponent type.
    V9 proved that 0% bluff vs stations drove +243 → -47 bb/100 regression.

    Args:
        street: Current street ("flop", "turn", "river").
        num_players: Number of active players.
        is_wet: Whether board texture is wet.
        profile: StrategyProfile for base probability lookup.
        opponent_type: T3 — OpponentType enum or string name for
            type-aware bluff modifier.

    Returns:
        Bluff probability in [0.05, 1.0] range (floor at 5%).
    """
    # V22: no universal bluff floor. Multiway, wet boards, and river air spots
    # are exactly where the prior 5% floor leaks chips; keep the floor only for
    # heads-up dry flop/turn spots where fold equity can exist.
    BLUFF_FLOOR = 0.05

    if profile is not None:
        heads_up = num_players <= 2
        prob = profile.postflop_bluff_prob(
            heads_up=heads_up, is_wet=is_wet,
            is_river=(street == "river"),
        )
        # Multiway or wet: zero bluffing — no reliable fold equity.
        if num_players >= 3 or is_wet:
            return 0.00

        # T3: Apply opponent-type bluff modifier
        if opponent_type is not None:
            opp_mod = _get_opponent_bluff_modifier(opponent_type, profile)
            prob += opp_mod

        # River: no bluff floor; river air has no cards to improve.
        if street == "river":
            return min(1.0, max(0.0, prob))

        # T3: Enforce bluff floor only on heads-up dry flop/turn spots.
        return max(BLUFF_FLOOR, min(1.0, prob))

    # Fallback heuristic (station-adjusted, near-zero)
    base = 0.02
    street_mult = {"flop": 1.5, "turn": 0.8, "river": 0.2}
    base *= street_mult.get(street, 1.0)
    if num_players >= 3:
        return 0.00
    if is_wet:
        return 0.00
    if street == "river":
        return min(1.0, max(0.0, base))
    return max(BLUFF_FLOOR, min(1.0, base))


# T3: Opponent-type bluff modifiers (ADDITIVE to base bluff probability)
# All values in [-0.05, +0.05] range — these are nudges, not overhauls.
_T3_DEFAULT_BLUFF_MODIFIERS = {
    "CALLING_STATION": -0.02,   # Bluff less vs stations (but floor at 5%!)
    "ROCK":            +0.03,   # Bluff more vs rocks — they fold too much
    "MANIAC":          -0.04,   # Bluff much less vs maniacs — they call light
    "TAG":             +0.00,   # Balanced baseline
    "LAG":             -0.01,   # Slightly less vs LAGs — they play back
    "UNKNOWN":         +0.00,   # No data — baseline
}


def _get_opponent_bluff_modifier(opponent_type: Any, profile: Any = None) -> float:
    """Get the T3 bluff frequency modifier for an opponent type.

    Reads from profile's opponent_type_modifiers.bluff.* section first,
    falls back to built-in defaults. All values clamped to [-0.05, +0.05].

    Args:
        opponent_type: OpponentType enum or string name.
        profile: StrategyProfile for custom modifier lookup.

    Returns:
        Additive modifier in [-0.05, +0.05].
    """
    # Convert to uppercase string key
    try:
        type_name = getattr(opponent_type, 'name', str(opponent_type))
        type_name = str(type_name).upper()
    except Exception:
        type_name = str(opponent_type).upper()

    # Try profile first (T3 YAML config)
    if profile is not None:
        try:
            profile_mods = profile.get("opponent_type_modifiers.bluff", None)
            if isinstance(profile_mods, dict) and type_name in profile_mods:
                val = float(profile_mods[type_name])
                return max(-0.05, min(0.05, val))
        except Exception:
            pass

    # Fall back to built-in defaults
    return _T3_DEFAULT_BLUFF_MODIFIERS.get(type_name, 0.0)


def _get_opponent_sizing_modifier(opponent_type: Any, profile: Any = None) -> float:
    """Get the T3 bet sizing multiplier modifier for an opponent type.

    Returns a MULTIPLICATIVE modifier (1.0 = no change) for value bet sizing.
    Reads from profile's opponent_type_modifiers.sizing.* section first,
    falls back to built-in defaults. All values clamped to [0.95, 1.05].

    Args:
        opponent_type: OpponentType enum or string name.
        profile: StrategyProfile for custom modifier lookup.

    Returns:
        Multiplicative sizing modifier in [0.95, 1.05].
    """
    # Convert to uppercase string key
    try:
        type_name = getattr(opponent_type, 'name', str(opponent_type))
        type_name = str(type_name).upper()
    except Exception:
        type_name = str(opponent_type).upper()

    # Try profile first (T3 YAML config)
    if profile is not None:
        try:
            profile_mods = profile.get("opponent_type_modifiers.sizing", None)
            if isinstance(profile_mods, dict) and type_name in profile_mods:
                val = float(profile_mods[type_name])
                return max(0.95, min(1.05, val))
        except Exception:
            pass

    # Built-in defaults for sizing (MULTIPLICATIVE, range [0.95, 1.05])
    _T3_DEFAULT_SIZING_MODIFIERS = {
        "CALLING_STATION": 1.04,   # Bigger value bets — stations call with worse
        "ROCK":            0.97,   # Smaller — rocks only continue strong
        "MANIAC":          1.02,   # Slightly bigger — maniacs pay off light
        "TAG":             1.00,   # Balanced baseline
        "LAG":             1.01,   # Slightly bigger
        "UNKNOWN":         1.00,   # No data — baseline
    }
    return _T3_DEFAULT_SIZING_MODIFIERS.get(type_name, 1.00)


def _validate_action(action: str, allowed_actions: list, current_bet: float) -> str:
    """Ensure the chosen action is legal. Fallback to safe defaults."""
    if action in allowed_actions:
        return action

    # Action not allowed — find a legal fallback
    if action == "raise" and _can_shove(allowed_actions):
        return "all_in"
    if action == "raise" and "call" in allowed_actions:
        return "call"
    if action == "call" and current_bet == 0 and "check" in allowed_actions:
        return "check"
    if action == "check" and "check" not in allowed_actions and "fold" in allowed_actions:
        # We wanted to check but can only fold (shouldn't happen normally)
        return "fold"

    # Ultimate fallback
    if current_bet == 0 and "check" in allowed_actions:
        return "check"
    if current_bet > 0 and "fold" in allowed_actions:
        return "fold"
    if "fold" in allowed_actions:
        return "fold"

    return action  # last resort


# ---------------------------------------------------------------------------
# Convenience: build table_state from common inputs
# ---------------------------------------------------------------------------

def make_table_state(
    hole_cards: list,
    board: list,
    pot: float,
    current_bet: float = 0,
    my_stack: float = 1000,
    position: str = "MP",
    num_players: int = 2,
    street: str = "flop",
    allowed_actions: list = None,
    is_preflop_raiser: bool = False,
    bb: float = 10,
    opponents_aggressive: bool = False,
) -> Dict[str, Any]:
    """Build a table_state dict from common inputs.

    Computes min_raise and max_raise automatically if not provided.
    """
    if allowed_actions is None:
        if current_bet > 0:
            allowed_actions = ["fold", "call", "raise", "all_in"]
        else:
            allowed_actions = ["check", "raise", "all_in"]

    min_raise = max(int(bb * 2), int(current_bet * 2)) if current_bet > 0 else int(bb * 2)
    max_raise = int(my_stack)

    return {
        "hole_cards": hole_cards,
        "board": board,
        "pot": pot,
        "current_bet": current_bet,
        "my_stack": my_stack,
        "position": position,
        "num_players": num_players,
        "street": street,
        "allowed_actions": allowed_actions,
        "is_preflop_raiser": is_preflop_raiser,
        "bb": bb,
        "min_raise": min_raise,
        "max_raise": max_raise,
        "opponents_aggressive": opponents_aggressive,
    }
