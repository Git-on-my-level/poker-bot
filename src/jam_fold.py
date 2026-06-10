"""Jam-or-fold decision mode for low SPR situations.

When SPR < 3, the correct strategy against calling stations is binary:
  - If EHS (Estimated Hand Strength) > jam_threshold → JAM (all-in)
  - Otherwise → FOLD (or check if no bet to call)

No intermediate sizing. This eliminates the biggest strategic gap:
  - Small raises at low SPR get called by stations and we're committed
    with marginal hands
  - Checking allows free cards that beat us
  - Jamming maximizes fold equity (small vs stations) and value (big hands)

T1: SPR-Aware Jam Thresholds (variance reduction)
--------------------------------------------------
Committee-reviewed nudges — slight tightening to reduce variance while
preserving correct jam/fold decisions for TPGK+ hands at ultra-low SPR.

Original proposal had WRONG numbers (assumed non-existent YAML keys).
These are the CORRECTED targets from committee review:

Thresholds (T1-adjusted):
  - SPR < spr_ultra_low (default 2.0): jam_threshold = 0.57
    Previously 0.55. Nudged up to 0.57 (midpoint of 0.56–0.58 range).
    Rationale: 0.55 was too loose — jammed too many marginal hands into
    stations that never fold. 0.65 would be too tight (folds TPGK).
    0.57 is the sweet spot: still jams top-pair-good-kicker+ but folds
    pure bluff-catchers that have ~50-55% equity vs station ranges.
  - SPR < spr_threshold (default 3.0): jam_threshold = 0.58
    Previously 0.60. Tightened by 0.02 for modest variance reduction.
    Rationale: At SPR 2-3 we're committed with strong hands but can
    safely fold medium-strength hands (second pair, weak top pair) rather
    than bloating the pot and getting shown down.
  - SPR >= 3.0: jam-or-fold does NOT apply (use normal postflop pipeline)

Against calling stations (WTSD 91%+), jam_threshold is further lowered
by station_threshold_modifier (-0.03 default) because stations call wider,
meaning we need less equity to get all-in profitably.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.hand_eval import HandEvaluator, HandTier, RankCategory

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class JamFoldConfig:
    """Configuration for jam-or-fold decisions.

    T1 (SPR-Aware Jam Thresholds): Default values below are the
    committee-corrected targets for variance reduction. These replace
    the original defaults (0.55 ultra-low, 0.60 normal) with slightly
    tighter thresholds that reduce variance without folding TPGK.
    """
    # SPR thresholds
    spr_threshold: float = 3.0       # activate jam-or-fold when SPR < this
    spr_ultra_low: float = 2.0       # ultra-low SPR zone (lower threshold)

    # Jam thresholds (EHS = estimated hand strength / equity)
    # T1-adjusted: see module docstring for committee rationale
    jam_threshold_default: float = 0.58   # EHS threshold for SPR 1.5–3.0
                                          # was 0.60 → 0.58 (-0.02 variance reduction)
    jam_threshold_ultra_low: float = 0.57  # EHS threshold for SPR < spr_ultra_low
                                           # was 0.55 → 0.57 (+0.02, midpoint of 0.56-0.58)

    # Station adjustment: lower threshold since stations call wider,
    # meaning we get more value when we jam good hands
    station_threshold_modifier: float = -0.03  # lower by 3% vs stations

    # Minimum equity to call a bet (even if not jamming)
    # At low SPR we're priced in more often
    call_equity_spr_under_2: float = 0.40
    call_equity_spr_under_3: float = 0.45

    # Draw boost: combo draws add this to effective EHS for jam decision
    combo_draw_boost: float = 0.10
    strong_draw_boost: float = 0.05

    # Whether to allow calling (instead of binary jam/fold) with draws
    allow_draw_call: bool = True

    # Number of Monte Carlo simulations for equity estimation
    mc_simulations: int = 200

    @classmethod
    def from_profile(cls, profile: Any) -> "JamFoldConfig":
        """Build a JamFoldConfig from a StrategyProfile instance.

        Reads jam_fold.* keys from the profile, falling back to T1-adjusted
        dataclass defaults when a key is absent.  Fallbacks use the
        committee-corrected targets (0.57 ultra-low, 0.58 normal).
        """
        if profile is None:
            return cls()
        return cls(
            spr_threshold=profile.get("jam_fold.spr_threshold", 3.0),
            spr_ultra_low=profile.get("jam_fold.spr_ultra_low", 2.0),
            jam_threshold_default=profile.get("jam_fold.jam_threshold_default", 0.58),
            jam_threshold_ultra_low=profile.get("jam_fold.jam_threshold_ultra_low", 0.57),
            station_threshold_modifier=profile.get("jam_fold.station_threshold_modifier", -0.03),
            call_equity_spr_under_2=profile.get("jam_fold.call_equity_spr_under_2", 0.40),
            call_equity_spr_under_3=profile.get("jam_fold.call_equity_spr_under_3", 0.45),
            combo_draw_boost=profile.get("jam_fold.combo_draw_boost", 0.10),
            strong_draw_boost=profile.get("jam_fold.strong_draw_boost", 0.05),
            allow_draw_call=profile.get("jam_fold.allow_draw_call", True),
            mc_simulations=profile.get("jam_fold.mc_simulations", 200),
        )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class JamFoldDecision:
    """Result of jam-or-fold analysis."""
    should_jam: bool           # True = jam (all-in), False = fold/check
    effective_ehs: float       # EHS after adjustments
    jam_threshold: float       # threshold that was used
    spr: float                 # SPR of the situation
    reason: str                # human-readable explanation
    action: str                # "all_in", "fold", "check", or "call"
    amount: int = 0            # bet amount (0 for fold/check, stack for jam)
    confidence: float = 0.0    # decision confidence 0-1


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

_evaluator = HandEvaluator()


def compute_spr(my_stack: float, pot: float) -> float:
    """Compute Stack-to-Pot Ratio."""
    if pot <= 0:
        return float("inf")
    return my_stack / pot


def is_jam_fold_zone(spr: float, config: Optional[JamFoldConfig] = None) -> bool:
    """Return True if the SPR is in the jam-or-fold zone (< 3)."""
    cfg = config or JamFoldConfig()
    return spr < cfg.spr_threshold


def compute_jam_threshold(
    spr: float,
    is_station: bool = False,
    config: Optional[JamFoldConfig] = None,
) -> float:
    """Compute the jam threshold based on SPR and opponent type.

    Args:
        spr: Current Stack-to-Pot Ratio.
        is_station: True if opponent is a calling station (WTSD 91%+).
        config: Optional configuration override.

    Returns:
        The EHS threshold above which we jam.
    """
    cfg = config or JamFoldConfig()

    if spr < cfg.spr_ultra_low:
        threshold = cfg.jam_threshold_ultra_low
    else:
        threshold = cfg.jam_threshold_default

    # Station adjustment: lower threshold since stations pay off more
    if is_station:
        threshold += cfg.station_threshold_modifier

    return max(0.0, threshold)


def estimate_ehs(
    hole_cards: List[str],
    board: List[str],
    num_opponents: int = 1,
    simulations: int = 200,
) -> float:
    """Estimate hand strength (EHS) via Monte Carlo simulation.

    This wraps HandEvaluator.estimate_equity for the jam-or-fold module.
    """
    if not hole_cards or len(hole_cards) < 2:
        return 0.0

    return _evaluator.estimate_equity(
        hole_cards, board,
        num_opponents=max(1, num_opponents),
        simulations=simulations,
    )


def adjust_ehs_for_draws(
    base_ehs: float,
    draws: Any,
    config: Optional[JamFoldConfig] = None,
) -> float:
    """Boost effective EHS for strong draws.

    At low SPR, strong draws have immense value because:
    - They have good equity even when called
    - Fold equity from the jam adds to their EV

    Args:
        draws: Either a Draws dataclass or a dict with draw info.
    """
    cfg = config or JamFoldConfig()
    adjusted = base_ehs

    # Support both Draws dataclass and dict
    if hasattr(draws, "combo_draw"):
        has_combo = draws.combo_draw
        has_flush = draws.flush_draw
        has_straight = draws.straight_draw if hasattr(draws, "straight_draw") else (draws.oesd or draws.gutshot)
    elif isinstance(draws, dict):
        has_combo = draws.get("combo_draw", False)
        has_flush = draws.get("flush_draw", False)
        has_straight = draws.get("straight_draw", False)
    else:
        return adjusted

    if has_combo:
        adjusted += cfg.combo_draw_boost
    elif has_flush or has_straight:
        adjusted += cfg.strong_draw_boost

    return min(1.0, adjusted)


def _has_draw(draws: Any, attr: str) -> bool:
    """Get a draw attribute from either a Draws dataclass or dict."""
    if hasattr(draws, attr):
        return bool(getattr(draws, attr))
    if isinstance(draws, dict):
        return bool(draws.get(attr, False))
    return False


def jam_or_fold(
    table_state: Dict[str, Any],
    is_station: bool = True,
    config: Optional[JamFoldConfig] = None,
) -> JamFoldDecision:
    """Make a jam-or-fold decision for low SPR situations.

    This is the main entry point. It should be called ONLY when
    SPR < 3 (checked by the decision engine before calling).

    Args:
        table_state: Dict with keys:
            - hole_cards: list of 2 card strings
            - board: list of community card strings
            - pot: current pot size
            - to_call: amount needed to call (0 if checked to)
            - current_bet: highest bet on table
            - my_stack: our remaining stack
            - max_raise: maximum raise amount (stack cap)
            - num_players: number of active players
            - allowed_actions: list of allowed action strings
        is_station: True if opponent is a calling station.
        config: Optional configuration override.

    Returns:
        JamFoldDecision with action, amount, and reasoning.
    """
    cfg = config or JamFoldConfig()

    # Extract state
    hole_cards = table_state.get("hole_cards", [])
    board = table_state.get("board", [])
    pot = float(table_state.get("pot", 0))
    to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)))
    current_bet = float(table_state.get("current_bet", 0))
    my_stack = float(table_state.get("my_stack", 1000))
    max_raise = int(table_state.get("max_raise", int(my_stack)))
    num_players = int(table_state.get("num_players", 2))
    allowed_actions = table_state.get(
        "allowed_actions", ["fold", "check", "call", "raise", "all-in"]
    )
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)

    # Compute SPR
    spr = compute_spr(my_stack, pot)

    # Compute jam threshold
    jam_threshold = compute_jam_threshold(spr, is_station, cfg)

    # Estimate hand strength
    ehs = estimate_ehs(
        hole_cards, board,
        num_opponents=max(1, num_players - 1),
        simulations=cfg.mc_simulations,
    )

    # Detect draws for adjustment
    draws = None
    if hole_cards and len(hole_cards) >= 2 and board and len(board) >= 3:
        draws = _evaluator.detect_draws(hole_cards, board)

    # Adjust EHS for draws
    effective_ehs = adjust_ehs_for_draws(ehs, draws, cfg)

    # Get hand tier for reasoning
    hand_tier = HandTier.TRASH
    if hole_cards and len(hole_cards) >= 2:
        hand_tier = _evaluator.classify_hand_tier(hole_cards, board)

    # --- Decision logic ---
    facing_bet = to_call > 0

    if effective_ehs >= jam_threshold:
        # JAM — hand is strong enough
        # Check if all-in is available
        if "all_in" in allowed_lower or "all-in" in allowed_actions:
            action = "all_in"
            amount = max_raise
            confidence = min(1.0, 0.6 + (effective_ehs - jam_threshold) * 2.0)
            reason = f"JAM: EHS {effective_ehs:.2f} >= {jam_threshold:.2f} (SPR {spr:.1f})"
            if _has_draw(draws, "combo_draw"):
                reason += " +combo draw"
            elif _has_draw(draws, "flush_draw") or _has_draw(draws, "straight_draw"):
                reason += " +draw"
            return JamFoldDecision(
                should_jam=True,
                effective_ehs=effective_ehs,
                jam_threshold=jam_threshold,
                spr=spr,
                reason=reason,
                action=action,
                amount=amount,
                confidence=round(confidence, 3),
            )
        elif "raise" in allowed_lower:
            # Can't all-in but can raise — jam as much as possible
            action = "raise"
            amount = max_raise
            confidence = min(1.0, 0.5 + (effective_ehs - jam_threshold) * 2.0)
            reason = f"JAM (raise max): EHS {effective_ehs:.2f} >= {jam_threshold:.2f} (SPR {spr:.1f})"
            return JamFoldDecision(
                should_jam=True,
                effective_ehs=effective_ehs,
                jam_threshold=jam_threshold,
                spr=spr,
                reason=reason,
                action=action,
                amount=amount,
                confidence=round(confidence, 3),
            )
        elif "call" in allowed_lower and facing_bet:
            # Can't raise, but hand is good — call
            action = "call"
            amount = int(to_call)
            confidence = 0.6
            reason = f"CALL (can't jam): EHS {effective_ehs:.2f} >= {jam_threshold:.2f} (SPR {spr:.1f})"
            return JamFoldDecision(
                should_jam=True,  # wanted to jam but couldn't
                effective_ehs=effective_ehs,
                jam_threshold=jam_threshold,
                spr=spr,
                reason=reason,
                action=action,
                amount=amount,
                confidence=round(confidence, 3),
            )
        elif "check" in allowed_lower:
            # Not facing a bet, hand is good — check (can't jam with no bet)
            # Actually at low SPR we should bet/jam as the aggressor
            # But if no raise is available, check is forced
            action = "check"
            amount = 0
            confidence = 0.5
            reason = f"CHECK (no jam available): EHS {effective_ehs:.2f} >= {jam_threshold:.2f}"
            return JamFoldDecision(
                should_jam=True,  # wanted to jam
                effective_ehs=effective_ehs,
                jam_threshold=jam_threshold,
                spr=spr,
                reason=reason,
                action=action,
                amount=amount,
                confidence=round(confidence, 3),
            )

    # --- Below jam threshold ---
    # Special case: strong draws at low SPR
    has_strong_draw = _has_draw(draws, "flush_draw") or _has_draw(draws, "straight_draw")
    has_combo_draw = _has_draw(draws, "combo_draw")

    if has_combo_draw and cfg.allow_draw_call and facing_bet:
        # Combo draws have ~50%+ equity even vs strong ranges
        # At low SPR, calling with combo draws is profitable
        call_equity = cfg.call_equity_spr_under_2 if spr < 2 else cfg.call_equity_spr_under_3
        if effective_ehs >= call_equity:
            if "call" in allowed_lower:
                action = "call"
                amount = int(to_call)
                confidence = 0.55
                reason = f"CALL combo draw: EHS {effective_ehs:.2f} (SPR {spr:.1f})"
                return JamFoldDecision(
                    should_jam=False,
                    effective_ehs=effective_ehs,
                    jam_threshold=jam_threshold,
                    spr=spr,
                    reason=reason,
                    action=action,
                    amount=amount,
                    confidence=round(confidence, 3),
                )

    if has_strong_draw and cfg.allow_draw_call and facing_bet:
        # Strong draws (flush or OESD) have decent equity
        call_equity = cfg.call_equity_spr_under_2 if spr < 2 else cfg.call_equity_spr_under_3
        if effective_ehs >= call_equity and to_call <= pot * 0.5:
            if "call" in allowed_lower:
                action = "call"
                amount = int(to_call)
                confidence = 0.50
                reason = f"CALL strong draw: EHS {effective_ehs:.2f} (SPR {spr:.1f})"
                return JamFoldDecision(
                    should_jam=False,
                    effective_ehs=effective_ehs,
                    jam_threshold=jam_threshold,
                    spr=spr,
                    reason=reason,
                    action=action,
                    amount=amount,
                    confidence=round(confidence, 3),
                )

    # FOLD or CHECK (below threshold, no draw justification)
    if facing_bet:
        action = "fold"
        amount = 0
        confidence = 0.7 + (jam_threshold - effective_ehs) * 0.5
        confidence = min(0.95, confidence)
        reason = f"FOLD: EHS {effective_ehs:.2f} < {jam_threshold:.2f} (SPR {spr:.1f})"
    else:
        # Checked to us — check back (don't bet marginal hands at low SPR)
        action = "check"
        amount = 0
        confidence = 0.6
        reason = f"CHECK: EHS {effective_ehs:.2f} < {jam_threshold:.2f} (SPR {spr:.1f})"

    return JamFoldDecision(
        should_jam=False,
        effective_ehs=effective_ehs,
        jam_threshold=jam_threshold,
        spr=spr,
        reason=reason,
        action=action,
        amount=amount,
        confidence=round(confidence, 3),
    )
