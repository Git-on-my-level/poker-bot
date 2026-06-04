"""
Pot odds, equity thresholds, implied odds, and SPR calculations
for No-Limit Texas Hold'em.

All monetary values are in the same unit (big blinds, chips, dollars —
caller decides). Functions are pure math; no side effects.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class Commitment(Enum):
    COMMITTED = "committed"
    NOT_COMMITTED = "not_committed"
    MARGINAL = "marginal"


# ---------------------------------------------------------------------------
# Core pot odds
# ---------------------------------------------------------------------------

def calculate_pot_odds(pot: float, to_call: float) -> float:
    """Return pot-odds ratio (pot / to_call).

    Example: pot=300, to_call=100 → 3.0 (i.e. "3:1").
    A 3:1 ratio means you need ≥25% equity to call profitably.

    Raises:
        ValueError: If to_call is zero (nothing to call).
    """
    if to_call <= 0:
        raise ValueError(f"to_call must be positive, got {to_call}")
    return pot / to_call


def equity_needed(pot: float, to_call: float) -> float:
    """Minimum equity (0-1) required for a break-even call.

    Formula: to_call / (pot + to_call)

    Example: pot=300, to_call=100 → 100/400 = 0.25 (25%).
    """
    if to_call <= 0:
        raise ValueError(f"to_call must be positive, got {to_call}")
    if pot < 0:
        raise ValueError(f"pot must be non-negative, got {pot}")
    return to_call / (pot + to_call)


# ---------------------------------------------------------------------------
# Implied odds
# ---------------------------------------------------------------------------

def implied_odds_adjustment(
    equity_needed_base: float,
    effective_stack: float,
    pot: float,
    estimated_winnings_when_hit: float,
) -> float:
    """Adjust equity needed for implied odds.

    When you expect to win additional money on later streets when you hit,
    the effective equity needed decreases.

    Args:
        equity_needed_base: Raw equity needed (from equity_needed()).
        effective_stack: Remaining stack behind (both players).
        pot: Current pot size.
        estimated_winnings_when_hit: Expected additional winnings when you hit.

    Returns:
        Adjusted (lower) equity needed, clamped to [0, 1].

    The adjustment reduces equity_needed proportionally to how much
    extra you expect to win relative to what you must call now.
    """
    if effective_stack <= 0:
        return equity_needed_base

    if estimated_winnings_when_hit <= 0:
        return equity_needed_base

    # Implied odds ratio: extra winnings relative to current call cost
    # The more you expect to win when you hit, the less raw equity you need
    # We use a conservative model: adjust by the ratio of implied-to-direct odds
    to_call_implied = pot  # what's already in the pot
    total_effective_pot = pot + estimated_winnings_when_hit

    # Recalculate equity with the implied future winnings added to the pot
    # equity = to_call / (total_pot + to_call) but we derive it from base
    # More directly: if we add estimated_winnings to the "reward" side,
    # the effective equity needed drops.
    #
    # Simple model: scale equity_needed by pot / (pot + estimated_winnings)
    # This is a conservative adjustment — it doesn't assume you always get paid.
    adjustment_factor = pot / (pot + estimated_winnings_when_hit)
    adjusted = equity_needed_base * adjustment_factor

    return max(0.0, min(1.0, adjusted))


# ---------------------------------------------------------------------------
# SPR (Stack-to-Pot Ratio)
# ---------------------------------------------------------------------------

def calculate_spr(effective_stack: float, pot: float) -> float:
    """Calculate Stack-to-Pot Ratio.

    SPR = effective_stack / pot

    Args:
        effective_stack: Smallest stack remaining among active players.
        pot: Current pot size.

    Returns:
        SPR value. Returns float('inf') if pot is 0.
    """
    if pot <= 0:
        return float("inf")
    return effective_stack / pot


def spr_commitment_threshold(spr: float, hand_strength: float,
                             profile: Any = None) -> Commitment:
    """Determine commitment level based on SPR and hand strength.

    General guidelines:
    - SPR 0-6: "committed" zone — top pair or better is usually good
    - SPR 6-13: "marginal" zone — need strong hands to commit
    - SPR 13+: "not committed" — need very strong hands (2pair+)

    hand_strength is a 0-1 score from hand evaluation:
      - ~0.5: one pair (weak)
      - ~0.65: top pair good kicker
      - ~0.75: two pair
      - ~0.85: trips / set
      - ~0.90: straight / flush
      - ~0.95: full house+

    Thresholds can be overridden via profile when provided.
    """
    if spr < 0:
        raise ValueError(f"SPR must be non-negative, got {spr}")
    if not (0.0 <= hand_strength <= 1.0):
        raise ValueError(f"hand_strength must be 0-1, got {hand_strength}")

    # Read thresholds from profile when available
    if profile:
        spr_low = profile.spr_low_threshold()
        spr_high = profile.spr_high_threshold()
        committed_strength_low = profile.spr_committed_strength()
        marginal_strength_low = profile.spr_marginal_strength()
        committed_strength_mid = profile.spr_uncommitted_strength()
        marginal_strength_mid = profile.get("spr.marginal_strength_mid", 0.60)
        committed_strength_high = profile.get("spr.committed_strength_high", 0.85)
        marginal_strength_high = profile.get("spr.marginal_strength_high", 0.70)
    else:
        spr_low, spr_high = 6.0, 13.0
        committed_strength_low, marginal_strength_low = 0.50, 0.35
        committed_strength_mid, marginal_strength_mid = 0.75, 0.60
        committed_strength_high, marginal_strength_high = 0.85, 0.70

    # Low SPR: committed with even moderate hands
    if spr <= spr_low:
        if hand_strength >= committed_strength_low:
            return Commitment.COMMITTED
        elif hand_strength >= marginal_strength_low:
            return Commitment.MARGINAL
        else:
            return Commitment.NOT_COMMITTED

    # Medium SPR: need stronger hands
    if spr <= spr_high:
        if hand_strength >= committed_strength_mid:
            return Commitment.COMMITTED
        elif hand_strength >= marginal_strength_mid:
            return Commitment.MARGINAL
        else:
            return Commitment.NOT_COMMITTED

    # High SPR: need very strong hands
    if hand_strength >= committed_strength_high:
        return Commitment.COMMITTED
    elif hand_strength >= marginal_strength_high:
        return Commitment.MARGINAL
    else:
        return Commitment.NOT_COMMITTED
