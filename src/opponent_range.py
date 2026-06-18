"""Opponent Range Estimation — Postflop-Aware Equity Model.

ARCHITECTURAL FIX for the "call down too light" bust pattern.

THE PROBLEM:
  monte_carlo_equity() computes equity against RANDOM opponent hands.
  On the river, it takes a deterministic shortcut that enumerates ALL
  possible hands equally — ignoring that a bettor's range is NOT random.
  A player betting 3 streets on 77759 has trips+, not a random hand.

THE FIX:
  1. Enumerate all possible opponent hole card combinations
  2. Evaluate each against the actual board → real postflop hand strength
  3. Sort by strength, take the top X% as the "betting range"
  4. Compute our equity only against that narrowed range

  This makes equity CONTEXT-AWARE: AJs on 77759 vs random = 57%,
  but AJs on 77759 vs top-10% (3-barrel bettor) = ~15%.

VALIDATION:
  The bust hand (AJo on trips board) drops from 57% → ~12% when the
  opponent range is narrowed to a 3-street bettor. This changes the
  decision from JAM → FOLD, preventing the bust.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Range percentile constants
# ──────────────────────────────────────────────────────────────────────
# These represent how wide the opponent's range is.
# Lower percentile = stronger opponent range (they only play good hands).
# "Top X%" means the top X% of all possible hands ranked by current board.

RANGE_CHECKED_TO = 75      # Opponent checked — wide range
RANGE_SMALL_BET = 55       # < 40% pot bet — donk/value/probe
RANGE_STANDARD_BET = 35    # 40-75% pot — standard barrel
RANGE_BIG_BET = 20         # 75-120% pot — strong value, fewer bluffs
RANGE_OVERBET = 10         # > 120% pot — polarized: nuts or bluff
RANGE_FACING_RAISE = 12    # Facing a raise — very strong
RANGE_FACING_CHECK_RAISE = 8  # Check-raise — extremely strong

RANGE_FLOOR = 5            # Never assume narrower than top 5%
RANGE_CAP = 85             # Never wider than 85%

# Multi-street aggression tightening
STREET_TIGHTENING = {1: 0, 2: -8, 3: -15}


@dataclass
class RangeEstimate:
    """Result of opponent range estimation."""
    percentile: float
    source: str
    bet_facing: float
    streets_aggressive: int


def estimate_opponent_range(
    to_call: float,
    pot: float,
    street: str,
    opponents_aggressive: bool = False,
    num_players: int = 2,
) -> RangeEstimate:
    """Estimate how wide the opponent's hand range is.

    Returns a percentile (5-85). Lower = stronger range.
    """
    multiway_tighten = -5 * max(0, num_players - 2)

    if to_call <= 0:
        pct = RANGE_CHECKED_TO + multiway_tighten
        return RangeEstimate(
            percentile=max(RANGE_FLOOR, min(RANGE_CAP, pct)),
            source="checked_to",
            bet_facing=0.0,
            streets_aggressive=0,
        )

    bet_frac = to_call / pot if pot > 0 else 1.0

    if bet_frac > 1.2:
        base, size_tag = RANGE_OVERBET, "overbet"
    elif bet_frac > 0.75:
        base, size_tag = RANGE_BIG_BET, "big_bet"
    elif bet_frac > 0.40:
        base, size_tag = RANGE_STANDARD_BET, "std_bet"
    else:
        base, size_tag = RANGE_SMALL_BET, "small_bet"

    streets_aggro = 1
    street_order = {"flop": 1, "turn": 2, "river": 3}
    street_num = street_order.get(street, 2)
    if opponents_aggressive:
        streets_aggro = min(street_num, 3)

    tightening = STREET_TIGHTENING.get(streets_aggro, -15)
    pct = base + tightening + multiway_tighten
    pct = max(RANGE_FLOOR, min(RANGE_CAP, pct))

    return RangeEstimate(
        percentile=pct,
        source=f"{size_tag}+{streets_aggro}str",
        bet_facing=bet_frac,
        streets_aggressive=streets_aggro,
    )


# ──────────────────────────────────────────────────────────────────────
# Postflop Range Equity — THE CORE FIX
# ──────────────────────────────────────────────────────────────────────

def _enumerate_opponent_hands(
    hole: List[int],
    board: List[int],
) -> List[Tuple[int, List[int]]]:
    """Enumerate all possible opponent hands and their treys scores.

    Returns list of (score, [card1, card2]) sorted by score ascending
    (lower treys score = stronger hand).
    """
    from src.hand_eval import _FULL_DECK_INTS

    known = set(hole + board)
    remaining = [c for c in _FULL_DECK_INTS if c not in known]

    from treys import Card, Evaluator
    evaluator = Evaluator()

    scored_hands = []
    for i in range(len(remaining)):
        for j in range(i + 1, len(remaining)):
            opp_hole = [remaining[i], remaining[j]]
            score = evaluator.evaluate(board, opp_hole)
            scored_hands.append((score, opp_hole))

    # Sort by score ascending (lower = stronger in treys)
    scored_hands.sort(key=lambda x: x[0])
    return scored_hands


def range_equity_river(
    hole_cards: List[str],
    board: List[str],
    range_percentile: float,
) -> float:
    """Compute equity against top X% of postflop hands on the river.

    This is the key function. Instead of equity vs ALL hands (random),
    we compute equity vs the top X% strongest hands on this board.

    For a 3-street bettor (range_percentile ~10-15), this gives a much
    more realistic equity estimate.

    Args:
        hole_cards: Our hole cards (string format, e.g. ['Js', 'Ac']).
        board: 5 community cards (string format).
        range_percentile: Top X% of hands the opponent holds (5-85).

    Returns:
        Equity [0, 1] against the narrowed range.
    """
    from treys import Card, Evaluator

    evaluator = Evaluator()
    hole = [Card.new(c) for c in hole_cards]
    brd = [Card.new(c) for c in board]

    hero_score = evaluator.evaluate(brd, hole)

    # Enumerate and score all possible opponent hands
    all_hands = _enumerate_opponent_hands(hole, brd)

    if not all_hands:
        return 0.5

    # Take top X% (strongest = lowest scores in treys)
    n_keep = max(1, int(len(all_hands) * range_percentile / 100.0))
    range_hands = all_hands[:n_keep]

    # Compute equity against this narrowed range
    wins = 0
    ties = 0
    for opp_score, _ in range_hands:
        # treys: lower score = better
        if hero_score < opp_score:
            wins += 1
        elif hero_score == opp_score:
            ties += 1

    return (wins + ties * 0.5) / len(range_hands)


def range_equity_mc(
    hole_cards: List[str],
    board: List[str],
    num_opponents: int,
    num_sims: int,
    range_percentile: float,
    deadline_ms: Optional[int] = None,
) -> float:
    """Range-adjusted equity for flop/turn via Monte Carlo.

    For non-river streets, we enumerate possible opponent hands,
    score them by current board strength, take top X%, and then
    run MC simulations sampling from that narrowed set while
    completing the remaining board cards.

    This is slower than random MC but gives context-aware equity.
    """
    import time
    from treys import Card, Evaluator
    from src.hand_eval import _FULL_DECK_INTS

    evaluator = Evaluator()
    hole = [Card.new(c) for c in hole_cards]
    brd = [Card.new(c) for c in board] if board else []
    known = set(hole + brd)
    remaining = [c for c in _FULL_DECK_INTS if c not in known]

    # Score all possible opponent hands against current board
    if len(brd) >= 3:
        scored = []
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                opp = [remaining[i], remaining[j]]
                score = evaluator.evaluate(brd, opp)
                scored.append((score, opp))
        scored.sort(key=lambda x: x[0])
        n_keep = max(1, int(len(scored) * range_percentile / 100.0))
        range_hands = [h for _, h in scored[:n_keep]]
    else:
        # Preflop or incomplete board — can't rank, use random
        range_hands = None

    cards_to_come = 5 - len(brd)
    if cards_to_come == 0:
        # All board known — use deterministic path
        return range_equity_river(hole_cards, board, range_percentile)

    rng = random.Random()
    hero_score_cache = None

    wins = 0
    ties = 0
    total = 0
    start = time.monotonic() if deadline_ms else None
    min_sims = min(50, num_sims)

    for sim_idx in range(num_sims):
        if start and deadline_ms and sim_idx >= min_sims:
            elapsed = (time.monotonic() - start) * 1000
            if elapsed > deadline_ms:
                break

        sim_remaining = list(remaining)
        rng.shuffle(sim_remaining)

        # Sample opponent hand from range
        if range_hands:
            opp = list(rng.choice(range_hands))
            # Check no conflicts (they shouldn't conflict by construction)
            opp_set = set(opp)
        else:
            opp = [sim_remaining[0], sim_remaining[1]]
            opp_set = set(opp)

        # Complete the board
        board_fill = [c for c in sim_remaining[2:] if c not in opp_set]
        sim_board = brd + board_fill[:cards_to_come]

        if len(sim_board) < 5:
            continue

        hero_score = evaluator.evaluate(sim_board, hole)
        opp_score = evaluator.evaluate(sim_board, opp)

        total += 1
        if hero_score < opp_score:
            wins += 1
        elif hero_score == opp_score:
            ties += 1

    if total == 0:
        return 0.5
    return (wins + ties * 0.5) / total


def compute_range_adjusted_equity(
    hole_cards: List[str],
    board: List[str],
    num_opponents: int,
    num_sims: int,
    deadline_ms: Optional[int],
    range_estimate: RangeEstimate,
) -> float:
    """Main entry point: compute equity against estimated opponent range.

    Routes to river (deterministic) or MC path based on board completeness.
    """
    pct = range_estimate.percentile

    # If range is very wide (> 80%), random equity is close enough
    if pct >= 80:
        from src.hand_eval import get_evaluator
        return get_evaluator().monte_carlo_equity(
            hole_cards, board,
            num_opponents=max(1, num_opponents),
            num_simulations=num_sims,
            deadline_ms=deadline_ms,
        )

    cards_known = len(board) if board else 0
    if cards_known >= 5:
        # River: exact computation against narrowed range
        return range_equity_river(hole_cards, board, pct)
    elif cards_known >= 3:
        # Flop/turn: MC against narrowed range
        return range_equity_mc(
            hole_cards, board,
            max(1, num_opponents), num_sims, pct, deadline_ms,
        )
    else:
        # Preflop or no board — use standard MC (range less meaningful)
        from src.hand_eval import get_evaluator
        return get_evaluator().monte_carlo_equity(
            hole_cards, board,
            num_opponents=max(1, num_opponents),
            num_simulations=num_sims,
            deadline_ms=deadline_ms,
        )
