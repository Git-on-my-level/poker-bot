"""
Board texture analysis for No-Limit Texas Hold'em.

Classifies community cards by wetness, draw potential, paired status,
and high-card presence. Returns structured BoardTexture objects for
use by downstream strategy modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List

from treys import Card


class Wetness(Enum):
    DRY = "dry"
    WET = "wet"
    EXTREMELY_WET = "extremely_wet"


class Street(Enum):
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"


@dataclass(frozen=True)
class BoardTexture:
    """Structured board texture classification."""
    wetness: Wetness
    paired: bool
    has_flush_draw: bool
    has_straight_draw: bool
    high_cardness: float  # 0.0 (all low) to 1.0 (all broadway)
    num_cards: int
    street: Street = field(init=False)

    def __post_init__(self):
        street_map = {3: Street.FLOP, 4: Street.TURN, 5: Street.RIVER}
        object.__setattr__(self, "street", street_map.get(self.num_cards, Street.FLOP))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_RANK_INTS = range(13)  # 0=2, 1=3, ..., 12=A

# Ranks considered "high" (T and above = rank_int >= 8)
_HIGH_RANK_THRESHOLD = 8


def _card_ranks(board: List[int]) -> List[int]:
    """Extract rank ints from treys card ints."""
    return [Card.get_rank_int(c) for c in board]


def _card_suits(board: List[int]) -> List[int]:
    """Extract suit ints from treys card ints."""
    return [Card.get_suit_int(c) for c in board]


def _is_paired(ranks: List[int]) -> bool:
    """True if any rank appears 2+ times."""
    return len(ranks) != len(set(ranks))


def _suit_counts(suits: List[int]) -> dict:
    """Count cards per suit."""
    counts: dict = {}
    for s in suits:
        counts[s] = counts.get(s, 0) + 1
    return counts


def _has_flush_draw(suits: List[int], num_cards: int) -> bool:
    """True if 3+ cards share a suit (flush draw possible on flop/turn).

    On the river (5 cards), 5 of a suit is an actual flush, not just a draw,
    but we still report True because the board *has* a flush.
    """
    counts = _suit_counts(suits)
    return any(c >= 3 for c in counts.values())


def _is_monotone(suits: List[int]) -> bool:
    """True if all board cards share one suit."""
    return len(set(suits)) == 1


def _has_straight_draw(ranks: List[int]) -> bool:
    """Detect possible straight draws from board ranks.

    A straight draw exists when there are 3+ cards within a 5-rank window
    (i.e. max 4 gap span). Ace can be high (rank 12) or low (rank -1 for wheel).
    """
    unique_ranks = sorted(set(ranks))

    # Build a set that includes ace-low (rank 12 also counts as rank -1)
    # This allows A-2-3-4-5 wheel draws to be detected.
    effective_ranks = set(unique_ranks)
    if 12 in effective_ranks:
        effective_ranks.add(-1)  # Ace acts as "1" below 2 for wheel

    effective_sorted = sorted(effective_ranks)

    # Sliding window: check if any 5-wide rank span contains 3+ of our ranks
    for i in range(len(effective_sorted)):
        window_start = effective_sorted[i]
        window_end = window_start + 4
        count = sum(1 for r in effective_sorted if window_start <= r <= window_end)
        if count >= 3:
            return True

    return False


def _high_cardness(ranks: List[int]) -> float:
    """Score 0.0-1.0 indicating how high the board ranks are.

    0.0 = all deuces, 1.0 = all aces.
    Each rank is normalized to [0, 1] then averaged.
    """
    if not ranks:
        return 0.0
    normalized = [r / 12.0 for r in ranks]  # rank 0→0.0, rank 12→1.0
    return sum(normalized) / len(normalized)


def _classify_wetness(
    paired: bool,
    has_flush_draw: bool,
    has_straight_draw: bool,
    monotone: bool,
    high_cardness: float,
    ranks: List[int],
) -> Wetness:
    """Determine board wetness from computed features.

    Scoring heuristic:
    - EXTREMELY_WET: both flush and straight draws present, or monotone + connected
    - WET: either flush or straight draw, or high connected cards
    - DRY: uncoordinated, no draws
    """
    draw_score = int(has_flush_draw) + int(has_straight_draw)

    # Monotone board with straight draw potential = extremely wet
    if monotone and has_straight_draw:
        return Wetness.EXTREMELY_WET

    # Both draws present
    if has_flush_draw and has_straight_draw:
        return Wetness.EXTREMELY_WET

    # Check connectivity: how many unique ranks are within a 4-gap span
    unique = sorted(set(ranks))
    if len(unique) >= 3:
        span = unique[-1] - unique[0]
        if span <= 4 and has_flush_draw:
            return Wetness.EXTREMELY_WET

    if draw_score >= 1:
        return Wetness.WET

    # Dry: no draws, possibly paired
    # A paired board with high cards can still be somewhat coordinated
    # but we classify as DRY since there are fewer available draws
    return Wetness.DRY


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_board(board_cards: List[int]) -> BoardTexture:
    """Analyze community cards and return a BoardTexture classification.

    Args:
        board_cards: List of deuces card ints (3, 4, or 5 cards).

    Returns:
        BoardTexture with wetness, draw info, and high-card score.

    Raises:
        ValueError: If board_cards has fewer than 3 or more than 5 cards.
    """
    if not (3 <= len(board_cards) <= 5):
        raise ValueError(f"Board must have 3-5 cards, got {len(board_cards)}")

    ranks = _card_ranks(board_cards)
    suits = _card_suits(board_cards)

    paired = _is_paired(ranks)
    has_flush = _has_flush_draw(suits, len(board_cards))
    has_straight = _has_straight_draw(ranks)
    monotone = _is_monotone(suits)
    high = _high_cardness(ranks)

    wetness = _classify_wetness(paired, has_flush, has_straight, monotone, high, ranks)

    return BoardTexture(
        wetness=wetness,
        paired=paired,
        has_flush_draw=has_flush,
        has_straight_draw=has_straight,
        high_cardness=round(high, 4),
        num_cards=len(board_cards),
    )


def board_from_strings(card_strings: List[str]) -> BoardTexture:
    """Convenience: analyze board from string representations like ['Ks', '7d', '2h']."""
    cards = [Card.new(s) for s in card_strings]
    return analyze_board(cards)
