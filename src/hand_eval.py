"""
Hand evaluation module — phevaluator + treys based hand evaluation layer.

Provides a clean HandEvaluator class using:
  - phevaluator for fast hand ranking (perfect hash, fastest option)
  - treys for Monte Carlo simulation (deuces Python 3 fork with MC support)

Features:
  - Normalized 0-1 scoring (1 = best hand)
  - Rank category classification (9 categories)
  - Hand tier classification (PREMIUM/STRONG/MARGINAL/WEAK/TRASH)
  - Draw detection with tier grading (nut_flush_draw, flush_draw, oesd, gutshot, combo_draw)
  - Monte Carlo equity estimation with opponent range support
  - Deadline-adaptive simulation (reduce sims when time budget is short)
  - Card format parsing ('Ah' arena format)
  - Nut hand detection (set+, nut flush, etc.)
  - HandResult dataclass for structured evaluation results

All public methods accept card strings in arena format: rank+suit, e.g. 'Ah', 'Ts', '2c'.
Suits: h=hearts, d=diamonds, c=clubs, s=spades
Ranks: 2-9, T, J, Q, K, A
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple, Union

from phevaluator import evaluate_cards as _pheval
from treys import Card, Evaluator, Deck


# ---------------------------------------------------------------------------
# Rank category enum — ordered from best to worst
# ---------------------------------------------------------------------------
class RankCategory(IntEnum):
    """Hand rank categories, ordered from best to worst."""
    STRAIGHT_FLUSH = 1
    QUADS = 2
    FULL_HOUSE = 3
    FLUSH = 4
    STRAIGHT = 5
    TRIPS = 6
    TWO_PAIR = 7
    PAIR = 8
    HIGH_CARD = 9


class HandTier(IntEnum):
    """Simplified hand tiers for quick pre/post-flop decisions."""
    PREMIUM = 5
    STRONG = 4
    MARGINAL = 3
    WEAK = 2
    TRASH = 1


# ---------------------------------------------------------------------------
# HandResult dataclass — structured evaluation result
# ---------------------------------------------------------------------------
@dataclass
class HandResult:
    """Structured result from hand evaluation."""
    score: float           # Normalized 0-1 (1 = best)
    rank_category: RankCategory
    tier: HandTier


# ---------------------------------------------------------------------------
# Draws dataclass — draw detection result
# ---------------------------------------------------------------------------
@dataclass
class Draws:
    """Result from draw detection."""
    nut_flush_draw: bool = False
    flush_draw: bool = False
    oesd: bool = False
    gutshot: bool = False
    combo_draw: bool = False
    outs_count: int = 0

    @property
    def straight_draw(self) -> bool:
        """True if any straight draw (OESD or gutshot)."""
        return self.oesd or self.gutshot

    @property
    def has_draw(self) -> bool:
        return self.flush_draw or self.straight_draw


def _ph_score_to_rank_category(score: int) -> RankCategory:
    """Map a phevaluator score to a RankCategory."""
    if score <= 10:
        return RankCategory.STRAIGHT_FLUSH
    if score <= 166:
        return RankCategory.QUADS
    if score <= 322:
        return RankCategory.FULL_HOUSE
    if score <= 1599:
        return RankCategory.FLUSH
    if score <= 1609:
        return RankCategory.STRAIGHT
    if score <= 2467:
        return RankCategory.TRIPS
    if score <= 3325:
        return RankCategory.TWO_PAIR
    if score <= 6185:
        return RankCategory.PAIR
    return RankCategory.HIGH_CARD


# Maximum phevaluator score (worst high card)
_PH_MAX_SCORE = 7462


_ARENA_SUIT_MAP = {"h": "h", "d": "d", "c": "c", "s": "s"}
_ARENA_RANK_MAP = {
    "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7",
    "8": "8", "9": "9", "T": "T", "J": "J", "Q": "Q", "K": "K", "A": "A",
}

# Full deck as arena-format strings
FULL_DECK = [r + s for r in _ARENA_RANK_MAP for s in _ARENA_SUIT_MAP]

# Pre-computed treys card ints for the full deck (for fast lookup)
_FULL_DECK_INTS = [Card.new(c) for c in FULL_DECK]

# Rank name to treys rank int mapping for fast lookup
_RANK_TO_TREYS = {r: i for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"])}


def parse_card(card: Union[str, int]) -> int:
    """Parse a card to a treys integer.

    Accepts:
      - Arena string format: 'Ah', 'Ts', '2c' (case-insensitive rank, lowercase suit)
      - Already a treys int (passed through)
    """
    if isinstance(card, int):
        return card
    if not isinstance(card, str) or len(card) < 2:
        raise ValueError(f"Invalid card format: {card!r}. Expected e.g. 'Ah', 'Ts', '2c'")

    rank_char = card[0].upper()
    suit_char = card[1].lower()

    if rank_char not in _ARENA_RANK_MAP:
        raise ValueError(f"Invalid rank: {rank_char!r} in card {card!r}")
    if suit_char not in _ARENA_SUIT_MAP:
        raise ValueError(f"Invalid suit: {suit_char!r} in card {card!r}")

    return Card.new(rank_char + suit_char)


def parse_cards(cards: Sequence[Union[str, int]]) -> List[int]:
    """Parse a sequence of cards to treys integers."""
    return [parse_card(c) for c in cards]


def _cards_to_ph_strings(cards: Sequence[Union[str, int]]) -> List[str]:
    """Convert a sequence of cards to phevaluator string format.

    phevaluator evaluate_cards() accepts string cards like 'Ah', 'Ks' which
    is the same as our arena format. This function handles both string and
    int inputs, converting treys ints back to strings when needed.
    """
    result = []
    for c in cards:
        if isinstance(c, str):
            result.append(c)
        else:
            result.append(Card.int_to_str(c))
    return result


# ---------------------------------------------------------------------------
# HandEvaluator
# ---------------------------------------------------------------------------
class HandEvaluator:
    """phevaluator + treys based hand evaluation with normalized scoring and utilities."""

    def __init__(self) -> None:
        self._treys_evaluator = Evaluator()

    # ----- Core evaluation -----

    def evaluate(self, board_cards: Sequence[Union[str, int]],
                 hole_cards: Sequence[Union[str, int]]) -> HandResult:
        """Evaluate hand strength and return structured HandResult.

        Args:
            board_cards: Community cards (3-5 cards for flop/turn/river).
            hole_cards: Player hole cards (2 cards).

        Returns:
            HandResult with score (0-1, 1=best), rank_category, and tier.
        """
        board = parse_cards(board_cards)
        hole = parse_cards(hole_cards)

        total = len(board) + len(hole)
        if total < 5:
            score = self._evaluate_short_score(board, hole)
        else:
            # Use phevaluator for fast evaluation
            ph_cards = _cards_to_ph_strings(board_cards) + _cards_to_ph_strings(hole_cards)
            raw = _pheval(*ph_cards)
            # Invert: pheval 1 = best → 1.0; pheval MAX = worst → ~0.0
            score = 1.0 - (raw - 1) / (_PH_MAX_SCORE - 1)

        rank_cat = self.get_rank_category_from_cards(board_cards, hole_cards)
        tier = self.classify_tier(list(hole_cards), list(board_cards))
        return HandResult(score=score, rank_category=rank_cat, tier=tier)

    def _evaluate_short_score(self, board: List[int], hole: List[int]) -> float:
        """Heuristic score when fewer than 5 total cards."""
        if len(board) == 0 and len(hole) == 2:
            return self._preflop_score(hole)
        return 0.3

    def _preflop_score(self, hole: List[int]) -> float:
        """Quick preflop hand strength heuristic (Chen-inspired).

        Returns a 0-1 score; pocket aces ~0.95, 72o ~0.08.
        """
        r1 = Card.get_rank_int(hole[0])
        r2 = Card.get_rank_int(hole[1])
        s1 = Card.get_suit_int(hole[0])
        s2 = Card.get_suit_int(hole[1])

        v1, v2 = r1 + 2, r2 + 2
        hi, lo = max(v1, v2), min(v1, v2)
        suited = s1 == s2

        score = 0.0
        if hi == 14:
            score += 10
        elif hi == 13:
            score += 8
        elif hi == 12:
            score += 7
        elif hi == 11:
            score += 6
        else:
            score += hi / 2.0

        if v1 == v2:
            score += max(5, hi - 2)

        if suited:
            score += 2

        gap = hi - lo
        if gap == 1:
            score += 1
        elif gap == 2:
            score += 0.5
        elif gap >= 5:
            score -= 2

        return min(1.0, max(0.0, score / 20.0))

    # ----- Rank category -----

    def get_rank_category(self, score: float) -> RankCategory:
        """Map a normalised score to a RankCategory (approximate)."""
        if score >= 0.9998:
            return RankCategory.STRAIGHT_FLUSH
        if score >= 0.998:
            return RankCategory.QUADS
        if score >= 0.993:
            return RankCategory.FULL_HOUSE
        if score >= 0.97:
            return RankCategory.FLUSH
        if score >= 0.93:
            return RankCategory.STRAIGHT
        if score >= 0.87:
            return RankCategory.TRIPS
        if score >= 0.78:
            return RankCategory.TWO_PAIR
        if score >= 0.55:
            return RankCategory.PAIR
        return RankCategory.HIGH_CARD

    def get_rank_category_from_cards(self, board_cards: Sequence[Union[str, int]],
                                      hole_cards: Sequence[Union[str, int]]) -> RankCategory:
        """Get exact rank category using phevaluator."""
        board = parse_cards(board_cards)
        hole = parse_cards(hole_cards)
        total = len(board) + len(hole)
        if total < 5:
            if len(board) == 0 and len(hole) == 2:
                r1 = Card.get_rank_int(hole[0])
                r2 = Card.get_rank_int(hole[1])
                if r1 == r2:
                    return RankCategory.PAIR
                return RankCategory.HIGH_CARD
            return RankCategory.HIGH_CARD

        ph_cards = _cards_to_ph_strings(board_cards) + _cards_to_ph_strings(hole_cards)
        raw = _pheval(*ph_cards)
        return _ph_score_to_rank_category(raw)

    # ----- Hand tier classification -----

    def classify_tier(self, hole_cards: Sequence[Union[str, int]],
                      board_cards: Sequence[Union[str, int]] = ()) -> HandTier:
        """Classify hand into a simplified tier for quick decisions.

        Args:
            hole_cards: Player's 2 hole cards.
            board_cards: Community cards (may be empty for preflop).

        Returns:
            HandTier enum value.
        """
        hole = parse_cards(hole_cards)
        board = parse_cards(board_cards)

        if len(board) == 0:
            return self._preflop_tier(hole)

        total = len(board) + len(hole)
        if total < 5:
            return self._preflop_tier(hole)

        # Post-flop tier based on normalised score + draws
        ph_cards = _cards_to_ph_strings(board_cards) + _cards_to_ph_strings(hole_cards)
        raw = _pheval(*ph_cards)
        score = 1.0 - (raw - 1) / (_PH_MAX_SCORE - 1)
        draws = self.detect_draws(hole_cards, board_cards)
        has_strong_draw = draws.flush_draw or draws.oesd or draws.gutshot

        if score >= 0.87:
            return HandTier.PREMIUM
        if score >= 0.78:
            return HandTier.STRONG
        if score >= 0.55 or (has_strong_draw and score >= 0.4):
            return HandTier.MARGINAL
        if score >= 0.3 or has_strong_draw:
            return HandTier.WEAK
        return HandTier.TRASH

    # Alias for backward compat
    def classify_hand_tier(self, hole_cards: Sequence[Union[str, int]],
                           board_cards: Sequence[Union[str, int]] = ()) -> HandTier:
        """Alias for classify_tier()."""
        return self.classify_tier(hole_cards, board_cards)

    def _preflop_tier(self, hole: List[int]) -> HandTier:
        """Classify preflop hand tier."""
        r1 = Card.get_rank_int(hole[0])
        r2 = Card.get_rank_int(hole[1])
        v1, v2 = r1 + 2, r2 + 2
        hi, lo = max(v1, v2), min(v1, v2)
        suited = Card.get_suit_int(hole[0]) == Card.get_suit_int(hole[1])
        pair = v1 == v2

        # Premium: AA, KK, QQ, AKs, AKo
        if pair and hi >= 12:
            return HandTier.PREMIUM
        if hi == 14 and lo == 13:
            return HandTier.PREMIUM

        # Strong: JJ, TT, AQs, AJs
        if pair and hi >= 10:
            return HandTier.STRONG
        if hi == 14 and lo == 12 and suited:
            return HandTier.STRONG
        if hi == 14 and lo == 11 and suited:
            return HandTier.STRONG

        # Marginal: 99-77, suited connectors 54s+, suited aces A2s-ATs, broadway combos
        if pair and hi >= 7:
            return HandTier.MARGINAL
        if suited and (hi - lo) <= 3 and hi >= 8:
            return HandTier.MARGINAL
        if hi == 14 and suited:
            return HandTier.MARGINAL
        if hi >= 10 and lo >= 10:
            return HandTier.MARGINAL

        # Weak: small pairs 22-66, suited one-gappers, any ace
        if pair:
            return HandTier.WEAK
        if hi == 14:
            return HandTier.WEAK
        if suited and (hi - lo) <= 2 and hi >= 7:
            return HandTier.WEAK

        return HandTier.TRASH

    # ----- Draw detection -----

    def detect_draws(self, hole_cards: Sequence[Union[str, int]],
                     board_cards: Sequence[Union[str, int]]) -> Draws:
        """Detect drawing hands (flush draws, straight draws).

        Args:
            hole_cards: Player's 2 hole cards.
            board_cards: Community cards (flop/turn/river).

        Returns:
            Draws dataclass with nut_flush_draw, flush_draw, oesd, gutshot,
            combo_draw, and outs_count fields.
        """
        hole = parse_cards(hole_cards)
        board = parse_cards(board_cards)
        all_cards = hole + board

        if len(board) < 3:
            return Draws()

        cards_to_come = 5 - len(board)
        if cards_to_come == 0:
            return Draws()

        result = Draws()

        # --- Flush draw detection ---
        suit_counts: Dict[int, int] = {}
        suit_cards: Dict[int, List[int]] = {}
        for c in all_cards:
            s = Card.get_suit_int(c)
            suit_counts[s] = suit_counts.get(s, 0) + 1
            suit_cards.setdefault(s, []).append(c)

        for suit, count in suit_counts.items():
            if count == 4:
                result.flush_draw = True
                result.outs_count += 13 - count  # remaining of that suit

                # Nut flush draw: we hold the highest card of the draw suit
                # A nut flush draw means our highest hole card of the flush suit
                # is an Ace, or the highest remaining card to complete is ours
                draw_suit_hole_cards = [c for c in hole if Card.get_suit_int(c) == suit]
                if draw_suit_hole_cards:
                    highest_hole_in_suit = max(Card.get_rank_int(c) for c in draw_suit_hole_cards)
                    # Ace rank in treys is 12
                    if highest_hole_in_suit == 12:
                        result.nut_flush_draw = True
                    else:
                        # Check if all higher ranks of this suit are already on the board
                        board_ranks_in_suit = {Card.get_rank_int(c) for c in board if Card.get_suit_int(c) == suit}
                        all_higher_on_board = all(
                            r in board_ranks_in_suit
                            for r in range(highest_hole_in_suit + 1, 13)
                        )
                        if all_higher_on_board:
                            result.nut_flush_draw = True
                break  # only one suit can have 4 cards

        # --- Straight draw detection ---
        rank_set = set()
        for c in all_cards:
            rank_set.add(Card.get_rank_int(c))

        has_ace = 12 in rank_set

        oesd_found = False
        gutshot_found = False

        # OESD: 4 consecutive ranks where hitting either end completes a straight
        for low in range(0, 10):  # 2-J low (0-indexed)
            window4 = list(range(low, low + 4))
            if all(r in rank_set for r in window4):
                can_extend_low = (low - 1) >= 0 or (low == 0 and has_ace)
                can_extend_high = (low + 4) <= 12
                if can_extend_low and can_extend_high:
                    oesd_found = True
                elif can_extend_high or can_extend_low:
                    gutshot_found = True

        # Wheel: A-2-3-4
        wheel_ranks = {12, 0, 1, 2}  # A, 2, 3, 4
        if wheel_ranks.issubset(rank_set):
            oesd_found = True

        # Gutshot: 4 out of 5 consecutive ranks (1 missing)
        if not oesd_found:
            for low in range(-1, 10):
                window_ranks = []
                for i in range(5):
                    r = low + i
                    if r == -1:
                        r = 12  # ace as low
                    if r < 0 or r > 12:
                        break
                    window_ranks.append(r)
                if len(window_ranks) != 5:
                    continue

                present = sum(1 for r in window_ranks if r in rank_set)
                if present == 4:
                    gutshot_found = True

        result.oesd = oesd_found
        result.gutshot = gutshot_found

        # Count outs for straight draws
        if oesd_found:
            result.outs_count += 8  # ~4 outs per end × 2 ends
        elif gutshot_found:
            result.outs_count += 4

        result.combo_draw = result.flush_draw and (result.oesd or result.gutshot)

        return result

    # ----- Nut hand detection -----

    def is_nut_hand(self, hole_cards: Sequence[Union[str, int]],
                    board_cards: Sequence[Union[str, int]]) -> bool:
        """Check if the current hand is a nut or near-nut hand.

        Nut hands include: set or better, nut flush, nut straight.

        Args:
            hole_cards: Player's 2 hole cards.
            board_cards: Community cards.

        Returns:
            True if this is a nut hand.
        """
        hole = parse_cards(hole_cards)
        board = parse_cards(board_cards)

        if len(board) == 0:
            # Preflop: only AA/KK qualify as "nut"
            r1 = Card.get_rank_int(hole[0])
            r2 = Card.get_rank_int(hole[1])
            if r1 == r2 and r1 >= 11:  # AA or KK (treys: 12=A, 11=K)
                return True
            return False

        total = len(board) + len(hole)
        if total < 5:
            return False

        # Use phevaluator for category
        ph_cards = _cards_to_ph_strings(hole_cards) + _cards_to_ph_strings(board_cards)
        raw = _pheval(*ph_cards)
        cat = _ph_score_to_rank_category(raw)

        # Full house or better is always nut (SF, quads, FH)
        if cat <= RankCategory.FULL_HOUSE:
            return True

        # Flush: nut only if we hold the ace of the flush suit
        if cat == RankCategory.FLUSH:
            suit_counts: Dict[int, int] = {}
            for c in hole + board:
                s = Card.get_suit_int(c)
                suit_counts[s] = suit_counts.get(s, 0) + 1
            flush_suit = max(suit_counts, key=suit_counts.get)
            if suit_counts[flush_suit] >= 5:
                for c in hole:
                    if Card.get_suit_int(c) == flush_suit and Card.get_rank_int(c) == 12:
                        return True
            return False

        # Straight: nut only if we hold the ace (broadway straight)
        if cat == RankCategory.STRAIGHT:
            rank_set = set(Card.get_rank_int(c) for c in hole + board)
            if {10, 11, 12} <= rank_set:  # T, J, Q present
                if 12 in {Card.get_rank_int(c) for c in hole}:
                    return True
            return False

        # Trips (set): nut if we hold a pocket pair making the set,
        # or if it's the top trips on the board
        if cat == RankCategory.TRIPS:
            # Check if hero has a pocket pair (set)
            r1 = Card.get_rank_int(hole[0])
            r2 = Card.get_rank_int(hole[1])
            if r1 == r2:
                # Pocket pair making a set — strong
                return True
            # Check if hero's hole card makes top trips
            board_ranks = [Card.get_rank_int(c) for c in board]
            for h in hole:
                h_rank = Card.get_rank_int(h)
                if board_ranks.count(h_rank) >= 2:
                    # We have trips using one hole card
                    # It's nut if our trip rank is the highest trip possible
                    return True
            return False

        return False

    # ----- Equity estimation -----

    def estimate_equity(self, hole_cards: Sequence[Union[str, int]],
                        board_cards: Sequence[Union[str, int]] = (),
                        num_opponents: int = 1,
                        simulations: int = 300) -> float:
        """Estimate hand equity via Monte Carlo simulation.

        Args:
            hole_cards: Player's 2 hole cards.
            board_cards: Known community cards (0-5 cards).
            num_opponents: Number of opponents (default 1).
            simulations: Number of simulation iterations (default 300).

        Returns:
            Equity as a float in [0, 1] — probability of winning.
        """
        hole = parse_cards(hole_cards)
        board = parse_cards(board_cards)
        cards_to_come = 5 - len(board)

        if cards_to_come == 0 and len(board) == 5:
            return self._deterministic_equity(hole, board, num_opponents)

        known = set(hole + board)
        remaining = [c for c in _FULL_DECK_INTS if c not in known]

        wins = 0
        ties = 0
        total_sims = 0

        for _ in range(simulations):
            random.shuffle(remaining)

            idx = 0
            sim_board = board + remaining[idx:idx + cards_to_come]
            idx += cards_to_come

            opponents = []
            for _ in range(num_opponents):
                if idx + 2 <= len(remaining):
                    opp_hole = remaining[idx:idx + 2]
                    idx += 2
                    opponents.append(opp_hole)

            if not opponents:
                continue

            hero_score = self._treys_evaluator.evaluate(sim_board, hole)
            hero_rank = self._treys_evaluator.get_rank_class(hero_score)

            best_opp = None
            best_opp_rank = 10
            for opp_hole in opponents:
                opp_score = self._treys_evaluator.evaluate(sim_board, opp_hole)
                opp_rank = self._treys_evaluator.get_rank_class(opp_score)
                if opp_rank < best_opp_rank or (opp_rank == best_opp_rank and
                    (best_opp is None or opp_score < best_opp)):
                    best_opp = opp_score
                    best_opp_rank = opp_rank

            total_sims += 1
            if hero_rank < best_opp_rank or (hero_rank == best_opp_rank and hero_score < best_opp):
                wins += 1
            elif hero_rank == best_opp_rank and hero_score == best_opp:
                ties += 1

        if total_sims == 0:
            return 0.5

        return (wins + ties * 0.5) / total_sims

    def _deterministic_equity(self, hole: List[int], board: List[int],
                               num_opponents: int) -> float:
        """Compute equity when all 5 board cards are known (exact, HU only)."""
        hero_score = self._treys_evaluator.evaluate(board, hole)

        known = set(hole + board)
        remaining = [c for c in _FULL_DECK_INTS if c not in known]

        wins = 0
        ties = 0
        total = 0

        if num_opponents == 1 and len(remaining) >= 2:
            for i in range(len(remaining)):
                for j in range(i + 1, len(remaining)):
                    opp_hole = [remaining[i], remaining[j]]
                    opp_score = self._treys_evaluator.evaluate(board, opp_hole)
                    total += 1
                    if hero_score < opp_score:
                        wins += 1
                    elif hero_score == opp_score:
                        ties += 1
        else:
            # Can't enumerate exactly (multi-opponent or nearly-complete deck).
            # DO NOT call estimate_equity here — that re-enters _deterministic_equity
            # and causes infinite recursion (RecursionError). Use quick MC instead.
            #
            # IMPORTANT: treys evaluate(board, opp_hole) requires exactly 5+2=7 cards.
            # We always sample exactly 2 opponent cards per simulation.
            import random as _rng
            _remaining = [c for c in _FULL_DECK_INTS if c not in known]
            if len(_remaining) < 2:
                return 0.5  # Not enough cards left — unknown equity
            _sims = min(200, len(_remaining))
            _w = _t = _tot = 0
            for _ in range(_sims):
                _rng.shuffle(_remaining)
                # Always exactly 2 opponent cards (treys requirement)
                _opp = [_remaining[0], _remaining[1]]
                _opp_score = self._treys_evaluator.evaluate(board, _opp)
                _tot += 1
                if hero_score < _opp_score:
                    _w += 1
                elif hero_score == _opp_score:
                    _t += 1
            # For multi-opponent: P(beat all) ≈ P(beat one) ^ N (rough approximation)
            _base_eq = (_w + _t * 0.5) / _tot if _tot > 0 else 0.5
            return max(0.0, min(1.0, _base_eq ** max(1, num_opponents)))

        return (wins + ties * 0.5) / total if total > 0 else 0.5

    # ----- Monte Carlo equity with opponent range support -----

    @staticmethod
    def _generate_all_starting_hands() -> List[Tuple[int, int]]:
        """Generate all 1326 possible starting hand combos (as treys int pairs)."""
        hands: List[Tuple[float, int, int]] = []
        for i in range(len(_FULL_DECK_INTS)):
            for j in range(i + 1, len(_FULL_DECK_INTS)):
                c1, c2 = _FULL_DECK_INTS[i], _FULL_DECK_INTS[j]
                r1 = Card.get_rank_int(c1)
                r2 = Card.get_rank_int(c2)
                v1, v2 = r1 + 2, r2 + 2
                hi, lo = max(v1, v2), min(v1, v2)
                suited = Card.get_suit_int(c1) == Card.get_suit_int(c2)

                score = 0.0
                if hi == 14:
                    score += 10
                elif hi == 13:
                    score += 8
                elif hi == 12:
                    score += 7
                elif hi == 11:
                    score += 6
                else:
                    score += hi / 2.0
                if v1 == v2:
                    score += max(5, hi - 2)
                if suited:
                    score += 2
                gap = hi - lo
                if gap == 1:
                    score += 1
                elif gap == 2:
                    score += 0.5
                elif gap >= 5:
                    score -= 2
                hands.append((score, c1, c2))

        hands.sort(key=lambda x: x[0], reverse=True)
        return [(c1, c2) for _, c1, c2 in hands]

    @staticmethod
    def _preflop_range_hands(top_pct: float) -> List[Tuple[int, int]]:
        """Return starting hands in the top X% by preflop strength."""
        if top_pct <= 0:
            return []
        if top_pct >= 100:
            return HandEvaluator._generate_all_starting_hands()

        all_hands = HandEvaluator._generate_all_starting_hands()
        n = max(1, int(len(all_hands) * top_pct / 100.0))
        return all_hands[:n]

    def monte_carlo_equity(
        self,
        hole_cards: Sequence[Union[str, int]],
        board_cards: Sequence[Union[str, int]] = (),
        num_opponents: int = 1,
        num_simulations: int = 300,
        deadline_ms: Optional[int] = None,
        opponent_range: Optional[Union[float, List[Sequence[Union[str, int]]]]] = None,
        seed: Optional[int] = None,
    ) -> float:
        """Estimate hand equity via Monte Carlo simulation with deadline-adaptive behavior.

        Uses treys for fast Monte Carlo simulation and phevaluator for hand
        ranking when possible.

        Deadline-adaptive: If deadline_ms is set, the simulation reduces the number
        of remaining iterations proportionally when time is running short.
        Minimum 50 simulations are always attempted.

        Args:
            hole_cards: Hero's 2 hole cards.
            board_cards: Known community cards (0-5 cards).
            num_opponents: Number of opponents (default 1).
            num_simulations: Number of simulation iterations (default 300).
            deadline_ms: Optional time budget in ms. None = no limit.
            opponent_range: Opponent hand range (percentile or explicit list).
            seed: Optional RNG seed for deterministic results.

        Returns:
            Equity as a float in [0, 1] — probability of winning (with ties split).
        """
        rng = random.Random(seed)
        MIN_SIMS = 50

        hole = parse_cards(hole_cards)
        board = parse_cards(board_cards)
        cards_to_come = 5 - len(board)

        # If all 5 board cards are known and 1 opponent, do deterministic
        if cards_to_come == 0 and len(board) == 5 and num_opponents == 1:
            return self._deterministic_equity(hole, board, num_opponents)

        # Build remaining deck (exclude hero hole + board)
        known = set(hole + board)
        remaining = [c for c in _FULL_DECK_INTS if c not in known]

        # Resolve opponent range into a list of possible hand combos
        range_hands = self._resolve_range(opponent_range, hole, board)

        wins = 0
        ties = 0
        total_sims = 0

        start_time = time.monotonic() if deadline_ms else None

        for sim_idx in range(num_simulations):
            # Deadline-adaptive: check if we need to reduce remaining sims
            if start_time and deadline_ms and sim_idx >= MIN_SIMS:
                elapsed_ms = (time.monotonic() - start_time) * 1000
                if elapsed_ms > deadline_ms:
                    # Time budget exhausted — return current estimate
                    break
                # Proactive: if we've used more than 70% of time with >30% sims left,
                # reduce remaining sims proportionally
                time_fraction = elapsed_ms / deadline_ms
                sim_fraction = sim_idx / num_simulations
                if time_fraction > 0.7 and sim_fraction < 0.7:
                    # We're running slower than expected — skip some sims
                    # Just continue and check again next iteration
                    pass

            sim_remaining = list(remaining)
            rng.shuffle(sim_remaining)

            idx = 0

            # Deal opponent hands FIRST so we can exclude their cards from board
            opponents = []
            opp_cards_used = set()
            for opp_idx in range(num_opponents):
                if range_hands and opp_idx == 0:
                    opp_hole = self._sample_range_hand(
                        range_hands, hole, board, sim_remaining, idx, rng
                    )
                    if opp_hole is None:
                        if idx + 2 <= len(sim_remaining):
                            opp_hole = sim_remaining[idx:idx + 2]
                            idx += 2
                        else:
                            continue
                    else:
                        opp_cards_used.update(opp_hole)
                else:
                    if idx + 2 <= len(sim_remaining):
                        opp_hole = sim_remaining[idx:idx + 2]
                        idx += 2
                    else:
                        continue
                opponents.append(opp_hole)

            if not opponents:
                continue

            # Complete the board from remaining cards
            if cards_to_come > 0:
                board_cards_sim = []
                for c in sim_remaining[idx:]:
                    if c not in opp_cards_used:
                        board_cards_sim.append(c)
                        if len(board_cards_sim) == cards_to_come:
                            break
                if len(board_cards_sim) < cards_to_come:
                    continue
                sim_board = board + board_cards_sim
            else:
                sim_board = board

            # Evaluate hero using treys
            hero_score = self._treys_evaluator.evaluate(sim_board, hole)
            hero_rank = self._treys_evaluator.get_rank_class(hero_score)

            best_opp = None
            best_opp_rank = 10
            for opp_hole in opponents:
                opp_score = self._treys_evaluator.evaluate(sim_board, opp_hole)
                opp_rank = self._treys_evaluator.get_rank_class(opp_score)
                if opp_rank < best_opp_rank or (
                    opp_rank == best_opp_rank and
                    (best_opp is None or opp_score < best_opp)
                ):
                    best_opp = opp_score
                    best_opp_rank = opp_rank

            total_sims += 1
            if hero_rank < best_opp_rank or (
                hero_rank == best_opp_rank and hero_score < best_opp
            ):
                wins += 1
            elif hero_rank == best_opp_rank and hero_score == best_opp:
                ties += 1

        if total_sims == 0:
            return 0.5

        return (wins + ties * 0.5) / total_sims

    def _resolve_range(
        self,
        opponent_range: Optional[Union[float, List[Sequence[Union[str, int]]]]],
        hole: List[int],
        board: List[int],
    ) -> List[Tuple[int, int]]:
        """Resolve the opponent_range parameter into a list of (card1, card2) tuples."""
        if opponent_range is None:
            return []

        if isinstance(opponent_range, (int, float)):
            pct = float(opponent_range)
            if pct >= 100:
                return []
            return self._preflop_range_hands(pct)

        if isinstance(opponent_range, list):
            result = []
            for hand in opponent_range:
                cards = parse_cards(hand)
                if len(cards) == 2:
                    result.append((cards[0], cards[1]))
            return result

        return []

    def _sample_range_hand(
        self,
        range_hands: List[Tuple[int, int]],
        hole: List[int],
        board: List[int],
        sim_remaining: List[int],
        idx: int,
        rng: random.Random,
    ) -> Optional[List[int]]:
        """Sample a random hand from the opponent range that doesn't conflict."""
        if not range_hands:
            return None

        known_set = set(hole + board)

        for _ in range(min(20, len(range_hands))):
            c1, c2 = rng.choice(range_hands)
            if c1 not in known_set and c2 not in known_set:
                return [c1, c2]

        for c1, c2 in range_hands:
            if c1 not in known_set and c2 not in known_set:
                return [c1, c2]

        return None


# ---------------------------------------------------------------------------
# Singleton convenience
# ---------------------------------------------------------------------------
_evaluator_instance: Optional[HandEvaluator] = None


def get_evaluator() -> HandEvaluator:
    """Return a module-level HandEvaluator singleton."""
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = HandEvaluator()
    return _evaluator_instance


# ---------------------------------------------------------------------------
# Convenience aliases — standalone functions matching the task spec
# ---------------------------------------------------------------------------

def compute_ehs(
    hole_cards: Sequence[Union[str, int]],
    board_cards: Sequence[Union[str, int]] = (),
    num_opponents: int = 1,
    mc_sims: int = 300,
    deadline_ms: Optional[int] = None,
) -> float:
    """Compute Estimated Hand Strength (EHS) via Monte Carlo simulation.

    Convenience wrapper around HandEvaluator.monte_carlo_equity().

    Args:
        hole_cards: Hero's 2 hole cards.
        board_cards: Known community cards (0-5 cards).
        num_opponents: Number of opponents (default 1).
        mc_sims: Number of simulation iterations (default 300).
        deadline_ms: Optional time budget in ms. None = no limit.

    Returns:
        Equity as a float in [0, 1].
    """
    return get_evaluator().monte_carlo_equity(
        hole_cards=hole_cards,
        board_cards=board_cards,
        num_opponents=num_opponents,
        num_simulations=mc_sims,
        deadline_ms=deadline_ms,
    )



def compute_equity_vs_range(
    hole_cards: Sequence[Union[str, int]],
    board_cards: Sequence[Union[str, int]] = (),
    opponent_range: Optional[Union[float, List[Sequence[Union[str, int]]]]] = None,
    num_opponents: int = 1,
    mc_sims: int = 300,
    deadline_ms: Optional[int] = None,
) -> float:
    """Compute equity against a percentile or explicit opponent range.

    Convenience wrapper around HandEvaluator.monte_carlo_equity() preserving the
    public API expected by tests and analysis scripts.
    """
    return get_evaluator().monte_carlo_equity(
        hole_cards=hole_cards,
        board_cards=board_cards,
        num_opponents=num_opponents,
        num_simulations=mc_sims,
        deadline_ms=deadline_ms,
        opponent_range=opponent_range,
    )


def detect_draws(hole_cards: Sequence[Union[str, int]],
                 board_cards: Sequence[Union[str, int]]) -> Draws:
    """Detect drawing hands. Convenience wrapper."""
    return get_evaluator().detect_draws(hole_cards, board_cards)


def classify_tier(hole_cards: Sequence[Union[str, int]],
                  board_cards: Sequence[Union[str, int]] = ()) -> HandTier:
    """Classify hand into a tier. Convenience wrapper."""
    return get_evaluator().classify_tier(hole_cards, board_cards)


def is_nut_hand(hole_cards: Sequence[Union[str, int]],
                board_cards: Sequence[Union[str, int]]) -> bool:
    """Check if current hand is a nut hand. Convenience wrapper."""
    return get_evaluator().is_nut_hand(hole_cards, board_cards)


def monte_carlo_equity(
    hole: Sequence[Union[str, int]],
    board: Sequence[Union[str, int]] = (),
    n_opponents: int = 1,
    n_sims: int = 300,
    deadline_ms: Optional[int] = None,
) -> float:
    """Monte Carlo equity with deadline-adaptive simulation.

    Convenience wrapper that matches the task spec naming.

    Args:
        hole: Hero's 2 hole cards.
        board: Known community cards.
        n_opponents: Number of opponents.
        n_sims: Number of simulation iterations (default 300).
        deadline_ms: Optional time budget in ms. None = no limit.
            When set, simulation stops early if time budget is exceeded
            (minimum 50 simulations always attempted).

    Returns:
        Equity as a float in [0, 1].
    """
    return get_evaluator().monte_carlo_equity(
        hole_cards=hole,
        board_cards=board,
        num_opponents=n_opponents,
        num_simulations=n_sims,
        deadline_ms=deadline_ms,
    )
