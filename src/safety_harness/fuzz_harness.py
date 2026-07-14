"""Deterministic seeded fuzz harness — stdlib random only.

Generates valid and adversarial decision contexts for property testing.
No dependencies beyond stdlib.
"""
from __future__ import annotations

import math
import random
from typing import Iterator, Optional

from src.safety_harness.decision_context import (
    ActionKind,
    DecisionContext,
)

ALL_ACTION_KINDS = frozenset(ActionKind)
STREETS = ["preflop", "flop", "turn", "river"]
POSITIONS = ["UTG", "MP", "HJ", "CO", "BTN", "SB", "BB"]
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
SUITS = ["h", "d", "c", "s"]


def _all_cards() -> list[str]:
    return [r + s for r in RANKS for s in SUITS]


def rand_action_kinds(rng: random.Random) -> frozenset[ActionKind]:
    all_kinds = list(ActionKind)
    count = rng.randint(1, len(all_kinds))
    return frozenset(rng.sample(all_kinds, count))


def rand_context(
    rng: random.Random,
    *,
    my_stack: Optional[float] = None,
    to_call: Optional[float] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
) -> DecisionContext:
    cards = _all_cards()
    hole = rng.sample(cards, 2)
    board_len = rng.randint(0, 5)
    board = rng.sample([c for c in cards if c not in hole], board_len)

    stack = my_stack if my_stack is not None else round(rng.uniform(1, 20000), 2)
    tc = to_call if to_call is not None else round(rng.uniform(0, stack * 2), 2)
    pot = round(rng.uniform(1, 10000), 2)
    bb = round(rng.choice([1.0, 2.0, 2.5, 5.0, 10.0, 50.0, 100.0]), 2)

    legal_actions = rand_action_kinds(rng)
    mn = min_amount if min_amount is not None else round(rng.uniform(0, max(stack, tc) * 2), 2)
    mx = max_amount if max_amount is not None else round(rng.uniform(mn, stack * 2), 2)

    return DecisionContext(
        table_id=f"t-{rng.randint(0, 9999)}",
        hand_id=f"h-{rng.randint(0, 99999)}",
        observation_version=f"v{rng.randint(0, 999)}",
        street=rng.choice(STREETS),
        legal_actions=legal_actions,
        min_amount=mn,
        max_amount=mx,
        my_stack=stack,
        pot=pot,
        to_call=tc,
        bb=bb,
        position=rng.choice(POSITIONS),
        num_players=rng.randint(2, 9),
        hole_cards=tuple(hole),
        board=tuple(board),
        competition_id=f"comp-{rng.randint(0, 999)}",
    )


def adversarial_contexts(
    seed: int = 0, count: int = 1000
) -> Iterator[DecisionContext]:
    """Yield contexts designed to stress edge cases.

    Mixes:
    - Minimum/maximum stack values
    - to_call > stack
    - min_amount > max_amount
    - empty legal actions (will be normalized to frozenset)
    - very large numeric fields
    """
    rng = random.Random(seed)
    for i in range(count):
        sub_rng = random.Random(rng.getrandbits(258))
        style = i % 6

        if style == 0:
            yield rand_context(sub_rng, my_stack=1e-10, to_call=1e6, min_amount=1e6, max_amount=0)
        elif style == 1:
            yield rand_context(sub_rng, my_stack=1e6, to_call=0, min_amount=0, max_amount=1e6)
        elif style == 2:
            yield rand_context(sub_rng, my_stack=1.0, to_call=99999.0)
        elif style == 3:
            yield rand_context(sub_rng, to_call=0.0)
        elif style == 4:
            yield rand_context(sub_rng, my_stack=0.0, to_call=0.0)
        else:
            yield rand_context(sub_rng)


def valid_contexts(
    seed: int = 0, count: int = 1000
) -> Iterator[DecisionContext]:
    """Yield contexts where min_amount <= max_amount <= stack."""
    rng = random.Random(seed)
    for i in range(count):
        sub_rng = random.Random(rng.getrandbits(258))
        stack = round(sub_rng.uniform(10, 20000), 2)
        mx = round(sub_rng.uniform(2, stack), 2)
        mn = round(sub_rng.uniform(2, mx), 2)
        tc = round(sub_rng.uniform(0, stack), 2)
        yield rand_context(sub_rng, my_stack=stack, to_call=tc, min_amount=mn, max_amount=mx)
