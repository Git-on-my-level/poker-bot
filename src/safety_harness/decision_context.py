"""Safety harness: standalone immutable decision kernel.

No imports beyond the stdlib — no HTTP, files, random globals, or mutable strategy state.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import FrozenSet, Optional, Tuple


class ActionKind(Enum):
    FOLD = auto()
    CHECK = auto()
    CALL = auto()
    RAISE = auto()
    ALL_IN = auto()


@dataclass(frozen=True)
class DecisionContext:
    """Immutable decision context — all fields required, no mutation after creation."""

    table_id: str
    hand_id: str
    street: str
    legal_actions: frozenset[ActionKind]
    min_amount: float
    max_amount: float
    my_stack: float
    pot: float
    to_call: float
    bb: float
    position: str
    num_players: int
    hole_cards: tuple[str, ...]
    board: tuple[str, ...]
    competition_id: str
    observation_version: str = ""

    def __post_init__(self):
        resolved = frozenset(self.legal_actions)
        if resolved != self.legal_actions:
            object.__setattr__(self, "legal_actions", resolved)


class RejectionReason(Enum):
    ILLEGAL_ACTION = auto()
    AMOUNT_EXCEEDS_STACK = auto()
    AMOUNT_OUT_OF_RANGE = auto()
    STALE_OBSERVATION = auto()
    DUPLICATE_COMMAND = auto()
    DUPLICATE_DELIVERY = auto()
    AMBIGUOUS_COMMAND = auto()
    STALE_OBSERVATION_VERSION = auto()


@dataclass(frozen=True)
class ActionIntent:
    """Immutable action intent approved by the decision kernel."""

    kind: ActionKind
    amount: Optional[float]
    context: Optional[DecisionContext] = None

    @staticmethod
    def from_decision(
        context: DecisionContext, kind: ActionKind, amount: Optional[float] = None
    ) -> ActionIntent:
        if kind not in context.legal_actions:
            raise ValueError(
                f"Action {kind.name} is not a legal action. "
                f"Legal: {[a.name for a in context.legal_actions]}"
            )
        if amount is not None and amount > context.my_stack:
            raise ValueError(
                f"Amount {amount} exceeds observed stack {context.my_stack}"
            )
        return ActionIntent(kind=kind, amount=amount, context=context)


@dataclass(frozen=True)
class Rejection:
    """Typed rejection — never a fabricated substitute action."""

    reason: RejectionReason
    detail: str
    context: Optional[DecisionContext] = None
