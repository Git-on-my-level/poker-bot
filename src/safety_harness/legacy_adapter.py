"""Pure legacy/context adapter — translates real table_state + ActionDecision fields
into DecisionContext/ActionKind without touching the live action path.

No side effects, no imports beyond stdlib and the harness kernel.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from src.safety_harness.decision_context import (
    ActionKind,
    DecisionContext,
)

_ACTION_STRING_MAP: dict[str, ActionKind] = {
    "fold": ActionKind.FOLD,
    "check": ActionKind.CHECK,
    "call": ActionKind.CALL,
    "raise": ActionKind.RAISE,
    "bet": ActionKind.RAISE,
    "all_in": ActionKind.ALL_IN,
    "all-in": ActionKind.ALL_IN,
}

API_ACTION_STRINGS = frozenset(_ACTION_STRING_MAP.keys())


def action_kind_from_string(action: str) -> ActionKind:
    """Map a production action string to harness ActionKind.

    Handles API-format names ("all-in") and internal names ("all_in").
    Raises KeyError for unrecognized actions.
    """
    return _ACTION_STRING_MAP[action]


def legal_actions_from_strings(allowed: list[str]) -> frozenset[ActionKind]:
    """Map a production allowed_actions list to a frozen set of ActionKinds."""
    return frozenset(_ACTION_STRING_MAP[a] for a in allowed if a in _ACTION_STRING_MAP)


def context_from_record(
    record: dict[str, Any],
    *,
    observation_version: str = "",
) -> DecisionContext:
    """Build a DecisionContext from a JSONL hand-log record.

    The record dict contains fields from both table_state extraction and the
    ActionDecision output. This adapter handles the exact field mapping,
    including edge cases:
      - min/max amount derived from to_call/my_stack when absent
      - empty boards default to empty tuple
      - missing competition_id becomes ""
    """
    legal = legal_actions_from_strings(record.get("allowed_actions", []))

    min_amount = float(record.get("min_amount", record.get("to_call", 0)))
    max_amount = float(record.get("max_amount", record.get("my_stack", 0)))

    if min_amount > max_amount:
        max_amount = min_amount

    board_raw = record.get("board")
    board = tuple(board_raw) if board_raw else ()

    return DecisionContext(
        table_id=record.get("table_id", ""),
        hand_id=record.get("hand_id", ""),
        street=record.get("street", ""),
        legal_actions=legal,
        min_amount=min_amount,
        max_amount=max_amount,
        my_stack=float(record.get("my_stack", 0)),
        pot=float(record.get("pot", 0)),
        to_call=float(record.get("to_call", 0)),
        bb=float(record.get("bb", 1.0)),
        position=record.get("position", ""),
        num_players=int(record.get("num_players", 2)),
        hole_cards=tuple(record.get("hole_cards", [])),
        board=board,
        competition_id=record.get("competition_id", ""),
        observation_version=observation_version,
    )


def translate(
    record: dict[str, Any],
) -> Tuple[DecisionContext, ActionKind, Optional[float]]:
    """Full translation: record → (DecisionContext, ActionKind, amount).

    Returns the harness-ready context, action kind, and optional amount.
    This is the primary entry point for replay/validation.
    """
    ctx = context_from_record(
        record,
        observation_version=record.get("hand_id", ""),
    )
    kind = action_kind_from_string(record["action_taken"])
    amount = record.get("amount", 0)
    return ctx, kind, amount
