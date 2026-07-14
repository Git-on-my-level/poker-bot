"""Deterministic fake Arena command state machine.

One observation → at most one command. Enforces:
- No duplicate dispatch per observation.
- Stale observation rejection (newer hand_id exists).
- Illegal command sequence rejection.
- Monotonic ledger.
"""
from __future__ import annotations

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)
from src.safety_harness.validator import validate_action


class ArenaStateMachine:
    """Deterministic fake Arena for testing decision safety.

    Tracks one pending observation and allows at most one command per observation.
    Rejects stale observations for hands that have already been dispatched.
    """

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._ledger: list[dict] = []
        self._dispatched_hand_ids: set[str] = set()
        self._current_context: DecisionContext | None = None
        self._command_issued: bool = False

    def observe(self, context: DecisionContext) -> bool | Rejection:
        """Accept a new observation. Rejects stale observations for dispatched hands."""
        if context.hand_id in self._dispatched_hand_ids:
            return Rejection(
                reason=RejectionReason.STALE_OBSERVATION,
                detail=f"Rejected stale observation for already-dispatched hand {context.hand_id}",
                context=context,
            )
        self._current_context = context
        self._command_issued = False
        return True

    def submit(
        self, context: DecisionContext, kind: ActionKind, amount: float | None = None
    ) -> ActionIntent | Rejection:
        """Submit a command. Rejects if no pending observation or already issued."""
        if self._current_context is None:
            return Rejection(
                reason=RejectionReason.DUPLICATE_COMMAND,
                detail="No pending observation — submit requires observe first",
                context=context,
            )
        if self._command_issued:
            return Rejection(
                reason=RejectionReason.DUPLICATE_COMMAND,
                detail=f"Already issued command for hand {context.hand_id}",
                context=context,
            )
        if context.hand_id != self._current_context.hand_id:
            return Rejection(
                reason=RejectionReason.STALE_OBSERVATION,
                detail=f"Context hand {context.hand_id} != current hand {self._current_context.hand_id}",
                context=context,
            )

        result = validate_action(context, kind, amount)
        if isinstance(result, Rejection):
            return result

        self._command_issued = True
        self._dispatched_hand_ids.add(context.hand_id)
        self._ledger.append({
            "table_id": context.table_id,
            "hand_id": context.hand_id,
            "action": kind.name,
            "amount": result.amount,
            "stack": context.my_stack,
        })
        return result

    def ledger(self) -> list[dict]:
        return list(self._ledger)
