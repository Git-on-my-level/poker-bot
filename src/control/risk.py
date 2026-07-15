"""Commitment-envelope risk interface.

Risk calculates the allowed commitment envelope before strategy chooses
an action.  It raises ``RiskRejectedError`` on any rejection — it never
mutates an action to fold/check/call/all-in.  The caller must abort or
route to the rescue policy *without* silently rewriting the decision.

Gateway must submit exactly the risk-approved action/amount.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RiskRejectedError(Exception):
    """Risk contract rejected the proposed action/amount.

    The caller must NOT mutate the action to fold/check/all-in.
    Instead, abort the action pipeline and request admission suspension
    or delegate to the rescue policy.
    """

    def __init__(self, reason: str, action: str, amount: int | None):
        super().__init__(reason)
        self.reason = reason
        self.action = action
        self.amount = amount


@dataclass(frozen=True)
class RiskEnvelope:
    """Approved commitment envelope for a single observation context."""
    max_raise_amount: int
    max_bet_amount: int
    allow_all_in: bool = False
    approved: bool = True
    reason: str = ""


class RiskContract:
    """Determines the commitment envelope before strategy evaluation.

    ``approve()`` raises ``RiskRejectedError`` for any rejection.
    It never silently downgrades a raise to a call or defaults to fold.
    """

    def __init__(
        self,
        max_raise_bb: float = 10.0,
        max_bet_bb: float = 5.0,
        allow_all_in: bool = True,
        max_total_commitment_bb: float = 75.0,
    ):
        self._max_raise_bb = max_raise_bb
        self._max_bet_bb = max_bet_bb
        self._allow_all_in = allow_all_in
        self._max_total_commitment_bb = max_total_commitment_bb

    def compute_envelope(self, observation: dict[str, Any]) -> RiskEnvelope:
        bb = observation.get("bb", 0)
        if bb <= 0:
            return RiskEnvelope(max_raise_amount=0, max_bet_amount=0, approved=False,
                              reason="invalid big blind")

        max_raise = int(self._max_raise_bb * bb)
        max_bet = int(self._max_bet_bb * bb)
        my_stack = observation.get("my_stack", 0)
        max_total = int(self._max_total_commitment_bb * bb)
        if my_stack < max_total:
            max_raise = min(max_raise, my_stack)
            max_bet = min(max_bet, my_stack)

        return RiskEnvelope(
            max_raise_amount=max_raise,
            max_bet_amount=max_bet,
            allow_all_in=self._allow_all_in,
            approved=True,
            reason="",
        )

    def approve(self, action: str, amount: int | None, context: dict[str, Any]) -> None:
        """Validate the action/amount.  Raises ``RiskRejectedError`` on failure.

        The caller must never mutate a rejected action to fold/check.
        Missing or zero action information is an error.
        """
        if not action:
            raise RiskRejectedError("empty action name", action, amount)

        envelope = self.compute_envelope(context)

        if not envelope.approved:
            raise RiskRejectedError(
                f"risk envelope not approved: {envelope.reason}", action, amount
            )

        if action == "all_in":
            if not envelope.allow_all_in:
                raise RiskRejectedError(
                    "all_in not permitted by current envelope", action, amount
                )
            stack = context.get("my_stack", 0)
            if amount is not None and amount > stack:
                raise RiskRejectedError(
                    f"all_in amount {amount} exceeds stack {stack}", action, amount
                )
            if amount is not None and amount <= 0:
                raise RiskRejectedError(
                    f"all_in amount {amount} must be positive", action, amount
                )
            return

        if action in ("bet", "raise"):
            if amount is None or amount <= 0:
                raise RiskRejectedError(
                    f"{action} requires positive amount, got {amount}",
                    action, amount,
                )
            if action == "raise" and amount > envelope.max_raise_amount:
                raise RiskRejectedError(
                    f"raise amount {amount} exceeds max {envelope.max_raise_amount}",
                    action, amount,
                )
            if action == "bet" and amount > envelope.max_bet_amount:
                raise RiskRejectedError(
                    f"bet amount {amount} exceeds max {envelope.max_bet_amount}",
                    action, amount,
                )
            return

        if action in ("fold", "check", "call"):
            return

        raise RiskRejectedError(
            f"unknown action type: {action}", action, amount
        )

    def never_mutate_action(self, action: str, amount: int | None) -> tuple[str, int | None]:
        """Risk never mutates — gateway submits exactly the approved action."""
        return action, amount
