"""Certified rescue policy.

A pinned complete Tournament-certified rescue policy allowed only on
action-plane policy-health failure, never because lifecycle is paused.
Must handle all legal contexts and emit the same evidence chain.

This policy MUST NOT be invoked as a governance-driven check/fold
fallback during lifecycle pause, draining, or any lifecycle state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RescuePolicyError(Exception):
    """Rescue policy cannot handle the given context or is misapplied."""


@dataclass
class RescuePolicy:
    """Tournament-certified fallback that emits the same evidence format.

    Only activated on primary policy-health failure.  Never activated by
    lifecycle pause, DRAINING, REVIEW_REQUIRED, or any governance signal.
    """

    certification_hash: str
    version: str = "1.0"

    def evaluate(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Conservative fold-by-default but never check-fold when an action is required."""
        allowed = observation.get("allowed_actions", [])
        if "fold" in allowed:
            return {
                "action": "fold",
                "amount": None,
                "reasoning": "rescue: fold-by-default",
                "source": "rescue_policy",
                "governance_override": False,
            }
        if "check" in allowed:
            return {
                "action": "check",
                "amount": None,
                "reasoning": "rescue: check-when-free",
                "source": "rescue_policy",
                "governance_override": False,
            }
        if "call" in allowed:
            return {
                "action": "call",
                "amount": None,
                "reasoning": "rescue: call-when-forced",
                "source": "rescue_policy",
                "governance_override": False,
            }
        raise RescuePolicyError(f"no legal rescue action in context: {allowed}")

    def is_certified(self, expected_hash: str) -> bool:
        return self.certification_hash == expected_hash
