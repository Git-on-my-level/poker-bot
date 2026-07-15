"""Pure action runtime wrapper.

Extracts observation → pinned strategy → risk contract → exact legal action
→ intent → gateway submission.

Risk NEVER mutates an action to fold/check/all-in — rejection raises
``RiskRejectedError``, which must trigger admission suspension.

A policy that returns an empty dict (``{}``) or no valid action raises
``PolicyOutputError`` — the runtime must never silently default to fold.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol


class PolicyOutputError(Exception):
    """Policy returned no valid action.

    An empty or missing action from the policy evaluator is a hard error.
    The action runtime must never silently default to ``fold``.
    """
    def __init__(self, policy_output: dict[str, Any]):
        super().__init__(f"policy output has no valid action: {policy_output}")
        self.policy_output = policy_output


class PolicyEvaluator(Protocol):
    def evaluate(self, observation: dict[str, Any]) -> dict[str, Any]: ...


class RiskContract(Protocol):
    def approve(self, action: str, amount: int | None, context: dict[str, Any]) -> None: ...


@dataclass(frozen=True)
class ActionChain:
    """Immutable action chain — once created, never modified.

    ``submit()`` returns a NEW chain with ``submitted=True``.
    """
    chain_id: str
    observation: dict[str, Any]
    policy_output: dict[str, Any]
    risk_approved: bool
    action: str
    amount: int | None
    intent_id: str
    submitted: bool = False
    submission_result: dict[str, Any] | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def mark_submitted(self, result: dict[str, Any] | None) -> "ActionChain":
        return ActionChain(
            chain_id=self.chain_id,
            observation=self.observation,
            policy_output=self.policy_output,
            risk_approved=self.risk_approved,
            action=self.action,
            amount=self.amount,
            intent_id=self.intent_id,
            submitted=True,
            submission_result=result,
            created_at=self.created_at,
        )


class ActionRuntime:
    """Orchestrates observation through submission with complete evidence.

    Risk rejection raises ``RiskRejectedError`` — the caller must abort
    and request admission suspension, never silently fall back to fold.
    """

    def __init__(
        self,
        policy: PolicyEvaluator,
        risk: RiskContract,
        gateway: Any,
    ):
        self._policy = policy
        self._risk = risk
        self._gateway = gateway

    def process(
        self,
        observation: dict[str, Any],
        run_id: str,
        expected_state_version: int,
        fencing_generation: int,
    ) -> ActionChain:
        chain_id = f"ac-{uuid.uuid4().hex[:12]}"

        policy_output = self._policy.evaluate(observation)
        if not policy_output or "action" not in policy_output or not policy_output["action"]:
            raise PolicyOutputError(policy_output)
        raw_action = policy_output["action"]
        raw_amount = policy_output.get("amount")

        risk_approved = True
        try:
            self._risk.approve(raw_action, raw_amount, observation)
        except Exception:
            risk_approved = False
            raise

        intent_id = f"intent-{uuid.uuid4().hex[:12]}"

        return ActionChain(
            chain_id=chain_id,
            observation=observation,
            policy_output=policy_output,
            risk_approved=risk_approved,
            action=raw_action,
            amount=raw_amount,
            intent_id=intent_id,
        )

    def submit(
        self,
        chain: ActionChain,
        run_id: str,
        expected_state_version: int,
        fencing_generation: int,
    ) -> ActionChain:
        from .gateway import GatewayCommand

        cmd = GatewayCommand(
            command_type="SubmitAction",
            idempotency_key=chain.intent_id,
            run_id=run_id,
            expected_state_version=expected_state_version,
            fencing_generation=fencing_generation,
            payload={
                "table_id": chain.observation.get("table_id", ""),
                "action": chain.action,
                "amount": chain.amount,
            },
        )

        result = self._gateway.submit(cmd)
        return chain.mark_submitted(
            result.arena_response if result.success else {"error": result.error}
        )
