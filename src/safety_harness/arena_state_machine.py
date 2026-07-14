"""Deterministic fake Arena command state machine.

One observation → at most one command. Enforces:
- No duplicate dispatch per observation (hand_id + observation_version).
- No duplicate delivery (same observation_version re-observed).
- Stale observation rejection (newer version exists for same hand_id).
- Ambiguous transport outcome — non-retryable until reconciled.
- Restart/reconstruction from ledger.
- Monotonic ledger.
"""
from __future__ import annotations

from typing import Optional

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
    Uses (hand_id, observation_version) pair as decision identity.
    """

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._ledger: list[dict] = []
        self._dispatched_hand_ids: set[str] = set()
        self._dispatched_identities: set[tuple[str, str]] = set()
        self._observed_identities: set[tuple[str, str]] = set()
        self._observed_versions: dict[str, str] = {}
        self._ambiguous_commands: set[str] = set()
        self._confirmed_commands: set[str] = set()
        self._current_context: DecisionContext | None = None
        self._command_issued: bool = False

    def _identity(self, ctx: DecisionContext) -> tuple[str, str]:
        return (ctx.hand_id, ctx.observation_version)

    def _command_id(self, ctx: DecisionContext) -> str:
        return f"{ctx.hand_id}:{ctx.observation_version}"

    def observe(self, context: DecisionContext) -> bool | Rejection:
        identity = self._identity(context)
        cid = self._command_id(context)

        if cid in self._ambiguous_commands:
            return Rejection(
                reason=RejectionReason.AMBIGUOUS_COMMAND,
                detail=f"Ambiguous command pending for {cid} — reconcile before re-observing",
                context=context,
            )

        if identity in self._observed_identities or identity in self._dispatched_identities:
            return Rejection(
                reason=RejectionReason.DUPLICATE_DELIVERY,
                detail=f"Duplicate delivery of {context.hand_id} version {context.observation_version}",
                context=context,
            )

        if context.hand_id in self._observed_versions:
            current_version = self._observed_versions[context.hand_id]
            if context.observation_version < current_version:
                return Rejection(
                    reason=RejectionReason.STALE_OBSERVATION,
                    detail=f"Stale version {context.observation_version} < {current_version} for hand {context.hand_id}",
                    context=context,
                )

        if context.hand_id in self._dispatched_hand_ids and not (
            context.hand_id in self._observed_versions
            and context.observation_version > self._observed_versions[context.hand_id]
        ):
            return Rejection(
                reason=RejectionReason.STALE_OBSERVATION,
                detail=f"Rejected stale observation for hand {context.hand_id} — already dispatched with no newer version",
                context=context,
            )

        self._observed_identities.add(identity)
        self._observed_versions[context.hand_id] = max(
            context.observation_version,
            self._observed_versions.get(context.hand_id, ""),
        )
        self._current_context = context
        self._command_issued = False
        return True

    def submit(
        self,
        context: DecisionContext,
        kind: ActionKind,
        amount: float | None = None,
        ambiguous: bool = False,
    ) -> ActionIntent | Rejection:
        identity = self._identity(context)
        cid = self._command_id(context)

        if cid in self._ambiguous_commands:
            return Rejection(
                reason=RejectionReason.AMBIGUOUS_COMMAND,
                detail=f"Ambiguous command pending for {cid}",
                context=context,
            )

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
        current_identity = self._identity(self._current_context)
        if identity != current_identity:
            return Rejection(
                reason=RejectionReason.STALE_OBSERVATION,
                detail=f"Context identity {identity} != current {current_identity}",
                context=context,
            )

        result = validate_action(context, kind, amount)
        if isinstance(result, Rejection):
            return result

        entry = {
            "table_id": context.table_id,
            "hand_id": context.hand_id,
            "observation_version": context.observation_version,
            "command_id": cid,
            "action": kind.name,
            "amount": result.amount,
            "stack": context.my_stack,
            "status": "pending" if ambiguous else "confirmed",
        }

        if ambiguous:
            self._ambiguous_commands.add(cid)
        else:
            self._confirmed_commands.add(cid)

        self._command_issued = True
        self._dispatched_hand_ids.add(context.hand_id)
        self._dispatched_identities.add(identity)
        self._observed_versions[context.hand_id] = max(
            context.observation_version,
            self._observed_versions.get(context.hand_id, ""),
        )
        self._ledger.append(entry)
        return result

    def reconcile(self, command_id: str, confirmed: bool) -> bool:
        if command_id not in self._ambiguous_commands:
            return False
        self._ambiguous_commands.discard(command_id)
        parts = command_id.split(":", 1)
        hand_id = parts[0]
        version = parts[1] if len(parts) > 1 else ""
        identity = (hand_id, version)
        if confirmed:
            self._confirmed_commands.add(command_id)
            for i, entry in enumerate(self._ledger):
                if entry.get("command_id") == command_id:
                    self._ledger[i]["status"] = "confirmed"
                    break
        else:
            for i, entry in enumerate(self._ledger):
                if entry.get("command_id") == command_id:
                    self._ledger[i]["status"] = "rejected"
                    break
            self._dispatched_identities.discard(identity)
            self._dispatched_hand_ids.discard(hand_id)
            self._observed_identities.discard(identity)
            if hand_id in self._observed_versions and self._observed_versions[hand_id] == version:
                del self._observed_versions[hand_id]
        return True

    @staticmethod
    def restart_from_ledger(
        ledger: list[dict], seed: int = 42
    ) -> ArenaStateMachine:
        sm = ArenaStateMachine(seed=seed)
        for entry in ledger:
            hand_id = entry["hand_id"]
            version = entry.get("observation_version", "")
            identity = (hand_id, version)
            cid = entry.get("command_id", f"{hand_id}:{version}")
            sm._dispatched_hand_ids.add(hand_id)
            sm._dispatched_identities.add(identity)
            sm._observed_identities.add(identity)
            sm._observed_versions[hand_id] = max(
                version, sm._observed_versions.get(hand_id, "")
            )
            status = entry.get("status", "confirmed")
            if status == "pending":
                sm._ambiguous_commands.add(cid)
            elif status == "confirmed":
                sm._confirmed_commands.add(cid)
            sm._ledger.append(dict(entry))
        return sm

    def ledger(self) -> list[dict]:
        return list(self._ledger)
