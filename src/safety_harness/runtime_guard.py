"""Narrow runtime shadow guard at the action submission seam.

Converts the actual table_state + final ActionDecision into a
DecisionContext, validates with the safety harness immediately before
submission, and emits structured local evidence for accept/reject.

Default mode is shadow: rejected validation logs/records but preserves
existing obligated action servicing and produces no extra Arena calls.
Opt-in enforce mode via SAFETY_HARNESS_MODE=shadow|enforce env var only;
in enforce mode, typed rejection blocks submission without substituting
fold/check/other action.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.safety_harness.decision_context import (
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)
from src.safety_harness.legacy_adapter import action_kind_from_string
from src.safety_harness.validator import validate_action

DEFAULT_EVIDENCE_DIR = Path("data/safety_guard")

_MODE_ENV = "SAFETY_HARNESS_MODE"
_VALID_MODES = frozenset({"shadow", "enforce"})


class GuardRejectionError(Exception):
    """Typed rejection in enforce mode — blocks submission without fabricating a substitute action."""

    def __init__(self, rejection: Rejection) -> None:
        self.rejection = rejection
        super().__init__(f"Guard rejected: {rejection.reason.name}: {rejection.detail}")


@dataclass
class GuardEvidence:
    """Structured evidence record emitted by the runtime guard.

    The `source` field distinguishes immutable evidence provenance:
    - ``"runtime"`` — written by RuntimeSafetyGuard in live/CI execution.
    - ``"test"`` — written by test harness (tmp evidence dir).
    - Any other value or missing — untagged, treated as provenance failure.
    """

    timestamp: str
    mode: str
    table_id: str
    hand_id: str
    street: str
    action: str
    amount: Optional[float]
    accepted: bool
    rejection_reason: Optional[str]
    rejection_detail: Optional[str]
    my_stack: float
    to_call: float
    pot: float
    legal_actions: list[str]
    min_amount: float
    max_amount: float
    competition_id: str
    position: str
    bb: float
    num_players: int
    source: str = "runtime"


def _resolve_mode() -> str:
    raw = os.environ.get(_MODE_ENV, "shadow").strip().lower()
    if raw not in _VALID_MODES:
        raw = "shadow"
    return raw


def _action_amount_from_decision(
    action_decision: Any,
) -> tuple[str, Optional[float]]:
    action = getattr(action_decision, "action", "")
    amount = getattr(action_decision, "amount", 0)
    if isinstance(amount, (int, float)) and amount > 0:
        return action, float(amount)
    return action, None


def build_context_from_table_state(
    table_state: Dict[str, Any],
    action: str,
) -> DecisionContext:
    """Build a DecisionContext from a live table_state dict and action string.

    Handles the exact field mapping from _extract_table_state() output.
    No fabricated stack or bounds — all values come from real table state.
    """
    allowed = table_state.get("allowed_actions", table_state.get("api_allowed_actions", []))
    if not isinstance(allowed, list):
        allowed = []

    legal = frozenset(
        action_kind_from_string(a)
        for a in allowed
        if a in {"fold", "check", "call", "raise", "bet", "all_in", "all-in"}
    )

    to_call = float(table_state.get("to_call", 0))
    my_stack = float(
        table_state.get("my_stack", table_state.get("stack", table_state.get("stackChips", 0)))
    )

    min_amount = float(table_state.get("min_raise", table_state.get("min_amount", to_call)))
    max_amount = float(table_state.get("max_raise", table_state.get("max_amount", my_stack)))

    if min_amount > max_amount:
        max_amount = min_amount
    if max_amount > my_stack:
        max_amount = my_stack

    board_raw = table_state.get("board")
    board = tuple(board_raw) if board_raw and isinstance(board_raw, list) else ()

    return DecisionContext(
        table_id=table_state.get("table_id", ""),
        hand_id=table_state.get("hand_id", ""),
        street=table_state.get("street", ""),
        legal_actions=legal,
        min_amount=min_amount,
        max_amount=max_amount,
        my_stack=my_stack,
        pot=float(table_state.get("pot", table_state.get("potChips", 0))),
        to_call=to_call,
        bb=float(table_state.get("bb", table_state.get("bigBlind", 2.0))),
        position=table_state.get("position", ""),
        num_players=int(table_state.get("num_players", 2)),
        hole_cards=tuple(table_state.get("hole_cards", [])),
        board=board,
        competition_id=table_state.get("competition_id", ""),
        observation_version=table_state.get("hand_id", ""),
    )


def _write_evidence(evidence: GuardEvidence, evidence_dir: Path) -> None:
    try:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        ts = evidence.timestamp.replace(":", "-").replace("+", "Z")
        filename = (
            f"guard_{evidence.mode}_{evidence.table_id}_{ts}.json"
        )
        filepath = evidence_dir / filename
        payload = asdict(evidence)
        filepath.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n"
        )
    except Exception:
        pass


class RuntimeSafetyGuard:
    """Narrow guard at the action submission seam.

    Default shadow: validates, records evidence, never blocks.
    Enforce: validates, blocks on rejection with GuardRejectionError.
    """

    def __init__(
        self,
        evidence_dir: str | Path = DEFAULT_EVIDENCE_DIR,
        mode: Optional[str] = None,
    ) -> None:
        self._mode = mode if mode and mode in _VALID_MODES else _resolve_mode()
        self._evidence_dir = Path(evidence_dir)

    @property
    def mode(self) -> str:
        return self._mode

    def check(
        self,
        table_state: Dict[str, Any],
        action_decision: Any,
    ) -> GuardEvidence:
        """Validate an action decision against the safety harness.

        Returns GuardEvidence with accept/reject status.
        In shadow mode: always returns evidence, never raises.
        In enforce mode: raises GuardRejectionError on rejection.

        The action_decision.action and action_decision.amount are never mutated.
        """
        action_str, amount = _action_amount_from_decision(action_decision)
        context = build_context_from_table_state(table_state, action_str)

        try:
            kind = action_kind_from_string(action_str)
        except KeyError:
            evidence = GuardEvidence(
                timestamp=datetime.now(timezone.utc).isoformat(),
                mode=self._mode,
                table_id=context.table_id,
                hand_id=context.hand_id,
                street=context.street,
                action=action_str,
                amount=amount,
                accepted=False,
                rejection_reason=RejectionReason.ILLEGAL_ACTION.name,
                rejection_detail=f"Unknown action: {action_str}",
                my_stack=context.my_stack,
                to_call=context.to_call,
                pot=context.pot,
                legal_actions=sorted(a.name for a in context.legal_actions),
                min_amount=context.min_amount,
                max_amount=context.max_amount,
                competition_id=context.competition_id,
                position=context.position,
                bb=context.bb,
                num_players=context.num_players,
            )
            _write_evidence(evidence, self._evidence_dir)
            if self._mode == "enforce":
                raise GuardRejectionError(
                    Rejection(
                        reason=RejectionReason.ILLEGAL_ACTION,
                        detail=f"Unknown action: {action_str}",
                        context=context,
                    )
                )
            return evidence

        result = validate_action(context, kind, amount)

        if isinstance(result, Rejection):
            evidence = GuardEvidence(
                timestamp=datetime.now(timezone.utc).isoformat(),
                mode=self._mode,
                table_id=context.table_id,
                hand_id=context.hand_id,
                street=context.street,
                action=action_str,
                amount=amount,
                accepted=False,
                rejection_reason=result.reason.name,
                rejection_detail=result.detail,
                my_stack=context.my_stack,
                to_call=context.to_call,
                pot=context.pot,
                legal_actions=sorted(a.name for a in context.legal_actions),
                min_amount=context.min_amount,
                max_amount=context.max_amount,
                competition_id=context.competition_id,
                position=context.position,
                bb=context.bb,
                num_players=context.num_players,
            )
            _write_evidence(evidence, self._evidence_dir)
            if self._mode == "enforce":
                raise GuardRejectionError(result)
            return evidence

        evidence = GuardEvidence(
            timestamp=datetime.now(timezone.utc).isoformat(),
            mode=self._mode,
            table_id=context.table_id,
            hand_id=context.hand_id,
            street=context.street,
            action=action_str,
            amount=amount,
            accepted=True,
            rejection_reason=None,
            rejection_detail=None,
            my_stack=context.my_stack,
            to_call=context.to_call,
            pot=context.pot,
            legal_actions=sorted(a.name for a in context.legal_actions),
            min_amount=context.min_amount,
            max_amount=context.max_amount,
            competition_id=context.competition_id,
            position=context.position,
            bb=context.bb,
            num_players=context.num_players,
        )
        _write_evidence(evidence, self._evidence_dir)
        return evidence
