"""Safety harness action validator — pure function, no side effects."""
from __future__ import annotations

from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)


def validate_action(
    context: DecisionContext, kind: ActionKind, amount: float | None = None
) -> ActionIntent | Rejection:
    """Validate that an action is legal and the amount is within bounds.

    Returns ActionIntent on success, Rejection on failure.
    Never mutates context or creates side effects.
    """
    if kind not in context.legal_actions:
        return Rejection(
            reason=RejectionReason.ILLEGAL_ACTION,
            detail=f"Action {kind.name} is not legal. Allowed: {[a.name for a in sorted(context.legal_actions, key=lambda x: x.name)]}",
            context=context,
        )

    if kind == ActionKind.FOLD or kind == ActionKind.CHECK:
        resolved_amount = amount if amount is not None else 0.0
        if kind == ActionKind.CHECK and context.to_call > 0:
            return Rejection(
                reason=RejectionReason.ILLEGAL_ACTION,
                detail=f"Cannot check when to_call={context.to_call} > 0",
                context=context,
            )
        return ActionIntent(kind=kind, amount=resolved_amount, context=context)

    if kind == ActionKind.CALL:
        resolved_amount = amount if amount is not None else context.to_call
        if resolved_amount != context.to_call:
            return Rejection(
                reason=RejectionReason.AMOUNT_OUT_OF_RANGE,
                detail=f"Call amount {resolved_amount} != to_call {context.to_call}",
                context=context,
            )
        if resolved_amount > context.my_stack:
            return Rejection(
                reason=RejectionReason.AMOUNT_EXCEEDS_STACK,
                detail=f"Call amount {resolved_amount} exceeds observed stack {context.my_stack}",
                context=context,
            )
        return ActionIntent(kind=kind, amount=resolved_amount, context=context)

    if kind == ActionKind.RAISE:
        resolved_amount = amount if amount is not None else context.min_amount
        if resolved_amount > context.my_stack:
            return Rejection(
                reason=RejectionReason.AMOUNT_EXCEEDS_STACK,
                detail=f"Raise amount {resolved_amount} exceeds observed stack {context.my_stack}",
                context=context,
            )
        if resolved_amount < context.min_amount:
            return Rejection(
                reason=RejectionReason.AMOUNT_OUT_OF_RANGE,
                detail=f"Raise amount {resolved_amount} below min {context.min_amount}",
                context=context,
            )
        if resolved_amount > context.max_amount:
            return Rejection(
                reason=RejectionReason.AMOUNT_OUT_OF_RANGE,
                detail=f"Raise amount {resolved_amount} above max {context.max_amount}",
                context=context,
            )
        return ActionIntent(kind=kind, amount=resolved_amount, context=context)

    if kind == ActionKind.ALL_IN:
        resolved_amount = amount if amount is not None else context.my_stack
        if resolved_amount > context.my_stack:
            return Rejection(
                reason=RejectionReason.AMOUNT_EXCEEDS_STACK,
                detail=f"All-in amount {resolved_amount} exceeds observed stack {context.my_stack}",
                context=context,
            )
        return ActionIntent(kind=kind, amount=resolved_amount, context=context)

    return Rejection(
        reason=RejectionReason.ILLEGAL_ACTION,
        detail=f"Unknown action kind: {kind}",
        context=context,
    )
