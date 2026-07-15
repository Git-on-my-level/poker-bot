"""Versioned lifecycle transition table.

Defines every legal transition between LifecycleState values. BUSTED
has no outgoing transition. DRAINING cannot become AVAILABLE.
"""
from __future__ import annotations

from .models import LifecycleState

TRANSITION_VERSION = 1

LEGAL_TRANSITIONS: dict[LifecycleState, set[LifecycleState]] = {
    LifecycleState.UNREGISTERED: {
        LifecycleState.AVAILABLE,
    },
    LifecycleState.AVAILABLE: {
        LifecycleState.JOINING,
        LifecycleState.PAUSED_NO_NEW_ENTRY,
    },
    LifecycleState.JOINING: {
        LifecycleState.SEATED,
        LifecycleState.AVAILABLE,
        LifecycleState.PAUSED_NO_NEW_ENTRY,
    },
    LifecycleState.SEATED: {
        LifecycleState.HAND_IN_PROGRESS,
        LifecycleState.DRAINING,
        LifecycleState.PAUSED_NO_NEW_ENTRY,
    },
    LifecycleState.HAND_IN_PROGRESS: {
        LifecycleState.SEATED,
        LifecycleState.DRAINING,
        LifecycleState.PAUSED_NO_NEW_ENTRY,
    },
    LifecycleState.DRAINING: {
        LifecycleState.COMPLETED,
        LifecycleState.REVIEW_REQUIRED,
        LifecycleState.BUSTED,
    },
    LifecycleState.PAUSED_NO_NEW_ENTRY: {
        LifecycleState.REVIEW_REQUIRED,
        LifecycleState.AVAILABLE,
    },
    LifecycleState.REVIEW_REQUIRED: {
        LifecycleState.RECOVERY_APPROVED,
        LifecycleState.BUSTED,
    },
    LifecycleState.RECOVERY_APPROVED: {
        LifecycleState.DRAINING,
        LifecycleState.AVAILABLE,
    },
    LifecycleState.BUSTED: set(),
    LifecycleState.COMPLETED: set(),
}


def is_legal(from_state: LifecycleState, to_state: LifecycleState) -> bool:
    return to_state in LEGAL_TRANSITIONS.get(from_state, set())


def transitions_from(state: LifecycleState) -> set[LifecycleState]:
    return LEGAL_TRANSITIONS.get(state, set())


def is_terminal(state: LifecycleState) -> bool:
    return state in (LifecycleState.BUSTED, LifecycleState.COMPLETED)
