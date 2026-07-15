"""Drain release gate — enforces DrainReleaseProof before DRAINING exit.

DRAINING→COMPLETED or REVIEW_REQUIRED must have a *fresh* positive proof
newer than the persisted last_action_ack_time (read from DB by the
LifecycleController). BUSTED is always allowed.

Proof validation is performed atomically inside the LifecycleController's
transition transaction — the gate delegates, so ack_time cannot be faked
by the caller.
"""
from __future__ import annotations

from .models import DrainReleaseProof, LifecycleState


class DrainReleaseBlockedError(Exception):
    """DRAINING exit rejected — proof invalid, stale, or missing."""


class DrainReleaseGate:
    """Delegates DRAINING exit proof enforcement to LifecycleController.

    The controller validates proof freshness against its own persisted
    ``last_action_ack_time`` — callers cannot supply a fake ack time.
    """

    def require_proof_before_exit(
        self,
        run_id: str,
        controller: Any,
        target: LifecycleState,
        proof: DrainReleaseProof | None,
    ):
        if target == LifecycleState.BUSTED:
            return controller.transition_to_busted()

        if proof is None:
            raise DrainReleaseBlockedError(
                f"run={run_id}: DrainReleaseProof required for DRAINING→{target.name}"
            )

        if target == LifecycleState.COMPLETED:
            return controller.transition_to_completed(proof=proof)
        elif target == LifecycleState.REVIEW_REQUIRED:
            return controller.transition_to_review_required(proof=proof)
        else:
            raise DrainReleaseBlockedError(
                f"run={run_id}: invalid drain exit target: {target.name}"
            )
