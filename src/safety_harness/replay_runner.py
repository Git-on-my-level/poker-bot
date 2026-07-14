"""Deterministic incident replay runner.

Replays observation→command sequences against the validator and Arena state machine.
Each replay returns a list of (observation_index, intent_or_rejection, ledger_entry_or_None).
"""
from __future__ import annotations

from typing import Any

from src.safety_harness.arena_state_machine import ArenaStateMachine
from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    DecisionContext,
    Rejection,
    RejectionReason,
)


def _action_kind_map() -> dict[str, ActionKind]:
    return {
        "fold": ActionKind.FOLD,
        "check": ActionKind.CHECK,
        "call": ActionKind.CALL,
        "raise": ActionKind.RAISE,
        "all_in": ActionKind.ALL_IN,
    }


def _make_context_from_obs(obs: dict[str, Any]) -> DecisionContext:
    action_map = _action_kind_map()
    legal_actions = frozenset(
        action_map[a] for a in obs["allowed_actions"] if a in action_map
    )
    return DecisionContext(
        table_id=obs["table_id"],
        hand_id=obs["hand_id"],
        street=obs["street"],
        legal_actions=legal_actions,
        min_amount=obs.get("min_amount", obs["to_call"]),
        max_amount=obs.get("max_amount", obs["my_stack"]),
        my_stack=obs["my_stack"],
        pot=obs["pot"],
        to_call=obs["to_call"],
        bb=obs["bb"],
        position=obs["position"],
        num_players=obs["num_players"],
        hole_cards=tuple(obs["hole_cards"]),
        board=tuple(obs.get("board", [])),
        competition_id=obs["competition_id"],
    )


ReplayEntry = tuple[int, ActionIntent | Rejection, dict[str, Any] | None]


def replay_sequence(
    observations: list[dict[str, Any]], seed: int = 42
) -> list[ReplayEntry]:
    """Replay a list of observations through the Arena state machine.

    Each observation is turned into a DecisionContext, observed, then the
    recorded action+amount is submitted. Results are collected as
    (index, ActionIntent|Rejection, ledger_entry|None).

    The replay stops early if a Rejection is encountered.
    """
    sm = ArenaStateMachine(seed=seed)
    results: list[ReplayEntry] = []
    action_map = _action_kind_map()

    for i, obs in enumerate(observations):
        ctx = _make_context_from_obs(obs)
        obs_result = sm.observe(ctx)
        if isinstance(obs_result, Rejection):
            results.append((i, obs_result, None))
            break

        action_kind = action_map[obs["action_taken"]]
        amount = obs["amount"]
        submit_result = sm.submit(ctx, action_kind, amount=amount)

        ledger_entry = sm.ledger()[-1] if isinstance(submit_result, ActionIntent) and sm.ledger() else None
        results.append((i, submit_result, ledger_entry))

        if isinstance(submit_result, Rejection):
            break

    return results
