"""Phase 8.2: Fake Arena client for integration and chaos tests.

Provides deterministic simulation of Arena API:
- Joins, rebuys, action submissions
- Out-of-order observations
- Action ambiguity
- Stale leases
- Restart/recovery snapshots
- Duplicate writer detection
"""
from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from src.control.models import LifecycleState


class FakeArena:
    """Deterministic fake Arena for testing.

    Simulates the Arena API with configurable behavior for:
    - Normal operation
    - Out-of-order observations (O3)
    - Action ambiguity
    - Stale leases
    - Restart/recovery scenarios
    """

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._call_log: list[dict[str, Any]] = []
        self._tables: dict[str, dict[str, Any]] = {}
        self._actions: dict[str, list[dict[str, Any]]] = {}
        self._competitions: dict[str, dict[str, Any]] = {}
        self._paused = False

        # Chaos configuration
        self.inject_o3_observations: bool = False
        self.inject_ambiguous_actions: bool = False
        self.inject_stale_leases: bool = False
        self.inject_network_failures: bool = False
        self.o3_probability: float = 0.1
        self.failure_count: int = 0
        self.max_failures: int = 5

    @property
    def call_log(self) -> list[dict[str, Any]]:
        return list(self._call_log)

    def reset_call_log(self) -> None:
        self._call_log.clear()

    def _record_call(self, method: str, args: tuple, kwargs: dict, result: Any) -> None:
        self._call_log.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": method,
            "args": args,
            "kwargs": kwargs,
            "result": result,
        })

    def add_competition(self, competition_id: str, state: str = "available") -> None:
        self._competitions[competition_id] = {
            "competition_id": competition_id,
            "state": state,
            "tables": [],
        }

    def add_table(self, table_id: str, competition_id: str, stack_chips: int = 1000) -> None:
        self._tables[table_id] = {
            "table_id": table_id,
            "competition_id": competition_id,
            "stack_chips": stack_chips,
            "state": "active",
            "hand_id": None,
            "pending_action": None,
        }
        if competition_id in self._competitions:
            self._competitions[competition_id]["tables"].append(table_id)

    def set_pending_action(self, table_id: str, action_required: bool = True) -> None:
        if table_id in self._tables:
            self._tables[table_id]["pending_action"] = {
                "action_required": action_required,
                "allowed_actions": ["fold", "check", "call", "raise"] if action_required else [],
                "hand_id": f"hand-{uuid.uuid4().hex[:8]}",
            }

    # ── Arena API surface ──────────────────────────────────────────────

    def join(self, competition_id: str) -> dict[str, Any]:
        if self._paused:
            raise RuntimeError("arena is paused")
        if self.inject_network_failures and self.failure_count < self.max_failures:
            self.failure_count += 1
            raise ConnectionError("simulated network failure during join")
        resp = {"status": "joined", "competition_id": competition_id}
        self._record_call("join", (competition_id,), {}, resp)
        return resp

    def rebuy(self, competition_id: str) -> dict[str, Any]:
        if self._paused:
            raise RuntimeError("arena is paused")
        resp = {"status": "rebought", "competition_id": competition_id}
        self._record_call("rebuy", (competition_id,), {}, resp)
        return resp

    def submit_action(self, table_id: str, action: str, amount: int | None = None,
                      message: str = "", reasoning: str = "") -> dict[str, Any]:
        if self._paused:
            raise RuntimeError("arena is paused")
        if self.inject_network_failures and self.failure_count < self.max_failures:
            self.failure_count += 1
            raise ConnectionError("simulated network failure during submit_action")

        if self.inject_stale_leases:
            raise PermissionError("simulated stale lease rejection")

        if self.inject_ambiguous_actions:
            return {
                "status": "ambiguous",
                "nonce": f"nonce-{uuid.uuid4().hex[:8]}",
                "table_id": table_id,
            }

        resp = {
            "status": "ok",
            "table_id": table_id,
            "action": action,
            "amount": amount,
            "nonce": f"nonce-{uuid.uuid4().hex[:8]}",
        }
        self._record_call("submit_action", (table_id, action, amount), {}, resp)
        return resp

    def pending_actions(self) -> list[dict[str, Any]]:
        if self._paused:
            raise RuntimeError("arena is paused")

        results: list[dict[str, Any]] = []
        for table_id, table in self._tables.items():
            if table.get("pending_action") and table["pending_action"]["action_required"]:
                observation = {
                    "table_id": table_id,
                    "hand_id": table["pending_action"]["hand_id"],
                    "allowed_actions": table["pending_action"]["allowed_actions"],
                    "my_stack": table.get("stack_chips", 1000),
                    "competition_id": table.get("competition_id", ""),
                    "pending_action_observed": True,
                }
                results.append(observation)

        if self.inject_o3_observations and results:
            import random
            rng = random.Random(self._seed + len(self._call_log))
            if rng.random() < self.o3_probability:
                results.reverse()

        return results

    def status(self) -> dict[str, Any]:
        return {
            "status": "paused" if self._paused else "active",
            "tables": len(self._tables),
            "competitions": len(self._competitions),
        }

    # ── Chaos controls ─────────────────────────────────────────────────

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        self.failure_count = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "tables": copy.deepcopy(self._tables),
            "competitions": copy.deepcopy(self._competitions),
            "call_log": copy.deepcopy(self._call_log),
            "failure_count": self.failure_count,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self._tables = copy.deepcopy(snap.get("tables", {}))
        self._competitions = copy.deepcopy(snap.get("competitions", {}))
        self._call_log = copy.deepcopy(snap.get("call_log", []))
        self.failure_count = snap.get("failure_count", 0)


class FakeArenaFactory:
    """Produces pre-configured fake arenas for specific test scenarios."""

    @staticmethod
    def normal_arena(seed: int = 42) -> FakeArena:
        arena = FakeArena(seed=seed)
        arena.add_competition("comp-1")
        for i in range(1, 4):
            arena.add_table(f"t-{i}", "comp-1", stack_chips=1000)
            arena.set_pending_action(f"t-{i}")
        return arena

    @staticmethod
    def o3_arena(seed: int = 42) -> FakeArena:
        arena = FakeArenaFactory.normal_arena(seed)
        arena.inject_o3_observations = True
        arena.o3_probability = 1.0
        return arena

    @staticmethod
    def ambiguous_arena(seed: int = 42) -> FakeArena:
        arena = FakeArenaFactory.normal_arena(seed)
        arena.inject_ambiguous_actions = True
        return arena

    @staticmethod
    def stale_lease_arena(seed: int = 42) -> FakeArena:
        arena = FakeArenaFactory.normal_arena(seed)
        arena.inject_stale_leases = True
        return arena

    @staticmethod
    def flaky_arena(seed: int = 42, max_failures: int = 3) -> FakeArena:
        arena = FakeArenaFactory.normal_arena(seed)
        arena.inject_network_failures = True
        arena.max_failures = max_failures
        return arena

    @staticmethod
    def recovery_arena(seed: int = 42) -> FakeArena:
        arena = FakeArenaFactory.normal_arena(seed)
        arena.add_competition("comp-2")
        arena.add_table("t-recovery", "comp-2", stack_chips=500)
        arena.set_pending_action("t-recovery")
        return arena
