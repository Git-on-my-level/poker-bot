"""Fencing and ambiguous-result reconciliation.

One active writer per table/run. Gateway rejects stale lease generation.
Action HTTP ambiguity re-fetches pending nonce/history before retry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class FenceState(Enum):
    ACTIVE = auto()
    STALE = auto()
    REVOKED = auto()


@dataclass
class FenceManager:
    """Tracks fencing generations across a single host."""

    current_generation: int = 0
    _revoked: set[int] = field(default_factory=set)

    def new_generation(self) -> int:
        self.current_generation += 1
        return self.current_generation

    def revoke_below(self, generation: int) -> int:
        revoked = {g for g in range(generation) if g not in self._revoked}
        self._revoked.update(revoked)
        return len(revoked)

    def is_valid(self, generation: int) -> bool:
        return generation == self.current_generation and generation not in self._revoked

    def state(self, generation: int) -> FenceState:
        if generation in self._revoked:
            return FenceState.REVOKED
        if generation == self.current_generation:
            return FenceState.ACTIVE
        return FenceState.STALE


@dataclass
class AmbiguousResultResolver:
    """After an ambiguous submission, re-fetch pending actions before retry."""

    pending_nonces: set[str] = field(default_factory=set)
    resolved: dict[str, bool] = field(default_factory=dict)

    def register_attempt(self, nonce: str) -> None:
        self.pending_nonces.add(nonce)

    def resolve(self, nonce: str, confirmed: bool) -> None:
        self.resolved[nonce] = confirmed
        self.pending_nonces.discard(nonce)

    def is_ambiguous(self, nonce: str) -> bool:
        return nonce in self.pending_nonces and nonce not in self.resolved

    def pending_count(self) -> int:
        return len(self.pending_nonces - set(self.resolved.keys()))
