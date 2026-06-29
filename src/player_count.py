"""Player-count resolution helpers for live poker decision paths.

Tournament and Playground adapters do not always use the same field names.
This module centralizes the aliases so missing ``num_players`` never silently
turns a multiway hand into a heads-up decision.
"""

from __future__ import annotations

from typing import Any, Mapping


_ACTIVE_STATUSES = {
    "",
    "active",
    "inhand",
    "in_hand",
    "sittingin",
    "sitting_in",
    "sitting in",
}
_EMPTY_STATUSES = {
    "empty",
    "inactive",
    "sitting_out",
    "sitting out",
    "sittingout",
    "eliminated",
}


def _coerce_positive_int(value: Any) -> int | None:
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        return None
    return ivalue if ivalue > 0 else None


def _seat_counts_as_active(seat: Mapping[str, Any]) -> bool:
    status = str(seat.get("status", "")).strip().lower()
    if status in _EMPTY_STATUSES:
        return False
    if status in _ACTIVE_STATUSES:
        return True
    return bool(
        seat.get("agentId")
        or seat.get("holeCards") is not None
        or seat.get("stackChips") is not None
        or seat.get("currentBetChips") is not None
    )


def resolve_num_players(table_state: Mapping[str, Any], *, fallback: int | None = 6) -> int:
    """Resolve active players from all known live-state aliases.

    Order of trust:
    1. explicit player-count fields
    2. explicit opponent-count fields + hero
    3. active seats / players arrays
    4. conservative fallback, defaulting to 6 instead of heads-up
    """
    for key in ("num_players", "playerCount", "player_count", "activePlayerCount"):
        count = _coerce_positive_int(table_state.get(key))
        if count is not None:
            return max(2, count)

    for key in ("opponent_count", "num_opponents", "opponentCount"):
        opp_count = _coerce_positive_int(table_state.get(key))
        if opp_count is not None:
            return max(2, opp_count + 1)

    for key in ("seats", "players"):
        entries = table_state.get(key)
        if isinstance(entries, list) and entries:
            active = [p for p in entries if isinstance(p, Mapping) and _seat_counts_as_active(p)]
            return max(2, len(active) or len(entries))

    if fallback is None:
        raise ValueError("Cannot resolve active player count from table_state")
    return max(2, int(fallback))
