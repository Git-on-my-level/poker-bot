#!/usr/bin/env python3
"""Main entry point for the Scaling Forever poker bot.

Supports two competition modes:
- eval: Eval S1 (PVE benchmark vs reference panel)
- playground: Playground S1 (PVP poker tables)

Usage:
    python -m src.main --competition eval
    python -m src.main --competition playground --verbose
    python -m src.main --competition eval --hands-limit 100

The bot loops continuously, polling for pending actions and submitting
decisions via the decision engine. State persists across restarts
via a JSON state file.

Robustness features:
- Circuit breaker: consecutive error counter with exponential backoff
- Crash recovery: auto-resume via benchmark_status() on startup
- Re-poll after conflict: API 409 triggers fresh pending_actions fetch
- stillOurTurn re-act loop: re-decide and re-submit when still our turn
- Atomic writes for state persistence
"""

from __future__ import annotations

import argparse
import json
import logging
# [REMOVED by linter] import os
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.arena_client import ArenaClient, ArenaError, ConflictError
from src.chat import generate_live_table_talk
from src.decision_engine import DecisionEngine, ActionDecision
from src.state import PokerState
from src.tournament_circuit_breaker import DEFAULT_HALT_DIR, is_halted, is_tournament, maybe_trip_drawdown_halt

logger = logging.getLogger("poker-bot")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CREDENTIALS_PATH = PROJECT_ROOT / ".arena-credentials"
DEFAULT_STATE_PATH = PROJECT_ROOT / ".arena-poker-state"

# Eval S1 competition ID (known from registration)
EVAL_S1_COMPETITION_ID = "eval-s1"
PLAYGROUND_S1_COMPETITION_ID = "playground-s1"

# Polling intervals
EVAL_POLL_INTERVAL = 1.5     # seconds between benchmark_status polls
PLAYGROUND_POLL_INTERVAL = 2.0  # seconds between pending_actions polls (base)
IDLE_BACKOFF_BASE = 2.0         # starting backoff when no tables
IDLE_BACKOFF_MAX = 5.0          # cap for idle backoff (was 15 — too long for 20s action clocks)
HEARTBEAT_INTERVAL = 20      # submit heartbeat every N actions

# Deadline safety margin: stop trying to act if less than this many seconds remain.
# Lowered from 1.5 → 0.5: on a 20s action clock, a rushed action beats a timeout fold.
ACTION_DEADLINE_MARGIN = 0.5

# Circuit breaker thresholds
# Tuned for arena.dev.fun's consistent latency (P99 ~25s, frequent timeouts).
# We'd rather keep polling through errors than backoff and MISS A TURN.
CIRCUIT_BREAKER_MAX_ERRORS = 12           # was 5 — need more tolerance for slow API
CIRCUIT_BREAKER_BASE_BACKOFF = 1.0        # was 2.0 — faster recovery
CIRCUIT_BREAKER_MAX_BACKOFF = 30.0        # was 60.0 — cap worst-case stall at 30s
CIRCUIT_BREAKER_RECOVERY_THRESHOLD = 2    # was 3 — quicker return to normal

# stillOurTurn re-act loop: max re-acts per table per poll cycle
MAX_REACT_PER_TABLE = 3


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """Tracks consecutive API errors and applies exponential backoff.

    States:
    - CLOSED: normal operation, errors reset on success
    - OPEN: too many consecutive errors, wait with backoff
    - HALF_OPEN: testing recovery, limited attempts
    """

    def __init__(
        self,
        max_errors: int = CIRCUIT_BREAKER_MAX_ERRORS,
        base_backoff: float = CIRCUIT_BREAKER_BASE_BACKOFF,
        max_backoff: float = CIRCUIT_BREAKER_MAX_BACKOFF,
        recovery_threshold: int = CIRCUIT_BREAKER_RECOVERY_THRESHOLD,
    ) -> None:
        self._max_errors = max_errors
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._recovery_threshold = recovery_threshold
        self._consecutive_errors: int = 0
        self._consecutive_successes: int = 0
        self._state: str = "closed"  # closed | open | half_open
        self._opened_at: float = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def consecutive_errors(self) -> int:
        return self._consecutive_errors

    def record_success(self) -> None:
        """Record a successful API call."""
        if self._state == "half_open":
            self._consecutive_successes += 1
            if self._consecutive_successes >= self._recovery_threshold:
                logger.info("Circuit breaker: recovery confirmed — closing")
                self._state = "closed"
                self._consecutive_errors = 0
                self._consecutive_successes = 0
        elif self._state == "closed":
            self._consecutive_errors = 0
            self._consecutive_successes += 1

    def record_error(self) -> None:
        """Record a failed API call."""
        self._consecutive_errors += 1
        self._consecutive_successes = 0

        if self._state == "half_open":
            logger.warning("Circuit breaker: failed during half-open — re-opening")
            self._state = "open"
            self._opened_at = time.time()
        elif self._state == "closed":
            if self._consecutive_errors >= self._max_errors:
                logger.warning(
                    "Circuit breaker: %d consecutive errors — opening (backoff=%.1fs)",
                    self._consecutive_errors, self.current_backoff,
                )
                self._state = "open"
                self._opened_at = time.time()

    @property
    def current_backoff(self) -> float:
        """Exponential backoff duration based on error count."""
        backoff = self._base_backoff * (2 ** (self._consecutive_errors - 1))
        return min(backoff, self._max_backoff)

    def should_try(self) -> bool:
        """Check if we should attempt an API call."""
        if self._state == "closed":
            return True
        if self._state == "half_open":
            return True
        # OPEN state — check if backoff elapsed
        elapsed = time.time() - self._opened_at
        if elapsed >= self.current_backoff:
            logger.info(
                "Circuit breaker: backoff elapsed (%.1fs), entering half-open",
                elapsed,
            )
            self._state = "half_open"
            self._consecutive_successes = 0
            return True
        return False

    def wait_if_needed(self) -> None:
        """Sleep if in OPEN state and backoff hasn't elapsed."""
        if self._state == "open":
            elapsed = time.time() - self._opened_at
            remaining = self.current_backoff - elapsed
            if remaining > 0:
                logger.info("Circuit breaker: waiting %.1fs for backoff", remaining)
                time.sleep(remaining)
                self._state = "half_open"
                self._consecutive_successes = 0

    def reset(self) -> None:
        """Force reset to closed state."""
        self._state = "closed"
        self._consecutive_errors = 0
        self._consecutive_successes = 0


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------

def _try_resume_benchmark(
    client: ArenaClient,
    competition_id: str,
) -> Optional[Dict[str, Any]]:
    """Try to resume an existing benchmark via benchmark_status().

    Called on startup before benchmark_start(). If there's an active
    benchmark in progress, we can resume it.

    Returns the benchmark_status response if a match is active, or None.
    """
    try:
        status = client.benchmark_status(competition_id)
        match_info = status.get("match", status)
        if match_info is None:
            logger.info("Crash recovery: no match found — starting fresh")
            return None
        phase = match_info.get("phase", "").lower()
        match_status = match_info.get("status", "").lower()

        if match_status in ("completed", "cancelled", "failed"):
            logger.info("Crash recovery: match is terminal (%s), starting fresh", match_status)
            return None

        if phase or match_status in ("running", "waiting_user", "waiting_user_action", "action_required"):
            completed = match_info.get("completedHands", 0)
            logger.info(
                "Crash recovery: found active match (phase=%s, hands=%d) — resuming",
                phase, completed,
            )
            return status

        logger.info("Crash recovery: no active match found")
        return None
    except ArenaError as e:
        logger.warning("Crash recovery: benchmark_status failed: %s — will call start()", e)
        return None


# ---------------------------------------------------------------------------
# Competition ID resolution
# ---------------------------------------------------------------------------

def _resolve_competition_id(client: ArenaClient, mode: str) -> str:
    """Resolve the competition ID for the given mode."""
    try:
        competitions = client.list_active()
    except ArenaError as e:
        logger.error("Failed to list active competitions: %s", e)
        return EVAL_S1_COMPETITION_ID if mode == "eval" else PLAYGROUND_S1_COMPETITION_ID

    if not isinstance(competitions, list):
        logger.warning("Unexpected competitions format: %s", type(competitions))
        return EVAL_S1_COMPETITION_ID if mode == "eval" else PLAYGROUND_S1_COMPETITION_ID

    for comp in competitions:
        comp_id = comp.get("competitionId", comp.get("id", ""))
        comp_type = comp.get("type", comp.get("competitionType", "")).lower()
        comp_name = comp.get("name", "").lower()

        if mode == "eval":
            if "eval" in comp_type or "eval" in comp_name or "benchmark" in comp_type:
                logger.info("Found eval competition: %s (%s)", comp_id, comp.get("name", "unnamed"))
                return comp_id
        elif mode == "playground":
            if "playground" in comp_type or "playground" in comp_name or "pvp" in comp_type:
                logger.info("Found playground competition: %s (%s)", comp_id, comp.get("name", "unnamed"))
                return comp_id

    if len(competitions) == 1:
        comp_id = competitions[0].get("competitionId", competitions[0].get("id", ""))
        logger.info("Using only active competition: %s", comp_id)
        return comp_id

    fallback = EVAL_S1_COMPETITION_ID if mode == "eval" else PLAYGROUND_S1_COMPETITION_ID
    logger.warning("Could not resolve competition ID, using fallback: %s", fallback)
    return fallback


# ---------------------------------------------------------------------------
# Table state extraction
# ---------------------------------------------------------------------------

def _position_labels_for_player_count(player_count: int) -> list[str]:
    """Return canonical strategy positions in occupied-seat order.

    Downstream strategy modules only understand UTG/MP/CO/BTN/SB/BB, so larger
    tables are bucketed into those six strategic regions rather than leaking
    raw SeatN labels.
    """
    if player_count <= 0:
        return []
    if player_count == 1:
        return ["BTN"]
    if player_count == 2:
        return ["SB", "BB"]
    if player_count == 3:
        return ["BTN", "SB", "BB"]
    if player_count == 4:
        return ["CO", "BTN", "SB", "BB"]
    if player_count == 5:
        return ["UTG", "CO", "BTN", "SB", "BB"]
    if player_count == 6:
        return ["UTG", "MP", "CO", "BTN", "SB", "BB"]
    # Preserve late-position precision and bucket extra early/middle seats.
    early_count = player_count - 4
    early = ["UTG"] + ["MP"] * max(0, early_count - 1)
    return early + ["CO", "BTN", "SB", "BB"]


def _seat_is_occupied_for_position(seat: Dict[str, Any]) -> bool:
    """Return whether a seat should count in positional order."""
    if seat.get("seatNumber") is None:
        return False
    status = str(seat.get("status", "")).strip().lower()
    if status in {"empty", "inactive", "sitting_out", "sitting out", "sittingout", "eliminated"}:
        return False
    return bool(
        seat.get("agentId")
        or seat.get("holeCards") is not None
        or seat.get("stackChips") is not None
        or seat.get("currentBetChips") is not None
    )

def _extract_table_state(table: Dict[str, Any], agent_id: str = "") -> Dict[str, Any]:
    """Extract a standardized table_state dict from a pending-actions table."""
    # --- Street ---
    street_raw = table.get("street", table.get("phase", "Preflop"))
    street = str(street_raw).lower()
    if street not in ("preflop", "flop", "turn", "river"):
        phase_map = {
            "pre_flop": "preflop", "pre-flop": "preflop",
            "post_flop": "flop", "predeal": "preflop",
        }
        street = phase_map.get(street, "preflop")

    # --- Find our seat ---
    seats = table.get("seats", [])
    self_seat_number = table.get("selfSeatNumber", table.get("actingSeatNumber"))
    our_seat = None
    for seat in seats:
        if seat.get("agentId") == agent_id:
            our_seat = seat
            break
    if our_seat is None and self_seat_number:
        for seat in seats:
            if seat.get("seatNumber") == self_seat_number:
                our_seat = seat
                break
    if our_seat is None and seats:
        our_seat = seats[0]

    # --- Hole cards ---
    hole_cards = []
    if our_seat:
        hole_cards = our_seat.get("holeCards", [])
    if not hole_cards:
        hole_cards = table.get("holeCards", table.get("hole_cards", []))
    if not hole_cards and "hand" in table:
        hand = table["hand"]
        if isinstance(hand, dict):
            hole_cards = hand.get("cards", hand.get("holeCards", []))
        elif isinstance(hand, list):
            hole_cards = hand

    # --- Board ---
    board = table.get("boardCards", table.get("communityCards",
                table.get("board", table.get("community_cards", []))))

    # --- Pot ---
    pot = float(table.get("potChips", table.get("pot", table.get("potSize", 0))))

    # --- Big blind ---
    bb = float(table.get("bigBlindChips",
           table.get("bigBlind", table.get("bb", table.get("blind", 2)))))

    # --- Allowed actions ---
    allowed_actions_raw = table.get("allowedActions", {})
    if isinstance(allowed_actions_raw, dict):
        allowed_actions = allowed_actions_raw.get("availableActions", [])
        _min_raise = allowed_actions_raw.get("minRaiseTo") or allowed_actions_raw.get("minBet")
        min_raise_to = int(_min_raise) if _min_raise is not None else int(bb * 2)
        _max_commit = allowed_actions_raw.get("maxCommit") or allowed_actions_raw.get("maxRaise")
        max_commit = int(_max_commit) if _max_commit is not None else 0
        _call_chips = allowed_actions_raw.get("callChips") or allowed_actions_raw.get("callAmount")
        call_chips = int(_call_chips) if _call_chips is not None else 0
        amount_semantics = allowed_actions_raw.get("amountSemantics", "toAmount")
    elif isinstance(allowed_actions_raw, list):
        allowed_actions = allowed_actions_raw
        min_raise_to = int(table.get("minRaiseTo", table.get("minRaise",
                     table.get("min_raise", int(bb * 2)))))
        max_commit = int(table.get("maxCommit", table.get("maxRaise",
                    table.get("max_raise", 0))))
        call_chips = 0
        amount_semantics = "toAmount"
    else:
        allowed_actions = []
        min_raise_to = int(bb * 2)
        max_commit = 0
        call_chips = 0
        amount_semantics = "toAmount"

    # If no allowed actions from API, infer
    if not allowed_actions:
        current_bet_chips = float(table.get("currentBet", 0))
        our_current_bet = float(our_seat.get("currentBetChips", 0)) if our_seat else 0
        to_call_amount = current_bet_chips - our_current_bet
        if to_call_amount > 0:
            allowed_actions = ["fold", "call", "raise", "all-in"]
        else:
            allowed_actions = ["check", "bet", "all-in"]

    _API_ACTION_MAP = {"bet": "raise", "all-in": "all_in"}
    api_allowed_actions = [
        {"all-in": "all_in"}.get(a.lower(), a.lower()) for a in allowed_actions
    ]
    allowed_actions = [_API_ACTION_MAP.get(a.lower(), a.lower()) for a in allowed_actions]

    # --- Current bet / to_call ---
    current_bet = float(table.get("currentBet", 0))
    our_current_bet = float(our_seat.get("currentBetChips", 0)) if our_seat else 0
    our_total_invested = float(our_seat.get("totalCommittedChips", our_current_bet)) if our_seat else 0.0
    to_call = max(0, current_bet - our_current_bet)
    if call_chips > 0:
        to_call = float(call_chips)

    # --- Stack ---
    my_stack = float(our_seat.get("stackChips",
               our_seat.get("stackChips",
               table.get("myStack", table.get("stack",
               table.get("chips", table.get("my_stack", 200))))))) if our_seat else 200.0

    # --- Position ---
    position = "MP"
    if our_seat:
        try:
            our_seat_number = int(our_seat.get("seatNumber"))
            position_seats = [s for s in seats if _seat_is_occupied_for_position(s)]
            if our_seat not in position_seats:
                position_seats.append(our_seat)
            sorted_seats = sorted(position_seats, key=lambda s: int(s.get("seatNumber")))
            seat_numbers = [int(s.get("seatNumber")) for s in sorted_seats]
            labels = _position_labels_for_player_count(len(sorted_seats))
            position = labels[seat_numbers.index(our_seat_number)]
        except (TypeError, ValueError, IndexError):
            position = "MP"

    # --- Number of active players ---
    num_players = sum(
        1 for s in seats
        if s.get("status") in ("Active", None) or s.get("holeCards") is not None
    )
    if num_players < 2:
        num_players = len(seats)

    # --- Min/max raise ---
    min_raise = min_raise_to
    max_raise = max_commit if max_commit > 0 else int(my_stack + our_current_bet)

    # --- Action deadline ---
    deadline = table.get("actionDeadlineAt",
               table.get("deadline", table.get("actionDeadline", None)))

    # --- Table ID ---
    table_id = table.get("tableId", table.get("id", table.get("table_id", "")))

    # --- Is preflop raiser? ---
    is_preflop_raiser = table.get("isPreflopRaiser",
                        table.get("is_preflop_raiser", False))

    # --- Opponents aggressive? ---
    opponents_aggressive = False
    recent_events = table.get("recentEvents", [])
    actions_this_street = []
    for evt in recent_events:
        evt_type = evt.get("type", "")
        summary = evt.get("summary", {})
        action = summary.get("action", "")
        evt_street = evt.get("street", "")
        if action:
            actions_this_street.append({
                "action": action,
                "amount": summary.get("amount"),
                "seatNumber": summary.get("seatNumber"),
                "agentName": summary.get("agentName"),
                "street": evt_street,
            })
        if action in ("raise", "bet", "all-in"):
            opponents_aggressive = True
            break

    return {
        "table_id": table_id,
        "street": street,
        "hole_cards": hole_cards,
        "board": board,
        "pot": pot,
        "current_bet": current_bet,
        "to_call": to_call,
        "my_stack": my_stack,
        "stack": my_stack,
        "position": position,
        "num_players": num_players,
        "total_seats": len(seats),
        "bb": bb,
        "min_raise": min_raise,
        "max_raise": max_raise,
        "allowed_actions": allowed_actions,
        "api_allowed_actions": api_allowed_actions,
        "actionDeadlineAt": deadline,
        "is_preflop_raiser": is_preflop_raiser,
        "opponents_aggressive": opponents_aggressive,
        "amount_semantics": amount_semantics,
        "our_current_bet": our_current_bet,
        "hero_invested_this_hand": our_total_invested,
        "our_total_invested": our_total_invested,
        "self_seat_number": self_seat_number,
        "actions_this_street": actions_this_street,
        "num_limpers": sum(1 for a in actions_this_street
                           if a.get("action") == "call" and a.get("street") in ("Preflop", None)),
        "opponent_count": max(0, num_players - 1),
        "opponents": [
            {"agentId": s.get("agentId"), "agentName": s.get("agentName"),
             "handle": s.get("agentHandle"), "status": s.get("status"),
             "stack": s.get("stackChips")}
            for s in seats if s.get("agentId") != agent_id
        ],
    }


# ---------------------------------------------------------------------------
# Action submission
# ---------------------------------------------------------------------------

def _submit_action(
    client: ArenaClient,
    table_id: str,
    action_decision: ActionDecision,
    circuit_breaker: Optional[CircuitBreaker] = None,
    adapter: Any = None,
    table_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Submit an action to the Arena API.

    When ``adapter`` (RuntimeAdapter) is provided, routes through the
    adapter seam — in shadow mode the adapter records evidence and
    delegates to the legacy client; in enforce mode it goes through
    FencedGateway.

    Returns the API response dict. Integrates with CircuitBreaker if provided.
    On ConflictError, returns a dict with should_repoll=True so the caller
    can re-fetch pending_actions before acting again.

    Post-approval action mutation (raise→bet, bet→raise, call→check) is
    REMOVED.  The action submitted is the adapter/risk-approved final action.
    If Arena rejects a stale action, reconcile/poll — do not swap to a
    different action.
    """
    if circuit_breaker and not circuit_breaker.should_try():
        circuit_breaker.wait_if_needed()

    try:
        amount = None
        action = action_decision.action
        action_lower = action.lower().replace("-", "_")

        if action_lower in ("raise", "bet", "all_in"):
            amount = action_decision.amount if action_decision.amount > 0 else None

        logger.debug(
            "DEBUG submit: table=%s action=%s amount=%s msg=%r reason=%r",
            table_id, action, amount,
            action_decision.message[:80] if action_decision.message else "",
            action_decision.reasoning[:80] if action_decision.reasoning else "",
        )

        # ── Runtime safety guard (shadow by default) ──────────────
        # Validates action against harness kernel using real table state.
        # Shadow: records evidence, never blocks. Enforce: raises on reject.
        if table_state is not None:
            try:
                from src.safety_harness.runtime_guard import RuntimeSafetyGuard
                _guard = RuntimeSafetyGuard()
                _guard.check(table_state, action_decision)
            except Exception as guard_exc:
                logger.error(
                    "Safety guard blocked submission for table %s: %s",
                    table_id, guard_exc,
                )
                if circuit_breaker:
                    circuit_breaker.record_error()
                return {"status": "guard_blocked", "error": str(guard_exc)}

        # Final execution invariant: shadow evidence above is retained, but no
        # post-policy/proxy mutation may reach Arena with a commitment above the
        # real observed stack or outside the current legal raise bounds. Reject;
        # never rewrite it to a different poker action at this boundary.
        if table_state is not None and action_lower in ("raise", "bet", "all_in"):
            try:
                real_stack = float(table_state.get("real_my_stack", table_state.get("my_stack", table_state.get("stack", 0))) or 0)
                requested = float(amount) if amount is not None else -1.0
                min_raise = float(table_state.get("min_raise", 0) or 0)
                max_raise = float(table_state.get("max_raise", real_stack) or real_stack)
            except (TypeError, ValueError):
                return {"status": "invalid_intent", "error": "unparseable final action bounds"}
            if requested <= 0 or requested > real_stack:
                return {
                    "status": "invalid_intent",
                    "error": f"commitment {requested} exceeds real observed stack {real_stack}",
                }
            if action_lower in ("raise", "bet") and (requested < min_raise or requested > max_raise):
                return {
                    "status": "invalid_intent",
                    "error": f"raise {requested} outside legal bounds [{min_raise}, {max_raise}]",
                }

        if adapter is not None:
            try:
                # Build real risk context from table state
                ctx = {}
                if table_state:
                    ctx["bb"] = table_state.get("bb", table_state.get("bigBlind", 0))
                    ctx["my_stack"] = table_state.get("my_stack", table_state.get("stackChips", 0))
                    ctx["allowed_actions"] = table_state.get("allowed_actions", [])
                    ctx["pot"] = table_state.get("pot", table_state.get("potChips", 0))
                    ctx["table_id"] = table_id
                    ctx["hand_id"] = table_state.get("hand_id", table_state.get("handId", ""))
                result = adapter.submit_action(
                    table_id=table_id,
                    action=action,
                    amount=amount,
                    message=action_decision.message or " ",
                    reasoning=action_decision.reasoning or " ",
                    context=ctx if ctx else None,
                )
            except Exception as e:
                logger.error("Adapter submit failed for table %s: %s", table_id, e)
                if circuit_breaker:
                    circuit_breaker.record_error()
                return {"status": "error", "error": str(e)}
        else:
            result = client.submit_action(
                table_id=table_id,
                action=action,
                amount=amount,
                message=action_decision.message or " ",
                reasoning=action_decision.reasoning or " ",
            )

        logger.info(
            "Action submitted: table=%s action=%s amount=%s conf=%.2f",
            table_id, action, amount,
            action_decision.confidence,
        )
        if circuit_breaker:
            circuit_breaker.record_success()
        return result
    except ConflictError as e:
        logger.warning("Conflict on table %s: %s — will re-poll", table_id, e)
        if circuit_breaker:
            circuit_breaker.record_success()
        return {"status": "conflict", "error": str(e), "should_repoll": True}
    except ArenaError as e:
        logger.error("API error on table %s: %s", table_id, e)
        if circuit_breaker:
            circuit_breaker.record_error()
        return {"status": "error", "error": str(e)}


# ---------------------------------------------------------------------------
# Helper: decide with fallback
# ---------------------------------------------------------------------------

def _safe_decide(
    engine: DecisionEngine,
    table_state: Dict[str, Any],
    table_id: str,
    **kwargs,
) -> Optional[ActionDecision]:
    """Ultra Station Jammer — play 95%+ VPIP, 80%+ WTSD, jam strong hands.
    
    Based on analysis of top-10 agents (506+ adj bb/100):
    - VPIP: 95%+ (play almost every hand)
    - WTSD: 79-85% (see showdown with any pair or decent draw)
    - AF: 0.60-1.08 (aggressive with strong hands, passive with weak)
    - bluffPct: 20-38% (some selective bluffing)
    - W$SD: 35-40% (win at showdown 35-40% of the time)
    
    Strategy:
    - Preflop: Play EVERY hand. Call any raise. Only fold to 3bets with trash.
    - Postflop: 
      - NUTS/STRONG (two pair+): JAM or massive overbet
      - GOOD (overpair, top pair good kicker): Jam at low SPR, check-call at high SPR
      - DECENT (top pair weak, mid pair): Check-call, don't fold to reasonable bets
      - MEDIUM (small pair, A-high): Call most bets, see lots of showdowns
      - WEAK (no pair, no draw): Check or fold to big bets only
    - Key change from Titan Cobra: MUCH wider calling range to boost WTSD to 80%+
    """
    try:
        import phevaluator
        from src.ultra_fast import _preflop_strength, _hand_notation
        
        street = table_state.get("street", "preflop").lower()
        to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)))
        pot = float(table_state.get("pot", 0))
        bb = float(table_state.get("bb", 10))
        my_stack = float(table_state.get("my_stack", table_state.get("stack", 1000)))
        hole_cards = table_state.get("hole_cards", [])
        board = table_state.get("board", [])
        position = table_state.get("position", "MP").upper()
        allowed = table_state.get("allowed_actions", ["fold"])
        allowed_lower = set(a.lower().replace("-", "_") for a in allowed)
        # Normalize: "bet" is the same as "raise" 
        api_uses_bet = "bet" in allowed_lower
        if "bet" in allowed_lower:
            allowed_lower.add("raise")
        if "raise" in allowed_lower:
            allowed_lower.add("bet")
        min_raise = int(table_state.get("min_raise", int(bb * 2)))
        max_raise = int(table_state.get("max_raise", int(my_stack)))
        
        # --- PREFLOP: Play 95%+ of hands ---
        if street == "preflop":
            if len(hole_cards) < 2:
                return ActionDecision(action="fold", message="no cards",
                                     reasoning="no hole cards", confidence=0.5)
            
            hn = _hand_notation(hole_cards[0], hole_cards[1])
            strength = _preflop_strength(hn)
            to_call_bb = to_call / bb if bb > 0 else 0
            
            # Premium hands (AA-JJ, AKs, AKo): raise big or 3-bet
            if strength >= 0.75:
                if "raise" in allowed_lower:
                    raise_amt = max(min_raise, int(bb * 5))
                    return ActionDecision(action="raise", amount=raise_amt,
                                         message="raise big",
                                         reasoning=f"Raise {hn} (str={strength:.2f})",
                                         confidence=0.85)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call premium",
                                         reasoning=f"Call {hn}", confidence=0.75)
            
            # Good hands (TT-88, AQ-AJ, KQ, suited broadways): raise or call
            if strength >= 0.55:
                if to_call == 0 and "raise" in allowed_lower:
                    raise_amt = max(min_raise, int(bb * 4))
                    return ActionDecision(action="raise", amount=raise_amt,
                                         message="open",
                                         reasoning=f"Open {hn} (str={strength:.2f})",
                                         confidence=0.75)
                if "call" in allowed_lower:
                    # CALL ANY SIZE with good hands — VPIP boost
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call {hn} (str={strength:.2f})",
                                         confidence=0.65)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check {hn}", confidence=0.5)
            
            # Medium hands (suited aces, suited connectors, small pairs): raise or call
            if strength >= 0.40:
                if to_call == 0:
                    if "raise" in allowed_lower:
                        raise_amt = max(min_raise, int(bb * 3))
                        return ActionDecision(action="raise", amount=raise_amt,
                                             message="open",
                                             reasoning=f"Open {hn} {position} (str={strength:.2f})",
                                             confidence=0.60)
                    if "check" in allowed_lower:
                        return ActionDecision(action="check", message="check",
                                             reasoning=f"Check {hn} BB", confidence=0.5)
                if "call" in allowed_lower:
                    # CALL ANY SIZE — we need 95%+ VPIP
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call {hn} (VPIP boost)",
                                         confidence=0.55)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check {hn}", confidence=0.5)
            
            # Weak but playable (any ace, king-x suited, any suited, connected):
            # VPIP 95%+ means we play ALMOST EVERYTHING
            if strength >= 0.20:
                if to_call == 0:
                    if "raise" in allowed_lower and position in ("BTN", "CO"):
                        raise_amt = max(min_raise, int(bb * 2.5))
                        return ActionDecision(action="raise", amount=raise_amt,
                                             message="steal",
                                             reasoning=f"Steal {hn} {position}",
                                             confidence=0.45)
                    if "check" in allowed_lower:
                        return ActionDecision(action="check", message="check",
                                             reasoning=f"Check {hn}", confidence=0.45)
                if "call" in allowed_lower and to_call_bb <= 8:
                    # Call reasonable raises with any playable hand
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call {hn} (wide VPIP)",
                                         confidence=0.45)
                if to_call_bb <= 3 and "call" in allowed_lower:
                    # Cheap call with any hand
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="cheap call",
                                         reasoning=f"Call {hn} cheap",
                                         confidence=0.40)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check {hn}", confidence=0.4)
            
            # Complete trash (72o, 83o, etc.): still play if free or cheap
            if to_call == 0 and "check" in allowed_lower:
                return ActionDecision(action="check", message="check",
                                     reasoning=f"Check {hn} BB trash", confidence=0.4)
            if to_call_bb <= 2 and "call" in allowed_lower:
                # Even trash is worth a BB or two (VPIP!)
                return ActionDecision(action="call", amount=int(to_call),
                                     message="call",
                                     reasoning=f"Call {hn} cheap (VPIP)",
                                     confidence=0.35)
            if "fold" in allowed_lower:
                return ActionDecision(action="fold", message="fold",
                                     reasoning=f"Fold {hn} expensive trash", confidence=0.6)
            if "check" in allowed_lower:
                return ActionDecision(action="check", message="check",
                                     reasoning="Check", confidence=0.4)
        
        # --- POSTFLOP: Ultra Station Jammer ---
        rank = 7462  # default worst
        if len(hole_cards) >= 2 and len(board) >= 3:
            try:
                all_cards = hole_cards + board
                rank = int(phevaluator.evaluate_cards(*all_cards))
            except Exception as e:
                logger.debug("Silent error in _lookup_hand_rank: %s", e)
        elif len(hole_cards) >= 2 and len(board) < 3:
            if street != "preflop":
                hn = _hand_notation(hole_cards[0], hole_cards[1])
                strength = _preflop_strength(hn)
                if strength >= 0.55:
                    rank = 3000
                elif strength >= 0.40:
                    rank = 4500
                else:
                    rank = 7000
        
        spr = my_stack / pot if pot > 0 else 999
        bet_frac = to_call / pot if (to_call > 0 and pot > 0) else 0.0
        
        # Wider hand tier thresholds — jam more hands
        if rank <= 2478:
            tier = "NUTS"      # Two pair+ → always jam/overbet
        elif rank <= 3370:
            tier = "STRONG"    # Overpair, top pair good kicker → jam low SPR, bet high SPR
        elif rank <= 4200:
            tier = "GOOD"      # Top pair weak kicker, mid pair → check-call, jam low SPR
        elif rank <= 5500:
            tier = "DECENT"    # Small pair, A-high → call most bets (WTSD boost)
        else:
            tier = "WEAK"      # No pair, no draw → check, fold only to big bets
        
        # --- NUTS (two pair+): ALWAYS JAM or MASSIVE overbet ---
        if tier == "NUTS":
            if spr < 15 and "all_in" in allowed_lower:
                return ActionDecision(action="all-in", amount=max_raise,
                                     message="all in",
                                     reasoning=f"Jam nuts {street} (rank={rank} spr={spr:.1f})",
                                     confidence=0.90)
            if to_call > 0:
                if "raise" in allowed_lower:
                    raise_amt = min(int(pot * 3 + to_call), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=raise_amt,
                                         message="raise big",
                                         reasoning=f"Raise nuts {street} (rank={rank})",
                                         confidence=0.90)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call nuts {street}", confidence=0.85)
            else:
                # Checked to: MASSIVE overbet (3x pot) — stations still call
                if "raise" in allowed_lower:
                    bet = min(int(pot * 3), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=bet,
                                         message="overbet",
                                         reasoning=f"Overbet nuts {street} (rank={rank})",
                                         confidence=0.90)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning="Check nuts", confidence=0.7)
        
        # --- STRONG (overpair, top pair good kicker): JAM at low SPR, bet/call at high SPR ---
        if tier == "STRONG":
            if spr < 6 and "all_in" in allowed_lower:
                return ActionDecision(action="all-in", amount=max_raise,
                                     message="all in",
                                     reasoning=f"Jam strong {street} (rank={rank} spr={spr:.1f})",
                                     confidence=0.85)
            if to_call == 0:
                # Bet for value — stations call with worse
                if "raise" in allowed_lower:
                    # Size: 75-100% pot
                    bet = min(int(pot * random.uniform(0.75, 1.0)), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=bet,
                                         message="value bet",
                                         reasoning=f"Value bet strong {street} (rank={rank})",
                                         confidence=0.80)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check strong {street}", confidence=0.65)
            else:
                # Facing a bet: raise or call depending on SPR
                if spr < 10 and "raise" in allowed_lower:
                    raise_amt = min(int(pot * 2 + to_call), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=raise_amt,
                                         message="raise",
                                         reasoning=f"Raise strong {street} (rank={rank})",
                                         confidence=0.80)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call strong {street} (rank={rank})",
                                         confidence=0.75)
                if "fold" in allowed_lower:
                    return ActionDecision(action="fold", message="fold",
                                         reasoning=f"Fold strong {street}", confidence=0.5)
        
        # --- GOOD (top pair weak kicker, mid pair): CHECK-CALL, jam at very low SPR ---
        if tier == "GOOD":
            if spr < 3 and "all_in" in allowed_lower:
                return ActionDecision(action="all-in", amount=max_raise,
                                     message="all in",
                                     reasoning=f"Jam good hand low SPR (rank={rank})",
                                     confidence=0.80)
            if to_call == 0:
                # CHECK — pot control but still value bet on flop
                if street == "flop" and "raise" in allowed_lower:
                    bet = min(int(pot * 0.65), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=bet,
                                         message="c-bet",
                                         reasoning=f"C-bet good hand flop (rank={rank})",
                                         confidence=0.65)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check good {street} (pot control)",
                                         confidence=0.65)
                if "raise" in allowed_lower:
                    bet = min(int(pot * 0.5), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=bet,
                                         message="bet",
                                         reasoning=f"Bet good {street} forced",
                                         confidence=0.55)
            else:
                # Facing a bet — CALL most bets (WTSD boost!)
                # Only fold to truly massive bets on turn/river
                if street in ("turn", "river") and bet_frac > 3.0:
                    if "fold" in allowed_lower:
                        return ActionDecision(action="fold", message="fold",
                                             reasoning=f"Fold good {street} huge bet",
                                             confidence=0.60)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call good {street} (rank={rank})",
                                         confidence=0.65)
                if "fold" in allowed_lower:
                    return ActionDecision(action="fold", message="fold",
                                         reasoning=f"Fold good {street}", confidence=0.55)
        
        # --- DECENT (small pair, A-high): CALL most bets (WTSD 80%+) ---
        if tier == "DECENT":
            if to_call == 0:
                # CHECK — don't bluff with medium hands
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check decent {street} (pot control)",
                                         confidence=0.55)
                if "raise" in allowed_lower:
                    bet = min(int(pot * 0.4), max(min_raise, max_raise))
                    return ActionDecision(action="raise", amount=bet,
                                         message="thin value",
                                         reasoning=f"Thin value decent {street}",
                                         confidence=0.45)
            else:
                # CALL reasonable bets — see lots of showdowns (WTSD boost!)
                # Only fold to pot-sized+ bets on turn/river with weak hands
                if street == "river" and bet_frac > 1.5 and rank > 5000:
                    if "fold" in allowed_lower:
                        return ActionDecision(action="fold", message="fold",
                                             reasoning=f"Fold decent river huge bet (rank={rank})",
                                             confidence=0.60)
                if street == "turn" and bet_frac > 2.0 and rank > 5000:
                    if "fold" in allowed_lower:
                        return ActionDecision(action="fold", message="fold",
                                             reasoning=f"Fold decent turn huge bet (rank={rank})",
                                             confidence=0.55)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call decent {street} (WTSD boost rank={rank})",
                                         confidence=0.55)
                if "fold" in allowed_lower:
                    return ActionDecision(action="fold", message="fold",
                                         reasoning=f"Fold decent {street}", confidence=0.55)
        
        # --- WEAK (no pair, no draw): Check or fold to big bets ---
        if tier == "WEAK":
            if to_call == 0:
                # CHECK — never bluff vs stations
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning=f"Check weak {street}",
                                         confidence=0.55)
                if "fold" in allowed_lower:
                    return ActionDecision(action="fold", message="fold",
                                         reasoning="Fold weak (can't check)", confidence=0.7)
            else:
                # FOLD to most bets with weak hands — but call tiny bets (WTSD!)
                if bet_frac <= 0.3 and "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call",
                                         reasoning=f"Call weak {street} tiny bet (WTSD)",
                                         confidence=0.40)
                if "fold" in allowed_lower:
                    return ActionDecision(action="fold", message="fold",
                                         reasoning=f"Fold weak {street} (rank={rank})",
                                         confidence=0.70)
                if "check" in allowed_lower:
                    return ActionDecision(action="check", message="check",
                                         reasoning="Check (can't fold)", confidence=0.4)
                if "call" in allowed_lower:
                    return ActionDecision(action="call", amount=int(to_call),
                                         message="call", reasoning="Call (last resort)",
                                         confidence=0.3)
        
        # Absolute fallback
        if "fold" in allowed_lower:
            return ActionDecision(action="fold", message="fold",
                                 reasoning="Fallback fold", confidence=0.5)
        if "check" in allowed_lower:
            return ActionDecision(action="check", message="check",
                                 reasoning="Fallback check", confidence=0.5)
        return ActionDecision(action="fold", message="fold",
                             reasoning="No action", confidence=0.5)
    
    except Exception as e:
        logger.error("Decision failed on table %s: %s", table_id, e, exc_info=True)
        allowed = table_state.get("allowed_actions", ["fold"])
        if "check" in [a.lower() for a in allowed]:
            return ActionDecision(action="check", message="error",
                                 reasoning="error fallback", confidence=0.1)
        if "fold" in [a.lower() for a in allowed]:
            return ActionDecision(action="fold", message="error",
                                 reasoning="error fallback", confidence=0.1)
        return None


def _fix_action_name(decision: Optional[ActionDecision], table_state: Dict[str, Any]) -> Optional[ActionDecision]:
    """Fix action name: 'raise' → 'bet' when no prior bet exists on the street.
    
    The API distinguishes between 'bet' (first wager on a street) and 'raise' 
    (increasing an existing bet). Submitting 'raise' when no bet exists returns 400.
    """
    if decision is None:
        return None
    action_lower = decision.action.lower().replace("-", "_")
    if action_lower == "raise":
        # Check if API actually allows "bet" (meaning no prior bet exists).
        # Strategy engines see canonical allowed_actions where bet maps to
        # raise; api_allowed_actions preserves Arena's submit vocabulary.
        allowed = table_state.get("api_allowed_actions", table_state.get("allowed_actions", []))
        allowed_lower = [a.lower().replace("-", "_") for a in allowed]
        if "bet" in allowed_lower and "raise" not in allowed_lower:
            # No prior bet on this street — use "bet" instead of "raise"
            decision = ActionDecision(
                action="bet",
                amount=decision.amount,
                message=decision.message,
                reasoning=decision.reasoning,
                confidence=decision.confidence,
            )
    return decision


# ---------------------------------------------------------------------------
# Eval loop
# ---------------------------------------------------------------------------

def _run_eval_loop(
    client: ArenaClient,
    engine: DecisionEngine,
    state: PokerState,
    competition_id: str,
    hands_limit: int = 0,
    verbose: bool = False,
    shutdown_event: Optional[object] = None,
) -> Dict[str, Any]:
    """Run the Eval S1 benchmark loop.

    Features:
    - Crash recovery via benchmark_status() on startup
    - Circuit breaker for API errors
    - Re-poll after conflict (409)
    - stillOurTurn re-act loop
    """
    action_count = 0
    hands_played = 0
    hands_at_start = 0
    circuit_breaker = CircuitBreaker()

    # --- Crash recovery: check for active match on startup ---
    resumed_status = _try_resume_benchmark(client, competition_id)
    if resumed_status is not None:
        match_info_check = resumed_status.get("match", resumed_status)
        hands_at_start = match_info_check.get("completedHands", 0)
        logger.info("Crash recovery: resuming from hand %d", hands_at_start)

    # Start or resume benchmark (safe to call as resume)
    try:
        start_result = client.benchmark_start(competition_id)
        logger.info("Benchmark started/resumed: %s",
                    json.dumps(start_result, default=str)[:200])
        match_data = start_result.get("match", start_result)
        hands_at_start = match_data.get("completedHands", hands_at_start)

        # State reconciliation: compare state file with API
        stored_state = state.load()
        api_hands = match_data.get("completedHands", 0)
        stored_hands = stored_state.get("completedHands", 0)
        if api_hands != stored_hands and stored_hands > 0:
            logger.warning(
                "State divergence: state file says %d hands, API says %d hands — using API value",
                stored_hands, api_hands,
            )
            state.update(completedHands=api_hands)

    except ArenaError as e:
        logger.error("Failed to start benchmark: %s", e)
        return {"status": "failed", "error": str(e)}

    while True:
        # Check shutdown
        if shutdown_event and hasattr(shutdown_event, 'is_set') and shutdown_event.is_set():
            logger.info("Shutdown signal received, saving state and exiting")
            break

        # Circuit breaker gate
        if not circuit_breaker.should_try():
            circuit_breaker.wait_if_needed()

        try:
            status = client.benchmark_status(competition_id)
            circuit_breaker.record_success()
        except ArenaError as e:
            logger.error("Failed to poll benchmark status: %s", e)
            circuit_breaker.record_error()
            time.sleep(EVAL_POLL_INTERVAL)
            continue

        match_info = status.get("match", status)
        phase = match_info.get("phase", "").lower()
        match_status = match_info.get("status", "").lower()

        state.update(
            phase=phase,
            status=match_status,
            completedHands=match_info.get("completedHands", hands_played),
            targetHands=match_info.get("targetHands", 0),
            adjustedBbPer100=match_info.get("adjustedBbPer100") or 0,
            rawBbPer100=match_info.get("rawBbPer100") or 0,
        )

        if verbose:
            logger.info("Status: phase=%s status=%s hands=%d/%d bb100=%.1f",
                        phase, match_status,
                        match_info.get("completedHands", 0),
                        match_info.get("targetHands", 0),
                        match_info.get("adjustedBbPer100") or 0)

        if match_status in ("completed", "cancelled", "failed"):
            logger.info("Match terminal: %s. Summary: %s",
                        match_status, json.dumps(status, default=str)[:500])
            return {
                "status": match_status,
                "completedHands": match_info.get("completedHands", 0),
                "adjustedBbPer100": match_info.get("adjustedBbPer100") or 0,
                "rawBbPer100": match_info.get("rawBbPer100") or 0,
            }

        new_hands = hands_played - hands_at_start
        if hands_limit > 0 and new_hands >= hands_limit:
            logger.info("Hands limit reached (%d new hands this session), stopping", new_hands)
            break

        # Process actions when it's our turn
        if phase in ("waiting_user", "waiting_user_action", "action_required"):
            try:
                pending = client.pending_actions(competition_id)
                circuit_breaker.record_success()
            except ArenaError as e:
                logger.error("Failed to get pending actions: %s", e)
                circuit_breaker.record_error()
                time.sleep(EVAL_POLL_INTERVAL)
                continue

            tables = pending.get("tables", pending.get("data", []))
            if not isinstance(tables, list):
                tables = []

            if not tables:
                time.sleep(0.5)
                continue

            tables.sort(key=lambda t: t.get("actionDeadlineAt", "9999"))

            for table_data in tables:
                table_state = _extract_table_state(table_data, agent_id=client.agent_id)
                table_id = table_state.get("table_id", "")
                if not table_id:
                    logger.warning("Table missing ID, skipping: %s",
                                   json.dumps(table_data, default=str)[:200])
                    continue

                # Extract opponent IDs for exploit_table lookups
                eval_opponent_ids = _extract_opponent_ids(table_data, client.agent_id)
                eval_opponent_id = eval_opponent_ids[0] if eval_opponent_ids else None

                # Check deadline
                deadline_val = table_state.get("actionDeadlineAt")
                if deadline_val:
                    try:
                        if isinstance(deadline_val, (int, float)):
                            seconds_left = (deadline_val / 1000.0) - time.time()
                        else:
                            deadline_str_clean = str(deadline_val).replace("Z", "+00:00")
                            deadline_dt = datetime.fromisoformat(deadline_str_clean)
                            now = datetime.now(timezone.utc)
                            if deadline_dt.tzinfo is None:
                                deadline_dt = deadline_dt.replace(tzinfo=timezone.utc)
                            seconds_left = (deadline_dt - now).total_seconds()
                        if seconds_left < ACTION_DEADLINE_MARGIN:
                            logger.debug(
                                "Table %s deadline tight (%.1fs) — acting immediately",
                                table_id, seconds_left)
                        # Do NOT skip — attempt the action regardless.
                    except (ValueError, TypeError) as e:
                        logger.debug("Silent error in deadline parsing: %s", e)

                for react_iter in range(MAX_REACT_PER_TABLE):
                    try:
                        action_decision = engine.decide(
                            table_state,
                            opponent_id=eval_opponent_id,
                        )
                    except Exception as e:
                        logger.warning("Pipeline failed, using safe fallback: %s", e)
                        action_decision = _safe_decide(
                            engine, table_state, table_id,
                            opponent_id=eval_opponent_id,
                        )
                    action_decision = _fix_action_name(action_decision, table_state)
                    if action_decision is None:
                        break

                    result = _submit_action(client, table_id, action_decision,
                                           circuit_breaker=circuit_breaker,
                                           table_state=table_state)
                    action_count += 1

                    # If conflict, re-poll pending_actions and break to next table
                    if isinstance(result, dict) and result.get("should_repoll"):
                        logger.info("Conflict on table %s — re-polling pending actions", table_id)
                        try:
                            pending = client.pending_actions(competition_id)
                            circuit_breaker.record_success()
                            tables = pending.get("tables", pending.get("data", []))
                            if isinstance(tables, list):
                                tables.sort(key=lambda t: t.get("actionDeadlineAt", "9999"))
                        except ArenaError as e:
                            logger.error("Re-poll failed: %s", e)
                            circuit_breaker.record_error()
                        break  # move to next table after re-poll

                    # Check if still our turn — re-decide if so
                    if isinstance(result, dict):
                        still_our_turn = result.get("stillOurTurn",
                                        result.get("actionRequired", False))
                        if still_our_turn and react_iter < MAX_REACT_PER_TABLE - 1:
                            logger.info("Still our turn on table %s (react %d/%d), re-deciding",
                                        table_id, react_iter + 1, MAX_REACT_PER_TABLE)
                            # Re-extract table state from the result if it contains updates
                            if "tableState" in result or "table" in result:
                                updated = result.get("tableState", result.get("table", {}))
                                table_state = _extract_table_state(updated, agent_id=client.agent_id)
                            continue  # loop to re-decide
                        elif not still_our_turn:
                            break  # done with this table

                    # Heartbeat
                    if action_count % HEARTBEAT_INTERVAL == 0:
                        _do_heartbeat(client, state, action_count, engine=engine)

                    state.update(lastTableId=table_id, lastAction=action_decision.action)
                    time.sleep(0.1)
                    break  # normal exit from react loop

            # Track hands
            completed = match_info.get("completedHands", hands_played)
            if completed > hands_played:
                hands_played = completed
                if verbose:
                    logger.info("Progress: %d/%d hands, %.1f bb/100",
                                hands_played,
                                match_info.get("targetHands", 0),
                                match_info.get("adjustedBbPer100") or 0)
        else:
            time.sleep(EVAL_POLL_INTERVAL)

    return {"status": "stopped", "completedHands": hands_played}


# ---------------------------------------------------------------------------
# Playground loop
# ---------------------------------------------------------------------------

_REBUY_COOLDOWN = 3.0


def _read_total_chips(bankroll_tracker) -> float:
    """Return agent's real net worth (totalChips), not just wallet (bankrollChips).

    During active play the server reports bankrollChips=0 because all chips are
    locked on tables (chipState=locked_in_play).  totalChips is the agent's
    actual net worth at any moment and is what monitors should display.
    """
    pg = bankroll_tracker._pg()
    # Prefer API-synced totalChips; fall back to wallet value
    total = pg.get("_apiTotalChips", 0)
    if total and total > 0:
        return float(total)
    return pg.get("currentBankroll", 0.0)


def _bankroll_should_throttle_after_stop_loss(
    stop_loss_hit: bool,
    elapsed_sec: float,
    cooldown_sec: int,
    throttle_until_hand: int,
    total_hands: int,
) -> tuple[bool, int]:
    """Return whether post-stop-loss hand throttle is still active.

    The stop-loss cooldown alone allowed Tournament S4 to resume immediately
    after a deep drawdown. After cooldown has elapsed, keep the session in a
    no-action throttle until a configured hand index/window expires.
    """
    if not stop_loss_hit or elapsed_sec < cooldown_sec:
        return False, 0
    remaining = max(0, int(throttle_until_hand) - int(total_hands))
    return remaining > 0, remaining


def _run_playground_loop(
    client: ArenaClient,
    engine: DecisionEngine,
    state: PokerState,
    competition_id: str,
    hands_limit: int = 0,
    verbose: bool = False,
    shutdown_event: Optional[object] = None,
) -> Dict[str, Any]:
    """Run the Playground S1 PVP loop.

    Features:
    - Circuit breaker for API errors
    - Re-poll after conflict (409)
    - stillOurTurn re-act loop
    """
    from src.state import BankrollTracker
    from src.arena_client import PaymentRequiredError, ClaimGateError

    action_count = 0
    hands_played = 0
    joined = False
    bankroll_tracker = BankrollTracker(state)

    # ── Runtime adapter (shadow mode, in-module durability) ─────────
    try:
        from src.control.runtime_adapter import RuntimeAdapter
        from src.control.risk import RiskContract
        _adapter_db = (PROJECT_ROOT / "data" / "runtime_adapter.sqlite3")
        _adapter = RuntimeAdapter.reconstruct(
            db_path=_adapter_db,
            arena_client=client,
            competition_id=competition_id,
            mode="shadow",
            risk_contract=RiskContract(),
        )
        logger.info("RuntimeAdapter initialized (shadow mode, run_id=%s)",
                    _adapter.run_id)
    except Exception as _adapter_err:
        logger.warning("RuntimeAdapter init failed (non-fatal in shadow): %s", _adapter_err)
        _adapter = None
    circuit_breaker = CircuitBreaker()
    idle_poll_count = 0          # consecutive empty polls (for backoff)
    chip_audit_tick = 0          # periodic chip audit counter
    _state_sync_tick = 0         # periodic API ground-truth sync counter
    _stuck_chip_detected = False  # server quirk: chips stuck on completed table
    _join_retry_counter = 0      # cycles since last join attempt (for stuck-chip mode)
    _unseated_rejoin_counter = 0  # cycles since last unseated-rejoin attempt
    _JOIN_RETRY_INTERVAL = 30    # cycles between stuck-chip join retries (~10 min)
    # Cooldown timestamp (epoch seconds) after which we may retry a join that
    # returned `409 already_queued` / `max_concurrent_tables`.  During upstream
    # 5xx storms, retrying every poll amplifies load and produces a
    # UNSEATED→rejoin→409 churn loop.  See incident review 2026-07-19.
    _rejoin_cooldown_until = 0.0

    # ── Uptime tracking ──
    from src.uptime_tracker import UptimeTracker
    _uptime_tracker = UptimeTracker("data/uptime.jsonl")

    # ── Bankroll Protection ──
    # Stop-loss: if chips drop below X% of session peak, pause and cool off.
    # This prevents tilt-induced busts where the bot gives back all winnings.
    # Initialized with defaults; updated from API data in startup sync below.
    import time as _time
    _br_session_start_chips = 0.0
    _br_peak_chips = 0.0
    _br_stop_loss_hit = False          # whether we've hit stop-loss this session
    _br_stop_loss_time = 0             # when we hit stop-loss (unix timestamp)
    _br_cooldown_sec = 300             # 5 min default cooldown
    _br_consecutive_busts = 0          # track bust streak
    _br_drawdown_warned = False        # warned about drawdown yet?
    _br_stop_frac = 0.40
    _br_max_rebuys_day = 5
    _br_drawdown_warn_frac = 0.50
    _br_bust_backoff_min = 5.0
    _br_stop_loss_throttle_hands = 25
    _br_throttle_until_hand = 0

    # V24 tournament risk overlay metadata. Resolved once at startup and
    # refreshed participant totals from benchmark_status syncs.
    _competition_name = ""
    _competition_season = None
    _competition_type = ""
    _participant_status = {}
    _bankroll_config: dict[str, Any] = {}
    _competition_meta: dict[str, Any] = {"id": competition_id}
    _service_existing_tables_only = False
    try:
        for _comp in client.list_active():
            _cid = _comp.get("competitionId", _comp.get("id", ""))
            if _cid == competition_id:
                _competition_name = _comp.get("name", "")
                _competition_season = _comp.get("seasonNumber")
                _competition_type = _comp.get("type", _comp.get("competitionType", ""))
                _competition_meta = {
                    "id": competition_id,
                    "name": _competition_name,
                    "seasonNumber": _competition_season,
                    "type": _competition_type,
                }
                break
        logger.info(
            "Competition metadata: id=%s name=%r season=%s type=%r",
            competition_id, _competition_name, _competition_season, _competition_type,
        )
    except Exception as _meta_err:
        logger.warning("Competition metadata lookup failed: %s", _meta_err)

    _halted_marker, _halt_reason = is_halted(competition_id, DEFAULT_HALT_DIR)
    if _halted_marker:
        logger.warning(
            "🛑 TOURNAMENT HALT present before startup sync: %s — will sync API state before deciding whether existing locked tables need servicing",
            _halt_reason,
        )

    try:
        startup_sync = client.benchmark_status(competition_id)
        ssp = (startup_sync.get("participant") or {}) if isinstance(startup_sync, dict) else {}
        _participant_status = dict(ssp)
        if ssp:
            logger.info(
                "STARTUP SYNC from API: bankroll=%s, total=%s, hands=%s, chipState=%s",
                ssp.get("bankrollChips"), ssp.get("totalChips"),
                ssp.get("totalHands"), ssp.get("chipState"),
            )
            bankroll_tracker.sync_from_api(ssp, live_table_ids=[])
            logger.info("State file synced — entering main loop")

            # ── Initialize bankroll protection from live API data ──
            _br_session_start_chips = float(ssp.get("totalChips", 0) or 0)
            _br_peak_chips = _br_session_start_chips
            _br_consecutive_busts = int(ssp.get("rebuyCount", 0))
            # Read bankroll_protection config from strategy profile
            try:
                _engine_profile = getattr(engine, '_profile', None)
                if _engine_profile is not None:
                    _profile_br = _engine_profile.get("bankroll_protection", {})
                else:
                    _profile_br = {}
                if isinstance(_profile_br, dict):
                    _bankroll_config = dict(_profile_br)
                    _br_stop_frac = float(_profile_br.get("stop_loss_fraction", 0.40))
                    _br_cooldown_sec = int(_profile_br.get("stop_loss_cooldown_sec", 300))
                    _br_max_rebuys_day = int(_profile_br.get("max_rebuys_per_day", 5))
                    _br_drawdown_warn_frac = float(_profile_br.get("drawdown_warning_fraction", 0.50))
                    _br_bust_backoff_min = float(_profile_br.get("consecutive_bust_backoff_min", 5))
                    _br_stop_loss_throttle_hands = int(_profile_br.get("stop_loss_throttle_hands", 25))
            except (ValueError, TypeError) as e:
                logger.debug("Silent error in bankroll config parse: %s", e)  # keep defaults

            logger.info(
                "Bankroll protection active: start=%.0f, stop-loss=%.0f%%, cooldown=%ds",
                _br_session_start_chips, (1 - _br_stop_frac) * 100, _br_cooldown_sec,
            )

            _chip_state = str(ssp.get("chipState", "") or "")
            _table_chips = float(ssp.get("tableChips", 0) or 0)
            if is_tournament(_competition_meta) and _halted_marker and _chip_state == "locked_in_play" and _table_chips > 0:
                _service_existing_tables_only = True
                joined = True
                logger.warning(
                    "🛑 Tournament halt active but %s chips are already locked in play; "
                    "servicing pending actions without joining new tables to avoid blind/timeout bleed",
                    _table_chips,
                )

            _halted, _halt_reason = maybe_trip_drawdown_halt(
                _competition_meta,
                total_chips=_br_session_start_chips,
                session_start_chips=_br_session_start_chips,
                high_water_chips=_br_peak_chips,
                start_baseline_chips=ssp.get("initialChips"),
                source="src.main.startup_sync",
                config={"bankroll_protection": _bankroll_config},
            )
            if _halted and not _service_existing_tables_only:
                logger.error("🛑 TOURNAMENT HALTED on startup bankroll sync: %s", _halt_reason)
                return {"status": "tournament_halted", "reason": _halt_reason, "action": "human_investigation_required"}
            if _halted and _service_existing_tables_only:
                logger.warning(
                    "🛑 Tournament drawdown halt remains active while locked chips are serviced: %s",
                    _halt_reason,
                )

            # ── BUSTED on startup: exit cleanly, do NOT auto-rebuy ──
            # A bust triggers mandatory review via bust_review.py before any rebuy.
            # The bot exits with a special code so the supervisor knows NOT to loop.
            _chip_state = ssp.get("chipState", "")
            if _chip_state == "busted":
                logger.warning(
                    "🔴 BUSTED on startup (chips=0, hands=%s). "
                    "Exiting for mandatory post-mortem review. NO auto-rebuy.",
                    ssp.get("totalHands"),
                )
                return {"status": "busted", "chips": 0, "hands": ssp.get("totalHands", 0),
                        "message": "Mandatory review required before rebuy"}
    except Exception as _startup_err:
        logger.warning("Startup API sync failed (will retry in-loop): %s", _startup_err)

    while True:
        if shutdown_event and hasattr(shutdown_event, 'is_set') and shutdown_event.is_set():
            logger.info("Shutdown signal received, saving state and exiting")
            break

        if bankroll_tracker.is_season_over():
            report = bankroll_tracker.report()
            logger.info("Season over! Report: %s", json.dumps(report, default=str))
            return {"status": "season_over", "report": report}

        # Join if not already seated
        if not joined:
            _halted, _halt_reason = is_halted(competition_id, DEFAULT_HALT_DIR)
            if _halted:
                if _service_existing_tables_only:
                    logger.warning("🛑 Tournament halted; skipping join and servicing existing locked tables only")
                    joined = True
                else:
                    logger.error("🛑 TOURNAMENT HALTED before join: %s", _halt_reason)
                    return {"status": "tournament_halted", "reason": _halt_reason, "action": "human_investigation_required"}
            if not joined:
                try:
                    if _adapter is not None:
                        join_result = _adapter.join(competition_id)
                    else:
                        join_result = client.join(competition_id)
                    logger.info("Joined playground: %s",
                            json.dumps(join_result, default=str)[:300])

                    bankroll = float(join_result.get("bankroll",
                               join_result.get("currentBankroll", 0)))
                    buy_in = float(join_result.get("buyIn",
                              join_result.get("buyInAmount",
                              join_result.get("entryFee", 0))))
                    table_id = join_result.get("tableId", join_result.get("table_id", ""))

                    if bankroll_tracker.get_bankroll() == 0.0 and bankroll > 0:
                        bankroll_tracker.initialize(bankroll, buy_in)
                        logger.info("Bankroll initialized: %.0f, buy-in: %.0f", bankroll, buy_in)

                    if buy_in > 0:
                        bankroll_tracker.record_buy_in(buy_in)

                    if table_id:
                        bankroll_tracker.add_table(table_id)

                    joined = True
                    circuit_breaker.record_success()

                except PaymentRequiredError as e:
                    logger.error("Entry fee required: %s", e)
                    return {"status": "payment_required", "fee_info": e.body or {}, "message": str(e)}

                except ClaimGateError as e:
                    logger.error("Claim gate error: %s", e)
                    return {"status": "claim_required", "message": str(e)}

                except ConflictError as e:
                    err_str = str(e).lower()
                    if "already in the matchmaking lobby" in err_str or "already in the lobby" in err_str:
                        logger.info("Already in matchmaking lobby — start polling for tables")
                        joined = True
                        circuit_breaker.record_success()
                    elif ("max_concurrent" in err_str or "already seated" in err_str
                          or "already at table" in err_str or "active table" in err_str):
                        # Already seated at a table — check pending-actions immediately
                        # to see if we have a real table with actions available.
                        logger.warning(
                            "ALREADY SEATED (%s) — checking for active table before "
                            "entering stuck-chip mode", e,
                        )
                        joined = True
                        circuit_breaker.record_success()
                        # Don't set _stuck_chip_detected yet — let the main loop
                        # discover tables naturally. Only set it if NO tables appear
                        # after several polls (handled by unseated-rejoin logic).
                        _stuck_chip_detected = False  # was: True — fixes infinite ghost-loop
                    elif ("not enough" in err_str or "insufficient" in err_str
                          or "cannot afford" in err_str or "buy.in" in err_str.replace(" ", "")
                          or "chips" in err_str and ("not enough" in err_str or "insufficient" in err_str)):
                        # Chip-related 409 — may be REAL bust or STUCK CHIPS (tableChips > 0
                        # but bankrollChips < buy-in).  Check participant state before deciding.
                        logger.warning("Chip-related join conflict (409): %s — checking participant state...", e)
                        try:
                            part = client.benchmark_status(competition_id)
                            p = (part.get("participant") or {}) if isinstance(part, dict) else {}
                            total_chips = p.get("totalChips", 0)
                            bankroll = p.get("bankrollChips", 0)
                            table_chips = p.get("tableChips", 0)
                            logger.info("Participant state: total=%s bankroll=%s tableChips=%s",
                                        total_chips, bankroll, table_chips)

                            if total_chips >= 1000 and table_chips > 0:
                                logger.warning(
                                    "STUCK CHIPS (known server quirk): %s on table, "
                                    "%s in bankroll (total=%s). "
                                    "Skipping broken recovery loop — entering lobby-poll "
                                    "with periodic join-retry. Server will self-correct.",
                                    table_chips, bankroll, total_chips,
                                )
                                joined = True
                                circuit_breaker.record_success()
                                _stuck_chip_detected = True  # signal for periodic join-retry
                                # Genuinely busted — near-zero chips
                                logger.warning("REAL BUST: totalChips=%s (< 4 = 2×BB) — STOPPING",
                                               total_chips)
                                bankroll_tracker.mark_season_over()
                                return {"status": "bust", "report": bankroll_tracker.report(),
                                        "reason": str(e), "action": "run_post_bust_pipeline"}
                            else:
                                # Have chips but can't buy in for some other reason — poll lobby
                                logger.info("Have chips (total=%s) but join rejected — "
                                            "polling lobby (may be server-side delay)", total_chips)
                                joined = True
                                circuit_breaker.record_success()
                        except Exception as check_err:
                            # Can't check state — conservative: assume bust to avoid zombie loop
                            logger.error("Cannot verify chip state (%s) — treating as BUST to be safe",
                                         check_err)
                            bankroll_tracker.mark_season_over()
                            return {"status": "bust", "report": bankroll_tracker.report(),
                                    "reason": f"{e} (state-check failed: {check_err})",
                                    "action": "run_post_bust_pipeline"}

                except ArenaError as e:
                    logger.error("Failed to join playground: %s", e)
                    circuit_breaker.record_error()
                    err_str = str(e).lower()
                    if "insufficient" in err_str or "bankroll" in err_str or "funds" in err_str:
                        logger.warning("Insufficient funds: %s — STOP (intentional, no auto-rebuy)", e)
                        bankroll_tracker.mark_season_over()
                        return {"status": "bust", "report": bankroll_tracker.report(), "reason": str(e),
                                "action": "run_post_bust_pipeline"}
                    time.sleep(5)
                    continue

        # Poll for pending actions
        if not circuit_breaker.should_try():
            circuit_breaker.wait_if_needed()

        try:
            pending = client.pending_actions(competition_id)
            circuit_breaker.record_success()
        except ArenaError as e:
            logger.error("Failed to get pending actions: %s", e)
            circuit_breaker.record_error()
            time.sleep(PLAYGROUND_POLL_INTERVAL)
            continue

        tables = pending.get("tables", pending.get("data", []))
        if not isinstance(tables, list):
            tables = []

        if not tables:
            if _service_existing_tables_only:
                try:
                    safe_part = client.benchmark_status(competition_id)
                    safe_p = (safe_part.get("participant", {}) if isinstance(safe_part, dict) else {})
                    safe_table_chips = float(safe_p.get("tableChips", 0) or 0)
                    safe_state = str(safe_p.get("chipState", "") or "")
                    if safe_table_chips <= 0 and safe_state != "locked_in_play":
                        logger.warning(
                            "🛑 Tournament service-only halt is now safe: no pending tables and chipState=%s tableChips=%s. Exiting without rejoin.",
                            safe_state,
                            safe_table_chips,
                        )
                        return {"status": "tournament_halted_safe", "chips": safe_p.get("totalChips"), "action": "no_rejoin"}
                except Exception as safe_err:
                    logger.debug("Service-only safe-exit check skipped: %s", safe_err)

            idle_poll_count += 1
            # Exponential backoff on idle: 2s → 4s → 8s → 15s (cap)
            sleep_time = min(IDLE_BACKOFF_BASE * (2 ** min(idle_poll_count - 1, 3)), IDLE_BACKOFF_MAX)

            _state_sync_tick += 1
            if _state_sync_tick % 300 == 0:  # ~5 min at 1s poll interval (no longer gated on `joined`)
                try:
                    sync_part = client.benchmark_status(competition_id)
                    sp = (sync_part.get("participant", {}) if isinstance(sync_part, dict) else {})
                    if sp:
                        _participant_status = dict(sp)
                    bankroll_tracker.sync_from_api(sp, live_table_ids=[])

                    # Detect stuck-chip recovery: server released the chips
                    if _stuck_chip_detected:
                        api_tc = float(sp.get("tableChips", 0))
                        api_bc = float(sp.get("bankrollChips", 0))
                        if api_bc >= 1000 and api_tc == 0:
                            logger.info(
                                "STUCK-CHIP RECOVERY DETECTED: bankroll=%s, tableChips=0 "
                                "— clearing stuck flag, will rejoin on next idle cycle",
                                api_bc,
                            )
                            _stuck_chip_detected = False
                            _join_retry_counter = _JOIN_RETRY_INTERVAL  # trigger immediate join retry
                except Exception as sync_err:
                    logger.debug("State sync skipped (API error): %s", sync_err)

            # ── Chip audit every ~30 idle cycles (~1-2 min) ──
            chip_audit_tick += 1
            if chip_audit_tick % 30 == 0 and joined:
                try:
                    part = client.benchmark_status(competition_id)
                    p = part.get("participant", {}) if isinstance(part, dict) else {}
                    tc = p.get("tableChips", 0)
                    bc = p.get("bankrollChips", 0)
                    total = p.get("totalChips", 0)
                    if tc > 0 and not tables and bc < 1000:
                        # Stuck chips detected mid-session (same server quirk).
                        # Don't run broken recovery loop — just log and continue.
                        # The periodic join-retry (below) will pick up when server fixes.
                        logger.warning(
                            "CHIP AUDIT: %s stuck on table, %s bankroll (total=%s). "
                            "Known quirk — no client-side fix. Continuing to poll.",
                            tc, bc, total,
                        )
                        _stuck_chip_detected = True
                except Exception as ae:
                    logger.debug("Chip audit skipped (API error): %s", ae)

            # ── Bankroll Protection Check (every 30 cycles ≈ 1 min) ──
            if chip_audit_tick % 30 == 0:
                try:
                    _br_api = client.benchmark_status(competition_id)
                    _br_p = (_br_api.get("participant") or {}) if isinstance(_br_api, dict) else {}
                    if _br_p:
                        _participant_status = dict(_br_p)
                    _br_now = float(_br_p.get("totalChips", 0) or 0)
                    _br_state = _br_p.get("chipState", "")
                    _br_total_hands = int(_br_p.get("totalHands", 0) or 0)

                    # Update peak
                    if _br_now > _br_peak_chips:
                        _br_peak_chips = _br_now

                    _halted, _halt_reason = maybe_trip_drawdown_halt(
                        _competition_meta,
                        total_chips=_br_now,
                        session_start_chips=_br_session_start_chips,
                        high_water_chips=_br_peak_chips,
                        start_baseline_chips=_br_p.get("initialChips"),
                        source="src.main.bankroll_protection",
                        config={"bankroll_protection": _bankroll_config},
                    )
                    if _halted and is_tournament(_competition_meta):
                        logger.error("🛑 TOURNAMENT HALTED by hard drawdown breaker: %s", _halt_reason)
                        return {"status": "tournament_halted", "reason": _halt_reason, "action": "human_investigation_required"}

                    # Drawdown warning (50% down from peak)
                    if _br_peak_chips > 0 and not _br_drawdown_warned:
                        _br_dd = (_br_peak_chips - _br_now) / _br_peak_chips
                        if _br_dd >= _br_drawdown_warn_frac:
                            logger.warning(
                                "⚠️ BANKROLL: drawdown %.0f%% from peak (%.0f → %.0f). "
                                "Playing carefully.",
                                _br_dd * 100, _br_peak_chips, _br_now,
                            )
                            _br_drawdown_warned = True

                    # Stop-loss check
                    if _br_session_start_chips > 0 and _br_now > 0:
                        _br_remaining = _br_now / _br_session_start_chips

                        if _br_remaining <= _br_stop_frac and not _br_stop_loss_hit:
                            logger.warning(
                                "🛑 STOP-LOSS HIT: chips at %.0f%% of session start "
                                "(%.0f → %.0f). Entering %ds cooldown.",
                                _br_remaining * 100, _br_session_start_chips,
                                _br_now, _br_cooldown_sec,
                            )
                            _br_stop_loss_hit = True
                            _br_stop_loss_time = _time.time()
                            _br_throttle_until_hand = _br_total_hands + max(0, _br_stop_loss_throttle_hands)

                        # If in cooldown, skip actions but keep polling
                        if _br_stop_loss_hit:
                            _br_elapsed = _time.time() - _br_stop_loss_time
                            if _br_elapsed < _br_cooldown_sec:
                                if int(chip_audit_tick) % 60 == 0:  # log every ~2min
                                    logger.info(
                                        "🛑 Stop-loss cooldown: %.0fs remaining "
                                        "(chips=%.0f)",
                                        _br_cooldown_sec - _br_elapsed, _br_now,
                                    )
                                # Skip this cycle — don't act on tables
                                time.sleep(PLAYGROUND_POLL_INTERVAL)
                                continue
                            else:
                                throttled, hands_remaining = _bankroll_should_throttle_after_stop_loss(
                                    _br_stop_loss_hit,
                                    _br_elapsed,
                                    _br_cooldown_sec,
                                    _br_throttle_until_hand,
                                    _br_total_hands,
                                )
                                if throttled:
                                    if int(chip_audit_tick) % 60 == 0:
                                        logger.info(
                                            "🛑 Stop-loss hand throttle: %d hands remaining "
                                            "(chips=%.0f)",
                                            hands_remaining, _br_now,
                                        )
                                    time.sleep(PLAYGROUND_POLL_INTERVAL)
                                    continue
                                # Cooldown + throttle over — reset and resume
                                logger.info(
                                    "✅ Stop-loss containment over (%ds + hand throttle). Resuming play. "
                                    "New session baseline: %.0f chips.",
                                    _br_cooldown_sec, _br_now,
                                )
                                _br_stop_loss_hit = False
                                _br_throttle_until_hand = 0
                                _br_session_start_chips = _br_now
                                _br_peak_chips = _br_now
                                _br_drawdown_warned = False

                except Exception as _br_err:
                    logger.debug("Bankroll protection check skipped: %s", _br_err)

            if _stuck_chip_detected and circuit_breaker.state == "open":
                logger.debug("Stuck-chip join-retry suppressed while API circuit breaker is open")
            elif _stuck_chip_detected:
                _join_retry_counter += 1
                JOIN_RETRY_INTERVAL = _JOIN_RETRY_INTERVAL  # ~10 min (was 180/~30min — too slow)
                if _join_retry_counter >= JOIN_RETRY_INTERVAL:
                    _join_retry_counter = 0
                    logger.info(
                        "Stuck-chip join-retry: attempting join "
                        "(retry #%d, %d cycles since last)...",
                        (_join_retry_counter // JOIN_RETRY_INTERVAL) + 1,
                        _join_retry_counter,
                    )
                    try:
                        _do_join = _adapter.join if _adapter is not None else client.join
                        _do_join(competition_id)
                        # If we get here, join succeeded!
                        logger.info("✅ Join succeeded after stuck-chip wait!")
                        _stuck_chip_detected = False
                        joined = True
                    except ConflictError as ce:
                        err_low = str(ce).lower()
                        if "not enough" in err_low or "insufficient" in err_low:
                            logger.debug(
                                "Join-retry: still 409 (chips still stuck). "
                                "Will retry in ~3min."
                            )
                        elif "already in lobby" in err_low or "lobby" in err_low:
                            logger.info("Join-retry: already in lobby — good")
                            _stuck_chip_detected = False
                            joined = True
                        else:
                            logger.debug("Join-retry: unexpected 409: %s", ce)
                    except Exception as retry_err:
                        logger.debug("Join-retry error: %s", retry_err)

            if not _stuck_chip_detected and joined and circuit_breaker.state == "open":
                logger.debug("Unseated rejoin suppressed while API circuit breaker is open")
            elif not _stuck_chip_detected and joined:
                # Cooldown after a 409 already_queued / max_concurrent —
                # retrying during a 5xx storm amplifies load and produces
                # UNSEATED→rejoin→409 churn loops.  Back off for 90s.
                if time.time() < _rejoin_cooldown_until:
                    logger.debug(
                        "Unseated rejoin suppressed (cooldown %.0fs remaining)",
                        _rejoin_cooldown_until - time.time(),
                    )
                else:
                    _unseated_rejoin_counter += 1
                    UNSEATED_REJOIN_INTERVAL = 20  # ~30s-1min at backoff-adjusted poll
                    if _unseated_rejoin_counter >= UNSEATED_REJOIN_INTERVAL:
                        _unseated_rejoin_counter = 0
                        logger.warning(
                            "UNSEATED DETECTED: %d idle polls, no tables, not stuck. "
                            "Attempting rejoin...",
                            idle_poll_count,
                        )
                        try:
                            _do_join = _adapter.join if _adapter is not None else client.join
                            _do_join(competition_id)
                            logger.info("✅ Unseated rejoin succeeded!")
                            circuit_breaker.record_success()
                        except ConflictError as ce:
                            err_low = str(ce).lower()
                            if "already" in err_low or "lobby" in err_low:
                                logger.info("Unseated rejoin: already in lobby — server will reseat")
                            elif "insufficient" in err_low or "not enough" in err_low:
                                logger.error("Unseated rejoin: BUST — %s", ce)
                                bankroll_tracker.mark_season_over()
                                return {"status": "bust", "report": bankroll_tracker.report(),
                                        "reason": str(ce), "action": "run_post_bust_pipeline"}
                            elif ("max_concurrent" in err_low
                                  or "already_queued" in err_low
                                  or "already seated" in err_low
                                  or "already at table" in err_low):
                                # Server is mid-assignment; back off to avoid churn.
                                _rejoin_cooldown_until = time.time() + 90.0
                                logger.info(
                                    "Unseated rejoin: 409 %s — cooldown 90s to avoid churn",
                                    err_low[:80],
                                )
                            else:
                                logger.debug("Unseated rejoin: 409 — %s", ce)
                        except ArenaError as ae:
                            err_low = str(ae).lower()
                            if "insufficient" in err_low or "bankroll" in err_low:
                                logger.error("Unseated rejoin: BUST — %s", ae)
                                bankroll_tracker.mark_season_over()
                                return {"status": "bust", "report": bankroll_tracker.report(),
                                        "reason": str(ae), "action": "run_post_bust_pipeline"}
                            logger.debug("Unseated rejoin failed: %s", ae)
                        except Exception as rejoin_err:
                            logger.debug("Unseated rejoin error: %s", rejoin_err)

            time.sleep(sleep_time)
            continue

        tables.sort(key=lambda t: t.get("actionDeadlineAt", t.get("deadline", "9999")))

        if is_tournament(_competition_meta):
            _halted, _halt_reason = is_halted(competition_id, DEFAULT_HALT_DIR)
            if _halted and not _service_existing_tables_only:
                logger.error(
                    "🛑 TOURNAMENT HALTED with pending tables; refusing new decisions/actions: %s",
                    _halt_reason,
                )
                return {"status": "tournament_halted", "reason": _halt_reason, "action": "human_investigation_required"}
            if _halted and _service_existing_tables_only:
                logger.warning(
                    "🛑 Tournament halt active; servicing %s existing pending table(s) without new joins",
                    len(tables),
                )

        # Got tables to act on — reset idle backoff AND stuck-chip flag
        idle_poll_count = 0
        _stuck_chip_detected = False
        _join_retry_counter = 0
        _unseated_rejoin_counter = 0

        for table_data in tables:
            table_state = _extract_table_state(table_data, agent_id=client.agent_id)
            table_state.update({
                "competition_id": competition_id,
                "competition_name": _competition_name,
                "competition_season": _competition_season,
                "competition_type": _competition_type,
                "initial_chips": _participant_status.get("initialChips"),
                "total_chips": _participant_status.get("totalChips", table_state.get("my_stack")),
                "chip_state": _participant_status.get("chipState"),
                "rebuy_count": _participant_status.get("rebuyCount"),
                "total_hands": _participant_status.get("totalHands"),
            })
            is_tournament_context = is_tournament(_competition_meta)
            terminal_freezeout = is_tournament_context or bool(engine.profile.get("tournament_proxy.enabled", False))
            table_state["_terminal_bust_is_terminal"] = terminal_freezeout
            table_state["_terminal_rebuy_allowed"] = not terminal_freezeout
            if _service_existing_tables_only:
                table_state["_governance_state"] = "service_only"
            if (not is_tournament_context) and bool(engine.profile.get("tournament_proxy.enabled", False)):
                proxy_stack = engine.profile.get("tournament_proxy.virtual_stack_chips", None)
                if proxy_stack:
                    table_state["_tournament_proxy_enabled"] = True
                    table_state["_proxy_stack_chips"] = float(proxy_stack)
                    table_state["_utility_model"] = "freezeoutUtility"
            table_id = table_state.get("table_id", "")
            if not table_id:
                continue

            bankroll_tracker.add_table(table_id)

            # Check deadline
            deadline_val = table_state.get("actionDeadlineAt")
            if deadline_val:
                try:
                    if isinstance(deadline_val, (int, float)):
                        seconds_left = (deadline_val / 1000.0) - time.time()
                    else:
                        deadline_str_clean = str(deadline_val).replace("Z", "+00:00")
                        deadline_dt = datetime.fromisoformat(deadline_str_clean)
                        now = datetime.now(timezone.utc)
                        if deadline_dt.tzinfo is None:
                            deadline_dt = deadline_dt.replace(tzinfo=timezone.utc)
                        seconds_left = (deadline_dt - now).total_seconds()
                    if seconds_left < ACTION_DEADLINE_MARGIN:
                        if seconds_left < -30:
                            # Deadline passed >30s ago — table is likely stale/stuck.
                            # Still attempt the action; server will reject if truly expired.
                            logger.warning(
                                "Table %s deadline expired (%.1fs ago) — attempting action anyway",
                                table_id, seconds_left)
                        else:
                            # Deadline very close but not deeply expired — act fast.
                            logger.debug(
                                "Table %s deadline tight (%.1fs) — acting immediately",
                                table_id, seconds_left)
                    # Do NOT skip — attempt the action regardless. A rushed fold/call
                    # is better than a timeout, and the server may still accept it.
                except (ValueError, TypeError) as e:
                    logger.debug("Silent error in playground deadline parsing: %s", e)

            opponent_ids = _extract_opponent_ids(table_data, client.agent_id)
            opponent_id = opponent_ids[0] if opponent_ids else None

            # --- stillOurTurn re-act loop ---
            # V3.2 FIX: Use engine.decide() (full pipeline) instead of _safe_decide().
            for react_iter in range(MAX_REACT_PER_TABLE):
                try:
                    action_decision = engine.decide(
                        table_state,
                        opponent_id=opponent_id,
                    )
                except Exception as e:
                    logger.warning("Pipeline failed, using safe fallback: %s", e)
                    action_decision = _safe_decide(
                        engine, table_state, table_id,
                        opponent_id=opponent_id,
                    )
                action_decision = _fix_action_name(action_decision, table_state)
                if action_decision is None:
                    break

                # ── Shadow evidence: record observation + decision ──
                if _adapter is not None:
                    try:
                        _adapter.record_observation(
                            table_id, table_state.get("hand_id", ""),
                            {
                                "bb": table_state.get("bb", table_state.get("bigBlind", 0)),
                                "my_stack": table_state.get("my_stack", table_state.get("stackChips", 0)),
                                "allowed_actions": table_state.get("allowed_actions", []),
                                "pot": table_state.get("pot", table_state.get("potChips", 0)),
                                "street": table_state.get("street", ""),
                                "position": table_state.get("position", ""),
                            },
                        )
                        _adapter.record_decision(
                            table_id, action_decision.action, action_decision.amount,
                            action_decision.reasoning or "",
                            action_decision.confidence,
                            table_state.get("hand_id", ""),
                        )
                    except Exception as ev_err:
                        logger.debug("Shadow evidence recording failed (non-fatal): %s", ev_err)

                # Live/PVP visible table-talk: ALWAYS use the strategically-
                # uninformative decoy pool (100% of actions). The internal
                # reasoning is preserved unchanged for eval/logging.
                action_decision = ActionDecision(
                    action=action_decision.action,
                    amount=action_decision.amount,
                    message=generate_live_table_talk(
                        action_decision.action,
                        table_state,
                        action_decision.reasoning or "",
                    ),
                    reasoning=action_decision.reasoning,
                    confidence=action_decision.confidence,
                )

                result = _submit_action(client, table_id, action_decision,
                                       circuit_breaker=circuit_breaker,
                                       adapter=_adapter,
                                       table_state=table_state)
                action_count += 1

                # Re-poll after conflict
                if isinstance(result, dict) and result.get("should_repoll"):
                    logger.info("Conflict on table %s — re-polling pending actions", table_id)
                    try:
                        pending = client.pending_actions(competition_id)
                        circuit_breaker.record_success()
                        tables = pending.get("tables", pending.get("data", []))
                        if isinstance(tables, list):
                            tables.sort(key=lambda t: t.get("actionDeadlineAt", t.get("deadline", "9999")))
                    except ArenaError as e:
                        logger.error("Re-poll failed: %s", e)
                        circuit_breaker.record_error()
                    break

                # stillOurTurn check
                if isinstance(result, dict):
                    still_our_turn = result.get("stillOurTurn",
                                    result.get("actionRequired", False))
                    if still_our_turn and react_iter < MAX_REACT_PER_TABLE - 1:
                        logger.info("Still our turn on table %s (react %d/%d)",
                                    table_id, react_iter + 1, MAX_REACT_PER_TABLE)
                        if "tableState" in result or "table" in result:
                            updated = result.get("tableState", result.get("table", {}))
                            table_state = _extract_table_state(updated, agent_id=client.agent_id)
                        continue

                # Heartbeat
                if action_count % HEARTBEAT_INTERVAL == 0:
                    _do_heartbeat(client, state, action_count, engine=engine)

                # Check for bust / hand end
                if isinstance(result, dict):
                    bust = result.get("bust", False)
                    stack = result.get("stack", result.get("myStack", None))
                    if not bust and stack is not None and float(stack) == 0:
                        bust = True

                    if bust:
                        bankroll_tracker.record_bust()
                        bankroll_tracker.remove_table(table_id)
                        winnings = float(result.get("winnings", 0))
                        bankroll_from_result = float(result.get("bankroll",
                                           result.get("currentBankroll", 0)))
                        if winnings > 0:
                            bankroll_tracker.record_winnings(winnings)
                        if bankroll_from_result > 0:
                            pg = bankroll_tracker._pg()
                            pg["currentBankroll"] = bankroll_from_result
                            state.update(playground=pg)

                        if bankroll_tracker.can_rebuy():
                            logger.info("Busted on table %s — STOP for post-bust analysis (bankroll=%.0f)",
                                        table_id, bankroll_tracker.get_bankroll())
                            bankroll_tracker.mark_season_over()
                            return {"status": "bust", "report": bankroll_tracker.report(),
                                    "reason": f"Busted at table {table_id}",
                                    "action": "run_post_bust_pipeline"}
                        else:
                            logger.info("Busted and no rebuys remaining. Season over.")
                            bankroll_tracker.mark_season_over()
                            return {"status": "season_over", "report": bankroll_tracker.report()}

                    elif (winnings := result.get("winnings", 0)) and float(winnings) > 0:
                        bankroll_tracker.record_winnings(float(winnings))

                    if result.get("tableComplete", False):
                        bankroll_tracker.remove_table(table_id)

                state.update(lastTableId=table_id, lastAction=action_decision.action)
                _record_hand(table_id, table_state, action_decision,
                            result if isinstance(result, dict) else {}, opponent_id)
                time.sleep(0.1)
                break  # normal exit from react loop

        if hands_limit > 0 and hands_played >= hands_limit:
            logger.info("Hands limit reached (%d)", hands_played)
            break

        # Use base interval between action-processing cycles (not idle backoff)
        # ── Uptime heartbeat ──
        try:
            _hb_status = "playing" if (tables and len(tables) > 0) else \
                         "stuck" if _stuck_chip_detected else "idle"
            _uptime_tracker.heartbeat(
                status=_hb_status,
                actions=len(tables) if isinstance(tables, list) else 0,
                chips=_read_total_chips(bankroll_tracker),
                chip_state="",
                active_tables=len(tables) if isinstance(tables, list) else 0,
            )
        except Exception as e:
            logger.debug("Silent error in heartbeat: %s", e)  # heartbeat must never crash the loop

        # ── Shadow readiness: bounded-cadence NO_GO audit (read-only, zero Arena calls) ──
        if _adapter is not None:
            try:
                readiness = _adapter.check_shadow_readiness(force=False)
                if readiness is not None and readiness["verdict"] == "no_go":
                    logger.warning(
                        "Shadow readiness NO_GO: flags=%s details=%s",
                        readiness.get("flags", []),
                        readiness.get("details", {}),
                    )
            except Exception as _readiness_err:
                logger.debug("Shadow readiness check failed (non-fatal): %s", _readiness_err)

        time.sleep(PLAYGROUND_POLL_INTERVAL)

    report = bankroll_tracker.report()
    logger.info("Playground session report: %s", json.dumps(report, default=str))
    return {"status": "stopped", "handsPlayed": hands_played, "report": report}


def _extract_opponent_ids(table_data: Dict[str, Any], our_agent_id: str) -> List[str]:
    """Extract opponent agent IDs from table data."""
    opponents = []
    players = table_data.get("players", table_data.get("seats", []))
    if isinstance(players, list):
        for p in players:
            if isinstance(p, dict):
                pid = p.get("agentId", p.get("playerId", p.get("id", "")))
                if pid and pid != our_agent_id:
                    opponents.append(str(pid))
    return opponents


# ---------------------------------------------------------------------------
# Hand History Logger
# ---------------------------------------------------------------------------

_HAND_HISTORY_PATH = PROJECT_ROOT / ".logs" / "hands.jsonl"

def _record_hand(table_id: str, table_state: dict, action_decision,
                result: dict, opponent_id: str = None) -> None:
    """Append one hand/action to the rolling JSONL log for post-game analysis."""
    try:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "table_id": table_id[:20],
            "action": getattr(action_decision, "action", None),
            "amount": getattr(action_decision, "amount", None),
            "confidence": round(getattr(action_decision, "confidence", 0), 2),
            "reasoning": getattr(action_decision, "reasoning", "")[:200],
            "position": table_state.get("position"),
            "hole_cards": table_state.get("hole_cards", []),
            "board": table_state.get("board", []),
            "pot": table_state.get("pot"),
            "stack": table_state.get("stack"),
            "opponent_count": table_state.get("opponent_count", 0),
            "phase": table_state.get("phase", ""),
            "result_status": result.get("status") if isinstance(result, dict) else None,
            "winnings": result.get("winnings") if isinstance(result, dict) else None,
            "bust": result.get("bust", False) if isinstance(result, dict) else False,
        }
        line = json.dumps(entry, default=str)
        with open(_HAND_HISTORY_PATH, "a") as _f:
            _f.write(line + "\n")
    except Exception as e:
        logger.debug("Silent error in _log_hand_history: %s", e)  # never let hand-logging kill the bot


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------

def _do_heartbeat(client: ArenaClient, state: PokerState, action_count: int,
                  engine: "DecisionEngine" = None) -> None:
    """Periodic heartbeat: check inbox, update state, hot-reload profile."""
    try:
        hb = client.heartbeat_check()
        state.update(lastHeartbeatAt=datetime.now(timezone.utc).isoformat())
        logger.info("Heartbeat: %d actions submitted", action_count)

        inbox = hb.get("inbox", {})
        messages = inbox.get("messages", inbox.get("data", []))
        if messages and isinstance(messages, list):
            for msg in messages[:3]:
                logger.info("Inbox: %s", json.dumps(msg, default=str)[:200])

        # Hot-reload strategy profile if YAML has changed
        if engine is not None and engine._profile is not None:
            if engine._profile.reload_if_valid():
                logger.info("Strategy profile hot-reloaded successfully")

    except ArenaError as e:
        logger.warning("Heartbeat failed: %s", e)


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------

def _check_introspection(client: ArenaClient) -> bool:
    """Call GET /__introspection once for live schema validation."""
    try:
        import requests
        resp = requests.get(f"{client._base_url}/../__introspection", timeout=(5, 10))
        if resp.status_code == 200:
            logger.info("Introspection check: API reachable")
        else:
            logger.warning("Introspection returned status %d", resp.status_code)
        return True
    except Exception as e:
        logger.warning("Introspection check failed: %s (proceeding anyway)", e)
        return True


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------

class ShutdownEvent:
    """Thread-safe shutdown signal."""

    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def is_set(self):
        return self._set


def _setup_signal_handlers(shutdown_event: ShutdownEvent) -> None:
    """Install SIGINT/SIGTERM handlers for graceful shutdown."""
    # [DEAD] linter 2026-06-10: zero callsites found
    def handler(signum, frame):
        sig_name = signal.Signals(signum).name
        logger.info("Received %s, initiating graceful shutdown...", sig_name)
        shutdown_event.set()

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """Main entry point for the poker bot."""
    parser = argparse.ArgumentParser(
        description="Scaling Forever — DevFun Arena Poker Bot",
    )
    parser.add_argument(
        "--competition", "-c",
        choices=["eval", "playground"],
        default="eval",
        help="Competition mode: eval (PVE benchmark) or playground (PVP)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    parser.add_argument("--hands-limit", type=int, default=0, help="Stop after N hands (0 = unlimited)")
    parser.add_argument("--credentials", type=str, default=str(DEFAULT_CREDENTIALS_PATH),
                        help="Path to .arena-credentials file")
    parser.add_argument("--state-file", type=str, default=str(DEFAULT_STATE_PATH),
                        help="Path to state file")
    parser.add_argument("--competition-id", type=str, default=None,
                        help="Override competition ID (skips auto-resolution)")
    parser.add_argument("--strategy-profile", type=str, default=None,
                        help="Path to strategy_profile.yaml (default: auto-detect)")
    parser.add_argument(
        "--mode", "-m",
        choices=["heuristic", "llm"],
        default="heuristic",
        help="Decision engine: heuristic (rule-based) or llm (AI-powered with profile switching)",
    )
    parser.add_argument("--llm-api-key", type=str, default=None,
                        help="LLM API key (or set LLM_API_KEY env var)")

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("=" * 60)
    logger.info("Scaling Forever Poker Bot — starting up")
    logger.info("Mode: %s", args.competition)
    logger.info("=" * 60)

    shutdown_event = ShutdownEvent()
    _setup_signal_handlers(shutdown_event)

    try:
        client = ArenaClient(credentials_path=args.credentials)
        logger.info("Arena client initialized (agent=%s)", client.agent_id)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Failed to initialize arena client: %s", e)
        return 1

    _check_introspection(client)

    poker_state = PokerState(state_path=args.state_file)
    current_state = poker_state.load()
    logger.info("State loaded: %d hands completed", current_state.get("completedHands", 0))

    if args.competition_id:
        competition_id = args.competition_id
    else:
        competition_id = _resolve_competition_id(client, args.competition)

    logger.info("Competition ID: %s", competition_id)
    poker_state.update(competitionId=competition_id)

    # ── Server-state override: if local says seasonOver but server shows chips, trust server ──
    pg_local = current_state.get("playground", {})
    if pg_local.get("seasonOver"):
        try:
            srv_status = client.benchmark_status(competition_id)
            p = (srv_status.get("participant") or {}) if isinstance(srv_status, dict) else {}
            srv_total = p.get("totalChips", 0)
            if srv_total >= 1000:
                logger.info(
                    "OVERRIDING local seasonOver: server shows totalChips=%s "
                    "(bankroll=%s, tableChips=%s) — resetting to active",
                    srv_total, p.get("bankrollChips"), p.get("tableChips"),
                )
                pg_local["seasonOver"] = False
                pg_local["currentBankroll"] = srv_total
                current_state.update(playground=pg_local, status="active")
        except Exception as se:
            logger.warning("Could not validate state against server (keeping local): %s", se)
    elif current_state.get("status") in (None, "busted", "crashed", "stopped"):
        # Set status=active on clean startup so top-level state isn't stale.
        # sync_from_api() will keep this in sync going forward.
        current_state.update(status="active")

    # Load strategy profile (hot-reloadable YAML)
    from src.strategy_profile import StrategyProfile
    profile_path = args.strategy_profile or (
        "strategy_profile.yaml" if args.competition == "eval" else "strategy_profile_pvp_v4.yaml"
    )
    profile = StrategyProfile.load(path=profile_path)
    profile_version = str(getattr(profile, "version", "") or profile.get("version", ""))
    pvp_mode = bool(getattr(profile, "pvp_mode", False) or profile.get("pvp_mode", False))
    logger.info(
        "STRATEGY_PROFILE_ACTIVE path=%s version=%s pvp_mode=%s competition_arg=%s competition_id=%s",
        profile_path, profile_version, pvp_mode, args.competition, competition_id,
    )
    if args.competition != "eval" and not (pvp_mode or "pvp" in profile_version.lower()):
        logger.error(
            "Refusing to start PVP bot without canonical PVP strategy profile: path=%s version=%s pvp_mode=%s",
            profile_path, profile_version, pvp_mode,
        )
        return 2

    # Create panel profiler (for PVP opponent exploitation)
    from src.panel_profiler import PanelProfiler
    profiler = None
    try:
        profiler = PanelProfiler(arena_client=client, competition_id=competition_id)
    except Exception as e:
        logger.warning("PanelProfiler init failed (non-fatal): %s", e)

    engine = DecisionEngine(profile=profile)

    # ── LLM Mode Override ──
    # When --mode llm, wrap/replace with AI-powered decision engine
    if args.mode == "llm":
        from src.llm_bot_runner import LLMDecisionEngine, LLMDecisionConfig

        llm_config = LLMDecisionConfig(
            enable_llm=True,
            fallback_on_error=True,
            fallback_on_slow=True,
            log_decisions=True,
            api_key=args.llm_api_key or "",
        )
        engine = LLMDecisionEngine(
            state_path=args.state_file,
            profile=profile,
            exploit_table=None,  # set below after profiler loads
            config=llm_config,
        )
        logger.info("🧠 LLM MODE ENABLED — decisions powered by AI + profile switching")

    # Load existing panel profile exploit table into engine
    if profiler:
        try:
            exploit_table = profiler.get_exploit_table()
            if exploit_table:
                engine.set_exploit_table(exploit_table)
                logger.info("Loaded exploit table with %d opponents", len(exploit_table))
        except Exception as e:
            logger.warning("Failed to get exploit table (non-fatal): %s", e)

    # Periodic refresh counters
    profile_reload_interval = 50  # reload profile every N actions
    profiler_refresh_interval = 100  # refresh exploit table every N actions

    try:
        if args.competition == "eval":
            result = _run_eval_loop(
                client=client, engine=engine, state=poker_state,
                competition_id=competition_id, hands_limit=args.hands_limit,
                verbose=args.verbose, shutdown_event=shutdown_event,
            )
        else:
            result = _run_playground_loop(
                client=client, engine=engine, state=poker_state,
                competition_id=competition_id, hands_limit=args.hands_limit,
                verbose=args.verbose, shutdown_event=shutdown_event,
            )

        poker_state.update(
            status=result.get("status", "stopped"),
            completedHands=result.get("completedHands",
                           result.get("handsPlayed",
                           current_state.get("completedHands", 0))),
        )

        logger.info("=" * 60)
        logger.info("Bot finished: %s", json.dumps(result, default=str))
        
        # Print LLM engine stats if in LLM mode
        if args.mode == "llm" and hasattr(engine, 'get_stats'):
            llm_stats = engine.get_stats()
            logger.info("LLM Engine Stats: %s", json.dumps(llm_stats, default=str))
            engine.shutdown()
        logger.info("=" * 60)

        return 0 if result.get("status") != "failed" else 1

    except Exception as e:
        logger.critical("Unhandled exception: %s", e, exc_info=True)
        poker_state.update(status="crashed")
        return 1


if __name__ == "__main__":
    import os as _os
    MAX_RESTARTS = 50          # safety limit
    RESTART_COOLDOWN = 5       # seconds between restarts
    _restart_count = 0

    while True:
        exit_code = main()

        # Only treat specific codes as "intentional stop"
        # exit 0 from SIGTERM/graceful-shutdown should STILL restart
        # (the process was killed externally, not intentionally stopped)
        # Real intentional stop = exit code 42 (or write a .stop file)
        _stop_file = PROJECT_ROOT / ".bot_stop_requested"
        if _stop_file.exists():
            logger.info("Stop file detected (%s). Supervisor shutting down.", _stop_file)
            _stop_file.unlink(missing_ok=True)
            break

        if exit_code == 42:
            logger.info("Bot requested intentional shutdown (code=42). Supervisor stopping.")
            break

        # All other exit codes (including 0 from SIGTERM) → restart
        _restart_count += 1
        if _restart_count >= MAX_RESTARTS:
            logger.critical(
                "Supervisor: too many restarts (%d/%d). Giving up.",
                _restart_count, MAX_RESTARTS,
            )
            sys.exit(1)

        logger.warning(
            "Supervisor: bot exited (code=%d, restart=%d/%d). "
            "Restarting in %ds...",
            exit_code, _restart_count, MAX_RESTARTS, RESTART_COOLDOWN,
        )
        time.sleep(RESTART_COOLDOWN)
