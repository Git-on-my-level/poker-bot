"""Structured hand history logger — writes JSON-lines to hand_logs/.

Each decision the bot makes is logged as a single JSON line containing
the full decision context: hand equity, strength classification, pot
state, action taken, and reasoning.  This enables post-run analysis
via scripts/analyze_run.py.

Design goals:
  - Lightweight: a single append-only file write per decision
  - Non-blocking: failures are logged but never raise
  - Auto-rotating: one file per day (hand_logs/run_YYYYMMDD.jsonl)
  - Thread-safe: uses a module-level lock for writes
"""

from __future__ import annotations

import json
import logging
# [REMOVED by linter] import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAND_LOGS_DIR = PROJECT_ROOT / "hand_logs"

_lock = threading.Lock()


def _ensure_log_dir() -> None:
    """Create hand_logs/ directory if it doesn't exist."""
    try:
        HAND_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.debug("Silent error in _ensure_log_dir: %s", e)


def _log_file_path() -> Path:
    """Return today's log file path: hand_logs/run_YYYYMMDD.jsonl."""
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    return HAND_LOGS_DIR / f"run_{today}.jsonl"


def _generate_hand_id(table_id: str, street: str) -> str:
    """Generate a short, unique hand ID from table_id + street + uuid."""
    short_table = table_id[:8] if table_id else "unknown"
    short_uuid = uuid.uuid4().hex[:8]
    return f"{short_table}_{street}_{short_uuid}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def log_decision(
    table_state: Dict[str, Any],
    action_taken: str,
    amount: int,
    confidence: float,
    reasoning: str,
    hand_equity: Optional[float] = None,
    hand_tier: Optional[str] = None,
    relative_strength: Optional[str] = None,
    spr: Optional[float] = None,
    is_bluff: Optional[bool] = None,
) -> None:
    """Log a single decision as a JSON line.

    This is designed to be called from DecisionEngine.decide() after
    the decision has been finalized.  All parameters that aren't
    available are set to null in the JSON output.

    Args:
        table_state: The game state dict (contains hole_cards, board,
            pot, to_call, my_stack, street, position, num_players,
            table_id, hand_id).
        action_taken: The final action chosen (fold/check/call/raise/all-in).
        amount: The amount associated with the action.
        confidence: Decision confidence (0-1).
        reasoning: Decision reasoning string.
        hand_equity: Estimated hand equity (0-1), if available.
        hand_tier: Hand tier string (PREMIUM/STRONG/MARGINAL/WEAK/TRASH), if available.
        relative_strength: Relative strength (AIR/WEAK/MEDIUM/STRONG/NUTS), if available.
        spr: Stack-to-Pot Ratio, if available.
        is_bluff: Whether this action is a bluff (True/False/None). If None,
            auto-detected from confidence < 0.5 or reasoning text.
    """
    try:
        now = datetime.now(timezone.utc)
        table_id = table_state.get("table_id", "")
        street = table_state.get("street", "unknown")

        # Use existing hand_id from table_state if provided, else generate one
        hand_id = table_state.get("hand_id") or _generate_hand_id(table_id, street)

        # V7 FIX (Jun 18): Auto-detect is_bluff when not explicitly provided.
        # V9 raised bluff confidence 0.30→0.70 which broke conf<0.50 detection.
        # Use three signals: explicit flag, confidence threshold, reasoning text.
        if is_bluff is None:
            is_bluff = False
            if isinstance(confidence, float) and confidence < 0.50:
                is_bluff = True
            if not is_bluff and reasoning and "bluff" in reasoning.lower():
                is_bluff = True

        def _num(value: Any, default: float = 0.0) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        def _bb(value: Any, bb: float) -> Optional[float]:
            if bb <= 0:
                return None
            return round(_num(value) / bb, 4)

        pot = table_state.get("pot", 0)
        to_call = table_state.get("to_call", table_state.get("current_bet", 0))
        my_stack = table_state.get("my_stack", table_state.get("stack", 0))
        bb = _num(table_state.get("bb", table_state.get("big_blind", table_state.get("bigBlind", 0))), 0.0)
        amount_kind = str(table_state.get("amount_kind") or "unknown")
        total_invested = table_state.get(
            "total_invested_this_hand",
            table_state.get("total_invested_this_hand_chips"),
        )
        total_invested_bb = table_state.get("total_invested_this_hand_bb")
        if total_invested_bb is None and total_invested is not None:
            total_invested_bb = _bb(total_invested, bb)

        record = {
            "timestamp": now.isoformat(),
            "competition_id": table_state.get("competition_id", table_state.get("competitionId", "")),
            "hand_id": hand_id,
            "table_id": table_id,
            "street": street,
            "hole_cards": table_state.get("hole_cards", []),
            "board": table_state.get("board", []),
            "bb": bb,
            "pot": pot,
            "pot_bb": _bb(pot, bb),
            "to_call": to_call,
            "to_call_bb": _bb(to_call, bb),
            "my_stack": my_stack,
            "my_stack_bb": _bb(my_stack, bb),
            "action_taken": action_taken,
            "amount": amount,
            "amount_kind": amount_kind,
            "amount_bb": _bb(amount, bb),
            "total_invested_this_hand_bb": total_invested_bb,
            "hand_equity": round(hand_equity, 4) if hand_equity is not None else None,
            "hand_tier": hand_tier,
            "relative_strength": relative_strength,
            "reasoning": reasoning[:200] if reasoning else "",
            "confidence": round(confidence, 3) if confidence is not None else None,
            "spr": round(spr, 2) if spr is not None else None,
            "is_bluff": is_bluff,
            "position": table_state.get("position", ""),
            "num_players": table_state.get("num_players", 0),
            "is_preflop_raiser": table_state.get("is_preflop_raiser"),
            "allowed_actions": table_state.get("allowed_actions", []),
            "decision_source": table_state.get("decision_source", ""),
            "profile_version": table_state.get("profile_version", ""),
        }

        line = json.dumps(record, default=str, ensure_ascii=False)

        with _lock:
            _ensure_log_dir()
            log_path = _log_file_path()
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    except Exception as e:
        # Never let logging errors affect the decision pipeline
        logger.warning("Hand logger error (non-fatal): %s", e)


def log_decision_from_decision(
    table_state: Dict[str, Any],
    decision: Any,
) -> None:
    """Convenience wrapper: log a Decision dataclass + table_state.

    Extracts hand analysis fields from the Decision object (populated
    by the postflop pipeline) and delegates to log_decision().
    """
    log_decision(
        table_state=table_state,
        action_taken=getattr(decision, "action", "unknown"),
        amount=getattr(decision, "amount", 0),
        confidence=getattr(decision, "confidence", 0.0),
        reasoning=getattr(decision, "reasoning", ""),
        hand_equity=getattr(decision, "hand_equity", None),
        hand_tier=getattr(decision, "hand_tier", None),
        relative_strength=getattr(decision, "relative_strength", None),
        spr=getattr(decision, "spr", None),
    )
