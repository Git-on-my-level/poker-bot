"""Decision engine — orchestrates all decision modules for the poker bot.

This module is the central hub that combines:
- Preflop strategy (preflop.py)
- Postflop strategy (postflop.py)
- Jam-or-fold mode for low SPR (jam_fold.py)
- Bet sizing (bet_sizing.py)
- Chat + reasoning generation (chat.py)
- Opponent tracking + PVP adaptation (opponent_tracker.py)

The decide() function:
1. Checks deadline safety
2. Routes to preflop, postflop, or jam-or-fold based on street + SPR
3. Clamps the resulting action to allowed_actions (never submit illegal move)
4. Validates amount
5. Generates chat message via chat.generate_message()
6. Generates reasoning via chat.generate_reasoning()
7. Returns ActionDecision with all fields needed for API submission
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

# V13: Increase recursion limit — equity estimation via MC simulation can stack
# deep on complex river boards. Default 1000 is too low for some runouts.
# The decision_engine also catches RecursionError as fallback (V12 fix),
# but preventing it entirely preserves EV on those 14+ hands per run.
sys.setrecursionlimit(5000)

from src.opponent_tracker import (
    OpponentTracker,
    OpponentType,
    StrategyAdjustment,
    sample_weight,
)
from src.strategy_profile import StrategyProfile
from src.jam_fold import jam_or_fold, is_jam_fold_zone, compute_spr as _compute_jam_spr
from src.hand_logger import log_decision_from_decision
from src.player_count import resolve_num_players
from src.tournament_context import apply_policy_stack_context, service_only_decision
# Lazy imports for preflop, postflop, bet_sizing, chat — avoid circular imports
# (postflop.py imports Decision from this module)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Decision output
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    """Structured decision output from the engine."""
    action: str          # "fold", "check", "call", "raise", "all_in"
    amount: int = 0      # bet amount (0 for non-bet actions)
    confidence: float = 0.0  # 0-1 confidence in this decision
    reasoning: str = ""  # human-readable explanation
    # Hand analysis fields (populated by postflop pipeline, used by hand_logger)
    hand_equity: Optional[float] = None      # 0-1 equity estimate
    hand_tier: Optional[str] = None          # PREMIUM/STRONG/MARGINAL/WEAK/TRASH
    relative_strength: Optional[str] = None  # AIR/WEAK/MEDIUM/STRONG/NUTS
    spr: Optional[float] = None              # Stack-to-Pot Ratio


@dataclass
class ActionDecision:
    """Complete decision ready for API submission.

    Includes the action, amount, chat message, and reasoning —
    everything needed by arena_client.submit_action().
    """
    action: str           # "fold", "check", "call", "raise", "all-in"
    amount: int = 0       # total chips for the action
    message: str = ""     # public chat message (<=500 chars, no hole cards)
    reasoning: str = ""   # eval reasoning (<=150 chars)
    confidence: float = 0.0  # internal confidence, not sent to API
    # Hand analysis fields (from Decision, used by hand_logger for introspection)
    hand_equity: Optional[float] = None      # 0-1 equity estimate
    hand_tier: Optional[str] = None          # PREMIUM/STRONG/MARGINAL/WEAK/TRASH
    relative_strength: Optional[str] = None  # AIR/WEAK/MEDIUM/STRONG/NUTS
    spr: Optional[float] = None              # Stack-to-Pot Ratio


# ---------------------------------------------------------------------------
# Action name normalization
# ---------------------------------------------------------------------------

# Map our internal action names to API-accepted names
_INTERNAL_TO_API = {
    "fold": "fold",
    "check": "check",
    "call": "call",
    "raise": "raise",
    "all_in": "all-in",
    "all-in": "all-in",
    "bet": "bet",  # API uses "bet" when first to act (no previous bet)
}

# Map API action names to internal names
_API_TO_INTERNAL = {
    "fold": "fold",
    "check": "check",
    "call": "call",
    "raise": "raise",
    "bet": "raise",  # Internally treat "bet" as "raise"
    "all-in": "all_in",
    "all_in": "all_in",
}


def _normalize_to_api(action: str) -> str:
    """Convert internal action name to API format."""
    return _INTERNAL_TO_API.get(action.lower(), action.lower())


def _normalize_to_internal(action: str) -> str:
    """Convert API action name to internal format."""
    return _API_TO_INTERNAL.get(action.lower(), action.lower())


# ---------------------------------------------------------------------------
# Deadline safety
# ---------------------------------------------------------------------------

DEADLINE_SAFETY_SECONDS = 3.0  # if less than this remains, use fast fallback
# Rationale: the fast fallback itself takes ~50-100ms, and the Arena submit
# round-trip can take 500ms+ under load.  At 2.0s the action was landing as
# `Conflict: It is not this agent's turn` because the deadline expired
# mid-flight.  3.0s gives enough buffer for the submit to complete.  See
# incident review 2026-07-19.


def _seconds_until_deadline(table_state: Dict[str, Any]) -> float:
    """Calculate seconds remaining until action deadline.

    Args:
        table_state: Must contain 'actionDeadlineAt' (Unix ms timestamp int,
                     or ISO timestamp string) or 'deadline_seconds' (float).

    Returns:
        Seconds remaining, or float('inf') if no deadline info.
    """
    deadline_val = table_state.get("actionDeadlineAt")
    if deadline_val:
        try:
            from datetime import datetime, timezone
            # Unix ms timestamp (e.g. 1780521191882)
            if isinstance(deadline_val, (int, float)):
                deadline_s = deadline_val / 1000.0
                now_s = time.time()
                delta = deadline_s - now_s
                return max(0.0, delta)
            if isinstance(deadline_val, str):
                deadline_str = deadline_val
                # Handle ISO format — may already have tzinfo (+00:00) or Z suffix
                if deadline_str.endswith("Z"):
                    deadline_str = deadline_str[:-1] + "+00:00"
                # If no timezone suffix at all, assume UTC
                elif "+" not in deadline_str:
                    if "T" in deadline_str:
                        deadline_str = deadline_str + "+00:00"
                try:
                    deadline = datetime.fromisoformat(deadline_str)
                    now = datetime.now(timezone.utc)
                    if deadline.tzinfo is None:
                        deadline = deadline.replace(tzinfo=timezone.utc)
                    delta = (deadline - now).total_seconds()
                    return max(0.0, delta)
                except (ValueError, TypeError):
                    pass  # Fall through to fallback
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse deadline %r: %s", deadline_val, e)

    # Fallback: explicit seconds
    secs = table_state.get("deadline_seconds")
    if secs is not None:
        try:
            return max(0.0, float(secs))
        except (ValueError, TypeError):
            pass

    return float("inf")


# ---------------------------------------------------------------------------
# Fast fallback for deadline pressure
# ---------------------------------------------------------------------------

def _fast_fallback(table_state: Dict[str, Any], allowed_actions: List[str]) -> Decision:
    """Make a quick decision when deadline is too close for deep reasoning.

    Strategy: call if affordable and legal, else check if legal, else fold.
    Never raise/all-in under time pressure (too risky without analysis).
    """
    allowed_lower = [a.lower().replace("-", "_") for a in allowed_actions]
    allowed_api = [a.lower() for a in allowed_actions]

    to_call = table_state.get("to_call", table_state.get("current_bet", 0))

    # If we can check, check (free)
    if "check" in allowed_lower:
        return Decision(action="check", confidence=0.5, reasoning="deadline fallback: check")

    # If we can call and it's affordable (less than 10% of stack or < 2 BB)
    if "call" in allowed_lower:
        my_stack = table_state.get("my_stack", table_state.get("stack", 1000))
        bb = table_state.get("bb", 10)
        if to_call == 0 or to_call < my_stack * 0.1 or to_call < bb * 2:
            return Decision(action="call", amount=int(to_call), confidence=0.4,
                            reasoning="deadline fallback: call")

    # Fold as last resort
    return Decision(action="fold", confidence=0.6, reasoning="deadline fallback: fold")


# ---------------------------------------------------------------------------
# Action clamping
# ---------------------------------------------------------------------------

def _clamp_action(
    decision: Decision,
    allowed_actions: List[str],
    table_state: Optional[Dict[str, Any]] = None,
) -> Decision:
    """Clamp the decision's action to one that is legal.

    If the chosen action is not in allowed_actions, downgrades:
      raise -> call -> check -> fold
      all_in -> raise -> call -> check -> fold

    Also handles "bet" <-> "raise" mapping: the API uses "bet" when we're
    first to act and "raise" when facing a bet, but internally we use "raise"
    for both.

    Returns:
        New Decision with clamped action (may change amount too).
    """
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)
    action_lower = decision.action.lower().replace("-", "_")

    # Already legal
    if action_lower in allowed_lower:
        return decision

    # Map raise <-> bet: API uses "bet" when first to act, "raise" when facing a bet
    # Internally we use "raise" for both. If API allows "bet" but not "raise",
    # convert our "raise" to "bet" and vice versa.
    if action_lower == "raise" and "bet" in allowed_lower:
        return Decision(action="bet", amount=decision.amount,
                        confidence=decision.confidence,
                        reasoning=decision.reasoning,
                        hand_equity=decision.hand_equity,
                        hand_tier=decision.hand_tier,
                        relative_strength=decision.relative_strength,
                        spr=decision.spr)
    if action_lower == "bet" and "raise" in allowed_lower:
        return Decision(action="raise", amount=decision.amount,
                        confidence=decision.confidence,
                        reasoning=decision.reasoning,
                        hand_equity=decision.hand_equity,
                        hand_tier=decision.hand_tier,
                        relative_strength=decision.relative_strength,
                        spr=decision.spr)

    # Downgrade paths
    if action_lower in ("raise", "all_in", "bet"):
        # V5 FIX: Detect when we're facing an effective all-in shove
        # This is critical: calling off your entire stack with a weak hand
        # is the #1 bust cause. We need stricter handling here.
        table_state_for_clamp = getattr(decision, '_table_state', None)
        is_facing_shove = False
        shove_call_pct = 0.0
        if table_state_for_clamp:
            tc_clamp = float(table_state_for_clamp.get("to_call",
                            table_state_for_clamp.get("current_bet", 0)))
            ms_clamp = float(table_state_for_clamp.get("my_stack",
                            table_state_for_clamp.get("stack", 1000)))
            if tc_clamp > 0 and ms_clamp > 0:
                shove_call_pct = tc_clamp / (ms_clamp + tc_clamp)
                is_facing_shove = shove_call_pct >= 0.85
        
        # Try call first (often legal when facing a bet), but never turn an
        # illegal raise into a catastrophic stack-off. This is the V23 fix for:
        # - S3 bust: AKo raise intent clamped to 8,286-chip all-in call
        # - S4 drawdown: 99/TT kept continuing 700BB–3000BB preflop raise wars
        if "call" in allowed_lower:
            table_state_for_clamp = table_state or getattr(decision, '_table_state', None)
            if table_state_for_clamp:
                tc_clamp = float(table_state_for_clamp.get("to_call",
                                table_state_for_clamp.get("current_bet", 0)) or 0)
                ms_clamp = float(table_state_for_clamp.get("my_stack",
                                table_state_for_clamp.get("stack", 0)) or 0)
                bb_clamp = float(table_state_for_clamp.get("bb", 0) or 0)
                call_pct = tc_clamp / (ms_clamp + tc_clamp) if (ms_clamp + tc_clamp) > 0 else 0.0
                facing_bb = tc_clamp / bb_clamp if bb_clamp > 0 and tc_clamp > 0 else 0.0
                is_preflop_3bet = "3-bet" in decision.reasoning or "3bet" in decision.reasoning.lower()

                if "fold" in allowed_lower and is_preflop_3bet:
                    if call_pct >= 0.25:
                        return replace(
                            decision, action="fold", amount=0, confidence=0.80,
                            reasoning=(decision.reasoning +
                                       f" [stack-off guard: raise illegal, fold instead of "
                                       f"calling {call_pct:.0%} of stack]"),
                        )
                    if facing_bb >= 100.0:
                        return replace(
                            decision, action="fold", amount=0, confidence=0.75,
                            reasoning=(decision.reasoning +
                                       f" [raise-war guard: raise illegal, fold instead of "
                                       f"calling vs {facing_bb:.1f}BB raise]"),
                        )

            to_call = decision.amount  # rough: use the amount as the call size
            
            # V5 FIX: When facing a shove, apply MUCH harsher confidence penalty
            # AND fold if original confidence was below threshold
            if is_facing_shove:
                if decision.confidence < 0.60:
                    # Original raise/confident action was actually low-conf.
                    # Facing an all-in with a weak raising hand → FOLD, don't call
                    if "fold" in allowed_lower:
                        return replace(decision, action="fold", confidence=0.6,
                                        reasoning=decision.reasoning +
                                        f" [SHOVE GUARD: folded to all-in, "
                                        f"orig_conf={decision.confidence:.2f}, "
                                        f"call={shove_call_pct:.0%} of stack]")
                
                # Even if above fold threshold, heavily penalize
                conf_mult = 0.5  # Much harsher than normal 0.8
            else:
                conf_mult = 0.8  # Normal downgrade
            
            return replace(decision, action="call", amount=int(to_call),
                            confidence=round(decision.confidence * conf_mult, 3),
                            reasoning=decision.reasoning + 
                            (f" [clamped: raise->call, SHOVE GUARD]" 
                             if is_facing_shove else " [clamped: raise->call]"))

        # Try check (no bet to call)
        if "check" in allowed_lower:
            return replace(decision, action="check", amount=0,
                            confidence=decision.confidence * 0.7,
                            reasoning=decision.reasoning + " [clamped: raise->check]")

        # Fold
        return replace(decision, action="fold", confidence=0.5,
                        reasoning=decision.reasoning + " [clamped: raise->fold]")

    if action_lower == "call":
        if "check" in allowed_lower:
            return replace(decision, action="check", amount=0,
                            confidence=decision.confidence * 0.9,
                            reasoning=decision.reasoning + " [clamped: call->check]")
        if "call" in allowed_lower:
            return replace(decision, confidence=decision.confidence * 0.9)
        # Call not available but we want to play — try check, then fold
        if "check" in allowed_lower:
            return replace(decision, action="check", amount=0,
                            confidence=decision.confidence * 0.7,
                            reasoning=decision.reasoning + " [clamped: call->check]")
        return replace(decision, action="fold", confidence=0.5,
                        reasoning=decision.reasoning + " [clamped: call->fold]")

    if action_lower == "check":
        # V22 safety: if we chose a free check but the API says check is illegal,
        # we are facing a bet. Do NOT convert a zero-cost check into a paid call;
        # that silently creates blind calls under state/allowed-action mismatch.
        if "fold" in allowed_lower:
            return replace(decision, action="fold", confidence=0.3,
                            reasoning=decision.reasoning + " [clamped: check->fold]")
        if "call" in allowed_lower:
            return replace(decision, action="call", amount=decision.amount or 0,
                            confidence=decision.confidence * 0.8,
                            reasoning=decision.reasoning + " [clamped: check->call, no fold available]")

    # Unknown action: fold
    logger.warning("Unknown action %r, falling back to fold", decision.action)
    return Decision(action="fold", confidence=0.3,
                    reasoning=f"unknown action {decision.action}, fallback fold")


# ---------------------------------------------------------------------------
# Shared risk overlay
# ---------------------------------------------------------------------------

def _profile_section(profile: Optional[Any], section: str) -> Dict[str, Any]:
    """Read a top-level section from either StrategyProfile or a test dict."""
    if profile is None:
        return {}
    if isinstance(profile, dict):
        value = profile.get(section, {})
    elif hasattr(profile, "get"):
        value = profile.get(section, {})
    else:
        value = {}
    return value if isinstance(value, dict) else {}


def _resolve_risk_overlay_config(
    table_state: Dict[str, Any],
    profile: Optional[Any],
) -> Optional[Dict[str, Any]]:
    """Return shared risk-overlay config independent of competition labels.

    Playground is the walk-forward test bed for the same strategy logic used in
    tournament play.  Arena competition metadata may be logged and used for API
    routing, but it must not select different strategy thresholds.  Older
    profiles may still contain a ``contexts`` list that used
    ``competition_name_keywords``; collapse those contexts into one conservative
    shared config instead of matching on tournament/playground names.
    """
    overlay_cfg = _profile_section(profile, "risk_overlay")
    if not overlay_cfg:
        # Backward-compatible read of old profile key; it is treated as the
        # same shared strategy overlay, not a tournament-only mode switch.
        overlay_cfg = _profile_section(profile, "tournament_risk_overlay")
    if overlay_cfg.get("enabled", True) is False:
        return None

    contexts = overlay_cfg.get("contexts")
    if isinstance(contexts, list) and contexts:
        enabled_contexts = [
            ctx for ctx in contexts
            if isinstance(ctx, dict) and ctx.get("enabled", True) is not False
        ]
        if not enabled_contexts:
            return None

        merged = dict(overlay_cfg)
        merged.pop("contexts", None)
        # Competition-specific keyword matching is intentionally ignored.  Use
        # the strictest numeric thresholds so legacy profiles become one shared
        # risk policy instead of a hidden mode fork.
        for key in ("min_stack_multiple", "max_risk_pct_big_stack", "max_facing_bb_big_stack"):
            vals = [float(ctx[key]) for ctx in enabled_contexts if key in ctx]
            if vals:
                merged[key] = min(vals)

        for key in ("premium_preflop_hands", "allow_postflop_relative_strength"):
            sets = [set(map(str, ctx[key])) for ctx in enabled_contexts if isinstance(ctx.get(key), list)]
            if sets:
                shared = set.intersection(*sets) if len(sets) > 1 else sets[0]
                merged[key] = sorted(shared)
        return merged

    return overlay_cfg


def _hole_notation_from_state(table_state: Dict[str, Any]) -> str:
    cards = table_state.get("hole_cards") or table_state.get("holeCards") or []
    if len(cards) < 2:
        return ""
    r1, r2 = str(cards[0])[0], str(cards[1])[0]
    order = "23456789TJQKA"
    if order.index(r1) < order.index(r2):
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = len(str(cards[0])) > 1 and len(str(cards[1])) > 1 and str(cards[0])[1] == str(cards[1])[1]
    return r1 + r2 + ("s" if suited else "o")


def _apply_free_check_guard(
    decision: Decision,
    table_state: Dict[str, Any],
    allowed_actions: List[str],
) -> Decision:
    """Prefer a legal zero-cost check over folding.

    Folding when ``to_call == 0`` and check is legal is dominated: checking
    realizes free equity and cannot increase stack exposure. Keep this as a
    final engine-level invariant so it covers preflop/postflop fallbacks and
    risk-overlay outputs without widening call/raise/all-in ranges.
    """
    action = decision.action.lower().replace("-", "_")
    if action != "fold":
        return decision

    allowed_lower = {_normalize_to_internal(a) for a in allowed_actions}
    if "check" not in allowed_lower:
        return decision

    raw_to_call = table_state.get("to_call", None)
    if raw_to_call is None:
        raw_to_call = table_state.get("current_bet", 0)
    try:
        to_call = float(raw_to_call or 0)
    except (TypeError, ValueError):
        return decision
    if to_call > 0:
        return decision

    return replace(
        decision,
        action="check",
        amount=0,
        confidence=max(decision.confidence, 0.55),
        reasoning=(
            f"{decision.reasoning} "
            "[free-check guard: check instead of fold when to_call=0]"
        ),
    )


def _apply_proxy_action_realizability(
    decision: Decision,
    table_state: Dict[str, Any],
    allowed_actions: List[str],
) -> Decision:
    """Keep Playground proxy execution bounded to the virtual stack.

    The pure policy may say "all-in" because it sees a virtual Tournament stack.
    On a deep Playground account, submitting Arena's real all-in would wager the
    *real* stack, not the proxy stack. Convert those proactive all-ins to a
    capped raise/call/fold adapter action unless the proxy stack is fully
    realizable. This preserves one shared policy while keeping the sandbox a
    safe Tournament proxy.
    """
    if not table_state.get("_tournament_proxy_enabled"):
        return decision
    if table_state.get("_proxy_fidelity") == "fully_realizable":
        return decision
    action = decision.action.lower().replace("-", "_")
    if action != "all_in":
        # Some paths clamp virtual all-in to a max-stack raise before this
        # adapter runs. Preserve an explicit audit marker and bounded amount.
        if action == "raise":
            try:
                proxy_stack = int(float(table_state.get("my_stack", table_state.get("stack", 0)) or 0))
                amount = int(float(decision.amount or 0))
            except (TypeError, ValueError):
                return decision
            if proxy_stack > 0 and amount >= proxy_stack:
                max_raise = int(float(table_state.get("max_raise", proxy_stack) or proxy_stack))
                min_raise = int(float(table_state.get("min_raise", 0) or 0))
                to_call = int(float(table_state.get("to_call", 0) or 0))
                capped_amount = min(proxy_stack, max_raise)
                if capped_amount >= min_raise:
                    return replace(
                        decision,
                        amount=capped_amount,
                        reasoning=(
                            f"{decision.reasoning} "
                            "[proxy-scaled: virtual stack commitment executed as capped raise]"
                        ),
                    )
                if "call" in {_normalize_to_internal(a) for a in allowed_actions} and to_call <= capped_amount:
                    return replace(decision, action="call", amount=to_call)
                return replace(decision, action="fold", amount=0)
        return decision

    allowed = {_normalize_to_internal(a) for a in allowed_actions}
    proxy_stack = int(float(table_state.get("my_stack", table_state.get("stack", decision.amount or 0)) or 0))
    max_raise = int(float(table_state.get("max_raise", proxy_stack) or proxy_stack))
    min_raise = int(float(table_state.get("min_raise", 0) or 0))
    to_call = int(float(table_state.get("to_call", 0) or 0))

    if "raise" in allowed:
        # A virtual stack cap is not itself a legal raise if the observed
        # minimum commitment is larger.  Do not reintroduce an invalid amount
        # after the earlier validator has run.
        amount = min(proxy_stack, max_raise)
        if amount >= min_raise:
            return replace(
                decision,
                action="raise",
                amount=amount,
                reasoning=(
                    f"{decision.reasoning} "
                    "[proxy-scaled: virtual all-in executed as capped raise; "
                    "real all-in is not a safe proxy action]"
                ),
            )
    if "call" in allowed and to_call <= proxy_stack:
        return replace(
            decision,
            action="call",
            amount=to_call,
            reasoning=(
                f"{decision.reasoning} "
                "[proxy-scaled: virtual all-in downgraded to call; "
                "real all-in is not a safe proxy action]"
            ),
        )
    return replace(
        decision,
        action="fold",
        amount=0,
        reasoning=(
            f"{decision.reasoning} "
            "[proxy-scaled: virtual all-in not safely executable]"
        ),
    )


def _apply_risk_overlay(
    decision: Decision,
    table_state: Dict[str, Any],
    allowed_actions: List[str],
    profile: Optional[Any] = None,
) -> Decision:
    """Preserve accumulated edge by capping large stack commitments.

    This is shared strategy logic. It may use observable state (stack multiple,
    risk %, facing size, hand class), but never Arena mode labels such as
    Playground vs Tournament.
    """
    overlay_cfg = _resolve_risk_overlay_config(table_state, profile)
    if overlay_cfg is None:
        return decision
    min_stack_multiple = float(overlay_cfg.get("min_stack_multiple", 5.0))
    max_risk_pct = float(overlay_cfg.get("max_risk_pct_big_stack", 0.20))
    max_facing_bb = float(overlay_cfg.get("max_facing_bb_big_stack", 100.0))
    risk_ramp = overlay_cfg.get("risk_pct_by_stack_multiple", {})
    premium_hands = {str(h).upper() for h in overlay_cfg.get("premium_preflop_hands", ["AA", "KK"])}
    postflop_allow = {
        str(s).upper()
        for s in overlay_cfg.get("allow_postflop_relative_strength", ["NUTS"])
    }

    action = decision.action.lower().replace("-", "_")
    if action in {"fold", "check"}:
        return decision

    allowed_lower = {_normalize_to_internal(a) for a in allowed_actions}

    stack = float(table_state.get("my_stack", table_state.get("stack", 0)) or 0)
    total = float(table_state.get("total_chips", table_state.get("totalChips", stack)) or stack)
    initial = float(table_state.get("initial_chips", table_state.get("initialChips", 0)) or 0)
    to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)) or 0)
    bb = float(table_state.get("bb", 0) or 0)
    num_players = resolve_num_players(table_state, fallback=6)

    stack_multiple = (total / initial) if initial > 0 else 1.0
    if stack_multiple < min_stack_multiple:
        return decision
    if isinstance(risk_ramp, dict) and risk_ramp:
        applicable_caps = []
        for multiple, cap in risk_ramp.items():
            try:
                if stack_multiple >= float(multiple):
                    applicable_caps.append(float(cap))
            except (TypeError, ValueError):
                continue
        if applicable_caps:
            max_risk_pct = min(max_risk_pct, min(applicable_caps))

    risk_amount = 0.0
    if action == "call":
        risk_amount = to_call if to_call > 0 else float(decision.amount or 0)
    elif action in {"raise", "bet", "all_in"}:
        risk_amount = float(decision.amount or 0)
    risk_pct = risk_amount / max(stack, 1.0)
    facing_bb = to_call / bb if bb > 0 and to_call > 0 else 0.0

    street = str(table_state.get("street", "")).lower()
    hand = _hole_notation_from_state(table_state)
    preflop_premium = street == "preflop" and hand.upper() in premium_hands
    postflop_nutted = (decision.relative_strength or "").upper() in postflop_allow
    if preflop_premium or postflop_nutted:
        return decision

    # Previous money is sunk: the cumulative-investment cap must not turn a
    # high-confidence, non-all-in postflop call into a fold.  Keep this narrow:
    # it protects only a payable call with an exceptional current equity model,
    # never raises/jams or preflop decisions.  This prevents the overlay from
    # folding made straights/sets merely because earlier value bets already
    # crossed its virtual-stack budget.
    equity = decision.hand_equity
    try:
        equity_f = float(equity) if equity is not None else None
    except (TypeError, ValueError):
        equity_f = None
    preserve_call_floor = float(overlay_cfg.get("preserve_high_equity_call_floor", 0.85))
    preserve_call_max_stack_pct = float(overlay_cfg.get("preserve_high_equity_call_max_stack_pct", 0.40))
    preserve_high_equity_call = (
        street != "preflop"
        and action == "call"
        and to_call > 0
        and equity_f is not None
        and equity_f >= preserve_call_floor
        and risk_pct <= preserve_call_max_stack_pct
    )
    if preserve_high_equity_call:
        return decision

    # Jam/raise candidates facing a bet need the same protection, but never by
    # preserving the oversized proactive action.  Convert an exceptional-
    # equity low-price stack-off candidate to the legal call *before* sunk
    # investment is evaluated.  This retains the overlay's anti-spew purpose
    # while preventing a made straight/set from becoming a fold merely because
    # previous value bets crossed the virtual-stack cumulative budget.
    #
    # But at low SPR we are already committed: jamming captures fold equity
    # and avoids letting the villain dictate river sizing.  Do not downgrade
    # a jam at SPR <= proactive_no_call_max_spr — that is a stack-off zone.
    candidate_spr = decision.spr
    if candidate_spr is None:
        pot_for_spr_early = float(table_state.get("pot", 0) or 0)
        candidate_spr = stack / pot_for_spr_early if pot_for_spr_early > 0 else None
    low_spr_stackoff = (
        candidate_spr is not None
        and float(candidate_spr) <= float(overlay_cfg.get("proactive_no_call_max_spr", 3.0))
    )
    if (
        street != "preflop"
        and action in {"raise", "bet", "all_in"}
        and to_call > 0
        and equity_f is not None
        and equity_f >= preserve_call_floor
        and (to_call / max(stack, 1.0)) <= preserve_call_max_stack_pct
        and "call" in allowed_lower
        and not low_spr_stackoff
    ):
        reason = (
            f"risk overlay: high-equity call instead of {action}; "
            f"equity={equity_f:.2f} to_call={to_call:.0f}"
        )
        logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
        return replace(
            decision,
            action="call",
            amount=int(to_call),
            confidence=max(decision.confidence, 0.80),
            reasoning=f"{decision.reasoning} [{reason}]",
        )

    # Classify strong postflop candidate shapes before the cumulative cap.
    # Prior value investment is sunk: a strong hand must be mapped to a legal
    # zero-price check or bounded facing-price call, rather than being folded
    # before the existing risk-action downgrade logic can run.  This does not
    # preserve a raise/jam and leaves marginal hands under the cumulative cap.
    rel = (decision.relative_strength or "").upper()
    strong_rels = {
        str(s).upper()
        for s in overlay_cfg.get("proactive_no_call_strong_relative_strength", ["STRONG", "NUTS"])
    }
    min_equity = float(overlay_cfg.get("proactive_no_call_min_equity", 0.70))
    is_strong_postflop_candidate = (
        street != "preflop"
        and action in {"raise", "bet", "all_in"}
        and (rel in strong_rels or (equity_f is not None and equity_f >= min_equity))
    )
    # Work out whether a normal risk/cumulative guard would otherwise fold this
    # candidate.  Strong-hand downgrades are only needed in those blocked shapes;
    # they must not replace ordinary low-risk value bets/checks.
    invested_for_mapping = 0.0
    for key in ("hero_invested_this_hand", "heroInvestedThisHand", "invested_this_hand", "our_total_invested", "our_current_bet"):
        if key in table_state:
            try:
                invested_for_mapping = max(0.0, float(table_state.get(key) or 0.0))
            except (TypeError, ValueError):
                invested_for_mapping = 0.0
            break
    cumulative_cap_for_mapping = float(overlay_cfg.get("max_cumulative_risk_pct", 0.0) or 0.0)
    cumulative_risk_for_mapping = (invested_for_mapping + risk_amount) / max(stack, 1.0)
    cumulative_blocked = cumulative_cap_for_mapping > 0 and cumulative_risk_for_mapping >= cumulative_cap_for_mapping
    max_spr = float(overlay_cfg.get("proactive_no_call_max_spr", 3.0))
    candidate_spr = decision.spr
    if candidate_spr is None:
        pot_for_spr = float(table_state.get("pot", 0) or 0)
        candidate_spr = stack / pot_for_spr if pot_for_spr > 0 else None
    ramp_starts = []
    if isinstance(risk_ramp, dict):
        for multiple in risk_ramp:
            try:
                ramp_starts.append(float(multiple))
            except (TypeError, ValueError):
                continue
    # High-SPR no-price preservation targets the elevated-stack ramp, where a
    # tightened preservation cap can otherwise turn strong value into a fold.
    # At the base stack multiple, retain normal value-bet behavior.
    elevated_stack_ramp = stack_multiple >= min(ramp_starts) if ramp_starts else stack_multiple >= min_stack_multiple
    high_spr_risk_blocked = (
        elevated_stack_ramp
        and (risk_pct >= max_risk_pct or facing_bb >= max_facing_bb)
        and candidate_spr is not None
        and float(candidate_spr) > max_spr
    )
    if (
        is_strong_postflop_candidate
        and to_call <= 0
        and "check" in allowed_lower
        and (cumulative_blocked or high_spr_risk_blocked)
        # Preserve value bets from very-high-equity hands (>= preserve_call_floor).
        # A set/straight/flush at 85%+ equity should bet for value, not be
        # downgraded to a free check.  Only medium-strong hands (0.70–0.85)
        # that the cap would otherwise fold need the check-downgrade.
        and not (equity_f is not None and equity_f >= preserve_call_floor)
    ):
        reason = (
            f"risk overlay: check instead of proactive {action}; "
            f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} to_call=0"
        )
        logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
        return replace(
            decision, action="check", amount=0,
            confidence=max(decision.confidence, 0.70),
            reasoning=f"{decision.reasoning} [{reason}]",
        )
    if (
        is_strong_postflop_candidate
        and to_call > 0
        and "call" in allowed_lower
        and cumulative_blocked
        and not low_spr_stackoff
    ):
        reason = (
            f"risk overlay: call instead of proactive {action}; "
            f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} "
            f"to_call={to_call:.0f} rel={rel or '?'} equity={equity_f if equity_f is not None else '?'}"
        )
        logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
        return replace(
            decision, action="call", amount=int(to_call),
            confidence=max(decision.confidence, 0.72),
            reasoning=f"{decision.reasoning} [{reason}]",
        )

    # Medium-equity postflop jam/raise candidate facing a bet that is clearly
    # +EV to call (equity well above pot-odds threshold) but below the
    # is_strong_postflop_candidate floor (default 0.70).  Without this guard
    # the cumulative cap folds a profitable call — the exact A9-on-9-high-turn
    # leak from Playground S7 (0.67 equity facing 23% pot odds = +68 chip EV).
    #
    # This mirrors the very-high-equity raise->call downgrade (L684) but uses a
    # pot-odds-aware equity floor instead of the absolute 0.85 floor, so only
    # genuinely profitable calls survive.  The oversized jam is never preserved.
    pot_for_odds = float(table_state.get("pot", 0) or 0)
    if pot_for_odds > 0 and to_call > 0:
        # Raw pot-odds threshold: fraction of (pot + to_call) we must win.
        pot_odds_needed = to_call / (pot_for_odds + to_call)
        # Require a comfortable margin above raw pot odds so that only clearly
        # profitable calls survive — not marginal break-even spots.
        medium_equity_call_margin = float(
            overlay_cfg.get("medium_equity_call_margin_above_odds", 0.15)
        )
        medium_equity_threshold = pot_odds_needed + medium_equity_call_margin
        if (
            street != "preflop"
            and action in {"raise", "bet", "all_in"}
            and equity_f is not None
            and equity_f < min_equity  # gap zone: not covered by strong guards
            and equity_f < preserve_call_floor  # not covered by the 0.85 guard
            and equity_f >= medium_equity_threshold
            and (to_call / max(stack, 1.0)) <= preserve_call_max_stack_pct
            and "call" in allowed_lower
        ):
            reason = (
                f"risk overlay: profitable call instead of {action}; "
                f"equity={equity_f:.2f} pot_odds={pot_odds_needed:.0%} "
                f"to_call={to_call:.0f}"
            )
            logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
            return replace(
                decision,
                action="call",
                amount=int(to_call),
                confidence=max(decision.confidence, 0.72),
                reasoning=f"{decision.reasoning} [{reason}]",
            )

    # Very-high-equity postflop value raises/bets/all-ins (>= preserve_call_floor)
    # must not be folded or downgraded by the cumulative-risk cap.  A set, straight,
    # or flush at 85%+ equity should bet/raise for value; folding it because prior
    # streets already invested chips is a sunk-cost fallacy that destroys EV.
    # This is the equity-based bypass for raises/all-ins only.  Calls are already
    # gated by preserve_high_equity_call above, which enforces a max-stack-pct
    # guard so catastrophic calls are still folded.
    very_high_equity_postflop = (
        street != "preflop"
        and equity_f is not None
        and equity_f >= preserve_call_floor
        and action in {"raise", "bet", "all_in"}
    )
    if very_high_equity_postflop:
        return decision

    cumulative_cap = float(overlay_cfg.get("max_cumulative_risk_pct", 0.0) or 0.0)
    if cumulative_cap > 0:
        invested = 0.0
        for key in ("hero_invested_this_hand", "heroInvestedThisHand", "invested_this_hand", "our_total_invested", "our_current_bet"):
            if key in table_state:
                try:
                    invested = max(0.0, float(table_state.get(key) or 0.0))
                except (TypeError, ValueError):
                    invested = 0.0
                break
        cumulative_risk_pct = (invested + risk_amount) / max(stack, 1.0)
        # Preflop non-all-in raises (open-raises and 3-bets) are the core
        # mechanism of preflop poker strategy.  The cumulative-risk cap exists
        # to prevent *postflop* over-commitment to speculative draws and medium
        # hands; applying it to a standard 3bb preflop open-raise or a 3-bet
        # folds QQ/JJ/TT/AK/AQ/JTs — every playable hand except AA/KK (which
        # are already exempted via ``premium_preflop_hands``).  Preflop all-ins
        # on non-premium hands are still capped below, preserving the overlay's
        # bankroll-protection purpose.
        preflop_non_allin_raise = (
            street == "preflop"
            and action in {"raise", "bet"}
        )
        if not preflop_non_allin_raise:
            if cumulative_risk_pct >= cumulative_cap and "fold" in allowed_lower:
                reason = (
                    f"risk overlay: fold instead of {action}; cumulative_risk={cumulative_risk_pct:.0%} "
                    f"cap={cumulative_cap:.0%} stack_multiple={stack_multiple:.2f} hand={hand or '?'}"
                )
                logger.warning("RISK_OVERLAY_BLOCK %s", reason)
                return replace(
                    decision,
                    action="fold",
                    amount=0,
                    confidence=max(decision.confidence, 0.80),
                    reasoning=f"{decision.reasoning} [{reason}]",
                )

    if risk_pct < max_risk_pct and facing_bb < max_facing_bb:
        return decision

    # Do not turn proactive strong value into a fold when there is no price to
    # call. The overlay's main job is preventing bad stack-off calls and
    # over-committed speculative raises. In low-SPR checked-to spots, a balanced
    # strategy keeps strong hands in a betting/checking mix; folding KK/STRONG
    # because an all-in candidate risks 100% of stack is dominated by checking
    # back or using a capped value bet.
    equity = decision.hand_equity
    try:
        equity_f = float(equity) if equity is not None else None
    except (TypeError, ValueError):
        equity_f = None
    rel = (decision.relative_strength or "").upper()
    strong_rels = {
        str(s).upper()
        for s in overlay_cfg.get("proactive_no_call_strong_relative_strength", ["STRONG", "NUTS"])
    }
    min_equity = float(overlay_cfg.get("proactive_no_call_min_equity", 0.70))
    max_spr = float(overlay_cfg.get("proactive_no_call_max_spr", 3.0))
    spr = decision.spr
    if spr is None:
        pot = float(table_state.get("pot", 0) or 0)
        spr = stack / pot if pot > 0 else None
    is_strong_no_call = (
        to_call <= 0
        and action in {"raise", "bet", "all_in"}
        and (rel in strong_rels or (equity_f is not None and equity_f >= min_equity))
        and (spr is None or float(spr) <= max_spr)
    )
    if is_strong_no_call:
        allowed_internal = allowed_lower
        pot = float(table_state.get("pot", 0) or 0)
        min_raise = int(table_state.get("min_raise", 0) or 0)
        max_raise = int(table_state.get("max_raise", stack) or stack)
        cap_pct = float(overlay_cfg.get("proactive_no_call_value_bet_stack_cap", max_risk_pct))
        pot_frac = float(overlay_cfg.get("proactive_no_call_value_bet_pot_frac", 0.60))
        capped_amount = int(max(min_raise, min(max_raise, max(1.0, pot * pot_frac), stack * cap_pct)))

        if "check" in allowed_internal:
            # Checked-to strong hands can preserve stack without folding. Prefer
            # the zero-risk line in tournament preservation mode; if checking is
            # not legal, fall back to a capped value size rather than a jam.
            reason = (
                f"risk overlay: check instead of proactive {action}; "
                f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} to_call=0"
            )
            logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
            return replace(
                decision,
                action="check",
                amount=0,
                confidence=max(decision.confidence, 0.70),
                reasoning=f"{decision.reasoning} [{reason}]",
            )
        if action == "all_in" and {"raise", "bet"} & allowed_internal and capped_amount > 0:
            new_action = "bet" if "bet" in allowed_internal and "raise" not in allowed_internal else "raise"
            reason = (
                f"risk overlay: downgrade proactive {action} to capped {new_action}; "
                f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} "
                f"to_call=0 rel={rel or '?'} equity={equity_f if equity_f is not None else '?'}"
            )
            logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
            return replace(
                decision,
                action=new_action,
                amount=capped_amount,
                confidence=max(decision.confidence, 0.72),
                reasoning=f"{decision.reasoning} [{reason}]",
            )
        if "check" in allowed_internal:
            reason = (
                f"risk overlay: check instead of proactive {action}; "
                f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} to_call=0"
            )
            logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
            return replace(
                decision,
                action="check",
                amount=0,
                confidence=max(decision.confidence, 0.70),
                reasoning=f"{decision.reasoning} [{reason}]",
            )

        # If check is not available in a zero-call strong-value spot, keep the
        # original proactive action. Converting a 70%+ / STRONG hand to fold
        # when no call is required is dominated and caused the S5 J9 straight
        # regression.
        return decision

    is_strong_facing_price = (
        to_call > 0
        and action in {"raise", "bet", "all_in"}
        and (rel in strong_rels or (equity_f is not None and equity_f >= min_equity))
    )
    if is_strong_facing_price and "call" in allowed_lower:
        reason = (
            f"risk overlay: call instead of proactive {action}; "
            f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} "
            f"to_call={to_call:.0f} rel={rel or '?'} equity={equity_f if equity_f is not None else '?'}"
        )
        logger.warning("RISK_OVERLAY_DOWNGRADE %s", reason)
        return replace(
            decision,
            action="call",
            amount=int(to_call),
            confidence=max(decision.confidence, 0.72),
            reasoning=f"{decision.reasoning} [{reason}]",
        )

    if "fold" not in allowed_lower:
        return decision

    reason = (
        f"risk overlay: fold instead of {action}; "
        f"stack_multiple={stack_multiple:.2f} risk_pct={risk_pct:.0%} "
        f"facing_bb={facing_bb:.1f} players={num_players} hand={hand or '?'}"
    )
    logger.warning("RISK_OVERLAY_BLOCK %s", reason)
    return replace(decision, action="fold", amount=0, confidence=max(decision.confidence, 0.80),
                   reasoning=f"{decision.reasoning} [{reason}]")


# ---------------------------------------------------------------------------
# Amount validation
# ---------------------------------------------------------------------------

def _validate_amount(decision: Decision, table_state: Dict[str, Any]) -> Decision:
    """Validate and adjust the bet/raise amount for legality.

    Ensures:
    - fold/check/call have correct amounts
    - raise amount is within [min_raise, max_raise]
    - all_in uses the full stack
    - When API uses "toAmount" semantics, raise/bet amounts represent
      TOTAL commitment on this street (not increment).
    """
    action = decision.action.lower().replace("-", "_")
    min_raise = int(table_state.get("min_raise", 0))
    max_raise = int(table_state.get("max_raise", table_state.get("my_stack",
                       table_state.get("stack", 0))))
    to_call = int(table_state.get("to_call", table_state.get("current_bet", 0)))
    our_current_bet = float(table_state.get("our_current_bet", 0))
    amount_semantics = table_state.get("amount_semantics", "toAmount")

    if action in ("fold", "check"):
        return replace(decision, amount=0)

    if action == "call":
        return replace(decision, amount=to_call)

    if action == "all_in":
        # toAmount: all-in means total commitment = max_raise (our entire stack + what we've bet)
        return replace(decision, amount=max_raise)

    if action in ("raise", "bet"):
        amount = decision.amount
        # bet_sizing and postflop produce "raise by" increment amounts.
        # If the API uses "toAmount" semantics, convert:
        #   toAmount = our_current_bet + raise_increment
        if amount_semantics == "toAmount" and our_current_bet > 0:
            amount = int(our_current_bet) + amount
        # Clamp to legal range (these are already in toAmount semantics from the API)
        if min_raise > 0 and amount < min_raise:
            logger.debug("Raising amount %d clamped to min_raise %d", amount, min_raise)
            amount = min_raise
        if amount > max_raise:
            # If we're trying to raise more than max, it's effectively all-in
            if max_raise > 0:
                logger.debug("Raising amount %d clamped to max_raise %d (all-in)", amount, max_raise)
                return replace(decision, action="all_in", amount=max_raise,
                               reasoning=decision.reasoning + " [amount->all-in]")
            amount = max_raise
        return replace(decision, amount=amount)

    return decision


# ---------------------------------------------------------------------------
# Decision Engine
# ---------------------------------------------------------------------------

class DecisionEngine:
    """Orchestrates all decision modules.

    Usage:
        engine = DecisionEngine()
        action = engine.decide(table_state, allowed_actions)
        # action is an ActionDecision ready for API submission
    """

    def __init__(
        self,
        state_path: Optional[str] = None,
        profile: Optional[StrategyProfile] = None,
        exploit_table: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._tracker = OpponentTracker(state_path=state_path)
        self._profile = profile or StrategyProfile()
        self._exploit_table: Dict[str, Any] = exploit_table or {}
        # Consecutive drift checks for drift_detector gating
        self._consecutive_drift_checks: int = 0

    @property
    def tracker(self) -> OpponentTracker:
        """Expose the opponent tracker for direct access (e.g. recording hands)."""
        return self._tracker

    @property
    def profile(self) -> StrategyProfile:
        """Expose the strategy profile for sub-module access."""
        return self._profile

    def set_exploit_table(self, exploit_table: Dict[str, Any]) -> None:
        """Set or update the exploit table from PanelProfiler."""
        self._exploit_table = exploit_table

    def decide(
        self,
        table_state: Dict[str, Any],
        allowed_actions: Optional[List[str]] = None,
        opponent_id: Optional[str] = None,
        num_pending_tables: int = 1,
        exploit_table: Optional[Dict[str, Any]] = None,
    ) -> ActionDecision:
        """Make a complete decision ready for API submission.

        This is the main entry point that:
        1. Checks deadline safety
        2. Routes to preflop or postflop sub-module
        3. Clamps action to allowed_actions
        4. Validates amount
        5. Generates chat message and reasoning
        6. Returns ActionDecision with all fields

        Args:
            table_state: Dict with the current game situation.
                Required keys vary by street, but typically include:
                - street: "preflop"|"flop"|"turn"|"river"
                - hole_cards: list of 2 card strings
                - board: list of community card strings (empty preflop)
                - pot: current pot size
                - current_bet / to_call: amount to call
                - my_stack / stack: our chip stack
                - position: our seat position
                - num_players: active players
                - allowed_actions: list of legal action strings
                - bb: big blind size
                - min_raise: minimum raise amount
                - max_raise: maximum raise amount (stack cap)
                - actionDeadlineAt: ISO timestamp for deadline
            allowed_actions: Override for legal actions list. If None,
                             reads from table_state["allowed_actions"].
            opponent_id: If provided, consult opponent tracker for adjustments.
            num_pending_tables: Number of tables awaiting action (including this
                one). Passed to postflop to scale down MC sims under pressure.
            exploit_table: Optional per-opponent exploit table from PanelProfiler.

        Returns:
            ActionDecision with action, amount, message, reasoning, confidence.
        """
        # Use provided exploit_table or fall back to stored one
        if exploit_table is not None:
            self._exploit_table = exploit_table

        # Inject exploit table + profile into table_state for sub-modules
        table_state = dict(table_state)  # shallow copy so we don't mutate caller
        table_state["_exploit_table"] = self._exploit_table
        table_state["_strategy_profile"] = self._profile
        table_state["_num_pending_tables"] = num_pending_tables
        table_state = apply_policy_stack_context(table_state)

        # Governance guard runs before the strategy pipeline.  SERVICE_ONLY is
        # check/fold-only containment and must never execute the full engine.
        if str(table_state.get("_governance_state", "active")).lower() == "service_only":
            decision = service_only_decision(table_state)
            log_decision_from_decision(table_state, decision)
            return self._build_action_decision(decision, table_state)

        if allowed_actions is None:
            allowed_actions = table_state.get("allowed_actions") or ["fold", "check", "call", "raise", "all-in"]
        allowed_actions = list(allowed_actions)

        # --- Deadline safety check (uses profile for threshold) ---
        deadline_safety = self._profile.get("decision_engine.deadline_safety_seconds",
                                            DEADLINE_SAFETY_SECONDS)
        seconds_left = _seconds_until_deadline(table_state)
        if seconds_left < deadline_safety:
            logger.warning("Deadline pressure: %.1fs remaining, using fast fallback",
                           seconds_left)
            decision = _fast_fallback(table_state, allowed_actions)
            decision = _clamp_action(decision, allowed_actions, table_state)
            decision = _validate_amount(decision, table_state)
            decision = _apply_risk_overlay(decision, table_state, allowed_actions, self._profile)
            decision = _apply_proxy_action_realizability(decision, table_state, allowed_actions)
            decision = _apply_free_check_guard(decision, table_state, allowed_actions)
            log_decision_from_decision(table_state, decision)
            return self._build_action_decision(decision, table_state)

        # --- Route to sub-module ---
        street = table_state.get("street", "preflop").lower()
        decision = self._route_decision(table_state, street, opponent_id)

        # --- Clamp to legal actions ---
        decision = _clamp_action(decision, allowed_actions, table_state)

        # --- Validate amount ---
        decision = _validate_amount(decision, table_state)

        # --- If raise, get precise sizing from bet_sizing ---
        if decision.action.lower().replace("-", "_") in ("raise", "bet"):
            decision = self._apply_bet_sizing(decision, table_state)

        # --- Shared risk overlay: preserve alpha, cap large stack commitments ---
        decision = _apply_risk_overlay(decision, table_state, allowed_actions, self._profile)
        decision = _apply_proxy_action_realizability(decision, table_state, allowed_actions)
        decision = _apply_free_check_guard(decision, table_state, allowed_actions)

        log_decision_from_decision(table_state, decision)
        return self._build_action_decision(decision, table_state)

    def _route_decision(
        self,
        table_state: Dict[str, Any],
        street: str,
        opponent_id: Optional[str],
    ) -> Decision:
        """Route to preflop or postflop sub-module based on street."""
        if street == "preflop":
            return self._decide_preflop(table_state, opponent_id)
        else:
            return self._decide_postflop(table_state, opponent_id)

    def _decide_preflop(
        self,
        table_state: Dict[str, Any],
        opponent_id: Optional[str],
    ) -> Decision:
        """Make a preflop decision using the preflop module."""
        from src import preflop as preflop_mod  # lazy import to avoid circular
        try:
            hole_cards = table_state.get("hole_cards", [])
            if len(hole_cards) >= 2:
                card1, card2 = hole_cards[0], hole_cards[1]
                hand_notation = preflop_mod.hand_notation(card1, card2)
            else:
                # No hole cards info — conservative fold
                logger.warning("No hole cards in preflop table_state, folding")
                return Decision(action="fold", confidence=0.3,
                                reasoning="no hole cards info")

            # Determine position
            position_str = table_state.get("position", "MP").upper()
            try:
                position = preflop_mod.Position[position_str]
            except KeyError:
                position = preflop_mod.Position.MP

            # Determine pot state
            pot_state = self._infer_pot_state(table_state)
            bb = float(table_state.get("bb", 10))
            my_stack = float(table_state.get("my_stack",
                            table_state.get("stack", 1000)))
            big_blinds = my_stack / bb if bb > 0 else 100.0

            # Calculate raise size we're facing. Arena-normalized states can
            # carry an explicit current_bet=0 while to_call contains the real
            # amount we must add; use the larger observed pressure so PVP
            # raise-war/speculative guards do not get bypassed by a zero field.
            current_bet = float(table_state.get("current_bet", 0) or 0)
            to_call_amt = float(table_state.get("to_call", 0) or 0)
            facing_amount = max(current_bet, to_call_amt)
            raise_size_bb = (facing_amount / bb) if bb > 0 and facing_amount > 0 else None

            # Count limp callers
            num_limpers = table_state.get("num_limpers", 0)

            # Derive freezeout_mode from normalized terminal context so the
            # preflop raise-fold bleed guard only fires in freezeout/tournament
            # survival spots, not in cash-like Playground testing.
            freezeout_mode = False
            ctx = table_state.get("_decision_context")
            if ctx is not None:
                terminal = getattr(ctx, "terminal", None)
                if terminal is not None:
                    freezeout_mode = bool(
                        getattr(terminal, "bust_is_terminal", False)
                        or not getattr(terminal, "rebuy_allowed", True)
                    )

            preflop_dec = preflop_mod.decide(
                hand_notation=hand_notation,
                position=position,
                pot_state=pot_state,
                big_blinds=big_blinds,
                raise_size_bb=raise_size_bb,
                num_limpers=num_limpers,
                profile=self._profile,
                freezeout_mode=freezeout_mode,
            )

            # Convert PreflopDecision to Decision
            action_str = preflop_dec.action.value.lower()
            # Preflop raise/all-in amount is in BB — convert to chips
            amount = 0
            if action_str in ("raise", "all_in") and preflop_dec.amount is not None:
                amount = int(preflop_dec.amount * bb)

            # Compute SPR for preflop
            pot = float(table_state.get("pot", 0))
            preflop_spr = (my_stack / pot) if pot > 0 else 999.0

            return Decision(
                action=action_str,
                amount=amount,
                confidence=preflop_dec.confidence,
                reasoning=preflop_dec.reasoning,
                spr=round(preflop_spr, 2),
            )

        except Exception as e:
            logger.error("Preflop decision failed: %s", e, exc_info=True)
            # Fallback: check or fold
            to_call = table_state.get("to_call", table_state.get("current_bet", 0))
            if to_call == 0:
                return Decision(action="check", confidence=0.3,
                                reasoning=f"preflop error fallback: {e}")
            return Decision(action="fold", confidence=0.3,
                            reasoning=f"preflop error fallback: {e}")

    def _decide_postflop(
        self,
        table_state: Dict[str, Any],
        opponent_id: Optional[str],
    ) -> Decision:
        """Make a postflop decision using the postflop module.

        For low SPR (< 3), routes to jam-or-fold mode instead of the
        normal postflop pipeline. This eliminates intermediate sizing
        that leaks EV against calling stations.
        """
        # --- Jam-or-fold check for low SPR ---
        my_stack = float(table_state.get("my_stack",
                         table_state.get("stack", 1000)))
        pot = float(table_state.get("pot", 0))
        spr = _compute_jam_spr(my_stack, pot)

        if is_jam_fold_zone(spr):
            return self._decide_jam_fold(table_state, opponent_id, spr)

        # --- Normal postflop pipeline (SPR >= 3) ---
        from src import postflop as postflop_mod  # lazy import to avoid circular
        try:
            # T3: Determine opponent type for variance scaling and inject into table_state
            _opp_type = self._resolve_opponent_type(opponent_id) if opponent_id else None
            if _opp_type is not None:
                table_state["_opponent_type"] = _opp_type

            # Postflop module returns a Decision directly
            decision = postflop_mod.decide_postflop(table_state, profile=self._profile)

            # V10 DIAGNOSTIC: Log postflop decision for debugging
            # V19 FIX: Handle hand_equity=None (range equity returns None for preflop/passthrough)
            _ehs_log = decision.hand_equity if decision.hand_equity is not None else 0.0
            logger.info(
                "V10-DBG: postflop returned action=%s conf=%.2f rel_str=%s ehs=%.3f",
                decision.action, decision.confidence,
                decision.relative_strength, _ehs_log,
            )

            # Apply opponent adjustments if we have a tracked opponent
            # First check exploit_table from PanelProfiler, then fall back to tracker
            exploit_adj = None
            if opponent_id and opponent_id in self._exploit_table:
                from src.panel_profiler import (
                    ExploitStrategy, BotType, exploit_strategy_to_adjustment,
                )
                bot_entry = self._exploit_table[opponent_id]
                exploit_strategy_dict = bot_entry.get("exploit", {})
                exploit_strategy = (
                    ExploitStrategy.from_dict(exploit_strategy_dict)
                    if isinstance(exploit_strategy_dict, dict) else ExploitStrategy()
                )
                bot_type_str = bot_entry.get("type", "UNKNOWN")
                try:
                    bot_type = BotType(bot_type_str)
                except ValueError:
                    bot_type = BotType.UNKNOWN
                exploit_adj = exploit_strategy_to_adjustment(exploit_strategy, bot_type)

            if exploit_adj is not None:
                # V9: DISABLED bluff suppression vs stations.
                # Top agents run 20-38% bluffPct. Suppression drove us from +243 (40% bluff)
                # to -47 (0% bluff). NEVER suppress bluffs — stations DO fold sometimes.
                # Only suppress extremely low-confidence bluffs (< 0.25) that are likely errors.
                if exploit_adj.get("never_bluff") and decision.action in ("raise", "all_in"):
                    if decision.confidence < 0.25:
                        logger.info("V10-DBG: SUPPRESSING bluff in decision_engine (conf=%.2f < 0.25)", decision.confidence)
                        logger.info("Suppressing very-low-conf bluff against station (panel) %s", opponent_id)
                        to_call = table_state.get("to_call", table_state.get("current_bet", 0))
                        if to_call > 0:
                            return replace(decision, action="call", amount=int(to_call),
                                            confidence=decision.confidence * 0.7,
                                            reasoning=decision.reasoning + " [panel: low-conf bluff->call]")
                        else:
                            return replace(decision, action="check", amount=0,
                                            confidence=decision.confidence * 0.7,
                                            reasoning=decision.reasoning + " [panel: low-conf bluff->check]")
            elif opponent_id and not self._tracker.get_stats(opponent_id) is None:
                adjustment = self._tracker.get_adjustment(opponent_id)
                # V9: Same disable — only suppress true errors (< 0.25 confidence)
                if adjustment.never_bluff and decision.action in ("raise", "all_in"):
                    if decision.confidence < 0.25:
                        logger.info("V10-DBG: SUPPRESSING bluff via tracker (conf=%.2f < 0.25)", decision.confidence)
                        logger.info("Suppressing very-low-conf bluff vs calling station %s",
                                    opponent_id)
                        to_call = table_state.get("to_call",
                                    table_state.get("current_bet", 0))
                        if to_call > 0:
                            return replace(decision, action="call",
                                            amount=int(to_call),
                                            confidence=decision.confidence * 0.7,
                                            reasoning=decision.reasoning +
                                                      " [opp-adjust: low-conf bluff->call]")
                        else:
                            return replace(decision, action="check", amount=0,
                                            confidence=decision.confidence * 0.7,
                                            reasoning=decision.reasoning +
                                                      " [opp-adjust: low-conf bluff->check]")

            return decision

        except Exception as e:
            logger.error("Postflop decision failed: %s", e, exc_info=True)
            to_call = table_state.get("to_call", table_state.get("current_bet", 0))
            if to_call == 0:
                return Decision(action="check", confidence=0.3,
                                reasoning=f"postflop error fallback: {e}")
            return Decision(action="fold", confidence=0.3,
                            reasoning=f"postflop error fallback: {e}")

    def _decide_jam_fold(
        self,
        table_state: Dict[str, Any],
        opponent_id: Optional[str],
        spr: float,
    ) -> Decision:
        """Make a jam-or-fold decision for low SPR situations.

        Routes to the jam_fold module which implements binary
        jam-or-fold logic (no intermediate sizing).

        T3: Determines opponent_type from exploit_table or OpponentTracker
        and passes it through for per-opponent-type threshold adjustment.
        """
        # T3: Determine opponent type (OpponentType enum) for variance scaling
        opponent_type = None  # Default: no type-specific modifier

        # Determine if opponent is a station — check exploit_table first
        is_station = False  # Default: don't assume station (was True hardcoded)
        if opponent_id and opponent_id in self._exploit_table:
            bot_entry = self._exploit_table[opponent_id]
            bot_type_str = bot_entry.get("type", "UNKNOWN")
            is_station = bot_type_str == "STATION"
            # T3: Map panel bot type to OpponentType
            try:
                from src.opponent_tracker import OpponentType
                _type_map = {
                    "STATION": OpponentType.CALLING_STATION,
                    "ROCK": OpponentType.ROCK,
                    "MANIAC": OpponentType.MANIAC,
                    "TAG": OpponentType.TAG,
                    "LAG": OpponentType.LAG,
                }
                opponent_type = _type_map.get(bot_type_str, OpponentType.UNKNOWN)
            except Exception:
                pass
        elif opponent_id:
            stats = self._tracker.get_stats(opponent_id)
            if stats and stats.hands_played >= 10:
                # Use tracked opponent type
                opponent_type = self._tracker.classify(opponent_id)
                is_station = opponent_type == OpponentType.CALLING_STATION
            else:
                # No data yet — assume station for Eval S1 panel
                is_station = True
                try:
                    from src.opponent_tracker import OpponentType
                    opponent_type = OpponentType.CALLING_STATION
                except Exception:
                    opponent_type = None
        else:
            # No opponent ID — assume station for Eval S1 panel
            is_station = True
            try:
                from src.opponent_tracker import OpponentType
                opponent_type = OpponentType.CALLING_STATION
            except Exception:
                opponent_type = None

        try:
            # Build JamFoldConfig from profile when available
            from src.jam_fold import JamFoldConfig
            cfg = JamFoldConfig.from_profile(self._profile) if self._profile else JamFoldConfig()
            jf_decision = jam_or_fold(
                table_state, is_station=is_station, config=cfg,
                opponent_type=opponent_type,  # T3: pass opponent type
            )
            logger.info(
                "Jam-or-fold: SPR %.1f, EHS %.2f, threshold %.2f -> %s (%s)",
                jf_decision.spr, jf_decision.effective_ehs,
                jf_decision.jam_threshold, jf_decision.action,
                jf_decision.reason,
            )

            # Preserve absolute-monster metadata through the low-SPR shortcut so
            # the shared risk overlay does not misclassify quads/straight flushes
            # as unknown-strength all-ins. This is still observable-state logic,
            # independent of Playground/Tournament labels.
            rel_strength = None
            hand_tier = None
            try:
                from src.hand_eval import HandEvaluator, RankCategory
                hole_cards = table_state.get("hole_cards", [])
                board = table_state.get("board", [])
                hand_result = HandEvaluator().evaluate(hole_cards, board)
                hand_tier = getattr(getattr(hand_result, "tier", None), "name", None)
                if getattr(hand_result, "rank_category", None) in (
                    RankCategory.STRAIGHT_FLUSH,
                    RankCategory.QUADS,
                ):
                    rel_strength = "NUTS"
            except Exception:
                rel_strength = None
                hand_tier = None

            return Decision(
                action=jf_decision.action,
                amount=jf_decision.amount,
                confidence=jf_decision.confidence,
                reasoning=jf_decision.reason,
                hand_equity=round(jf_decision.effective_ehs, 4) if hasattr(jf_decision, 'effective_ehs') else None,
                hand_tier=hand_tier,
                relative_strength=rel_strength,
                spr=round(jf_decision.spr, 2) if hasattr(jf_decision, 'spr') else None,
            )
        except RecursionError as e:
            # V12 FIX: RecursionError in jam_or_fold usually comes from
            # hand_eval.estimate_equity → _deterministic_equity recursive call.
            # Instead of falling back to check/fold (which costs EV), make a
            # decision based on hand strength classification alone (no MC sim).
            logger.error("Jam-or-fold RecursionError: %s — using hand-classification fallback", e)
            hole_cards = table_state.get("hole_cards", [])
            board = table_state.get("board", [])
            to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)))
            my_stack = float(table_state.get("my_stack", 1000))
            pot = float(table_state.get("pot", 0))

            # Classify hand without MC simulation (no recursion risk)
            try:
                from src.hand_eval import HandEvaluator, HandTier
                _eval_fallback = HandEvaluator()
                tier = _eval_fallback.classify_tier(hole_cards, board) if len(hole_cards) >= 2 else HandTier.TRASH
            except Exception:
                tier = HandTier.TRASH

            # V12: With made hands (pair+), bet/raise or call. Don't just check!
            if tier in (HandTier.PREMIUM, HandTier.STRONG):
                allowed_lower = set(a.lower().replace("-", "_") for a in
                                    table_state.get("allowed_actions", []))
                if "raise" in allowed_lower or "all_in" in allowed_lower:
                    return Decision(action="all_in", amount=int(my_stack),
                                    confidence=0.7,
                                    reasoning=f"V12 recursion fallback: jam made hand (tier={tier.name})")
                if "call" in allowed_lower and to_call > 0:
                    return Decision(action="call", amount=int(to_call),
                                    confidence=0.6,
                                    reasoning=f"V12 recursion fallback: call made hand (tier={tier.name})")
                return Decision(action="check", confidence=0.5,
                                reasoning=f"V12 recursion fallback: check made hand (tier={tier.name})")

            if tier == HandTier.MARGINAL:
                # Marginal hands (weak pair): call if affordable, check otherwise
                if to_call > 0 and to_call <= pot * 0.75:
                    return Decision(action="call", amount=int(to_call),
                                    confidence=0.45,
                                    reasoning="V12 recursion fallback: call marginal hand")
                return Decision(action="check", confidence=0.4,
                                reasoning="V12 recursion fallback: check marginal hand")

            # Weak/Trash: check or fold
            if to_call == 0:
                return Decision(action="check", confidence=0.3,
                                reasoning="V12 recursion fallback: check weak hand")
            if to_call <= pot * 0.33:
                return Decision(action="call", amount=int(to_call),
                                confidence=0.30,
                                reasoning="V12 recursion fallback: call small bet with weak hand")
            return Decision(action="fold", confidence=0.4,
                            reasoning=f"V12 recursion fallback: fold trash (original: {e})")

        except Exception as e:
            logger.error("Jam-or-fold decision failed: %s, falling back to fold/check", e)
            to_call = table_state.get("to_call", table_state.get("current_bet", 0))
            if to_call == 0:
                return Decision(action="check", confidence=0.3,
                                reasoning=f"jam-fold error fallback: {e}")
            return Decision(action="fold", confidence=0.3,
                            reasoning=f"jam-fold error fallback: {e}")

    def _infer_pot_state(self, table_state: Dict[str, Any]) -> "preflop_mod.PotState":
        """Infer the preflop pot state from table_state.

        Looks at the action history or current_bet to determine whether
        we're facing an unopened pot, limpers, a raise, or a 3bet.
        """
        from src import preflop as preflop_mod  # lazy import
        current_bet = float(table_state.get("current_bet", 0) or 0)
        raw_to_call = table_state.get("to_call", None)
        to_call = float(current_bet if raw_to_call is None else (raw_to_call or 0))
        our_current_bet = float(table_state.get("our_current_bet", 0))
        bb = float(table_state.get("bb", 10))

        # If to_call is 0 (nothing more for us to put in), we're either
        # unopened or facing limpers (BB option)
        net_to_call = to_call  # what we need to ADD to call

        # Check action history if available
        actions_this_street = table_state.get("actions_this_street",
                              table_state.get("preflop_actions", []))

        if actions_this_street:
            # Count raises in the action history
            raise_count = sum(
                1 for a in actions_this_street
                if isinstance(a, dict) and a.get("action", "").lower() in ("raise", "bet", "3bet", "4bet")
            )
            if raise_count >= 2:
                return preflop_mod.PotState.FACING_3BET
            elif raise_count == 1:
                return preflop_mod.PotState.FACING_RAISE
            elif any(
                isinstance(a, dict) and a.get("action", "").lower() == "call"
                for a in actions_this_street
            ):
                return preflop_mod.PotState.FACING_LIMPER
            return preflop_mod.PotState.UNOPENED

        # Fallback: infer from net_to_call (what we need to add)
        # to_call = 0 means no additional chips needed (unopened or BB option)
        if net_to_call == 0:
            # We've already put in enough. This is unopened/BB option.
            # Distinguish: if others have put in only the BB, it's UNOPENED.
            # If there are limpers (current_bet = BB but others called), FACING_LIMPER.
            # Heuristic: if our_current_bet covers the current_bet, it's unopened.
            if our_current_bet >= current_bet:
                return preflop_mod.PotState.UNOPENED
            else:
                return preflop_mod.PotState.FACING_LIMPER
        elif net_to_call <= bb:
            # Just a BB or limper call
            return preflop_mod.PotState.FACING_LIMPER
        elif net_to_call <= bb * 4:
            # Standard open raise
            return preflop_mod.PotState.FACING_RAISE
        else:
            # 3bet or bigger
            return preflop_mod.PotState.FACING_3BET

    def _resolve_opponent_type(self, opponent_id: str) -> Any:
        """T3: Resolve OpponentType for a given opponent.

        Uses the same resolution logic as _decide_jam_fold:
        1. Check exploit_table bot type mapping
        2. Use tracker.classify() for known opponents
        3. Default to CALLING_STATION for unknown

        Returns the OpponentType enum value or None if unresolvable.
        """
        try:
            from src.opponent_tracker import OpponentType
            # Check exploit table first (bot type → OpponentType)
            if self._exploit_table is not None and opponent_id in self._exploit_table:
                et = self._exploit_table[opponent_id]
                # [T3 fix] exploit_table entries are dicts, not objects — use .get() not getattr
                bot_type_str = et.get("type", "UNKNOWN") if isinstance(et, dict) else getattr(et, "type", "UNKNOWN")
                _type_map = {
                    "STATION": OpponentType.CALLING_STATION,
                    "ROCK": OpponentType.ROCK,
                    "MANIAC": OpponentType.MANIAC,
                    "TAG": OpponentType.TAG,
                    "LAG": OpponentType.LAG,
                }
                resolved = _type_map.get(str(bot_type_str).upper())
                if resolved is not None:
                    return resolved

            # Use tracker classification for known opponents
            if self._tracker is not None and hasattr(self._tracker, "classify"):
                opp_type = self._tracker.classify(opponent_id)
                if opp_type != OpponentType.UNKNOWN:
                    return opp_type

            # Default: CALLING_STATION (conservative — wider jams, less bluff)
            return OpponentType.CALLING_STATION
        except Exception:
            return None

    def _apply_bet_sizing(
        self,
        decision: Decision,
        table_state: Dict[str, Any],
    ) -> Decision:
        """Apply bet_sizing.choose_size() for raise/bet decisions.

        Preserve preflop open/iso sizes from src.preflop because they are
        profile-backed in BB and already converted to chips by _decide_preflop.
        Facing-raise 3-bet/4-bet paths retain the existing downstream sizing cap
        so risk-overlay behavior for raise wars does not drift.
        """
        if (
            str(table_state.get("street", "")).lower() == "preflop"
            and str(decision.reasoning or "").startswith("Open-raise")
        ):
            return decision

        from src import bet_sizing  # lazy import
        try:
            pot = float(table_state.get("pot", 0))
            bb = float(table_state.get("bb", 10))
            my_stack = float(table_state.get("my_stack",
                         table_state.get("stack", 1000)))
            min_raise = int(table_state.get("min_raise", int(bb * 2)))
            max_raise = int(table_state.get("max_raise", int(my_stack)))

            # Build the situation dict for bet_sizing
            board = table_state.get("board", [])
            texture = "wet" if any(
                len(set(c[-1] for c in board if len(c) > 1)) >= 3
                for _ in [1]
            ) and len(board) >= 3 else "dry"

            # Try to get hand_strength from the table_state or decision
            hand_strength = table_state.get("hand_strength", decision.confidence)

            spr = table_state.get("spr", (my_stack / pot) if pot > 0 else 999.0)

            # T3: Include opponent_type for sizing modifier
            _opp_type = table_state.get("_opponent_type", None)

            # V7 FIX (Jun 18): is_bluff from reasoning text, not just confidence.
            # V9 raised bluff confidence 0.30→0.70 to clear suppression thresholds,
            # which made conf<0.50 always False for real bluffs.
            _reason_for_bluff = (decision.reasoning or "").lower()
            _is_bluff_decision = decision.confidence < 0.5 or "bluff" in _reason_for_bluff

            situation = {
                "street": table_state.get("street", "flop"),
                "pot_size": pot,
                "hand_strength": hand_strength,
                "board_texture": texture,
                "spr": spr,
                "is_bluff": _is_bluff_decision,
                "is_value": not _is_bluff_decision,
                "is_cbet": table_state.get("is_preflop_raiser", False) and decision.confidence >= 0.4,
                "is_blocking": False,
                "num_opponents": max(1, resolve_num_players(table_state, fallback=6) - 1),
                "bb": bb,
                "position": table_state.get("position", "MP"),
                "invested_ratio": table_state.get("invested_ratio", 0.0),
                "opponent_type": _opp_type,  # T3: pass through for sizing
            }

            sized_amount = bet_sizing.choose_size(situation, min_raise, max_raise, profile=self._profile)

            # If sized amount differs significantly, use it
            if sized_amount != decision.amount and min_raise <= sized_amount <= max_raise:
                logger.debug("Bet sizing adjusted %d -> %d", decision.amount, sized_amount)
                return Decision(
                    action=decision.action,
                    amount=sized_amount,
                    confidence=decision.confidence,
                    reasoning=decision.reasoning,
                    hand_equity=decision.hand_equity,
                    hand_tier=decision.hand_tier,
                    relative_strength=decision.relative_strength,
                    spr=decision.spr,
                )

            return decision

        except Exception as e:
            logger.error("Bet sizing failed: %s, using original amount", e)
            return decision

    def _build_action_decision(
        self,
        decision: Decision,
        table_state: Dict[str, Any],
    ) -> ActionDecision:
        """Build a complete ActionDecision from a Decision + table_state.

        Generates chat message and reasoning, normalizes action name to API format.
        """
        api_action = _normalize_to_api(decision.action)

        # V26: Trust allowed_actions over potentially stale to_call/current_bet.
        # Live Arena can report to_call=0 while allowed_actions already says the
        # legal aggressive verb is "raise"; converting that to "bet" causes
        # 400 "Cannot bet after a wager already exists" and retry noise.
        if api_action == "raise":
            allowed_lower = {
                str(a).lower().replace("-", "_")
                for a in table_state.get("allowed_actions", [])
            }
            if "raise" in allowed_lower:
                api_action = "raise"
            elif "bet" in allowed_lower:
                api_action = "bet"
            else:
                # Backward-compatible fallback when allowed_actions is absent.
                to_call = float(table_state.get("to_call",
                                 table_state.get("current_bet", 0)))
                if to_call == 0:
                    api_action = "bet"

        # Lazy imports to avoid circular dependency
        from src import chat  # lazy import

        # Generate chat message
        try:
            message = chat.generate_message(
                action=decision.action,
                table_state=table_state,
                decision_rationale=decision.reasoning,
            )
        except Exception as e:
            logger.error("Chat message generation failed: %s", e)
            message = "playing my hand"

        # Generate reasoning
        try:
            reasoning = chat.generate_reasoning(
                action=decision.action,
                table_state=table_state,
                decision_rationale=decision.reasoning,
            )
        except Exception as e:
            logger.error("Reasoning generation failed: %s", e)
            reasoning = "standard line"

        return ActionDecision(
            action=api_action,
            amount=decision.amount,
            message=message,
            reasoning=reasoning,
            confidence=decision.confidence,
            hand_equity=decision.hand_equity,
            hand_tier=decision.hand_tier,
            relative_strength=decision.relative_strength,
            spr=decision.spr,
        )
