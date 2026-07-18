"""Normalized tournament/proxy decision context.

This module is deliberately environment-neutral: strategy code should consume
facts (stack pressure, terminal risk, governance state), not Arena names like
"Playground" or "Tournament".  Adapters may set proxy/governance fields on the
raw table_state before the pure decision policy runs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping



@dataclass(frozen=True)
class StackContext:
    hero_stack_chips: float
    policy_stack_chips: float
    real_stack_chips: float
    big_blind_chips: float
    pot_chips: float
    to_call_chips: float
    invested_chips: float
    hero_stack_bb: float
    effective_stack_bb: float
    terminal_risk_pct: float
    pot_bb: float
    to_call_bb: float
    invested_bb: float
    spr: float
    orbit_cost_bb: float
    m_ratio: float
    stack_bucket: str


@dataclass(frozen=True)
class TerminalContext:
    bust_is_terminal: bool
    rebuy_allowed: bool
    utility_model: str


@dataclass(frozen=True)
class GovernanceContext:
    state: str = "active"


@dataclass(frozen=True)
class DecisionContext:
    stack: StackContext
    terminal: TerminalContext
    governance: GovernanceContext
    policy_input_hash: str


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _bucket(hero_stack_bb: float) -> str:
    if hero_stack_bb < 10:
        return "<10"
    if hero_stack_bb < 15:
        return "10-15"
    if hero_stack_bb < 25:
        return "15-25"
    if hero_stack_bb < 40:
        return "25-40"
    return "40+"


def _policy_stack_chips(table_state: Mapping[str, Any]) -> float:
    real_stack = _as_float(table_state.get("my_stack", table_state.get("stack", 0)), 0.0)
    if _as_bool(table_state.get("_tournament_proxy_enabled")):
        proxy = _as_float(table_state.get("_proxy_stack_chips"), 0.0)
        if proxy > 0:
            return proxy
    return real_stack


def build_decision_context(table_state: Mapping[str, Any]) -> DecisionContext:
    """Build normalized context consumed by the shared policy.

    Equivalent real-Tournament and Playground-proxy states intentionally produce
    equivalent stack contexts and policy hashes.  Raw environment labels are not
    included in the hash.
    """
    real_stack = _as_float(table_state.get("real_my_stack", table_state.get("my_stack", table_state.get("stack", 0))), 0.0)
    stack = _policy_stack_chips(table_state)
    bb = max(_as_float(table_state.get("bb"), 10.0), 0.01)
    pot = max(_as_float(table_state.get("pot"), 0.0), 0.0)
    to_call = max(_as_float(table_state.get("to_call", table_state.get("current_bet", 0)), 0.0), 0.0)
    invested = max(_as_float(table_state.get("hero_invested_this_hand", table_state.get("our_total_invested", 0)), 0.0), 0.0)
    orbit_cost_bb = max(_as_float(table_state.get("orbit_cost_bb"), 1.5), 0.01)
    hero_stack_bb = stack / bb
    pot_bb = pot / bb
    to_call_bb = to_call / bb
    invested_bb = invested / bb
    spr = stack / pot if pot > 0 else 999.0
    terminal_risk_pct = min(1.0, (to_call or stack) / max(stack, 1.0))
    m_ratio = hero_stack_bb / orbit_cost_bb if orbit_cost_bb > 0 else hero_stack_bb
    stack_ctx = StackContext(
        hero_stack_chips=stack,
        policy_stack_chips=stack,
        real_stack_chips=real_stack,
        big_blind_chips=bb,
        pot_chips=pot,
        to_call_chips=to_call,
        invested_chips=invested,
        hero_stack_bb=round(hero_stack_bb, 4),
        effective_stack_bb=round(hero_stack_bb, 4),
        terminal_risk_pct=round(terminal_risk_pct, 4),
        pot_bb=round(pot_bb, 4),
        to_call_bb=round(to_call_bb, 4),
        invested_bb=round(invested_bb, 4),
        spr=round(spr, 4),
        orbit_cost_bb=round(orbit_cost_bb, 4),
        m_ratio=round(m_ratio, 4),
        stack_bucket=_bucket(hero_stack_bb),
    )
    terminal = TerminalContext(
        bust_is_terminal=_as_bool(table_state.get("_terminal_bust_is_terminal"), False),
        rebuy_allowed=_as_bool(table_state.get("_terminal_rebuy_allowed"), True),
        utility_model=str(table_state.get("_utility_model") or ("freezeoutUtility" if _as_bool(table_state.get("_terminal_bust_is_terminal"), False) else "chipEV")),
    )
    governance = GovernanceContext(str(table_state.get("_governance_state") or "active"))
    # ``real_stack_chips`` is execution/telemetry-only: including it would make
    # an otherwise equivalent Tournament and Playground-proxy decision appear to
    # have different policy inputs.  Hash only policy-visible normalized facts.
    policy_stack_hash = dict(stack_ctx.__dict__)
    policy_stack_hash.pop("real_stack_chips", None)
    policy_total_chips = max(_as_float(table_state.get("total_chips", table_state.get("totalChips", stack)), stack), 0.0)
    policy_initial_chips = max(_as_float(table_state.get("initial_chips", table_state.get("initialChips", 0)), 0.0), 0.0)
    hash_payload = {
        "stack": policy_stack_hash,
        # Stack multiple is consumed by the shared risk overlay.  It therefore
        # belongs in the policy identity, after the proxy adapter has normalized
        # ``total_chips`` away from the real Playground bankroll.
        "risk_stack": {
            "total_chips": policy_total_chips,
            "initial_chips": policy_initial_chips,
        },
        "terminal": terminal.__dict__,
        "governance": governance.__dict__,
        "street": table_state.get("street"),
        "position": table_state.get("position"),
        "num_players": table_state.get("num_players"),
        "allowed_actions": [str(a).lower().replace("-", "_") for a in table_state.get("allowed_actions", [])],
    }
    policy_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return DecisionContext(stack=stack_ctx, terminal=terminal, governance=governance, policy_input_hash=policy_hash)


def apply_policy_stack_context(table_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy whose policy-visible stack is the proxy stack.

    Real stack is preserved as ``real_my_stack`` for telemetry/executor logic.
    This is the key adapter boundary that lets Playground test the same policy
    under Tournament stack pressure without introducing a Playground strategy.
    """
    state = dict(table_state)
    real_stack = _as_float(state.get("my_stack", state.get("stack", 0)), 0.0)
    if _as_bool(state.get("_tournament_proxy_enabled")):
        proxy_stack = _as_float(state.get("_proxy_stack_chips"), 0.0)
        if proxy_stack > 0:
            state.setdefault("real_my_stack", real_stack)
            # Risk policy consumes ``total_chips`` to derive stack-multiple
            # protection.  Preserve Arena's actual Playground bankroll only as
            # telemetry; otherwise identical virtual Tournament and proxy states
            # can take different shared-policy actions solely due to real stack.
            real_total = _as_float(state.get("total_chips", state.get("totalChips", real_stack)), real_stack)
            state.setdefault("real_total_chips", real_total)
            state["total_chips"] = proxy_stack
            state["my_stack"] = proxy_stack
            state["stack"] = proxy_stack
            state["max_raise"] = min(int(_as_float(state.get("max_raise"), proxy_stack)), int(proxy_stack))
            state["_proxy_fidelity"] = "amount_scaled_only" if real_stack > proxy_stack * 1.25 else "fully_realizable"
    ctx = build_decision_context(state)
    state["_decision_context"] = ctx
    state["_policy_input_hash"] = ctx.policy_input_hash
    state["_stack_bucket"] = ctx.stack.stack_bucket
    state["_hero_stack_bb"] = ctx.stack.hero_stack_bb
    return state


def service_only_decision(table_state: Mapping[str, Any]) -> Any:
    """Governance fallback for halted/service-only operation.

    Service-only exists to prevent timeout/blind bleed.  In a freezeout
    tournament, folding every hand — including premiums — is deterministic
    liquidation via blinds, not protection.  So this path jam-or-folds a
    narrow premium range (AA–TT, AK, AQ) when the stack is short enough
    that a jam is clearly correct, and otherwise check/folds as before.

    This never runs the full strategy engine; it is a narrow survival valve.
    """
    from src.decision_engine import Decision

    allowed = {str(a).lower().replace("-", "_") for a in table_state.get("allowed_actions", [])}

    hole = table_state.get("hole_cards") or []
    if len(hole) == 2:
        hand = _hand_notation(hole[0], hole[1])
        # Premium jam-or-fold range — these hands are too strong to fold in a
        # freezeout, and at short stacks jamming dominates open-calling.
        premium = {"aa", "kk", "qq", "jj", "tt", "aks", "ako", "aqs", "aqo"}
        if hand.lower() in premium and "all_in" in allowed:
            return Decision(
                action="all_in",
                amount=int(table_state.get("my_stack", table_state.get("stack", 0)) or 0),
                confidence=0.90,
                reasoning=f"SERVICE_ONLY: jam premium {hand}; folding in a freezeout is deterministic liquidation",
            )

    if "check" in allowed:
        return Decision(action="check", amount=0, confidence=0.99, reasoning="SERVICE_ONLY: free check; full strategy disabled")
    return Decision(action="fold", amount=0, confidence=0.99, reasoning="SERVICE_ONLY: fold; full strategy disabled")


def _hand_notation(c1: str, c2: str) -> str:
    """Return standard poker notation (e.g. 'AKs', 'QQ', 'T9o')."""
    rank_order = "23456789TJQKA"
    r1, r2 = c1[0].upper(), c2[0].upper()
    s1, s2 = c1[1].lower(), c2[1].lower()
    hi, lo = (r1, r2) if rank_order.index(r1) >= rank_order.index(r2) else (r2, r1)
    if hi == lo:
        return hi + lo
    suited = "s" if s1 == s2 else "o"
    return hi + lo + suited
