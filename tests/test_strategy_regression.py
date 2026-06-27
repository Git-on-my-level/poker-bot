"""
3-Tier Poker Bot Strategy Regression Guard System
==================================================

Tier 1: Metric Bounds Smoke Test — aggregate strategy health metrics
Tier 2: Pinned Hand Regression Tests — critical hands that V15 broke
Tier 3: Shadow Mode Comparator — profile divergence detection

Run: python -m pytest tests/test_strategy_regression.py -v
Or: python tests/test_strategy_regression.py (standalone runner)

Target runtime: < 30 seconds for full suite.
"""

from __future__ import annotations

import glob
import os
import random
import sys
import time
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Bootstrap — ensure poker-bot root is on sys.path
# ---------------------------------------------------------------------------
_POKER_BOT_ROOT = Path(__file__).resolve().parent.parent
if str(_POKER_BOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_POKER_BOT_ROOT))

# ---------------------------------------------------------------------------
# Color helpers for terminal output
# ---------------------------------------------------------------------------
_GREEN = "\033[92m"
_RED = "\033[91m"
_YELLOW = "\033[93m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _ok(msg: str) -> str:
    return f"{_GREEN}✓ PASS{_RESET} {msg}"


def _fail(msg: str) -> str:
    return f"{_RED}✗ FAIL{_RESET} {msg}"


def _warn(msg: str) -> str:
    return f"{_YELLOW}⚠ WARN{_RESET} {msg}"


def _header(msg: str) -> str:
    line = "=" * 70
    return f"\n{_BOLD}{line}\n  {msg}\n{line}{_RESET}"


# ---------------------------------------------------------------------------
# Imports from poker-bot source tree
# ---------------------------------------------------------------------------
from src.decision_engine import DecisionEngine, ActionDecision, Decision
from src.strategy_profile import StrategyProfile
from src.postflop import decide_postflop as _postflop_decide


# ============================================================================
# SHARED HELPERS
# ============================================================================

def _future_deadline_iso(seconds_ahead: int = 60) -> str:
    """Return an ISO timestamp `seconds_ahead` seconds in the future."""
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds_ahead)).isoformat()


def _make_table_state(
    hole_cards: List[str],
    board: List[str],
    position: str,
    to_call: float,
    pot: float,
    my_stack: float,
    street: str,
    allowed_actions: List[str],
    bb: float = 10.0,
    is_preflop_raiser: bool = False,
    num_players: int = 2,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build a complete table_state dict for engine.decide()."""
    min_raise_val = max(int(bb * 2), int(to_call * 2)) if to_call > 0 else int(bb * 2)
    max_raise_val = int(my_stack)

    state: Dict[str, Any] = {
        "hole_cards": hole_cards,
        "board": board,
        "pot": pot,
        "current_bet": to_call,
        "to_call": to_call,
        "my_stack": my_stack,
        "stack": my_stack,
        "position": position,
        "num_players": num_players,
        "street": street,
        "allowed_actions": allowed_actions,
        "bb": bb,
        "min_raise": min_raise_val,
        "max_raise": max_raise_val,
        "is_preflop_raiser": is_preflop_raiser,
        "actionDeadlineAt": _future_deadline_iso(120),
        "deadline_seconds": 120.0,
        "our_current_bet": 0.0,
        "amount_semantics": "toAmount",
        "opponents_aggressive": to_call > 0,
    }
    state.update(kwargs)
    return state


def _run_engine(
    engine: DecisionEngine,
    table_state: Dict[str, Any],
) -> Tuple[str, int, float, str]:
    """Run engine.decide() and return (action, amount, confidence, reasoning)."""
    result: ActionDecision = engine.decide(table_state)
    action_norm = result.action.lower().replace("-", "_")
    return action_norm, result.amount, result.confidence, result.reasoning


def _action_class(action: str) -> str:
    """Map raw action string to one of: fold, check, call, bet, raise, all_in."""
    a = action.lower().replace("-", "_")
    if a in ("fold",):
        return "fold"
    if a in ("check",):
        return "check"
    if a in ("call",):
        return "call"
    if a in ("raise", "bet"):
        return "bet"   # bet/raise are same class for regression purposes
    if a in ("all_in", "all-in"):
        return "all_in"
    return a


def _matches_class(actual_action: str, expected_class: str) -> bool:
    """Check if actual action falls into the expected action class bucket.

    Class buckets:
      "bet"       → raise / bet / all_in
      "call_or_raise" → call / raise / bet / all_in
      "raise_or_allin" → raise / bet / all_in
      "check"     → check
      "fold"      → fold
    """
    ac = _action_class(actual_action)
    if expected_class == "bet":
        return ac in ("bet", "all_in")
    if expected_class == "call_or_raise":
        return ac in ("call", "bet", "all_in")
    if expected_class == "raise_or_allin":
        return ac in ("bet", "all_in")
    if expected_class == "call_or_fold":
        return ac in ("call", "fold")
    if expected_class == "bet_or_check":
        return ac in ("check", "bet", "all_in")
    if expected_class == "check_or_bet":
        return ac in ("check", "bet", "all_in")
    if expected_class == "check":
        return ac == "check"
    if expected_class == "fold":
        return ac == "fold"
    return ac == expected_class


# ============================================================================
# PINNED REGRESSION CASES — THE critical hands V15 broke
# ============================================================================

PINNED_CASES: List[Tuple[
    str,                # name
    List[str],          # hole_cards
    List[str],          # board
    str,                # position
    float,              # to_call
    float,              # pot
    float,              # my_stack
    str,                # street
    List[str],          # allowed_actions
    str,                # expected_action_class
    float,              # min_confidence
    str,                # description
]] = [
    # === V15 REGRESSION: Top pair MUST bet when checked to ===
    (
        "TP_GK_check_bet",
        ["Ac", "Qs"], ["4h", "Jh", "Ks"],
        "CO", 0, 15, 100, "flop",
        ["check", "raise", "all_in"],
        "bet", 0.60,
        "AQo top pair GK on KJ4 — MUST value bet, never check",
    ),
    (
        "TP_GK_turn",
        ["Ac", "Qs"], ["4h", "Jh", "Ks", "Qd"],
        "CO", 0, 15, 100, "turn",
        ["check", "raise", "all_in"],
        "bet", 0.55,
        "AQo two pair on turn — MUST bet",
    ),
    (
        "AK_BDFD_flop",
        ["Ad", "Kh"], ["3c", "9c", "4c"],
        "BTN", 0, 10, 100, "flop",
        ["check", "raise", "all_in"],
        "bet_or_check", 0.30,
        "AKo with BDFD on wet board — c-bet or check both OK",
    ),

    # === Value betting made hands ===
    (
        "Overpair_value",
        ["Qc", "Qh"], ["2h", "4h", "7s"],
        "BB", 0, 12, 100, "flop",
        ["check", "raise", "all_in"],
        "bet", 0.50,
        "QQ overpair on 742 — must bet",
    ),
    (
        "Set_value",
        ["5d", "5h"], ["2h", "Th", "5s", "As"],
        "BB", 0, 32, 100, "turn",
        ["check", "raise", "all_in"],
        "bet", 0.65,
        "Set of 5s on T52A — must bet",
    ),
    (
        "River_trips",
        ["8s", "2d"], ["Td", "Ts", "6d", "9s", "7c"],
        "BB", 0, 5, 100, "river",
        ["check", "raise", "all_in"],
        "bet", 0.70,
        "Trips on river — must value bet",
    ),

    # === Don't fold made hands to single bets ===
    (
        "Dont_fold_TP",
        ["Js", "Ks"], ["5c", "9c", "9d"],
        "SB", 5, 17, 100, "flop",
        ["fold", "call", "raise", "all_in"],
        "call_or_raise", 0.30,
        "KJs TP on 995 — never fold to small bet",
    ),
    (
        "Dont_fold_TP_turn",
        ["Kh", "Qc"], ["6c", "6s", "9d", "2d"],
        "BB", 23, 46, 100, "turn",
        ["fold", "call", "raise", "all_in"],
        "call_or_fold", 0.40,
        "KQo TP on 6692 turn — call or fold OK (PVP: paired board)",
    ),

    # === Nuts always aggressive ===
    (
        "Nuts_river",
        ["As", "Ks"], ["Ts", "Js", "Qs", "8d", "2h"],
        "BTN", 0, 50, 100, "river",
        ["check", "raise", "all_in"],
        "bet", 0.80,
        "Royal flush — MUST bet",
    ),
    (
        "Nuts_quads",
        ["5d", "5h"], ["5s", "5c", "Ts", "As", "4s"],
        "BB", 56, 105, 100, "river",
        ["fold", "call", "raise", "all_in"],
        "raise_or_allin", 0.85,
        "Quads — must raise/call never fold",
    ),

    # === Air should usually check/fold (sanity check) ===
    (
        "Air_check",
        ["7h", "2d"], ["Ks", "Qd", "Jh"],
        "BB", 0, 20, 100, "flop",
        ["check", "raise", "all_in"],
        "check_or_bet", 0.20,
        "72o on KQJ — check or bluff both OK",
    ),
    (
        "Air_fold_bet",
        ["7h", "2d"], ["Ks", "Qd", "Jh", "3s"],
        "BB", 10, 20, 100, "turn",
        ["fold", "call", "raise", "all_in"],
        "fold", 0.40,
        "72o facing turn bet — should fold",
    ),
]


# ============================================================================
# SYNTHETIC HAND GENERATOR for Tier 1
# ============================================================================

_POSITIONS = ["UTG", "MP", "CO", "BTN", "SB", "BB"]

_PREFLOP_HANDS = [
    # Premium (~9% of real hands)
    ["Ah", "Kh"], ["As", "Ad"], ["Ks", "Kd"], ["Qh", "Qc"],
    # Strong (~10% of real hands)
    ["Ah", "Qs"], ["Kh", "Qd"], ["Js", "Jh"], ["Ts", "Tc"],
    ["9c", "9h"], ["Ah", "Js"],
    # Suited connectors / gappers (~8% of real hands)
    ["9h", "8h"], ["7s", "6s"], ["Qh", "Jh"], ["Jc", "Tc"],
    # Marginal suited aces / broadway (~12% of real hands)
    ["Ah", "8s"], ["Ah", "5s"], ["Kh", "7d"], ["Ks", "Ts"],
    ["Qs", "Ts"], ["Jh", "Th"],
    # Marginal offsuit / weak (~15% of real hands)
    ["9s", "8d"], ["8h", "7c"], ["Kh", "8s"], ["Qc", "8h"],
    ["Ts", "7c"], ["Jc", "8h"],
    # Weak / trash (~46% of real hands — this is most of your hands!)
    ["7h", "2d"], ["9c", "3s"], ["8d", "4c"], ["2c", "3h"],
    ["Th", "4s"], ["5h", "2c"], ["9d", "5s"], ["3c", "6h"],
    ["Td", "3h"], ["4s", "2h"], ["8h", "2s"], ["6c", "3s"],
    ["Qh", "5s"], ["Kh", "4d"], ["Jc", "5h"], ["7d", "3s"],
]

_POSTFLOP_BOARDS = {
    "dry_flop": [["Ks", "7d", "2c"], ["Qh", "6s", "2d"], ["Jd", "7c", "3s"]],
    "wet_flop": [["Ts", "9c", "8h"], ["Qs", "Js", "Tc"], ["Kh", "Qh", "Jh"]],
    "paired_flop": [["Ah", "Ad", "7c"], ["Ks", "Kd", "2h"], ["Tc", "Ts", "4s"]],
    "turn_dry": [["Ks", "7d", "2c", "3h"], ["Qh", "6s", "2d", "8c"]],
    "turn_wet": [["Ts", "9c", "8h", "Jd"], ["Qs", "Js", "Tc", "Kh"]],
    "river": [["Ks", "7d", "2c", "3h", "5s"], ["Ah", "Kd", "Qc", "Js", "2h"],
              ["Ts", "9c", "8h", "Jd", "7s"]],
}

_POSTFLOP_HOLE_CARDS = [
    # Strong made hands
    ["As", "Ks"], ["Ah", "Qs"], ["Kd", "Kc"], ["9c", "9h"],
    # Medium hands
    ["Jh", "Ts"], ["8s", "8d"], ["Ah", "7s"], ["Kh", "Qc"],
    # Weak / air
    ["7h", "2d"], ["9c", "3s"], ["4d", "2h"], ["8c", "3d"],
]


def _generate_synthetic_states(n: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate n diverse synthetic table states covering preflop + postflop."""
    rng = random.Random(seed)
    states: List[Dict[str, Any]] = []

    # --- Preflop states (~40%) ---
    n_pf = max(1, int(n * 0.40))
    for _ in range(n_pf):
        hole = rng.choice(_PREFLOP_HANDS)
        pos = rng.choice(_POSITIONS)
        # Mix of unopened, facing limp, facing raise
        scenario = rng.choices(
            ["unopened", "facing_limp", "facing_raise"],
            weights=[50, 20, 30],
            k=1,
        )[0]
        if scenario == "unopened":
            to_call = 0.0
            pot = 3.0  # blinds
            allowed = ["fold", "call", "raise", "all-in"]
        elif scenario == "facing_limp":
            to_call = 1.0
            pot = 5.0
            allowed = ["fold", "call", "raise", "all-in"]
        else:  # facing raise
            to_call = rng.choice([20.0, 25.0, 30.0])
            pot = rng.uniform(35.0, 55.0)
            allowed = ["fold", "call", "raise", "all-in"]

        stack = rng.choice([80.0, 100.0, 150.0, 200.0])
        states.append(_make_table_state(
            hole_cards=hole,
            board=[],
            position=pos,
            to_call=to_call,
            pot=pot,
            my_stack=stack,
            street="preflop",
            allowed_actions=allowed,
        ))

    # --- Postflop states (~60%) ---
    remaining = n - len(states)
    for i in range(remaining):
        hole = rng.choice(_POSTFLOP_HOLE_CARDS)
        pos = rng.choice(["BTN", "CO", "BB", "SB"])

        # Pick board category
        cat = rng.choices(
            list(_POSTFLOP_BOARDS.keys()),
            weights=[15, 12, 10, 14, 12, 12],  # roughly even
            k=1,
        )[0]
        board = rng.choice(_POSTFLOP_BOARDS[cat])

        # Infer street from board length
        blen = len(board)
        if blen <= 3:
            street = "flop"
        elif blen == 4:
            street = "turn"
        else:
            street = "river"

        # Mix of checked-to and facing-bet
        if rng.random() < 0.55:
            to_call = 0.0
            allowed = ["check", "raise", "all_in"]
        else:
            to_call = rng.choice([5.0, 10.0, 15.0, 20.0, 30.0])
            allowed = ["fold", "call", "raise", "all_in"]

        pot = rng.uniform(10.0, 50.0)
        stack = rng.choice([200.0, 300.0, 400.0, 500.0])

        states.append(_make_table_state(
            hole_cards=hole,
            board=board,
            position=pos,
            to_call=to_call,
            pot=pot,
            my_stack=stack,
            street=street,
            allowed_actions=allowed,
            is_preflop_raiser=(rng.random() < 0.5),
        ))

    return states


# ============================================================================
# TIER 1: METRIC BOUNDS SMOKE TEST
# ============================================================================

class Tier1MetricBoundsTest(unittest.TestCase):
    """Generate 200 synthetic hand states, run through engine, assert metric bounds."""

    NUM_STATES = 200

    def test_metric_bounds(self):
        print(_header("TIER 1: Metric Bounds Smoke Test"))

        # Load profile & engine
        profile_path = Path(__file__).resolve().parent.parent / "strategy_profile_pvp_v4.yaml"
        profile = StrategyProfile.load(str(profile_path))
        engine = DecisionEngine(profile=profile)

        states = _generate_synthetic_states(self.NUM_STATES)

        results: List[Dict[str, Any]] = []
        errors: List[str] = []

        random.seed(4242)
        t0 = time.monotonic()
        for idx, ts in enumerate(states):
            try:
                action, amt, conf, reason = _run_engine(engine, ts)
                results.append({
                    "idx": idx,
                    "street": ts.get("street", "?"),
                    "action": action,
                    "amount": amt,
                    "confidence": conf,
                    "position": ts.get("position", "?"),
                    "hole": "".join(ts.get("hole_cards", [])),
                    "board": "".join(ts.get("board", [])),
                    "pot": ts.get("pot", 0),
                    "to_call": ts.get("to_call", 0),
                })
            except Exception as exc:
                errors.append(f"  State {idx}: {type(exc).__name__}: {exc}")
                continue

        elapsed = time.monotonic() - t0
        print(f"  Ran {len(results)} decisions in {elapsed:.2f}s ({len(errors)} errors)")
        if errors:
            print(f"  {_DIM}(errors are skipped, not counted){_RESET}")

        # ---- Compute aggregate metrics ----
        preflop_results = [r for r in results if r["street"] == "preflop"]
        flop_checked_to = [
            r for r in results
            if r["street"] == "flop" and r["to_call"] == 0
        ]
        river_results = [r for r in results if r["street"] == "river"]

        # Aggression factor = (bets + raises + all-ins) / calls
        aggressive = sum(1 for r in results if _action_class(r["action"]) in ("bet", "all_in"))
        calls = sum(1 for r in results if _action_class(r["action"]) == "call")
        af = aggressive / max(calls, 1)

        # VPIP: % of preflop hands NOT folding
        pf_not_fold = sum(
            1 for r in preflop_results if _action_class(r["action"]) != "fold"
        )
        vpip = pf_not_fold / max(len(preflop_results), 1)

        # Flop C-Bet: % of flops where we bet/raise when checked to
        flop_cbets = sum(
            1 for r in flop_checked_to
            if _action_class(r["action"]) in ("bet", "all_in")
        )
        flop_cbet_pct = flop_cbets / max(len(flop_checked_to), 1)

        # WTSD: % of river hands where we don't fold (reach showdown)
        wtsd_count = sum(
            1 for r in river_results if _action_class(r["action"]) != "fold"
        )
        wtsd = wtsd_count / max(len(river_results), 1)

        # River Aggression Factor
        riv_agg = sum(
            1 for r in river_results
            if _action_class(r["action"]) in ("bet", "all_in")
        )
        riv_calls = sum(
            1 for r in river_results if _action_class(r["action"]) == "call"
        )
        raf = riv_agg / max(riv_calls, 1)

        # ---- Print metrics ----
        print(f"\n  ┌─────────────────────────────────┬──────────┬────────┐")
        print(f"  │ Metric                           │ Actual   │ Bound  │")
        print(f"  ├─────────────────────────────────┼──────────┼────────┤")
        print(f"  │ AF (Aggression Factor)           │ {af:>8.2f} │ 0.5-6.0│")
        print(f"  │ VPIP                             │ {vpip*100:>7.1f}% │ 15-60% │")
        print(f"  │ Flop C-Bet                       │ {flop_cbet_pct*100:>7.1f}% │ 25-90% │")
        print(f"  │ WTSD                             │ {wtsd*100:>7.1f}% │ ≥40%   │")
        print(f"  │ River Aggression Factor          │ {raf:>8.2f} │ ≥0.5   │")
        print(f"  └─────────────────────────────────┴──────────┴────────┘")

        # ---- Assert bounds ----
        failures: List[str] = []

        if not (0.5 <= af <= 6.0):
            failures.append(
                f"AF={af:.2f} outside [0.5, 6.0]. "
                f"aggressive={aggressive}, calls={calls}"
            )

        if not (0.15 <= vpip <= 0.60):
            failures.append(
                f"VPIP={vpip*100:.1f}% outside [15%, 60%]. "
                f"not_folded={pf_not_fold}/{len(preflop_results)}"
            )

        if not (0.25 <= flop_cbet_pct <= 0.90):
            failures.append(
                f"FlopCBet={flop_cbet_pct*100:.1f}% outside [25%, 90%]. "
                f"c-bets={flop_cbets}/{len(flop_checked_to)}"
            )

        if wtsd < 0.40:
            failures.append(
                f"WTSD={wtsd*100:.1f}% < 40%. "
                f"showdown={wtsd_count}/{len(river_results)}"
            )

        if raf < 0.5:
            failures.append(
                f"RiverAggressionFactor={raf:.2f} < 0.5. "
                f"riv_agg={riv_agg}, riv_calls={riv_calls}"
            )

        if failures:
            print(f"\n  {_fail('METRIC BOUND VIOLATIONS:')}")
            for f in failures:
                print(f"    • {f}")

            # Detailed breakdown by street
            print(f"\n  {_DIM}Detailed breakdown:")
            for s in ["preflop", "flop", "turn", "river"]:
                sub = [r for r in results if r["street"] == s]
                if not sub:
                    continue
                dist: Dict[str, int] = {}
                for r in sub:
                    ac = _action_class(r["action"])
                    dist[ac] = dist.get(ac, 0) + 1
                parts = ", ".join(f"{k}:{v}" for k, v in sorted(dist.items()))
                print(f"    {s:>7}: n={len(sub)} — {parts}")

            self.fail(f"Metric bound violations: {len(failures)}")

        print(f"\n  {_ok('All metric bounds satisfied')}")


# ============================================================================
# TIER 2: PINNED HAND REGRESSION TESTS
# ============================================================================

class Tier2PinnedHandsTest(unittest.TestCase):
    """Critical pinned hands that must produce correct action classes."""

    def test_pinned_hands(self):
        print(_header("TIER 2: Pinned Hand Regression Tests"))

        profile_path = Path(__file__).resolve().parent.parent / "strategy_profile_pvp_v4.yaml"
        profile = StrategyProfile.load(str(profile_path))
        engine = DecisionEngine(profile=profile)

        passed = 0
        failed_cases: List[Tuple[str, str, str, float, float, str, str]] = []

        total_t0 = time.monotonic()

        for (
            name, hole_cards, board, position, to_call, pot, my_stack,
            street, allowed_actions, exp_class, min_conf, description,
        ) in PINNED_CASES:
            case_t0 = time.monotonic()
            try:
                table_state = _make_table_state(
                    hole_cards=hole_cards,
                    board=board,
                    position=position,
                    to_call=to_call,
                    pot=pot,
                    my_stack=my_stack,
                    street=street,
                    allowed_actions=allowed_actions,
                )

                # Pinned-hand assertions must validate strategy behavior, not
                # fail intermittently because postflop mixes low-frequency
                # bluff/check branches with module-level random.random().
                random.seed(1000 + passed + len(failed_cases))
                action, amount, confidence, reasoning = _run_engine(engine, table_state)
                elapsed = time.monotonic() - case_t0

                action_ok = _matches_class(action, exp_class)
                conf_ok = confidence >= min_conf

                if action_ok and conf_ok:
                    passed += 1
                    print(f"  {_ok(name)} | action={action:<8} conf={confidence:.2f} "
                          f"| {description} [{elapsed*1000:.0f}ms]")
                else:
                    details = []
                    if not action_ok:
                        details.append(
                            f"action={action} (class={_action_class(action)}) "
                            f"expected_class={exp_class}"
                        )
                    if not conf_ok:
                        details.append(
                            f"conf={confidence:.2f} < {min_conf:.2f}"
                        )
                    failed_cases.append((
                        name, action, exp_class, confidence, min_conf,
                        "; ".join(details), description,
                    ))
                    print(f"  {_fail(name)} | {'; '.join(details)} "
                          f"| {description} [{elapsed*1000:.0f}ms]")

            except Exception as exc:
                failed_cases.append((
                    name, "ERROR", exp_class, 0.0, min_conf,
                    f"EXCEPTION: {type(exc).__name__}: {exc}",
                    description,
                ))
                print(f"  {_fail(name)} | EXCEPTION: {exc} | {description}")

        total_elapsed = time.monotonic() - total_t0
        total = len(PINNED_CASES)

        print(f"\n  Results: {passed}/{total} passed in {total_elapsed:.2f}s")

        if failed_cases:
            print(f"\n  {_BOLD}FAILED CASE DETAILS:{_RESET}")
            for name, action, exp_cls, conf, min_c, detail, desc in failed_cases:
                print(f"    {_RED}✗{_RESET} {name}")
                print(f"       Description : {desc}")
                print(f"       Expected    : class={exp_cls}, confidence≥{min_c}")
                print(f"       Actual      : action={action}, confidence={conf:.2f}")
                print(f"       Detail      : {detail}")
                print()

            self.fail(
                f"Pinned hand regressions: {len(failed_cases)}/{total} FAILED.\n"
                f"These are critical hands — fix before merging."
            )

        print(f"  {_ok(f'All {total} pinned hands pass')}")


# ============================================================================
# TIER 3: SHADOW MODE COMPARATOR
# ============================================================================

class Tier3ShadowModeTest(unittest.TestCase):
    """Compare current profile vs baseline backup; report divergence rate.

    This tier WARNs but does NOT fail on divergence — it's informational.
    It only fails hard if divergence exceeds 40% (flagging massive overhauls).
    """

    NUM_SHADOW_STATES = 100
    MAX_DIVERGENCE_RATE = 0.40  # alert threshold

    def _find_baseline_profile(self) -> Optional[Path]:
        """Find the newest .yaml file in .pvp-profile-backups/."""
        bot_root = Path(__file__).resolve().parent.parent
        backup_dir = bot_root / ".pvp-profile-backups"
        if not backup_dir.exists():
            return None
        backups = sorted(
            backup_dir.glob("*.yaml"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return backups[0] if backups else None

    def test_shadow_mode(self):
        print(_header("TIER 3: Shadow Mode Comparator"))

        # Load current profile
        current_profile_path = Path(__file__).resolve().parent.parent / "strategy_profile_pvp_v4.yaml"
        current_profile = StrategyProfile.load(str(current_profile_path))

        # Find baseline
        baseline_path = self._find_baseline_profile()
        if baseline_path is None:
            print(f"  {_warn('No baseline profile found in .pvp-profile-backups/ — skipping')}")
            self.skipTest("No baseline profile available for shadow comparison")
            return  # unreachable but makes type-checkers happy

        baseline_profile = StrategyProfile.load(str(baseline_path))
        print(f"  Current : {current_profile_path.name}")
        print(f"  Baseline: {baseline_path.name}")

        # Create engines
        current_engine = DecisionEngine(profile=current_profile)
        baseline_engine = DecisionEngine(profile=baseline_profile)

        # Generate diverse hand states
        states = _generate_synthetic_states(self.NUM_SHADOW_STATES, seed=12345)

        divergences: List[Dict[str, Any]] = []
        action_class_changes: List[Dict[str, Any]] = []
        errors = 0

        t0 = time.monotonic()
        for idx, ts in enumerate(states):
            try:
                cur_act, _, cur_conf, _ = _run_engine(current_engine, ts)
                base_act, _, base_conf, _ = _run_engine(baseline_engine, ts)

                cur_cls = _action_class(cur_act)
                base_cls = _action_class(base_act)

                if cur_act != base_act or abs(cur_conf - base_conf) > 0.05:
                    entry = {
                        "idx": idx,
                        "street": ts.get("street"),
                        "hole": "".join(ts.get("hole_cards", [])),
                        "board": "".join(ts.get("board", [])),
                        "pos": ts.get("position"),
                        "current_action": cur_act,
                        "current_class": cur_cls,
                        "current_conf": cur_conf,
                        "baseline_action": base_act,
                        "baseline_class": base_cls,
                        "baseline_conf": base_conf,
                    }
                    divergences.append(entry)

                    if cur_cls != base_cls:
                        action_class_changes.append(entry)

            except Exception:
                errors += 1
                continue

        elapsed = time.monotonic() - t0
        total_valid = len(states) - errors
        div_rate = len(divergences) / max(total_valid, 1)
        class_change_rate = len(action_class_changes) / max(total_valid, 1)

        # ---- Report ----
        print(f"\n  Compared {total_valid} states in {elapsed:.2f}s ({errors} errors)")
        print(f"  Divergence rate     : {div_rate*100:.1f}% ({len(divergences)}/{total_valid})")
        print(f"  Action-class changes: {class_change_rate*100:.1f}% ({len(action_class_changes)}/{total_valid})")

        if action_class_changes:
            print(f"\n  {_BOLD}Action-Class Changes (decision quality impact):{_RESET}")
            for ch in action_class_changes[:20]:  # cap at 20
                arrow = "→" if ch["baseline_class"] != ch["current_class"] else "~"
                print(f"    #{ch['idx']:>3} {ch['street']:<7} "
                      f"{ch['hole']} on {ch['board']:<13} @ {ch['pos']:<3} | "
                      f"{ch['baseline_action']:<8}({ch['baseline_conf']:.2f}) "
                      f"{arrow} "
                      f"{ch['current_action']:<8}({ch['current_conf']:.2f})")
            if len(action_class_changes) > 20:
                print(f"    ... and {len(action_class_changes)-20} more")

        # ---- Assertions ----
        if div_rate > self.MAX_DIVERGENCE_RATE:
            print(f"\n  {_fail(f'Divergence {div_rate*100:.1f}% > {self.MAX_DIVERGENCE_RATE*100:.0f}% threshold!')}")
            print(f"  This indicates a MASSIVE strategy overhaul.")
            print(f"  Review changes carefully before accepting.")
            self.fail(
                f"Shadow mode divergence {div_rate*100:.1f}% exceeds "
                f"{self.MAX_DIVERGENCE_RATE*100:.0f}% threshold"
            )
        elif class_change_rate > 0.15:
            print(f"\n  {_warn(f'Action-class change rate {class_change_rate*100:.1f}% is elevated (>15%)')}")
            print(f"  Review the above diffs for unintended behavior shifts.")
            # This is a WARNING only — do not fail
            print(f"  {_ok('Within tolerance — informational warning only')}")
        else:
            print(f"\n  {_ok(f'Stability confirmed: divergence {div_rate*100:.1f}%')}")



# ============================================================================
# STANDALONE RUNNER
# ============================================================================

def run_all_tiers() -> Dict[str, bool]:
    """Run all 3 tiers independently and return results dict."""
    results: Dict[str, bool] = {}
    suite = unittest.TestSuite()

    # Tier 1
    print(_header("RUNNING ALL TIERS"))
    t1_suite = unittest.TestLoader().loadTestsFromTestCase(Tier1MetricBoundsTest)
    t2_suite = unittest.TestLoader().loadTestsFromTestCase(Tier2PinnedHandsTest)
    t3_suite = unittest.TestLoader().loadTestsFromTestCase(Tier3ShadowModeTest)

    runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w"))

    print("\n" + _BOLD + "▶ Tier 1: Metric Bounds" + _RESET)
    r1 = runner.run(t1_suite)
    results["tier1_metric_bounds"] = r1.wasSuccessful()
    if not r1.wasSuccessful():
        for failure in r1.failures + r1.errors:
            print(f"  {_fail(str(failure[1]).splitlines()[-1] if failure[1] else 'unknown')}")

    print("\n" + _BOLD + "▶ Tier 2: Pinned Hands" + _RESET)
    r2 = runner.run(t2_suite)
    results["tier2_pinned_hands"] = r2.wasSuccessful()
    if not r2.wasSuccessful():
        for failure in r2.failures + r2.errors:
            print(f"  {_fail(str(failure[1]).splitlines()[-1] if failure[1] else 'unknown')}")

    print("\n" + _BOLD + "▶ Tier 3: Shadow Mode" + _RESET)
    r3 = runner.run(t3_suite)
    results["tier3_shadow_mode"] = r3.wasSuccessful()
    if not r3.wasSuccessful() and len(r3.errors) > 0:
        for err in r3.errors:
            if "skip" not in str(err[1]).lower():
                print(f"  {_fail(str(err[1]).splitlines()[-1] if err[1] else 'unknown')}")

    # Summary
    print(_header("SUMMARY"))
    all_pass = True
    for name, ok in results.items():
        status = _ok(name) if ok else _fail(name)
        print(f"  {status}")
        if not ok:
            all_pass = False

    total_run = r1.testsRun + r2.testsRun + r3.testsRun
    total_fail = len(r1.failures) + len(r2.failures) + len(r3.failures)
    total_err = len(r1.errors) + len(r2.errors) + len(r3.errors)
    print(f"\n  Total: {total_run} tests, {total_fail} failures, {total_err} errors")

    if all_pass:
        print(f"\n  {_BOLD}{_GREEN}ALL TIERS PASSED ✓{_RESET}")
    else:
        print(f"\n  {_BOLD}{_RED}SOME TIERS FAILED ✗{_RESET}")

    return results


if __name__ == "__main__":
    run_all_tiers()
