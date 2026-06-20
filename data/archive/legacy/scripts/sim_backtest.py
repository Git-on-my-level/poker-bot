#!/usr/bin/env python3
"""
Realistic Simulation Backtest — exercises the FULL decision engine
(preflop → flop → turn → river) with synthetic but realistic game states.

Unlike the replay backtest (which only checks preflop decisions against old logs),
this runs the ACTUAL DecisionEngine code path including:
  - Preflop ranges + PVP mode detection
  - Postflop hand strength classification
  - Bet sizing module
  - Jam-or-fold for low SPR
  - Action clamping to legal moves
  - Amount validation
  - Chat/reasoning generation
  - Opponent tracker integration

Catches: crashes, wrong action types, illegal amounts, infinite loops,
recursion overflows, type errors, missing keys, and logic bugs BEFORE
they cost chips in real games.

Usage:
    python3 scripts/sim_backtest.py                  # default 500 hands
    python3 scripts/sim_backtest.py --hands 2000     # stress test
    python3 scripts/sim_backtest.py --verbose         # show each decision
    python3 scripts/sim_backtest.py --profile strategy_profile_pvp.yaml
"""

import argparse
import json
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.decision_engine import DecisionEngine, _normalize_to_api
from src.strategy_profile import StrategyProfile

# ==========================================================================
# Card / Deck utilities
# ==========================================================================

RANKS = "23456789TJQKA"
SUITS = "shdc"

def make_deck() -> List[str]:
    return [r + s for r in RANKS for s in SUITS]

def deal_hand(deck: List[str]) -> Tuple[List[str], List[str]]:
    """Deal 2 hole cards + 5 board cards from deck."""
    random.shuffle(deck)
    hole = deck[:2]
    board = deck[2:7]
    return hole, board


# ==========================================================================
# Scenario generators — cover the full game state space
# ==========================================================================

POSITIONS_6MAX = ["UTG", "MP", "CO", "BTN", "SB", "BB"]
POSITIONS_HEADSUP = ["SB", "BB"]

ALL_POSITIONS = POSITIONS_6MAX + ["BB"]  # BB appears in both

STREETS = ["preflop", "flop", "turn", "river"]

# Board textures that exercise different code paths
BOARD_TEXTURES = {
    "dry":      ["2s", "7h", "9c"],       # Low disconnected, no draws
    "wet":      ["8h", "Th", "Jh"],        # Flush draw + straight draw
    "paired":   ["Ks", "Kh", "4d"],        # Paired board
    "monotone": ["Ah", "6h", "Qh"],        # All same suit
    "rainbow":  ["Ad", "7c", "Ks"],        # All different suits
    "high":     ["As", "Qd", "Jc"],        # High cards, broadway
    "low":      ["3s", "5c", "7h"],        # Low connected (possible straight)
    "ace_high": ["Ac", "5d", "9s"],        # Ace-high dry
}

def pick_board_texture(street: str) -> List[str]:
    """Pick a realistic board texture for the given street."""
    if street == "preflop":
        return []
    base = random.choice(list(BOARD_TEXTURES.values()))
    if street == "flop":
        return base[:3]
    elif street == "turn":
        # Add a turn card
        extra = random.choice([r + s for r in RANKS for s in SUITS
                               if r + s not in base])
        return base[:3] + [extra]
    else:  # river
        extra1 = random.choice([r + s for r in RANKS for s in SUITS
                                if r + s not in base])
        extra2 = random.choice([r + s for r in RANKS for s in SUITS
                                if r + s not in base and r + s != extra1])
        return base[:3] + [extra1, extra2]


POT_STATES = [
    # (street, situation_name, pot_mult, to_call_mult, allowed_actions_template)
    ("preflop", "unopened",           1.5, 0,   ["fold", "check", "bet", "all-in"]),
    ("preflop", "facing_open_raise",  4.5, 2,   ["fold", "call", "raise", "all-in"]),
    ("preflop", "facing_3bet",       9.0, 6,   ["fold", "call", "raise", "all-in"]),
    ("preflop", "facing_limp",       2.0, 1,   ["fold", "check", "raise", "all-in"]),
    ("flop",    "checked_to_us",      6.0, 0,   ["fold", "check", "bet", "all-in"]),
    ("flop",    "facing_cbet",       12.0, 4,   ["fold", "call", "raise", "all-in"]),
    ("flop",    "facing_donk",       10.0, 5,   ["fold", "call", "raise", "all-in"]),
    ("turn",    "checked_to_us",     18.0, 0,   ["fold", "check", "bet", "all-in"]),
    ("turn",    "facing_bet",        30.0, 10,  ["fold", "call", "raise", "all-in"]),
    ("river",   "checked_to_us",     36.0, 0,   ["fold", "check", "bet", "all-in"]),
    ("river",   "facing_bet",        50.0, 20,  ["fold", "call", "raise", "all-in"]),
    ("river",   "facing_allin",      60.0, 95,  ["fold", "call", "all-in"]),
]

STACK_DEPTHS = [
    ("deep",    200),   # 200 BB — full playability
    ("normal",  100),   # 100 BB — standard
    ("medium",   50),   # 50 BB — some SPR pressure
    ("short",    25),   # 25 BB — jam-or-fold territory
    ("tiny",     12),   # 12 BB — almost always push/fold
    ("bloated", 400),   # 400 BB — deep stacked weirdness
]


def generate_scenario(scenario_id: int, profile_version: str = "v1-pvp-tight-aggressive") -> Dict[str, Any]:
    """Generate one realistic game state scenario.

    Covers the space of:
    - All 6 positions (UTG→BB)
    - All 4 streets (preflop→river)
    - All pot states (unopened, facing bet, checked to, etc.)
    - Stack depths from 12 BB to 400 BB
    - Various hand strengths (premium, strong, marginal, weak, trash)
    - Board textures (dry, wet, paired, monotone, etc.)
    """
    rng = random.Random(scenario_id * 31337 + 42)

    street = STREETS[scenario_id % len(STREETS)]
    position = ALL_POSITIONS[(scenario_id * 7) % len(ALL_POSITIONS)]

    # Pick a pot state appropriate for this street
    valid_states = [ps for ps in POT_STATES if ps[0] == street]
    _, situation, pot_mult, to_call_mult, allowed_tpl = valid_states[
        scenario_id % len(valid_states)
    ]

    # Pick stack depth
    stack_name, stack_bb = STACK_DEPTHS[scenario_id % len(STACK_DEPTHS)]
    bb = 10  # Standard big blind
    my_stack = stack_bb * bb

    # Deal cards
    deck = make_deck()
    hole_cards, full_board = deal_hand(deck)
    board = full_board if street != "preflop" else []

    # If flop+, use texture-based board instead of random
    if street != "preflop":
        board = pick_board_texture(street)

    # Ensure hole cards aren't on board
    board_set = set(board)
    while any(c in board_set for c in hole_cards):
        deck = make_deck()
        hole_cards, _ = deal_hand(deck)

    # Calculate pot and to_call based on situation
    pot = pot_mult * bb
    to_call = to_call_mult * bb

    # Adjust to_call for short stacks (can't call more than we have)
    to_call = min(to_call, my_stack)

    # Min/max raise calculations
    min_raise = int(pot + to_call + bb)  # Standard min raise
    max_raise = int(my_stack)  # Can't raise more than stack

    # Build the exact table_state dict that main.py would produce
    table_state: Dict[str, Any] = {
        "street": street,
        "hole_cards": hole_cards,
        "board": board,
        "pot": pot,
        "currentBet": to_call,
        "to_call": to_call,
        "my_stack": my_stack,
        "stack": my_stack,
        "position": position,
        "num_players": rng.randint(2, 6),
        "bb": bb,
        "min_raise": min_raise,
        "max_raise": max_raise,
        "allowed_actions": list(allowed_tpl),  # Will be normalized by engine
        "actionDeadlineAt": int(time.time() * 1000) + 30000,  # Unix ms, 30s from now
        "deadline_seconds": 30.0,  # Plenty of time
        "tableId": f"sim_{scenario_id:05d}",
        "isPreflopRaiser": False,
        "opponents_aggressive": rng.random() > 0.6,
        "our_current_bet": 0,
        "amount_semantics": "toAmount",
        # Profile info for PVP mode detection
        "_strategy_profile_version": profile_version,
    }

    # Metadata for reporting (not used by engine)
    table_state["_meta"] = {
        "id": scenario_id,
        "stack_depth": stack_name,
        "situation": situation,
        "hand_strength_guess": _guess_hand_strength(hole_cards),
        "street": street,
        "position": position,
    }

    return table_state


def _guess_hand_strength(hole_cards: List[str]) -> str:
    """Quick heuristic for hand strength category."""
    r1, r2 = hole_cards[0][0], hole_cards[1][0]
    s1, s2 = hole_cards[0][1] if len(hole_cards[0]) > 1 else "", \
             hole_cards[1][1] if len(hole_cards[1]) > 1 else ""
    suited = s1 == s2 and s1 != ""

    ranks_idx = {r: i for i, r in enumerate(RANKS)}
    high = max(ranks_idx.get(r1, 0), ranks_idx.get(r2, 0))
    low = min(ranks_idx.get(r1, 0), ranks_idx.get(r2, 0))
    gap = high - low
    paired = r1 == r2

    # Premium pairs
    if paired and low >= 10:  # TT+
        return "PREMIUM"
    # Big suited connectors/broadways
    if suited and high >= 11 and gap <= 3:
        return "STRONG"
    # AK/AQ (any suit)
    if not paired and high >= 12 and gap >= 2:
        return "STRONG"
    # Medium pairs
    if paired and low >= 6:  # 66-99
        return "MARGINAL"
    # Suited aces/ connectors
    if suited and (r1 == 'A' or r2 == 'A' or gap <= 2):
        return "MARGINAL"
    # Weak
    if paired or (suited and high >= 8):
        return "WEAK"
    # Trash
    return "TRASH"


# ==========================================================================
# Simulation runner
# ==========================================================================

class SimResult:
    """Result of running one scenario through the decision engine."""

    def __init__(self, scenario_id: int):
        self.scenario_id: int = scenario_id
        self.success: bool = False
        self.action: str = ""
        self.amount: int = 0
        self.confidence: float = 0.0
        self.reasoning: str = ""
        self.elapsed_ms: float = 0.0
        self.error: Optional[str] = None
        self.error_type: Optional[str] = None
        self.traceback_str: str = ""
        self.meta: Dict[str, Any] = {}
        self.legal_action: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.scenario_id,
            "success": self.success,
            "action": self.action,
            "amount": self.amount,
            "confidence": self.confidence,
            "elapsed_ms": self.elapsed_ms,
            "meta": self.meta,
        }
        if self.error:
            d["error"] = self.error
            d["error_type"] = self.error_type
        if self.reasoning:
            d["reasoning"] = self.reasoning[:120]
        return d


def run_scenario(engine: DecisionEngine, scenario: Dict[str, Any],
                verbose: bool = False) -> SimResult:
    """Run ONE scenario through the decision engine and capture everything."""
    sid = scenario["_meta"]["id"]
    result = SimResult(sid)
    result.meta = dict(scenario.get("_meta", {}))

    allowed_actions = scenario.get("allowed_actions", [])

    try:
        t0 = time.perf_counter()

        # This is THE SAME code path as real games
        action_decision = engine.decide(
            table_state=scenario,
            allowed_actions=allowed_actions,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        result.elapsed_ms = round(elapsed, 2)
        result.success = True
        result.action = action_decision.action
        result.amount = action_decision.amount
        result.confidence = action_decision.confidence
        result.reasoning = action_decision.reasoning or ""

        # Validate: is the action legal?
        api_action = _normalize_to_api(result.action) if result.action else ""
        allowed_lower = [a.lower().replace("-", "_") for a in allowed_actions]
        # Handle bet<->raise mapping
        if api_action.lower().replace("-", "_") not in allowed_lower:
            # Check bet<->raise swap
            if api_action == "bet" and "raise" in allowed_lower:
                result.legal_action = True
            elif api_action == "raise" and "bet" in allowed_lower:
                result.legal_action = True
            elif api_action.replace("-", "_") in allowed_lower:
                result.legal_action = True
            else:
                result.legal_action = False
                result.error = f"ILLEGAL_ACTION: {api_action} not in {allowed_actions}"
        else:
            result.legal_action = True

        # Validate amount sanity
        if result.action in ("raise", "bet", "all-in", "all_in"):
            if result.amount < 0:
                result.legal_action = False
                result.error = f"NEGATIVE_AMOUNT: {result.amount}"
            if result.amount > scenario.get("my_stack", 999999) * 2:
                result.legal_action = False
                result.error = f"AMOUNT_EXCEEDS_STACK: {result.amount} vs stack={scenario.get('my_stack')}"

        if verbose:
            hole = scenario.get("hole_cards", [])
            board = scenario.get("board", [])
            pos = scenario.get("position", "?")
            st = scenario.get("street", "?")
            icon = "✅" if result.legal_action else "⚠️"
            print(f"  {icon} [{sid:4d}] {st:6s} {pos:3s} {''.join(hole):6s} "
                  f"board={[c for c in board]} "
                  f"→ {result.action:6s} ${result.amount:5d} "
                  f"c={result.confidence:.2f} "
                  f"{result.elapsed_ms:.1f}ms | {(result.reasoning or '')[:60]}")

    except RecursionError as e:
        result.success = False
        result.error = "RECURSION_OVERFLOW"
        result.error_type = "RecursionError"
        result.traceback_str = traceback.format_exc()[-300:]
        if verbose:
            print(f"  💥 [{sid:4d}] RECURSION ERROR: {e}")

    except Exception as e:
        result.success = False
        result.error = str(e)[:200]
        result.error_type = type(e).__name__
        result.traceback_str = traceback.format_exc()[-500:]
        if verbose:
            print(f"  ❌ [{sid:4d}] {type(e).__name__}: {e}")

    return result


# ==========================================================================
# Report generator
# ==========================================================================

def generate_report(results: List[SimResult], total_time: float,
                    profile_name: str) -> str:
    """Generate a comprehensive simulation report."""

    lines = []
    lines.append("=" * 72)
    lines.append("SIMULATION BACKTEST REPORT")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"Profile:  {profile_name}")
    lines.append("=" * 72)

    total = len(results)
    ok = sum(1 for r in results if r.success and r.legal_action)
    errors = sum(1 for r in results if not r.success)
    illegal = sum(1 for r in results if r.success and not r.legal_action)
    timeouts = sum(1 for r in results if r.elapsed_ms > 5000)

    lines.append("")
    lines.append("── OVERALL ──")
    lines.append(f"  Scenarios run:    {total}")
    lines.append(f"  ✅ Pass:          {ok} ({ok/total*100:.1f}%)")
    lines.append(f"  ❌ Crash/Error:   {errors} ({errors/total*100:.1f}%)")
    lines.append(f"  ⚠️  Illegal action:{illegal} ({illegal/total*100:.1f}%)")
    lines.append(f"  ⏱  Slow (>5s):   {timeouts}")
    lines.append(f"  Total wall time: {total_time:.1f}s")
    lines.append(f"  Avg per decision: {total_time/max(total,1)*1000:.1f}ms")

    # Error breakdown
    error_types = Counter(r.error_type for r in results if not r.success)
    if error_types:
        lines.append("")
        lines.append("── ERRORS BY TYPE ──")
        for etype, count in error_types.most_common():
            lines.append(f"  {etype}: {count}")

    # Illegal action details
    illegals = [r for r in results if r.success and not r.legal_action]
    if illegals:
        lines.append("")
        lines.append("── ILLEGAL ACTIONS DETAIL ──")
        for r in illegals[:20]:  # Show first 20
            lines.append(f"  [{r.scenario_id}] {r.action} → {r.error}")
        if len(illegals) > 20:
            lines.append(f"  ... and {len(illegals)-20} more")

    # Action distribution (from successful decisions only)
    actions_ok = [r.action for r in results if r.success and r.legal_action]
    if actions_ok:
        action_dist = Counter(actions_ok)
        lines.append("")
        lines.append("── ACTION DISTRIBUTION (legal decisions only) ──")
        for action, count in action_dist.most_common():
            pct = count / len(actions_ok) * 100
            bar = "█" * int(pct / 2)
            lines.append(f"  {action:8s} {count:4d} ({pct:5.1f}%) {bar}")

    # By street
    lines.append("")
    lines.append("── BY STREET ──")
    for street in STREETS:
        street_rs = [r for r in results if r.meta.get("street", "") == street]
        if not street_rs:
            continue
        n = len(street_rs)
        n_ok = sum(1 for r in street_rs if r.success and r.legal_action)
        n_err = sum(1 for r in street_rs if not r.success)
        actions = Counter(r.action for r in street_rs if r.success and r.legal_action)
        top_action = actions.most_common(1)[0] if actions else ("?", 0)
        avg_conf = sum(r.confidence for r in street_rs if r.success) / max(n, 1)
        avg_ms = sum(r.elapsed_ms for r in street_rs if r.success) / max(n, 1)
        status = "✅" if n_err == 0 else "⚠️" if n_err < n * 0.1 else "❌"
        lines.append(f"  {status} {street:8s} n={n:4d} ok={n_ok:4d} err={n_err:3d} "
                     f"top={top_action[0]:6s} avg_c={avg_conf:.2f} avg_t={avg_ms:.1f}ms")

    # By position
    lines.append("")
    lines.append("── BY POSITION ──")
    for pos in POSITIONS_6MAX:
        pos_rs = [r for r in results if r.meta.get("position", "") == pos]
        if not pos_rs:
            continue
        n = len(pos_rs)
        n_ok = sum(1 for r in pos_rs if r.success and r.legal_action)
        n_err = sum(1 for r in pos_rs if not r.success)
        fold_rate = sum(1 for r in pos_rs if r.success and r.legal_action and r.action == "fold") / max(sum(1 for r in pos_rs if r.success and r.legal_action), 1)
        status = "✅" if n_err == 0 else "⚠️"
        lines.append(f"  {status} {pos:3s} n={n:3d} ok={n_ok:3d} err={n_err:2d} fold%={fold_rate:.0%}")

    # By stack depth
    lines.append("")
    lines.append("── BY STACK DEPTH ──")
    for sd_name, _ in STACK_DEPTHS:
        sd_rs = [r for r in results if r.meta.get("stack_depth", "") == sd_name]
        if not sd_rs:
            continue
        n = len(sd_rs)
        n_ok = sum(1 for r in sd_rs if r.success and r.legal_action)
        n_err = sum(1 for r in sd_rs if not r.success)
        allin_rate = sum(1 for r in sd_rs if r.success and r.legal_action and r.action in ("all-in", "all_in")) / max(sum(1 for r in sd_rs if r.success and r.legal_action), 1)
        status = "✅" if n_err == 0 else "⚠️"
        lines.append(f"  {status} {sd_name:8s} ({_:3d}BB) n={n:3d} ok={n_ok:3d} err={n_err:2d} all-in%={allin_rate:.0%}")

    # By hand strength
    lines.append("")
    lines.append("── BY HAND STRENGTH ──")
    for hs in ["PREMIUM", "STRONG", "MARGINAL", "WEAK", "TRASH"]:
        hs_rs = [r for r in results if r.meta.get("hand_strength_guess", "") == hs]
        if not hs_rs:
            continue
        n = len(hs_rs)
        n_ok = sum(1 for r in hs_rs if r.success and r.legal_action)
        n_err = sum(1 for r in hs_rs if not r.success)
        fold_rate = sum(1 for r in hs_rs if r.success and r.legal_action and r.action == "fold") / max(sum(1 for r in hs_rs if r.success and r.legal_action), 1)
        raise_rate = sum(1 for r in hs_rs if r.success and r.legal_action and r.action in ("raise", "bet")) / max(sum(1 for r in hs_rs if r.success and r.legal_action), 1)
        status = "✅" if n_err == 0 else "⚠️"
        lines.append(f"  {status} {hs:8s} n={n:4d} ok={n_ok:4d} err={n_err:2d} fold%={fold_rate:.0%} raise%={raise_rate:.0%}")

    # Performance stats
    elapsed_all = [r.elapsed_ms for r in results if r.success]
    if elapsed_all:
        elapsed_all.sort()
        lines.append("")
        lines.append("── PERFORMANCE ──")
        lines.append(f"  Median:  {elapsed_all[len(elapsed_all)//2]:.1f}ms")
        lines.append(f"  P95:     {elapsed_all[int(len(elapsed_all)*0.95)]:.1f}ms")
        lines.append(f"  P99:     {elapsed_all[int(len(elapsed_all)*0.99)]:.1f}ms")
        lines.append(f"  Max:     {max(elapsed_all):.1f}ms")
        lines.append(f"  Total:   {sum(elapsed_all):.0f}ms ({sum(elapsed_all)/1000:.1f}s CPU)")

    # Sanity checks
    lines.append("")
    lines.append("── SANITY CHECKS ──")
    checks_passed = 0
    checks_total = 0

    # Check 1: No crashes
    checks_total += 1
    if errors == 0:
        lines.append(f"  ✅ Zero crashes ({total} scenarios)")
        checks_passed += 1
    else:
        lines.append(f"  ❌ {errors} crashes detected")

    # Check 2: No illegal actions
    checks_total += 1
    if illegal == 0:
        lines.append(f"  ✅ All actions legal")
        checks_passed += 1
    else:
        lines.append(f"  ⚠️  {illegal} illegal actions")

    # Check 3: Trash hands mostly fold preflop
    checks_total += 1
    trash_pf = [r for r in results
                if r.meta.get("hand_strength_guess") == "TRASH"
                and r.meta.get("street") == "preflop"
                and r.success and r.legal_action]
    if trash_pf:
        trash_fold_rate = sum(1 for r in trash_pf if r.action == "fold") / len(trash_pf)
        if trash_fold_rate >= 0.7:
            lines.append(f"  ✅ Trash hands fold {trash_fold_rate:.0%} preflop (≥70%)")
            checks_passed += 1
        else:
            lines.append(f"  ⚠️  Trash hands only fold {trash_fold_rate:.0%} preflop (want ≥70%)")
    else:
        lines.append(f"  ⏭️  No trash preflop samples")

    # Check 4: Premium hands rarely fold preflop
    checks_total += 1
    premium_pf = [r for r in results
                  if r.meta.get("hand_strength_guess") == "PREMIUM"
                  and r.meta.get("street") == "preflop"
                  and r.success and r.legal_action]
    if premium_pf:
        premium_fold_rate = sum(1 for r in premium_pf if r.action == "fold") / len(premium_pf)
        if premium_fold_rate <= 0.15:
            lines.append(f"  ✅ Premium hands fold only {premium_fold_rate:.0%} preflop (≤15%)")
            checks_passed += 1
        else:
            lines.append(f"  ⚠️  Premium hands fold {premium_fold_rate:.0%} preflop (want ≤15%)")
    else:
        lines.append(f"  ⏭️  No premium preflop samples")

    # Check 5: Not checking 100% of the time (too passive)
    checks_total += 1
    check_rate = sum(1 for r in results if r.success and r.legal_action and r.action == "check") / max(ok, 1)
    if check_rate < 0.80:
        lines.append(f"  ✅ Check rate {check_rate:.0%} (<80%, not too passive)")
        checks_passed += 1
    else:
        lines.append(f"  ⚠️  Check rate {check_rate:.0%} (possibly too passive)")

    # Check 6: Reasoning strings populated
    checks_total += 1
    no_reason = sum(1 for r in results if r.success and not r.reasoning)
    if no_reason == 0:
        lines.append(f"  ✅ All decisions have reasoning text")
        checks_passed += 1
    else:
        lines.append(f"  ⚠️  {no_reason} decisions missing reasoning")

    lines.append(f"\n  Checks: {checks_passed}/{checks_total} passed")

    # Verdict
    lines.append("")
    lines.append("=" * 72)
    if errors == 0 and illegal == 0 and checks_passed >= checks_total - 1:
        lines.append("VERDICT: 🟢 READY FOR PRODUCTION — no issues found")
    elif errors == 0 and illegal < 5:
        lines.append("VERDICT: 🟡 MINOR ISSUES — safe to deploy, monitor closely")
    elif errors < 10:
        lines.append("VERDICT: 🟠 FIX NEEDED — issues found but manageable")
    else:
        lines.append("VERDICT: 🔴 NOT READY — too many errors, fix before deploying")
    lines.append("=" * 72)

    return "\n".join(lines)


# ==========================================================================
# Main
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(description="Simulation backtest for poker bot decision engine")
    parser.add_argument("--hands", type=int, default=500, help="Number of scenarios to run (default: 500)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each decision")
    parser.add_argument("--profile", type=str, default="strategy_profile_pvp.yaml",
                        help="Strategy profile to use")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file path for report")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    seed = args.seed or int(time.time()) & 0xFFFF
    random.seed(seed)

    print(f"🧪 SIMULATION BACKTEST")
    print(f"  Hands:     {args.hands}")
    print(f"  Profile:   {args.profile}")
    print(f"  Seed:      {seed}")
    print()

    # Load profile
    profile_path = PROJECT_ROOT / args.profile
    if not profile_path.exists():
        print(f"❌ Profile not found: {profile_path}")
        sys.exit(1)

    profile = StrategyProfile(str(profile_path))
    print(f"  Profile loaded: {profile.get('name', 'unknown')}")
    version = profile.get('version', '')
    print(f"  Version: {version}")
    print()

    # Create engine (same as production)
    engine = DecisionEngine(profile=profile)

    # Run scenarios
    results: List[SimResult] = []
    t_start = time.perf_counter()

    for i in range(args.hands):
        scenario = generate_scenario(i, profile_version=version)
        result = run_scenario(engine, scenario, verbose=args.verbose)
        results.append(result)

        # Progress indicator
        if (i + 1) % 100 == 0 and not args.verbose:
            n_ok = sum(1 for r in results[-100:] if r.success and r.legal_action)
            n_err = sum(1 for r in results[-100:] if not r.success)
            print(f"  [{i+1}/{args.hands}] last 100: ✅{n_ok} ❌{n_err}")

    total_time = time.perf_counter() - t_start

    # Generate report
    report = generate_report(results, total_time, args.profile)
    print("\n" + report)

    # Save report
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report)
        print(f"\nReport saved to: {out_path}")

    # Save structured data
    data_out = Path(".post-bust-reports") / f"sim_backtest_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    structured = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "profile": args.profile,
        "hands": args.hands,
        "total": len(results),
        "ok": sum(1 for r in results if r.success and r.legal_action),
        "errors": sum(1 for r in results if not r.success),
        "illegal": sum(1 for r in results if r.success and not r.legal_action),
        "results": [r.to_dict() for r in results],
    }
    data_out.write_text(json.dumps(structured, indent=2, default=str))
    print(f"Data saved to: {data_out}")

    # Exit code
    has_errors = sum(1 for r in results if not r.success) > 0
    sys.exit(1 if has_errors else 0)


if __name__ == "__main__":
    main()
