#!/usr/bin/env python3
"""Backtest: Replay historical hands through V19 range-adjusted equity.

Reads hand_logs/run_*.jsonl, reconstructs table_state for each decision,
and runs the new postflop pipeline to see what it WOULD do now.

Key outputs:
  1. Which decisions CHANGED (old action vs new action)
  2. Specifically: would the bust hands now fold?
  3. Aggregate: does V19 make us tighter vs aggression? (good)
     Does it over-fold? (bad — folds winning hands)
"""

import json
import sys
import os
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.chdir(Path(__file__).resolve().parent.parent)

from src.postflop import decide_postflop


def load_hand_logs(max_files=5):
    """Load recent hand log files."""
    log_dir = Path("hand_logs")
    files = sorted(log_dir.glob("run_*.jsonl"), reverse=True)[:max_files]
    hands = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    hands.append(d)
                except json.JSONDecodeError:
                    continue
    return hands


def reconstruct_table_state(d):
    """Reconstruct a minimal table_state from a log entry."""
    return {
        "hole_cards": d.get("hole_cards", []),
        "board": d.get("board", []),
        "pot": float(d.get("pot", 0)),
        "current_bet": float(d.get("to_call", 0)),  # approximate
        "to_call": float(d.get("to_call", 0)),
        "my_stack": float(d.get("my_stack", 1000)),
        "position": d.get("position", "MP"),
        "num_players": int(d.get("num_players", 2)),
        "street": d.get("street", "flop"),
        "allowed_actions": ["fold", "check", "call", "raise", "all-in"],
        "is_preflop_raiser": False,
        "bb": 10,
        "min_raise": 20,
        "max_raise": int(d.get("my_stack", 1000)),
        "opponents_aggressive": d.get("to_call", 0) > 0,
    }


def is_postflop_decision(d):
    """Check if this log entry is a postflop decision we can replay."""
    street = d.get("street", "")
    board = d.get("board", [])
    return street in ("flop", "turn", "river") and len(board) >= 3 and len(d.get("hole_cards", [])) == 2


def run_backtest():
    """Main backtest entry point."""
    hands = load_hand_logs()
    print(f"Loaded {len(hands)} decision records")

    postflop_hands = [d for d in hands if is_postflop_decision(d)]
    print(f"Postflop decisions with full context: {len(postflop_hands)}")

    # Track changes
    old_actions = Counter()
    new_actions = Counter()
    changes = []
    dangerous_old = []  # hands where old action was raise/all-in with marginal hand

    for i, d in enumerate(postflop_hands):
        old_action = d.get("action_taken", "unknown")
        old_conf = d.get("confidence", 0)
        old_reason = (d.get("reasoning") or "")[:60]
        old_eq = d.get("hand_equity")

        old_actions[old_action] += 1

        # Reconstruct and replay
        ts = reconstruct_table_state(d)

        try:
            new_decision = decide_postflop(ts, deadline_ms=5000)
            new_action = new_decision.action
            new_conf = new_decision.confidence
        except Exception as e:
            new_action = f"ERROR:{e}"
            new_conf = 0

        # Normalize action names for comparison
        new_action_norm = new_action.lower().replace("_", "-") if new_action else "unknown"
        old_action_norm = old_action.lower().replace("_", "-") if old_action else "unknown"

        new_actions[new_action_norm] += 1

        # Track changes
        if new_action_norm != old_action_norm:
            changes.append({
                "street": d.get("street"),
                "cards": str(d.get("hole_cards", []))[:12],
                "board": str(d.get("board", []))[:25],
                "to_call": d.get("to_call", 0),
                "old": old_action,
                "new": new_action_norm,
                "old_conf": old_conf,
                "new_conf": round(new_conf, 2),
                "old_eq": old_eq,
                "old_reason": old_reason,
                "new_reason": (new_decision.reasoning or "")[:60] if hasattr(new_decision, 'reasoning') else "",
            })

        # Track dangerous old decisions (raise/all-in that should fold)
        # Already tracked via changes list above — dangerous_old not needed
        _ = dangerous_old  # keep reference to avoid unused warning

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(postflop_hands)}...")

    # ── Report ──
    print(f"\n{'=' * 80}")
    print("BACKTEST RESULTS")
    print(f"{'=' * 80}")

    print(f"\n📊 ACTION DISTRIBUTION")
    print(f"{'Action':>12} | {'OLD':>6} | {'NEW':>6} | {'Δ':>6}")
    print("-" * 40)
    all_actions = sorted(set(list(old_actions.keys()) + list(new_actions.keys())))
    for a in all_actions:
        old_c = old_actions.get(a, 0)
        new_c = new_actions.get(a, 0)
        delta = new_c - old_c
        marker = " ←" if delta != 0 else ""
        print(f"{a:>12} | {old_c:>6} | {new_c:>6} | {delta:>+6d}{marker}")

    print(f"\n📋 DECISION CHANGES: {len(changes)} / {len(postflop_hands)} ({len(changes)/len(postflop_hands)*100:.1f}%)")

    # Categorize changes
    fold_to_aggro = [c for c in changes if c["old"] in ("call", "raise", "all-in", "bet") and c["new"] in ("fold", "check")]
    call_more = [c for c in changes if c["old"] in ("fold", "check") and c["new"] in ("call",)]
    raise_more = [c for c in changes if c["old"] in ("fold", "check", "call") and c["new"] in ("raise", "all-in", "bet")]

    print(f"\n  Fold/check instead of call/raise: {len(fold_to_aggro)} (tighter vs aggression ✅)")
    print(f"  Call instead of fold/check:       {len(call_more)}")
    print(f"  Raise instead of passive:          {len(raise_more)}")

    # Show key changes (folds that were previously calls/raises)
    if fold_to_aggro:
        print(f"\n🔍 KEY: HANDS THAT NOW FOLD (were call/raise)")
        print(f"{'Street':>6} | {'Cards':>12} | {'Old':>8} → {'New':>8} | {'Old Eq':>6} | Reason")
        print("-" * 90)
        for c in fold_to_aggro[:20]:
            print(f"{c['street']:>6} | {c['cards']:>12} | {c['old']:>8} → {c['new']:>8} | {str(c['old_eq'] or '?'):>6} | {c['old_reason']}")

    # Check specifically for bust-pattern hands
    print(f"\n{'=' * 80}")
    print("🚨 BUST PATTERN CHECK")
    bust_patterns = [c for c in changes if c["old"] in ("all-in", "raise") and c["new"] in ("fold", "check")
                     and c["to_call"] and c["to_call"] > 100]
    if bust_patterns:
        print(f"Found {len(bust_patterns)} dangerous decisions now corrected:")
        for c in bust_patterns:
            print(f"  {c['street']:>6} | {c['cards']:>12} | {c['old']:>8} → {c['new']:>8} | to_call={c['to_call']} | {c['old_reason']}")
    else:
        print("No dangerous all-in/raise decisions found in historical data (or they were already correct)")

    return changes


if __name__ == "__main__":
    changes = run_backtest()
