#!/usr/bin/env python3
"""Backtest V20 bluff-raise facing bet vs baseline (pre-V20 behavior).

Replays historical hand logs through decide_postflop with the PVP profile,
comparing what V20 would do vs what actually happened in live play.

Key metrics:
  1. Raise rate when facing bet with WEAK/AIR (target: 3% → 8-15%)
  2. V20-tagged raises count + stack risk analysis
  3. Action distribution shift (fold → raise)
  4. Bust safety: max raise size vs stack, SPR distribution of V20 raises
"""

import json
import sys
import os
import random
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
                    hands.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return hands


def is_postflop_facing_bet(d):
    """Check if this log entry is a postflop decision facing a bet."""
    street = d.get("street", "")
    board = d.get("board", [])
    to_call = float(d.get("to_call", 0))
    return street in ("flop", "turn", "river") and len(board) >= 3 and len(d.get("hole_cards", [])) == 2 and to_call > 0


def load_pvp_profile():
    """Load the PVP strategy profile."""
    try:
        from src.strategy_profile import StrategyProfile
        profile = StrategyProfile.load(path="strategy_profile_pvp_v4.yaml")
        # Verify PVP detection works
        version = getattr(profile, 'version', '')
        print(f"  Profile version: {version}")
        print(f"  _is_pvp_mode check: {'pvp' in str(version).lower()}")
        return profile
    except Exception as e:
        print(f"Warning: could not load PVP profile ({e}), using default")
        return None


def reconstruct_table_state(d, profile=None):
    """Reconstruct a minimal table_state from a log entry."""
    return {
        "hole_cards": d.get("hole_cards", []),
        "board": d.get("board", []),
        "pot": float(d.get("pot", 0)),
        "current_bet": float(d.get("to_call", 0)),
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


def run_backtest(iterations=3):
    """Main backtest entry point."""
    hands = load_hand_logs()
    print(f"Loaded {len(hands)} decision records from hand_logs")

    facing_bet = [d for d in hands if is_postflop_facing_bet(d)]
    print(f"Postflop decisions FACING A BET: {len(facing_bet)}")

    if not facing_bet:
        print("ERROR: No facing-bet decisions found in hand logs")
        return

    profile = load_pvp_profile()
    print(f"PVP profile loaded: {profile is not None}")

    # Aggregate results across iterations (randomness from bluff_triggered)
    all_iters_actions = []
    all_iters_v20_raises = []

    for it in range(iterations):
        old_actions = Counter()
        new_actions = Counter()
        v20_raises = []
        v20_blocked = []
        errors = 0

        for i, d in enumerate(facing_bet):
            old_action = d.get("action_taken", "unknown")
            old_actions[old_action] += 1

            ts = reconstruct_table_state(d, profile)
            try:
                result = decide_postflop(ts, deadline_ms=5000, profile=profile)
                new_action = result.action
                new_reason = (result.reasoning or "") if hasattr(result, "reasoning") else ""
            except Exception as e:
                new_action = "ERROR"
                new_reason = str(e)[:60]
                errors += 1

            new_actions[new_action] += 1

            # Track V20-specific raises
            if "V20" in new_reason:
                stack = float(d.get("my_stack", 1000))
                to_call = float(d.get("to_call", 0))
                pot = float(d.get("pot", 0))
                v20_raises.append({
                    "street": d.get("street"),
                    "cards": str(d.get("hole_cards", []))[:12],
                    "to_call": to_call,
                    "pot": pot,
                    "stack": stack,
                    "bet_frac": to_call / pot if pot > 0 else 999,
                    "old_action": old_action,
                    "reason": new_reason[:80],
                })

            if (i + 1) % 200 == 0:
                print(f"  [iter {it+1}/{iterations}] Processed {i+1}/{len(facing_bet)}...")

        all_iters_actions.append(new_actions)
        all_iters_v20_raises.append(v20_raises)
        print(f"  [iter {it+1}] V20 raises: {len(v20_raises)}, errors: {errors}")

    # ── REPORT ──
    print(f"\n{'='*80}")
    print(f"V20 BLUFF-RAISE BACKTEST — {iterations} iterations × {len(facing_bet)} hands")
    print(f"{'='*80}")

    # Average action distribution
    print(f"\n📊 ACTION DISTRIBUTION (averaged over {iterations} iterations)")
    print(f"{'Action':>12} | {'OLD (live)':>10} | {'V20 (new)':>10} | {'Δ avg':>8}")
    print("-" * 50)
    _all_keys = set(old_actions.keys())
    for aa in all_iters_actions:
        _all_keys.update(aa.keys())
    all_action_types = sorted(_all_keys)
    for a in all_action_types:
        old_c = old_actions.get(a, 0)
        new_counts = [aa.get(a, 0) for aa in all_iters_actions]
        new_avg = sum(new_counts) / len(new_counts) if new_counts else 0
        delta = new_avg - old_c
        marker = " ←" if abs(delta) >= 0.5 else ""
        print(f"{a:>12} | {old_c:>10} | {new_avg:>10.1f} | {delta:>+8.1f}{marker}")

    # Bluff metrics
    print(f"\n🃏 BLUFF METRICS")
    total_raise_old = sum(old_actions.get(a, 0) for a in ("raise", "bet"))
    total_raise_new = sum(
        sum(aa.get(a, 0) for a in ("raise", "bet")) 
        for aa in all_iters_actions
    ) / iterations
    total_hands = len(facing_bet)

    bluff_pct_old = total_raise_old / total_hands * 100 if total_hands > 0 else 0
    bluff_pct_new = total_raise_new / total_hands * 100 if total_hands > 0 else 0

    print(f"  Raise/bet rate (facing bet):  OLD={bluff_pct_old:.1f}% → V20={bluff_pct_new:.1f}% (Δ={bluff_pct_new-bluff_pct_old:+.1f}%)")
    print(f"  Target bluffPct: ~18%")

    avg_v20 = sum(len(v) for v in all_iters_v20_raises) / iterations
    print(f"  V20-tagged raises per iteration: {avg_v20:.1f}")
    print(f"  V20 raise rate: {avg_v20/total_hands*100:.1f}% of facing-bet decisions")

    # V20 raise safety analysis
    all_v20 = [item for sublist in all_iters_v20_raises for item in sublist]
    if all_v20:
        print(f"\n🛡️  V20 RAISE SAFETY ANALYSIS ({len(all_v20)} total V20 raises)")

        bet_fracs = [r["bet_frac"] for r in all_v20]
        stacks = [r["stack"] for r in all_v20]

        print(f"  Bet fraction faced:")
        print(f"    min={min(bet_fracs):.2f}  median={sorted(bet_fracs)[len(bet_fracs)//2]:.2f}  max={max(bet_fracs):.2f}")
        print(f"    All ≤0.60? {'✅ YES' if max(bet_fracs) <= 0.61 else '❌ NO — CHECK'}")
        print(f"  Stack sizes:")
        print(f"    min={min(stacks):.0f}  max={max(stacks):.0f}")

        # Street distribution
        street_dist = Counter(r["street"] for r in all_v20)
        print(f"  Street distribution: {dict(street_dist)}")

        # Old actions that V20 upgraded
        old_upgraded = Counter(r["old_action"] for r in all_v20)
        print(f"  V20 upgraded from: {dict(old_upgraded)}")

        # Sample V20 raises
        print(f"\n  Sample V20 raises (first 10):")
        print(f"  {'Street':>6} | {'Cards':>12} | {'Bet%':>5} | {'Pot':>6} | {'Stack':>6} | {'Old':>6} | Reason")
        print("  " + "-" * 85)
        for r in all_v20[:10]:
            print(f"  {r['street']:>6} | {r['cards']:>12} | {r['bet_frac']:>5.2f} | {r['pot']:>6.0f} | {r['stack']:>6.0f} | {r['old_action']:>6} | {r['reason']}")

    # Bust risk assessment
    print(f"\n{'='*80}")
    print("🚨 BUST RISK ASSESSMENT")
    print(f"{'='*80}")
    if all_v20:
        # Calculate max possible loss per V20 raise (raise amount ~ pot * 0.67 default)
        max_losses = []
        for r in all_v20:
            estimated_raise = r["pot"] * 0.67  # conservative estimate
            max_loss = estimated_raise + r["to_call"]
            stack_frac_at_risk = max_loss / r["stack"] if r["stack"] > 0 else 1.0
            max_losses.append(stack_frac_at_risk)

        print(f"  Max stack fraction at risk per V20 raise:")
        print(f"    min={min(max_losses):.1%}  median={sorted(max_losses)[len(max_losses)//2]:.1%}  max={max(max_losses):.1%}")
        if max(max_losses) < 0.25:
            print(f"    ✅ SAFE: All V20 raises risk <25% of stack (well within normal variance)")
        elif max(max_losses) < 0.40:
            print(f"    ⚠️  MODERATE: Some V20 raises risk up to 40% of stack")
        else:
            print(f"    ❌ DANGER: Some V20 raises risk >40% of stack — review needed")
    else:
        print(f"  No V20 raises detected — bluff_triggered never fired in these hands")
        print(f"  (May need more iterations or different hand samples)")

    print(f"\n{'='*80}")
    print("DONE")


if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    run_backtest(iterations=iters)
