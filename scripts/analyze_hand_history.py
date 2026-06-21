#!/usr/bin/env python3
"""
Hand History Analyzer — computes poker performance metrics from hand_logs/.

Reads all run_*.jsonl files, aggregates by hand_id, and computes:
  - VPIP (Voluntarily Put $ In Pot)
  - PFR (Preflop Raise)
  - AF (Aggression Factor = raises / calls, postflop)
  - WTSD (Went To Showdown)
  - WSD (Won At Showdown)
  - 3bet %
  - Net chip result
  - Hand equity distribution
  - Action distribution by street

Usage:
    python3 scripts/analyze_hand_history.py           # all hands
    python3 scripts/analyze_hand_history.py --days 7   # last 7 days
    python3 scripts/analyze_hand_history.py --json      # machine-readable
"""

import argparse
import json
import sys
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAND_LOGS_DIR = PROJECT_ROOT / "hand_logs"


def load_hands(days=None):
    """Load all hand log entries, grouped by base hand_id.

    Hand IDs are formatted as: {base_id}_{street}_{uuid}
    e.g. cmqn0yxr_preflop_85fda193 → base = cmqn0yxr
    """
    files = sorted(HAND_LOGS_DIR.glob("run_*.jsonl"))
    if not files:
        return {}, []

    cutoff = None
    if days:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    hands = defaultdict(list)  # base_hand_id -> [entries]
    file_dates = []

    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                ts = entry.get("timestamp", "")
                if cutoff:
                    try:
                        entry_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        if entry_dt < cutoff:
                            continue
                    except Exception:
                        pass

                # Extract base hand_id (first segment before _street_)
                full_id = entry.get("hand_id", "unknown")
                base_id = full_id.split("_")[0] if "_" in full_id else full_id
                hands[base_id].append(entry)

                # Track file dates
                if ts:
                    day = ts[:10]
                    if day not in file_dates:
                        file_dates.append(day)

    return hands, sorted(file_dates)


def analyze(hands):
    """Compute poker metrics from grouped hand data."""
    total_hands = len(hands)
    if total_hands == 0:
        return {"error": "no hands found"}

    # Counters
    vpip_count = 0       # voluntarily put money in pot (preflop call or raise, excluding blinds)
    pfr_count = 0        # preflop raise
    threebet_count = 0   # 3bet (re-raise preflop after a raise)
    faced_raise_preflop = 0  # hands where there was a raise before our action preflop
    saw_flop_count = 0   # hands that reached the flop
    wtsd_count = 0       # went to showdown (saw river)
    wsd_count = 0        # won at showdown
    showdowns = 0        # total showdowns seen
    net_chips = 0
    hands_won = 0

    # Stack tracking for chip P&L
    first_stack = None
    last_stack = None

    # Postflop aggression
    postflop_raises = 0
    postflop_bets = 0
    postflop_calls = 0
    postflop_checks = 0
    postflop_folds = 0

    # Action by street
    actions_by_street = defaultdict(Counter)

    # Equity tracking
    equities = []
    equity_when_vpip = []
    fold_equities = []

    # Chip tracking
    starting_stack = None
    ending_stack = None

    for hid, entries in hands.items():
        if not entries:
            continue

        # Sort by timestamp
        entries.sort(key=lambda e: e.get("timestamp", ""))

        # Track actions
        preflop_actions = []
        saw_flop = False
        saw_river = False
        voluntarily_invested = False
        raised_preflop = False
        faced_preflop_raise = False
        hand_net = 0
        hand_won = False

        # Track stacks
        for e in entries:
            stack = e.get("my_stack")
            if stack is not None:
                if first_stack is None:
                    first_stack = stack
                last_stack = stack

        for e in entries:
            street = e.get("street", "unknown")
            action = e.get("action_taken", "").lower().strip()
            amount = e.get("amount", 0) or 0
            to_call = e.get("to_call", 0) or 0
            equity = e.get("hand_equity")

            actions_by_street[street][action] += 1

            if street == "preflop":
                preflop_actions.append((action, amount, to_call, equity))
                if action == "raise":
                    raised_preflop = True
                    voluntarily_invested = True
                elif action == "call" and to_call > 0:
                    voluntarily_invested = True
                elif action == "bet":
                    voluntarily_invested = True

                # Track if facing a raise (to_call > big blind)
                if to_call > 2:  # more than a call would be facing a raise
                    faced_preflop_raise = True

            elif street == "flop":
                saw_flop = True

            elif street == "river":
                saw_river = True

            # Postflop aggression
            if street in ("flop", "turn", "river"):
                if action == "raise":
                    postflop_raises += 1
                elif action == "bet":
                    postflop_bets += 1
                elif action == "call":
                    postflop_calls += 1
                elif action == "check":
                    postflop_checks += 1
                elif action == "fold":
                    postflop_folds += 1

            # Track equity
            if equity is not None and isinstance(equity, (int, float)):
                equities.append(equity)
                if action in ("fold",):
                    fold_equities.append(equity)
                if voluntarily_invested or action in ("raise", "bet", "call"):
                    equity_when_vpip.append(equity)

            # Track amount invested
            if action in ("bet", "raise", "call"):
                hand_net -= amount
            # Check for winnings (final entry often has result)
            if e.get("result_won"):
                hand_won = True
                hand_net += e.get("result_amount", 0) or 0

        if voluntarily_invested:
            vpip_count += 1
        if raised_preflop:
            pfr_count += 1
        if faced_preflop_raise and raised_preflop:
            threebet_count += 1
        if faced_preflop_raise:
            faced_raise_preflop += 1
        if saw_flop:
            saw_flop_count += 1
        if saw_river:
            wtsd_count += 1

        if hand_won:
            hands_won += 1

    # Compute derived metrics
    vpip_pct = vpip_count / total_hands if total_hands else 0
    pfr_pct = pfr_count / total_hands if total_hands else 0
    threebet_pct = threebet_count / faced_raise_preflop if faced_raise_preflop else 0

    # AF = (raises + bets) / calls postflop
    aggressive = postflop_raises + postflop_bets
    passive = postflop_calls
    af = aggressive / passive if passive > 0 else float("inf")

    # WTSD = % of flop-reaching hands that go to showdown
    wtsd_pct = wtsd_count / saw_flop_count if saw_flop_count > 0 else 0
    wsd_pct = wsd_count / showdowns if showdowns > 0 else 0

    # Chip P&L from stack tracking
    chip_pnl = 0
    if first_stack is not None and last_stack is not None:
        chip_pnl = last_stack - first_stack

    # Equity stats
    avg_equity = sum(equities) / len(equities) if equities else 0
    avg_fold_equity = sum(fold_equities) / len(fold_equities) if fold_equities else 0

    return {
        "total_hands": total_hands,
        "saw_flop_count": saw_flop_count,
        "vpip_pct": round(vpip_pct * 100, 1),
        "pfr_pct": round(pfr_pct * 100, 1),
        "threebet_pct": round(threebet_pct * 100, 1),
        "af": round(af, 2) if af != float("inf") else "inf",
        "postflop_raises": postflop_raises,
        "postflop_bets": postflop_bets,
        "postflop_calls": passive,
        "postflop_checks": postflop_checks,
        "postflop_folds": postflop_folds,
        "wtsd_pct": round(wtsd_pct * 100, 1),
        "wsd_pct": round(wsd_pct * 100, 1),
        "avg_equity": round(avg_equity, 3),
        "avg_fold_equity": round(avg_fold_equity, 3),
        "hands_won": hands_won,
        "win_rate": round(hands_won / total_hands * 100, 1) if total_hands else 0,
        "first_stack": first_stack,
        "last_stack": last_stack,
        "chip_pnl": round(chip_pnl, 1),
        "actions_by_street": {k: dict(v) for k, v in actions_by_street.items()},
    }


def print_report(metrics, date_range):
    """Human-readable report."""
    print(f"{'='*60}")
    print(f"📊 HAND HISTORY ANALYSIS")
    print(f"{'='*60}")
    print(f"Date range: {date_range[0]} → {date_range[-1] if date_range else 'N/A'}")
    print(f"Total hands: {metrics['total_hands']:,}")
    print()

    print(f"── Preflop Metrics ──")
    print(f"  VPIP:     {metrics['vpip_pct']}%")
    print(f"  PFR:      {metrics['pfr_pct']}%")
    print(f"  3bet:     {metrics['threebet_pct']}%")
    print()

    print(f"── Postflop Aggression ──")
    print(f"  AF:       {metrics['af']}  (raises+bets={metrics['postflop_raises']+metrics['postflop_bets']} / calls={metrics['postflop_calls']})")
    print(f"  Raises:   {metrics['postflop_raises']}")
    print(f"  Bets:     {metrics['postflop_bets']}")
    print(f"  Calls:    {metrics['postflop_calls']}")
    print(f"  Checks:   {metrics['postflop_checks']}")
    print(f"  Folds:    {metrics['postflop_folds']}")
    print()

    print(f"── Showdown ──")
    print(f"  Saw flop: {metrics.get('saw_flop_count', 0)} hands")
    print(f"  WTSD:     {metrics['wtsd_pct']}%  (of flop-reaching hands)")
    print(f"  WSD:      {metrics['wsd_pct']}%")
    print()

    print(f"── Chips ──")
    if metrics.get("first_stack") is not None:
        print(f"  First stack: {metrics['first_stack']:,.0f}")
        print(f"  Last stack:  {metrics['last_stack']:,.0f}")
        print(f"  Net P&L:     {metrics['chip_pnl']:+,.0f}")
    else:
        print(f"  (stack data unavailable)")
    print()

    print(f"── Equity ──")
    print(f"  Avg equity (all actions): {metrics['avg_equity']}")
    print(f"  Avg equity when folding:  {metrics['avg_fold_equity']}")
    print()

    print(f"── Win Rate ──")
    print(f"  Hands won: {metrics['hands_won']}/{metrics['total_hands']} ({metrics['win_rate']}%)")
    print()

    print(f"── Actions by Street ──")
    for street in ["preflop", "flop", "turn", "river"]:
        if street in metrics["actions_by_street"]:
            acts = metrics["actions_by_street"][street]
            total = sum(acts.values())
            breakdown = ", ".join(f"{k}={v}" for k, v in sorted(acts.items(), key=lambda x: -x[1]))
            print(f"  {street:10s} ({total:4d}): {breakdown}")

    # Diagnosis
    print()
    print(f"── Quick Diagnosis ──")
    vpip = metrics["vpip_pct"]
    af = metrics["af"] if isinstance(metrics["af"], (int, float)) else 99
    wtsd = metrics["wtsd_pct"]

    issues = []
    if vpip > 35:
        issues.append(f"⚠️ VPIP {vpip}% too loose (target: 24-28%)")
    elif vpip < 15:
        issues.append(f"⚠️ VPIP {vpip}% too tight (target: 24-28%)")
    else:
        issues.append(f"✅ VPIP {vpip}% in range")

    if af > 3.5:
        issues.append(f"🔴 AF {af} over-aggressive (target: 1.5-2.5)")
    elif af < 1.0:
        issues.append(f"⚠️ AF {af} too passive (target: 1.5-2.5)")
    else:
        issues.append(f"✅ AF {af} in range")

    if wtsd > 45:
        issues.append(f"⚠️ WTSD {wtsd}% too high (calling too light)")
    elif wtsd < 20:
        issues.append(f"⚠️ WTSD {wtsd}% too low (folding too much)")
    else:
        issues.append(f"✅ WTSD {wtsd}% in range")

    for issue in issues:
        print(f"  {issue}")


def main():
    parser = argparse.ArgumentParser(description="Analyze poker hand history")
    parser.add_argument("--days", type=int, default=None, help="Only analyze last N days")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    hands, date_range = load_hands(days=args.days)
    metrics = analyze(hands)

    if args.json:
        metrics["date_range"] = date_range
        print(json.dumps(metrics, indent=2, default=str))
    else:
        print_report(metrics, date_range)


if __name__ == "__main__":
    main()
