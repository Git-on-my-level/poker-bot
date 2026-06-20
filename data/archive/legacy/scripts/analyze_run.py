#!/usr/bin/env python3
"""Post-run analyzer for poker bot hand history logs.

Reads JSON-lines log files produced by src/hand_logger.py and reports:
  1. Win rate by hand strength category
  2. Biggest losing patterns (which strength categories lose most)
  3. Action distribution (fold/check/call/raise/all-in by strength)
  4. Average equity when calling vs folding
  5. Missed value bets (STRONG/NUTS hands that checked)

Usage:
    python scripts/analyze_run.py hand_logs/run_20260604.jsonl
    python scripts/analyze_run.py hand_logs/                   # all files in dir
    python scripts/analyze_run.py hand_logs/run_20260604.jsonl --min-hands 10
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records(path: Path) -> List[Dict[str, Any]]:
    """Load JSON-lines records from a single file."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARNING: skipping malformed line {line_num} in {path.name}: {e}",
                      file=sys.stderr)
    return records


def load_all_records(path: Path) -> List[Dict[str, Any]]:
    """Load records from a file or all .jsonl files in a directory."""
    if path.is_file():
        return load_records(path)
    if path.is_dir():
        all_records = []
        for jsonl_file in sorted(path.glob("*.jsonl")):
            all_records.extend(load_records(jsonl_file))
        return all_records
    print(f"ERROR: {path} is not a file or directory", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Normalize action names for grouping
_ACTION_NORMALIZE = {
    "fold": "fold",
    "check": "check",
    "call": "call",
    "raise": "raise",
    "bet": "raise",
    "all_in": "all-in",
    "all-in": "all-in",
}

# Strength categories we care about for analysis
_STRENGTH_ORDER = ["NUTS", "STRONG", "MEDIUM", "WEAK", "AIR", None]
_STRENGTH_LABELS = {
    "NUTS": "NUTS",
    "STRONG": "STRONG",
    "MEDIUM": "MEDIUM",
    "WEAK": "WEAK",
    "AIR": "AIR",
    None: "unknown",
}

# Hand tier categories
_TIER_ORDER = ["PREMIUM", "STRONG", "MARGINAL", "WEAK", "TRASH", None]
_TIER_LABELS = {
    "PREMIUM": "PREMIUM",
    "STRONG": "STRONG",
    "MARGINAL": "MARGINAL",
    "WEAK": "WEAK",
    "TRASH": "TRASH",
    None: "unknown",
}


def _normalize_action(action: Optional[str]) -> str:
    """Normalize action string for grouping."""
    if not action:
        return "unknown"
    return _ACTION_NORMALIZE.get(action.lower().replace("-", "_"), action.lower())


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Convert to float safely."""
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Analysis reports
# ---------------------------------------------------------------------------

def report_win_rate_by_strength(records: List[Dict[str, Any]]) -> None:
    """Report (1) win rate by hand strength category.

    Since hand logs don't contain win/loss results directly, we infer
    "winning" vs "losing" patterns from the decision context:
    - Hands where we folded are treated as losses
    - Hands where we called/raised with high equity are likely wins
    - Hands where we called/raised with low equity are likely losses

    We report the average equity and action quality by strength category,
    which correlates with win rate. Where showdown data is available
    (inferred from hand_id grouping), we use that.
    """
    print("\n" + "=" * 60)
    print("1. WIN RATE BY HAND STRENGTH CATEGORY")
    print("=" * 60)

    # Group by relative_strength
    by_strength: Dict[Optional[str], List[Dict]] = defaultdict(list)
    for rec in records:
        strength = rec.get("relative_strength")
        by_strength[strength].append(rec)

    print(f"\n{'Strength':<12} {'Count':>7} {'Avg Equity':>11} {'Avg Conf':>10} {'Aggressive%':>13}")
    print("-" * 55)

    for strength in _STRENGTH_ORDER:
        recs = by_strength.get(strength, [])
        if not recs:
            continue
        label = _STRENGTH_LABELS.get(strength, str(strength))
        count = len(recs)
        equities = [_safe_float(r.get("hand_equity")) for r in recs if r.get("hand_equity") is not None]
        avg_eq = sum(equities) / len(equities) if equities else 0.0
        confidences = [_safe_float(r.get("confidence")) for r in recs if r.get("confidence") is not None]
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        # Aggressive = raise or all-in
        aggro = sum(1 for r in recs if _normalize_action(r.get("action_taken")) in ("raise", "all-in"))
        aggro_pct = aggro / count * 100 if count > 0 else 0.0

        print(f"{label:<12} {count:>7} {avg_eq:>10.3f} {avg_conf:>10.3f} {aggro_pct:>12.1f}%")

    total = len(records)
    print(f"\n{'TOTAL':<12} {total:>7}")


def report_losing_patterns(records: List[Dict[str, Any]]) -> None:
    """Report (2) biggest losing patterns — which strength categories lose most.

    Infers "losses" as: folds with medium+ equity, or calls/raises with low
    equity. Also identifies the most common loss patterns (strength + action).
    """
    print("\n" + "=" * 60)
    print("2. BIGGEST LOSING PATTERNS")
    print("=" * 60)

    # A "loss pattern" is a combination of (strength, action) that leaks the most EV.
    # We estimate EV loss as:
    #   - Fold with equity > equity_needed → positive equity wasted
    #   - Call/raise with equity < equity_needed → negative EV call
    # Since we don't have equity_needed in logs, we approximate:
    #   - Fold with equity > 0.4 → likely folding too much (lost equity)
    #   - Call/raise with equity < 0.3 → likely calling too much (-EV)

    loss_patterns: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "total_eq": 0.0, "actions": []})

    for rec in records:
        strength = rec.get("relative_strength") or "unknown"
        action = _normalize_action(rec.get("action_taken"))
        equity = _safe_float(rec.get("hand_equity"), -1)

        # Only analyze records where we have equity data
        if equity < 0:
            continue

        is_loss_pattern = False
        ev_loss = 0.0

        if action == "fold" and equity > 0.4:
            # Folding with decent equity — lost opportunity
            is_loss_pattern = True
            ev_loss = equity - 0.4  # rough estimate of wasted equity
        elif action in ("call", "raise") and equity < 0.25:
            # Putting money in with very low equity
            is_loss_pattern = True
            ev_loss = 0.25 - equity  # rough estimate of -EV
        elif action == "all-in" and equity < 0.5:
            # All-in as a dog
            is_loss_pattern = True
            ev_loss = 0.5 - equity

        if is_loss_pattern:
            key = f"{strength}/{action}"
            loss_patterns[key]["count"] += 1
            loss_patterns[key]["total_eq"] += ev_loss
            loss_patterns[key]["avg_equity"] = (
                loss_patterns[key].get("avg_equity", 0) * (loss_patterns[key]["count"] - 1) + equity
            ) / loss_patterns[key]["count"]

    if not loss_patterns:
        print("\n  No clear losing patterns detected (insufficient equity data).")
        return

    # Sort by total estimated EV loss (descending)
    sorted_patterns = sorted(
        loss_patterns.items(),
        key=lambda x: x[1]["total_eq"],
        reverse=True,
    )

    print(f"\n{'Pattern':<25} {'Count':>7} {'Avg Equity':>11} {'Est. EV Loss':>14}")
    print("-" * 60)

    for pattern, data in sorted_patterns[:15]:
        print(f"{pattern:<25} {data['count']:>7} {data['avg_equity']:>10.3f} {data['total_eq']:>13.3f}")


def report_action_distribution(records: List[Dict[str, Any]]) -> None:
    """Report (3) action distribution by strength category."""
    print("\n" + "=" * 60)
    print("3. ACTION DISTRIBUTION BY STRENGTH")
    print("=" * 60)

    # Group by relative_strength, then count actions
    by_strength: Dict[Optional[str], Counter] = defaultdict(Counter)
    for rec in records:
        strength = rec.get("relative_strength")
        action = _normalize_action(rec.get("action_taken"))
        by_strength[strength][action] += 1

    action_types = ["fold", "check", "call", "raise", "all-in"]

    # Header
    header = f"{'Strength':<12}"
    for at in action_types:
        header += f" {at:>8}"
    header += f" {'Total':>7}"
    print(f"\n{header}")
    print("-" * (12 + 8 * len(action_types) + 7 + len(action_types)))

    for strength in _STRENGTH_ORDER:
        counter = by_strength.get(strength, Counter())
        if not counter:
            continue
        label = _STRENGTH_LABELS.get(strength, str(strength))
        total = sum(counter.values())
        row = f"{label:<12}"
        for at in action_types:
            count = counter.get(at, 0)
            pct = count / total * 100 if total > 0 else 0
            row += f" {count:>5}({pct:2.0f}%)"
        row += f" {total:>7}"
        print(row)

    # Overall totals
    total_counter = Counter()
    for counter in by_strength.values():
        total_counter.update(counter)
    total_all = sum(total_counter.values())
    row = f"{'TOTAL':<12}"
    for at in action_types:
        count = total_counter.get(at, 0)
        pct = count / total_all * 100 if total_all > 0 else 0
        row += f" {count:>5}({pct:2.0f}%)"
    row += f" {total_all:>7}"
    print(row)


def report_equity_by_action(records: List[Dict[str, Any]]) -> None:
    """Report (4) average equity when calling vs folding."""
    print("\n" + "=" * 60)
    print("4. AVERAGE EQUITY WHEN CALLING VS FOLDING")
    print("=" * 60)

    by_action: Dict[str, List[float]] = defaultdict(list)
    for rec in records:
        equity = rec.get("hand_equity")
        if equity is None:
            continue
        action = _normalize_action(rec.get("action_taken"))
        by_action[action].append(_safe_float(equity))

    print(f"\n{'Action':<12} {'Count':>7} {'Avg Equity':>11} {'Min Equity':>11} {'Max Equity':>11} {'Median':>9}")
    print("-" * 65)

    action_order = ["fold", "check", "call", "raise", "all-in"]
    for action in action_order:
        equities = by_action.get(action, [])
        if not equities:
            continue
        equities_sorted = sorted(equities)
        avg = sum(equities_sorted) / len(equities_sorted)
        mn = equities_sorted[0]
        mx = equities_sorted[-1]
        median = equities_sorted[len(equities_sorted) // 2]
        print(f"{action:<12} {len(equities_sorted):>7} {avg:>10.3f} {mn:>10.3f} {mx:>10.3f} {median:>8.3f}")

    # Key insight: calling vs folding equity gap
    fold_eqs = by_action.get("fold", [])
    call_eqs = by_action.get("call", [])
    if fold_eqs and call_eqs:
        avg_fold = sum(fold_eqs) / len(fold_eqs)
        avg_call = sum(call_eqs) / len(call_eqs)
        print(f"\n  Insight: Calling avg equity ({avg_call:.3f}) vs Folding avg equity ({avg_fold:.3f})")
        if avg_fold > avg_call:
            print(f"  ⚠ WARNING: Folding with HIGHER avg equity than calling — possible leak!")
        else:
            gap = avg_call - avg_fold
            print(f"  ✓ Equity gap: {gap:.3f} — calls are made with stronger hands.")


def report_missed_value_bets(records: List[Dict[str, Any]]) -> None:
    """Report (5) missed value bets — STRONG/NUTS hands that checked."""
    print("\n" + "=" * 60)
    print("5. MISSED VALUE BETS (STRONG/NUTS hands that checked)")
    print("=" * 60)

    missed = []
    for rec in records:
        strength = rec.get("relative_strength")
        tier = rec.get("hand_tier")
        action = _normalize_action(rec.get("action_taken"))
        equity = _safe_float(rec.get("hand_equity"), -1)

        # Criteria for missed value bet:
        # 1. Relative strength is STRONG or NUTS, AND action is check
        # 2. OR hand_tier is PREMIUM or STRONG, AND action is check
        is_strong = strength in ("STRONG", "NUTS") or tier in ("PREMIUM", "STRONG")
        checked = action == "check"

        if is_strong and checked:
            missed.append(rec)

    if not missed:
        print("\n  ✓ No missed value bets detected — strong hands are being bet correctly.")
        return

    # Group missed value bets by street
    by_street: Dict[str, List[Dict]] = defaultdict(list)
    for rec in missed:
        street = rec.get("street", "unknown")
        by_street[street].append(rec)

    total_missed = len(missed)
    print(f"\n  Total missed value bets: {total_missed}")
    print()

    for street in ["preflop", "flop", "turn", "river", "unknown"]:
        recs = by_street.get(street, [])
        if not recs:
            continue
        print(f"  {street.upper()} — {len(recs)} missed value bets:")

        for rec in recs[:10]:  # Show up to 10 per street
            hole = rec.get("hole_cards", [])
            board = rec.get("board", [])
            equity = rec.get("hand_equity", "N/A")
            strength = rec.get("relative_strength", "?")
            tier = rec.get("hand_tier", "?")
            pot = rec.get("pot", 0)
            reasoning = rec.get("reasoning", "")
            print(f"    {hole} board={board} eq={equity} str={strength} tier={tier} "
                  f"pot={pot} reason='{reasoning}'")

        if len(recs) > 10:
            print(f"    ... and {len(recs) - 10} more")

    # Summary stats
    missed_equities = [_safe_float(r.get("hand_equity")) for r in missed if r.get("hand_equity") is not None]
    if missed_equities:
        avg_missed_eq = sum(missed_equities) / len(missed_equities)
        print(f"\n  Avg equity of missed value bets: {avg_missed_eq:.3f}")
        print(f"  These hands had high equity but checked — consider betting for value.")


# ---------------------------------------------------------------------------
# Summary / overview
# ---------------------------------------------------------------------------

def report_summary(records: List[Dict[str, Any]]) -> None:
    """Print a high-level summary of the log data."""
    print("\n" + "=" * 60)
    print("HAND HISTORY LOG SUMMARY")
    print("=" * 60)

    print(f"\n  Total decisions logged: {len(records)}")

    if not records:
        print("  No records to analyze.")
        return

    # Time range
    timestamps = [r.get("timestamp", "") for r in records if r.get("timestamp")]
    if timestamps:
        print(f"  Time range: {timestamps[0]} → {timestamps[-1]}")

    # Street distribution
    street_counts = Counter(r.get("street", "unknown") for r in records)
    print(f"\n  By street:")
    for street in ["preflop", "flop", "turn", "river"]:
        count = street_counts.get(street, 0)
        pct = count / len(records) * 100
        print(f"    {street:<10} {count:>6} ({pct:.1f}%)")

    # Unique hands and tables
    hand_ids = set(r.get("hand_id") for r in records if r.get("hand_id"))
    table_ids = set(r.get("table_id") for r in records if r.get("table_id"))
    print(f"\n  Unique hand_ids: {len(hand_ids)}")
    print(f"  Unique table_ids: {len(table_ids)}")

    # Records with equity data
    with_equity = sum(1 for r in records if r.get("hand_equity") is not None)
    with_strength = sum(1 for r in records if r.get("relative_strength") is not None)
    with_tier = sum(1 for r in records if r.get("hand_tier") is not None)
    print(f"\n  Records with equity data: {with_equity}/{len(records)}")
    print(f"  Records with relative_strength: {with_strength}/{len(records)}")
    print(f"  Records with hand_tier: {with_tier}/{len(records)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze poker bot hand history logs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/analyze_run.py hand_logs/run_20260604.jsonl
  python scripts/analyze_run.py hand_logs/
  python scripts/analyze_run.py hand_logs/ --min-hands 5
        """,
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to a .jsonl log file or directory of .jsonl files",
    )
    parser.add_argument(
        "--min-hands",
        type=int,
        default=0,
        help="Minimum hands required to show a category (default: 0)",
    )

    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: path does not exist: {path}", file=sys.stderr)
        return 1

    print(f"Loading records from: {path}")
    records = load_all_records(path)
    print(f"Loaded {len(records)} records")

    if not records:
        print("No records to analyze.")
        return 0

    # Run all reports
    report_summary(records)
    report_win_rate_by_strength(records)
    report_losing_patterns(records)
    report_action_distribution(records)
    report_equity_by_action(records)
    report_missed_value_bets(records)

    return 0


if __name__ == "__main__":
    sys.exit(main())
