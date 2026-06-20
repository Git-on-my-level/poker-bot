#!/usr/bin/env python3
"""
Backtest Engine: Phase 3 of the intentional rebuy pipeline.

Replays historical hand decisions through the CURRENT codebase and compares:
  - What we DID take (from hand logs) → old strategy
  - What we WOULD take now (by calling decision engine) → new strategy

Produces:
  - Decision-by-decision diff (old vs new)
  - Estimated BB saved/lost per decision category
  - Overall improvement score
  - GO / NO-GO recommendation for rebuy

This is the GATEKEEPER — you don't rebuy unless backtest shows improvement.

Usage:
    python3 scripts/backtest_engine.py [--hands N] [--profile FILE] [--verbose]
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preflop import decide as preflop_decide
from src.decision_engine import DecisionEngine
from src.strategy_profile import StrategyProfile
import yaml

HAND_LOG_DIR = Path("hand_logs")
OUTPUT_DIR = Path(".post-bust-reports")

# ── Action value estimates (in BB) ──
# How much does each action typically cost/save vs the alternative?
ACTION_VALUES = {
    # Bad actions that good actions would fix (positive = savings)
    ("call", "fold"): 2.0,       # Folding a losing call saves ~2BB
    ("check", "fold"): 0.5,      # Checking instead of folding (minor)
    ("check", "bet"): 1.5,       # Not cbetting when we should (~1.5BB missed value)
    ("check", "raise"): 2.5,     # Not raising when we should
    ("fold", "call"): -1.5,      # Calling when we should fold (costs ~1.5BB)
    ("fold", "raise"): -3.0,     # Raising when we should fold (big mistake)
    ("call", "raise"): -1.0,     # Raising when we should call (spew)
    ("raise", "call"): 0.5,      # Calling when we raise (minor, depends on sizing)
    ("raise", "fold"): 3.0,      # Folding when we raised (huge leak if wrong)
    ("raise", "check"): 2.0,     # Checking when we raised
    # Same action = neutral
    ("fold", "fold"): 0.0,
    ("check", "check"): 0.0,
    ("call", "call"): 0.0,
    ("raise", "raise"): 0.0,
    ("all-in", "all-in"): 0.0,
}


def load_historical_decisions(max_hands=None):
    """Load decisions from hand log."""
    decisions = []
    log_files = sorted(HAND_LOG_DIR.glob("run_*.jsonl"), reverse=True)
    if not log_files:
        return decisions

    with open(log_files[0]) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if entry.get("table_id", "").startswith("cmq"):
                    decisions.append(entry)
                    if max_hands and len(decisions) >= max_hands:
                        break
            except json.JSONDecodeError:
                continue
    return decisions


def classify_hand_strength(hole_cards, board=None):
    """Quick hand strength classification for backtest context."""
    if not hole_cards or len(hole_cards) < 2:
        return "unknown"

    c1, c2 = hole_cards[0], hole_cards[1]
    r1, s1 = c1[0], c1[1] if len(c1) > 1 else ""
    r2, s2 = c2[0], c2[1] if len(c2) > 1 else ""
    suited = s1 == s2 and s1 != ""

    ranks = "23456789TJQKA"
    try:
        idx1 = ranks.index(r1)
        idx2 = ranks.index(r2)
    except ValueError:
        return "unknown"

    high = max(idx1, idx2)
    low = min(idx1, idx2)
    paired = idx1 == idx2

    # Premium pairs
    if paired and high >= 10:  # TT+
        return "premium"
    # Big cards
    if not paired and high >= 11 and low >= 9:  # AK, AQ, AJ, KQ
        return "premium" if suited else "strong"
    # Medium pairs
    if paired and high >= 7:  # 77-99
        return "medium"
    # Suited connectors/broadway
    if suited and high - low <= 2 and high >= 8:
        return "medium"
    # Weak hands
    if high <= 6 and not paired:
        return "weak"
    # Garbage offsuit
    if not suited and high <= 8 and low <= 4:
        return "garbage"

    return "medium"


def simulate_preflop_decision(entry, profile):
    """Simulate what preflop decision we'd make NOW with current code."""
    try:
        from src.preflop import Position, PotState, ActionType

        hole = entry.get("hole_cards", [])
        if len(hole) < 2:
            return None, "insufficient data"

        pos_str = entry.get("position", "BTN")
        try:
            position = Position[pos_str.upper()]
        except KeyError:
            position = Position.BTN

        pot = float(entry.get("pot", 0))
        to_call = float(entry.get("to_call", 0))

        # Determine pot state
        if to_call > 0:
            # Check if it's a 3bet (to_call > ~3BB in typical game)
            if to_call > pot * 0.6:
                pot_state = PotState.FACING_3BET
            else:
                pot_state = PotState.FACING_RAISE
        elif pot <= 1.5:  # Just blinds (unopened)
            pot_state = PotState.UNOPENED
        else:
            pot_state = PotState.UNOPENED

        stack = float(entry.get("my_stack", 100))
        num_players = entry.get("num_players", 2)

        # Build hand notation in canonical form: AKs, 72o, TT
        if len(hole) >= 2:
            r1, s1 = hole[0][0], hole[0][1] if len(hole[0]) > 1 else ""
            r2, s2 = hole[1][0], hole[1][1] if len(hole[1]) > 1 else ""
            # Order by rank (high card first)
            ranks = "23456789TJQKA"
            try:
                if ranks.index(r1) < ranks.index(r2):
                    r1, r2 = r2, r1
                    s1, s2 = s2, s1
            except ValueError:
                pass
            suited = (s1 == s2 and s1 != "")
            if r1 == r2:
                hand_notation = r1 + r2  # Pair: "TT"
            else:
                hand_notation = r1 + r2 + ("s" if suited else "o")  # "AKs" or "72o"
        else:
            hand_notation = ""

        result = preflop_decide(
            hand_notation=hand_notation,
            position=position,
            pot_state=pot_state,
            big_blinds=stack,
            profile=profile,  # Pass full object for attribute access (sizing, etc.)
        )

        action_map = {
            ActionType.RAISE: "raise",
            ActionType.CALL: "call",
            ActionType.CHECK: "check",
            ActionType.FOLD: "fold",
        }
        return action_map.get(result.action, result.action.name.lower()), result.reasoning
    except Exception as e:
        return None, f"error: {e}"


def simulate_postflop_decision(entry, profile):
    """Simulate what postflop decision we'd make NOW."""
    try:
        from src.decision_engine import DecisionEngine

        engine = DecisionEngine(profile)
        hole = entry.get("hole_cards", [])
        board = entry.get("board", [])
        street = entry.get("street", "flop")
        pot = float(entry.get("pot", 0))
        to_call = float(entry.get("to_call", 0))
        stack = float(entry.get("my_stack", 100))
        position = entry.get("position", "BTN")
        num_players = entry.get("num_players", 2)

        # Build minimal table state for simulation
        table_state = {
            "holeCards": hole,
            "boardCards": board,
            "street": street,
            "pot": pot,
            "toCall": to_call,
            "myStack": stack,
            "position": position,
            "numPlayers": num_players,
            "isHeadsUp": num_players == 2,
        }

        result = engine.decide(table_state)
        return result.action, result.reasoning
    except Exception as e:
        return None, f"error: {e}"


def run_backtest(decisions, profile_path="strategy_profile_pvp.yaml", verbose=False):
    """Run full backtest: compare historical vs simulated decisions."""

    # Load profile
    profile_path_obj = Path(profile_path)
    with open(profile_path_obj) as f:
        profile_data = yaml.safe_load(f)
    profile = StrategyProfile(profile_path)  # Pass path string, not dict

    results = []
    total_bb_saved = 0
    total_bb_lost = 0
    category_stats = defaultdict(lambda: {"count": 0, "saved": 0, "lost": 0})

    for i, entry in enumerate(decisions):
        old_action = entry.get("action_taken", "?")
        street = entry.get("street", "?")
        hole = entry.get("hole_cards", [])
        strength = classify_hand_strength(hole, entry.get("board"))

        # Simulate new decision
        if street == "preflop":
            new_action, reasoning = simulate_preflop_decision(entry, profile)
        else:
            new_action, reasoning = simulate_postflop_decision(entry, profile)

        if new_action is None:
            continue

        # Normalize actions
        old_norm = _normalize_action(old_action)
        new_norm = _normalize_action(new_action)

        # Calculate value delta
        key = (old_norm, new_norm)
        value_delta = ACTION_VALUES.get(key, 0)

        if value_delta > 0:
            total_bb_saved += value_delta
            category_stats[street]["saved"] += value_delta
        elif value_delta < 0:
            total_bb_lost += abs(value_delta)
            category_stats[street]["lost"] += abs(value_delta)

        category_stats[street]["count"] += 1

        result_entry = {
            "index": i,
            "hand_id": entry.get("hand_id", "")[:20],
            "cards": hole,
            "board": entry.get("board", []),
            "street": street,
            "position": entry.get("position"),
            "strength": strength,
            "old_action": old_action,
            "new_action": new_action,
            "delta_bb": round(value_delta, 1),
            "reasoning_old": (entry.get("reasoning") or "")[:60],
            "reasoning_new": (reasoning or "")[:60],
        }
        results.append(result_entry)

        if verbose and old_norm != new_norm:
            icon = "✅" if value_delta > 0 else "❌" if value_delta < 0 else "➡️"
            print(f"  {icon} {''.join(hole):6s} {street:8s} {old_action:6s}→{new_action:6s} ({value_delta:+.1f} BB) | {(entry.get('reasoning') or '')[:50]}")

    net_improvement = total_bb_saved - total_bb_lost
    n_changes = sum(1 for r in results if r["old_action"] != r["new_action"])

    return {
        "total_decisions": len(decisions),
        "simulated_decisions": len(results),
        "decisions_changed": n_changes,
        "change_rate": round(n_changes / max(len(results), 1), 3),
        "total_bb_saved": round(total_bb_saved, 1),
        "total_bb_lost": round(total_bb_lost, 1),
        "net_improvement_bb": round(net_improvement, 1),
        "improvement_per_100_hands": round(net_improvement / max(len(results) / 100, 1), 1),
        "category_breakdown": dict(category_stats),
        "decision_details": [r for r in results if r["old_action"] != r["new_action"]],
        "recommendation": _make_recommendation(net_improvement, n_changes, len(results)),
    }


def _normalize_action(action):
    """Normalize action strings for comparison."""
    a = (action or "").lower().strip()
    if a in ("check", "x"):
        return "check"
    if a in ("fold", "f"):
        return "fold"
    if a in ("call", "c"):
        return "call"
    if a in ("raise", "r", "bet", "b"):
        return "raise"
    if a in ("all-in", "ai", "allin"):
        return "all-in"
    return a


def _make_recommendation(net_improvement, n_changed, n_total):
    """Generate GO / NO-GO recommendation."""
    if n_total == 0:
        return {"verdict": "NO_DATA", "confidence": 0, "message": "No decisions to backtest"}

    change_pct = n_changed / n_total
    imp_per_100 = net_improvement / max(n_total / 100, 1)

    if imp_per_100 >= 10 and change_pct >= 0.05:
        return {
            "verdict": "GO",
            "confidence": min(95, 60 + int(imp_per_100 * 2)),
            "message": f"Strong improvement (+{imp_per_100:.0f} bb/100). Recommended to rebuy.",
        }
    elif imp_per_100 >= 0 and change_pct >= 0.03:
        return {
            "verdict": "CAUTION",
            "confidence": 50 + int(imp_per_100),
            "message": f"Mild improvement (+{imp_per_100:.0f} bb/100). Review changes before rebuy.",
        }
    elif imp_per_100 < -10:
        return {
            "verdict": "NO_GO",
            "confidence": 80 + int(min(15, abs(imp_per_100) / 2)),
            "message": f"Changes make things WORSE ({imp_per_100:.0f} bb/100). Do NOT rebuy.",
        }
    else:
        return {
            "verdict": "NEUTRAL",
            "confidence": 40,
            "message": f"No significant change ({imp_per_100:+.0f} bb/100). Rebuy at your own risk.",
        }


def generate_report(backtest_result, output_path=None):
    """Generate human-readable backtest report."""
    r = backtest_result
    rec = r["recommendation"]

    icons = {"GO": "🟢", "CAUTION": "🟡", "NO_GO": "🔴", "NEUTRAL": "⚪", "NO_DATA": "❓"}

    lines = []
    lines.append("=" * 70)
    lines.append(f"BACKTEST REPORT — Phase 3 [{icons.get(rec['verdict'], '?')} {rec['verdict']}]")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("=" * 70)

    lines.append("\n── SUMMARY ──")
    lines.append(f"  Decisions analyzed:   {r['total_decisions']}")
    lines.append(f"  Decisions simulated:  {r['simulated_decisions']}")
    lines.append(f"  Decisions changed:    {r['decisions_changed']} ({r['change_rate']:.1%})")
    lines.append(f"  Total BB saved:       +{r['total_bb_saved']}")
    lines.append(f"  Total BB lost:        -{r['total_bb_lost']}")
    lines.append(f"  Net improvement:      {r['net_improvement_bb']:+.1f} BB")
    lines.append(f"  Per 100 hands:         {r['improvement_per_100_hands']:+.1f} bb/100")

    lines.append("\n── BY STREET ──")
    for street, stats in r.get("category_breakdown", {}).items():
        t = stats["count"]
        if t == 0:
            continue
        net = stats["saved"] - stats["lost"]
        lines.append(f"  {street:8s}: {t:3d} dec | saved:{stats['saved']:+.1f} lost:{stats['lost']:.1f} | net:{net:+.1f} BB")

    # Top improvements
    details = r.get("decision_details", [])
    if details:
        improved = sorted([d for d in details if d["delta_bb"] > 0], key=lambda x: x["delta_bb"], reverse=True)
        worsened = sorted([d for d in details if d["delta_bb"] < 0], key=lambda x: d["delta_bb"])

        if improved:
            lines.append(f"\n── TOP IMPROVEMENTS (best fixes) ──")
            for d in improved[:15]:
                lines.append(f"  ✅ {''.join(d['cards']):6s} {d['street']:8s} {d['old_action']:6s}→{d['new_action']:6s} ({d['delta_bb']:+.1f} BB) | {d['reasoning_old']}")

        if worsened:
            lines.append(f"\n── REGRESSIONS (things got worse) ──")
            for d in worsened[:10]:
                lines.append(f"  ❌ {''.join(d['cards']):6s} {d['street']:8s} {d['old_action']:6s}→{d['new_action']:6s} ({d['delta_bb']:+.1f} BB) | {d['reasoning_new']}")

    # Recommendation
    lines.append("\n" + "=" * 70)
    lines.append(f"RECOMMENDATION: {icons.get(rec['verdict'], '?')} {rec['verdict']} (confidence: {rec['confidence']}%)")
    lines.append(rec["message"])
    lines.append("=" * 70)

    report_text = "\n".join(lines)

    if output_path:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUTPUT_DIR / output_path
        out.write_text(report_text)
        print(f"Report saved to {out}")

    return report_text


def main():
    parser = argparse.ArgumentParser(description="Backtest engine")
    parser.add_argument("--hands", type=int, default=None, help="Max decisions to test")
    parser.add_argument("--profile", type=str, default="strategy_profile_pvp.yaml")
    parser.add_argument("--verbose", action="store_true", help="Print each decision diff")
    parser.add_argument("--output", type=str, default=None, help="Output filename")
    args = parser.parse_args()

    print("🧪 BACKTEST ENGINE — Phase 3\n")

    print("[1/3] Loading historical decisions...")
    decisions = load_historical_decisions(max_hands=args.hands)
    print(f"  {len(decisions)} decisions loaded")

    print("[2/3] Running backtest (this may take a moment)...")
    result = run_backtest(decisions, profile_path=args.profile, verbose=args.verbose)
    print(f"  {result['decisions_changed']}/{result['simulated_decisions']} decisions changed")
    print(f"  Net: {result['net_improvement_bb']:+.1f} BB ({result['improvement_per_100_hands']:+.1f} bb/100)")

    print("[3/3] Generating report...")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_name = args.output or f"backtest_{timestamp}.txt"
    report = generate_report(result, output_path=output_name)

    # Save JSON
    json_output = output_name.replace(".txt", ".json")
    json_path = OUTPUT_DIR / json_output
    # Strip decision_details for JSON (too verbose)
    json_data = {k: v for k, v in result.items() if k != "decision_details"}
    json_data["recommendation"] = result["recommendation"]
    json_path.write_text(json.dumps(json_data, indent=2, default=str))
    print(f"Data saved to {json_path}")

    # Exit codes
    verdict = result["recommendation"]["verdict"]
    if verdict == "GO":
        return 0
    elif verdict == "NO_GO":
        return 2
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
