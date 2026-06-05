#!/usr/bin/env python3
"""Strategy Introspection Engine — analyzes results and proposes + applies changes.

This is called by the cron job AFTER each iteration completes. It:
1. Reads the iteration history
2. Analyzes statistical trends
3. Compares to top-agent benchmarks
4. Applies strategy parameter changes
5. Commits changes with rationale

Target stats for top 10 agents:
- VPIP: 95%+ (play most hands preflop)
- WTSD: 79-85% (fold weak hands to bets)
- AF: 0.60-1.08 (aggressive postflop)
- WSD: 35-40% (win rate when going to showdown)
- bluffPct: 20-38% (selective bluffing)
"""

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = PROJECT_ROOT / ".iteration-history.jsonl"
STRATEGY_PATH = PROJECT_ROOT / "strategy_profile.yaml"
POSTFLOP_PATH = PROJECT_ROOT / "src" / "postflop.py"
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"

# Target ranges for top-10 performance
TARGETS = {
    "wtsd": (0.79, 0.85),   # fold weak hands to bets
    "af": (0.60, 1.08),     # aggressive postflop
    "vpip": (0.90, 0.98),   # play most hands
    "wsd": (0.35, 0.40),    # win rate at showdown
    "bluff_pct": (0.20, 0.38),
}


def load_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    entries = []
    for line in HISTORY_PATH.read_text().strip().split("\n"):
        if line.strip():
            entries.append(json.loads(line))
    return entries


def load_tracking() -> dict:
    if TRACKING_PATH.exists():
        return json.loads(TRACKING_PATH.read_text())
    return {"iteration": 0, "best_score": 0}


def load_strategy() -> str:
    return STRATEGY_PATH.read_text()


def save_strategy(content: str) -> None:
    STRATEGY_PATH.write_text(content)


def git_commit(message: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], cwd=PROJECT_ROOT, capture_output=True, timeout=10)
        subprocess.run(
            ["git", "commit", "-m", message, "--allow-empty"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            timeout=10,
        )
    except Exception as e:
        print(f"Git commit failed (non-fatal): {e}")


def analyze_trends(history: list[dict]) -> dict:
    """Analyze statistical trends across iterations."""
    if len(history) < 2:
        return {"trend": "insufficient_data"}

    recent = history[-3:]  # Last 3 iterations
    scores = [e.get("score", 0) for e in recent]
    wtsds = [e.get("wtsd", 0) for e in recent]
    afs = [e.get("af", 0) for e in recent]
    vpips = [e.get("vpip", 0) for e in recent]

    return {
        "score_trend": "improving" if scores[-1] > scores[0] else "declining",
        "avg_score": sum(scores) / len(scores),
        "avg_wtsd": sum(wtsds) / len(wtsds),
        "avg_af": sum(afs) / len(afs),
        "avg_vpip": sum(vpips) / len(vpips),
        "latest": history[-1],
    }


def diagnose_issues(latest: dict) -> list[str]:
    """Diagnose what's wrong with the latest iteration's stats."""
    issues = []

    wtsd = latest.get("wtsd") or 0
    af = latest.get("af") or 0.0
    vpip = latest.get("vpip") or 0
    wsd = latest.get("wsd") or 0
    bluff = latest.get("bluff_pct") or 0

    if wtsd > TARGETS["wtsd"][1]:
        issues.append(f"WTSD too high ({wtsd:.1%} > {TARGETS['wtsd'][1]:.0%}) — fold more weak/medium hands to bets")
    elif wtsd < TARGETS["wtsd"][0]:
        issues.append(f"WTSD too low ({wtsd:.1%} < {TARGETS['wtsd'][0]:.0%}) — calling down too little, missing value")

    if af < TARGETS["af"][0]:
        issues.append(f"AF too low ({af:.2f} < {TARGETS['af'][0]:.2f}) — bet/raise more with strong hands")
    elif af > TARGETS["af"][1]:
        issues.append(f"AF too high ({af:.2f} > {TARGETS['af'][1]:.2f}) — too aggressive, getting picked off")

    if vpip < TARGETS["vpip"][0]:
        issues.append(f"VPIP too low ({vpip:.1%} < {TARGETS['vpip'][0]:.0%}) — play more hands preflop")

    if wsd < TARGETS["wsd"][0]:
        issues.append(f"WSD too low ({wsd:.1%} < {TARGETS['wsd'][0]:.0%}) — going to showdown with worse hands")

    if bluff < TARGETS["bluff_pct"][0]:
        issues.append(f"Bluff too low ({bluff:.1%} < {TARGETS['bluff_pct'][0]:.0%}) — add selective bluffs")

    return issues


def apply_strategy_fix(issues: list[str], strategy: str, latest: dict) -> tuple[str, list[str]]:
    """Apply fixes to strategy_profile.yaml based on diagnosed issues.

    CRITICAL INSIGHT from iteration history (Steel Viper 1: +243 with ct=0.35,
    Granite Viper 3: +39 with ct=0.59): RAISING call_threshold KILLS score.
    Never raise call_threshold above 0.40. Lowering it improves results.
    """
    changes = []
    score = latest.get("score", 0)

    for issue in issues:
        if "WTSD too high" in issue:
            # DO NOT raise call_threshold — historical proof this kills score.
            # DO NOT lower bluff freq if bluff is also too low — that's contradictory.
            # High WTSD (80-100%) is mostly correct vs calling stations.
            # Instead, accept high WTSD or slightly lower call_threshold_facing only.
            old_call_f = re.search(r"call_threshold_facing:\s*([\d.]+)", strategy)
            if old_call_f:
                cur = float(old_call_f.group(1))
                new = min(cur + 0.02, 0.35)  # Fold slightly more facing bets (not calling!)
                strategy = strategy.replace(f"call_threshold_facing: {old_call_f.group(1)}", f"call_threshold_facing: {new}")
                changes.append(f"call_threshold_facing: {cur} → {new} (fold more to bets to trim WTSD)")

        elif "WTSD too low" in issue:
            # Decrease call thresholds so we call more — this is CORRECT
            # V15 FIX: Lowered floor from 0.18→0.10 (old floor was HIGHER than typical
            # values, causing the threshold to INCREASE when we tried to DECREASE it!)
            old_call = re.search(r"call_threshold:\s*([\d.]+)", strategy)
            if old_call:
                cur = float(old_call.group(1))
                new = max(cur - 0.03, 0.10)  # V15: floor 0.10 (was 0.18 — BUGFIX)
                strategy = strategy.replace(f"call_threshold: {old_call.group(1)}", f"call_threshold: {new}")
                changes.append(f"call_threshold: {cur} → {new} (call more hands down)")

            old_call_f = re.search(r"call_threshold_facing:\s*([\d.]+)", strategy)
            if old_call_f:
                cur = float(old_call_f.group(1))
                new = max(cur - 0.03, 0.08)  # V15: floor 0.08 (was 0.15 — BUGFIX)
                strategy = strategy.replace(f"call_threshold_facing: {old_call_f.group(1)}", f"call_threshold_facing: {new}")
                changes.append(f"call_threshold_facing: {cur} → {new} (call more facing bets)")

        elif "AF too low" in issue:
            # V14 FIX: Increase aggression using LIVE parameters (not dead raise_thresholds)
            # 1. Increase bluff frequency
            old_bluff = re.search(r"base_prob_heads_up:\s*([\d.]+)", strategy)
            if old_bluff:
                cur = float(old_bluff.group(1))
                new = min(cur + 0.02, 0.20)  # V14: cap at 20% (vs stations, more is -EV)
                strategy = strategy.replace(f"base_prob_heads_up: {old_bluff.group(1)}", f"base_prob_heads_up: {new}")
                changes.append(f"base_prob_heads_up: {cur} → {new} (more bluffs to raise AF)")

            # 2. Increase river overbet threshold (more aggressive sizing)
            old_overbet = re.search(r"river_overbet_min_ehs:\s*([\d.]+)", strategy)
            if old_overbet:
                cur = float(old_overbet.group(1))
                new = max(cur - 0.05, 0.55)
                strategy = strategy.replace(f"river_overbet_min_ehs: {old_overbet.group(1)}", f"river_overbet_min_ehs: {new}")
                changes.append(f"river_overbet_min_ehs: {cur} → {new} (overbet more rivers)")

        elif "AF too high" in issue:
            # V14 FIX: Previously adjusted dead params (raise_threshold_no_bet/facing)
            # that were NOT wired into postflop.py decision logic. Now adjust
            # parameters that actually work:
            # 1. base_prob_heads_up (bluff frequency) — directly affects AF
            # 2. value_bet_threshold (more value bets dilute bluff ratio)
            old_bluff = re.search(r"base_prob_heads_up:\s*([\d.]+)", strategy)
            if old_bluff:
                cur = float(old_bluff.group(1))
                new = max(cur - 0.02, 0.06)  # V14: floor at 6% (some bluffs needed for balance)
                strategy = strategy.replace(f"base_prob_heads_up: {old_bluff.group(1)}", f"base_prob_heads_up: {new}")
                changes.append(f"base_prob_heads_up: {cur} → {new} (reduce bluffs to lower AF)")

            # Also increase value bet threshold slightly to shift from bluffs to value
            old_vbt = re.search(r"value_bet_threshold:\s*([\d.]+)", strategy)
            if old_vbt:
                cur = float(old_vbt.group(1))
                new = max(cur - 0.02, 0.45)  # Value bet wider = more value raises
                strategy = strategy.replace(f"value_bet_threshold: {old_vbt.group(1)}", f"value_bet_threshold: {new}")
                changes.append(f"value_bet_threshold: {cur} → {new} (value bet wider to improve AF quality)")

        elif "VPIP too low" in issue:
            # Lower preflop play thresholds
            old_pfr = re.search(r"pfr_threshold:\s*([\d.]+)", strategy)
            if old_pfr:
                cur = float(old_pfr.group(1))
                new = max(cur - 0.03, 0.15)
                strategy = strategy.replace(f"pfr_threshold: {old_pfr.group(1)}", f"pfr_threshold: {new}")
                changes.append(f"pfr_threshold: {cur} → {new} (play more preflop)")

        elif "WSD too low" in issue:
            # We're going to showdown with weak hands — but DON'T raise call_threshold!
            # Historical proof: raising ct kills score. Instead, tighten slightly
            # by reducing bluff frequency (show up with stronger range at SD).
            old_bluff = re.search(r"base_prob_heads_up:\s*([\d.]+)", strategy)
            if old_bluff:
                cur = float(old_bluff.group(1))
                new = max(cur - 0.02, 0.08)
                strategy = strategy.replace(f"base_prob_heads_up: {old_bluff.group(1)}", f"base_prob_heads_up: {new}")
                changes.append(f"base_prob_heads_up: {cur} → {new} (tighten range to boost WSD)")

        elif "Bluff too low" in issue:
            # V13: CONSERVATIVE bluff increase vs calling stations.
            # Stations call with any pair, so pure bluffs have very low fold equity.
            # Target bluff% (20-38%) should come from SEMI-BLUFFS (draws), not pure bluffs.
            # Never raise base_prob above 0.20 vs stations (was 0.45 cap).
            old_base = re.search(r"base_prob_heads_up:\s*([\d.]+)", strategy)
            if old_base:
                cur = float(old_base.group(1))
                new = min(cur + 0.03, 0.20)  # V13: much lower cap (was 0.45)
                strategy = strategy.replace(f"base_prob_heads_up: {old_base.group(1)}", f"base_prob_heads_up: {new}")
                changes.append(f"base_prob_heads_up: {cur} → {new} (modest bluff bump vs station)")

            # Smaller scare card increase
            old_scare = re.search(r"scare_card_freq:\s*([\d.]+)", strategy)
            if old_scare:
                cur = float(old_scare.group(1))
                new = min(cur + 0.04, 0.25)  # V13: lower cap (was 0.50)
                strategy = strategy.replace(f"scare_card_freq: {old_scare.group(1)}", f"scare_card_freq: {new}")
                changes.append(f"scare_card_freq: {cur} → {new} (slightly more scare card bluffs)")

            # Modest river boost only
            old_river = re.search(r"river_boost:\s*([\d.]+)", strategy)
            if old_river:
                cur = float(old_river.group(1))
                new = min(cur + 0.08, 1.3)  # V13: lower cap (was 2.0)
                strategy = strategy.replace(f"river_boost: {old_river.group(1)}", f"river_boost: {new}")
                changes.append(f"river_boost: {cur} → {new} (modest river bluff increase)")

    return strategy, changes


def apply_strategic_pivot(tracking: dict, history: list[dict]) -> list[str]:
    """If we've been stuck for 3+ iterations, consider a strategic pivot.

    CRITICAL: Never raise call_threshold in a pivot. Historical proof shows
    raising ct = lower score. Instead, try different strategy dimensions.
    """
    if len(history) < 4:
        return []

    recent_scores = [e.get("score", 0) for e in history[-3:]]
    best = tracking.get("best_score", 0)

    # All recent scores below best → stuck in local maximum
    if all(s < best for s in recent_scores):
        changes = []
        strategy = load_strategy()
        # Try more dramatic changes — but NEVER raise call_threshold (historical proof: raising ct = lower score)
        if recent_scores[-1] < best * 0.8:
            print("STRATEGIC PIVOT: Scores well below best. Trying approach: LOWER call_threshold + wider value.")

            # V15 FIX: LOWER call_threshold (opposite of old behavior that raised ct!)
            # Historical proof: Steel Viper 1 (+243) had very low ct; Granite Viper 3 (+39) had high ct.
            # Floor lowered to 0.08 (was 0.18 — which was HIGHER than current values!)
            old_call = re.search(r"call_threshold:\s*([\d.]+)", strategy)
            if old_call:
                cur = float(old_call.group(1))
                new = max(cur - 0.05, 0.08)  # V15: floor 0.08 (was 0.18 — BUGFIX)
                strategy = strategy.replace(f"call_threshold: {old_call.group(1)}", f"call_threshold: {new}")
                changes.append(f"STRATEGIC PIVOT: call_threshold: {cur} → {new} (CALL DOWN WIDER)")

            # Widen jam threshold for more aggressive value extraction
            old_jam = re.search(r"jam_threshold_spr3:\s*([\d.]+)", strategy)
            if old_jam:
                cur = float(old_jam.group(1))
                new = max(cur - 0.05, 0.35)
                strategy = strategy.replace(f"jam_threshold_spr3: {old_jam.group(1)}", f"jam_threshold_spr3: {new}")
                changes.append(f"STRATEGIC PIVOT: jam_threshold_spr3: {cur} → {new} (jam more hands)")

        save_strategy(strategy)
        return changes

    return []


def main():
    history = load_history()
    tracking = load_tracking()

    if not history:
        print("No iteration history yet. First iteration will establish baseline.")
        return

    latest = history[-1]
    print(f"Latest iteration: #{latest.get('iteration', '?')} — {latest.get('agent_name', '?')}")
    print(f"  Score: {latest.get('score', 0):.1f} adj bb/100")
    vpip = latest.get('vpip') or 0
    af = latest.get('af') or 0.0
    wtsd = latest.get('wtsd') or 0
    wsd = latest.get('wsd') or 0
    print(f"  Stats: VPIP={vpip:.1%} AF={af:.2f} "
          f"WTSD={wtsd:.1%} WSD={wsd:.1%}")

    # Diagnose issues
    issues = diagnose_issues(latest)
    if not issues:
        print("\nNo major issues detected. Stats within target ranges.")
        # Still commit for tracking
        git_commit(f"introspect: iter #{latest.get('iteration')} — stats in range, no changes")
        return

    print(f"\nDiagnosed {len(issues)} issue(s):")
    for i, issue in enumerate(issues, 1):
        print(f"  {i}. {issue}")

    # Apply parameter fixes
    strategy = load_strategy()
    new_strategy, changes = apply_strategy_fix(issues, strategy, latest)

    if changes:
        save_strategy(new_strategy)
        print(f"\nApplied {len(changes)} parameter change(s):")
        for c in changes:
            print(f"  • {c}")
        git_commit(f"introspect: iter #{latest.get('iteration')} — {', '.join(changes)}")
    else:
        print("\nNo parameter changes applied.")

    # Check for strategic pivot
    pivot_changes = apply_strategic_pivot(tracking, history)
    if pivot_changes:
        print(f"\nStrategic pivot applied:")
        for c in pivot_changes:
            print(f"  • {c}")
        git_commit(f"pivot: iter #{latest.get('iteration')} — {', '.join(pivot_changes)}")

    # Output summary for cron
    all_changes = changes + pivot_changes
    if all_changes:
        print(f"\nINTROSPECTION: {len(all_changes)} change(s) applied: {'; '.join(all_changes)}")
    else:
        print("\nINTROSPECTION: No changes needed")


if __name__ == "__main__":
    main()
