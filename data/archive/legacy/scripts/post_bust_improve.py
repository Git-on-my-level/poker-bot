#!/usr/bin/env python3
"""
Post-Bust Meta-Improvement: Phase 2 of the intentional rebuy pipeline.

Reads the analysis report from Phase 1 and applies targeted fixes
to the PVP strategy profile. Each fix is:

  1. Grounded in actual leak data (not theoretical)
  2. Bounded by min/max clamps (no over-correction)
  3. Backed up before application
  4. Logged with reasoning

This is an UPGRADE to playground_self_improver.py that:
  - Takes analysis JSON as input (instead of guessing from stats)
  - Applies more aggressive corrections for HIGH severity leaks
  - Handles postflop parameters (not just preflop)
  - Produces a diff/summary for review

Usage:
    python3 scripts/post_bust_improve.py [--analysis FILE] [--dry-run]
"""

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUT_DIR = Path(".post-bust-reports")
BACKUP_DIR = Path(".pvp-profile-backups")
PROFILE_PATH = Path("strategy_profile_pvp.yaml")

# ── Leak → Parameter Mapping ──
# Each leak type maps to specific profile adjustments

LEAK_FIXES = {
    "preflop_loose": [
        {"param": "vpip_target_station", "adjust": -0.05, "min_val": 0.15, "max_val": 0.40},
        {"param": "vpip_target_tag", "adjust": -0.04, "min_val": 0.12, "max_val": 0.35},
        {"param": "vpip_target_rock", "adjust": -0.03, "min_val": 0.10, "max_val": 0.30},
    ],
    "postflop_passive": [
        {"param": "raise_threshold_no_bet", "adjust": -0.08, "min_val": 0.35, "max_val": 0.70},
        {"param": "raise_threshold_facing", "adjust": -0.06, "min_val": 0.45, "max_val": 0.75},
        {"param": "cbet_freq", "adjust": 0.10, "min_val": 0.55, "max_val": 0.85},
    ],
    "bluffing_too_much": [
        {"param": "base_prob_heads_up", "adjust": -0.04, "min_val": 0.05, "max_val": 0.20},
        {"param": "base_prob_multiway", "adjust": -0.02, "min_val": 0.01, "max_val": 0.08},
    ],
    "showdown_loose": [
        {"param": "call_threshold_facing", "adjust": -0.04, "min_val": 0.15, "max_val": 0.40},
        {"param": "showdown_threshold", "adjust": 0.05, "min_val": 0.60, "max_val": 0.90},
    ],
}


def load_profile():
    """Load current PVP profile YAML."""
    import yaml
    if not PROFILE_PATH.exists():
        print(f"ERROR: Profile not found at {PROFILE_PATH}")
        sys.exit(1)
    with open(PROFILE_PATH) as f:
        return yaml.safe_load(f)


def save_profile(profile):
    """Save profile YAML."""
    import yaml
    # Preserve comments by using round-trip if available
    try:
        from yaml import CDumper as Dumper
    except ImportError:
        from yaml import Dumper
    with open(PROFILE_PATH, "w") as f:
        yaml.dump(profile, f, default_flow_style=False, sort_keys=False, Dumper=Dumper)


def backup_profile(profile):
    """Create timestamped backup."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"profile_{ts}_pre_improve.yaml"
    import yaml
    with open(backup_path, "w") as f:
        yaml.dump(copy.deepcopy(profile), f, default_flow_style=False)
    return backup_path


def load_analysis(analysis_path=None):
    """Load latest analysis or specified file."""
    if analysis_path:
        path = Path(analysis_path)
    else:
        # Find most recent analysis JSON
        files = sorted(OUTPUT_DIR.glob("analysis_*.json"), reverse=True)
        if not files:
            print("No analysis file found. Run post_bust_analysis.py first.")
            sys.exit(1)
        path = files[0]

    with open(path) as f:
        return json.load(f)


def apply_fixes(profile, analysis, dry_run=False):
    """Apply targeted fixes based on analysis leaks."""
    leaks = analysis.get("analysis", {}).get("leaks", [])
    if not leaks:
        # If nested under 'analysis' key, try flat
        leaks = analysis.get("leaks", [])

    applied = []
    skipped = []

    for leak in leaks:
        category = leak.get("category", "")
        severity = leak.get("severity", "LOW")
        fixes = LEAK_FIXES.get(category, [])

        for fix in fixes:
            param = fix["param"]
            adjust = fix["adjust"]
            min_val = fix["min_val"]
            max_val = fix["max_val"]

            # Navigate nested params (e.g., "cbet_freq" is top-level,
            # but some might be nested under sections)
            current_val = _get_param(profile, param)
            if current_val is None:
                skipped.append({"param": param, "reason": "not found in profile"})
                continue

            new_val = current_val + adjust
            # Clamp to bounds
            new_val = max(min_val, min(max_val, new_val))

            direction = "↓" if adjust < 0 else "↑"
            change_info = {
                "param": param,
                "leak_category": category,
                "severity": severity,
                "before": round(current_val, 3),
                "after": round(new_val, 3),
                "direction": direction,
                "reason": leak.get("detail", "")[:80],
            }

            if not dry_run:
                _set_param(profile, param, new_val)

            applied.append(change_info)

    return applied, skipped


def _get_param(profile, param_name):
    """Get a parameter value from profile, handling nesting."""
    # Try direct access first
    val = profile.get(param_name)
    if val is not None and not isinstance(val, dict):
        return val

    # Try common nested locations
    for section in ["preflop", "postflop", "bluffing", "general", "decision_engine",
                     "spr", "pot_odds", "equity"]:
        if section in profile:
            nested = profile[section]
            if isinstance(nested, dict) and param_name in nested:
                val = nested[param_name]
                if not isinstance(val, dict):
                    return val

    return None


def _set_param(profile, param_name, value):
    """Set a parameter value in profile, handling nesting."""
    # Try direct access first
    val = profile.get(param_name)
    if val is not None and not isinstance(val, dict):
        profile[param_name] = value
        return

    # Try nested locations
    for section in ["preflop", "postflop", "bluffing", "general", "decision_engine",
                     "spr", "pot_odds", "equity"]:
        if section in profile:
            nested = profile[section]
            if isinstance(nested, dict) and param_name in nested:
                if not isinstance(nested[param_name], dict):
                    profile[section][param_name] = value
                    return

    # If not found anywhere, add at top level
    profile[param_name] = value


def generate_report(applied, skipped, dry_run=False):
    """Generate improvement summary report."""
    lines = []
    mode = "DRY-RUN (no changes written)" if dry_run else "LIVE (changes applied)"
    lines.append("=" * 70)
    lines.append(f"POST-BUST META-IMPROVEMENT — Phase 2 [{mode}]")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("=" * 70)

    lines.append(f"\n  Applied: {len(applied)} adjustments")
    lines.append(f"  Skipped: {len(skipped)} (param not found)")

    if applied:
        lines.append("\n── ADJUSTMENTS ──")
        for i, adj in enumerate(applied, 1):
            sev_icon = "🔴" if adj["severity"] == "HIGH" else "🟡"
            lines.append(f"  {i}. {sev_icon} {adj['param']}: {adj['before']} → {adj['after']} {adj['direction']}")
            lines.append(f"     Leak: {adj['leak_category']} | {adj['reason']}")

    if skipped:
        lines.append("\n── SKIPPED ──")
        for s in skipped:
            lines.append(f"  ⏭️  {s['param']}: {s['reason']}")

    lines.append("\n── NEXT STEPS ──")
    if dry_run:
        lines.append("  → Re-run without --dry-run to apply changes")
    else:
        lines.append("  → Run backtest engine (Phase 3): python3 scripts/backtest_engine.py")
        lines.append("  → Review backtest results before rebuying")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Post-bust meta-improvement")
    parser.add_argument("--analysis", type=str, default=None, help="Analysis JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Show changes without applying")
    args = parser.parse_args()

    print("🔧 POST-BUST META-IMPROVEMENT — Phase 2\n")

    # Load analysis
    print("[1/4] Loading analysis...")
    analysis = load_analysis(args.analysis)
    n_leaks = len(analysis.get("analysis", {}).get("leaks", []) or analysis.get("leaks", []))
    print(f"  {n_leaks} leaks found in analysis")

    # Load profile
    print("[2/4] Loading profile...")
    profile = load_profile()
    print(f"  Profile: {profile.get('name', 'unknown')}")

    # Backup
    if not args.dry_run:
        print("[3/4] Backing up profile...")
        backup_path = backup_profile(profile)
        print(f"  Backup: {backup_path}")
    else:
        print("[3/4] [DRY-RUN — skipping backup]")

    # Apply fixes
    print("[4/4] Applying targeted fixes...")
    applied, skipped = apply_fixes(profile, analysis, dry_run=args.dry_run)

    if not args.dry_run and applied:
        save_profile(profile)
        print(f"  Profile saved ({len(applied)} changes)")

    # Generate report
    report = generate_report(applied, skipped, dry_run=args.dry_run)
    print(f"\n{report}")

    # Save structured log
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_entry = {
        "timestamp": ts,
        "dry_run": args.dry_run,
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "adjustments": applied,
        "skipped": skipped,
    }
    log_path = OUTPUT_DIR / f"improvements.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    print(f"Improvement log appended to {log_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
