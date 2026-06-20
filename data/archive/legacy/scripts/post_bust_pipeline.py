#!/usr/bin/env python3
"""
Post-Bust Pipeline Orchestrator: Runs Phases 1→2→3 and produces
a final rebuy decision with full audit trail.

Workflow:
  Phase 1: ANALYZE   — extract data, identify leaks, quantify losses
  Phase 2: IMPROVE   — apply targeted fixes to profile (or --dry-run)
  Phase 3: BACKTEST  — replay historical hands through new code
  FINAL:   DECIDE    — produce GO/NO-GO rebuy recommendation

Usage:
    # Full pipeline (analyze → improve → backtest → decide)
    python3 scripts/post_bust_pipeline.py

    # Analyze only (no changes)
    python3 scripts/post_bust_pipeline.py --analyze-only

    # Dry-run improvement (show what would change)
    python3 scripts/post_bust_pipeline.py --dry-run

Output:
  .post-bust-reports/pipeline_YYYYMMDD_HHMMSS/
    analysis.txt/json     ← Phase 1 output
    improvements.jsonl    ← Phase 2 log
    backtest.txt/json     ← Phase 3 output
    SUMMARY.txt           ← Final decision
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUT_DIR = Path(".post-bust-reports")


def run_phase(name, cmd, description):
    """Run a pipeline phase as subprocess."""
    print(f"\n{'═' * 70}")
    print(f"  PHASE {name}: {description}")
    print(f"{'═' * 70}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"  [STDERR] {result.stderr[:500]}")
    return result.returncode


def generate_final_summary(analysis_path, improve_ok, backtest_result_path):
    """Generate final summary with rebuy decision."""

    # Load analysis — try both base path and .json/.txt extensions
    analysis_data = {}
    if analysis_path:
        for ext in ["", ".json", ".txt"]:
            candidate = Path(str(analysis_path) + ext) if ext == "" else analysis_path.with_suffix(ext) if hasattr(analysis_path, "with_suffix") else Path(str(analysis_path) + ext)
            if candidate.exists():
                try:
                    analysis_data = json.loads(candidate.read_text())
                    break
                except json.JSONDecodeError:
                    pass

    # Load backtest
    backtest_data = {}
    if backtest_result_path:
        for ext in ["", ".json", ".txt"]:
            bt_candidate = Path(str(backtest_result_path) + ext) if ext == "" else (
                Path(backtest_result_path).with_suffix(".json") if isinstance(backtest_result_path, Path) and hasattr(backtest_result_path, "with_suffix")
                else Path(str(backtest_result_path) + ".json")
            ) if ext == ".json" else Path(str(backtest_result_path) + ext)
            if bt_candidate.exists():
                try:
                    backtest_data = json.loads(bt_candidate.read_text())
                    break
                except json.JSONDecodeError:
                    pass

    # Extract key metrics
    leaks = analysis_data.get("analysis", {}).get("leaks", []) or analysis_data.get("leaks", [])
    n_high = sum(1 for l in leaks if l.get("severity") == "HIGH")
    n_medium = sum(1 for l in leaks if l.get("severity") == "MEDIUM")

    stats = analysis_data.get("stats", {})
    vpip = stats.get("vpip", 0)
    af = stats.get("af", 0)
    style = stats.get("playingStyle", {}).get("label", "?")

    rec = backtest_data.get("recommendation", {})
    verdict = rec.get("verdict", "UNKNOWN")
    confidence = rec.get("confidence", 0)
    net_bb = backtest_data.get("net_improvement_bb", 0)
    imp_per_100 = backtest_data.get("improvement_per_100_hands", 0)

    lines = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append("=" * 70)
    lines.append("POST-BUST PIPELINE — FINAL SUMMARY")
    lines.append(f"Generated: {ts}")
    lines.append("=" * 70)

    lines.append("\n── PHASE 1: ANALYSIS ──")
    lines.append(f"  Style label:     {style}")
    lines.append(f"  VPIP:            {vpip:.1%}  ({'🔴 TOO LOOSE' if vpip > 0.4 else '✅ OK' if vpip < 0.32 else '🟡 MARGINAL'})")
    lines.append(f"  AF:              {af:.2f}  ({'🔴 TOO PASSIVE' if af < 0.7 else '✅ OK' if af > 1.0 else '🟡 MARGINAL'})")
    lines.append(f"  Leaks found:     {len(leaks)} ({n_high} HIGH, {n_medium} MEDIUM)")

    lines.append("\n── PHASE 2: IMPROVEMENT ──")
    if improve_ok is not None:
        lines.append(f"  Status:          {'✅ Applied' if improve_ok else '⏭️ Skipped (--dry-run or analyze-only)'}")
    else:
        lines.append(f"  Status:          ❌ Failed (check logs)")

    lines.append("\n── PHASE 3: BACKTEST ──")
    icons = {"GO": "🟢", "CAUTION": "🟡", "NO_GO": "🔴", "NEUTRAL": "⚪"}
    lines.append(f"  Verdict:         {icons.get(verdict, '?')} {verdict}")
    lines.append(f"  Confidence:      {confidence}%")
    lines.append(f"  Net change:      {net_bb:+.1f} BB total ({imp_per_100:+.1f} bb/100)")
    lines.append(f"  Decisions tested: {backtest_data.get('simulated_decisions', '?')}")
    lines.append(f"  Decisions changed:{backtest_data.get('decisions_changed', '?')} ({backtest_data.get('change_rate', 0):.1%})")

    # Final decision
    lines.append("\n" + "=" * 70)
    lines.append("FINAL REBUY DECISION")
    lines.append("=" * 70)

    should_rebuy = False
    reason_parts = []

    if verdict == "GO" and confidence >= 70:
        should_rebuy = True
        reason_parts.append("Backtest shows significant improvement")
    elif verdict == "CAUTION" and confidence >= 60 and n_high == 0:
        should_rebuy = True
        reason_parts.append("Mild improvement, no high-severity leaks")
    elif n_high > 0 and verdict in ("NO_GO", "NEUTRAL"):
        should_rebuy = False
        reason_parts.append(f"{n_high} HIGH severity leak(s) remain unaddressed")
    elif imp_per_100 < -5:
        should_rebuy = False
        reason_parts.append("Changes make performance WORSE — revert profile")
    elif verdict == "NO_GO":
        should_rebuy = False
        reason_parts.append(rec.get("message", "Backtest failed"))
    else:
        # Edge case — let human decide
        should_rebuy = None
        reason_parts.append("Inconclusive — manual review recommended")

    if should_rebuy is True:
        decision = "✅ APPROVED FOR REBUY"
        instruction = (
            "Run: python3 -c \"from src.arena_client import ArenaClient; "
            f"c=ArenaClient(); print(c.rebuy('{COMPETITION_ID}'))\"\n"
            "Then restart bot with: python3 -m src.main --competition playground ..."
        )
    elif should_rebuy is False:
        decision = "❌ DO NOT REBUY YET"
        instruction = (
            "Recommended actions:\n"
            "  1. Review analysis report for specific leaks\n"
            "  2. Consider manual profile adjustments\n"
            "  3. Re-run pipeline after fixes\n"
            "  4. Or accept this run as a learning experience"
        )
    else:
        decision = "⚠️ MANUAL REVIEW REQUIRED"
        instruction = (
            "Review all reports in .post-bust-reports/\n"
            "Make your own judgment call based on:\n"
            "  - Leak severity and addressability\n"
            "  - Backtest improvement direction\n"
            "  - Remaining rebuys (check API for count)"
        )

    lines.append(f"\n  Decision: {decision}")
    lines.append(f"\n  Reasoning:")
    for rp in reason_parts:
        lines.append(f"    • {rp}")

    lines.append(f"\n  Next steps:")
    for line in instruction.split("\n"):
        lines.append(f"    {line}")

    lines.append(f"\n  Rebuys remaining: Check via: POST /texas/rebuy (will error if none left)")
    lines.append(f"  Profile backup:   .pvp-profile-backups/ (revert if needed)")
    lines.append("=" * 70)

    return "\n".join(lines), should_rebuy


# Competition ID used across all phases
COMPETITION_ID = "cmpy2qy65002ud9ej6b7jjq0l"


def main():
    parser = argparse.ArgumentParser(description="Post-bust pipeline orchestrator")
    parser.add_argument("--analyze-only", action="store_true", help="Only run Phase 1 (analysis)")
    parser.add_argument("--dry-run", action="store_true", help="Dry-run improvement (no changes)")
    parser.add_argument("--hands", type=int, default=None, help="Max hands to analyze")
    args = parser.parse_args()

    print("🔄 POST-BUST PIPELINE — Full Orchestrator\n")
    print("  Phase 1: ANALYZE (extract data, identify leaks)")
    print("  Phase 2: IMPROVE (apply targeted fixes)")
    print("  Phase 3: BACKTEST (replay historical decisions)")
    print("  FINAL:   DECIDE (GO / NO-GO for rebuy)\n")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"pipeline_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Analysis ──
    phase1_cmd = (
        f"python3 scripts/post_bust_analysis.py"
        + (f" --hands {args.hands}" if args.hands else "")
        + f" --output {run_dir.name}/analysis.txt"
    )
    rc1 = run_phase("1/3 ANALYZE", phase1_cmd, "Extract & classify leaks")
    analysis_path = run_dir / "analysis"

    if rc1 != 0:
        print("\n⚠️  Phase 1 found HIGH severity leaks — continuing to Phase 2 for fixes")

    # ── Phase 2: Improvement ──
    improve_ok = None
    if not args.analyze_only:
        analysis_json = run_dir / "analysis.json"
        dry_flag = "--dry-run" if args.dry_run else ""
        phase2_cmd = (
            f"python3 scripts/post_bust_improve.py"
            + f" --analysis {analysis_json}"
            + f" {dry_flag}"
        )
        rc2 = run_phase("2/3 IMPROVE", phase2_cmd, "Apply targeted profile fixes")
        improve_ok = (rc2 == 0) and not args.dry_run
    else:
        print("\n  [--analyze-only] Skipping Phase 2")

    # ── Phase 3: Backtest ──
    phase3_cmd = (
        f"python3 scripts/backtest_engine.py"
        + (f" --hands {args.hands}" if args.hands else "")
        + f" --output {run_dir.name}/backtest.txt"
    )
    rc3 = run_phase("3/3 BACKTEST", phase3_cmd, "Replay historical vs new code")
    backtest_path = run_dir / "backtest"

    # ── Final Decision ──
    print(f"\n{'═' * 70}")
    print("  GENERATING FINAL DECISION")
    print(f"{'═' * 70}")

    summary_text, should_rebuy = generate_final_summary(
        analysis_path, improve_ok, backtest_path
    )
    print(summary_text)

    # Save summary
    summary_path = run_dir / "SUMMARY.txt"
    summary_path.write_text(summary_text)
    print(f"\n  Full report saved to: {run_dir}/")

    # Copy everything to a 'latest' symlink
    latest = OUTPUT_DIR / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir)

    # Exit codes
    if should_rebuy is True:
        print("\n🎯 EXIT CODE 0: REBUY APPROVED")
        return 0
    elif should_rebuy is False:
        print("\n🛑 EXIT CODE 2: DO NOT REBUY")
        return 2
    else:
        print("\n⚠️  EXIT CODE 1: MANUAL REVIEW NEEDED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
