#!/usr/bin/env python3
"""
Pre-Deploy Strategy Validation Gate
====================================

Runs the full 3-tier regression suite BEFORE any strategy change hits production.
Called by self-improve cron before promoting new strategy parameters.

Exit codes:
  0 = ALL PASS — safe to deploy
  1 = TIER 1 FAIL — metric bounds violated (strategy is broken)
  2 = TIER 2 FAIL — pinned hand regressions (critical hands broken)
  3 = TIER 3 FAIL — massive divergence (>40%) from baseline
  4 = RUNTIME ERROR — test infrastructure failure

Usage:
  python scripts/pre_deploy_gate.py              # run full suite
  python scripts/pre_deploy_gate.py --tier 1     # run only tier 1
  python scripts/pre_deploy_gate.py --json        # JSON output for cron consumption
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Bootstrap
_BOT_ROOT = Path(__file__).resolve().parent.parent
if str(_BOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOT_ROOT))

# Import test suite
from tests.test_strategy_regression import (
    Tier1MetricBoundsTest,
    Tier2PinnedHandsTest,
    Tier3ShadowModeTest,
)


def run_tier(tier_class, name: str) -> dict:
    """Run a single tier, return result dict."""
    instance = tier_class()
    t0 = time.monotonic()

    # Find the test method
    method_name = None
    for attr in dir(instance):
        if attr.startswith("test_"):
            method_name = attr
            break
    if not method_name:
        return {"tier": name, "status": "ERROR", "elapsed_s": 0,
                "error": f"No test_ method found on {tier_class.__name__}"}

    method = getattr(instance, method_name)
    try:
        method()
        elapsed = time.monotonic() - t0
        return {"tier": name, "status": "PASS", "elapsed_s": round(elapsed, 2)}
    except AssertionError as e:
        elapsed = time.monotonic() - t0
        return {"tier": name, "status": "FAIL", "elapsed_s": round(elapsed, 2),
                "error": str(e)}
    except Exception as e:
        elapsed = time.monotonic() - t0
        return {"tier": name, "status": "ERROR", "elapsed_s": round(elapsed, 2),
                "error": f"{type(e).__name__}: {e}"}


def main():
    parser = argparse.ArgumentParser(description="Pre-deploy strategy validation gate")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3],
                        help="Run only this tier (default: all)")
    parser.add_argument("--json", action="store_true",
                        help="Output results as JSON")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).isoformat()
    results = []
    exit_code = 0

    tiers = [
        (1, Tier1MetricBoundsTest, "Metric Bounds"),
        (2, Tier2PinnedHandsTest, "Pinned Hands"),
        (3, Tier3ShadowModeTest, "Shadow Mode"),
    ]

    for num, cls, name in tiers:
        if args.tier and args.tier != num:
            continue
        result = run_tier(cls, name)
        results.append(result)

        if result["status"] == "FAIL":
            exit_code = max(exit_code, num)  # T1=1, T2=2, T3=3
        elif result["status"] == "ERROR":
            exit_code = 4

    summary = {
        "timestamp": ts,
        "overall": "PASS" if exit_code == 0 else "BLOCK",
        "exit_code": exit_code,
        "tiers_run": len(results),
        "results": results,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        status_icon = "✅" if exit_code == 0 else "🚫"
        print(f"\n{status_icon} Pre-Deploy Gate — {summary['overall']} "
              f"(exit={exit_code}) [{ts}]")
        for r in results:
            icon = {"PASS": "✅", "FAIL": "❌", "ERROR": "💥"}.get(r["status"], "❓")
            print(f"  {icon} {r['tier']}: {r['status']} ({r['elapsed_s']}s)")
            if r.get("error"):
                print(f"     └─ {r['error'][:120]}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
