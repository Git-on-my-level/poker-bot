#!/usr/bin/env python3
"""Promotion-readiness gate: shadow→enforce deterministic CI gate.

Scans shadow evidence in data/safety_guard/, requires explicit source
provenance on all evidence, and reports GO/NO_GO based on deterministic
criteria. The active Playground competition ID is resolved from:
  1. --competition-id CLI flag (explicit)
  2. data/arena_monitor_latest.json (live config)
  3. Most frequent competition_id in runtime evidence (inference)

Usage:
    python3 scripts/run_promotion_gate.py                        # full gate
    python3 scripts/run_promotion_gate.py --json                 # JSON to stdout
    python3 scripts/run_promotion_gate.py --evidence-dir DIR     # custom dir
    python3 scripts/run_promotion_gate.py --min-samples N        # override default 100
    python3 scripts/run_promotion_gate.py --competition-id CID  # explicit competition
"""
from __future__ import annotations

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

from src.safety_harness.promotion_gate import (
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_MIN_CLEAN_SAMPLES,
    PromotionGate,
)


def _parse_args(argv: list[str]) -> dict[str, object]:
    evidence_dir = str(DEFAULT_EVIDENCE_DIR)
    min_samples = DEFAULT_MIN_CLEAN_SAMPLES
    json_flag = False
    competition_id: str | None = None

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--json",):
            json_flag = True
        elif arg in ("--evidence-dir",) and i + 1 < len(argv):
            i += 1
            evidence_dir = argv[i]
        elif arg in ("--min-samples",) and i + 1 < len(argv):
            i += 1
            min_samples = int(argv[i])
        elif arg in ("--competition-id",) and i + 1 < len(argv):
            i += 1
            competition_id = argv[i]
        i += 1

    return {
        "evidence_dir": evidence_dir,
        "min_samples": min_samples,
        "json": json_flag,
        "competition_id": competition_id,
    }


def main() -> int:
    opts = _parse_args(sys.argv[1:])
    evidence_dir = opts["evidence_dir"]
    min_samples = int(opts["min_samples"])
    json_flag = bool(opts["json"])
    competition_id: str | None = opts.get("competition_id")  # type: ignore[assignment]

    gate = PromotionGate(
        evidence_dir=evidence_dir,
        min_clean_samples=min_samples,
        project_root=ROOT_DIR,
        competition_id=competition_id,
    )
    report = gate.assess()

    if json_flag:
        print(json.dumps(
            {
                "go": report.go,
                "reason": report.reason,
                "gate": report.gate,
                "timestamp": report.timestamp,
                "evidence_dir": report.evidence_dir,
                "min_clean_samples": report.min_clean_samples,
                "total_evidence_files": report.total_evidence_files,
                "non_shadow_files": report.non_shadow_files,
                "non_runtime_files": report.non_runtime_files,
                "untagged_files": report.untagged_files,
                "parsed_shadow_files": report.parsed_shadow_files,
                "parse_failures": report.parse_failures,
                "missing_context_files": report.missing_context_files,
                "shadow_accepted": report.shadow_accepted,
                "shadow_rejected": report.shadow_rejected,
                "active_competition_id": report.active_competition_id,
                "active_table_id": report.active_table_id,
                "canonical_gate_passed": report.canonical_gate_passed,
                "canonical_gate_exit_code": report.canonical_gate_exit_code,
                "checks": report.checks,
                "content_sha256": report.content_sha256,
            },
            sort_keys=True, indent=2,
        ))
    else:
        status = "GO" if report.go else "NO_GO"
        print(f"Promotion Readiness Gate: {status}")
        print(f"  Reason:                {report.reason}")
        print(f"  Total evidence files:  {report.total_evidence_files}")
        print(f"  Non-shadow excluded:   {report.non_shadow_files}")
        print(f"  Non-runtime excluded:  {report.non_runtime_files}")
        print(f"  Shadow parsed:         {report.parsed_shadow_files}")
        print(f"  Shadow accepted:       {report.shadow_accepted}")
        print(f"  Shadow rejected:       {report.shadow_rejected}")
        print(f"  Parse failures:        {report.parse_failures}")
        print(f"  Missing context:       {report.missing_context_files}")
        print(f"  Active competition:    {report.active_competition_id}")
        print(f"  Active table:          {report.active_table_id}")
        print(f"  Canonical gate:        {'PASSED' if report.canonical_gate_passed else 'FAILED'}")
        for c in report.checks:
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"  [{mark}] {c['name']}: {c['detail']}")

    return 0 if report.go else 1


if __name__ == "__main__":
    sys.exit(main())
