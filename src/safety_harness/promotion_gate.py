"""Deterministic promotion-readiness gate: shadow→enforce.

Reads data/safety_guard/ structured evidence for the active Playground run
and reports GO only if all conditions are met:
  - Configurable minimum clean shadow samples (default 100 accepted real actions)
  - Zero shadow rejections
  - No missing real context/bounds (required fields present/non-empty)
  - No runtime guard persistence failures
  - Canonical offline safety gate passes
  - Runtime provenance: only source='runtime' evidence counted; untagged
    active-competition files trigger NO_GO (fail closed)

This module is read-only: it never mutates live data, enables enforce mode,
alters admission, or interacts with Arena.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_EVIDENCE_DIR = Path("data/safety_guard")
DEFAULT_MIN_CLEAN_SAMPLES = 100
GATE_SCRIPT = "scripts/run_decision_safety_gate.py"
LIVE_MONITOR_PATH = Path("data/arena_monitor_latest.json")


@dataclass
class PromotionReport:
    """Structured output of the promotion-readiness gate scan."""

    gate: str = "promotion-readiness"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    go: bool = False
    reason: str = ""
    evidence_dir: str = str(DEFAULT_EVIDENCE_DIR)
    min_clean_samples: int = DEFAULT_MIN_CLEAN_SAMPLES
    total_evidence_files: int = 0
    non_shadow_files: int = 0
    non_runtime_files: int = 0
    untagged_files: int = 0
    parsed_shadow_files: int = 0
    parse_failures: int = 0
    missing_context_files: int = 0
    shadow_accepted: int = 0
    shadow_rejected: int = 0
    active_competition_id: str = ""
    active_table_id: str = ""
    canonical_gate_passed: bool = False
    canonical_gate_exit_code: int = -1
    checks: List[Dict[str, Any]] = field(default_factory=list)
    content_sha256: str = ""


_REQUIRED_FIELDS = frozenset({
    "table_id", "hand_id", "street", "action", "accepted",
    "legal_actions", "min_amount", "max_amount",
    "my_stack", "to_call", "pot", "bb",
    "competition_id", "position", "num_players",
})


def _parse_evidence_file(filepath: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(filepath.read_text())
        if not isinstance(data, dict):
            return None
        return data
    except (json.JSONDecodeError, OSError):
        return None


def _check_context_bounds(evidence: Dict[str, Any]) -> bool:
    for field in _REQUIRED_FIELDS:
        if field not in evidence:
            return False
    table_id = evidence.get("table_id", "")
    if not table_id:
        return False
    competition_id = evidence.get("competition_id", "")
    if not competition_id:
        return False
    if not evidence.get("legal_actions"):
        return False
    return True


def _find_active_playground_run(real_evidence: List[Dict[str, Any]]) -> tuple[str, str]:
    if not real_evidence:
        return "", ""
    comp_counts: Dict[str, int] = {}
    table_counts: Dict[str, int] = {}
    for ev in real_evidence:
        cid = ev.get("competition_id", "")
        tid = ev.get("table_id", "")
        if cid:
            comp_counts[cid] = comp_counts.get(cid, 0) + 1
        if tid:
            table_counts[tid] = table_counts.get(tid, 0) + 1
    active_comp = max(comp_counts, key=comp_counts.get) if comp_counts else ""
    active_table = max(table_counts, key=table_counts.get) if table_counts else ""
    return active_comp, active_table


def _load_live_competition_id(project_root: str | Path) -> str:
    monitor_path = Path(project_root) / LIVE_MONITOR_PATH
    try:
        data = json.loads(monitor_path.read_text())
    except (json.JSONDecodeError, OSError):
        return ""
    playground = data.get("playground_s7", {})
    return playground.get("id", "")


class PromotionGate:
    """Read-only scanner for promotion readiness.

    Scans data/safety_guard/ evidence, requires explicit source provenance
    ('runtime' vs 'test'), and reports GO/NO_GO based on deterministic criteria.
    Untagged evidence matching the active competition triggers NO_GO (fail closed).
    """

    def __init__(
        self,
        evidence_dir: str | Path = DEFAULT_EVIDENCE_DIR,
        min_clean_samples: int = DEFAULT_MIN_CLEAN_SAMPLES,
        project_root: Optional[str] = None,
        competition_id: Optional[str] = None,
    ) -> None:
        self._evidence_dir = Path(evidence_dir)
        self._min_clean_samples = min_clean_samples
        self._project_root = project_root or os.getcwd()
        self._competition_id = competition_id

    def _check_canonical_gate(self) -> tuple[bool, int]:
        script_path = os.path.join(self._project_root, GATE_SCRIPT)
        try:
            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                cwd=self._project_root,
                timeout=120,
            )
            return result.returncode == 0, result.returncode
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return False, -1

    def assess(self) -> PromotionReport:
        report = PromotionReport(
            evidence_dir=str(self._evidence_dir),
            min_clean_samples=self._min_clean_samples,
        )

        evidence_files = sorted(self._evidence_dir.glob("guard_*.json"))
        report.total_evidence_files = len(evidence_files)

        runtime_shadow: List[Dict[str, Any]] = []
        runtime_real: List[Dict[str, Any]] = []
        untagged_shadow: List[Dict[str, Any]] = []

        for fp in evidence_files:
            data = _parse_evidence_file(fp)
            if data is None:
                report.parse_failures += 1
                continue

            mode = data.get("mode", "")
            if mode != "shadow":
                report.non_shadow_files += 1
                continue

            report.parsed_shadow_files += 1

            source = data.get("source", "")
            if source == "test":
                report.non_runtime_files += 1
                continue
            if source != "runtime":
                untagged_shadow.append(data)
                continue

            if not _check_context_bounds(data):
                report.missing_context_files += 1

            runtime_shadow.append(data)

            if data.get("accepted") is True:
                report.shadow_accepted += 1
                runtime_real.append(data)
            else:
                report.shadow_rejected += 1

        report.active_competition_id, report.active_table_id = (
            _find_active_playground_run(runtime_real)
        )

        live_comp = _load_live_competition_id(self._project_root)
        # A monitor snapshot may be stale across seasons.  Use it only when it
        # names a competition represented in the runtime evidence; otherwise
        # infer from the evidence being assessed.
        live_comp_present = any(data.get("competition_id", "") == live_comp for data in runtime_shadow)
        resolved_comp = (
            self._competition_id
            or (live_comp if live_comp_present else "")
            or report.active_competition_id
        )
        if resolved_comp and resolved_comp != report.active_competition_id:
            report.active_competition_id = resolved_comp

        active_comp = report.active_competition_id
        # Promotion is release/competition scoped. Historical evidence from a
        # different competition may be retained in the same immutable directory,
        # but it must not poison a clean new-season canary.
        scoped_runtime_shadow = [
            data for data in runtime_shadow
            if not active_comp or data.get("competition_id", "") == active_comp
        ]
        report.shadow_accepted = sum(data.get("accepted") is True for data in scoped_runtime_shadow)
        report.shadow_rejected = sum(data.get("accepted") is not True for data in scoped_runtime_shadow)
        report.missing_context_files = sum(
            not _check_context_bounds(data) for data in scoped_runtime_shadow
        )
        # A runtime action without a competition identity cannot be assigned to
        # a release, so it remains a fail-closed context failure.
        report.missing_context_files += sum(
            not data.get("competition_id", "") for data in runtime_shadow
        )
        scoped_real = [data for data in scoped_runtime_shadow if data.get("accepted") is True]
        _scoped_comp, report.active_table_id = _find_active_playground_run(scoped_real)

        provenance_failures = 0
        for data in untagged_shadow:
            cid = data.get("competition_id", "")
            if cid and active_comp and cid == active_comp:
                if not _check_context_bounds(data):
                    report.missing_context_files += 1
                provenance_failures += 1
        report.untagged_files = provenance_failures

        report.canonical_gate_passed, report.canonical_gate_exit_code = (
            self._check_canonical_gate()
        )

        checks: List[Dict[str, Any]] = []

        c0_passed = provenance_failures == 0
        checks.append({
            "name": "runtime_provenance",
            "passed": c0_passed,
            "detail": f"{provenance_failures} untagged active-competition evidence files",
            "required": 0,
            "actual": provenance_failures,
        })

        c1_passed = report.shadow_accepted >= self._min_clean_samples
        checks.append({
            "name": "min_clean_shadow_samples",
            "passed": c1_passed,
            "detail": f"{report.shadow_accepted}/{self._min_clean_samples} accepted real actions",
            "required": self._min_clean_samples,
            "actual": report.shadow_accepted,
        })

        c2_passed = report.shadow_rejected == 0
        checks.append({
            "name": "zero_shadow_rejections",
            "passed": c2_passed,
            "detail": f"{report.shadow_rejected} shadow rejections",
            "required": 0,
            "actual": report.shadow_rejected,
        })

        c3_passed = report.missing_context_files == 0
        checks.append({
            "name": "no_missing_context",
            "passed": c3_passed,
            "detail": f"{report.missing_context_files} files with missing context/bounds",
            "required": 0,
            "actual": report.missing_context_files,
        })

        c4_passed = report.parse_failures == 0
        checks.append({
            "name": "no_persistence_failures",
            "passed": c4_passed,
            "detail": f"{report.parse_failures} evidence files failed to parse",
            "required": 0,
            "actual": report.parse_failures,
        })

        checks.append({
            "name": "canonical_safety_gate",
            "passed": report.canonical_gate_passed,
            "detail": f"exit code {report.canonical_gate_exit_code}",
            "required": 0,
            "actual": report.canonical_gate_exit_code,
        })

        report.checks = checks
        report.go = all(c["passed"] for c in checks)

        if report.go:
            report.reason = "GO: all promotion-readiness checks passed"
        else:
            failed = [c["name"] for c in checks if not c["passed"]]
            report.reason = f"NO_GO: failed checks: {', '.join(failed)}"

        raw = asdict(report)
        ts = raw.pop("timestamp", "")
        payload = json.dumps(raw, sort_keys=True, indent=2)
        raw["timestamp"] = ts
        report.content_sha256 = hashlib.sha256(payload.encode()).hexdigest()

        return report
