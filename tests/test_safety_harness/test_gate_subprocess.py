"""TDD: subprocess test for the canonical decision safety gate script.

Tests the gate as a separate process, verifying exit codes, JSON output,
and deterministic reproducibility.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GATE_SCRIPT = os.path.join(ROOT, "scripts", "run_decision_safety_gate.py")


def _run_gate(args: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, GATE_SCRIPT, *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )


class TestDecisionSafetyGateSubprocess:
    """The gate script runs as a standalone CI process and produces a valid report."""

    def test_gate_exit_code_zero_on_pass(self):
        result = _run_gate()
        assert result.returncode == 0, (
            f"Gate failed with exit {result.returncode}\n"
            f"STDERR: {result.stderr[:500]}"
        )

    def test_json_output_is_valid_report(self):
        result = _run_gate(("--json",))
        report = json.loads(result.stdout)
        assert report["gate"] == "decision-safety"
        assert report["passed"] is True
        assert "golden_replay" in report
        assert "property_suite" in report
        assert "fault_suite" in report
        assert "seeds" in report
        assert "durations_ms" in report
        assert "content_sha256" in report
        assert len(report["content_sha256"]) == 64

    def test_golden_replay_rejects_1665_333(self):
        result = _run_gate(("--json",))
        report = json.loads(result.stdout)
        golden = report["golden_replay"]
        assert golden["incident_1665_333_rejected"] is True
        assert golden["rejection"]["amount"] == 1665
        assert golden["rejection"]["stack"] == 333.0
        assert golden["rejection"]["reason"] == "AMOUNT_EXCEEDS_STACK"

    def test_property_suite_runs_exactly_10k_cases(self):
        result = _run_gate(("--json",))
        report = json.loads(result.stdout)
        prop = report["property_suite"]
        assert prop["cases"] == 10000
        assert prop["failures"] == 0

    def test_fault_suite_has_all_gateway_checks(self):
        result = _run_gate(("--json",))
        report = json.loads(result.stdout)
        fault = report["fault_suite"]
        assert fault["tests_run"] >= 10  # must cover all gateway checks
        assert fault["failures"] == 0

    def test_deterministic_two_runs_identical_report(self):
        result1 = _run_gate(("--json",))
        report1 = json.loads(result1.stdout)

        result2 = _run_gate(("--json",))
        report2 = json.loads(result2.stdout)

        # Same sha256 means identical output (except timestamp)
        assert report1["seeds"] == report2["seeds"]
        assert report1["golden_replay"] == report2["golden_replay"]
        assert report1["property_suite"] == report2["property_suite"]
        assert report1["fault_suite"] == report2["fault_suite"]

    def test_report_file_written_to_artifacts_dir(self):
        _run_gate()
        report_path = os.path.join(
            ROOT, "data", "safety_gate", "gate_report.json"
        )
        assert os.path.isfile(report_path), f"Report not found at {report_path}"
        with open(report_path) as f:
            report = json.load(f)
        assert report["gate"] == "decision-safety"

    def test_gate_stderr_is_empty(self):
        result = _run_gate()
        assert result.stderr.strip() == "", f"Unexpected stderr: {result.stderr[:200]}"
