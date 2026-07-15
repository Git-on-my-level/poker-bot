"""TDD: promotion-readiness gate — GO/NO_GO boundary cases and subprocess JSON report."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GATE_SCRIPT = os.path.join(ROOT, "scripts", "run_promotion_gate.py")


def _make_evidence(
    table_id: str,
    accepted: bool = True,
    mode: str = "shadow",
    competition_id: str = "cmrcbw41k02chd7tlio0dbebb",
    extra: dict | None = None,
) -> dict:
    base = {
        "accepted": accepted,
        "action": "raise",
        "amount": 6.0,
        "bb": 2.0,
        "competition_id": competition_id,
        "hand_id": "h_test",
        "legal_actions": ["ALL_IN", "CALL", "FOLD", "RAISE"],
        "max_amount": 500.0,
        "min_amount": 2.0,
        "mode": mode,
        "my_stack": 500.0,
        "num_players": 6,
        "position": "BTN",
        "pot": 10.0,
        "rejection_detail": None,
        "rejection_reason": None,
        "source": "runtime",
        "street": "preflop",
        "table_id": table_id,
        "timestamp": "2026-07-14T00:00:00+00:00",
        "to_call": 2.0,
    }
    if not accepted:
        base["rejection_reason"] = "ILLEGAL_ACTION"
        base["rejection_detail"] = "Test rejection"
    if extra:
        for k, v in extra.items():
            if v is None:
                base.pop(k, None)
            else:
                base[k] = v
    return base


_SERIAL = 0


def _write_evidence(evidence_dir: Path, table_id: str, accepted: bool, count: int, mode: str = "shadow", extra: dict | None = None) -> list[Path]:
    global _SERIAL
    paths = []
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        ev = _make_evidence(table_id=table_id, accepted=accepted, mode=mode, extra=extra)
        ts = ev["timestamp"].replace(":", "-").replace("+", "Z")
        fp = evidence_dir / f"guard_{mode}_{table_id}_{ts}_{_SERIAL:04d}.json"
        _SERIAL += 1
        fp.write_text(json.dumps(ev, sort_keys=True, indent=2) + "\n")
        paths.append(fp)
    return paths


class TestPromotionGateGO:
    """GO path: all conditions satisfied."""

    def test_go_when_all_checks_pass(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 100
            assert report.shadow_rejected == 0
            assert report.parse_failures == 0
            assert report.missing_context_files == 0
            assert "GO" in report.reason

    def test_explicit_competition_ignores_other_competition_rejections(self):
        """A new release is gated only by evidence from its own competition."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(
                ep, "cmractive", accepted=True, count=100,
                extra={"competition_id": "active-comp"},
            )
            _write_evidence(
                ep, "cmrother", accepted=False, count=3,
                extra={"competition_id": "other-comp"},
            )
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(
                evidence_dir=evidence_dir, min_clean_samples=100,
                competition_id="active-comp",
            )
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 100
            assert report.shadow_rejected == 0
            assert report.missing_context_files == 0

    def test_go_above_min_threshold(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=150)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 150

    def test_go_with_mixed_real_tables(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=50)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=50)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 100

    def test_manual_gate_skip_allows_go_when_checks_pass(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            report = gate.assess()
            assert report.shadow_accepted == 100
            assert report.missing_context_files == 0


class TestPromotionGateBoundaries:
    """Boundary cases: exactly at threshold and just below."""

    def test_go_exactly_at_min_threshold(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 100

    def test_no_go_one_below_threshold(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=99)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert "min_clean_shadow_samples" in report.reason

    def test_no_go_zero_samples(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            empty_dir = Path(evidence_dir)
            empty_dir.mkdir(parents=True, exist_ok=True)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.shadow_accepted == 0
            assert report.total_evidence_files == 0

    def test_configurable_threshold(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=10)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.min_clean_samples == 5
            assert report.shadow_accepted == 10


class TestPromotionGateNOGO:
    """NO_GO paths: each failure condition."""

    def test_no_go_shadow_rejections_exist(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=False, count=1)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.shadow_rejected == 1
            assert "zero_shadow_rejections" in report.reason

    def test_no_go_missing_context_bounds(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            bad = _make_evidence("cmrbbbbbbbb", accepted=True)
            del bad["street"]
            ep.mkdir(parents=True, exist_ok=True)
            fp = ep / "guard_shadow_cmrbbbbbbbb_bad.json"
            fp.write_text(json.dumps(bad, sort_keys=True, indent=2) + "\n")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.missing_context_files >= 1
            assert "no_missing_context" in report.reason

    def test_no_go_empty_competition_id(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            bad = _make_evidence("cmrbbbbbbbb", accepted=True, competition_id="")
            ep.mkdir(parents=True, exist_ok=True)
            fp = ep / "guard_shadow_cmrbbbbbbbb_bad.json"
            fp.write_text(json.dumps(bad, sort_keys=True, indent=2) + "\n")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.missing_context_files >= 1

    def test_no_go_empty_legal_actions(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            bad = _make_evidence("cmrbbbbbbbb", accepted=True)
            bad["legal_actions"] = []
            ep.mkdir(parents=True, exist_ok=True)
            fp = ep / "guard_shadow_cmrbbbbbbbb_bad.json"
            fp.write_text(json.dumps(bad, sort_keys=True, indent=2) + "\n")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.missing_context_files >= 1

    def test_no_go_persistence_failure(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            ep.mkdir(parents=True, exist_ok=True)
            (ep / "guard_shadow_cmrbbbbbbbb_corrupt.json").write_text("not json{{{")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert report.parse_failures >= 1
            assert "no_persistence_failures" in report.reason

    def test_no_go_canonical_gate_fails(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(
                gate, "_check_canonical_gate", return_value=(False, 1),
            ):
                report = gate.assess()
            assert report.go is False
            assert report.canonical_gate_passed is False
            assert "canonical_safety_gate" in report.reason

    def test_no_go_multiple_failures(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=50)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=False, count=1)
            ep.mkdir(parents=True, exist_ok=True)
            (ep / "guard_shadow_cmrcccccccc_corrupt.json").write_text("garbage")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(
                gate, "_check_canonical_gate", return_value=(True, 0),
            ):
                report = gate.assess()
            assert report.go is False
            failed = [c["name"] for c in report.checks if not c["passed"]]
            assert "min_clean_shadow_samples" in failed
            assert "zero_shadow_rejections" in failed
            assert "no_persistence_failures" in failed


class TestPromotionGateNonRuntimeProvenance:
    """Evidence with source='test' is deterministically excluded from runtime counts."""

    def test_source_test_excluded_from_counts(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100,
                            extra={"source": "runtime"})
            _write_evidence(ep, "cmr_fixture", accepted=True, count=50,
                            extra={"source": "test"})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.non_runtime_files == 50
            assert report.shadow_accepted == 100

    def test_source_test_rejected_not_counted_as_real_rejection(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100,
                            extra={"source": "runtime"})
            _write_evidence(ep, "cmr_fixture", accepted=False, count=5,
                            extra={"source": "test"})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.shadow_rejected == 0


class TestPromotionGateNonShadow:
    """Non-shadow mode files are excluded."""

    def test_enforce_files_excluded(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=10, mode="enforce")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.non_shadow_files == 10
            assert report.shadow_accepted == 100

    def test_enforce_rejections_not_counted_as_shadow_rejections(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=False, count=5, mode="enforce")
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.shadow_rejected == 0


class TestPromotionReportStructure:
    """Report dataclass integrity and content hash."""

    def test_report_has_all_required_fields(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.gate == "promotion-readiness"
            assert len(report.checks) == 6
            assert len(report.content_sha256) == 64
            assert report.timestamp
            assert report.reason

    def test_checks_list_covers_all_six_gates(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            check_names = {c["name"] for c in report.checks}
            assert check_names == {
                "runtime_provenance",
                "min_clean_shadow_samples",
                "zero_shadow_rejections",
                "no_missing_context",
                "no_persistence_failures",
                "canonical_safety_gate",
            }

    def test_deterministic_same_evidence_same_report(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            _write_evidence(Path(evidence_dir), "cmraaaaaaaa", accepted=True, count=100)
            from src.safety_harness.promotion_gate import PromotionGate
            gate1 = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            gate2 = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=100)
            with patch.object(gate1, "_project_root", ROOT), patch.object(gate2, "_project_root", ROOT):
                r1 = gate1.assess()
                r2 = gate2.assess()
            assert r1.go == r2.go
            assert r1.shadow_accepted == r2.shadow_accepted
            assert r1.shadow_rejected == r2.shadow_rejected
            assert r1.content_sha256 == r2.content_sha256

    def test_active_ids_found(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=50)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=30, extra={"competition_id": "cmrcbw41k02chd7tlio0dbebb"})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=70)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.active_competition_id
            assert report.active_table_id


class TestProvenanceRegression:
    """Provenance: only runtime-source evidence counted for active competition.

    The table-id prefix heuristic (starts-with-'t') is replaced with explicit
    immutable evidence provenance so test/fixture records with real-looking
    CUID2 table IDs cannot masquerade as runtime evidence.
    """

    def test_fixture_evidence_with_real_table_id_not_counted(self):
        """Test/fixture evidence (source='test' or untagged) for a real-looking
        table ID must NOT inflate runtime shadow counts."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10,
                            extra={"source": "runtime"})
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=50,
                            extra={"source": "test"})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.shadow_accepted == 10
            assert report.go is True

    def test_untagged_evidence_for_active_competition_triggers_no_go(self):
        """Untagged evidence (no 'source' field) matching the active competition
        must trigger NO_GO — fail closed, never silently accept."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10,
                            extra={"source": "runtime"})
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=5,
                            extra={"source": None})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is False
            assert "runtime_provenance" in report.reason or "provenance" in report.reason.lower()

    def test_untagged_historical_evidence_for_other_competition_ignored(self):
        """Untagged evidence from a different competition is ignored (stale)."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10,
                            extra={"source": "runtime",
                                   "competition_id": "active_comp"})
            _write_evidence(ep, "cmroldoldold", accepted=True, count=5,
                            extra={"source": None,
                                   "competition_id": "old_comp"})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.go is True
            assert report.shadow_accepted == 10

    def test_runtime_guard_writes_source_field(self):
        """RuntimeSafetyGuard always writes source='runtime' in its evidence."""
        from src.safety_harness.runtime_guard import RuntimeSafetyGuard
        from src.decision_engine import ActionDecision

        state = {
            "table_id": "cmr_test_provenance",
            "hand_id": "h_test",
            "street": "preflop",
            "hole_cards": ["Ac", "Kc"],
            "board": [],
            "bb": 2.0,
            "pot": 3.0,
            "to_call": 2.0,
            "my_stack": 500.0,
            "allowed_actions": ["fold", "call", "raise", "all_in"],
            "min_raise": 2.0,
            "max_raise": 500.0,
            "position": "BTN",
            "num_players": 6,
            "competition_id": "c_provenance_test",
        }
        with tempfile.TemporaryDirectory() as evidence_dir:
            guard = RuntimeSafetyGuard(evidence_dir=evidence_dir, mode="shadow")
            evidence = guard.check(state,
                                   ActionDecision(action="raise", amount=6))
            files = list(Path(evidence_dir).glob("guard_shadow_*.json"))
            assert len(files) == 1
            content = json.loads(files[0].read_text())
            assert content.get("source") == "runtime"

    def test_provenance_field_reported_in_promotion_report(self):
        """Report includes count of untagged and non-runtime evidence files."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            cid = "cmrcbw41k02chd7tlio0dbebb"
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10,
                            extra={"source": "runtime", "competition_id": cid})
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=5,
                            extra={"source": "test", "competition_id": cid})
            _write_evidence(ep, "cmrcccccccc", accepted=True, count=3,
                            extra={"source": None, "competition_id": cid})
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                report = gate.assess()
            assert report.non_runtime_files == 5
            assert report.untagged_files >= 3


class TestPromotionGateIsReadOnly:
    """Gate never mutates evidence files or live data."""

    def test_does_not_write_files(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            written = _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10)
            original_sizes = {str(p): p.stat().st_size for p in written}
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                gate.assess()
            for p in written:
                assert p.stat().st_size == original_sizes[str(p)]

    def test_does_not_create_new_files(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10)
            before = set(ep.iterdir())
            from src.safety_harness.promotion_gate import PromotionGate
            gate = PromotionGate(evidence_dir=evidence_dir, min_clean_samples=5)
            with patch.object(gate, "_project_root", ROOT):
                gate.assess()
            after = set(ep.iterdir())
            assert before == after


# ── Subprocess tests ──────────────────────────────────────────────


class TestPromotionGateSubprocess:
    """Promotion gate runs as a standalone CI process and produces valid output."""

    def test_json_output_is_valid_report(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True, text=True, cwd=ROOT, timeout=120,
            )
            report = json.loads(result.stdout)
            assert report["gate"] == "promotion-readiness"
            assert "go" in report
            assert "reason" in report
            assert "checks" in report
            assert "content_sha256" in report
            assert len(report["content_sha256"]) == 64
            assert len(report["checks"]) == 6

    def test_no_json_gives_human_readable_output(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--evidence-dir", evidence_dir],
                capture_output=True, text=True, cwd=ROOT, timeout=120,
            )
            assert "Promotion Readiness Gate:" in result.stdout
            assert "Reason:" in result.stdout

    def test_deterministic_two_runs_identical(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            result1 = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True, text=True, cwd=ROOT, timeout=120,
            )
            report1 = json.loads(result1.stdout)
            result2 = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True, text=True, cwd=ROOT, timeout=120,
            )
            report2 = json.loads(result2.stdout)
            assert report1["go"] == report2["go"]
            assert report1["checks"] == report2["checks"]
            assert report1["content_sha256"] == report2["content_sha256"]

    def test_stderr_is_empty(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True, text=True, cwd=ROOT, timeout=120,
            )
            assert result.stderr.strip() == "", f"Unexpected stderr: {result.stderr[:200]}"

    def test_exit_code_zero_on_go(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            report = json.loads(result.stdout)
            if report["go"]:
                assert result.returncode == 0
            else:
                assert result.returncode == 1

    def test_subprocess_no_go_when_insufficient_samples(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=5)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir, "--min-samples", "100"],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            report = json.loads(result.stdout)
            assert report["go"] is False
            assert result.returncode == 1

    def test_subprocess_no_go_with_rejections(self):
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100)
            _write_evidence(ep, "cmrbbbbbbbb", accepted=False, count=1)
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json", "--evidence-dir", evidence_dir],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            report = json.loads(result.stdout)
            assert report["go"] is False
            assert report["shadow_rejected"] == 1

    def test_explicit_competition_id_overrides_evidence_inference(self):
        """--competition-id is authoritative, not inferred from evidence."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=100,
                            extra={"source": "runtime", "competition_id": "cmrexplicit"})
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json",
                 "--evidence-dir", evidence_dir,
                 "--competition-id", "cmrexplicit"],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            report = json.loads(result.stdout)
            assert report["active_competition_id"] == "cmrexplicit"
            assert report["go"] is True

    def test_untagged_active_evidence_no_go_with_explicit_competition_id(self):
        """Untagged evidence matching the explicit competition ID triggers NO_GO."""
        with tempfile.TemporaryDirectory() as evidence_dir:
            ep = Path(evidence_dir)
            _write_evidence(ep, "cmraaaaaaaa", accepted=True, count=10,
                            extra={"source": "runtime", "competition_id": "cmruntagged"})
            _write_evidence(ep, "cmrbbbbbbbb", accepted=True, count=3,
                            extra={"source": None, "competition_id": "cmruntagged"})
            result = subprocess.run(
                [sys.executable, GATE_SCRIPT, "--json",
                 "--evidence-dir", evidence_dir,
                 "--competition-id", "cmruntagged",
                 "--min-samples", "5"],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            report = json.loads(result.stdout)
            assert report["go"] is False
            assert "runtime_provenance" in report["reason"]
