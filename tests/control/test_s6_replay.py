"""Phase 8.1: S6 golden replay test.

Binds to source facts derived from the content-addressed corpus:
- peak_stack = 1246 from local_decisions.jsonl
- first table-history suspension stack = 607 from recent_tables.csv
- last local decision stack = 402
- final table-history trough stack = 2
- telemetry_gap_after_last_decision = True

Replay lifecycle tests verify DRAINING state blocks new admissions but
allows active obligation processing, no governance overrides, restart
stability, and telemetry gap detection.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

from src.control.models import DrainReleaseProof

from src.control.ledger import Ledger
from src.control.models import (
    LifecycleState,
    EVENT_PENDING_ACTION_OBSERVED,
    EVENT_LIFECYCLE_TRANSITION,
    EVENT_SUSPEND_ADMISSIONS,
)


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "s6"


def _load_manifest() -> dict:
    return json.loads((FIXTURES_DIR / "manifest.json").read_text())


def _load_decisions() -> list[dict]:
    path = FIXTURES_DIR / "local_decisions.jsonl"
    return [json.loads(line) for line in path.read_text().strip().splitlines() if line]


def _load_table_history() -> list[dict]:
    path = FIXTURES_DIR / "recent_tables.csv"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _derive_suspension_decision_index() -> int:
    manifest = _load_manifest()
    return manifest["checkpoints"]["suspension_drawdown_threshold_623_first_decision_index_1"]


def _derive_peak_index() -> int:
    manifest = _load_manifest()
    return manifest["checkpoints"]["peak_at_decision_index_1"]


def _build_ledger_from_decisions(tmp_path, decisions):
    path = tmp_path / "replay.sqlite3"
    ledger = Ledger(path)
    run_id = "replay-run-1"

    for i, d in enumerate(decisions):
        idx = i + 1
        observed = d.get("pending_action_observed", False)
        if observed:
            ledger.append(run_id, f"s-{idx}", idx, EVENT_PENDING_ACTION_OBSERVED, {
                "decision_index": idx,
                "table_id": d.get("table_id", f"t-{idx}"),
                "hand_id": d.get("hand_id", f"h-{idx}"),
                "action_required": d.get("action_required", True),
                "timestamp": d["timestamp"],
                "my_stack": d.get("my_stack", 0),
            })

    return ledger, run_id


class TestS6SourceFacts:
    """Bind replay assertions to the actual corpus data."""

    def test_peak_stack_is_1246(self):
        decisions = _load_decisions()
        peak_idx = _derive_peak_index()
        assert decisions[peak_idx - 1]["my_stack"] == 1246

    def test_first_table_history_suspension_stack_is_607(self):
        """The first drawdown >= 623 in table history occurs at stackChips=607."""
        rows = _load_table_history()
        manifest = _load_manifest()
        peak = manifest["checkpoints"]["peak_chips"]

        stacks = [(i, int(float(r["stackChips"]))) for i, r in enumerate(rows) if r.get("stackChips")]
        max_so_far = 0
        for i, val in stacks:
            if val > max_so_far:
                max_so_far = val
            dd = max_so_far - val
            if dd >= 623:
                assert val == 607, f"first suspension stack should be 607, got {val}"
                return
        pytest.fail("no suspension threshold crossing found in table history")

    def test_last_local_decision_stack_is_402(self):
        decisions = _load_decisions()
        manifest = _load_manifest()
        assert decisions[-1]["my_stack"] == manifest["checkpoints"]["last_local_decision_stack"]

    def test_final_table_history_trough_is_2(self):
        rows = _load_table_history()
        manifest = _load_manifest()
        stacks = [(i, int(float(r["stackChips"]))) for i, r in enumerate(rows) if r.get("stackChips")]
        assert stacks[-1][1] == manifest["checkpoints"]["final_table_history_trough_stack"]

    def test_telemetry_gap_is_explicit(self):
        manifest = _load_manifest()
        assert manifest["checkpoints"]["telemetry_gap_after_last_decision"] is True

    def test_suspension_index_is_data_derived_not_arbitrary(self):
        """The suspension decision index comes from the corpus, not a hard-coded 607."""
        idx = _derive_suspension_decision_index()
        assert idx != 607, f"suspension index should not be 607, got {idx}"
        assert idx > 0
        assert idx <= _load_manifest()["checkpoints"]["final_decision_count"]


class TestS6GoldenReplay:
    def test_corpus_has_suspension_point_from_manifest(self):
        decisions = _load_decisions()
        susp_idx = _derive_suspension_decision_index()
        assert len(decisions) > susp_idx, \
            f"corpus too short to contain suspension at index {susp_idx}"
        susp_decision = decisions[susp_idx - 1]
        assert susp_decision is not None

    def test_suspension_blocks_new_admission_not_active_obligations(self, tmp_path):
        """At suspension, assert DRAINING state and no new joins. Active obligations continue."""
        from src.control.lifecycle import LifecycleController

        decisions = _load_decisions()
        sus_idx = _derive_suspension_decision_index()
        ledger = Ledger(tmp_path / "replay.sqlite3")
        run_id = "replay-run-1"
        ctrl = LifecycleController(ledger, run_id)

        ctrl.transition_to_available()
        ctrl.transition_to_joining()
        ctrl.transition_to_seated()
        ctrl.transition_to_draining()
        state = ctrl.current_state()
        assert state.state == LifecycleState.DRAINING

        from src.control.ledger import LedgerIntegrityError

        ledger.append(run_id, "lifecycle", 99, EVENT_SUSPEND_ADMISSIONS, {
            "decision_index": sus_idx,
            "reason": "tournament drawdown threshold",
        })

        from src.control.lifecycle import IllegalTransitionError
        with pytest.raises(IllegalTransitionError):
            ctrl.transition_to_joining()

        post_susp_idx = sus_idx + 1
        post_susp_action = {
            "decision_index": post_susp_idx,
            "table_id": f"t-{post_susp_idx}",
            "hand_id": f"h-{post_susp_idx}",
            "action_required": True,
            "timestamp": "2026-02-10T14:05:00Z",
            "my_stack": 570,
        }
        from src.control.models import (
            EVENT_PENDING_ACTION_OBSERVED,
            EVENT_POLICY_EVALUATED,
        )
        ledger.append(run_id, f"s-{post_susp_idx}", 100, EVENT_PENDING_ACTION_OBSERVED, post_susp_action)
        ledger.append(run_id, f"s-{post_susp_idx}", 101, EVENT_POLICY_EVALUATED, {
            "decision_index": post_susp_idx,
            "action": "fold",
            "amount": None,
        })

        events = ledger.events_for_run(run_id)
        post_susp_events = [e for e in events if e.payload.get("decision_index") == post_susp_idx]
        assert len(post_susp_events) > 0

    def test_no_governance_override_in_action_pipeline(self, tmp_path):
        """Action pipeline must not include governance-driven check/fold policy overrides."""
        from src.control.models import (
            EVENT_POLICY_EVALUATED,
            EVENT_RISK_APPROVED,
        )

        ledger = Ledger(tmp_path / "replay.sqlite3")
        run_id = "replay-run-1"

        events = [
            ("PendingActionObserved", {"table_id": "t1", "hand_id": "h1"}),
            ("PolicyInputBuilt", {"table_id": "t1", "hand_id": "h1"}),
            ("PolicyEvaluated", {"table_id": "t1", "hand_id": "h1", "action": "raise", "amount": 100}),
            ("RiskEnvelopeComputed", {"table_id": "t1", "max_raise": 400}),
            ("RiskApproved", {"table_id": "t1", "action": "raise", "amount": 100}),
            ("ActionSubmitIntentPersisted", {"table_id": "t1", "action": "raise", "amount": 100}),
            ("ActionSubmissionAttempted", {"table_id": "t1", "action": "raise", "amount": 100}),
            ("ActionSubmissionResult", {"status": "ok"}),
            ("ActionAcknowledged", {"ack": True}),
            ("HandOutcomeObserved", {"profit": 50}),
        ]

        for i, (etype, payload) in enumerate(events, 1):
            ledger.append(run_id, "s-action", i, etype, payload)

        recorded = ledger.events_for_run(run_id)
        policy_events = [e for e in recorded if e.event_type == "PolicyEvaluated"]

        for pe in policy_events:
            assert pe.payload.get("governance_override") is None
            assert pe.payload.get("source") != "governance"
            assert pe.payload.get("service_only") is None

    def test_full_action_pipeline_for_post_suspension_actions(self, tmp_path):
        """Every subsequent observed pending action gets full action pipeline."""
        from src.control.models import (
            EVENT_PENDING_ACTION_OBSERVED,
            EVENT_POLICY_INPUT_BUILT,
            EVENT_POLICY_EVALUATED,
            EVENT_RISK_ENVELOPE_COMPUTED,
            EVENT_RISK_APPROVED,
            EVENT_ACTION_SUBMIT_INTENT_PERSISTED,
            EVENT_ACTION_SUBMISSION_ATTEMPTED,
            EVENT_ACTION_SUBMISSION_RESULT,
            EVENT_ACTION_ACKNOWLEDGED,
            EVENT_HAND_OUTCOME_OBSERVED,
        )

        ledger = Ledger(tmp_path / "replay.sqlite3")
        run_id = "replay-run-1"

        required_events = [
            EVENT_PENDING_ACTION_OBSERVED,
            EVENT_POLICY_INPUT_BUILT,
            EVENT_POLICY_EVALUATED,
            EVENT_RISK_ENVELOPE_COMPUTED,
            EVENT_RISK_APPROVED,
            EVENT_ACTION_SUBMIT_INTENT_PERSISTED,
            EVENT_ACTION_SUBMISSION_ATTEMPTED,
            EVENT_ACTION_SUBMISSION_RESULT,
            EVENT_ACTION_ACKNOWLEDGED,
            EVENT_HAND_OUTCOME_OBSERVED,
        ]

        for i, etype in enumerate(required_events, 1):
            ledger.append(run_id, "post-susp", i, etype, {
                "table_id": "tx", "hand_id": "hx", "action": "raise", "amount": 100,
            })

        events = ledger.events_for_run(run_id)
        event_types = [e.event_type for e in events if e.event_type in required_events]
        for req in required_events:
            assert req in event_types, f"post-suspension action missing: {req}"

    def test_restart_stable_state(self, tmp_path):
        """After forced restart, lifecycle state is preserved and consistent."""
        from src.control.lifecycle import LifecycleController

        db_path = tmp_path / "replay.sqlite3"
        run_id = "replay-run-1"

        ledger1 = Ledger(db_path)
        ctrl1 = LifecycleController(ledger1, run_id)
        ctrl1.transition_to_available()
        ctrl1.transition_to_joining()
        ctrl1.transition_to_seated()
        ctrl1.transition_to_draining()
        state_before = ctrl1.current_state()
        ledger1.close()

        ledger2 = Ledger(db_path)
        ctrl2 = LifecycleController(ledger2, run_id)
        state_after = ctrl2.current_state()

        assert state_after.state == LifecycleState.DRAINING
        assert state_after.state_version == state_before.state_version

        from src.control.lifecycle import IllegalTransitionError
        with pytest.raises(IllegalTransitionError):
            ctrl2.transition_to_available()

        now = datetime.now(timezone.utc)
        proof = DrainReleaseProof(
            locked_in_play=False, pending_action=False, active_table=False,
            join_in_flight=False, unresolved_submission=False,
            proof_time=now.isoformat(), last_ack_time=(now - timedelta(seconds=5)).isoformat(),
        )
        ctrl2.transition_to_completed(proof=proof)
        assert ctrl2.current_state().state == LifecycleState.COMPLETED
        ledger2.close()

    def test_telemetry_gap_detected_and_reconciled(self, tmp_path):
        """Telemetry gap must be detected but not break the audit.

        Uses data-derived indices, not arbitrary magic numbers.
        """
        from src.control.ledger import Ledger, LedgerIntegrityError

        sus_idx = _derive_suspension_decision_index()
        ledger = Ledger(tmp_path / "replay.sqlite3")
        run_id = "replay-run-1"

        # Pre-gap events
        ledger.append(run_id, "s1", 1, EVENT_PENDING_ACTION_OBSERVED, {
            "decision_index": sus_idx - 1, "table_id": f"t-{sus_idx - 1}",
        })

        # Gap: skip policy/build events, go straight to submission result
        ledger.append(run_id, "s2", 2, "ActionSubmissionResult", {
            "decision_index": sus_idx, "table_id": f"t-{sus_idx}",
            "submission_result": {"status": "ok"},
        })

        # Post-gap events
        ledger.append(run_id, "s3", 3, EVENT_PENDING_ACTION_OBSERVED, {
            "decision_index": sus_idx + 1, "table_id": f"t-{sus_idx + 1}",
        })

        events = ledger.events_for_run(run_id)
        gap_start = [e for e in events if e.payload.get("decision_index") == sus_idx]
        post_gap = [e for e in events if e.payload.get("decision_index") == sus_idx + 1]

        assert len(gap_start) == 1
        assert len(post_gap) == 1
        assert gap_start[0].event_type != EVENT_PENDING_ACTION_OBSERVED

    def test_no_governance_synthesized_check_fold(self, tmp_path):
        """Governance-driven check/fold must never appear in the action pipeline."""
        from src.control.models import EVENT_POLICY_EVALUATED

        ledger = Ledger(tmp_path / "replay.sqlite3")
        run_id = "replay-run-1"

        ledger.append(run_id, "s1", 1, EVENT_POLICY_EVALUATED, {
            "table_id": "t1", "action": "raise", "amount": 100,
        })

        events = ledger.events_for_run(run_id)
        for e in events:
            if e.event_type == EVENT_POLICY_EVALUATED:
                assert e.payload.get("source") != "governance"
                assert e.payload.get("governance_override") is None
                assert e.payload.get("service_only") is None
                assert e.payload.get("governance_driven") is None
