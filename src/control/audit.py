"""Audit and health plane — validates correlated action chains.

Detects structural violations in the action chain and requests
SuspendAdmissions only. Cannot submit actions or mutate lifecycle.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .ledger import Ledger, LedgerIntegrityError
from .models import (
    LedgerEntry,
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
    EVENT_AUDIT_VIOLATION,
    EVENT_SUSPEND_ADMISSIONS,
)


REQUIRED_CHAIN_EVENTS = frozenset([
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
])

MINIMAL_CHAIN_PREFIX = frozenset([
    EVENT_PENDING_ACTION_OBSERVED,
    EVENT_POLICY_EVALUATED,
    EVENT_RISK_APPROVED,
])


class ChainAuditor:
    """Validates action-chain completeness and requests admission suspension.

    The auditor can ONLY request SuspendAdmissions via an event log entry.
    It has no ability to submit actions, transition lifecycle state, or
    initiate Arena side effects.
    """

    def __init__(self, ledger: Ledger):
        if not isinstance(ledger, Ledger):
            raise TypeError(f"ChainAuditor requires a Ledger instance, got {type(ledger)}")
        self._ledger = ledger

    def _get_stream_ids(self, run_id: str) -> set[str]:
        entries = self._ledger.events_for_run(run_id)
        return {e.payload.get("chain", "unknown") for e in entries if e.payload}

    def _events_by_stream(self, run_id: str, stream_id: str) -> list[LedgerEntry]:
        entries = self._ledger.events_for_run(run_id)
        return [e for e in entries
                if e.payload.get("chain") == stream_id
                or e.payload.get("chain_id") == stream_id
                or e.payload.get("stream") == stream_id]

    def audit_chain(self, run_id: str, stream_id: str) -> list[str]:
        violations: list[str] = []
        events = self._events_by_stream(run_id, stream_id)

        if not events:
            return violations

        event_types_present = {e.event_type for e in events}

        # Check minimal presence of observation
        if EVENT_PENDING_ACTION_OBSERVED not in event_types_present:
            # Check if there's any actionable event but no observation prefix
            has_any_action = bool(event_types_present & REQUIRED_CHAIN_EVENTS)
            if has_any_action:
                violations.append(
                    f"stream={stream_id}: missing PendingActionObserved but chain has action events"
                )

        # Check for bare/orphaned submission
        has_observation = EVENT_PENDING_ACTION_OBSERVED in event_types_present
        has_submission = EVENT_ACTION_SUBMISSION_RESULT in event_types_present
        if has_submission and not has_observation:
            violations.append(
                f"stream={stream_id}: orphaned submission without observation prefix"
            )

        # Check risk events presence when policy is present
        has_policy = EVENT_POLICY_EVALUATED in event_types_present
        if has_policy:
            if EVENT_RISK_ENVELOPE_COMPUTED not in event_types_present:
                violations.append(
                    f"stream={stream_id}: policy evaluation without risk envelope computation"
                )
            if EVENT_RISK_APPROVED not in event_types_present:
                violations.append(
                    f"stream={stream_id}: policy evaluation without risk approval"
                )

        # Check acknowledgement
        if has_submission and EVENT_ACTION_ACKNOWLEDGED not in event_types_present:
            violations.append(
                f"stream={stream_id}: submission result without action acknowledgement"
            )

        # Check for ambiguous submissions
        for e in events:
            if e.event_type == EVENT_ACTION_SUBMISSION_RESULT:
                sr = e.payload.get("submission_result", {})
                if isinstance(sr, dict) and sr.get("status") == "ambiguous":
                    violations.append(
                        f"stream={stream_id}: ambiguous submission unresolved (nonce={sr.get('nonce', '?')})"
                    )

        # Check for missing required config fields per event type
        _REQUIRED_FIELDS: dict[str, set[str]] = {
            EVENT_PENDING_ACTION_OBSERVED: {"table_id", "hand_id"},
            EVENT_POLICY_INPUT_BUILT: {"table_id", "hand_id"},
            EVENT_POLICY_EVALUATED: {"table_id", "hand_id"},
            EVENT_RISK_ENVELOPE_COMPUTED: {"table_id", "hand_id", "envelope"},
            EVENT_RISK_APPROVED: {"table_id", "hand_id"},
            EVENT_ACTION_SUBMIT_INTENT_PERSISTED: {"table_id", "hand_id", "action"},
            EVENT_ACTION_SUBMISSION_ATTEMPTED: {"table_id", "hand_id", "action"},
            EVENT_ACTION_SUBMISSION_RESULT: {"submission_result"},
            EVENT_ACTION_ACKNOWLEDGED: {"acknowledged_by"},
            EVENT_HAND_OUTCOME_OBSERVED: {"table_id", "hand_id"},
        }
        for e in events:
            if e.event_type in _REQUIRED_FIELDS:
                missing = _REQUIRED_FIELDS[e.event_type] - set(e.payload.keys())
                if missing:
                    violations.append(
                        f"stream={stream_id}: event {e.event_type} missing required "
                        f"config fields: {sorted(missing)}"
                    )
            elif e.event_type in REQUIRED_CHAIN_EVENTS:
                if not e.payload:
                    violations.append(
                        f"stream={stream_id}: event {e.event_type} has empty payload"
                    )

        # Log violation events
        for v in violations:
            try:
                seq = self._ledger.next_sequence(run_id)
                self._ledger.append(run_id, stream_id, seq, EVENT_AUDIT_VIOLATION, {
                    "violation": v,
                    "stream_id": stream_id,
                })
            except Exception:
                pass

        return violations

    def audit_full(self, run_id: str) -> list[str]:
        all_violations: list[str] = []
        all_violations.extend(self._ledger.verify_chain_integrity(run_id))

        entries = self._ledger.events_for_run(run_id)
        streams = {e.payload.get("chain", "unknown") for e in entries if e.payload}
        for stream_id in streams:
            all_violations.extend(self.audit_chain(run_id, stream_id))

        all_violations.extend(self.detect_duplicate_writers(run_id))

        return all_violations

    def audit_deadlines(self, run_id: str, max_chain_seconds: int = 300) -> list[str]:
        violations: list[str] = []
        now = datetime.now(timezone.utc)

        entries = self._ledger.events_for_run(run_id)
        streams = {e.payload.get("chain", "unknown") for e in entries if e.payload}

        for stream_id in streams:
            events = self._events_by_stream(run_id, stream_id)
            if not events:
                continue

            try:
                first_ts = datetime.fromisoformat(events[0].recorded_at)
                last_ts = datetime.fromisoformat(events[-1].recorded_at)

                # Check chain duration from first to last event
                elapsed = (last_ts - first_ts).total_seconds()
                if elapsed > max_chain_seconds:
                    violations.append(
                        f"stream={stream_id}: chain exceeded deadline "
                        f"({elapsed:.0f}s > {max_chain_seconds}s)"
                    )

                # Check staleness: chain has no recent activity within deadline window
                staleness = (now - last_ts).total_seconds()
                if staleness > max_chain_seconds:
                    violations.append(
                        f"stream={stream_id}: stale chain, last event {staleness:.0f}s ago "
                        f"(deadline={max_chain_seconds}s)"
                    )
            except (ValueError, IndexError):
                pass

        return violations

    def detect_duplicate_writers(self, run_id: str) -> list[str]:
        violations: list[str] = []
        entries = self._ledger.events_for_run(run_id)

        if not entries:
            return violations

        chain_groups: dict[str, list[LedgerEntry]] = {}
        for e in entries:
            chain = e.payload.get("chain", str(e.payload.get("writer", "default")))
            chain_groups.setdefault(chain, []).append(e)

        if len(chain_groups) > 1:
            chain_ids = list(chain_groups.keys())
            violations.append(
                f"run={run_id}: potential multi-writer detected: chains={chain_ids}"
            )

        return violations

    def request_suspension(self, run_id: str, reason: str) -> bool:
        seq = self._ledger.next_sequence(run_id)
        self._ledger.append(run_id, "audit", seq, EVENT_SUSPEND_ADMISSIONS, {
            "reason": reason,
            "requested_by": "ChainAuditor",
        })
        return True
