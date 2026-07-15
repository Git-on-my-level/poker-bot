"""Control-plane domain models and value types.

Frozen dataclasses for events, lifecycle states, admission leases, and
recovery approvals. Every model is hashable and serializable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any


class LifecycleState(Enum):
    UNREGISTERED = auto()
    AVAILABLE = auto()
    JOINING = auto()
    SEATED = auto()
    HAND_IN_PROGRESS = auto()
    DRAINING = auto()
    PAUSED_NO_NEW_ENTRY = auto()
    REVIEW_REQUIRED = auto()
    RECOVERY_APPROVED = auto()
    BUSTED = auto()
    COMPLETED = auto()


@dataclass(frozen=True)
class LifecycleProjection:
    run_id: str
    state: LifecycleState
    state_version: int
    updated_at: str
    last_action_ack_time: str | None = None


@dataclass(frozen=True)
class TypedEvent:
    run_id: str
    sequence: int
    event_type: str
    payload: dict[str, Any]
    recorded_at: str


@dataclass(frozen=True)
class ReleaseManifest:
    release_id: str
    package_digest: str
    git_sha: str
    build_attestation: str
    arena_adapter_hash: str
    strategy_hash: str
    rescue_hash: str
    risk_hash: str
    model_hash: str
    schema_version: int
    tournament_cert_report_hash: str
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "package_digest": self.package_digest,
            "git_sha": self.git_sha,
            "build_attestation": self.build_attestation,
            "arena_adapter_hash": self.arena_adapter_hash,
            "strategy_hash": self.strategy_hash,
            "rescue_hash": self.rescue_hash,
            "risk_hash": self.risk_hash,
            "model_hash": self.model_hash,
            "schema_version": self.schema_version,
            "tournament_cert_report_hash": self.tournament_cert_report_hash,
        }


@dataclass(frozen=True)
class AdmissionLease:
    lease_id: str
    run_id: str
    release_id: str
    competition_id: str
    state: str
    expires_at: str
    consumed_at: str | None
    created_at: str

    @property
    def is_expired(self) -> bool:
        from datetime import datetime, timezone
        try:
            expires = datetime.fromisoformat(self.expires_at)
        except ValueError:
            return self.expires_at <= datetime.now(timezone.utc).isoformat()
        return datetime.now(timezone.utc) > expires

    @property
    def is_consumed(self) -> bool:
        return self.consumed_at is not None


@dataclass(frozen=True)
class RecoveryApproval:
    approval_id: str
    run_id: str
    release_id: str
    human_a: str
    human_b: str
    state: str
    expires_at: str
    consumed_at: str | None
    created_at: str

    @property
    def is_expired(self) -> bool:
        from datetime import datetime, timezone
        try:
            expires = datetime.fromisoformat(self.expires_at)
        except ValueError:
            return self.expires_at <= datetime.now(timezone.utc).isoformat()
        return datetime.now(timezone.utc) > expires

    @property
    def is_consumed(self) -> bool:
        return self.consumed_at is not None


@dataclass(frozen=True)
class DrainReleaseProof:
    """Fresh proof that all obligations are cleared before DRAINING exit.

    Must be newer than last action acknowledgement. Every field must
    be False for the proof to be valid.
    """
    locked_in_play: bool
    pending_action: bool
    active_table: bool
    join_in_flight: bool
    unresolved_submission: bool
    proof_time: str
    last_ack_time: str


@dataclass(frozen=True)
class ActionIntent:
    intent_id: str
    run_id: str
    stream_id: str
    sequence: int
    table_id: str
    hand_id: str
    action: str
    amount: int | None
    risk_approved: bool
    submitted: bool
    submission_result: dict[str, Any] | None
    created_at: str


@dataclass(frozen=True)
class LedgerEntry:
    run_id: str
    sequence: int
    event_type: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    recorded_at: str


class DateTimeValidationError(ValueError):
    """A timestamp was naive, malformed, or otherwise invalid at a boundary."""


class IntentReservationError(Exception):
    """Durable intent reservation failed — the Arena call must be blocked."""


@dataclass(frozen=True)
class FencedCommand:
    command_type: str
    idempotency_key: str
    run_id: str
    expected_state_version: int
    fencing_generation: int
    payload: dict[str, Any]


class IntentStatus:
    PREPARED = "prepared"
    DISPATCHING = "dispatching"
    ACKNOWLEDGED = "acknowledged"
    AMBIGUOUS = "ambiguous"


# ── Event type constants ─────────────────────────────────────────────────

EVENT_PENDING_ACTION_OBSERVED = "PendingActionObserved"
EVENT_POLICY_INPUT_BUILT = "PolicyInputBuilt"
EVENT_POLICY_EVALUATED = "PolicyEvaluated"
EVENT_RISK_ENVELOPE_COMPUTED = "RiskEnvelopeComputed"
EVENT_RISK_APPROVED = "RiskApproved"
EVENT_ACTION_SUBMIT_INTENT_PERSISTED = "ActionSubmitIntentPersisted"
EVENT_ACTION_SUBMISSION_ATTEMPTED = "ActionSubmissionAttempted"
EVENT_ACTION_SUBMISSION_RESULT = "ActionSubmissionResult"
EVENT_ACTION_ACKNOWLEDGED = "ActionAcknowledged"
EVENT_HAND_OUTCOME_OBSERVED = "HandOutcomeObserved"
EVENT_STACK_DELTA_RECORDED = "StackDeltaRecorded"
EVENT_LIFECYCLE_TRANSITION = "LifecycleTransition"
EVENT_LEASE_ISSUED = "LeaseIssued"
EVENT_LEASE_CONSUMED = "LeaseConsumed"
EVENT_LEASE_REVOKED = "LeaseRevoked"
EVENT_RECOVERY_ISSUED = "RecoveryIssued"
EVENT_RECOVERY_CONSUMED = "RecoveryConsumed"
EVENT_AUDIT_VIOLATION = "AuditViolation"
EVENT_SUSPEND_ADMISSIONS = "SuspendAdmissions"
EVENT_RESUME_ADMISSIONS = "ResumeAdmissions"
EVENT_CERTIFICATION_RECORDED = "CertificationRecorded"
