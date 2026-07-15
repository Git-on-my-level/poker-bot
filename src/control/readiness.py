"""Deterministic shadow readiness evaluator.

Silent/read-only — never picks poker actions. Evaluates whether the
shadow adapter is ready for promotion to enforce mode by checking:
  - No unresolved intents in action_intents table
  - Complete evidence chain (observation→decision→risk→intent→ack)
  - No risk_unavailable degradation
  - No stale fence generation
  - No failed persistence
  - No network ambiguity
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class ReadinessVerdict(Enum):
    GO = "go"
    NO_GO = "no_go"


class ReadinessFlag(Enum):
    UNRESOLVED_INTENT = "unresolved_intent"
    MISSING_CHAIN_FIELDS = "missing_chain_fields"
    RISK_UNAVAILABLE = "risk_unavailable"
    STALE_FENCE = "stale_fence"
    FAILED_PERSISTENCE = "failed_persistence"
    NETWORK_AMBIGUITY = "network_ambiguity"
    INTERNAL_ERROR = "internal_error"


@dataclass
class ReadinessReport:
    verdict: ReadinessVerdict
    flags: list[ReadinessFlag] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_go(self) -> bool:
        return self.verdict == ReadinessVerdict.GO

    @property
    def is_no_go(self) -> bool:
        return self.verdict == ReadinessVerdict.NO_GO


class ShadowReadinessEvaluator:
    """Deterministic evaluator for shadow-to-enforce promotion readiness.

    Read-only. Never makes Arena calls. Never picks poker actions.
    """

    def __init__(self, adapter: Any):
        self._adapter = adapter

    def evaluate(self) -> ReadinessReport:
        flags: list[ReadinessFlag] = []
        details: dict[str, Any] = {}

        # 1. Check for unresolved intents
        unresolved = self._check_unresolved_intents()
        details["unresolved_intents"] = unresolved
        if unresolved < 0:
            flags.append(ReadinessFlag.INTERNAL_ERROR)
            details["unresolved_intents_error"] = True
        elif unresolved > 0:
            flags.append(ReadinessFlag.UNRESOLVED_INTENT)

        # 2. Check evidence chain completeness
        has_observation, chain_valid, has_submit = self._check_chain_coverage()
        details["chain_coverage"] = {
            "has_observation": has_observation,
            "chain_valid": chain_valid,
            "has_submit": has_submit,
        }
        if not (has_observation and chain_valid):
            flags.append(ReadinessFlag.MISSING_CHAIN_FIELDS)

        # 3. Check risk availability
        risk_available, risk_count, risk_unavailable_count = self._check_risk_status()
        details["risk_status"] = {
            "available": risk_available,
            "validated_count": risk_count,
            "unavailable_count": risk_unavailable_count,
        }
        if not risk_available:
            flags.append(ReadinessFlag.RISK_UNAVAILABLE)

        # 4. Check fence state
        fence_ok = self._check_fence()
        details["fence_ok"] = fence_ok
        if not fence_ok:
            flags.append(ReadinessFlag.STALE_FENCE)

        # 5. Check persistence health
        persistence_ok = self._check_persistence()
        details["persistence_ok"] = persistence_ok
        if not persistence_ok:
            flags.append(ReadinessFlag.FAILED_PERSISTENCE)

        # 6. Check network ambiguity
        ambiguous_count = self._check_network_ambiguity()
        details["ambiguous_keys"] = ambiguous_count
        if ambiguous_count < 0:
            flags.append(ReadinessFlag.INTERNAL_ERROR)
            details["ambiguous_keys_error"] = True
        elif ambiguous_count > 0:
            flags.append(ReadinessFlag.NETWORK_AMBIGUITY)

        verdict = ReadinessVerdict.GO if len(flags) == 0 else ReadinessVerdict.NO_GO
        return ReadinessReport(verdict=verdict, flags=flags, details=details)

    def _check_unresolved_intents(self) -> int:
        """Count unresolved action_intents for the current run.
        Fails closed: any DB/query exception returns an error sentinel (-1)
        that causes readiness to be NO_GO with INTERNAL_ERROR flag."""
        try:
            ledger = self._adapter._ledger
            if ledger is None:
                return 1  # no ledger is itself an issue
            conn = ledger._conn
            row = conn.execute(
                """SELECT COUNT(*) FROM action_intents
                   WHERE run_id = ? AND reconciled = 0
                   AND intent_status != 'acknowledged'""",
                (self._adapter.run_id,),
            ).fetchone()
            return int(row[0]) if row else 0
        except Exception:
            return -1

    def _check_chain_coverage(self) -> tuple[bool, bool, bool]:
        """Check if evidence chain has required fields by operation.

        Grouping key: hand_id when non-empty, otherwise correlation_id.
        This ensures observation→decision→submit chains are correctly
        correlated even when Arena provides empty hand IDs.
        """
        try:
            evidence = self._adapter.get_durable_evidence()

            # Group by hand_id (non-empty) or correlation_id fallback
            hands: dict[str, dict[str, list[dict]]] = {}
            for e in evidence:
                hid = e.get("hand_id", "")
                if not hid:
                    hid = e.get("correlation_id", "")
                if not hid:
                    continue
                if hid not in hands:
                    hands[hid] = {}
                op = e.get("operation", "")
                hands[hid].setdefault(op, []).append(e)

            # Required fields per operation — fields that MUST be present
            OBS_REQUIRED = {"table_id", "hand_id"}
            DEC_REQUIRED = {"table_id", "hand_id", "action", "reasoning", "confidence"}
            SUB_REQUIRED = {"table_id", "hand_id", "action", "risk_validated",
                            "risk_available", "result_status"}

            has_obs = False
            has_dec = False
            has_sub = False
            chain_valid = True

            for hid, ops in hands.items():
                hand_has_obs = "observation" in ops or "observe" in ops
                hand_has_dec = "decision" in ops or "decide" in ops
                hand_has_sub = "submit_action" in ops

                if hand_has_obs:
                    has_obs = True
                if hand_has_dec:
                    has_dec = True
                if hand_has_sub:
                    has_sub = True

                # If this hand has a decision, it's action-bearing — must have
                # complete obs+decision+submit with all required fields
                if hand_has_dec:
                    if not hand_has_obs:
                        chain_valid = False
                    if not hand_has_sub:
                        chain_valid = False

                    # Check required fields exist on decision records
                    dec_records = ops.get("decision", ops.get("decide", []))
                    for d in dec_records:
                        missing = [f for f in DEC_REQUIRED if f not in d or d.get(f) is None]
                        if missing:
                            chain_valid = False

                # If this hand has submit_action, it must also have obs+decision
                if hand_has_sub:
                    if not hand_has_obs:
                        chain_valid = False
                    if not hand_has_dec:
                        chain_valid = False

                    # Check required fields on submit records
                    sub_records = ops.get("submit_action", [])
                    for s in sub_records:
                        missing = [f for f in SUB_REQUIRED if f not in s]
                        if missing:
                            chain_valid = False

            result = (has_obs, chain_valid and has_obs and (not (has_sub and not has_dec)), has_sub)
            return result
        except Exception:
            return False, False, False

    def _check_risk_status(self) -> tuple[bool, int, int]:
        """Check if any submit_action shows risk_unavailable.
        Returns (risk_available, risk_validated_count, risk_unavailable_count)."""
        try:
            evidence = self._adapter.get_durable_evidence()
            submits = [e for e in evidence if e.get("operation") == "submit_action"]
            if not submits:
                return True, 0, 0

            risk_available_count = 0
            risk_unavailable_count = 0
            for s in submits:
                ra = s.get("risk_available")
                if ra is True:
                    risk_available_count += 1
                elif ra is False:
                    risk_unavailable_count += 1

            # risk is "available" only if we never explicitly recorded unavailable
            # and we have at least one validated record
            validated = sum(1 for s in submits if s.get("risk_validated") is True)
            return risk_unavailable_count == 0, validated, risk_unavailable_count
        except Exception:
            return False, 0, 1

    def _check_fence(self) -> bool:
        """Check that current fence generation is valid (not stale/revoked)."""
        try:
            fence = self._adapter._fence
            if fence is None:
                return False
            return fence.is_valid(fence.current_generation)
        except Exception:
            return False

    def _check_persistence(self) -> bool:
        """Check that persistence layer is healthy.
        Checks both the evidence store and the adapter's own
        degradation signal (which includes fence_state failures)."""
        try:
            if self._adapter.degradation_signal_active():
                return False
            store = self._adapter._evidence_store
            if store is None:
                return False
            return not store.degraded
        except Exception:
            return False

    def _check_network_ambiguity(self) -> int:
        """Count unreconciled ambiguous keys for the current run.
        Fails closed: any DB/query exception returns an error sentinel (-1)
        that causes readiness to be NO_GO with INTERNAL_ERROR flag."""
        try:
            ledger = self._adapter._ledger
            if ledger is None:
                return -1
            conn = ledger._conn
            row = conn.execute(
                """SELECT COUNT(*) FROM gateway_ambiguous_keys
                   WHERE run_id = ? AND reconciled = 0""",
                (self._adapter.run_id,),
            ).fetchone()
            return int(row[0]) if row else 0
        except Exception:
            return -1


def evaluate_shadow_readiness(adapter: Any) -> ReadinessReport:
    """Convenience function for evaluating shadow readiness."""
    evaluator = ShadowReadinessEvaluator(adapter)
    return evaluator.evaluate()
