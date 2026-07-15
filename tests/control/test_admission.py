"""Phase 3.2: Admission leases and recovery approvals tests."""
from __future__ import annotations

import time

import pytest

from src.control.ledger import Ledger
from src.control.admission import AdmissionManager
from src.control.recovery import RecoveryManager


class TestAdmissionLeases:
    def test_issue_and_consume_lease(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        lease = mgr.issue_lease("run-1", "rel-1", "comp-1")
        assert lease.state == "issued"
        assert lease.consumed_at is None
        consumed = mgr.consume_lease(lease.lease_id)
        assert consumed.state == "consumed"
        assert consumed.consumed_at is not None

    def test_cannot_consume_twice(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        lease = mgr.issue_lease("run-1", "rel-1", "comp-1")
        mgr.consume_lease(lease.lease_id)
        with pytest.raises(ValueError, match="already consumed"):
            mgr.consume_lease(lease.lease_id)

    def test_revoke_unused_leases(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        mgr.issue_lease("run-1", "rel-1", "comp-1")
        mgr.issue_lease("run-1", "rel-1", "comp-2")
        assert mgr.revoke_unused_leases("run-1") == 2
        assert mgr.active_leases("run-1") == []

    def test_consumed_lease_not_revoked(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        lease = mgr.issue_lease("run-1", "rel-1", "comp-1")
        mgr.consume_lease(lease.lease_id)
        assert mgr.revoke_unused_leases("run-1") == 0

    def test_active_leases_filter(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        mgr.issue_lease("run-1", "rel-1", "comp-1")
        assert len(mgr.active_leases("run-1")) == 1

    def test_lease_expires(self, tmp_path):
        ledger = Ledger(tmp_path / "admission.sqlite3")
        mgr = AdmissionManager(ledger)
        lease = mgr.issue_lease("run-1", "rel-1", "comp-1", ttl_minutes=-1)
        with pytest.raises(ValueError, match="expired"):
            mgr.consume_lease(lease.lease_id)


class TestRecoveryApprovals:
    def test_issue_and_consume_approval(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        approval = mgr.issue_approval("run-1", "rel-1", "alice", "bob")
        assert approval.state == "issued"
        consumed = mgr.consume_approval(approval.approval_id)
        assert consumed.state == "consumed"

    def test_cannot_reuse_approval(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        approval = mgr.issue_approval("run-1", "rel-1", "alice", "bob")
        mgr.consume_approval(approval.approval_id)
        with pytest.raises(ValueError, match="already consumed"):
            mgr.consume_approval(approval.approval_id)

    def test_requires_two_distinct_humans(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        with pytest.raises(ValueError, match="distinct"):
            mgr.issue_approval("run-1", "rel-1", "alice", "alice")

    def test_approval_expires(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        approval = mgr.issue_approval("run-1", "rel-1", "alice", "bob", ttl_hours=-1)
        with pytest.raises(ValueError, match="expired"):
            mgr.consume_approval(approval.approval_id)

    def test_active_approvals_filter(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        mgr.issue_approval("run-1", "rel-1", "alice", "bob")
        assert len(mgr.active_approvals("run-1")) == 1

    def test_only_one_recovery_per_approval(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        approval = mgr.issue_approval("run-1", "rel-1", "carol", "dave")
        mgr.consume_approval(approval.approval_id)
        # Consume again should fail
        with pytest.raises(ValueError):
            mgr.consume_approval(approval.approval_id)

    def test_approval_is_release_specific(self, tmp_path):
        ledger = Ledger(tmp_path / "recovery.sqlite3")
        mgr = RecoveryManager(ledger)
        a1 = mgr.issue_approval("run-1", "rel-a", "alice", "bob")
        a2 = mgr.issue_approval("run-1", "rel-b", "alice", "bob")
        assert a1.release_id != a2.release_id
