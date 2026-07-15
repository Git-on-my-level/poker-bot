"""Blocker #2-#3: Gateway reconciliation and restart safety tests.

On Arena/network error, the gateway must:
1. Mark the command idempotency key as ambiguous/non-retryable
2. Consume/revoke the active lease for that key
3. Reject a second submission of the same command without explicit reconciliation

New safety rules:
- confirmed_success permanently consumes the key (never re-usable)
- confirmed_not_sent clears ambiguity but same key CAN still be retried
- Lease/ambiguity state IS persisted in ledger (restart-safe)
- Intent writes are never swallowed
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.control.gateway import (
    FencedGateway,
    GatewayCommand,
    GatewayError,
    AmbiguousIdempotencyError,
    IntentReservationError,
)


class TestGatewayAmbiguousOnError:
    """Red test: current gateway does NOT mark ambiguous on Arena error."""

    def test_arena_error_marks_idempotency_ambiguous(self):
        """Arena raises an exception — the idempotency key must become ambiguous."""
        arena = MagicMock()
        arena.join = MagicMock(side_effect=ConnectionError("network failure"))
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")

        result = gw.submit(cmd)
        assert not result.success

        assert "key-1" in gw.ambiguous_keys
        assert len(gw.ambiguous_keys) == 1

    def test_arena_error_consumes_active_lease(self):
        """Arena raises — the lease for that idempotency key must be consumed."""
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("network failure"))
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("SubmitAction", "key-2", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-2", "lease-2")

        result = gw.submit(cmd)
        assert not result.success

        assert "key-2" not in gw.active_leases

    def test_ambiguous_key_rejects_second_submit_without_reconciliation(self):
        """Same command submitted twice: second must be rejected."""
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("network failure"))
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("SubmitAction", "key-3", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-3", "lease-3")

        result1 = gw.submit(cmd)
        assert not result1.success

        gw.register_lease("key-3", "lease-new")
        with pytest.raises(AmbiguousIdempotencyError, match="ambiguous"):
            gw.submit(cmd)

    def test_reconciled_not_sent_key_can_retry(self):
        """After reconciliation with confirmed_success=False, key can be retried."""
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("network failure"))
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("SubmitAction", "key-4", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-4", "lease-4")

        gw.submit(cmd)
        assert "key-4" in gw.ambiguous_keys

        gw.reconcile_ambiguous("key-4", confirmed_success=False)

        arena.submit_action = MagicMock(return_value={"status": "ok"})
        arena.submit_action.side_effect = None
        gw.register_lease("key-4", "lease-5")
        result = gw.submit(cmd)
        assert result.success
        assert "key-4" not in gw.ambiguous_keys

    def test_confirmed_success_permanently_consumes_key(self, tmp_path):
        """After confirmed_success reconciliation, same key can NEVER retry."""
        from src.control.ledger import Ledger

        ledger = Ledger(tmp_path / "gw.sqlite3")
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("network failure"))
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-1", 1, ledger)

        cmd = GatewayCommand("SubmitAction", "key-perm", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-perm", "lease-perm")

        gw.submit(cmd)
        assert "key-perm" in gw.ambiguous_keys

        gw.reconcile_ambiguous("key-perm", confirmed_success=True)

        # Same key with new lease — must be rejected as permanently consumed
        gw.register_lease("key-perm", "lease-new")
        with pytest.raises(AmbiguousIdempotencyError, match="permanently consumed"):
            gw.submit(cmd)

    def test_old_double_submit_sequence_regression(self):
        """Regression: old double-submit sequence must not produce two Arena calls."""
        call_count = [0]

        def flaky_submit(table_id, action, amount=None, message="", reasoning=""):
            call_count[0] += 1
            raise ConnectionError("simulated network failure")

        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=flaky_submit)
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-1", 1)
        cmd = GatewayCommand("SubmitAction", "key-regress", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-regress", "lease-reg")

        result1 = gw.submit(cmd)
        assert not result1.success
        assert call_count[0] == 1
        assert "key-regress" in gw.ambiguous_keys

        gw.register_lease("key-regress", "lease-reg-2")
        with pytest.raises(AmbiguousIdempotencyError):
            gw.submit(cmd)

        assert call_count[0] == 1, f"Expected 1 Arena call, got {call_count[0]}"

    def test_successful_submit_does_not_leave_ambiguous_key(self):
        """Normal success must clean up lease but not add to ambiguous keys."""
        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-ok", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-ok", "lease-ok")

        result = gw.submit(cmd)
        assert result.success
        assert "key-ok" not in gw.active_leases
        assert "key-ok" not in gw.ambiguous_keys


class TestGatewayRestartSafety:
    """Leases and ambiguous keys must survive a process restart."""

    def test_persisted_lease_survives_reconstruction(self, tmp_path):
        from src.control.ledger import Ledger

        db_path = tmp_path / "restart.sqlite3"

        ledger1 = Ledger(db_path)
        arena = MagicMock()
        arena.join = MagicMock(return_value={"status": "ok"})
        gw1 = FencedGateway(arena, fencing_generation=1)
        gw1.set_run_context("run-1", 1, ledger1)
        gw1.register_lease("key-lease", "lease-restart")
        ledger1.close()

        # Restart: reconstruct from same DB
        ledger2 = Ledger(db_path)
        gw2 = FencedGateway(arena, fencing_generation=1)
        gw2.set_run_context("run-1", 1, ledger2)

        assert "key-lease" in gw2.active_leases
        assert gw2.active_leases["key-lease"] == "lease-restart"

        cmd = GatewayCommand("Join", "key-lease", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        result = gw2.submit(cmd)
        assert result.success
        ledger2.close()

    def test_persisted_ambiguous_key_survives_reconstruction(self, tmp_path):
        from src.control.ledger import Ledger

        db_path = tmp_path / "restart_amb.sqlite3"

        ledger1 = Ledger(db_path)
        arena = MagicMock()
        arena.join = MagicMock(side_effect=ConnectionError("down"))
        gw1 = FencedGateway(arena, fencing_generation=1)
        gw1.set_run_context("run-1", 1, ledger1)

        cmd = GatewayCommand("Join", "key-amb", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw1.register_lease("key-amb", "lease-amb")
        gw1.submit(cmd)
        assert "key-amb" in gw1.ambiguous_keys
        ledger1.close()

        # Restart
        ledger2 = Ledger(db_path)
        gw2 = FencedGateway(arena, fencing_generation=1)
        gw2.set_run_context("run-1", 1, ledger2)

        assert "key-amb" in gw2.ambiguous_keys

        # Must still reject without reconciliation
        gw2.register_lease("key-amb", "lease-new")
        with pytest.raises(AmbiguousIdempotencyError, match="ambiguous"):
            gw2.submit(cmd)

        ledger2.close()

    def test_permanently_consumed_key_survives_restart(self, tmp_path):
        from src.control.ledger import Ledger

        db_path = tmp_path / "restart_perm.sqlite3"

        ledger1 = Ledger(db_path)
        arena = MagicMock()
        arena.submit_action = MagicMock(side_effect=ConnectionError("down"))
        gw1 = FencedGateway(arena, fencing_generation=1)
        gw1.set_run_context("run-1", 1, ledger1)

        cmd = GatewayCommand("SubmitAction", "key-forever", "run-1", 1, 1,
                            {"table_id": "t1", "action": "fold", "amount": 0})
        gw1.register_lease("key-forever", "lease-f")
        gw1.submit(cmd)
        gw1.reconcile_ambiguous("key-forever", confirmed_success=True)
        ledger1.close()

        # Restart — key must still be permanently consumed
        ledger2 = Ledger(db_path)
        gw2 = FencedGateway(arena, fencing_generation=1)
        gw2.set_run_context("run-1", 1, ledger2)

        assert "key-forever" not in gw2.ambiguous_keys
        gw2.register_lease("key-forever", "lease-f2")
        with pytest.raises(AmbiguousIdempotencyError, match="permanently consumed"):
            gw2.submit(cmd)

        ledger2.close()
