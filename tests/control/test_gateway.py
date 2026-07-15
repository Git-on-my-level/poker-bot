"""Phase 4.1: Fenced Arena Gateway and typed commands tests.

Gateway now accepts external FenceManager, validates run_id/state_version,
and records attempted commands in action_intents.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.control.gateway import (
    FencedGateway,
    GatewayCommand,
    GatewayResult,
    FenceGenerationExpiredError,
    LeasedRejectedError,
    GatewayError,
    StateVersionMismatchError,
)


class FakeArena:
    def __init__(self, join_resp=None, rebuy_resp=None, submit_resp=None):
        self.join_resp = join_resp or {"status": "ok"}
        self.rebuy_resp = rebuy_resp or {"status": "ok"}
        self.submit_resp = submit_resp or {"status": "ok"}
        self.join_calls = []
        self.rebuy_calls = []
        self.submit_calls = []

    def join(self, competition_id):
        self.join_calls.append(competition_id)
        return self.join_resp

    def rebuy(self, competition_id):
        self.rebuy_calls.append(competition_id)
        return self.rebuy_resp

    def submit_action(self, table_id, action, amount=None, message="", reasoning=""):
        self.submit_calls.append((table_id, action, amount))
        return self.submit_resp


class TestFencedGateway:
    def test_join_with_active_lease_succeeds(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        result = gw.submit(cmd)
        assert result.success
        assert arena.join_calls == ["comp-1"]

    def test_join_without_lease_fails(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        with pytest.raises(LeasedRejectedError):
            gw.submit(cmd)

    def test_stale_fencing_generation_rejected(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=2)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 3,
                            {"competition_id": "comp-1"})
        with pytest.raises(FenceGenerationExpiredError):
            gw.submit(cmd)

    def test_rebuy_command(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Rebuy", "key-2", "run-1", 1, 1,
                            {"competition_id": "comp-2"})
        gw.register_lease("key-2", "lease-2")
        result = gw.submit(cmd)
        assert result.success
        assert arena.rebuy_calls == ["comp-2"]

    def test_submit_action_command(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("SubmitAction", "key-3", "run-1", 1, 1,
                            {"table_id": "t1", "action": "raise", "amount": 100})
        gw.register_lease("key-3", "lease-3")
        result = gw.submit(cmd)
        assert result.success
        assert arena.submit_calls == [("t1", "raise", 100)]

    def test_lease_consumed_after_success(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        gw.submit(cmd)
        with pytest.raises(LeasedRejectedError):
            gw.submit(cmd)

    def test_revoke_all_leases(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        gw.register_lease("key-1", "lease-1")
        gw.register_lease("key-2", "lease-2")
        assert gw.revoke_all_leases() == 2

    def test_unknown_command_type_raises(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("UnknownCmd", "key-1", "run-1", 1, 1, {})
        gw.register_lease("key-1", "lease-1")
        with pytest.raises(GatewayError, match="unknown command"):
            gw.submit(cmd)

    def test_gateway_is_healthy(self):
        arena = FakeArena()
        gw = FencedGateway(arena)
        assert gw.is_healthy()

    def test_arena_error_produces_failure_result(self):
        arena = FakeArena(join_resp=None)
        arena.join = MagicMock(side_effect=Exception("arena down"))
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        result = gw.submit(cmd)
        assert not result.success
        assert "arena down" in (result.error or "")

    def test_gateway_with_fence_manager_rejects_stale(self):
        from src.control.fencing import FenceManager
        arena = FakeArena()
        fm = FenceManager()
        g1 = fm.new_generation()
        gw = FencedGateway(arena, fence_manager=fm, fencing_generation=g1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, g1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        result = gw.submit(cmd)
        assert result.success

        # New generation makes old one stale
        g2 = fm.new_generation()
        cmd2 = GatewayCommand("Join", "key-2", "run-1", 1, g1,
                             {"competition_id": "comp-1"})
        gw.register_lease("key-2", "lease-2")
        with pytest.raises(FenceGenerationExpiredError):
            gw.submit(cmd2)

    def test_state_version_mismatch_rejected(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-1", 5)
        cmd = GatewayCommand("Join", "key-1", "run-1", 3, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        with pytest.raises(StateVersionMismatchError):
            gw.submit(cmd)

    def test_run_id_mismatch_rejected(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        gw.set_run_context("run-expected", 1)
        cmd = GatewayCommand("Join", "key-1", "run-wrong", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        with pytest.raises(GatewayError, match="run_id"):
            gw.submit(cmd)
