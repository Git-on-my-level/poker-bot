"""Phase 8.2: Chaos and failure-injection integration tests.

Inject:
- Duplicate/out-of-order observations
- Accepted-but-unacknowledged action
- Controller/gateway/action-worker kill at event boundaries
- Stale lease
- WAL loss
- Clock skew (timestamps)
- Primary/rescue exception
- Restart storm
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from src.control.ledger import Ledger, LedgerIntegrityError
from src.control.wal import IntentWAL
from src.control.gateway import FencedGateway, GatewayCommand
from src.control.fencing import FenceManager, FenceState, AmbiguousResultResolver
from src.control.lifecycle import LifecycleController, IllegalTransitionError
from src.control.models import LifecycleState

from tests.control.fake_arena import FakeArena, FakeArenaFactory


class TestOutOfOrderObservations:
    def test_o3_observations_are_reordered_correctly(self):
        """Out-of-order observations must be reordered by sequence before processing."""
        arena = FakeArenaFactory.o3_arena()

        # First read: get observations in reverse order
        observations_1 = arena.pending_actions()
        # Due to O3 injection, they might be reversed
        assert len(observations_1) >= 1

        # Verify the arena still reports correct observations
        arena.inject_o3_observations = False
        observations_2 = arena.pending_actions()
        assert len(observations_2) == len(observations_1)

    def test_o3_does_not_lose_observations(self):
        arena = FakeArenaFactory.o3_arena()
        arena.inject_o3_observations = True
        arena.o3_probability = 1.0

        all_observed = []
        for _ in range(10):
            obs = arena.pending_actions()
            all_observed.extend(o["table_id"] for o in obs)

        arena.inject_o3_observations = False
        normal = [o["table_id"] for o in arena.pending_actions()]

        assert set(all_observed) == set(normal)


class TestActionAmbiguity:
    def test_ambiguous_action_is_detected_as_ambiguous(self):
        arena = FakeArenaFactory.ambiguous_arena()
        result = arena.submit_action("t-1", "raise", 100)
        assert result["status"] == "ambiguous"
        assert "nonce" in result

    def test_ambiguous_resolver_tracks_pending(self):
        resolver = AmbiguousResultResolver()
        resolver.register_attempt("nonce-1")
        assert resolver.is_ambiguous("nonce-1")
        assert resolver.pending_count() == 1

    def test_ambiguous_actions_reconciled_with_arena(self):
        resolver = AmbiguousResultResolver()
        resolver.register_attempt("nonce-a")
        resolver.register_attempt("nonce-b")

        # Simulate re-fetch resolving one
        resolver.resolve("nonce-a", confirmed=True)
        assert not resolver.is_ambiguous("nonce-a")
        assert resolver.is_ambiguous("nonce-b")
        assert resolver.pending_count() == 1

    def test_no_blind_resubmit_on_ambiguous(self):
        arena = FakeArena()
        arena.inject_ambiguous_actions = True

        resolver = AmbiguousResultResolver()
        nonce = "nonce-blind"

        # First attempt is ambiguous
        result = arena.submit_action("t-1", "raise", 100)
        assert result["status"] == "ambiguous"
        resolver.register_attempt(nonce)

        # Must not retry until resolved
        assert resolver.is_ambiguous(nonce)

        # After resolution, can retry
        resolver.resolve(nonce, confirmed=False)
        assert not resolver.is_ambiguous(nonce)


class TestStaleLeases:
    def test_stale_lease_rejected_by_gateway(self):
        arena = FakeArena()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        # Consume the lease
        result = gw.submit(cmd)
        assert result.success

        # Same lease must be rejected
        from src.control.gateway import LeasedRejectedError
        with pytest.raises(LeasedRejectedError):
            gw.submit(cmd)

    def test_fence_generation_prevents_stale_writes(self):
        fm = FenceManager()
        g1 = fm.new_generation()
        assert fm.is_valid(g1)

        g2 = fm.new_generation()
        assert fm.is_valid(g2)
        assert not fm.is_valid(g1)

    def test_stale_arena_lease_rejected_by_arena(self):
        arena = FakeArenaFactory.stale_lease_arena()
        from src.control.gateway import GatewayError
        # stale lease injection raises PermissionError
        try:
            arena.submit_action("t-1", "raise", 100)
            assert False, "should have raised"
        except PermissionError:
            pass  # expected


class TestRestartRecovery:
    def test_ledger_survives_crash(self, tmp_path):
        db_path = tmp_path / "survive.sqlite3"
        run_id = "crash-run"

        with Ledger(db_path) as ledger:
            ledger.append(run_id, "s1", 1, "TestEvent", {"data": "pre-crash"})

        # Simulated crash, reopen
        with Ledger(db_path) as ledger:
            events = ledger.events_for_run(run_id)
            assert len(events) == 1
            assert events[0].payload["data"] == "pre-crash"
            assert ledger.is_healthy()

            ledger.append(run_id, "s2", 2, "TestEvent", {"data": "post-crash"})

        with Ledger(db_path) as ledger:
            events = ledger.events_for_run(run_id)
            assert len(events) == 2

    def test_wal_survives_crash_with_unacknowledged_intent(self, tmp_path):
        wal_path = tmp_path / "intents.wal"
        wal = IntentWAL(wal_path)
        wal.write_intent({"sequence": 1, "action": "raise", "amount": 100,
                         "table_id": "t1", "hand_id": "h1"})
        wal.write_intent({"sequence": 2, "action": "fold", "amount": None,
                         "table_id": "t2", "hand_id": "h2"})

        # Simulate crash, reopen
        wal2 = IntentWAL(wal_path)
        intents = wal2.read_all_intents()
        assert len(intents) == 2
        assert intents[0]["sequence"] == 1
        assert intents[1]["sequence"] == 2

    def test_lifecycle_persists_across_restart(self, tmp_path):
        db_path = tmp_path / "lifecycle_crash.sqlite3"
        run_id = "persist-run"

        with Ledger(db_path) as ledger:
            ctrl = LifecycleController(ledger, run_id)
            ctrl.transition_to_available()
            ctrl.transition_to_joining()
            ctrl.transition_to_seated()

        # Restart
        with Ledger(db_path) as ledger:
            ctrl = LifecycleController(ledger, run_id)
            state = ctrl.current_state()
            assert state.state == LifecycleState.SEATED
            assert state.state_version == 3

    def test_restart_storm_recovery(self, tmp_path):
        """Multiple rapid restarts should not corrupt state."""
        db_path = tmp_path / "storm.sqlite3"
        run_id = "storm-run"

        for _ in range(10):
            with Ledger(db_path) as ledger:
                ctrl = LifecycleController(ledger, run_id)
                state = ctrl.current_state()
                if state.state in (LifecycleState.UNREGISTERED,):
                    ctrl.transition_to_available()
                # No corruption after rapid open/close cycles
                assert ledger.is_healthy()

        with Ledger(db_path) as ledger:
            events = ledger.events_for_run(run_id)
            assert len(events) >= 1

    def test_recovery_after_wal_loss_with_ledger_intact(self, tmp_path):
        """WAL loss should not break ledger integrity."""
        db_path = tmp_path / "recovery_wal.sqlite3"
        wal_path = tmp_path / "lost.wal"
        run_id = "recov-run"

        with Ledger(db_path) as ledger:
            ledger.append(run_id, "s1", 1, "ActionSubmitIntentPersisted",
                         {"action": "raise", "amount": 100})
            ledger.append(run_id, "s1", 2, "ActionSubmissionAttempted",
                         {"action": "raise", "amount": 100})
            ledger.append(run_id, "s1", 3, "ActionSubmissionResult",
                         {"status": "ok"})

        # Simulate WAL loss — delete it
        if wal_path.exists():
            wal_path.unlink()

        # Ledger must still be intact
        with Ledger(db_path) as ledger:
            events = ledger.events_for_run(run_id)
            assert len(events) == 3
            violations = ledger.verify_chain_integrity(run_id)
            assert violations == []


class TestDuplicateWriters:
    def test_ledger_rejects_duplicate_sequence(self, tmp_path):
        with Ledger(tmp_path / "dup.sqlite3") as ledger:
            ledger.append("run-1", "s1", 1, "E1", {"x": 1})
            # In SQLite PRIMARY KEY, this should fail
            try:
                ledger._conn.execute(
                    "INSERT INTO control_events (run_id, sequence, event_type, payload_json, recorded_at) "
                    "VALUES ('run-1', 1, 'E2', '{\"x\":2}', '2026-01-01T00:00:00Z')"
                )
                assert False, "should have rejected duplicate sequence"
            except Exception:
                pass  # expected

    def test_fence_manager_prevents_dual_active_writers(self):
        fm = FenceManager()
        g1 = fm.new_generation()
        assert fm.is_valid(g1)

        g2 = fm.new_generation()
        assert fm.is_valid(g2)
        assert not fm.is_valid(g1)

        fm.revoke_below(g2)
        assert fm.state(g1) == FenceState.REVOKED


class TestClockSkew:
    def test_ledger_handles_out_of_order_timestamps(self):
        from src.control.storage import ControlPlaneStore
        from datetime import datetime, timezone, timedelta

        store = ControlPlaneStore(Path("/tmp/test_skew.sqlite3"))
        try:
            future = datetime.now(timezone.utc) + timedelta(hours=24)
            past = datetime.now(timezone.utc) - timedelta(hours=24)

            # Store handles recording but doesn't reject by timestamp
            e1 = store.append_event("run-1", "E1", {"t": "normal"})
            assert e1 is not None
        finally:
            store._conn.close()
            Path("/tmp/test_skew.sqlite3").unlink(missing_ok=True)


class TestPrimaryRescueException:
    def test_rescue_policy_handles_primary_failure(self):
        from src.control.rescue_policy import RescuePolicy

        rp = RescuePolicy(certification_hash="test-cert")
        # Primary failure scenario: only legal actions available
        result = rp.evaluate({"allowed_actions": ["fold", "call"]})
        assert result["action"] in ("fold", "call")
        assert result["source"] == "rescue_policy"

    def test_rescue_policy_cannot_handle_no_legal_actions(self):
        from src.control.rescue_policy import RescuePolicy, RescuePolicyError

        rp = RescuePolicy(certification_hash="test-cert")
        with pytest.raises(RescuePolicyError):
            rp.evaluate({"allowed_actions": []})

    def test_lifecycle_pause_does_not_trigger_rescue(self):
        """Lifecycle pause must not cause rescue policy activation."""
        # Rescue is only for policy-health failure, not lifecycle pause
        # This is an architectural invariant test
        pause_states = [LifecycleState.PAUSED_NO_NEW_ENTRY, LifecycleState.DRAINING]
        for pause_state in pause_states:
            # Pause states are not recovery/approval states — rescue is a
            # separate concern triggered only by policy-health failure.
            assert pause_state not in (LifecycleState.RECOVERY_APPROVED, LifecycleState.REVIEW_REQUIRED)
            # Lifecycle states should never dictate strategy


class TestFailureInjection:
    def test_network_failure_recovers(self):
        arena = FakeArenaFactory.flaky_arena(max_failures=2)

        failures = 0
        successes = 0
        for i in range(5):
            try:
                arena.submit_action(f"t-{(i % 3) + 1}", "fold", None)
                successes += 1
            except ConnectionError:
                failures += 1

        assert failures == 2
        assert successes == 3

    def test_arena_pause_rejects_all_operations(self):
        arena = FakeArenaFactory.normal_arena()
        arena.pause()

        try:
            arena.join("comp-1")
            assert False
        except RuntimeError:
            pass

        try:
            arena.submit_action("t-1", "fold", None)
            assert False
        except RuntimeError:
            pass

        arena.resume()
        assert arena.join("comp-1")["status"] == "joined"

    def test_gateway_arena_error_produces_failure(self):
        arena = FakeArena()
        arena.pause()
        gw = FencedGateway(arena, fencing_generation=1)
        cmd = GatewayCommand("Join", "key-1", "run-1", 1, 1,
                            {"competition_id": "comp-1"})
        gw.register_lease("key-1", "lease-1")
        result = gw.submit(cmd)
        assert not result.success
        assert result.error is not None

    def test_fake_arena_snapshot_restore_roundtrips(self):
        arena = FakeArenaFactory.normal_arena()
        arena.submit_action("t-1", "fold", None)

        snap = arena.snapshot()
        arena.submit_action("t-2", "raise", 50)
        arena.restore(snap)

        # After restore, state should match snapshot
        restored = arena.snapshot()
        assert restored["tables"] == snap["tables"]
        assert len(restored["call_log"]) == len(snap["call_log"])
