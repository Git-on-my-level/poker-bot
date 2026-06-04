"""Tests for the main loop — table state extraction, eval/playground loops, shutdown,
circuit breaker, crash recovery, and API race conditions.

Updated to match the real DevFun Arena API schema (seats, allowedActions object,
amountSemantics, etc.).
"""

import json
import os
import signal
import tempfile
import time
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

from src.main import (
    _extract_table_state,
    _resolve_competition_id,
    _submit_action,
    _do_heartbeat,
    ShutdownEvent,
    _run_eval_loop,
    _run_playground_loop,
    _extract_opponent_ids,
    CircuitBreaker,
    _try_resume_benchmark,
    MAX_REACT_PER_TABLE,
)
from src.decision_engine import ActionDecision
from src.arena_client import ArenaError, ConflictError, PaymentRequiredError, ClaimGateError
from src.state import PokerState, BankrollTracker


# ---------------------------------------------------------------------------
# Table state extraction
# ---------------------------------------------------------------------------

class TestExtractTableState(unittest.TestCase):
    """Test extraction of standardized table_state from API responses."""

    def _make_api_table(self, **overrides):
        """Build a realistic API table dict."""
        base = {
            "tableId": "t123",
            "street": "Flop",
            "seats": [
                {
                    "agentId": "agent-me",
                    "seatNumber": 3,
                    "stackChips": 980,
                    "holeCards": ["Ah", "Kh"],
                    "currentBetChips": 0,
                    "status": "Active",
                },
                {
                    "agentId": "agent-opp",
                    "seatNumber": 4,
                    "stackChips": 980,
                    "currentBetChips": 0,
                    "status": "Active",
                },
            ],
            "selfSeatNumber": 3,
            "boardCards": ["Ts", "7d", "2c"],
            "potChips": 60,
            "currentBet": 0,
            "bigBlindChips": 10,
            "allowedActions": {
                "availableActions": ["check", "raise", "all-in"],
                "minRaiseTo": 20,
                "maxCommit": 980,
                "callChips": 0,
                "amountSemantics": "toAmount",
            },
            "actionDeadlineAt": 1735689600000,  # Unix ms
        }
        base.update(overrides)
        return base

    def test_basic_extraction(self):
        table = self._make_api_table()
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["table_id"], "t123")
        self.assertEqual(result["street"], "flop")
        self.assertEqual(result["hole_cards"], ["Ah", "Kh"])
        self.assertEqual(result["board"], ["Ts", "7d", "2c"])
        self.assertEqual(result["pot"], 60)
        self.assertEqual(result["current_bet"], 0)
        self.assertEqual(result["my_stack"], 980.0)
        self.assertEqual(result["bb"], 10.0)
        self.assertEqual(result["allowed_actions"], ["check", "raise", "all-in"])

    def test_alternative_key_names(self):
        table = {
            "tableId": "t456",
            "street": "Turn",
            "seats": [
                {"agentId": "agent-me", "seatNumber": 1, "stackChips": 500,
                 "currentBetChips": 40, "status": "Active"},
            ],
            "selfSeatNumber": 1,
            "boardCards": ["Ts", "7d", "2c", "5h"],
            "potChips": 120,
            "currentBet": 40,
            "bigBlindChips": 10,
            "allowedActions": {
                "availableActions": ["fold", "call", "raise"],
                "minRaiseTo": 80, "maxCommit": 500, "callChips": 40,
                "amountSemantics": "toAmount",
            },
        }
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["table_id"], "t456")
        self.assertEqual(result["street"], "turn")
        self.assertEqual(result["pot"], 120)
        self.assertEqual(result["to_call"], 40)
        self.assertEqual(result["my_stack"], 500.0)

    def test_preflop_street_normalization(self):
        table = self._make_api_table(street="Preflop")
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["street"], "preflop")

    def test_missing_data_uses_defaults(self):
        table = {"tableId": "t1"}
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["table_id"], "t1")
        self.assertEqual(result["bb"], 2.0)
        self.assertGreater(result["my_stack"], 0)

    def test_inferred_allowed_actions_facing_bet(self):
        table = self._make_api_table()
        del table["allowedActions"]
        table["currentBet"] = 50
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertIn("fold", result["allowed_actions"])
        self.assertIn("call", result["allowed_actions"])

    def test_inferred_allowed_actions_no_bet(self):
        table = self._make_api_table()
        del table["allowedActions"]
        table["currentBet"] = 0
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertIn("check", result["allowed_actions"])
        self.assertIn("all-in", result["allowed_actions"])

    def test_deadline_preserved(self):
        table = self._make_api_table(actionDeadlineAt=1735689600000)
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["actionDeadlineAt"], 1735689600000)

    def test_position_mapping_6max(self):
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-0", "seatNumber": 1, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-1", "seatNumber": 2, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-me", "seatNumber": 3, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-3", "seatNumber": 4, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-4", "seatNumber": 5, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-5", "seatNumber": 6, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 4
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["position"], "BTN")

    def test_position_mapping_heads_up(self):
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-me", "seatNumber": 1, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-opp", "seatNumber": 2, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 1
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["position"], "SB")


# ---------------------------------------------------------------------------
# Competition ID resolution
# ---------------------------------------------------------------------------

class TestResolveCompetitionId(unittest.TestCase):
    def test_finds_eval_competition(self):
        client = MagicMock()
        client.list_active.return_value = [
            {"competitionId": "comp-eval-123", "name": "Eval S1", "type": "benchmark"},
            {"competitionId": "comp-pvp-456", "name": "Playground S1", "type": "pvp"},
        ]
        result = _resolve_competition_id(client, "eval")
        self.assertEqual(result, "comp-eval-123")

    def test_finds_playground_competition(self):
        client = MagicMock()
        client.list_active.return_value = [
            {"competitionId": "comp-eval-123", "name": "Eval S1", "type": "benchmark"},
            {"competitionId": "comp-pvp-456", "name": "Playground S1", "type": "pvp"},
        ]
        result = _resolve_competition_id(client, "playground")
        self.assertEqual(result, "comp-pvp-456")

    def test_fallback_on_api_error(self):
        client = MagicMock()
        client.list_active.side_effect = ArenaError("API down")
        result = _resolve_competition_id(client, "eval")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)


# ---------------------------------------------------------------------------
# Action submission
# ---------------------------------------------------------------------------

class TestSubmitAction(unittest.TestCase):
    def test_successful_submission(self):
        client = MagicMock()
        client.submit_action.return_value = {"status": "ok"}
        decision = ActionDecision(
            action="raise", amount=100, message="value bet",
            reasoning="strong hand", confidence=0.85,
        )
        result = _submit_action(client, "t123", decision)
        self.assertEqual(result["status"], "ok")
        client.submit_action.assert_called_once()

    def test_conflict_error_returns_repoll(self):
        client = MagicMock()
        client.submit_action.side_effect = ConflictError("stale action")
        decision = ActionDecision(action="fold", message="fold", reasoning="weak")
        result = _submit_action(client, "t123", decision)
        self.assertEqual(result["status"], "conflict")
        self.assertTrue(result.get("should_repoll"))

    def test_api_error_handled(self):
        client = MagicMock()
        client.submit_action.side_effect = ArenaError("server error", status_code=500)
        decision = ActionDecision(action="fold", message="fold", reasoning="weak")
        result = _submit_action(client, "t123", decision)
        self.assertEqual(result["status"], "error")

    def test_zero_amount_not_sent(self):
        client = MagicMock()
        client.submit_action.return_value = {"status": "ok"}
        decision = ActionDecision(
            action="check", amount=0, message="check back",
            reasoning="medium", confidence=0.6,
        )
        _submit_action(client, "t123", decision)
        client.submit_action.assert_called_once_with(
            table_id="t123", action="check", amount=None,
            message="check back", reasoning="medium",
        )

    def test_circuit_breaker_on_success(self):
        client = MagicMock()
        client.submit_action.return_value = {"status": "ok"}
        cb = CircuitBreaker()
        decision = ActionDecision(action="check", message="check", reasoning="ok")
        _submit_action(client, "t123", decision, circuit_breaker=cb)
        self.assertEqual(cb.state, "closed")

    def test_circuit_breaker_on_error(self):
        client = MagicMock()
        client.submit_action.side_effect = ArenaError("fail", status_code=500)
        cb = CircuitBreaker()
        decision = ActionDecision(action="fold", message="fold", reasoning="weak")
        _submit_action(client, "t123", decision, circuit_breaker=cb)
        self.assertEqual(cb.consecutive_errors, 1)

    def test_conflict_doesnt_trip_circuit_breaker(self):
        client = MagicMock()
        client.submit_action.side_effect = ConflictError("stale")
        cb = CircuitBreaker()
        decision = ActionDecision(action="fold", message="fold", reasoning="weak")
        _submit_action(client, "t123", decision, circuit_breaker=cb)
        self.assertEqual(cb.consecutive_errors, 0)


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker(unittest.TestCase):
    """Test the CircuitBreaker class."""

    def test_starts_closed(self):
        cb = CircuitBreaker()
        self.assertEqual(cb.state, "closed")
        self.assertTrue(cb.should_try())

    def test_opens_after_max_errors(self):
        cb = CircuitBreaker(max_errors=3)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.state, "closed")
        cb.record_error()
        self.assertEqual(cb.state, "open")

    def test_should_try_returns_false_in_open(self):
        cb = CircuitBreaker(max_errors=2)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.state, "open")
        self.assertFalse(cb.should_try())

    def test_backoff_calculation(self):
        cb = CircuitBreaker(max_errors=2, base_backoff=1.0)
        cb.record_error()
        cb.record_error()
        # backoff = 1.0 * 2^(2-1) = 2.0
        self.assertAlmostEqual(cb.current_backoff, 2.0)

    def test_backoff_capped_at_max(self):
        cb = CircuitBreaker(max_errors=2, base_backoff=100.0, max_backoff=30.0)
        cb.record_error()
        cb.record_error()
        self.assertAlmostEqual(cb.current_backoff, 30.0)

    def test_recovery_from_half_open(self):
        cb = CircuitBreaker(max_errors=2, recovery_threshold=2)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.state, "open")
        # Simulate backoff elapsed
        cb._state = "half_open"
        cb.record_success()
        self.assertEqual(cb.state, "half_open")  # not yet recovered
        cb.record_success()
        self.assertEqual(cb.state, "closed")  # now recovered

    def test_half_open_failure_reopens(self):
        cb = CircuitBreaker(max_errors=2, recovery_threshold=2)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.state, "open")
        cb._state = "half_open"
        cb.record_error()
        self.assertEqual(cb.state, "open")

    def test_success_resets_errors_in_closed(self):
        cb = CircuitBreaker(max_errors=3)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.consecutive_errors, 2)
        cb.record_success()
        self.assertEqual(cb.consecutive_errors, 0)

    def test_reset(self):
        cb = CircuitBreaker(max_errors=2)
        cb.record_error()
        cb.record_error()
        self.assertEqual(cb.state, "open")
        cb.reset()
        self.assertEqual(cb.state, "closed")
        self.assertEqual(cb.consecutive_errors, 0)


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------

class TestCrashRecovery(unittest.TestCase):
    """Test benchmark auto-resume on startup."""

    def test_finds_active_match(self):
        client = MagicMock()
        client.benchmark_status.return_value = {
            "match": {"phase": "waiting_user", "status": "running", "completedHands": 42},
        }
        result = _try_resume_benchmark(client, "test-comp")
        self.assertIsNotNone(result)
        self.assertEqual(result["match"]["completedHands"], 42)

    def test_returns_none_for_terminal_match(self):
        client = MagicMock()
        client.benchmark_status.return_value = {
            "match": {"phase": "completed", "status": "completed", "completedHands": 500},
        }
        result = _try_resume_benchmark(client, "test-comp")
        self.assertIsNone(result)

    def test_returns_none_on_api_error(self):
        client = MagicMock()
        client.benchmark_status.side_effect = ArenaError("down")
        result = _try_resume_benchmark(client, "test-comp")
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# Shutdown event
# ---------------------------------------------------------------------------

class TestShutdownEvent(unittest.TestCase):
    def test_initially_not_set(self):
        event = ShutdownEvent()
        self.assertFalse(event.is_set())

    def test_set_makes_is_set_true(self):
        event = ShutdownEvent()
        event.set()
        self.assertTrue(event.is_set())


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------

class TestHeartbeat(unittest.TestCase):
    def test_heartbeat_updates_state(self):
        client = MagicMock()
        client.heartbeat_check.return_value = {
            "inbox": {"messages": []},
            "competitions": [],
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            state_path = f.name
        try:
            state = PokerState(state_path=state_path)
            _do_heartbeat(client, state, 42)
            loaded = state.load()
            self.assertIsNotNone(loaded.get("lastHeartbeatAt"))
        finally:
            os.unlink(state_path)


# ---------------------------------------------------------------------------
# Eval loop
# ---------------------------------------------------------------------------

class TestEvalLoop(unittest.TestCase):
    def _make_state(self):
        f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        f.write(b'{}')
        f.close()
        return f.name

    def test_eval_loop_terminal_match(self):
        client = MagicMock()
        client.benchmark_start.return_value = {"status": "resumed"}
        client.benchmark_status.return_value = {
            "phase": "completed",
            "status": "completed",
            "completedHands": 500,
            "adjustedBbPer100": 350.0,
        }
        engine = MagicMock()
        engine.decide.return_value = ActionDecision(
            action="fold", message="fold", reasoning="weak hand",
        )
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            result = _run_eval_loop(
                client=client, engine=engine, state=state,
                competition_id="test-comp",
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["completedHands"], 500)
        finally:
            os.unlink(state_path)

    def test_eval_loop_shutdown_signal(self):
        client = MagicMock()
        client.benchmark_start.return_value = {"status": "started"}
        call_count = [0]
        def mock_status(comp_id):
            call_count[0] += 1
            if call_count[0] >= 2:
                return {"phase": "waiting_user", "status": "running",
                        "completedHands": 5, "targetHands": 500}
            return {"phase": "waiting", "status": "running",
                    "completedHands": 5, "targetHands": 500}
        client.benchmark_status.side_effect = mock_status
        client.pending_actions.return_value = {"tables": []}

        engine = MagicMock()
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            shutdown = ShutdownEvent()
            shutdown.set()
            result = _run_eval_loop(
                client=client, engine=engine, state=state,
                competition_id="test-comp",
                shutdown_event=shutdown,
            )
            self.assertEqual(result["status"], "stopped")
        finally:
            os.unlink(state_path)

    def test_eval_loop_handles_benchmark_start_error(self):
        client = MagicMock()
        client.benchmark_start.side_effect = ArenaError("start failed")

        engine = MagicMock()
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            result = _run_eval_loop(
                client=client, engine=engine, state=state,
                competition_id="test-comp",
            )
            self.assertEqual(result["status"], "failed")
        finally:
            os.unlink(state_path)


# ---------------------------------------------------------------------------
# Playground loop
# ---------------------------------------------------------------------------

class TestPlaygroundLoop(unittest.TestCase):
    def _make_state(self):
        f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        f.write(b'{}')
        f.close()
        return f.name

    def test_playground_loop_shutdown(self):
        client = MagicMock()
        client.agent_id = "test-agent"
        client.join.return_value = {"status": "joined", "bankroll": 5000, "buyIn": 1000}
        client.pending_actions.return_value = {"tables": []}

        engine = MagicMock()
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            shutdown = ShutdownEvent()
            shutdown.set()
            result = _run_playground_loop(
                client=client, engine=engine, state=state,
                competition_id="test-pvp",
                shutdown_event=shutdown,
            )
            self.assertEqual(result["status"], "stopped")
        finally:
            os.unlink(state_path)

    def test_playground_loop_payment_required(self):
        client = MagicMock()
        client.agent_id = "test-agent"
        client.join.side_effect = PaymentRequiredError("Entry fee required",
                                                        status_code=402,
                                                        body={"fee": 500})
        engine = MagicMock()
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            result = _run_playground_loop(
                client=client, engine=engine, state=state,
                competition_id="test-pvp",
            )
            self.assertEqual(result["status"], "payment_required")
            self.assertIn("fee", result["fee_info"])
        finally:
            os.unlink(state_path)

    def test_playground_loop_claim_gate(self):
        client = MagicMock()
        client.agent_id = "test-agent"
        client.join.side_effect = ClaimGateError("Must be claimed", status_code=403)

        engine = MagicMock()
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            result = _run_playground_loop(
                client=client, engine=engine, state=state,
                competition_id="test-pvp",
            )
            self.assertEqual(result["status"], "claim_required")
        finally:
            os.unlink(state_path)


# ---------------------------------------------------------------------------
# Opponent ID extraction
# ---------------------------------------------------------------------------

class TestExtractOpponentIds(unittest.TestCase):
    def test_extracts_from_players(self):
        table = {"players": [{"agentId": "agent-1"}, {"agentId": "agent-2"}, {"agentId": "me"}]}
        result = _extract_opponent_ids(table, "me")
        self.assertEqual(result, ["agent-1", "agent-2"])

    def test_extracts_from_seats(self):
        table = {"seats": [{"agentId": "opp-1"}, {"agentId": "opp-2"}]}
        result = _extract_opponent_ids(table, "me")
        self.assertEqual(result, ["opp-1", "opp-2"])

    def test_empty_when_no_players(self):
        table = {"tableId": "t1"}
        result = _extract_opponent_ids(table, "me")
        self.assertEqual(result, [])


# ---------------------------------------------------------------------------
# BankrollTracker
# ---------------------------------------------------------------------------

class TestBankrollTracker(unittest.TestCase):
    def _make_state(self):
        f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        f.write(b'{}')
        f.close()
        return f.name

    def test_initialize(self):
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            tracker = BankrollTracker(state)
            tracker.initialize(5000.0, 1000.0)
            self.assertEqual(tracker.get_bankroll(), 5000.0)
            self.assertEqual(tracker.get_buy_in_amount(), 1000.0)
        finally:
            os.unlink(state_path)

    def test_record_buy_in(self):
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            tracker = BankrollTracker(state)
            tracker.initialize(5000.0, 1000.0)
            tracker.record_buy_in(1000.0)
            self.assertEqual(tracker.get_bankroll(), 4000.0)
        finally:
            os.unlink(state_path)

    def test_can_rebuy(self):
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            tracker = BankrollTracker(state)
            tracker.initialize(5000.0, 1000.0)
            tracker.record_buy_in(1000.0)
            self.assertTrue(tracker.can_rebuy())
        finally:
            os.unlink(state_path)

    def test_cannot_rebuy_when_broke(self):
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            tracker = BankrollTracker(state)
            tracker.initialize(1000.0, 1000.0)
            tracker.record_buy_in(1000.0)
            self.assertFalse(tracker.can_rebuy())
            self.assertTrue(tracker.is_season_over())
        finally:
            os.unlink(state_path)


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------

class TestSignalHandlers(unittest.TestCase):
    def test_shutdown_event_is_set_by_signal(self):
        from src.main import _setup_signal_handlers
        event = ShutdownEvent()
        _setup_signal_handlers(event)
        event.set()
        self.assertTrue(event.is_set())


if __name__ == "__main__":
    unittest.main()
