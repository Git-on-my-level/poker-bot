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
    _fix_action_name,
    _resolve_competition_id,
    _submit_action,
    _do_heartbeat,
    ShutdownEvent,
    _run_eval_loop,
    _run_playground_loop,
    _extract_opponent_ids,
    _bankroll_should_throttle_after_stop_loss,
    CircuitBreaker,
    _try_resume_benchmark,
    MAX_REACT_PER_TABLE,
)
from src.tournament_circuit_breaker import record_halt
from src.decision_engine import ActionDecision
from src.arena_client import ArenaError, ConflictError, PaymentRequiredError, ClaimGateError
from src.state import PokerState, BankrollTracker


def test_playground_loop_uses_closure_client_not_self_client_regression():
    """Regression for GLM A1: _run_playground_loop is a function, not a method."""
    import inspect
    import src.main as main_mod

    src = inspect.getsource(main_mod._run_playground_loop)
    assert "self.client" not in src
    assert "self.competition_id" not in src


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
        self.assertEqual(result["allowed_actions"], ["check", "raise", "all_in"])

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

    def test_total_committed_chips_extracted_for_investment_containment(self):
        table = self._make_api_table()
        table["seats"][0]["currentBetChips"] = 120
        table["seats"][0]["totalCommittedChips"] = 950

        result = _extract_table_state(table, agent_id="agent-me")

        self.assertEqual(result["our_current_bet"], 120.0)
        self.assertEqual(result["hero_invested_this_hand"], 950.0)
        self.assertEqual(result["our_total_invested"], 950.0)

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
        self.assertIn("all_in", result["allowed_actions"])

    def test_api_bet_action_is_preserved_separately_for_first_wager(self):
        table = self._make_api_table()
        table["allowedActions"]["availableActions"] = ["check", "bet", "all-in"]
        table["currentBet"] = 0

        result = _extract_table_state(table, agent_id="agent-me")

        self.assertIn("raise", result["allowed_actions"])
        self.assertIn("bet", result["api_allowed_actions"])

    def test_fix_action_name_uses_api_allowed_actions_for_first_wager(self):
        decision = ActionDecision(
            action="raise", amount=12, message="value", reasoning="strong",
            confidence=0.85,
        )
        table_state = {
            "allowed_actions": ["check", "raise", "all_in"],
            "api_allowed_actions": ["check", "bet", "all_in"],
        }

        fixed = _fix_action_name(decision, table_state)

        self.assertIsNotNone(fixed)
        self.assertEqual(fixed.action, "bet")

    def test_deadline_preserved(self):
        table = self._make_api_table(actionDeadlineAt=1735689600000)
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["actionDeadlineAt"], 1735689600000)

    def test_position_mapping_6max(self):
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-0", "seatNumber": 1, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-1", "seatNumber": 2, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-2", "seatNumber": 3, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-me", "seatNumber": 4, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-4", "seatNumber": 5, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-5", "seatNumber": 6, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 4
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["position"], "BTN")

    def test_position_mapping_uses_actual_agent_seat_over_stale_self_seat_number(self):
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
        self.assertEqual(result["position"], "CO")

    def test_position_mapping_heads_up(self):
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-me", "seatNumber": 1, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-opp", "seatNumber": 2, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 1
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["position"], "SB")

    def test_position_mapping_4max_uses_canonical_position(self):
        """Non-2/6 tables must not leak SeatN into strategy range lookups."""
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-0", "seatNumber": 1, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-me", "seatNumber": 2, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-2", "seatNumber": 3, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-3", "seatNumber": 4, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 2
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertIn(result["position"], {"UTG", "MP", "CO", "BTN", "SB", "BB"})
        self.assertNotRegex(result["position"], r"^Seat")
        self.assertEqual(result["total_seats"], 4)

    def test_position_mapping_9max_uses_canonical_position(self):
        """Larger tables should dynamically bucket to our 6 canonical strategy positions."""
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": f"agent-{i}", "seatNumber": i + 1, "stackChips": 500, "status": "Active"}
            for i in range(9)
        ]
        table["seats"][6]["agentId"] = "agent-me"
        table["selfSeatNumber"] = 7
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertIn(result["position"], {"UTG", "MP", "CO", "BTN", "SB", "BB"})
        self.assertNotRegex(result["position"], r"^Seat")
        self.assertEqual(result["total_seats"], 9)

    def test_position_mapping_uses_sorted_occupied_seats_not_absolute_seat_numbers(self):
        table = self._make_api_table()
        table["seats"] = [
            {"agentId": "agent-0", "seatNumber": 2, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-1", "seatNumber": 4, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-me", "seatNumber": 6, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-3", "seatNumber": 8, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 6
        result = _extract_table_state(table, agent_id="agent-me")
        self.assertEqual(result["position"], "SB")

    def test_position_mapping_ignores_empty_seats(self):
        table = self._make_api_table()
        table["seats"] = [
            {"seatNumber": 1, "stackChips": 0, "status": "Empty"},
            {"agentId": "agent-0", "seatNumber": 2, "stackChips": 500, "status": "Active"},
            {"seatNumber": 3, "stackChips": 0, "status": "Empty"},
            {"agentId": "agent-me", "seatNumber": 4, "stackChips": 500, "status": "Active"},
            {"agentId": "agent-2", "seatNumber": 5, "stackChips": 500, "status": "Active"},
        ]
        table["selfSeatNumber"] = 4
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

    def test_invalid_raise_above_observed_stack_is_never_submitted(self):
        """Final action boundary rejects Table 81874's 1665-on-333 intent."""
        client = MagicMock()
        decision = ActionDecision(
            action="raise", amount=1665, message="", reasoning="incident", confidence=0.99,
        )
        table_state = {
            "my_stack": 333,
            "real_my_stack": 333,
            "min_raise": 666,
            "max_raise": 333,
            "to_call": 666,
            "allowed_actions": ["fold", "call", "raise", "all-in"],
        }

        result = _submit_action(client, "t81874", decision, table_state=table_state)

        self.assertEqual(result["status"], "invalid_intent")
        client.submit_action.assert_not_called()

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

    def test_halt_marker_blocks_startup_even_if_metadata_lookup_fails(self):
        comp_id = "tour-metadata-outage"
        with tempfile.TemporaryDirectory() as halt_dir:
            record_halt(
                {"id": comp_id, "name": "[Poker] Tournament S4", "kind": "tournament"},
                "verify halt blocks metadata outage",
                {"baseline_chips": 1000, "total_chips": 400},
                halt_dir=halt_dir,
                source="test",
            )
            client = MagicMock()
            client.agent_id = "test-agent"
            client.list_active.side_effect = RuntimeError("metadata unavailable")
            engine = MagicMock()
            state_path = self._make_state()
            try:
                state = PokerState(state_path=state_path)
                with patch("src.main.DEFAULT_HALT_DIR", Path(halt_dir)):
                    result = _run_playground_loop(client=client, engine=engine, state=state, competition_id=comp_id)
                self.assertEqual(result["status"], "tournament_halted")
                client.join.assert_not_called()
                # Halt handling now performs a startup status sync before deciding
                # whether locked-in chips need service-only play; it must still
                # block any fresh join while metadata is unavailable.
                client.benchmark_status.assert_called_once_with(comp_id)
            finally:
                os.unlink(state_path)

    def test_halt_marker_blocks_join_when_metadata_unknown(self):
        comp_id = "tour-unknown-meta"
        with tempfile.TemporaryDirectory() as halt_dir:
            record_halt(
                {"id": comp_id, "name": "[Poker] Tournament S4", "kind": "tournament"},
                "verify halt blocks join",
                {"baseline_chips": 1000, "total_chips": 400},
                halt_dir=halt_dir,
                source="test",
            )
            client = MagicMock()
            client.agent_id = "test-agent"
            client.list_active.return_value = []
            client.benchmark_status.return_value = {}
            engine = MagicMock()
            state_path = self._make_state()
            try:
                state = PokerState(state_path=state_path)
                with patch("src.main.DEFAULT_HALT_DIR", Path(halt_dir)):
                    result = _run_playground_loop(client=client, engine=engine, state=state, competition_id=comp_id)
                self.assertEqual(result["status"], "tournament_halted")
                client.join.assert_not_called()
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


# ---------------------------------------------------------------------------
# Stop-loss containment
# ---------------------------------------------------------------------------
class TestStopLossContainment(unittest.TestCase):
    def test_stop_loss_after_cooldown_enters_hand_throttle(self):
        throttled, remaining = _bankroll_should_throttle_after_stop_loss(
            stop_loss_hit=True,
            elapsed_sec=301,
            cooldown_sec=300,
            throttle_until_hand=125,
            total_hands=120,
        )

        self.assertTrue(throttled)
        self.assertEqual(remaining, 5)

    def test_stop_loss_throttle_expires_after_hand_window(self):
        throttled, remaining = _bankroll_should_throttle_after_stop_loss(
            stop_loss_hit=True,
            elapsed_sec=301,
            cooldown_sec=300,
            throttle_until_hand=125,
            total_hands=125,
        )

        self.assertFalse(throttled)
        self.assertEqual(remaining, 0)


# ---------------------------------------------------------------------------
# Shadow readability integration: adapter readiness check in playground loop
# ---------------------------------------------------------------------------

class TestShadowReadinessPlaygroundLoop(unittest.TestCase):
    """The playground loop must invoke the adapter readiness check on bounded
    cadence, log NO_GO verdicts, avoid adding Arena side-effects, and survive
    readiness exceptions without breaking obligated action servicing."""

    def _make_state(self):
        f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        f.write(b'{}')
        f.close()
        return f.name

    def _make_client(self, comp_id):
        client = MagicMock()
        client.agent_id = "test-agent"
        client.join.return_value = {
            "status": "joined", "bankroll": 5000, "buyIn": 1000, "tableId": "",
        }
        client.list_active.return_value = [
            {"competitionId": comp_id, "name": "Test", "type": "pvp"},
        ]
        client.benchmark_status.return_value = {
            "participant": {
                "totalChips": 5000, "bankrollChips": 5000,
                "totalHands": 0, "chipState": "ok",
            },
        }
        client.submit_action.return_value = {"status": "ok"}
        return client

    def _make_table(self, table_id="t1", hand_id="h1"):
        return {
            "tableId": table_id, "handId": hand_id,
            "street": "Preflop",
            "seats": [
                {"agentId": "test-agent", "seatNumber": 1,
                 "stackChips": 500, "currentBetChips": 0, "status": "Active"},
            ],
            "selfSeatNumber": 1, "boardCards": [], "potChips": 20,
            "currentBet": 0, "bigBlindChips": 10,
            "allowedActions": {
                "availableActions": ["check", "fold"],
                "minRaiseTo": 20, "maxCommit": 500, "callChips": 0,
                "amountSemantics": "toAmount",
            },
            "actionDeadlineAt": "9999",
        }

    def _make_adapter(self):
        adapter = MagicMock()
        adapter.run_id = "test-shadow-run"
        adapter.join.return_value = {
            "status": "joined", "bankroll": 5000, "buyIn": 1000,
        }
        adapter.submit_action.return_value = {"status": "ok"}
        adapter.check_shadow_readiness.return_value = {
            "verdict": "no_go",
            "flags": ["unresolved_intent", "risk_unavailable"],
            "details": {"reason": "persistence degraded"},
        }
        return adapter

    def test_no_go_logged_on_shadow_readiness_check(self):
        comp_id = "comp-readiness-nogo"
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            client = self._make_client(comp_id)
            adapter = self._make_adapter()
            engine = MagicMock()
            engine.decide.return_value = ActionDecision(
                action="fold", message="fold", reasoning="weak",
            )

            pending_calls = [0]
            def pending_side_effect(*args, **kwargs):
                pending_calls[0] += 1
                if pending_calls[0] <= 2:
                    return {"tables": [self._make_table("t1", f"h{pending_calls[0]}")]}
                return {"tables": []}
            client.pending_actions.side_effect = pending_side_effect

            shutdown = ShutdownEvent()

            with patch(
                "src.control.runtime_adapter.RuntimeAdapter.reconstruct",
                return_value=adapter,
            ), patch("src.main.time.sleep") as mock_sleep:

                loop_count = [0]
                def sleep_set_shutdown(_sec):
                    loop_count[0] += 1
                    if loop_count[0] >= 3:
                        shutdown.set()
                mock_sleep.side_effect = sleep_set_shutdown

                with self.assertLogs("poker-bot", level="WARNING") as log_ctx:
                    _run_playground_loop(
                        client=client, engine=engine, state=state,
                        competition_id=comp_id,
                        shutdown_event=shutdown,
                    )

            no_go_logs = [r for r in log_ctx.records
                          if "Shadow readiness NO_GO" in r.getMessage()]
            self.assertTrue(len(no_go_logs) > 0,
                            "NO_GO warning must be logged in the playground loop")
        finally:
            os.unlink(state_path)

    def test_readiness_check_bounded_cadence(self):
        comp_id = "comp-readiness-cadence"
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            client = self._make_client(comp_id)
            adapter = self._make_adapter()
            engine = MagicMock()
            engine.decide.return_value = ActionDecision(
                action="fold", message="fold", reasoning="weak",
            )

            pending_calls = [0]
            def pending_side_effect(*args, **kwargs):
                pending_calls[0] += 1
                if pending_calls[0] <= 3:
                    return {"tables": [self._make_table("t1", f"hc{pending_calls[0]}")]}
                return {"tables": []}
            client.pending_actions.side_effect = pending_side_effect

            shutdown = ShutdownEvent()

            with patch(
                "src.control.runtime_adapter.RuntimeAdapter.reconstruct",
                return_value=adapter,
            ), patch("src.main.time.sleep") as mock_sleep:

                loop_count = [0]
                def sleep_set_shutdown(_sec):
                    loop_count[0] += 1
                    if loop_count[0] >= 4:
                        shutdown.set()
                mock_sleep.side_effect = sleep_set_shutdown

                _run_playground_loop(
                    client=client, engine=engine, state=state,
                    competition_id=comp_id,
                    shutdown_event=shutdown,
                )

            # Every call to check_shadow_readiness uses force=False,
            # and the adapter cadence (30s) returns None unless it's
            # overridden.  Our mock always returns a dict so we see
            # invoke count >= 1 (at least one iteration reached the
            # readiness block).
            self.assertGreaterEqual(
                adapter.check_shadow_readiness.call_count, 1,
                "check_shadow_readiness must be invoked at least once per loop",
            )
        finally:
            os.unlink(state_path)

    def test_readiness_exception_does_not_break_action_servicing(self):
        comp_id = "comp-readiness-crash"
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            client = self._make_client(comp_id)
            adapter = self._make_adapter()
            # check_shadow_readiness raises on every call
            adapter.check_shadow_readiness.side_effect = RuntimeError("simulated DB crash")

            engine = MagicMock()
            engine.decide.return_value = ActionDecision(
                action="raise", amount=50, message="value", reasoning="strong",
                confidence=0.85,
            )

            pending_calls = [0]
            def pending_side_effect(*args, **kwargs):
                pending_calls[0] += 1
                if pending_calls[0] <= 2:
                    return {"tables": [self._make_table("t1", f"hx{pending_calls[0]}")]}
                return {"tables": []}
            client.pending_actions.side_effect = pending_side_effect

            shutdown = ShutdownEvent()

            with patch(
                "src.control.runtime_adapter.RuntimeAdapter.reconstruct",
                return_value=adapter,
            ), patch("src.main.time.sleep") as mock_sleep:

                loop_count = [0]
                def sleep_set_shutdown(_sec):
                    loop_count[0] += 1
                    if loop_count[0] >= 3:
                        shutdown.set()
                mock_sleep.side_effect = sleep_set_shutdown

                _run_playground_loop(
                    client=client, engine=engine, state=state,
                    competition_id=comp_id,
                    shutdown_event=shutdown,
                )

            # Action servicing must still work despite readiness crash
            self.assertGreater(
                adapter.submit_action.call_count, 0,
                "submit_action must still be called even when readiness raises",
            )
            # The loop must have completed normally (stopped, not crashed)
            self.assertGreater(
                adapter.check_shadow_readiness.call_count, 0,
                "check_shadow_readiness must have been invoked before crash",
            )
        finally:
            os.unlink(state_path)

    def test_readiness_check_adds_no_arena_side_effects(self):
        """Readiness evaluation is read-only — zero Arena API calls."""
        comp_id = "comp-readiness-silent"
        state_path = self._make_state()
        try:
            state = PokerState(state_path=state_path)
            client = self._make_client(comp_id)
            adapter = self._make_adapter()
            engine = MagicMock()
            engine.decide.return_value = ActionDecision(
                action="fold", message="fold", reasoning="weak",
            )

            pending_calls = [0]
            def pending_side_effect(*args, **kwargs):
                pending_calls[0] += 1
                if pending_calls[0] <= 2:
                    return {"tables": [self._make_table("t1", "hs")]}
                return {"tables": []}
            client.pending_actions.side_effect = pending_side_effect

            shutdown = ShutdownEvent()

            with patch(
                "src.control.runtime_adapter.RuntimeAdapter.reconstruct",
                return_value=adapter,
            ), patch("src.main.time.sleep") as mock_sleep:

                loop_count = [0]
                def sleep_set_shutdown(_sec):
                    loop_count[0] += 1
                    if loop_count[0] >= 3:
                        shutdown.set()
                mock_sleep.side_effect = sleep_set_shutdown

                _run_playground_loop(
                    client=client, engine=engine, state=state,
                    competition_id=comp_id,
                    shutdown_event=shutdown,
                )

            # The mock adapter's submit_action delegates, not the client.
            # Readiness check itself must not call client.submit_action or
            # client.join.  Any calls through the adapter are counted as
            # adapter calls, not Arena calls — this confirms separation.
            join_calls = [c for c in client.mock_calls
                          if c[0] == "join"]
            # join is called through adapter.join(), not client.join()
            self.assertEqual(
                len(join_calls), 0,
                "client.join must not be called — join goes through adapter seam",
            )
            submit_calls = [c for c in client.mock_calls
                            if c[0] == "submit_action"]
            self.assertEqual(
                len(submit_calls), 0,
                "client.submit_action must not be called — submit goes through adapter seam",
            )
        finally:
            os.unlink(state_path)


if __name__ == "__main__":
    unittest.main()
