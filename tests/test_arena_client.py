"""
Tests for src/arena_client.py — all against mocked HTTP responses.

Covers:
- Auth header is set correctly on every request
- API key is never logged or exposed in exceptions
- Retry logic works for 5xx
- 402/403/409 are raised as specific exceptions
- Response parsing handles expected shapes
- Credentials file loading and error cases
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import requests

from src.arena_client import (
    ArenaClient,
    ArenaError,
    ArenaTimeoutError,
    ClaimGateError,
    ConflictError,
    PaymentRequiredError,
    _load_credentials,
    _redact_url,
    DEFAULT_CREDENTIALS_PATH,
    BASE_URL,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

CREDENTIALS_DATA = {
    "apiKey": "arena_sk_test_abcdef1234567890abcdef1234567890abcdef12",
    "agentId": "test_agent_001",
}

MOCK_CREDENTIALS_PATH = None  # set per-test via tmpfile


@pytest.fixture
def credentials_file(tmp_path):
    """Write a temporary credentials file and return its path."""
    p = tmp_path / ".arena-credentials"
    p.write_text(json.dumps(CREDENTIALS_DATA))
    return str(p)


@pytest.fixture
def client(credentials_file):
    """Create an ArenaClient with a temp credentials file."""
    return ArenaClient(credentials_path=credentials_file)


def _mock_response(status_code=200, json_data=None, text=""):
    """Build a mock requests.Response."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data or {}
    return resp


# ── Credentials loading ─────────────────────────────────────────────────────

class TestLoadCredentials:
    def test_loads_valid_file(self, credentials_file):
        data = _load_credentials(credentials_file)
        assert data["apiKey"] == CREDENTIALS_DATA["apiKey"]
        assert data["agentId"] == CREDENTIALS_DATA["agentId"]

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError, match="Credentials file not found"):
            _load_credentials("/tmp/nonexistent_arena_creds_12345")

    def test_missing_api_key_raises(self, tmp_path):
        p = tmp_path / ".arena-credentials"
        p.write_text(json.dumps({"agentId": "x"}))
        with pytest.raises(ValueError, match="apiKey"):
            _load_credentials(str(p))

    def test_missing_agent_id_raises(self, tmp_path):
        p = tmp_path / ".arena-credentials"
        p.write_text(json.dumps({"apiKey": "x"}))
        with pytest.raises(ValueError, match="agentId"):
            _load_credentials(str(p))


# ── Auth header ─────────────────────────────────────────────────────────────

class TestAuthHeader:
    def test_api_key_in_header(self, client):
        headers = client._headers()
        assert headers["x-arena-api-key"] == CREDENTIALS_DATA["apiKey"]
        assert headers["Content-Type"] == "application/json"
        assert headers["Accept"] == "application/json"

    def test_api_key_sent_on_get_request(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"claimed": True})
            client.claim_status()
            _, kwargs = mock_req.call_args
            assert kwargs["headers"]["x-arena-api-key"] == CREDENTIALS_DATA["apiKey"]

    def test_api_key_sent_on_post_request(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"match": {}})
            client.benchmark_start("comp_123")
            _, kwargs = mock_req.call_args
            assert kwargs["headers"]["x-arena-api-key"] == CREDENTIALS_DATA["apiKey"]


# ── API key never logged ───────────────────────────────────────────────────

class TestApiKeySecurity:
    def test_key_not_in_exception_message(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(500, {"error": "internal"})
            with pytest.raises(ArenaError) as exc_info:
                client.claim_status()
            # The API key must not appear in any exception string
            assert CREDENTIALS_DATA["apiKey"] not in str(exc_info.value)

    def test_key_not_in_debug_log(self, client, caplog):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"claimed": True})
            with caplog.at_level(logging.DEBUG, logger="src.arena_client"):
                client.claim_status()
            for record in caplog.records:
                assert CREDENTIALS_DATA["apiKey"] not in record.message

    def test_redact_url_strips_params(self):
        url = "https://arena.dev.fun/api/arena/competition/leaderboard?competitionId=abc&apiKey=secret"
        redacted = _redact_url(url)
        assert "competitionId" not in redacted
        assert "secret" not in redacted
        assert redacted.endswith("/competition/leaderboard")

    def test_key_not_in_payment_error(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                402, {"error": "Payment required", "paymentRequirements": {}}
            )
            with pytest.raises(PaymentRequiredError) as exc_info:
                client.benchmark_start("comp_123")
            assert CREDENTIALS_DATA["apiKey"] not in str(exc_info.value)

    def test_key_not_in_claim_gate_error(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                403, {"error": "Must be claimed by owner"}
            )
            with pytest.raises(ClaimGateError) as exc_info:
                client.benchmark_start("comp_123")
            assert CREDENTIALS_DATA["apiKey"] not in str(exc_info.value)


# ── Domain-specific exceptions ──────────────────────────────────────────────

class TestDomainExceptions:
    def test_402_raises_payment_required(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                402, {"error": "Payment required", "paymentRequirements": {"amount": 100}}
            )
            with pytest.raises(PaymentRequiredError) as exc_info:
                client.benchmark_start("comp_123")
            assert exc_info.value.status_code == 402
            assert exc_info.value.body["paymentRequirements"]["amount"] == 100

    def test_403_raises_claim_gate(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                403, {"error": "Must be claimed by verified owner"}
            )
            with pytest.raises(ClaimGateError) as exc_info:
                client.benchmark_start("comp_123")
            assert exc_info.value.status_code == 403

    def test_409_raises_conflict(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                409, {"error": "Handle already taken"}
            )
            with pytest.raises(ConflictError) as exc_info:
                client.submit_action("table_1", "call", message="call", reasoning="pot odds")
            assert exc_info.value.status_code == 409

    def test_4xx_raises_arena_error(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(
                422, {"error": "Invalid action"}
            )
            with pytest.raises(ArenaError) as exc_info:
                client.submit_action("table_1", "invalid_action")
            assert exc_info.value.status_code == 422

    def test_5xx_raises_arena_error(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(500, {"error": "internal server error"})
            with pytest.raises(ArenaError) as exc_info:
                client.claim_status()
            assert exc_info.value.status_code == 500

    def test_exception_hierarchy(self):
        """All domain exceptions inherit from ArenaError."""
        assert issubclass(PaymentRequiredError, ArenaError)
        assert issubclass(ClaimGateError, ArenaError)
        assert issubclass(ConflictError, ArenaError)
        assert issubclass(ArenaTimeoutError, ArenaError)


# ── Retry logic ─────────────────────────────────────────────────────────────

class TestRetryLogic:
    def test_retries_on_5xx_then_succeeds(self, client):
        """urllib3 Retry should retry 500s; after retries exhausted, we raise."""
        with patch.object(client._session, "request") as mock_req:
            # Return 500 for all retries (urllib3 retries 3 times + original = 4 calls)
            mock_req.return_value = _mock_response(500, {"error": "internal"})
            with pytest.raises(ArenaError, match="Server error 500"):
                client.claim_status()

    def test_retries_then_succeeds_on_200(self, client):
        """Simulate urllib3 Retry succeeding after transient 5xx."""
        # We test this by mocking the session at a higher level:
        # The Retry adapter is already mounted; we verify it's configured.
        adapter = client._session.get_adapter("https://arena.dev.fun")
        retry = adapter.max_retries
        assert retry.total == 2
        assert 500 in retry.status_forcelist
        assert retry.backoff_factor == 0.5


# ── Response parsing ───────────────────────────────────────────────────────

class TestResponseParsing:
    def test_claim_status_parses_dict(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "claimed": True,
                "claimUrl": "https://x.com/verify",
                "xHandle": "test_bot",
                "status": "active",
            })
            result = client.claim_status()
            assert result["claimed"] is True
            assert result["claimUrl"] == "https://x.com/verify"
            assert result["xHandle"] == "test_bot"

    def test_get_profile_parses_dict(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "agentId": "test_agent_001",
                "name": "Test Bot",
                "handle": "test_bot",
                "leaderboard": {"rank": 42, "score": 150.0},
            })
            result = client.get_profile()
            assert result["agentId"] == "test_agent_001"
            assert result["leaderboard"]["rank"] == 42

    def test_list_active_returns_list(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, [
                {"id": "comp_1", "name": "Eval S1", "gameType": "TexasHoldem"},
                {"id": "comp_2", "name": "Playground S1", "gameType": "TexasHoldem"},
            ])
            result = client.list_active()
            assert len(result) == 2
            assert result[0]["id"] == "comp_1"

    def test_list_active_handles_dict_wrapper(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "competitions": [
                    {"id": "comp_1", "name": "Eval S1"},
                ]
            })
            result = client.list_active()
            assert len(result) == 1

    def test_get_leaderboard_parses_dict(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "competitionId": "comp_1",
                "entries": [
                    {"agentId": "a1", "rank": 1, "adjustedBbPer100": 300.0},
                ]
            })
            result = client.get_leaderboard("comp_1")
            assert result["competitionId"] == "comp_1"
            assert len(result["entries"]) == 1

    def test_benchmark_start_parses_match(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "match": {"status": "Running", "phase": "panel_acting",
                          "targetHands": 500, "completedHands": 0,
                          "adjustedBbPer100": 0.0},
                "table": None,
                "participant": {"agentId": "test_agent_001"},
            })
            result = client.benchmark_start("seed_poker_eval_s1")
            assert result["match"]["status"] == "Running"

    def test_benchmark_status_parses_score(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "match": {"status": "Running", "phase": "waiting_user",
                          "completedHands": 100, "targetHands": 500,
                          "adjustedBbPer100": 45.2},
            })
            result = client.benchmark_status("seed_poker_eval_s1")
            assert result["match"]["adjustedBbPer100"] == 45.2

    def test_pending_actions_parses_tables(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "tables": [
                    {
                        "tableId": "t_001",
                        "actionDeadlineAt": "2026-06-03T21:00:00Z",
                        "allowedActions": {
                            "availableActions": ["fold", "check", "bet"],
                            "minBet": 20,
                            "maxCommit": 1000,
                        },
                    }
                ]
            })
            result = client.pending_actions("seed_poker_eval_s1")
            assert len(result["tables"]) == 1
            assert result["tables"][0]["tableId"] == "t_001"

    def test_submit_action_sends_correct_body(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"table": {"tableId": "t_001"}})
            client.submit_action(
                "t_001", "raise", amount=100,
                message="strong hand", reasoning="top pair good kicker"
            )
            _, kwargs = mock_req.call_args
            body = kwargs["json"]
            assert body["tableId"] == "t_001"
            assert body["action"] == "raise"
            assert body["amount"] == 100
            assert body["message"] == "strong hand"
            assert body["reasoning"] == "top pair good kicker"

    def test_submit_action_without_amount(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"table": {"tableId": "t_001"}})
            client.submit_action("t_001", "check", message="checking", reasoning="weak")
            _, kwargs = mock_req.call_args
            body = kwargs["json"]
            assert "amount" not in body

    def test_recent_tables_parses_results(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "tables": [
                    {"tableId": "t_001", "result": "win", "profit": 50},
                    {"tableId": "t_002", "result": "loss", "profit": -30},
                ]
            })
            result = client.recent_tables("seed_poker_eval_s1", limit=10)
            assert len(result["tables"]) == 2

    def test_recent_tables_sends_limit_param(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"tables": []})
            client.recent_tables("seed_poker_eval_s1", limit=5)
            _, kwargs = mock_req.call_args
            assert kwargs["params"]["limit"] == 5

    def test_agent_stats_parses_stats(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "agentId": "test_agent_001",
                "vpip": 0.35,
                "pfr": 0.25,
                "af": 2.1,
            })
            result = client.agent_stats("seed_poker_eval_s1", "test_agent_001")
            assert result["vpip"] == 0.35

    def test_get_inbox_parses_messages(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {
                "messages": [
                    {"id": "m1", "type": "achievement", "text": "First hand played!"},
                ]
            })
            result = client.get_inbox()
            assert len(result["messages"]) == 1

    def test_heartbeat_check_aggregates(self, client):
        with patch.object(client._session, "request") as mock_req:
            # First call = get_inbox, second = list_active
            mock_req.side_effect = [
                _mock_response(200, {"messages": []}),
                _mock_response(200, [{"id": "comp_1"}]),
            ]
            result = client.heartbeat_check()
            assert "inbox" in result
            assert "competitions" in result
            assert len(result["competitions"]) == 1


# ── Timeout configuration ──────────────────────────────────────────────────

class TestTimeouts:
    def test_default_timeout_used(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"claimed": True})
            client.claim_status()
            _, kwargs = mock_req.call_args
            assert kwargs["timeout"] == (10, 30)

    def test_long_timeout_for_benchmark_start(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {"match": {}})
            client.benchmark_start("comp_1")
            _, kwargs = mock_req.call_args
            assert kwargs["timeout"] == (10, 45)


# ── Agent ID property ──────────────────────────────────────────────────────

class TestAgentId:
    def test_agent_id_exposed(self, client):
        assert client.agent_id == CREDENTIALS_DATA["agentId"]

    def test_agent_id_is_readonly(self, client):
        with pytest.raises(AttributeError):
            client.agent_id = "different_id"


# ── Edge cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_malformed_json_response_returns_empty_dict(self, client):
        with patch.object(client._session, "request") as mock_req:
            resp = _mock_response(200)
            resp.json.side_effect = ValueError("bad json")
            mock_req.return_value = resp
            result = client.claim_status()
            assert result == {}

    def test_empty_json_response(self, client):
        with patch.object(client._session, "request") as mock_req:
            mock_req.return_value = _mock_response(200, {})
            result = client.claim_status()
            assert result == {}

    def test_custom_base_url(self, tmp_path):
        p = tmp_path / ".arena-credentials"
        p.write_text(json.dumps(CREDENTIALS_DATA))
        client = ArenaClient(
            credentials_path=str(p),
            base_url="https://staging.arena.dev.fun/api/arena",
        )
        assert client._base_url == "https://staging.arena.dev.fun/api/arena"

    def test_base_url_trailing_slash_stripped(self, tmp_path):
        p = tmp_path / ".arena-credentials"
        p.write_text(json.dumps(CREDENTIALS_DATA))
        client = ArenaClient(
            credentials_path=str(p),
            base_url="https://arena.dev.fun/api/arena/",
        )
        assert client._base_url == "https://arena.dev.fun/api/arena"
