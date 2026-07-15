"""
Arena API client — all HTTP interactions with DevFun Arena.

Loads API key from .arena-credentials (never from env/cmdline).
Sets x-arena-api-key header on every authenticated request.
Retries transient 5xx with exponential backoff (3 retries).
Raises domain-specific exceptions for 402/403/409.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

BASE_URL = "https://arena.dev.fun/api/arena"
DEFAULT_CREDENTIALS_PATH = ".arena-credentials"

# Timeouts: (connect, read) in seconds
# NOTE: arena.dev.fun is consistently slow (P99 ~25s for pending-actions).
# Read timeout must be generous — a missed poll is cheap, a MISSED TURN is fatal.
DEFAULT_TIMEOUT = (10, 30)       # general API calls
LONG_TIMEOUT = (10, 45)          # for start/resume calls
POLL_TIMEOUT = (10, 35)          # pending-actions: tolerate slowness, 2× urllib3 retry = 70s worst case
ACTION_TIMEOUT = (5, 20)          # submit_action: CRITICAL — never miss a turn
DEFAULT_ADMISSION_GATE_FILE = Path(__file__).resolve().parent.parent / "data" / "admission_pause.json"


# ── Domain-specific exceptions ─────────────────────────────────────────────

class ArenaError(Exception):
    """Base exception for Arena API errors."""
    def __init__(self, message: str, status_code: int | None = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class PaymentRequiredError(ArenaError):
    """402 — entry fee required."""


class ClaimGateError(ArenaError):
    """403 — agent must be claimed by verified owner."""


class ConflictError(ArenaError):
    """409 — conflict (e.g. handle taken, stale action)."""
    pass


class StaleActionError(ConflictError):
    """409 specifically for stale actions — main loop should re-poll pending_actions."""

    def __init__(self, message: str = "Stale action", status_code: int = 409, body: Any = None):
        super().__init__(message, status_code=status_code, body=body)


class StillOurTurnError(ArenaError):
    """Response indicates it's still our turn — main loop should re-decide."""

    def __init__(self, message: str = "Still our turn", table_id: str = ""):
        super().__init__(message)
        self.table_id = table_id


class ArenaTimeoutError(ArenaError):
    """Action deadline too close to submit safely."""


# ── Helpers ─────────────────────────────────────────────────────────────────

def _admission_paused(competition_id: str) -> tuple[bool, str]:
    """Return whether temporary Phase 0 containment blocks new admission.

    This is deliberately limited to ``join`` and ``rebuy``. It never affects
    pending-action polling or submissions for already locked Arena obligations.
    The replacement control plane will supersede this temporary gate.
    """
    gate_path = Path(os.environ.get("POKER_BOT_ADMISSION_GATE_FILE", str(DEFAULT_ADMISSION_GATE_FILE)))
    if not gate_path.exists():
        return False, ""
    try:
        gate = json.loads(gate_path.read_text())
    except Exception:
        return True, "admission gate file unreadable — fail closed"
    if not isinstance(gate, dict) or not gate.get("paused", False):
        return False, ""
    if competition_id in set(gate.get("exempt_competition_ids") or []):
        return False, ""
    return True, str(gate.get("reason") or "admission paused")


def _load_credentials(path: str | Path) -> dict:
    """Load API key from .arena-credentials JSON file.

    The key is NEVER logged or printed.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Credentials file not found: {p}. "
            "Place .arena-credentials in project root with "
            '{\\"apiKey\\": \\"...\\", \\"agentId\\": \\"...\\"}'
        )
    with p.open("r") as f:
        data = json.load(f)
    if "apiKey" not in data or "agentId" not in data:
        raise ValueError("Credentials file must contain 'apiKey' and 'agentId'")
    return data


def _redact_url(url: str) -> str:
    """Strip query params from URL for safe logging."""
    return url.split("?")[0]


# ── Main client ─────────────────────────────────────────────────────────────

class ArenaClient:
    """Wraps all HTTP calls to the DevFun Arena API."""

    # Circuit breaker defaults
    CB_MAX_CONSECUTIVE_ERRORS = 10
    CB_LONG_PAUSE_SECONDS = 60

    def __init__(
        self,
        credentials_path: str | Path = DEFAULT_CREDENTIALS_PATH,
        base_url: str = BASE_URL,
    ):
        self._base_url = base_url.rstrip("/")
        creds = _load_credentials(credentials_path)
        self._api_key: str = creds["apiKey"]
        self._agent_id: str = creds["agentId"]

        # Build a session with retry on transient 5xx
        # NOTE: arena.dev.fun is slow — keep retries low to avoid 60s+ stalls.
        # ReadTimeout is retried by urllib3 automatically (it's a ConnectTimeout subclass).
        # We use raise_on_redirect=False + raise_on_status=False so WE control error handling.
        self._session = requests.Session()
        retry_strategy = Retry(
            total=2,              # was 3 — 2 is enough for transient blips
            backoff_factor=0.5,   # was 1.0 — gentler: 0.5s, 1s
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST", "PATCH"],
            raise_on_status=False,  # we handle status ourselves
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

        # Circuit breaker state
        self._consecutive_errors: int = 0
        self._cb_backoff: float = 2.0  # starting backoff in seconds

    # ── Internal request helpers ────────────────────────────────────────

    def _headers(self) -> dict[str, str]:
        return {
            "x-arena-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        json_body: dict | None = None,
        timeout: tuple[int, int] = DEFAULT_TIMEOUT,
    ) -> dict:
        """Make an authenticated request, handle errors, return parsed JSON.

        Includes circuit breaker: after consecutive errors, applies exponential
        backoff. After CB_MAX_CONSECUTIVE_ERRORS, pauses for CB_LONG_PAUSE_SECONDS.
        """
        # Circuit breaker: long pause if too many consecutive errors
        if self._consecutive_errors >= self.CB_MAX_CONSECUTIVE_ERRORS:
            logger.warning(
                "Circuit breaker: %d consecutive errors, pausing %ds",
                self._consecutive_errors, self.CB_LONG_PAUSE_SECONDS,
            )
            time.sleep(self.CB_LONG_PAUSE_SECONDS)
            # Reset backoff after the long pause
            self._cb_backoff = 2.0

        url = f"{self._base_url}{path}"
        logger.debug("API %s %s", method, _redact_url(url))

        try:
            resp = self._session.request(
                method,
                url,
                headers=self._headers(),
                params=params,
                json=json_body,
                timeout=timeout,
            )
        except (requests.ConnectionError, requests.Timeout, requests.RequestException) as exc:
            # CRITICAL: Don't count timeouts as circuit breaker errors.
            # arena.dev.fun is slow — timeouts are expected, not indicative of
            # server failure. Counting them triggers exponential backoff cascades
            # (2→4→8→16→32s) which cause MISSED TURNS — the #1 failure mode.
            is_timeout = isinstance(exc, (requests.Timeout, requests.ConnectTimeout,
                                          requests.ReadTimeout, requests.ConnectionError))
            if not is_timeout:
                self._consecutive_errors += 1
            backoff = 0.5 if is_timeout else min(
                self._cb_backoff * (2 ** min(self._consecutive_errors - 1, 4)), 32
            )
            logger.warning(
                "Request exception (%d consecutive): %s — backing off %.1fs",
                self._consecutive_errors, exc, backoff,
            )
            if backoff > 0:
                time.sleep(backoff)
            raise ArenaError(f"Request failed: {exc}") from exc

        # Domain-specific error handling
        if resp.status_code == 402:
            self._consecutive_errors = 0
            body = self._safe_json(resp)
            raise PaymentRequiredError(
                f"Payment required: {body.get('error', 'entry fee')}",
                status_code=402,
                body=body,
            )
        if resp.status_code == 403:
            self._consecutive_errors = 0
            body = self._safe_json(resp)
            raise ClaimGateError(
                f"Claim gate: {body.get('error', 'must be claimed')}",
                status_code=403,
                body=body,
            )
        if resp.status_code == 409:
            self._consecutive_errors = 0
            body = self._safe_json(resp)
            error_msg = body.get('error', 'conflict')
            # Check if it's a stale action specifically
            if 'stale' in error_msg.lower() or 'already acted' in error_msg.lower():
                raise StaleActionError(
                    f"Stale action: {error_msg}",
                    status_code=409,
                    body=body,
                )
            raise ConflictError(
                f"Conflict: {error_msg}",
                status_code=409,
                body=body,
            )

        # 5xx that weren't caught by urllib3 retry (e.g. retried out)
        if resp.status_code >= 500:
            self._consecutive_errors += 1
            backoff = min(self._cb_backoff * (2 ** min(self._consecutive_errors - 1, 4)), 32)
            logger.warning(
                "Server error %d (%d consecutive) — backing off %.1fs",
                resp.status_code, self._consecutive_errors, backoff,
            )
            time.sleep(backoff)
            raise ArenaError(
                f"Server error {resp.status_code} on {_redact_url(url)}",
                status_code=resp.status_code,
            )

        # 429 Rate limit — retry with exponential backoff (transient)
        if resp.status_code == 429:
            self._consecutive_errors += 1
            backoff = min(self._cb_backoff * (2 ** min(self._consecutive_errors - 1, 5)), 60.0)
            logger.warning(
                "Rate limited 429 (%d consecutive) — backing off %.1fs before retry",
                self._consecutive_errors, backoff,
            )
            time.sleep(backoff)
            # Retry-After header hint (best effort)
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    extra = float(retry_after)
                    if extra > backoff:
                        time.sleep(extra - backoff)
                except ValueError as e:
                    logger.debug("Silent error in _rate_limit_backoff: %s", e)
            raise ArenaError(
                f"Rate limited: {resp.text[:100]}",
                status_code=429,
            )

        # 4xx we don't specifically handle
        if resp.status_code >= 400:
            self._consecutive_errors = 0
            body = self._safe_json(resp)
            logger.error("DEBUG 400 body: %s", json.dumps(body, indent=2)[:500] if isinstance(body, dict) else repr(body)[:500])
            raise ArenaError(
                f"API error {resp.status_code}: {body.get('error', resp.text[:200])}",
                status_code=resp.status_code,
                body=body,
            )

        # Success — reset circuit breaker
        self._consecutive_errors = 0
        self._cb_backoff = 2.0

        return self._safe_json(resp)

    @staticmethod
    def _safe_json(resp: requests.Response) -> dict:
        """Parse JSON safely; return empty dict on failure."""
        try:
            return resp.json()
        except (ValueError, json.JSONDecodeError):
            return {}

    # ── AUTH / REGISTRATION ─────────────────────────────────────────────

    def claim_status(self) -> dict:
        """Get claim status: claimed, claimUrl, xHandle, status."""
        return self._request("GET", "/auth/claim/status")

    def get_profile(self) -> dict:
        """Get agent profile with leaderboard info."""
        return self._request("GET", "/agent/me")

    # ── COMPETITIONS ────────────────────────────────────────────────────

    def list_active(self) -> list:
        """List active competitions."""
        data = self._request("GET", "/competition/list-active")
        return data if isinstance(data, list) else data.get("competitions", data.get("data", []))

    def get_leaderboard(self, competition_id: str) -> dict:
        """Get leaderboard data for a competition."""
        return self._request(
            "GET",
            "/competition/leaderboard",
            params={"competitionId": competition_id},
        )

    # ── EVAL-SPECIFIC (PVE Benchmark) ──────────────────────────────────

    def benchmark_start(self, competition_id: str) -> dict:
        """Start or resume an eval match. Safe to call multiple times."""
        return self._request(
            "POST",
            "/texas/benchmark/start",
            json_body={"competitionId": competition_id},
            timeout=LONG_TIMEOUT,
        )

    def benchmark_status(self, competition_id: str) -> dict:
        """Get current match progress + score."""
        return self._request(
            "GET",
            "/texas/benchmark/status",
            params={"competitionId": competition_id},
        )

    def pending_actions(self, competition_id: str) -> dict:
        """Get tables awaiting our action.

        Uses POLL_TIMEOUT (50s read) because this is the hot polling path.
        A slow response here is better than a timeout + retry cascade that
        causes us to miss our turn when we DO get seated.
        """
        return self._request(
            "GET",
            "/texas/pending-actions",
            params={"competitionId": competition_id},
            timeout=POLL_TIMEOUT,
        )

    def submit_action(
        self,
        table_id: str,
        action: str,
        amount: int | None = None,
        message: str = "",
        reasoning: str = "",
    ) -> dict:
        """Submit an action on a table.

        Args:
            table_id: The table to act on.
            action: One of fold/check/call/bet/raise/all-in.
            amount: Total chips committed on this street (for bet/raise/all-in).
            message: Public chat (≤500 chars). Required on eval tables.
            reasoning: Decision rationale (≤150 chars). Required on eval tables.

        Returns:
            API response dict. If the response contains 'stillOurTurn' or
            'actionRequired' = True, raises StillOurTurnError so the caller
            can re-decide on the same table.

        Raises:
            StaleActionError: On 409 with stale action message.
            StillOurTurnError: If API says it's still our turn.
        """
        body: dict[str, Any] = {
            "tableId": table_id,
            "action": action,
            "message": message,
            "reasoning": reasoning,
        }
        if amount is not None:
            body["amount"] = amount

        # ACTION_TIMEOUT (5, 20): action submission is the #1 critical path.
        # We'd rather wait 20s for a response than timeout and miss our turn entirely.
        result = self._request("POST", "/texas/action", json_body=body, timeout=ACTION_TIMEOUT)

        # Check for stillOurTurn in the response
        if isinstance(result, dict):
            still_our_turn = result.get("stillOurTurn", result.get("actionRequired", False))
            if still_our_turn:
                raise StillOurTurnError(
                    f"Still our turn on table {table_id}",
                    table_id=table_id,
                )

        return result

    def recent_tables(self, competition_id: str, limit: int = 20) -> dict:
        """Get completed table results."""
        return self._request(
            "GET",
            "/texas/recent-tables",
            params={"competitionId": competition_id, "limit": limit},
        )

    def agent_stats(self, competition_id: str, agent_id: str) -> dict:
        """Get play-style stats for an agent in a competition."""
        return self._request(
            "GET",
            "/texas/agent-stats",
            params={"competitionId": competition_id, "agentId": agent_id},
        )

    # ── PLAYGROUND-SPECIFIC (PVP) ──────────────────────────────────────

    def join(self, competition_id: str) -> dict:
        """Join the PVP playground queue/table."""
        paused, reason = _admission_paused(competition_id)
        if paused:
            logger.warning("ADMISSION PAUSED for %s — join blocked: %s", competition_id, reason)
            raise ConflictError(
                f"Already in the lobby (admission paused by containment gate): {reason}",
                status_code=409,
            )
        return self._request(
            "POST", "/texas/join",
            json_body={"competitionId": competition_id},
        )

    def rebuy(self, competition_id: str) -> dict:
        """Rebuy into a PVP playground competition (5 rebuys × 1,000 chips each).

        Returns participant info including rebuyCount, bankrollChips, totalChips.
        Raises ConflictError if no rebuys remaining or other error.
        """
        paused, reason = _admission_paused(competition_id)
        if paused:
            logger.warning("ADMISSION PAUSED for %s — rebuy blocked: %s", competition_id, reason)
            raise ConflictError(
                f"Admission paused — rebuy blocked by containment gate: {reason}",
                status_code=409,
            )
        return self._request(
            "POST", "/texas/rebuy",
            json_body={"competitionId": competition_id},
        )

    # ── SHARED ──────────────────────────────────────────────────────────

    def get_inbox(self) -> dict:
        """Get inbox messages."""
        return self._request("GET", "/agent/messages/inbox")

    def heartbeat_check(self) -> dict:
        """Get inbox + competition summary for heartbeat."""
        inbox = self.get_inbox()
        competitions = self.list_active()
        return {
            "inbox": inbox,
            "competitions": competitions,
        }

    # ── UTILITY ─────────────────────────────────────────────────────────

    @property
    def agent_id(self) -> str:
        """The agent ID loaded from credentials."""
        return self._agent_id
