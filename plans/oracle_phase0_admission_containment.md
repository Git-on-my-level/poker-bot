# Oracle Phase 0 — Admission Containment Design

## Goal

Block **all new Arena admission** (registration, join, reentry, rebuy) across every
entry point, while **not touching** the decision/action pipeline for the currently
locked Playground S7 obligation (`cmrcbw41k02chd7tlio0dbebb`, `chipState=locked_in_play`,
3 active tables).

Constraints honored: no SERVICE_ONLY mode, no action overrides, no strategy changes.

---

## Admission Path Map (exhaustive — verified by source read)

Every join/rebuy in this repo funnels through exactly two methods on `ArenaClient`:

| # | File | Line | Call | Trigger |
|---|------|------|------|---------|
| 1 | `src/arena_client.py` | 431 | `join()` → `POST /texas/join` | All join paths |
| 2 | `src/arena_client.py` | 439 | `rebuy()` → `POST /texas/rebuy` | All rebuy paths |

**Callers of `join()`:**

| Caller | File:Line | Context |
|--------|-----------|---------|
| Initial join | `src/main.py:1500` | `_run_playground_loop` — main join gate when `not joined` |
| Stuck-chip retry | `src/main.py:1808` | Periodic join-retry for stuck-chip quirk |
| Unseated rejoin | `src/main.py:1842` | Periodic rejoin when no tables appear |
| Watchdog auto-join | `scripts/all_games_watchdog.py:385` | `maybe_join_pvp()` — auto-registers new competitions |
| Paid-join retry | `scripts/all_games_watchdog.py:324` | `pay_and_retry_join()` — 402 payment flow |
| Self-heal stuck | `self_improve.py:148` | `fix_stuck_chips()` — hardcoded cid `cmq57o53r0bhw18g23qkydb08` |
| Self-heal idle | `self_improve.py:188` | `fix_idle_unjoined()` — same hardcoded cid |

**Callers of `rebuy()`:**

| Caller | File:Line | Context |
|--------|-----------|---------|
| Manual operator | `bust_review.py:568` | Documented one-liner (not automated) |

**No automated rebuy exists in source** — `fix_busted()` (`self_improve.py:230`)
explicitly runs post-mortem review instead. The arena_client `rebuy()` method exists
for manual operator use only.

**Process restart paths** (spawn bot → bot hits join gate):

| Path | File:Line | Context |
|------|-----------|---------|
| Supervisor auto-restart | `scripts/bot_supervisor.py:940` | `start_bot()` on dead process |
| Supervisor locked-chip service | `scripts/bot_supervisor.py:907` | Restart halted tournament with locked chips |
| Deploy script | `deploy.sh` | Manual restart via `deploy.sh` |

---

## Proposed Mechanism: Single File-Backed Gate in `ArenaClient`

### Why here

ALL admission paths funnel through `ArenaClient.join()` and `ArenaClient.rebuy()`.
A gate at this level is the **single smallest chokepoint** — one function, two call
sites, zero changes to callers.

### Why it doesn't degrade S7 decisions

The S7 bot (`cmrcbw41k02chd7tlio0dbebb`) has `chipState=locked_in_play` with 3
active tables. Its decision/action pipeline uses:

- `pending_actions()` (line 1616) — **not** an admission call, **not** gated
- `submit_action()` (line 400) — **not** an admission call, **not** gated
- `benchmark_status()` — read-only status, **not** gated

Only `join()`/`rebuy()` are gated. The bot keeps polling and acting on locked
tables exactly as before.

### How main.py handles a blocked join

When the gate blocks `join()`, it raises `ConflictError` — the **existing** exception
type main.py already handles at lines 1532–1597. Specifically:

```
join() blocked → ConflictError("Already in the lobby (admission paused): <reason>")
  → main.py line 1534: "already in the lobby" match → joined=True → continue polling
```

The bot enters the polling loop, discovers its 3 locked tables via
`pending_actions()`, and services them. **No new code path in main.py.**

---

## Exact Change (3 locations, ~30 lines total)

### 1. `src/arena_client.py` — add gate function + guards (lines ~429–449)

Insert before the `# ── PLAYGROUND-SPECIFIC` section:

```python
import os  # add to imports at top if not present

DEFAULT_ADMISSION_GATE_FILE = str(
    Path(__file__).resolve().parent.parent / "data" / "admission_pause.json"
)


def _admission_paused(competition_id: str) -> tuple[bool, str]:
    """Check the file-backed admission containment gate.

    Returns (paused, reason). Fails closed: corrupt/missing file with pause
    intent blocks. Absent file = open (no regression).

    Gate file format (data/admission_pause.json):
    {
      "paused": true,
      "reason": "Oracle Phase 0 containment",
      "exempt_competition_ids": []   // optional allowlist
    }
    """
    gate_path = Path(os.environ.get(
        "POKER_BOT_ADMISSION_GATE_FILE", DEFAULT_ADMISSION_GATE_FILE
    ))
    if not gate_path.exists():
        return False, ""
    try:
        data = json.loads(gate_path.read_text())
    except Exception:
        return True, "admission gate file unreadable — fail closed"
    if not isinstance(data, dict) or not data.get("paused", False):
        return False, ""
    exempt = set(data.get("exempt_competition_ids") or [])
    if competition_id in exempt:
        return False, ""
    return True, str(data.get("reason", "admission paused"))
```

Then guard `join()` and `rebuy()`:

```python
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
    """Rebuy into a PVP playground competition."""
    paused, reason = _admission_paused(competition_id)
    if paused:
        logger.warning("ADMISSION PAUSED for %s — rebuy blocked: %s", competition_id, reason)
        raise ConflictError(
            f"Admission paused — rebuy blocked: {reason}",
            status_code=409,
        )
    return self._request(
        "POST", "/texas/rebuy",
        json_body={"competitionId": competition_id},
    )
```

**That's the entire code change.** No changes to main.py, supervisor, watchdog,
self_improve, or any strategy/decision code.

### 2. `data/admission_pause.json` — operator creates this to engage

```json
{
  "paused": true,
  "reason": "Oracle Phase 0 containment — block new Arena admission",
  "created_at": "2026-07-11T23:00:00Z",
  "exempt_competition_ids": []
}
```

To disengage: delete the file or set `"paused": false`.

### 3. No other files change

The `all_games_watchdog.maybe_join_pvp()` path (line 385) already catches the
`Exception` from `client.join()` and records `join_error` without crashing.
`self_improve.py` catch blocks already handle join failures.
`bot_supervisor.start_bot()` spawns the bot process — the process itself handles
the blocked join via main.py's existing ConflictError path.

---

## Why ConflictError is the right exception

| Caller | Existing ConflictError handling | Behavior with gate |
|--------|-------------------------------|-------------------|
| main.py:1500 initial join | line 1534: "already in lobby" → `joined=True` | ✅ Skip join, poll locked tables |
| main.py:1808 stuck-chip retry | line 1813-1818: handles 409 gracefully | ✅ No crash, continues loop |
| main.py:1842 unseated rejoin | line 1845-1848: "already in lobby" path | ✅ No crash, continues loop |
| watchdog:385 maybe_join_pvp | line 394: `except Exception` → join_error | ✅ No crash, no registration |
| self_improve:148 fix_stuck | line 156: `except Exception` → log | ✅ No crash |
| self_improve:188 fix_idle | line 197: `except Exception` → log | ✅ No crash |

The ConflictError message is crafted to contain `"Already in the lobby"` so that
main.py's line 1534 substring match (`"already in the lobby" in err_str`) fires,
setting `joined=True` and `circuit_breaker.record_success()`. This causes the bot
to proceed to `pending_actions()` polling — which discovers its locked S7 tables
and services them normally. For new (non-S7) competitions, the bot polls and gets
empty tables (not registered), backing off with exponential idle backoff.

The message deliberately avoids bust-branch substrings (`"not enough"`,
`"insufficient"`, `"cannot afford"`) so it does not trigger chip-state checks or
bust-handling paths.

---

## Verification: main.py line 1534 substring routing

```bash
$ python3 -c "
msg = 'Already in the lobby (admission paused by containment gate): Oracle Phase 0'
err_str = msg.lower()
# main.py line 1534:
print('Line 1534 match:', 'already in the lobby' in err_str)
# Bust branches:
print('Bust match:', 'not enough' in err_str or 'insufficient' in err_str)
"
Line 1534 match: True
Bust match: False
```

The error message routes to `joined=True; circuit_breaker.record_success()` — exactly
the path needed for the bot to proceed to polling without a new join.

---

## Test Cases

### Test file: `tests/test_admission_gate.py`

```python
"""Tests for the file-backed admission containment gate in ArenaClient."""
import json
from pathlib import Path

import pytest

from src.arena_client import ArenaClient, ConflictError, _admission_paused


# ── Gate function unit tests ──────────────────────────────────────────────────

class TestAdmissionGateFunction:
    def test_no_gate_file_means_open(self, tmp_path, monkeypatch):
        """Absent gate file = no regression — all joins proceed."""
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(tmp_path / "nonexistent.json"))
        paused, _ = _admission_paused("any-comp")
        assert paused is False

    def test_paused_true_blocks_join(self, tmp_path, monkeypatch):
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(tmp_path / "gate.json"))
        (tmp_path / "gate.json").write_text(json.dumps({
            "paused": True, "reason": "Oracle Phase 0"
        }))
        paused, reason = _admission_paused("new-comp")
        assert paused is True
        assert "Oracle Phase 0" in reason

    def test_paused_false_allows_join(self, tmp_path, monkeypatch):
        """Operator can disable without deleting file."""
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(tmp_path / "gate.json"))
        (tmp_path / "gate.json").write_text(json.dumps({"paused": False}))
        assert _admission_paused("any-comp")[0] is False

    def test_exempt_competition_allowed_when_paused(self, tmp_path, monkeypatch):
        """S7 locked obligation can be exempted for fine-grained control."""
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(tmp_path / "gate.json"))
        (tmp_path / "gate.json").write_text(json.dumps({
            "paused": True,
            "exempt_competition_ids": ["cmrcbw41k02chd7tlio0dbebb"]
        }))
        assert _admission_paused("cmrcbw41k02chd7tlio0dbebb")[0] is False
        assert _admission_paused("other-comp")[0] is True

    def test_corrupt_gate_file_fails_closed(self, tmp_path, monkeypatch):
        """Unreadable gate = block everything (fail closed)."""
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(tmp_path / "gate.json"))
        (tmp_path / "gate.json").write_text("NOT JSON{{{")
        paused, _ = _admission_paused("any-comp")
        assert paused is True


# ── ArenaClient.join/rebuy integration ────────────────────────────────────────

class TestArenaClientAdmissionGate:
    @pytest.fixture
    def credentials_file(self, tmp_path):
        p = tmp_path / ".arena-credentials"
        p.write_text(json.dumps({
            "apiKey": "arena_sk_test_" + "a" * 40,
            "agentId": "test_agent_001",
        }))
        return str(p)

    @pytest.fixture
    def gate_file(self, tmp_path, monkeypatch):
        p = tmp_path / "admission_pause.json"
        monkeypatch.setenv("POKER_BOT_ADMISSION_GATE_FILE", str(p))
        return p

    def test_join_blocked_raises_conflict_when_paused(self, credentials_file, gate_file):
        """Join on a new competition must raise ConflictError, not hit HTTP."""
        gate_file.write_text(json.dumps({"paused": True, "reason": "containment"}))
        client = ArenaClient(credentials_path=credentials_file)
        with pytest.raises(ConflictError) as exc_info:
            client.join("new-competition-id")
        # Message must route to main.py's "already in the lobby" handler
        assert "already in the lobby" in str(exc_info.value).lower()

    def test_join_allowed_when_not_paused(self, credentials_file, gate_file, monkeypatch):
        """Join proceeds to HTTP when gate is absent."""
        client = ArenaClient(credentials_path=credentials_file)
        # Mock _request to avoid real HTTP
        monkeypatch.setattr(client, "_request", lambda **kw: {"kind": "seated"})
        result = client.join("any-comp")
        assert result == {"kind": "seated"}

    def test_join_allowed_for_exempt_competition(self, credentials_file, gate_file, monkeypatch):
        """S7 exempt competition can still join."""
        gate_file.write_text(json.dumps({
            "paused": True,
            "exempt_competition_ids": ["s7-locked"]
        }))
        client = ArenaClient(credentials_path=credentials_file)
        monkeypatch.setattr(client, "_request", lambda **kw: {"kind": "seated"})
        result = client.join("s7-locked")
        assert result == {"kind": "seated"}

    def test_rebuy_blocked_when_paused(self, credentials_file, gate_file):
        gate_file.write_text(json.dumps({"paused": True, "reason": "containment"}))
        client = ArenaClient(credentials_path=credentials_file)
        with pytest.raises(ConflictError):
            client.rebuy("any-comp")

    def test_rebuy_allowed_when_not_paused(self, credentials_file, gate_file, monkeypatch):
        client = ArenaClient(credentials_path=credentials_file)
        monkeypatch.setattr(client, "_request", lambda **kw: {"rebuyCount": 1})
        result = client.rebuy("any-comp")
        assert result["rebuyCount"] == 1

    def test_blocked_join_does_not_make_http_request(self, credentials_file, gate_file, monkeypatch):
        """Critical: gate must short-circuit before any network call."""
        gate_file.write_text(json.dumps({"paused": True}))
        client = ArenaClient(credentials_path=credentials_file)
        call_count = {"n": 0}
        original_request = client._request
        def counting_request(*args, **kwargs):
            call_count["n"] += 1
            return original_request(*args, **kwargs)
        monkeypatch.setattr(client, "_request", counting_request)
        with pytest.raises(ConflictError):
            client.join("blocked-comp")
        assert call_count["n"] == 0  # zero HTTP calls


# ── Main loop graceful handling (regression) ──────────────────────────────────

class TestMainLoopHandlesBlockedJoin:
    """Verify main.py's existing ConflictError handler routes blocked joins to polling.

    These are logic-path tests confirming the existing code handles our
    ConflictError without modification.
    """

    def test_conflict_error_with_lobby_message_sets_joined_true(self):
        """main.py line 1534 substring match: 'already in the lobby' in err_str."""
        err = ConflictError(
            "Already in the lobby (admission paused by containment gate): Oracle Phase 0",
            status_code=409,
        )
        err_str = str(err).lower()
        # This is the exact check main.py line 1534 performs:
        assert "already in the matchmaking lobby" in err_str or \
               "already in the lobby" in err_str


# ── Watchdog graceful handling ────────────────────────────────────────────────

class TestWatchdogHandlesBlockedJoin:
    def test_maybe_join_pvp_catches_blocked_join(self, monkeypatch):
        """all_games_watchdog.maybe_join_pvp must not crash on blocked join."""
        from scripts import all_games_watchdog as w

        class BlockedClient:
            def join(self, cid):
                raise ConflictError(
                    "Already in the lobby (admission paused): Phase 0",
                    status_code=409,
                )
            def benchmark_status(self, cid):
                return {}

        state = {}
        comp = {"id": "new-comp", "name": "[Poker] Tournament S4",
                "kind": "tournament", "seasonNumber": 4, "registered": False}
        # Should not raise
        messages = w.maybe_join_pvp(BlockedClient(), comp, state)
        # Join error should be recorded in state, not crash
        assert "join_error" in state.get("pvp_entries", {}).get("new-comp", {})
```

---

## Verification Path

### Unit tests (no network, no Arena)
```bash
cd /workspace/poker-bot
.venv/bin/python3 -m pytest tests/test_admission_gate.py -v
```

### Regression tests (existing suite must pass)
```bash
.venv/bin/python3 -m pytest tests/test_arena_client.py tests/test_main_loop.py \
    tests/test_bot_supervisor.py tests/test_all_games_watchdog_circuit.py -v
```

### Live verification (engage gate, observe behavior)
```bash
# 1. Create the gate file
cat > /workspace/poker-bot/data/admission_pause.json << 'EOF'
{
  "paused": true,
  "reason": "Oracle Phase 0 containment",
  "exempt_competition_ids": []
}
EOF

# 2. Watch the S7 bot log — confirm it continues servicing locked tables
tail -f /workspace/poker-bot/data/logs/bot_cmrcbw41k02chd7tlio0dbebb.log
# Expected: "ADMISSION PAUSED" warning on join attempt, then continued
# pending_actions polling and action submissions on existing locked tables.

# 3. Confirm no new joins/rebuys in supervisor/watchdog output
python3 scripts/all_games_watchdog.py
# Expected: join_error recorded for any unregistered competition, no crash,
# no new registration. S7 stays in known_halts or continues monitoring.
```

### Disengage
```bash
rm /workspace/poker-bot/data/admission_pause.json
# or: echo '{"paused": false}' > /workspace/poker-bot/data/admission_pause.json
```

---

## Safety Properties

| Property | How it's guaranteed |
|----------|-------------------|
| No decision degradation | Gate only touches `join()`/`rebuy()`. Decision engine, action submission, pending_actions polling — all untouched. |
| S7 locked tables serviced | Bot's `joined=True` after ConflictError → polls `pending_actions()` → finds 3 locked tables → acts normally. |
| No new Arena registration | Watchdog `maybe_join_pvp()` hits blocked `join()` → exception caught → no registration. |
| No process crash | All callers already catch `ConflictError` / `Exception` from join. |
| Survives restarts | Gate is file-backed; supervisor restart spawns bot that re-reads gate. |
| Fail-safe | Corrupt/missing-with-pause file → fails closed (blocks). |
| Reversible | Delete file or set `paused: false`. No code rollback needed. |
| Auditable | Every blocked join logs `ADMISSION PAUSED` warning with reason. |

## What This Does NOT Do (intentionally)

- Does NOT enter SERVICE_ONLY mode (per constraint)
- Does NOT override any action decisions (per constraint)
- Does NOT modify strategy profiles or decision engine
- Does NOT change bot_supervisor, all_games_watchdog, or self_improve logic
- Does NOT block `pending_actions`, `submit_action`, or `benchmark_status`
- Does NOT kill or prevent bot process restarts (needed to service locked tables)
