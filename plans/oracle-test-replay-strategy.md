# Oracle Replacement: Test & Replay Strategy

> Status: **Design proposal** — ready to feed an implementation plan.
> Scope: test architecture + data fixture strategy for the Oracle replacement.
> Constraint: inspection only; no source files were modified.

---

## 1. What the Oracle Replaces

The current codebase manages bot lifecycle through scattered, implicitly-coupled
mechanisms:

| Current mechanism | Location | Limitation |
|---|---|---|
| `CircuitBreaker` (3-state FSM) | `src/main.py` L86–150 | In-memory only; lost on crash |
| File-backed halt lifecycle | `src/tournament_circuit_breaker.py` | No generalized event ordering |
| `PokerState` atomic writes | `src/state.py` | Last-write-wins; no history |
| `hand_logger` JSONL | `src/hand_logger.py` | Decision log, not state log |
| PID-file liveness | `scripts/bot_supervisor.py` | No fencing; stale PIDs race |
| `_submit_action` + stillOurTurn | `src/main.py` L530+, L1956+ | No idempotency guarantees |

The **Oracle replacement** consolidates these into a single authoritative
coordination layer with: a lifecycle state machine, an append-only event
ledger, action-exactness verification, lease-based fencing, and replay-based
crash recovery. This document specifies how to test each of those.

---

## 2. Test Architecture

### 2.1 File layout

All Oracle tests live under `tests/oracle/` to keep them cohesive and
runnable as a group:

```
tests/oracle/
├── __init__.py
├── conftest.py                          # shared fixtures (see §3)
├── test_lifecycle_state_machine.py      # §4.1
├── test_event_ledger_correlation.py     # §4.2
├── test_action_exactness.py             # §4.3
├── test_leases_and_fencing.py           # §4.4
├── test_replay_recovery.py             # §4.5 (S6 replay)
├── test_chaos.py                        # §4.6
└── fixtures/
    ├── event_sequences/                 # canned event-stream JSONL files
    │   ├── normal_hand_win.jsonl
    │   ├── normal_hand_fold.jsonl
    │   ├── crash_mid_action.jsonl
    │   ├── double_submit_conflict.jsonl
    │   └── lease_expiry_during_action.jsonl
    └── api_responses/                   # canned Arena API JSON snapshots
        ├── pending_actions_flop.json
        ├── pending_actions_preflop.json
        └── submit_action_ok.json
```

### 2.2 Convention adherence

From inspecting the existing ~35 test files, the established conventions are:

| Convention | Existing pattern | Oracle tests adopt |
|---|---|---|
| **Runner** | Pure pytest, no `pytest.ini`/`[tool.pytest]` | Same — no new config |
| **Test style** | Mix of bare `test_*()` functions and `unittest.TestCase` classes | Prefer bare functions for new tests (matches `test_tournament_drawdown_circuit_breaker.py` style) |
| **FS isolation** | `tmp_path` fixture everywhere | `tmp_path` for all ledger/halt/lease files |
| **Mocking** | `monkeypatch` for module globals; `MagicMock` for clients; `SimpleNamespace` for fake processes | Same (see §3.2) |
| **Fixtures** | No shared `conftest.py`; per-file `@pytest.fixture` + factory helpers (`_row()`, `_write_log()`) | **Introduce one `conftest.py`** under `tests/oracle/` — justified by 6 test files sharing fixture infrastructure |
| **Data factories** | `_row(**overrides)` pattern (`test_adaptive_strategy_backtest.py` L48–89) | Generalized `_event()` + `_table_state()` factories (see §3.3) |
| **Direct import** | `from src.X import Y` and `from scripts import Z` | `from src.oracle import ...` |

### 2.3 No new dependencies

The test suite uses only stdlib + `pytest` + existing project deps (`requests`,
`pyyaml`, `numpy`, `treys`, `phevaluator`). Oracle tests must not add
`hypothesis`, `faker`, or other test-only packages. Property-based scenarios
that would benefit from Hypothesis should be implemented as parametrized tests
with explicit case lists, matching the `@pytest.mark.parametrize` pattern in
`test_chat.py` and `test_adaptive_strategy.py`.

---

## 3. Fixture Strategy

### 3.1 Shared `conftest.py` (`tests/oracle/conftest.py`)

```python
"""Shared fixtures for Oracle replacement tests.

All Oracle tests use isolated filesystems (tmp_path) and fake API clients.
No test should touch the real data/ directory or make network calls.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from src.oracle.ledger import EventLedger   # (future module)
from src.oracle.lifecycle import Oracle     # (future module)


@pytest.fixture
def oracle_dir(tmp_path: Path) -> Path:
    """Isolated directory for ledger, leases, halts, state files."""
    d = tmp_path / "oracle"
    d.mkdir()
    return d


@pytest.fixture
def ledger(oracle_dir: Path) -> EventLedger:
    return EventLedger(base_dir=oracle_dir)


@pytest.fixture
def fake_client() -> MagicMock:
    """Mock ArenaClient — configure per-test with .return_value / .side_effect."""
    client = MagicMock()
    client.pending_actions.return_value = {"tables": []}
    client.submit_action.return_value = {"status": "ok"}
    return client


@pytest.fixture
def oracle(oracle_dir, fake_client) -> Oracle:
    """Fresh Oracle instance with no prior state."""
    return Oracle(
        base_dir=oracle_dir,
        client=fake_client,
        agent_id="test-agent",
        lease_ttl_seconds=30,
    )
```

### 3.2 Mock strategy (three layers)

| Layer | Mechanism | When |
|---|---|---|
| **API boundary** | `MagicMock` fake `ArenaClient` | All unit tests; canned `.json` response fixtures |
| **Filesystem** | `tmp_path` | All tests — ledger, halt, lease, state files |
| **Time** | `monkeypatch` on `time.time` / `datetime.now` | Lease expiry, replay ordering, chaos timing tests |

For time-dependent tests, the pattern is:

```python
def test_lease_expires_after_ttl(oracle, monkeypatch):
    fake_time = [1000.0]
    monkeypatch.setattr("src.oracle.lease.time.time", lambda: fake_time[0])

    lease = oracle.acquire_lease("table-1")
    assert lease.is_valid()

    fake_time[0] += 31  # advance past TTL
    assert not lease.is_valid()
```

### 3.3 Data factories

Following the `_row()` convention from `test_adaptive_strategy_backtest.py`:

```python
def _event(
    *,
    event_type: str = "ACTION_SUBMITTED",
    table_id: str = "t1",
    hand_id: str = "h1",
    sequence: int = 0,
    timestamp: str = "2026-07-11T12:00:00+00:00",
    lease_id: str = "lease-1",
    **extra,
) -> dict:
    """Build a single ledger event with sensible defaults."""
    event = {
        "event_type": event_type,
        "table_id": table_id,
        "hand_id": hand_id,
        "sequence": sequence,
        "timestamp": timestamp,
        "lease_id": lease_id,
        "agent_id": "test-agent",
    }
    event.update(extra)
    return event


def _table_state(
    *,
    table_id: str = "t1",
    street: str = "flop",
    pot: float = 60,
    my_stack: float = 980,
    to_call: float = 0,
    allowed_actions: list | None = None,
    **extra,
) -> dict:
    """Build a table_state dict matching _extract_table_state output.

    Mirrors the shape in test_main_loop.py TestExtractTableState._make_api_table
    but already normalized (post-extraction).
    """
    state = {
        "table_id": table_id,
        "street": street,
        "pot": pot,
        "my_stack": my_stack,
        "to_call": to_call,
        "bb": 10.0,
        "allowed_actions": allowed_actions or ["check", "raise", "all_in"],
        "hole_cards": ["Ah", "Kh"],
        "board": ["Ts", "7d", "2c"],
        "position": "BTN",
        "total_seats": 2,
        "actionDeadlineAt": 1735689600000,
    }
    state.update(extra)
    return state


def _decision(
    *,
    action: str = "raise",
    amount: int = 100,
    confidence: float = 0.85,
    **extra,
) -> "ActionDecision":
    """Build an ActionDecision for action-exactness tests."""
    from src.decision_engine import ActionDecision
    return ActionDecision(
        action=action, amount=amount, confidence=confidence,
        message="value", reasoning="strong", **extra,
    )
```

### 3.4 Canned event-sequence fixtures

Stored as JSONL in `tests/oracle/fixtures/event_sequences/`. Each file is a
complete event stream that can be loaded by `ledger.load_from_file()` for
replay tests. This mirrors how `test_adaptive_strategy_backtest.py` uses
`_write_log()` to create synthetic `run_*.jsonl` files.

Example `normal_hand_win.jsonl`:

```jsonl
{"event_type":"LEASE_ACQUIRED","table_id":"t1","hand_id":"h1","sequence":0,"timestamp":"2026-07-11T12:00:00Z","lease_id":"L1"}
{"event_type":"TABLE_STATE_OBSERVED","table_id":"t1","hand_id":"h1","sequence":1,"timestamp":"2026-07-11T12:00:01Z","lease_id":"L1"}
{"event_type":"DECISION_MADE","table_id":"t1","hand_id":"h1","sequence":2,"timestamp":"2026-07-11T12:00:02Z","lease_id":"L1","action":"raise","amount":100}
{"event_type":"ACTION_SUBMITTED","table_id":"t1","hand_id":"h1","sequence":3,"timestamp":"2026-07-11T12:00:03Z","lease_id":"L1","action":"raise","amount":100}
{"event_type":"ACTION_ACKNOWLEDGED","table_id":"t1","hand_id":"h1","sequence":4,"timestamp":"2026-07-11T12:00:04Z","lease_id":"L1"}
{"event_type":"HAND_RESOLVED","table_id":"t1","hand_id":"h1","sequence":5,"timestamp":"2026-07-11T12:00:10Z","lease_id":"L1","result":"win","delta":+120}
{"event_type":"LEASE_RELEASED","table_id":"t1","hand_id":"h1","sequence":6,"timestamp":"2026-07-11T12:00:11Z","lease_id":"L1"}
```

---

## 4. Test Categories

### 4.1 Lifecycle State Machine (`test_lifecycle_state_machine.py`)

**What it tests:** The Oracle's FSM transitions are legal, complete, and
deterministic.

The Oracle lifecycle states (proposed — the implementation plan will finalize):

```
IDLE → LEASING → LEASED → OBSERVING → DECIDING → SUBMITTING → ACK_WAIT → RESOLVED → IDLE
                                    ↓ (conflict)                                    ↓ (error)
                                    REACQUIRE                                       HALTED
```

**Test cases:**

```python
# Legal transitions
def test_idle_to_leasing_on_table_discovery(oracle): ...
def test_leasing_to_leased_on_success(oracle): ...
def test_leasing_to_halted_on_unrecoverable_error(oracle): ...

# Illegal transitions rejected
def test_cannot_submit_without_lease(oracle): ...
def test_cannot_observe_after_release(oracle): ...
def test_cannot_decide_without_observation(oracle): ...

# Terminal states
def test_halted_requires_explicit_clear(oracle): ...
def test_resolved_releases_lease(oracle): ...

# State machine properties (parametrized, not Hypothesis)
@pytest.mark.parametrize("from_state,to_state,legal", [
    ("IDLE", "LEASING", True),
    ("IDLE", "LEASED", False),
    ("LEASED", "OBSERVING", True),
    ("OBSERVING", "SUBMITTING", False),  # must decide first
    ("SUBMITTING", "ACK_WAIT", True),
    ("ACK_WAIT", "RESOLVED", True),
    ("ACK_WAIT", "SUBMITTING", True),  # retry on conflict
    ("RESOLVED", "IDLE", True),
    ("HALTED", "IDLE", False),  # requires clear
    ...
])
def test_transition_legality(oracle, from_state, to_state, legal): ...
```

**Pattern:** Follows `test_tournament_drawdown_circuit_breaker.py` — call the
transition function, assert the resulting state. Uses the Oracle instance
directly (no API mock needed for pure state logic).

---

### 4.2 Event Ledger Correlation (`test_event_ledger_correlation.py`)

**What it tests:** Every lifecycle action produces exactly one ledger event,
events are strictly ordered, and events can be correlated by `(table_id,
hand_id)`.

**Test cases:**

```python
def test_every_transition_appends_event(ledger, oracle): ...
def test_events_strictly_ordered_by_sequence(ledger): ...
def test_events_grouped_by_hand_id(ledger): ...
def test_append_is_atomic(ledger, tmp_path): ...
    # Kill mid-append (simulate crash) → ledger file is either old or new, never partial

def test_no_gaps_in_sequence_per_hand(ledger): ...
def test_concurrent_writes_are_serialized(ledger): ...
    # Two threads append → no interleaving/corruption (fcntl lock pattern from state.py)

def test_ledger_replays_in_chronological_order(ledger): ...
def test_ledger_survives_corrupt_tail_line(ledger): ...
    # Last line is malformed → previous events still readable
    # (mirrors test_adaptive_strategy_backtest.py::test_skips_malformed_lines)

def test_hand_resolution_correlates_all_events(ledger): ...
    # HAND_RESOLVED event references the same lease_id/hand_id as LEASE_ACQUIRED
```

**Data fixtures:** The `event_sequences/*.jsonl` canned files (§3.4) provide
known-good and known-broken streams for correlation tests.

---

### 4.3 Action Exactness (`test_action_exactness.py`)

**What it tests:** The action submitted to the Arena API is byte-for-byte
identical to the decision made by the engine — no drift from normalization,
clamping, retry, or conflict-repoll paths.

This is critical because the existing code has multiple action-name remapping
points (`_INTERNAL_TO_API` in `decision_engine.py`, `_fix_action_name` in
`main.py`) and the stillOurTurn re-act loop can re-decide.

**Test cases:**

```python
def test_submitted_action_matches_decision(oracle, fake_client):
    decision = _decision(action="raise", amount=100)
    oracle.execute("t1", decision)
    # The API call must carry the exact action + amount
    call_kwargs = fake_client.submit_action.call_args
    assert call_kwargs.kwargs["action"] == "raise"
    assert call_kwargs.kwargs["amount"] == 100

def test_all_in_normalization_preserves_amount(oracle, fake_client): ...
    # action="all_in" in Decision → "all-in" in API (but amount unchanged)

def test_zero_amount_not_sent(oracle, fake_client): ...
    # Matches existing test_main_loop.py::test_zero_amount_not_sent

def test_re_act_loop_does_not_drift_amount(oracle, fake_client): ...
    # stillOurTurn → re-decide → new decision must replace, not merge

def test_conflict_repoll_preserves_latest_decision(oracle, fake_client): ...
    # 409 → repoll → new table_state → new decision → submit new, not old

def test_clamping_never_produces_illegal_action(oracle, fake_client): ...
    # Decision says "raise 5" but minRaiseTo=20 → submitted action is legal

def test_ledger_records_exact_submitted_values(oracle, ledger): ...
    # ACTION_SUBMITTED event contains the exact (action, amount) sent to API
```

**Key invariant:** For every `ACTION_SUBMITTED` ledger event, there exists a
prior `DECISION_MADE` event with matching `(action, amount)`, OR a
`DECISION_OVERRIDDEN` event explaining the divergence (clamping, normalization).

---

### 4.4 Leases and Fencing (`test_leases_and_fencing.py`)

**What it tests:** Only one bot instance can act on a table at a time. Stale
instances are fenced. Leases expire and are renewable.

This replaces the current PID-file liveness check in `bot_supervisor.py`
(which has no fencing — a stale PID doesn't prevent a second bot from starting).

**Test cases:**

```python
# Acquisition
def test_acquire_lease_succeeds_when_free(oracle): ...
def test_acquire_lease_fails_when_held_by_other(oracle): ...
def test_reacquire_own_lease_is_idempotent(oracle): ...

# Expiry (time-mocked)
def test_lease_expires_after_ttl(oracle, monkeypatch): ...
def test_expired_lease_can_be_reacquired(oracle, monkeypatch): ...
def test_action_with_expired_lease_is_rejected(oracle, monkeypatch): ...

# Fencing tokens
def test_each_lease_has_monotonic_fencing_token(oracle): ...
    # fence_token = N; next lease on same table = N+1
def test_stale_lease_token_rejected_by_submit(oracle, fake_client): ...
    # Bot A holds lease token=5, crashes. Bot B gets token=6.
    # Bot A's delayed submit with token=5 must be rejected.
def test_fence_token_persisted_across_restart(oracle, oracle_dir): ...

# Renewal
def test_renew_extends_ttl(oracle, monkeypatch): ...
def test_renew_fails_if_expired(oracle, monkeypatch): ...

# Crash safety
def test_lease_file_is_atomically_written(oracle, tmp_path): ...
    # Pattern from state.py: tmp file + os.replace
def test_stale_lease_detected_after_crash(oracle, oracle_dir): ...
    # Bot crashes mid-action → on restart, ledger shows LEASE_ACQUIRED but no
    # LEASE_RELEASED → Oracle must wait for TTL or force-release with audit event
```

---

### 4.5 Replay Recovery / S6 (`test_replay_recovery.py`)

**What it tests:** After a crash or supervisor restart, the Oracle reconstructs
its in-memory state by replaying the event ledger. This is the "S6 replay"
requirement — the s6-overlay supervisor will restart the bot process, and the
Oracle must recover deterministically from the ledger.

**How it maps to the existing system:** The current `PokerState.load()`
(`state.py` L110–137) reads a single JSON snapshot. The Oracle replaces this
with event-sourced recovery: replay the ledger to derive current state.

**Test cases:**

```python
def test_replay_empty_ledger_yields_idle_state(ledger, oracle_dir): ...
def test_replay_complete_hand_yields_idle_state(ledger, oracle_dir): ...
    # Load normal_hand_win.jsonl → replay → state is IDLE, no active lease

def test_replay_crash_mid_action_yields_pending_state(ledger, oracle_dir): ...
    # Load crash_mid_action.jsonl → replay → state is SUBMITTING or ACK_WAIT,
    # lease still held, fencing token preserved

def test_replay_resolves_orphaned_leases(ledger, oracle_dir, monkeypatch): ...
    # LEASE_ACQUIRED with no LEASE_RELEASED and timestamp > TTL → auto-release

def test_replay_deduplicates_on_repeated_recovery(ledger, oracle_dir): ...
    # Replay twice → same final state, no duplicate side effects

def test_replay_preserves_fencing_token_monotonicity(ledger, oracle_dir): ...
    # After replay, next lease token > max token in ledger

def test_replay_handles_hand_in_progress(ledger, oracle_dir, fake_client): ...
    # Replay mid-hand → Oracle re-observes table_state via API → continues

def test_s6_restart_triggers_replay(oracle_dir, monkeypatch): ...
    # Simulate: write ledger, create new Oracle (as s6 would on restart),
    # assert recovery. No separate s6 test harness needed — Oracle's
    # constructor calls replay internally.

def test_replay_is_idempotent(ledger, oracle_dir): ...
    # Replay the same ledger N times → identical derived state each time
```

**S6 integration note:** The Oracle does not need to be tested inside a real
s6-overlay container. The s6 supervisor's only role is process restart; the
Oracle's `__init__` (or a `recover()` method) performs the ledger replay. The
test simulates an s6 restart by constructing a new `Oracle` instance pointing
at the same `oracle_dir`. This matches how `bot_supervisor.py` tests mock
`subprocess.run` and `subprocess.Popen` rather than launching real processes.

---

### 4.6 Chaos Tests (`test_chaos.py`)

**What it tests:** The Oracle reaches a consistent state under adversarial
conditions: crashes, API failures, race conditions, clock jumps, disk errors.

These are deterministic tests with explicitly constructed failure scenarios
— **not** random fuzzing. Each test injects a specific failure at a specific
point and asserts the Oracle's recovery behavior.

**Test cases:**

```python
# API failures
def test_crash_during_submit_leaves_recoverable_state(oracle, fake_client, ledger): ...
    # submit_action raises → process dies → on restart, replay shows
    # ACTION_SUBMITTED missing → re-submit with same fence token

def test_api_5xx_during_observe_does_not_advance_state(oracle, fake_client): ...
    # pending_actions raises ArenaError(500) → state stays LEASED, not OBSERVING

def test_api_timeout_during_submit_does_not_lose_decision(oracle, fake_client, ledger): ...
    # submit_action raises ArenaTimeoutError → DECISION_MADE is in ledger,
    # no ACTION_SUBMITTED → recovery re-submits

# Race conditions
def test_double_submit_rejected_by_fencing(oracle, fake_client): ...
    # Two concurrent execute() calls → only one reaches the API

def test_repoll_after_conflict_does_not_double_act(oracle, fake_client): ...
    # 409 → repoll → new decision → single submit (existing stillOurTurn pattern)

# Clock / time
def test_clock_jump_backward_does_not_revive_lease(oracle, monkeypatch): ...
    # time.time() goes backward → expired lease stays expired (use monotonic clock)

def test_clock_jump_forward_expires_active_lease(oracle, monkeypatch): ...
    # Large forward jump → lease TTL breached → fenced

# Disk / IO
def test_ledger_disk_full_during_append(ledger, monkeypatch, tmp_path): ...
    # write() raises OSError → ledger file unchanged, no partial event

def test_corrupt_ledger_line_skipped_during_replay(ledger, tmp_path): ...
    # Last line malformed → replay continues, skips bad line, logs warning

# Process lifecycle
def test_sigterm_during_action_is_clean(oracle, ledger, monkeypatch): ...
    # Signal handler flushes ledger, releases leases if possible

def test_hard_kill_leaves_orphaned_lease(ledger, oracle_dir): ...
    # No cleanup → on restart, orphan detected and resolved after TTL

# Supervisor interaction
def test_supervisor_restart_does_not_duplicate_bot(oracle_dir, monkeypatch): ...
    # Old Oracle instance + new Oracle instance → fencing prevents both acting
```

---

## 5. Test Execution

### 5.1 Running Oracle tests

```bash
# All Oracle tests
python -m pytest tests/oracle/ -v

# By category
python -m pytest tests/oracle/test_lifecycle_state_machine.py -v
python -m pytest tests/oracle/test_chaos.py -v

# Fast subset (exclude chaos/replay which involve multi-step sequences)
python -m pytest tests/oracle/ -v --ignore=tests/oracle/test_chaos.py
```

No markers needed (the repo has no `pytest.ini` and no custom marker
registration). File-level grouping provides sufficient granularity.

### 5.2 CI integration

Oracle tests are pure unit tests — no network, no real Arena API, no real s6
container. They run in the existing CI environment with no additional setup.
Expected runtime: <5 seconds for the full `tests/oracle/` suite (all tests use
`tmp_path` and `MagicMock`; no sleeps or I/O waits).

### 5.3 Coverage targets

| Component | Target coverage | Rationale |
|---|---|---|
| Lifecycle FSM | 100% of transitions | Missing a transition is a correctness bug |
| Ledger append/read | 100% | Data integrity critical |
| Lease acquire/renew/release/fence | 100% | Fencing failures = split-brain |
| Replay | ≥95% | Must cover all event types |
| Action exactness | ≥95% (can't cover every clamp path) | High but not 100% — some normalization edge cases are Arena-specific |
| Chaos | Scenario-based, not line-based | Each test is a named failure mode |

---

## 6. Key Design Decisions & Rationale

### 6.1 Why a shared `conftest.py` for Oracle tests only

The rest of the test suite deliberately avoids `conftest.py` — each test file
is self-contained with local fixtures and `_row()`-style factories. This works
because existing tests test independent modules.

Oracle tests are different: six test files all need the same `oracle_dir`,
`ledger`, `fake_client`, and `oracle` fixtures, plus the `_event()` /
`_table_state()` / `_decision()` factories. Duplicating these across six files
would be ~200 lines of repeated setup. A single `conftest.py` scoped to
`tests/oracle/` does not affect any other test file (pytest's conftest
inheritance is directory-based).

### 6.2 Why canned JSONL fixtures instead of programmatic generation

The `event_sequences/*.jsonl` files serve a dual purpose:
1. **Replay tests** load them directly into the ledger — testing real file I/O.
2. **Human review** — a developer can read a `.jsonl` file and understand the
   exact scenario being tested, which is harder with a `_build_chaos_sequence()`
   factory.

This mirrors the existing pattern where `hand_logs/run_*.jsonl` files are real
artifacts analyzed by replay scripts, and test helpers like `_write_log()`
create synthetic versions of the same format.

### 6.3 Why no Hypothesis / property-based testing

The repo has zero Hypothesis usage across 35+ test files. Adding it would
introduce a new dependency and a different testing paradigm. The lifecycle FSM's
transition table is finite and enumerable, so parametrized tests achieve the
same coverage deterministically. If property-based testing is desired later, it
can be added incrementally to `test_lifecycle_state_machine.py` without
restructuring.

### 6.4 Why time is mocked, not real `time.sleep`

The existing `CircuitBreaker` tests (`test_main_loop.py` L400–472) manipulate
state directly rather than sleeping. The `bot_supervisor.py` tests mock
`time.sleep`. Oracle lease/TTL tests follow the same pattern — mock
`time.time()` to advance the clock deterministically. This keeps tests
instantaneous and deterministic.

### 6.5 S6 replay tested without a real container

The s6-overlay supervisor's only interaction with the Oracle is process
restart. The Oracle's recovery logic is `Oracle(base_dir=...).recover()` —
constructing a new instance pointing at an existing ledger directory. Testing
this does not require Docker, s6-rc, or `/run/service/`. The
`hermes-s6-container-supervision` skill confirms that container-level s6 tests
use a separate `tests/docker/` harness with real containers, which is
unnecessary for Oracle's recovery semantics.

---

## 7. Mapping to Implementation Plan

The implementation plan should produce modules in this order (each layer
testable independently):

| Phase | Module | Tests from this doc |
|---|---|---|
| 1 | `src/oracle/ledger.py` — append-only event ledger | §4.2 |
| 2 | `src/oracle/lease.py` — lease + fencing tokens | §4.4 |
| 3 | `src/oracle/lifecycle.py` — FSM + recovery via replay | §4.1, §4.5 |
| 4 | `src/oracle/action.py` — action exactness wrapper | §4.3 |
| 5 | Wire into `src/main.py` `_run_playground_loop` | §4.6 (chaos, integration) |
| 6 | Wire into `scripts/bot_supervisor.py` restart path | §4.5 (S6 restart) |

**TDD order:** Write §4.2 (ledger) tests first → implement ledger → write §4.4
(lease) tests → implement lease → etc. This matches the repo's TDD convention
documented in `poker-bot-strategy-optimization` skill: "Write regression tests
first → add failing test for intended behavior → only then patch code."

---

## 8. Risks & Open Questions

1. **Ledger growth:** The existing `events.jsonl` halt log grew to 67.6 MB in
   production (noted in the strategy-optimization skill pitfalls). The Oracle
   ledger needs rotation or compaction. **Decision for implementation plan:**
   daily rotation (matching `hand_logger.py`'s `run_YYYYMMDD.jsonl` pattern)
   plus a compaction snapshot for replay efficiency.

2. **Fencing token persistence:** If the fencing counter is in-memory, a
   restart resets it to 0, breaking monotonicity. **Decision:** persist the
   counter in the ledger (max token seen during replay) or a small
   `fence_counter.json` file with atomic writes (pattern from `state.py`).

3. **Replay determinism with wall-clock TTL:** Replay uses event timestamps,
   but lease TTL is wall-clock. A crash at 12:00:00 with replay at 12:05:00
   will see all leases as expired. **Decision:** replay should reconstruct
   state-as-of-last-event, then evaluate TTL against current time. This
   correctly fences orphaned leases without false-positive expiry of
   in-progress hands.

4. **Integration with existing `tournament_circuit_breaker.py`:** The Oracle
   ledger could subsume the halt `events.jsonl`, but the halt file has
   production deployment dependencies (supervisor, watchdog). **Decision:**
   keep halt files as-is initially; Oracle ledger is additive. Migration is a
   follow-up once Oracle is proven in production.
