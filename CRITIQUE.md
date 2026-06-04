# 🔍 Operational Critique: Scaling Forever Poker Bot

## Executive Summary

The plan is strategically sound — the panel-exploitation thesis is correct and the architecture is well-structured. However, a thorough code review reveals **8 categories of operational risk** that could cause failures during live competition. Most critically: the StrategyProfile and PanelProfiler are **completely disconnected from the running code**, the MC equity pipeline has **no deadline-aware fallback in postflop**, and the main loop has **no crash recovery** mechanism. These are not theoretical concerns — they will cause lost hands in live play.

---

## 1. 🔴 CRITICAL: StrategyProfile & PanelProfiler Are Ghost Code

**The decision engine and main loop never load or use StrategyProfile or PanelProfiler.**

The PLAN.md describes an architecture where `strategy_profile.yaml` governs all decision thresholds and `panel_profiler.py` builds per-opponent exploit tables. The code for both exists and is well-written. But:

- `DecisionEngine.__init__()` does not load `StrategyProfile`
- `main()` never instantiates `PanelProfiler`
- `postflop.py` hardcodes all thresholds (e.g., `0.75` for cbet, `0.65` for value bet)
- `preflop.py` hardcodes all ranges and sizing
- `bet_sizing.py` hardcodes all fractions
- The `_apply_bet_sizing()` method in `decision_engine.py` never reads from StrategyProfile

**Impact:** The entire adaptation pipeline (Layers 1-5 in the plan) is non-functional. Hot-reloading, panel exploits, drift-triggered retuning — none of it works. The bot plays with hardcoded parameters regardless of what's in `strategy_profile.yaml`.

**Mitigation:**
1. Wire `StrategyProfile` into `DecisionEngine.__init__()` and pass it through to `preflop.py`, `postflop.py`, `bet_sizing.py`
2. Replace every hardcoded threshold with `profile.get("equity.all_in_threshold")` etc.
3. Wire `PanelProfiler` into `main()` and pass exploit_table to `DecisionEngine.decide()`
4. Add integration test that verifies changing YAML changes decision output

---

## 2. 🔴 CRITICAL: Postflop MC Equity Has No Deadline Awareness

**The postflop pipeline calls `estimate_equity(simulations=300)` with no time budget.**

In `postflop.py`, stage 2 (`_stage_hand_eval`) always runs 300 MC simulations, taking ~8-13ms on a single table. While this is fast for a single table, the problem compounds:

- **Multi-table:** The eval loop processes tables sequentially. If 5 tables are pending, that's 40-65ms just for equity computation, plus bet sizing, chat generation, and API latency.
- **`_stage_hand_eval` runs twice during MC:** Once for `evaluate()` (phevaluator), once for `estimate_equity()` (treys MC), and once for `detect_draws()`. The total pipeline is ~8ms per table.
- **No deadline check between pipeline stages:** The deadline is checked ONCE at the top of `DecisionEngine.decide()`, but `_stage_hand_eval` runs 300 simulations unconditionally. If the deadline check passes with 2.1s remaining, but the pipeline takes 500ms (including multi-table queue time), we could miss a deadline on a later table.
- **The `monte_carlo_equity` deadline_ms parameter exists but is never called from postflop.py.** Postflop uses `estimate_equity()` which has no deadline parameter.

**Impact:** Under multi-table pressure, tables with short deadlines get skipped (auto-folded) because the bot is still computing equity for earlier tables.

**Mitigation:**
1. Switch postflop to call `monte_carlo_equity()` with `deadline_ms` derived from the table's action deadline minus a safety margin
2. Add a deadline check between pipeline stages in `decide_postflop()` — abort MC early if running low
3. Reduce default simulations to 150-200 when multiple tables are pending
4. Consider pre-computing common preflop equities into a lookup table

---

## 3. 🟠 HIGH: API Race Conditions in Poll→Decide→Submit Loop

**The sequential poll-decide-submit loop has multiple race conditions:**

### 3a. Stale tableIds
Between polling `pending_actions` and submitting an action, the table state may have changed (opponent acted, hand ended). The code handles `ConflictError` (409) but:

- There's **no re-poll after conflict** — the bot just logs a warning and moves on. If 3 of 5 tables conflict, 3 actions are lost.
- No tracking of which tables were successfully acted on vs skipped in the current poll cycle.

### 3b. Double-acting on "stillOurTurn"
```python
if still_our_turn:
    logger.info("Still our turn on table %s, acting again", table_id)
```
This logs but **does NOT re-act**. The loop continues to the next table. The bot only re-polls after processing ALL pending tables. If the API says "still our turn," the bot needs to act again immediately, not after processing other tables.

### 3c. No request timeout coordination
`DEFAULT_TIMEOUT = (5, 15)` means a hung API call blocks for 15 seconds. With 5 pending tables, one hung request could cause all other tables to auto-fold. The retry strategy (3 retries with 0.5 backoff) could make this 45+ seconds.

**Mitigation:**
1. After `ConflictError`, re-poll `pending_actions` immediately before continuing
2. Implement a "still our turn" re-decide loop that acts again on the same table before moving on
3. Reduce per-request timeout to `(3, 8)` for action submission, with a hard deadline check before each API call
4. Add per-table timeout budgeting: if total time for all pending tables exceeds the shortest deadline, prioritize that table

---

## 4. 🟠 HIGH: State File Corruption & Drift Detector Non-Atomic Writes

### 4a. PokerState — Well Implemented ✅
`state.py` uses atomic writes (temp file + `os.replace`) and file locking. This is solid.

### 4b. DriftDetector — Non-Atomic Write 🔴
`drift_detector.py:_save_history()` uses `path.write_text()` — a **non-atomic write**. If the process crashes mid-write, the history file is corrupted. Unlike `state.py`, there's no temp-file-then-rename pattern. And this writes on **every** `record()` call, so it's writing frequently during live play.

### 4c. PanelProfiler — Non-Atomic Write 🔴
`panel_profiler.py` also uses direct `path.write_text()` for persistence. Same corruption risk.

### 4d. State-Arena Drift
The state file tracks `completedHands`, `adjustedBbPer100`, etc., but these are only updated when `benchmark_status()` is polled. If the API returns different values than what's in the state file, there's **no reconciliation**. The `state.update()` blindly overwrites. If the bot crashes and restarts, the state file may be hours stale.

**Mitigation:**
1. Migrate `DriftDetector._save_history()` and `PanelProfiler._save()` to the same atomic pattern as `PokerState.save()`
2. Add a state reconciliation step on startup: compare state file `completedHands` with API `benchmark_status()` and log/log if they diverge
3. Consider batching drift history saves (every N records, not every record)

---

## 5. 🟠 HIGH: Hot-Reload Safety Gaps

**StrategyProfile hot-reloading is implemented but never called, and has no safeguards if it were.**

### 5a. Never Reloaded
`StrategyProfile.reload()` exists but `main.py` never calls it. The profile is loaded once at startup (if it were wired in) and never checked again.

### 5b. Mid-Hand Inconsistency Risk
If hot-reload IS wired in and the YAML changes mid-hand, the bot could:
- Use the old `all_in_threshold=0.82` for the flop decision
- Use the new `all_in_threshold=0.75` for the turn decision on the same hand
- This creates inconsistent play that's worse than either strategy alone

### 5c. No Validation Gate
`StrategyProfile._warn_on_issues()` logs warnings but doesn't prevent applying invalid configs. A typo like `all_in_threshold: 8.2` would pass validation (it's just > 1.0, not caught by the range checks).

**Mitigation:**
1. Add a periodic reload check in the main loop (every N actions or every N seconds)
2. Only apply reloaded configs **between hands**, never mid-hand. Track `table_id` and only reload when no tables are pending
3. Add strict validation: all thresholds must be in [0, 1], probabilities in [0, 1], sizing multipliers > 0
4. If validation fails on reload, keep the previous config and log an error

---

## 6. 🟡 MEDIUM: Adaptation Pipeline Risks

### 6a. Drift Detector False Positives
The drift detector triggers when `recent_200 < all_time * 0.85`. But:
- **Variance in poker is enormous.** A 200-hand window can easily show a 30% swing even with a winning strategy. The 0.85 factor is too aggressive.
- With only 500 hands per match, the "200-hand window" represents 40% of the entire match. A bad first 200 hands would trigger drift even if the strategy is fine.
- The detector records a score snapshot on every `record()` call, but the plan says to check "on each heartbeat" — every 20 actions. With 500 hands * ~3 actions/hand = 1500 actions, that's ~75 score observations. But `benchmark_status()` returns the cumulative `adjustedBbPer100`, not a per-hand delta. Recording the cumulative score 75 times gives 75 identical-ish values (slowly changing), making the rolling windows meaningless — they're just tracking the cumulative curve, not recent performance.

### 6b. Param Sweep No Rollback
The param sweeper generates variants and writes them to `configs/`, but there's **no mechanism to promote or rollback**:
- No code that compares variant scores and selects the best
- No code that atomically swaps the active `strategy_profile.yaml` with a winning variant
- No "champion" tracking — if a variant is worse, the bot keeps using it until the next manual intervention
- The `scripts/sweep.sh` referenced in the plan doesn't exist

### 6c. Self-Play Validation Not Implemented
The `adaptation/self_play.py` file doesn't exist. The plan describes replaying 100 hands and simulating new decisions, but this is entirely unimplemented.

**Mitigation:**
1. Fix drift detection: track per-hand delta (won/lost chips per hand from `recent_tables`), not cumulative bb/100
2. Increase drift factor to 0.70 or require sustained drift across 2+ checks before triggering
3. Implement a `ChampionTracker` that atomically swaps `strategy_profile.yaml` only after validation
4. Implement self-play validation before any param promotion
5. Add `scripts/sweep.sh` and `scripts/compare_results.py`

---

## 7. 🟡 MEDIUM: Missing Infrastructure

### 7a. No Crash Recovery
If the bot crashes (OOM, unhandled exception, server kill), there's **no auto-restart**. The `main()` catches exceptions and returns 1, but:
- No systemd service or supervisor config
- No restart-with-resume logic (the API supports resume via `benchmark_start`, but the bot doesn't auto-detect a running match on startup)
- No health check endpoint or watchdog

### 7b. No Structured Metrics/Monitoring
Logging is basic Python logging. No:
- Prometheus metrics (hands played, actions submitted, errors, latency)
- Structured JSON logging for aggregation
- Dashboard or alerting for "bot hasn't acted in 30 seconds"

### 7c. Graceful Shutdown Is Incomplete
Signal handlers set a flag, but:
- The shutdown check only happens at the top of the main loop, not during long MC equity computations
- No in-flight action completion — if a decision is being computed when SIGTERM arrives, it's abandoned
- No final state save guarantee (the `finally` block in `main()` does save, but only the status field)

### 7d. No API Error Budget
If the API starts returning errors consistently, the bot loops forever retrying with `time.sleep(1.5)` between attempts. There's no circuit breaker or "too many errors, stop and alert" mechanism.

**Mitigation:**
1. Add a systemd service unit or Docker restart policy
2. On startup, check `benchmark_status()` for an active match and resume
3. Add structured logging with JSON format (optional flag)
4. Add a consecutive-error counter with exponential backoff and eventual circuit break
5. Ensure shutdown flag is checked in long-running MC loops

---

## 8. 🟡 MEDIUM: Dependency & Compatibility Risks

### 8a. pyproject.toml Lists `deuces`, Code Uses `treys`
`pyproject.toml` specifies `deuces>=0.2` as a dependency, but the code imports `from treys import Card, Evaluator, Deck`. These are different packages:
- `deuces` is the original Python 2 library
- `treys` is the Python 3 fork
- The actual installed package is `treys 0.1.8`

If someone installs from `pyproject.toml`, they'll get `deuces` (wrong package) and `import treys` will fail. The `deuces` import would also fail because the API is different.

### 8b. phevaluator + treys Card Format Compatibility
Both libraries expect rank+suit format like "Ah", "Ts", "2c" — same as arena format. But:
- phevaluator's `evaluate_cards()` requires exactly 5, 6, or 7 cards. Calling with fewer raises an error. The code handles this correctly (falling back to `_evaluate_short` for preflop), but there's no validation that board + hole = 5-7 cards before calling phevaluator.
- treys `Evaluator.evaluate()` returns an integer where **lower = better**. The code compares this correctly, but it's a frequent source of bugs.

### 8c. No Version Pinning
Dependencies have no upper bounds: `requests>=2.31`, `deuces>=0.2`. A breaking change in a dependency could silently break the bot.

### 8d. numpy/scipy Not in pyproject.toml
The plan lists `numpy + scipy` for "parameter optimization, statistical drift detection" but they're not in `pyproject.toml`. numpy is installed but scipy isn't. The `drift_detector.py` doesn't actually use either — it uses pure Python for statistics.

**Mitigation:**
1. Fix `pyproject.toml`: replace `deuces>=0.2` with `treys>=0.1.8`
2. Add `phevaluator>=0.5.3` to `pyproject.toml` (currently missing)
3. Add `pyyaml>=6.0` to dependencies (used by `strategy_profile.py` and `param_sweeper.py`)
4. Pin versions: `treys>=0.1.8,<1.0`, `phevaluator>=0.5.3,<1.0`, etc.
5. Add validation before calling phevaluator: assert 5 ≤ len(board + hole) ≤ 7

---

## 9. 🟢 LOW: Testing Gaps

### What's Tested Well ✅
- Unit tests for all modules exist (734 tests, all passing)
- `test_main_loop.py` covers table state extraction, action submission, shutdown
- `test_hand_eval.py` covers card parsing, equity estimation, draws
- `test_postflop.py` covers decision pipeline

### What's Missing ❌
1. **No end-to-end integration test** — a test that goes from API response → table_state extraction → decide → action submission with a mock API server
2. **No multi-table simulation** — what happens when 5 tables have deadlines 2 seconds apart?
3. **No deadline pressure test** — verify the fast fallback triggers correctly when < 2s remaining
4. **No strategy profile integration test** — verify that changing YAML changes decisions
5. **No crash-recovery test** — kill the bot mid-match and verify it resumes correctly
6. **No API error simulation** — what happens when 50% of API calls fail?
7. **No performance regression test** — alert if decide() takes > 50ms

**Mitigation:**
1. Create `tests/test_e2e.py` with a mock arena server that simulates a full 10-hand match
2. Add `tests/test_deadline_pressure.py` with synthetic deadline scenarios
3. Add `tests/test_multi_table.py` simulating concurrent pending actions
4. Add a CI performance gate: `decide_postflop()` must complete in < 50ms

---

## 10. Summary: Risk-Ordered Action Items

| Priority | Risk | Effort | Action |
|----------|------|--------|--------|
| P0 | StrategyProfile not wired into code | Medium | Connect StrategyProfile to DecisionEngine, postflop, preflop, bet_sizing |
| P0 | PanelProfiler not wired into main loop | Medium | Instantiate in main(), pass exploit_table to decide() |
| P0 | Postflop MC has no deadline awareness | Low | Use monte_carlo_equity with deadline_ms; add per-stage deadline checks |
| P1 | pyproject.toml lists wrong dependency | Trivial | Replace `deuces` with `treys` + add `phevaluator` + `pyyaml` |
| P1 | API race conditions (stale actions, stillOurTurn) | Medium | Re-poll after conflict; implement stillOurTurn re-act loop |
| P1 | Drift detector non-atomic writes | Low | Use temp-file-then-rename pattern like PokerState |
| P1 | Drift detection tracks cumulative score, not per-hand delta | Medium | Parse recent_tables for per-hand results |
| P2 | Hot-reload never called + no mid-hand safety | Medium | Add periodic reload between hands with validation |
| P2 | No crash recovery / auto-restart | Medium | Add resume-on-startup logic; add systemd unit |
| P2 | No param sweep promotion/rollback | Medium | Implement ChampionTracker with atomic swap |
| P3 | Missing e2e and deadline pressure tests | Medium | Create integration test suite |
| P3 | No circuit breaker for API errors | Low | Add consecutive-error counter with backoff |

**Bottom line:** The bot will play poker, but it won't play the *planned* poker. The hardcoded thresholds mean it cannot adapt, cannot exploit the panel, and cannot improve without code changes. Fixing the P0 items is essential before any live competition.
