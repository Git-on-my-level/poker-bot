# Oracle-Controlled Poker Runtime Replacement — Implementation Plan

> **Status:** Production admission is **NO-GO** until every production gate below passes.
> **Evidence:** Oracle architecture review; Tournament S6 replay evidence; Phase 0 containment gate.
> **Execution:** Strict TDD, one ticket at a time, independent spec + quality review before each commit.

## Goal

Replace scattered file flags, restart loops, direct Arena writers, and governance-driven action overrides with a system in which:

1. a **single-writer lifecycle controller** governs admission and recovery;
2. a **fenced Arena gateway** is the sole side-effecting Arena client;
3. an **append-only SQLite event ledger in WAL mode** is authoritative and replayable for this single-host runtime;
4. a separate **action runtime** always services existing obligations via a complete pinned policy;
5. audit failures suspend new admission but never synthesize check/fold behavior.

## Non-negotiable scope constraints

- `service_only_decision`, `_service_existing_tables_only`, governance action overrides, internal restart loop, file-backed halt authority, direct un-fenced Arena writes, auto-reentry/rebuy, and production execution from the working tree are legacy mechanisms to remove.
- No threshold/profile/alert change is accepted as a replacement for this architecture.
- A lifecycle state can never be an input to poker strategy selection.
- If Arena cannot certify a leave/unseat primitive or exposure cannot be bounded before entry, Tournament admission remains permanently disabled.

## Architecture target

```text
Lifecycle Controller (only lifecycle writer) ──typed commands──> Arena Gateway
                                                                  │
Action Runtime (strategy → risk → exact action) ──fenced writes─┘
          │
          └──── SQLite append-only event ledger (WAL + FULL sync)
                         │
                 Audit / Health Plane (may request SuspendAdmissions only)
```

## Lifecycle states

`UNREGISTERED`, `AVAILABLE`, `JOINING`, `SEATED`, `HAND_IN_PROGRESS`, `DRAINING`, `PAUSED_NO_NEW_ENTRY`, `REVIEW_REQUIRED`, `RECOVERY_APPROVED`, `BUSTED`, and optionally `COMPLETED`.

Transitions are generated from one versioned definition and use compare-and-swap state versions. `BUSTED` has no outgoing transition. `DRAINING` cannot become `AVAILABLE`; it ends only on fresh positive Arena release proof.

## Production gates

- No `SERVICE_ONLY` or governance action override in source/artifact.
- Exactly one external supervisor; no internal restart loop.
- Gateway is the only credentialed/write-capable Arena client.
- SQLite lifecycle projection and append-only event ledger are authoritative for one host.
- Every action chain is complete, exact, immutable, correlated, and reconcilable.
- S6 replay proves suspension does not create a losing action policy.
- Primary and rescue policies have Tournament certification.
- All historical failure classes have structural regressions.
- Immutable signed artifacts; no working tree execution.
- Two-human, one-use, expiring recovery approval only; no auto admission/rebuy.
- Shadow + capped canary pass with zero structural exceptions.

---

## Phase 0 — Containment and forensic preservation

### Ticket 0.1: Freeze admission without degrading active obligations

**Files:**
- Modify: `src/arena_client.py`
- Create: `tests/test_admission_gate.py`
- Create (runtime state only): `data/admission_pause.json`

**Behavior:** temporary containment blocks `join()` and `rebuy()` before any HTTP side effect. It does not affect `pending_actions()`, `submit_action()`, or status reads. This is explicitly temporary and not lifecycle authority.

**Verification:**
```bash
.venv/bin/python -m pytest tests/test_admission_gate.py tests/test_all_games_watchdog_circuit.py tests/test_bot_supervisor.py tests/test_tournament_drawdown_circuit_breaker.py -q
python3 -m py_compile src/arena_client.py
```

### Ticket 0.2: Preserve a content-addressed S6 replay corpus

**Files:**
- Create: `tests/control/fixtures/s6/manifest.json`
- Create: `tests/control/fixtures/s6/recent_tables.csv`
- Create: `tests/control/fixtures/s6/local_decisions.jsonl`
- Create: `scripts/build_s6_replay_corpus.py`
- Test: `tests/control/test_s6_corpus.py`

**Steps:**
1. Add failing test requiring manifest hashes and minimum evidence fields.
2. Copy only the verified, relevant S6 data; retain source paths and SHA-256 hashes.
3. Test that corpus has peak 1246, suspension at 607, final 2, complete chronology, and explicit telemetry gap marker after the last local decision.
4. Ensure no credentials/raw API key enter fixtures.

**Gate:** Corpus must be deterministic and independently reproducible before altering runtime behavior.

---

## Phase 1 — Lightweight single-host foundation and release immutability

### Ticket 1.1: Establish SQLite control-plane storage

**Files:**
- Create: `src/control/storage.py`
- Create: `src/control/schema.py`
- Test: `tests/control/test_storage.py`

**Design:** Use Python stdlib `sqlite3` with `journal_mode=WAL`, `synchronous=FULL`, foreign keys enabled, a single lifecycle-writer connection, and atomic transactions. The database path is local runtime state and is never committed. It replaces file flags as lifecycle authority for this single-host deployment; a future multi-host deployment requires a reviewed storage/fencing migration before enabling a second writer.

**TDD acceptance:** database initialization verifies WAL and durable-sync settings; an invalid/unwritable database path fails admission readiness. No external service or secret-managed DSN is required.

### Ticket 1.2: Immutable release manifest

**Files:**
- Create: `src/control/release.py`
- Create: `scripts/build_release_manifest.py`
- Test: `tests/control/test_release_manifest.py`

**Manifest fields:** package/image digest, Git SHA, build attestation, Arena adapter hash, strategy/rescue/risk/model hashes, normalized-context schema version, config hash, database schema version, tournament-certification report hash.

**Invariant:** a participation pins one verified release. Any hash mismatch is a structural health failure that suspends admission.

---

## Phase 2 — Authoritative event ledger and local WAL

### Ticket 2.1: Append-only ledger schema and repository

**Files:**
- Create: `src/control/ledger.py`
- Create: `src/control/models.py`
- Create: migration `0001_control_plane.py`
- Test: `tests/control/test_ledger.py`

**Events:** `PendingActionObserved`, `PolicyInputBuilt`, `PolicyEvaluated`, `RiskEnvelopeComputed`, `RiskApproved`, `ActionSubmitIntentPersisted`, `ActionSubmissionAttempted`, `ActionSubmissionResult`, `ActionAcknowledged`, `HandOutcomeObserved`, `StackDeltaRecorded`, plus lifecycle and observation events.

**Invariant tests:** append-only permissions, unique event IDs, `(stream_id, sequence)` uniqueness, causal correlation, per-stream hash chaining, duplicate command rejection, and projection replay equivalence.

### Ticket 2.2: Local fsynced WAL and reconciliation queue

**Files:**
- Create: `src/control/wal.py`
- Test: `tests/control/test_wal.py`

**Behavior:** intent is fsynced before the Arena action. Admission is blocked if central ledger or local WAL is unhealthy. Existing obligations can proceed with one surviving durable sink and backfill later. Never replace an audit failure with a fold policy.

---

## Phase 3 — Lifecycle Controller

### Ticket 3.1: Versioned transition definition and projection

**Files:**
- Create: `src/control/lifecycle.py`
- Create: `src/control/transitions.py`
- Test: `tests/control/test_lifecycle.py`

**TDD matrix:** legal and illegal transitions; expected-version conflict; terminal `BUSTED`; no auto-reentry; no `DRAINING -> AVAILABLE`; recovery requires matching one-use approval.

### Ticket 3.2: Admission leases and recovery approvals

**Files:**
- Create: `src/control/admission.py`
- Create: `src/control/recovery.py`
- Test: `tests/control/test_admission.py`, `tests/control/test_recovery.py`

**Invariants:** `JoinSubmitted` requires `AVAILABLE` + fresh one-use lease. `SuspendAdmissions` revokes unused leases transactionally. Recovery approval is two-human, release-specific, expires, and is consumed exactly once.

### Ticket 3.3: Positive release and drain semantics

**Files:**
- Modify: `src/control/lifecycle.py`
- Test: `tests/control/test_drain.py`

`DRAINING` ends only with a fresh Arena observation after the last action acknowledgement proving no `locked_in_play`, no pending action, no active table/hand, no join in flight, and no unresolved submission. Lifecycle suspension cannot alter policy selection.

---

## Phase 4 — Fenced Arena Gateway

### Ticket 4.1: Gateway and typed commands

**Files:**
- Create: `src/control/gateway.py`
- Modify: `src/arena_client.py` (transport-only adapter; no lifecycle rules)
- Test: `tests/control/test_gateway.py`

**Commands:** typed `Join`, `Rebuy`, `SubmitAction`, all with idempotency key, run ID, expected state version, and fencing generation. Reads remain separately available through normalized observation APIs.

### Ticket 4.2: Leases, fencing, and ambiguous result reconciliation

**Files:**
- Create: `src/control/fencing.py`
- Modify: `src/control/gateway.py`
- Test: `tests/control/test_fencing.py`, `tests/control/test_reconciliation.py`

**Rules:** one active writer per table/run. Gateway rejects stale lease generation. Action HTTP ambiguity re-fetches pending nonce/history before retry; never blind-resubmits.

---

## Phase 5 — Action Runtime and risk contract

### Ticket 5.1: Pure action runtime wrapper

**Files:**
- Create: `src/control/actions.py`
- Modify: `src/main.py` only to delegate at an adapter boundary
- Test: `tests/control/test_action_chain.py`

Extract observation normalization → pinned strategy → risk contract → exact legal action → intent → gateway submission. Keep the current decision engine behind a pure versioned interface during migration.

### Ticket 5.2: Commitment-envelope risk interface

**Files:**
- Create: `src/control/risk.py`
- Test: `tests/control/test_risk_contract.py`

Risk calculates allowed commitment envelope before strategy chooses an action. It may approve/reject, never mutate a raise into call/fold/all-in. Gateway must submit exactly the risk-approved action/amount.

### Ticket 5.3: Certified rescue policy

**Files:**
- Create: `src/control/rescue_policy.py`
- Test: `tests/control/test_rescue_policy.py`

A pinned complete Tournament-certified rescue policy is allowed only on action-plane policy-health failure, never because lifecycle is paused. It must handle all legal contexts and emit the same evidence chain.

---

## Phase 6 — Audit and health plane

### Ticket 6.1: Chain-completeness auditor

**Files:**
- Create: `src/control/audit.py`
- Test: `tests/control/test_audit.py`

Missing pre-submit observation/policy/risk event, hash mismatch, deadline miss, duplicate writer, invalid config, or unresolved ambiguity is a structural violation. Auditor requests `SuspendAdmissions`; it cannot submit action or mutate lifecycle directly.

### Ticket 6.2: Statistical degradation gate

**Files:**
- Create: `src/control/degradation.py`
- Test: `tests/control/test_degradation.py`

Tournament-only, table-session clustered residual analysis. Pre-register degradation minimum, false suspension <=1% per release, at least 30 independent sessions before performance conclusion, and suspend before 20% drawdown in >=99% seeded degradation runs. This is secondary to pre-entry exposure bounds.

---

## Phase 7 — Retire legacy behavior at quiescent cutover

### Ticket 7.1: Remove destructive legacy policy and restart ownership conflict

**Files:**
- Delete: `service_only_decision` from `src/tournament_context.py`
- Modify: `src/decision_engine.py`, `src/main.py`, `scripts/bot_supervisor.py`
- Delete: internal restart wrapper in `src/main.py`
- Tests: remove/replace `test_service_only_policy_is_check_fold_not_full_engine`; add `test_incident_suspension_does_not_change_locked_table_policy`.

**Cutover precondition:** fresh Arena proof of no active obligation/pending action/ambiguous submission. No dual writer and no mid-hand transfer.

### Ticket 7.2: Remove file-backed lifecycle authority and direct writers

**Files:**
- Retire: `src/tournament_circuit_breaker.py` as lifecycle authority
- Modify: watchdog/supervisor/self-heal paths to issue/read controller commands only
- Test: `tests/control/test_no_direct_arena_writes.py`

Temporary `data/admission_pause.json` is removed only after controller admission suspension is live and verified.

---

## Phase 8 — Replay, property, integration, and chaos gates

### Ticket 8.1: S6 golden replay

**Files:**
- Create: `tests/control/test_s6_replay.py`

At 607, assert `DRAINING`, zero later joins/reentries, full action pipeline for every subsequent observed pending action, no governance override, stable state across forced restarts, and telemetry gap detected/reconciled. The test does not assert profitability.

### Ticket 8.2: State-machine and failure-injection suite

**Files:**
- Create: `tests/control/test_transition_properties.py`
- Create: `tests/control/test_chaos.py`
- Create: `tests/control/fake_arena.py`

Inject duplicate/out-of-order observations, accepted-but-unacknowledged action, controller/gateway/action-worker kill at every event boundary, stale lease, WAL loss, central DB outage, clock skew, primary/rescue exception, and restart storm.

### Ticket 8.3: Historical regression matrix

Test structural prevention for: service-only attrition, random-hand equity model, raise→call clamp stack-off, dead configuration, dropped decision telemetry, locked-in-play misclassification, duplicate supervisor, halt-file growth, and uncommitted runtime code.

---

## Phase 9 — Shadow and capped canary

### Shadow-readiness gate (implemented 2026-07-12 — TDD)

**Status: ✅ All 6 requirements implemented and verified**

All 375 control-plane tests pass, all 1791 total project tests pass.

**1. Durable evidence persistence with degradation signal**
- Created `src/control/evidence.py`: `ShadowEvidenceStore` persists observation, decision, and submit_action records to SQLite via dedicated `shadow_evidence` table with FK to `hash_chain(run_id)`.
- Created `src/control/runtime_adapter.py`: `degradation_signal_active()` method reports persistence failures without blocking existing action servicing.
- Evidence write failure is non-fatal: shadow still submits through legacy client. Degradation blocks readiness promotion only.
- Tested: `test_evidence_persisted_to_sqlite_not_memory_only`, `test_evidence_reconstructs_after_restart`, `test_evidence_write_failure_preserves_action_servicing`, `test_degradation_signal_blocks_readiness_promotion`

**2. Main invokes record_observation/record_decision with actual context**
- Updated `src/main.py` playground loop: calls `_adapter.record_observation()` and `_adapter.record_decision()` with actual `table_state` (bb, my_stack, allowed_actions, pot, street, position) before every action decision.
- Updated `_submit_action()` to pass real risk context (bb, my_stack, allowed_actions, pot) through `context=` kwarg to `adapter.submit_action()`.
- Tested: `test_no_arena_call_for_observation_recording`, `test_no_arena_call_for_decision_recording`, `test_observation_context_stored_completely`, `test_decision_context_stored_completely`

**3. Stable run identity across restart + fence durability**
- `RuntimeAdapter.reconstruct()` recovers `run_id` from `lifecycle_state` → `hash_chain` → `shadow_evidence` tables.
- `RuntimeAdapter._recover_fence_state()` persists fence generation to `fence_state` table; auto-persists on `new_generation()` and `revoke_below()`.
- Reconstruct restores fence generation and revocations durably.
- Tested: `test_run_identity_persists_across_restart`, `test_fresh_db_reconstruct_creates_single_run`, `test_fence_generation_persists_durably`, `test_restart_with_ambiguous_intent_is_rejected`

**4. Real risk context (no fabricated bb=10/my_stack=1000) + risk_unavailable**
- `RuntimeAdapter.submit_action()` accepts optional `context=` dict with real `bb`, `my_stack`, `allowed_actions`.
- When `risk_contract is None`, records explicit `risk_available: False` and `risk_unavailable` degradation — not `risk_ok=True`.
- Risk rejection in shadow mode still submits original action through legacy client (never mutates).
- Tested: `test_risk_validation_uses_passed_context`, `test_risk_validation_rejects_oversized_raise_with_real_context`, `test_risk_unavailable_when_no_contract`, `test_risk_unavailable_blocks_readiness`, `test_risk_contract_passes_allowed_actions_context`

**5. Deterministic shadow readiness evaluator**
- Created `src/control/readiness.py`: `ShadowReadinessEvaluator` checks 6 conditions: unresolved intents, missing chain fields, risk_unavailable, stale fence, failed persistence, network ambiguity.
- Returns `ReadinessReport` with `GO`/`NO_GO` verdict and detailed flags.
- Read-only: zero Arena calls, never picks poker actions.
- Tested: `test_go_when_all_clean`, `test_no_go_stale_fence`, `test_no_go_failed_persistence`, `test_no_go_missing_chain_fields`, `test_no_go_unresolved_intent`, `test_readiness_report_is_read_only`, `test_evaluate_shadow_readiness_convenience_function`

**6. Integration tests**
- Complete observation→decision→risk→intent→ack chain correlation
- `test_shadow_one_side_effect_per_action` verifies exact legacy call counts
- `test_observation_context_stored_completely` and `test_decision_context_stored_completely`

**Files created:**
- `src/control/evidence.py` — Durable shadow evidence persistence
- `src/control/readiness.py` — Shadow readiness evaluator
- `tests/control/test_shadow_readiness.py` — 27 TDD tests covering all 6 requirements

**Files modified:**
- `src/control/runtime_adapter.py` — Evidence store, real context, risk_unavailable, stable reconstruction, fence durability, degradation signal
- `src/main.py` — Wire record_observation/record_decision with actual table state; pass real context to submit_action

**Test results:**
- Control tests: 375 passed
- Total tests: 1791 passed, 9 skipped
- No deps, commits, S7 restart, admission_pause edits, or broad strategy changes

1. Shadow consumes raw Arena observations but gateway cryptographically rejects side effects.
2. Require >=100,000 completed pending-action chains, >=50 complete lifecycle sequences, 100% reconciled event-chain completeness, zero illegal transitions/unauthorized joins/action mutations, p99 under half the shortest Arena deadline.
3. Canary only through a dedicated account or enforceably capped stack with one irreversible exposure <=10% approved release capital.
4. Require 30 independent capped Tournament runs with zero structural failures.

## Final production authorization

A human engineering owner and independent risk owner must review the evidence bundle and sign a release-specific, expiring, one-use recovery approval. Failure of any production gate remains **NO-GO**, with no alert waiver.
