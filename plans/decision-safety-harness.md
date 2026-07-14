# Decision Safety Harness

**Goal:** prevent protocol/state/sizing failures in offline replay, deterministic simulation, or CI before they can reach Arena.

## Non-negotiable invariant
Every submitted action must be derived from one immutable `DecisionContext` and meet:

1. action is currently legal;
2. amount is in the observed legal range and does not exceed stack;
3. final submitted action/amount exactly equals the risk-approved intent;
4. one observation/declaration produces at most one durable command;
5. ambiguous transport outcome is non-retryable until reconciled;
6. terminal result can never be inferred from local cache alone.

## Layers

### 1. Pure decision kernel
Extract `decide(context) -> ActionIntent | Reject` with no HTTP, files, random globals, or mutable strategy state. `DecisionContext` must include table/hand id, street, legal actions, min/max amounts, stack, pot, to-call, positions, board, cards, and competition context. All normalisation happens before risk approval; after approval final action is immutable.

### 2. Deterministic Arena contract simulator
Implement a fake server/state machine that owns legal actions, stack accounting, forced bets, table/hand transitions, duplicate delivery, stale observations, partial responses, timeouts, and reconnects. It should reject illegal command sequences exactly like a protocol oracle.

### 3. Golden replay corpus
Convert every production incident into a minimal fixture containing raw observations, decision contexts, accepted/rejected commands, stack transitions, and outcome. Replay exact historical sequences in CI. The Table 81874 fixture must assert no action exceeds observed stack and no proxy "all-in" can become a larger raise.

### 4. Generative/property tests
Generate thousands of valid and adversarial contexts. Test invariants, not exact strategy choices: legal action, amount bounds, monotonic command ledger, no duplicate dispatch after restart, no state-derived fold/check fallback, and loss bounded by configured exposure budget.

### 5. Differential and mutation tests
For a fixed replay corpus, compare legacy adapter output to pure-kernel output until intentionally changed. Mutate legal-action sets, raise bounds, stack, player count, API order, and action acknowledgements; every mutation must either produce a valid legal intent or a typed reject, never a fabricated substitute action.

### 6. Promotion gates
CI blocks merge/enforce promotion unless unit + replay + property + fault-injection suites pass, S6 and Playground catastrophic-loss fixtures pass, code coverage includes action normalisation/risk/gateway branches, and shadow telemetry has complete chains with no ambiguity/degradation.

## First vertical slices
1. ✅ Table 81874 replay: reproduce old illegal 1,665 raise with 333 observed stack; prove new kernel rejects it before gateway. (commit: see git log)
2. Raise-wars: generate 0–10,000 BB opponent raises and enforce `amount <= observed stack` plus explicit premium/stack-off policy.
3. Gateway crash matrix: reserve→crash, HTTP timeout→crash, acknowledgement→crash, restart; prove exactly zero duplicate writes.
4. Observation consistency: changing player count or legal actions mid-hand must invalidate context and require a fresh observation.

## CI commands
- focused incident replay suite on every edit to decision/risk/gateway code;
- 10k deterministic seeded property cases in pull-request CI;
- nightly 100k fuzz matrix with seed/artifact retention for failures;
- no production promotion from a branch without the full suite and shadow gate report.
