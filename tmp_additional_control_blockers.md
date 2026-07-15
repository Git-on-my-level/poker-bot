# Additional no-go integration defects found by direct source read

Do not cut over while these exist. TDD each.

1. `DrainReleaseProof` exists but `LifecycleController.transition_to_completed()` and `transition_to_review_required()` never accept or verify it. Wire the typed proof into the DRAINING exits; reject absent/stale/nonpositive proof. Ensure proof time is later than persisted last action acknowledgement, not a caller-supplied arbitrary string. Record proof evidence in ledger atomically with transition. Existing generic `transition(COMPLETED)` must not bypass it.
2. `FencedGateway.reconcile_ambiguous(idempotency_key, confirmed_success)` ignores `confirmed_success` and simply clears ambiguity. Replace with durable reconciliation state: confirmed success consumes the command permanently; confirmed not-sent may only authorize a NEW idempotency key/lease after evidence recorded. Same command key can never get a second side effect. Record/update action intent results in SQLite, never swallow intent-write errors.
3. Gateway leases/ambiguity currently live only in process memory; restart loses both. Persist command/lease state in the ledger schema and reconstruct or reject unresolved commands at gateway startup. Add restart tests.
4. New lifecycle/action/gateway foundation is still not integrated with the live runtime. Do not attempt a live cutover yet, but add a narrow, testable integration adapter around existing Arena client action submission that supports shadow mode first. It must only observe/record and never issue duplicate side effects in shadow mode.
5. Ensure Arena side-effecting writes never bypass the eventual adapter/gateway once active. Add an integration seam; do not rewrite poker decision policy.

6. **Critical atomicity defect:** Ledger currently uses SQLite autocommit (`isolation_level=None`), so `with conn:` does not make lifecycle event append + CAS a transaction. Use explicit `BEGIN IMMEDIATE` / COMMIT / ROLLBACK (or non-autocommit isolation) around every multi-statement state mutation. Add a real injected-CAS-failure test proving the appended event is rolled back, no orphan exists, and projection/event remain consistent.

No main.py cutover in this pass; no Phase0 change, no live process restart, no dependencies/commits.