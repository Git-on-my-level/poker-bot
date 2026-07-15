# Shadow-readiness gate before enforced Playground cutover

S7 is now running the adapter in shadow mode. Complete these additive fixes TDD-first; no mode flip, no admission pause change, no live restart in this pass.

1. Shadow evidence must be durable and correlated, not in-memory only: persist observation, decision/final action, risk validation status/reason, legacy submit attempt/result/ack/failure in the SQLite ledger or dedicated FK-backed evidence tables. No evidence write failure may prevent servicing an existing action in shadow, but it must emit a health/degradation signal that blocks future admission promotion.
2. Main must invoke `record_observation` and `record_decision` with actual table state/decision context so the shadow chain is meaningful; not merely join/submit records. Do not send extra Arena calls.
3. Run identity must be stable across restart for the same active competition/control DB. `main.py` must reconstruct the incomplete durable run instead of generating a new random run each process restart. Fence generation must advance durably/reject old generation. Add restart/ambiguous-intent test at adapter level.
4. Shadow validation cannot use fabricated bb=10/my_stack=1000. Pass actual action context/allowed actions/table state through adapter. If no valid risk contract is configured, record an explicit `risk_unavailable` degradation—not `risk_ok=True`—which blocks enforced promotion but never changes an obligated poker action in shadow.
5. Add a deterministic shadow readiness evaluator/report: promotion is NO-GO with any unresolved intent, missing chain fields, risk_unavailable, stale fence, failed persistence, or network ambiguity. It must be silent/read-only, never pick poker actions.
6. Tests: direct fake Arena only one side effect in shadow; durable evidence persists/reconstructs after restart; exact observation→decision→risk→intent→ack chain; risk unavailable/rejected behavior; readiness NO-GO/GO fixtures. Full tests.

Update PLAN accurately. No legacy policy rewrite, dependencies, commits, S7 restart, or `admission_pause` edits.