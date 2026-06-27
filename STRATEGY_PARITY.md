# Strategy Parity Invariant

Playground is the walk-forward test bed for the same poker strategy core used in Tournament. Hidden strategy forks based on Arena labels are bugs.

## Hard rule

```text
one shared strategy core
+ observable poker/game state
+ optional explicit experiment id
= decision
```

Never:

```text
competition name contains "playground" or "tournament"
= different ranges, thresholds, risk appetite, bluffing, or value logic
```

## What competition mode may affect

`--competition`, `competition_id`, Arena `kind`, and competition names may affect only non-strategy plumbing:

- API loop/routing (`eval` vs PVP polling/joining)
- registration/join/rebuy/payment behavior
- state-file/log-file naming
- leaderboard/status accounting
- incident/report labels
- table-size parsing when it comes from Arena state

They must not select hand ranges, postflop valuation, risk thresholds, bluff frequencies, or raise-war behavior.

## Strategy inputs that are allowed

Strategy may differ based on observable state available to both Playground and Tournament:

- hole cards, board, street, position
- table size / active players
- stack, pot, SPR, pot commitment, stack multiple
- to-call/current-bet/facing size, blind pressure
- legal actions and raise bounds
- opponent stats/profiles when observed through the same runtime path
- bankroll/drawdown state only when represented as shared state, not by competition label

When Arena fields disagree, prefer the maximum observed pressure for safety. Example: use `max(current_bet, to_call)` for facing-raise pressure unless a caller proves different semantics.

## Shared risk overlay

The stack-preservation/risk overlay is shared strategy logic. It must depend on observable risk state:

- stack multiple (`total_chips / initial_chips`)
- risk amount and risk percentage
- facing size in big blinds
- hand class / relative strength
- premium preflop hands or nutted postflop classes

It must not check competition names. Legacy profile keys such as `tournament_risk_overlay.contexts` are read only as backwards-compatible shared config and collapsed into one conservative policy; `competition_name_keywords` are intentionally ignored.

## Shortcut-path metadata

Any shortcut decision path must preserve enough semantic metadata for downstream guards. In particular:

- low-SPR jam/fold must tag straight flushes and quads as `relative_strength="NUTS"`
- amount validation/clamping must preserve `hand_equity`, `hand_tier`, `relative_strength`, and `spr`
- deadline fallbacks should preserve partial context when available

Missing metadata can make downstream risk code treat an absolute monster as unknown strength and fold incorrectly.

## Explicit walk-forward experiments

Intentional divergence is allowed only behind an explicit experiment gate:

- `walk_forward_experiment_id` or equivalent named config/arg/env value
- visible at startup in logs
- included in watchdog/incident/report output
- included in chart/postmortem labels
- default value means no divergence
- tests prove default Playground and Tournament labels produce identical decisions for identical observable state

Do not encode experiments as `if playground` or `if tournament`.

## Test hygiene for pinned hands

Pinned hand names must match the evaluated poker category. If a case says quads, nuts, flush, etc., verify it with `HandEvaluator` or an explicit helper assertion. A semantically-invalid fixture can hide the wrong bug.

Critical parity regression categories:

1. Same observable state under Tournament and Playground labels yields identical decisions.
2. Legacy context keywords do not select different strategy.
3. AJo/speculative hands fold under raise-war pressure, including `current_bet=0` + nonzero `to_call` states.
4. Completed-flush no-blocker made hands do not value-raise.
5. Absolute monsters through normal postflop and low-SPR jam/fold are not folded by risk overlay.
