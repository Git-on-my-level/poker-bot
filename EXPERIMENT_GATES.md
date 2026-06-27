# Walk-Forward Experiment Gates

This repo treats live Playground as the proving ground for Tournament strategy. By default both use the same canonical strategy profile and decision logic. Any intentional divergence must be explicit, named, and auditable.

## Current enforcement status

The current live code enforces the safe default: no Playground/Tournament strategy fork without an explicit experiment mechanism. The `walk_forward_experiment_id` plumbing described below is the required contract for any future intentional divergence; it should be wired before introducing such a divergence.

## Required fields for intentional divergence

A future walk-forward experiment must have a stable identifier such as:

```text
walk_forward_experiment_id=<short-name-or-ticket>
```

The identifier must be visible in:

- process args or environment/config dump
- `STRATEGY_PROFILE_ACTIVE` startup logging
- watchdog and incident bundles
- chart/report/postmortem output
- commit message or experiment note

If no experiment id is present, Playground and Tournament labels must not alter strategy decisions.

## Promotion checklist

Before promoting a Playground experiment into the canonical profile:

1. State the hypothesis and expected failure mode.
2. Add or update regression tests for the targeted spot.
3. Run focused tests for changed behavior.
4. Run the broader strategy/supervisor regression target when touching runtime flow.
5. Run an ad-hoc `/tmp/hermes-verify-*` script when the workspace verifier asks for changed-behavior evidence.
6. Monitor live bots after restart for at least one watchdog cadence; use 30 minutes for high-risk changes.
7. Record incident context, profile path/version, and experiment id in reports.

## Default canonical runtime

Live PVP auto-start paths should use:

```text
strategy_profile_pvp_v4.yaml
```

`src.main` logs the active profile as:

```text
STRATEGY_PROFILE_ACTIVE path=... version=... pvp_mode=... competition_arg=... competition_id=...
```

For PVP, startup should fail closed if the selected profile is not a PVP/canonical profile.

## Forbidden patterns

Do not introduce:

```python
if "tournament" in competition_name.lower():
    tighten_ranges()

if args.competition == "playground":
    widen_bluffs()
```

Use observable state instead:

```python
if stack_multiple >= 5 and risk_pct >= 0.20 and relative_strength != "NUTS":
    fold_or_downgrade()
```

## Incident bundles

When a watchdog reports a strategy incident, the bundle should capture enough data to reproduce the decision even if logs rotate:

- competition id/name/kind and season
- profile path/version/pvp mode/experiment id
- process PID and command line
- hole cards, board, street, table id/number
- stack, pot, `to_call`, `current_bet`, big blind, legal actions
- action, amount, confidence, reasoning, equity, relative strength
- last relevant log lines and loss-tracking state

`recent-tables` may return no rows for live competitions, so incident bundles should not rely on later API availability for root-cause forensics.
