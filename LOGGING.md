# Runtime Logging and Forensics

## Current log locations

| Path | Purpose |
|---|---|
| `data/logs/bot_<competition_id>.log` | live bot stdout/stderr for one competition |
| `data/incidents/*.json` | watchdog incident bundles for LLM review |
| `hand_logs/run_YYYYMMDD.jsonl` | generated hand decision logs |
| `data/game_tracking.jsonl` | periodic all-games performance snapshots |

Runtime files are not source. Do not commit logs, pid files, generated incident bundles, or raw API dumps unless explicitly turning them into test fixtures.

## Startup profile proof

Every live bot must log the effective strategy profile at startup:

```text
STRATEGY_PROFILE_ACTIVE path=... version=... pvp_mode=... competition_arg=... competition_id=...
```

This line is the first thing to check when comparing Playground and Tournament behavior. `competition_arg=playground` can be API-loop routing for PVP Tournament IDs; it is not a strategy selector.

## Preserve logs on restart

Forensics are much weaker if the current log is overwritten during restart. Before replacing a live bot log, prefer one of these patterns:

```text
bot_<competition_id>.log                 # current
bot_<competition_id>_<UTC timestamp>.log  # archived previous run
```

or keep current as a symlink to timestamped files.

When changing supervisor restart behavior, verify that incident-relevant logs are not destroyed before the watchdog can bundle context.

## Incident bundle minimum

For big-loss/raise-war/trap incidents, include enough context to reproduce locally:

- competition id/name/kind, season, table id/number
- profile path/version/pvp mode and experiment id if any
- process PID/cmdline
- hole cards, board, street, position, player count
- stack, total chips, initial chips, pot, big blind
- `current_bet`, `to_call`, legal actions, min/max raise
- selected action, amount, confidence, reasoning
- equity, hand tier, relative strength, SPR when available
- last relevant log lines

Do not rely solely on later `recent_tables` calls; live competitions may return no recent rows.

## Debug log hygiene

High-volume diagnostic markers such as `V10-DBG` are useful while fixing a leak but should not be the only durable evidence. If a diagnostic explains a strategic decision, promote the important fields into structured hand logging or incident bundles.

## Secrets

Never log or commit API keys, wallet secrets, private keys, passwords, or raw credential files. Redact with `[REDACTED]` if an incident report needs to show surrounding config.
