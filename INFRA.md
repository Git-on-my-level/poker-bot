# Poker Bot Infrastructure Guide

> **For future agents** — read this first before touching monitoring, cron jobs, or bot process supervision.

## Current architecture

The poker bot now uses one deterministic, script-only watchdog for live game infrastructure:

| Component | Path / cron | Role |
|---|---|---|
| All-games watchdog | `scripts/all_games_watchdog.py` | Discovers active Arena poker competitions, handles tournament join-once guard, runs bot supervision, writes performance snapshots, emits deduped incidents. |
| Hermes cron wrapper | `scripts/hermes_cron_all_games_watchdog.sh` | Versioned source for `~/.hermes/scripts/all_games_watchdog.sh`. |
| Hermes cron job | `All Games Watchdog (5min)` | Runs every 5 minutes with `no_agent=true`; empty stdout means healthy/deduped. |
| Bot supervisor module | `scripts/bot_supervisor.py` | Competition-aware process health + auto-restart for registered active PVP games. |
| Incident review | `Daily Incident Review` cron | LLM postmortem only; reads `data/incidents/*.json` and returns `[SILENT]` if no recent incident bundles exist. |

## Rules

### 1. Do not resurrect legacy watchdogs

Removed/superseded paths:

- `bot-watchdog.sh`
- `bot-supervisor.sh`
- `scripts/health_check.sh`
- `scripts/playground_monitor.py`
- `scripts/tournament_watchdog.py`
- `scripts/self_improvement_gate.py`

If you need monitoring changes, edit `scripts/all_games_watchdog.py` and redeploy the wrapper:

```bash
cd /workspace/poker-bot
cp scripts/hermes_cron_all_games_watchdog.sh ~/.hermes/scripts/all_games_watchdog.sh
chmod +x ~/.hermes/scripts/all_games_watchdog.sh
```

Then verify:

```bash
bash ~/.hermes/scripts/all_games_watchdog.sh
```

Expected healthy/deduped output is empty stdout and exit code `0`.

### 2. Runtime files are not source code

Runtime logs, state, pid files, incident bundles, hand histories, and generated reports are ignored by git. Do not `git add -f` them unless the user explicitly asks for a durable evidence fixture. If a pid file is still tracked, remove it from the index and keep the ignore rule broad enough for future competition-specific pid names.

Important runtime locations:

| Path | Purpose |
|---|---|
| `data/logs/` | Bot/supervisor logs |
| `data/incidents/` | Deduped incident bundles for LLM review |
| `data/game_tracking.jsonl` | 30-minute all-games performance snapshots |
| `data/all_games_watchdog_state.json` | Watchdog fingerprints/cadence state |
| `.arena-poker-state-*` | Competition-specific bot state cache |
| `hand_logs/*.jsonl` | Generated hand-history logs |

### 3. Competition identity is dynamic

Do not hardcode one playground/tournament ID in monitoring. Use Arena API discovery:

```text
list-active -> agent/me leaderboard / benchmark_status -> per-competition supervision
```

Canonical runtime state comes from each live bot process `--competition-id` and `--state-file`, not legacy `.arena-poker-state-playground-pvp`.

### 4. Auto-rebuy remains forbidden

Bust handling is still:

```text
analyze -> improve -> backtest -> human rebuy decision
```

The watchdog may alert and write incident bundles, but it must not auto-rebuy.

## Current cron map

| Job | Keep? | Notes |
|---|---|---|
| All Games Watchdog (5min) | Yes | Script-only infra monitor, no LLM. |
| Daily Incident Review | Yes | LLM postmortem only when incident bundles exist. |
| Strategy Optimizer (6h) | Yes | Strategy tuning, separate from infra monitoring. |
| Weekly Hand History Benchmark | Yes | Batch analytics. |
| dev.fun Arena Daily Monitor | Audit periodically | Macro opportunity monitor; remove if All Games Watchdog fully supersedes it. |

## Troubleshooting

| Symptom | First check |
|---|---|
| No bot for active registered game | `python3 scripts/bot_supervisor.py` |
| Watchdog alert spam | Check `data/all_games_watchdog_state.json` fingerprints and normalize incident text. |
| Missing incident review | Check `data/incidents/` and Daily Incident Review cron status. |
| Git status full of logs/state | `.gitignore` drift or someone force-added runtime files; untrack with `git rm --cached`. |
