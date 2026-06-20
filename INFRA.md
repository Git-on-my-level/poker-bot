# Poker Bot Infrastructure Guide

> **For future agents** — read this first before touching anything.

## Directory Layout

```
/workspace/poker-bot/
├── src/                          # Source code (NEVER edit without deploy.sh)
│   ├── main.py                   # Entry point
│   ├── decision_engine.py        # Core logic
│   ├── preflop.py                # Preflop strategy (V18 ranges)
│   ├── postflop.py               # Postflop strategy (V18 aggression)
│   └── arena_client.py           # API client
│
├── data/                         # RUNTIME DATA (the only dir that changes)
│   ├── bot.pid                   # PID of running bot (written by deploy.sh)
│   ├── deploy.lock               # flock lock (prevents concurrent deploys)
│   ├── deploy-audit.log          # Every deploy logged here (append-only)
│   ├── watchdog.log              # Watchdog output
│   │
│   ├── logs/                     # ACTIVE logs (current session only!)
│   │   ├── bot_current.log       # Symlink → latest log file
│   │   └── bot_YYYYMMDD_HHMMSS.log  # Per-deploy log files
│   │
│   └── archive/                  # OLD data (safe to ignore, don't delete)
│       ├── logs/                 # Previous session logs (11+ files)
│       ├── states/               # Old state files (20+ files)
│       └── creds/                # Extra credential copies (12 files)
│
├── .arena-credentials            # LIVE credentials (ONLY copy that matters)
├── .arena-poker-state-playground-pvp  # LIVE state file (ONLY copy)
│
├── strategy_profile.yaml         # Original/default profile (don't use)
├── strategy_profile_pvp.yaml     # V2 tight profile (BACKUP — don't use)
├── strategy_profile_pvp_v3.yaml  # ✅ ACTIVE profile (V3 aggressive = V18 code)
│
├── deploy.sh                     # ✅ USE THIS to start/restart bot
├── bot-status.sh                 # Quick health check
├── bot-watchdog.sh               # Health monitor + auto-fix
│
└── INFRA.md                      # THIS FILE
```

## Rules for Future Agents

### 1. NEVER Start Bot Manually

```bash
# ❌ WRONG — creates zombies, no PID file, no audit trail
nohup python -m src.main --competition playground ... &

# ❌ WRONG — background terminal process, no cleanup
terminal(background=true, command="python -m src.main ...")

# ✅ CORRECT — single process, PID file, syntax check, hand-wait
./deploy.sh "reason for this deployment"
```

### 2. ALWAYS Use deploy.sh

```bash
# Before any code change:
cd /workspace/poker-bot

# Edit your files...
# Then:
./deploy.sh "V19: added river overbet fold"

# deploy.sh will:
#   1. Kill old bot gracefully (wait if in-hand)
#   2. Syntax-check all .py files
#   3. Start single clean instance
#   4. Write PID file at data/bot.pid
#   5. Log to data/deploy-audit.log
```

### 3. Check Status Before Panicking

```bash
./bot-status.sh
```

This reads `data/bot.pid` and `data/logs/bot_current.log` — it knows where everything is.

### 4. Run Watchdog Periodically

The watchdog is a Hermes cronjob (`bot-health-cron`). It runs every 30 min and:

- Detects zombie processes → kills extras
- Detects dead bot → auto-restarts via deploy.sh
- Detects stuck bot (>30 min no action) → warns but doesn't kill (may be queued)

Manual run: `./bot-watchdog.sh` or `./bot-watchdog.sh --fix`

### 5. One Bot, One Process, One Credential Set

| Resource | Count | Location |
|----------|-------|----------|
| Bot processes | **1** | PID in `data/bot.pid` |
| Credentials | **1** | `.arena-credentials` |
| State file | **1** | `.arena-poker-state-playground-pvp` |
| Strategy profile | **1 active** | `strategy_profile_pvp_v3.yaml` |
| Log symlink | **1** | `data/logs/bot_current.log` |

If you see more than 1 of anything → something is wrong.

### 6. Code Versions

| Component | Version | Key Changes |
|-----------|---------|-------------|
| preflop.py | V18 | UTG ~20%, MP ~25%, SB ~28% (widened from V3) |
| postflop.py | V18 | MEDIUM raise on all streets, AIR c-bet bluffs in PVP, OOP donk-bet |
| strategy_profile_pvp_v3.yaml | V3 | bluff 28%, c-bet 85% dry, name: vv3-pvp-aggressive |

### 7. What Happened Here (History)

- **June 6**: Started S2 Playground PVP with V2 tight profile → folded 100%
- **June 8**: Deployed V16 (AF fix) + V3 (aggressive profile) → fold rate dropped to 44-64%
- **June 9**: Monster all-in hand (+923 chips) brought us to 1,850
- **June 9 early AM**: Deployed V18 (preflop widen + postflop AF boost) → chips hit 2,823
- **June 9 mid-morning**: 3 zombie processes accumulated from manual/nohup starts → chaos
- **June 9 now**: Cleaned up, built infra (deploy.sh v2 + watchdog + docs) → THIS IS THE FRESH START

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Multiple bot processes | Manual/nohup starts | `./deploy.sh "cleanup"` kills all, starts 1 |
| Bot stuck, no actions | Queue depth or disconnect | Check `./bot-status.sh`, wait or restart |
| Fold rate >60% | Profile too tight or code regression | Check postflop.py thresholds |
| AF <1.0 | MEDIUM hands calling instead of raising | Check V18 raise paths in postflop.py |
| Chips dropping fast | Bad strategy or bad luck | Check action log for patterns |
| `data/bot.pid` stale | Bot crashed without cleanup | `rm data/bot.pid && ./deploy.sh "restart"` |
| Deploy fails "lock held" | Another deploy running | `rm data/deploy.lock` then retry |
