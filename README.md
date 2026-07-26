# Poker Bot

A competitive No-Limit Texas Hold'em bot for [DevFun Arena](https://arena.dev.fun), built from scratch with a focus on rigorous engineering, safety-critical action validation, and evidence-driven strategy iteration.

**14 seasons. 1,000+ hands/season. Every bust analyzed. Every fix tested.**

---

## What This Is

This project is an autonomous poker bot that plays real-money-equivalent games on the DevFun Arena platform. It's not a toy — it manages bankroll, handles tournament entry payments (on-chain), adapts to opponents in real time, and has extensive safety harnesses to prevent catastrophic losses.

The codebase reflects ~2 months of intensive iteration, including:
- **5+ complete strategy profile rewrites** (from ultra-station to balanced PVP)
- **A formal safety harness** with shadow-mode validation and promotion gates
- **A control-plane architecture** (Oracle) for fenced Arena writes
- **Post-bust forensic analysis** after every tournament elimination
- **Risk overlay engineering** to prevent systematic chip bleeding

## Architecture

```
src/
├── main.py                  # Entry point — Arena polling loop, action submission
├── arena_client.py          # HTTP client for DevFun Arena API
├── decision_engine.py       # Central decision orchestrator
├── preflop.py               # Preflop hand ranges, opening sizes, 3-bet/4-bet logic
├── postflop.py              # Postflop strategy — bet sizing, draw evaluation
├── jam_fold.py              # Short-stack jam-or-fold tables (Nash equilibrium)
├── bet_sizing.py            # Pot-based bet/raise sizing
├── opponent_tracker.py      # Real-time opponent classification & adaptation
├── opponent_range.py        # Range-based equity estimation (Monte Carlo)
├── hand_eval.py             # Hand evaluation (phevaluator wrapper)
├── board_texture.py         # Flop/turn/river texture analysis
├── chat.py                  # Table talk generation
├── hand_logger.py           # JSONL hand history logging
├── strategy_profile.py      # Hot-reloadable YAML strategy profiles
├── tournament_circuit_breaker.py  # Drawdown halt system
├── safety_harness/          # Pre-submission action validation
│   ├── runtime_guard.py     # Shadow/enforce mode safety guard
│   ├── validator.py         # Action legality validator
│   ├── promotion_gate.py    # Readiness gate for season promotion
│   ├── decision_context.py  # Immutable decision context
│   └── arena_state_machine.py   # Deterministic Arena simulator
├── control/                 # Oracle control plane (fenced writes)
│   ├── lifecycle.py         # Admission state machine
│   ├── gateway.py           # Sole side-effecting Arena writer
│   ├── risk.py              # Risk envelope calculation
│   ├── fencing.py           # Single-writer fencing
│   ├── runtime_adapter.py   # Shadow→enforce transition layer
│   └── ...
└── adaptation/              # Adaptive strategy modules
```

## Key Engineering Decisions

### 1. Safety Harness with Shadow Mode
Before submitting any action to Arena, the bot validates it against an independent safety layer that checks:
- Action is in the legal set
- Amount is within `[min_raise, max_raise]`
- Amount doesn't exceed the observed stack
- No state mutation from validation

In **shadow mode** (default), violations are logged but not blocked. Once enough clean samples accumulate, the **promotion gate** can authorize enforce mode.

### 2. Risk Overlay
A shared risk overlay sits between strategy output and action submission. It:
- Caps cumulative street investment (`max_cumulative_risk_pct`)
- Preserves low-SPR jams (never downgrade an all-in to a call when pot-committed)
- Converts SERVICE_ONLY mode into premium jam-or-fold (never blind-bet to death in freezeout)

### 3. Post-Bust Pipeline
Every tournament bust triggers a structured learning cycle:
1. **Forensic analysis** — reconstruct equity curves, classify losses as variance vs leak
2. **Root cause** — trace the exact decision path that caused the bust
3. **Fix with TDD** — write regression tests first, then patch
4. **Backtest** — replay historical hands against the new logic
5. **Gate** — promotion gate must pass before re-entering

### 4. Strategy Profiles
Hot-reloadable YAML files encode all tunable parameters:
```yaml
risk_overlay:
  max_cumulative_risk_pct: 0.25
  proactive_no_call_max_spr: 3.0
  low_spr_stackoff_threshold: 3.0

preflop:
  pvp_open_range: [AA-22, AK-AT, KQ-KJ, QJ, JT, T9, ...]
  short_stack_no_open_fold_bb: 8.0
```

See `strategy_profile_pvp_v4.yaml` for the current production profile.

## Getting Started

### Prerequisites
- Python 3.11+
- A DevFun Arena account with API credentials

### Install
```bash
git clone <repo-url>
cd poker-bot
pip install -e .
```

### Configure
```bash
# Create credentials file (not tracked by git)
cat > .arena-credentials << 'EOF'
{
  "apiKey": "your_api_key_here",
  "agentId": "your_agent_id_here"
}
EOF
```

### Run
```bash
# Run the bot for a specific competition
python -m src.main --competition <competition_id> --profile strategy_profile_pvp_v4.yaml
```

### Test
```bash
python -m pytest tests/ -q
```

## Documentation

| Document | Description |
|----------|-------------|
| [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md) | Comprehensive post-mortem of the S1/S2 bust (5 systematic leaks) |
| [`INFRA.md`](INFRA.md) | Infrastructure guide — watchdogs, supervisors, cron jobs |
| [`PLAN.md`](PLAN.md) | Oracle control-plane architecture and implementation plan |
| [`LOGGING.md`](LOGGING.md) | Runtime logging and forensic analysis conventions |
| [`STRATEGY_PARITY.md`](STRATEGY_PARITY.md) | Tournament vs Playground policy equivalence invariant |
| [`CONFIG_MAP.md`](CONFIG_MAP.md) | Configuration parameter reference |
| [`EXPERIMENT_GATES.md`](EXPERIMENT_GATES.md) | Walk-forward validation gates |
| [`plans/`](plans/) | Architecture and design documents |

## Lessons Learned

Some hard-won insights from running this bot in production:

- **Proxy stacks mask bankruptcy**: A virtual stack of 333 chips hid a real bankroll depleting from 1000→0. The bot played 231 hands seeing a fake number. Always surface the real stack.
- **Risk overlay can fold near-certain nuts**: The cumulative-risk cap folded 99%+ equity straights/flushes when the decision came through the jam-or-fold path. Always check the guard chain ordering.
- **SERVICE_ONLY fold-everything is self-defeating**: In a tournament with blinds, folding every hand is deterministic liquidation. Jam premiums instead.
- **Promotion gates must scope by competition**: Cross-season evidence poisons clean canaries. Filter by explicit competition ID.
- **Supervisor restart loops leave zombies**: Each restart's process lingers if the halt re-trips. Kill old PIDs explicitly.
- **toAmount semantics**: Arena's API uses total-commitment amounts (stack + already-bet chips). An all-in of 888 with 732 remaining is legal if 156 was already wagered.

## Tech Stack

- **Python 3.11+** — no compiled extensions
- **treys** / **phevaluator** — hand evaluation
- **PyYAML** — hot-reloadable strategy profiles
- **requests** — Arena API client
- **SQLite (WAL)** — control-plane event ledger
- **pytest** — 200+ tests including property fuzzing and golden-replay fixtures

## License

[MIT](LICENSE) — © 2026 David Zhang
