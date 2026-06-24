#!/usr/bin/env bash
# Versioned source for ~/.hermes/scripts/self_improvement_gate.sh.
# Hermes cron only executes scripts located under ~/.hermes/scripts, so deploy
# this wrapper there after changes:
#   cp scripts/hermes_cron_self_improvement_gate.sh ~/.hermes/scripts/self_improvement_gate.sh
set -euo pipefail
cd /workspace/poker-bot
exec /workspace/poker-bot/.venv/bin/python3 /workspace/poker-bot/scripts/self_improvement_gate.py
