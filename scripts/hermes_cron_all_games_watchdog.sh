#!/usr/bin/env bash
# Versioned source for ~/.hermes/scripts/all_games_watchdog.sh.
# Hermes cron only executes scripts located under ~/.hermes/scripts, so deploy
# this wrapper there after changes:
#   cp scripts/hermes_cron_all_games_watchdog.sh ~/.hermes/scripts/all_games_watchdog.sh
set -euo pipefail
cd /workspace/poker-bot
exec /workspace/poker-bot/.venv/bin/python3 /workspace/poker-bot/scripts/all_games_watchdog.py
