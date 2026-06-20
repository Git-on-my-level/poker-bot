#!/bin/bash
set -e
cd /workspace/poker-bot
mkdir -p .logs
source .venv/bin/activate
echo "Launching PVP bot with all fixes..."
nohup python3 -u -m src.main \
  --competition playground \
  --mode heuristic \
  --verbose \
  --credentials .arena-credentials \
  --state-file .arena-poker-state-playground-pvp \
  --strategy-profile strategy_profile_pvp.yaml \
  > .logs/pvp_bot_fixed.log 2>&1 &
BOT_PID=$!
echo "Bot PID: $BOT_PID"
echo $BOT_PID > .pvp_bot.pid
echo $BOT_PID > .last_pvp_pid  # Monitor cron reads this for PID change detection
echo "Started at $(date -Iseconds)" >> .last_pvp_pid.history
sleep 3
if ps -p $BOT_PID > /dev/null 2>&1; then
    echo "✅ Bot running (PID $BOT_PID)"
else
    echo "❌ Bot failed to start"
    tail -30 .logs/pvp_bot_fixed.log
    exit 1
fi
