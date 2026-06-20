#!/usr/bin/env bash
# bot-supervisor.sh — Lightweight bot supervisor (auto-restart on crash)
# Usage: ./bot-supervisor.sh
set -euo pipefail

BOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BOT_DIR"
source .venv/bin/activate

LOG_DIR="$BOT_DIR/data/logs"
PID_FILE="$BOT_DIR/data/bot.pid"
mkdir -p "$LOG_DIR"

MAX_RESTARTS=100
RESTART_COUNT=0
RESTART_DELAY=10

echo "[supervisor] Starting at $(date -u)"

while [ $RESTART_COUNT -lt $MAX_RESTARTS ]; do
    RESTART_COUNT=$((RESTART_COUNT + 1))
    TIMESTAMP=$(date -u +%Y%m%d_%H%M%S)
    LOG_FILE="$LOG_DIR/bot_${TIMESTAMP}.log"

    echo "[supervisor] Launch #$RESTART_COUNT at $(date -u '+%H:%M:%S UTC') → $LOG_FILE"

    # Clear pycache to avoid stale bytecode issues
    find "$BOT_DIR/src" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

    # Launch bot
    python -u -m src.main \
        --competition playground \
        --mode heuristic \
        --strategy-profile strategy_profile_pvp_v4.yaml \
        --credentials .arena-credentials \
        --state-file .arena-poker-state-playground-pvp \
        >> "$LOG_FILE" 2>&1 &
    
    BOT_PID=$!
    echo $BOT_PID > "$PID_FILE"
    echo "[supervisor] Bot PID=$BOT_PID"

    # Wait for bot to exit
    wait $BOT_PID 2>/dev/null || true
    EXIT_CODE=$?

    # Check last line for bust/season-over
    LAST_LINE=$(tail -1 "$LOG_FILE" 2>/dev/null || echo "")
    
    if echo "$LAST_LINE" | grep -qi "season.over\|busted\|Mandatory review"; then
        echo "[supervisor] 🔴 Bot BUSTED. Stopping supervisor."
        break
    fi

    echo "[supervisor] Bot exited (code=$EXIT_CODE). Restarting in ${RESTART_DELAY}s..."
    sleep $RESTART_DELAY
    
    # Wipe state for clean restart
    echo '{}' > .arena-poker-state-playground-pvp
done

echo "[supervisor] Exiting after $RESTART_COUNT launches."
