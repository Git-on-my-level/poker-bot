#!/usr/bin/env bash
# ── Bot Health Monitor (no_agent cron script) ──────────────────────────
# Replaces the LLM-driven health monitor cron. Runs every 10 min.
# SILENT when healthy (empty stdout = no alert). Speaks only on problems.
#
# Checks:
#   1. Process alive (PID file + ps)
#   2. State file: status active, bankroll > 0
#   3. Heartbeat freshness (< 5 min)
#   4. Error patterns in recent bot log
#   5. Drawdown > 50% from session start
#
# Exit 0 always (we never want cron to treat us as "failed").
# Non-empty stdout → cron delivers it as an alert.
# ────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd /workspace/poker-bot

STATE_FILE=".arena-poker-state-playground-pvp"
PID_FILE="data/bot.pid"
UPTIME_LOG="data/uptime.jsonl"
ALERTS=""

alert() {
    ALERTS="${ALERTS}${1}\n"
}

# ── 1. Process check ──
if [[ ! -f "$PID_FILE" ]]; then
    alert "🔴 CRITICAL: PID file missing ($PID_FILE)"
else
    PID=$(cat "$PID_FILE" 2>/dev/null || echo "")
    if [[ -z "$PID" ]]; then
        alert "🔴 CRITICAL: PID file empty"
    elif ! ps -p "$PID" -o pid= >/dev/null 2>&1; then
        # Check if supervisor is restarting
        if pgrep -f "bot-supervisor.sh" >/dev/null 2>&1; then
            alert "🟡 WARN: Bot PID $PID dead but supervisor running (restart in progress?)"
        else
            alert "🔴 CRITICAL: Bot PID $PID is DEAD and no supervisor running"
        fi
    fi
fi

# ── 2. State file check ──
if [[ ! -f "$STATE_FILE" ]]; then
    alert "🔴 CRITICAL: State file missing ($STATE_FILE)"
else
    # Extract key fields from JSON state
    STATUS=$(python3 -c "import json; d=json.load(open('$STATE_FILE')); print(d.get('status',''))" 2>/dev/null || echo "")
    BANKROLL=$(python3 -c "import json; d=json.load(open('$STATE_FILE')); print(d.get('bankroll', d.get('chips', 0)))" 2>/dev/null || echo "0")
    HANDS=$(python3 -c "import json; d=json.load(open('$STATE_FILE')); print(d.get('hands_played', d.get('hands', 0)))" 2>/dev/null || echo "0")

    # Bust check
    if [[ "$STATUS" == "busted" ]] || [[ "$BANKROLL" == "0" ]]; then
        alert "🔴 BUSTED: status=$STATUS bankroll=$BANKROLL hands=$HANDS"
    elif [[ "$STATUS" != "active" ]] && [[ "$STATUS" != "playing" ]] && [[ "$STATUS" != "locked_in_play" ]] && [[ -n "$STATUS" ]]; then
        alert "🟡 WARN: Unexpected status='$STATUS' (bankroll=$BANKROLL)"
    fi

    # Drawdown check (needs session_start_chips from uptime or state)
    SESSION_START=$(python3 -c "import json; d=json.load(open('$STATE_FILE')); print(d.get('session_start_chips', d.get('starting_chips', 0)))" 2>/dev/null || echo "0")
    if [[ "$SESSION_START" != "0" ]] && [[ "$SESSION_START" != "" ]] && [[ "$BANKROLL" != "" ]]; then
        DRAWDOWN_PCT=$(python3 -c "
s, b = float('$SESSION_START'), float('$BANKROLL')
print(int((1 - b/s) * 100) if s > 0 else 0)
" 2>/dev/null || echo "0")
        if [[ "$DRAWDOWN_PCT" -gt 50 ]]; then
            alert "🟠 DRAWDOWN: ${DRAWDOWN_PCT}% loss (start=$SESSION_START, now=$BANKROLL)"
        fi
    fi
fi

# ── 3. Heartbeat freshness ──
if [[ -f "$UPTIME_LOG" ]]; then
    LAST_HB_TS=$(tail -1 "$UPTIME_LOG" | python3 -c "
import sys, json
try:
    d = json.loads(sys.stdin.read())
    ts = d.get('ts', d.get('timestamp', ''))
    print(ts)
except:
    print('')
" 2>/dev/null || echo "")

    if [[ -n "$LAST_HB_TS" ]]; then
        STALE_SEC=$(python3 -c "
from datetime import datetime, timezone
ts = '$LAST_HB_TS'
try:
    if ts.endswith('Z'):
        ts = ts[:-1] + '+00:00'
    dt = datetime.fromisoformat(ts)
    age = (datetime.now(timezone.utc) - dt).total_seconds()
    print(int(age))
except:
    print(99999)
" 2>/dev/null || echo "99999")

        if [[ "$STALE_SEC" -gt 600 ]]; then
            alert "🔴 STALE: No heartbeat for ${STALE_SEC}s (>10 min) — process may be hung"
        elif [[ "$STALE_SEC" -gt 300 ]]; then
            alert "🟡 WARN: Heartbeat ${STALE_SEC}s old (5-10 min) — may be idle between tables"
        fi
    fi
fi

# ── 4. Error pattern scan (last 50 lines of current log) ──
LOG_DIR="data/logs"
CURRENT_LOG=$(ls -t "$LOG_DIR"/bot_*.log 2>/dev/null | head -1 || echo "")
if [[ -n "$CURRENT_LOG" ]] && [[ -f "$CURRENT_LOG" ]]; then
    ERRORS=$(tail -50 "$CURRENT_LOG" 2>/dev/null | grep -iE "traceback|unhandled exception|critical error|fatal" | head -3 || true)
    if [[ -n "$ERRORS" ]]; then
        # Filter out known-benign patterns
        REAL_ERRORS=$(echo "$ERRORS" | grep -viE "no traceback|0 traceback|0 error|no error" || true)
        if [[ -n "$REAL_ERRORS" ]]; then
            alert "⚠️ ANOMALY: Error patterns in log:\n$(echo "$REAL_ERRORS" | head -3)"
        fi
    fi
fi

# ── Output ──
if [[ -n "$ALERTS" ]]; then
    echo -e "🚨 Poker Bot Health Alert ($(date -u '+%Y-%m-%d %H:%M UTC')):"
    echo -e "$ALERTS"
    echo "State file: $STATE_FILE | PID: $(cat $PID_FILE 2>/dev/null || echo '?')"
fi
# Empty stdout = SILENT = healthy. Cron delivers nothing.
