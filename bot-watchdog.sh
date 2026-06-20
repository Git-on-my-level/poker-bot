#!/usr/bin/env bash
# =============================================================================
# bot-watchdog.sh — Health monitor for poker bot
# =============================================================================
# Designed to run as a Hermes cronjob (every 30 min) or manually.
#
# CHECKS:
#   1. Is bot process alive? (via PID file + kill -0)
#   2. Are there zombie duplicates? (>1 python bot process)
#   3. Has bot logged an action recently? (stuck detection)
#   4. Is chip count reasonable? (not zeroed out)
#
# ACTIONS (auto-fix):
#   - Zombies detected → kill extras, alert
#   - Bot dead → attempt restart via deploy.sh
#   - Stuck (no actions >30min) → log warning, don't restart (may be queued)
#
# USAGE:
#   ./bot-watchdog.sh          # Run once, output report
#   ./bot-watchdog.sh --fix     # Auto-fix issues found
#
# =============================================================================

set -euo pipefail

BOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$BOT_DIR/data"
PID_FILE="$DATA_DIR/bot.pid"
COMPETITION_ID="cmq57o53r0bhw18g23qkydb08"
LOG_DIR="$DATA_DIR/logs"

AUTO_FIX="${1:-}"
STUCK_THRESHOLD=1800  # 30 minutes without action = "stuck"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
log() { echo -e "${CYAN}[watchdog]${NC} $*"; }
ok() { echo -e "  ${GREEN}✅ $*${NC}"; }
warn() { echo -e "  ${YELLOW}⚠️  $*${NC}"; }
err() { echo -e "  ${RED}❌ $*${NC}"; }

ISSUES=0
ACTIONS_TAKEN=""

# --- Helper: record an issue ---
issue() {
    ISSUES=$((ISSUES + 1))
    err "$*"
}

fix() {
    ACTIONS_TAKEN="$ACTIONS_TAKEN\n  • $*"
    log "AUTO-FIX: $*"
}

echo -e "${CYAN}═══ Poker Bot Watchdog — $(date -u '+%Y-%m-%d %H:%M UTC') ═══${NC}"
echo ""

# ===========================================================================
# CHECK 1: Process alive via PID file
# ===========================================================================
echo "📟 Check 1: Process liveness..."

if [ ! -f "$PID_FILE" ]; then
    issue "No PID file at $PID_FILE — bot not started via deploy.sh"
else
    SAVED_PID=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -z "$SAVED_PID" ]; then
        issue "PID file is empty"
    elif kill -0 "$SAVED_PID" 2>/dev/null; then
        UPTIME=$(ps -o etime= -p "$SAVED_PID" 2>/dev/null | tr -d ' ')
        ok "Bot alive: PID $SAVED_PID (up ${UPTIME})"
    else
        issue "PID file says $SAVED_PID but process is DEAD"
        if [ "$AUTO_FIX" = "--fix" ]; then
            rm -f "$PID_FILE"
            fix "Removed stale PID file, will restart"
        fi
    fi
fi
echo ""

# ===========================================================================
# CHECK 2: Zombie detection
# ===========================================================================
echo "👻 Check 2: Zombie / duplicate detection..."

ALL_BOT_PIDS=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | awk '{print $2}' 2>/dev/null || true)
ALL_BOT_PIDS=$(echo "$ALL_BOT_PIDS" | tr -s ' \n' ' ' | sed 's/^ *//;s/ *$//' || true)

if [ -z "$ALL_BOT_PIDS" ]; then
    BOT_COUNT=0
else
    BOT_COUNT=$(echo "$ALL_BOT_PIDS" | wc -w)
fi

case "$BOT_COUNT" in
    0)
        issue "No bot processes running at all"
        if [ "$AUTO_FIX" = "--fix" ]; then
            fix "Restarting bot via deploy.sh..."
            cd "$BOT_DIR" && ./deploy.sh "watchdog auto-restart (dead)" >> "$DATA_DIR/watchdog.log" 2>&1 &
        fi
        ;;
    1)
        # Check if it matches PID file
        if [ -f "$PID_FILE" ]; then
            FILE_PID=$(cat "$PID_FILE" 2>/dev/null || true)
            if [ "$FILE_PID" != "$ALL_BOT_PIDS" ]; then
                warn "Running PID ($ALL_BOT_PIDS) ≠ PID file ($FILE_PID) — updating"
                echo "$ALL_BOT_PIDS" > "$PID_FILE"
            fi
        fi
        ok "Single bot process: $ALL_BOT_PIDS ✅"
        ;;
    *)
        issue "ZOMBIES: $BOT_COUNT bot processes running!"
        echo "$ALL_BOT_PIDS" | tr ' ' '\n' | while read p; do warn "  PID $p"; done
        if [ "$AUTO_FIX" = "--fix" ]; then
            # Keep first, kill rest
            FIRST=$(echo "$ALL_BOT_PIDS" | awk '{print $1}')
            REST=$(echo "$ALL_BOT_PIDS" | awk '{$1=""; print}' | tr -s ' ')
            echo "$FIRST" > "$PID_FILE"
            fix "Killed $(echo $REST | wc -w) zombies, kept PID $FIRST"
            echo "$REST" | tr ' ' '\n' | while read p; do kill -9 "$p" 2>/dev/null || true; done
        fi
        ;;
esac
echo ""

# ===========================================================================
# CHECK 3: Stuck detection (no recent actions)
# ===========================================================================
echo "⏱️  Check 3: Stuck detection..."

CURRENT_LOG="$LOG_DIR/bot_current.log"
if [ -L "$CURRENT_LOG" ] && [ -f "$CURRENT_LOG" ]; then
    LAST_ACTION=$(grep "Action submitted" "$CURRENT_LOG" 2>/dev/null | tail -1 | cut -d'[' -f1 | tr -d ' ')

    if [ -n "$LAST_ACTION" ]; then
        # Parse timestamp (format: HH:MM:SS or YYYY-MM-DD...)
        NOW_EPOCH=$(date +%s)
        # Try to parse as today's date + time
        LAST_EPOCH=$(date -d "$LAST_ACTION" +%s 2>/dev/null || echo "0")
        if [ "$LAST_EPOCH" = "0" ]; then
            # Try with today's date prepended
            TODAY=$(date -u '+%Y-%m-%d')
            LAST_EPOCH=$(date -d "${TODAY} ${LAST_ACTION}" +%s 2>/dev/null || echo "0")
        fi

        if [ "$LAST_EPOCH" -gt 0 ] 2>/dev/null; then
            SECONDS_SINCE=$((NOW_EPOCH - LAST_EPOCH))
            if [ "$SECONDS_SINCE" -gt "$STUCK_THRESHOLD" ]; then
                MINUTES=$((SECONDS_SINCE / 60))
                issue "No action for ${MINUTES}+ min (last: $LAST_ACTION)"
                warn "Bot may be stuck in queue or disconnected"
                # Don't auto-restart — being in queue is normal
            elif [ "$SECONDS_SINCE" -gt 600 ]; then
                warn "No action for $((SECONDS_SINCE / 60)) min (may be in queue)"
            else
                ok "Last action ${SECONDS_SINCE}s ago ($LAST_ACTION)"
            fi
        else
            warn "Couldn't parse last action time: $LAST_ACTION"
        fi
    else
        warn "No actions in log yet (fresh deploy?)"
    fi
else
    warn "No current log symlink — can't check stuck status"
fi
echo ""

# ===========================================================================
# CHECK 4: Chip sanity
# ===========================================================================
echo "💰 Check 4: Chip sanity..."

CHIPS=$(cd "$BOT_DIR" && source .venv/bin/activate && python3 -c "
from src.arena_client import ArenaClient
try:
    c = ArenaClient()
    r = c.benchmark_status('$COMPETITION_ID')
    print(r.get('participant', {}).get('totalChips', 0))
except Exception as e:
    print(f'error:{e}')
" 2>/dev/null || echo "error")

case "$CHIPS" in
    error*) warn "API unreachable: ${CHIPS#error:}" ;;
    0) issue "Chips = 0! Busted or API error" ;;
    *) ok "Chips: $CHIPS" ;;
esac
echo ""

# ===========================================================================
# SUMMARY
# ===========================================================================
echo -e "${CYAN}═══════════════════════${NC}"

if [ "$ISSUES" -eq 0 ]; then
    echo -e "${GREEN}✅ All checks pass${NC}"
    exit 0
else
    echo -e "${RED}❌ $ISSUES issue(s) found${NC}"
    if [ -n "$ACTIONS_TAKEN" ]; then
        echo ""
        echo -e "${YELLOW}Auto-fixes applied:${NC}"
        echo -e "$ACTIONS_TAKEN"
    elif [ "$AUTO_FIX" != "--fix" ]; then
        echo ""
        echo "Run with --fix to auto-resolve:"
        echo "  ./bot-watchdog.sh --fix"
    fi
    exit 1
fi
