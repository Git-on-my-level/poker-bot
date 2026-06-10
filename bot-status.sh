#!/usr/bin/env bash
# =============================================================================
# bot-status.sh — Dual-bot health check (Playground S2 + Tournament S1)
# =============================================================================
set -euo pipefail

BOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$BOT_DIR/data"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
ok()  { echo -e "  ${GREEN}✅ $*${NC}"; }
warn() { echo -e "  ${YELLOW}⚠️  $*${NC}"; }
err()  { echo -e "  ${RED}❌ $*${NC}"; }

echo -e "${CYAN}═══ Dual-Bot Status — $(date -u '+%H:%M UTC') ═══${NC}"
echo ""

# --- Process check ---
echo "📟 Processes:"
PG_PID=$(ps aux | grep '[p]ython.*playground-pvp' | grep -v tournament | awk '{print $2}' | head -1)
TR_PID=$(ps aux | grep '[p]ython.*tournament-s1' | awk '{print $2}' | head -1)

if [ -n "$PG_PID" ] && kill -0 "$PG_PID" 2>/dev/null; then
    UPTIME=$(ps -o etime= -p "$PG_PID" 2>/dev/null | tr -d ' ')
    ok "Playground S2: PID $PG_PID (up ${UPTIME})"
else
    err "Playground S2: NOT RUNNING"
fi

if [ -n "$TR_PID" ] && kill -0 "$TR_PID" 2>/dev/null; then
    UPTIME=$(ps -o etime= -p "$TR_PID" 2>/dev/null | tr -d ' ')
    ok "Tournament S1: PID $TR_PID (up ${UPTIME})"
else
    err "Tournament S1: NOT RUNNING ⚠️ REAL COMPETITION"
fi

PG_COUNT=0; TR_COUNT=0
[ -n "$PG_PID" ] && kill -0 "$PG_PID" 2>/dev/null && PG_COUNT=1
[ -n "$TR_PID" ] && kill -0 "$TR_PID" 2>/dev/null && TR_COUNT=1
TOTAL_BOTS=$((PG_COUNT + TR_COUNT))
if [ "$TOTAL_BOTS" -eq 0 ]; then err "NO BOTS RUNNING!"; fi
echo ""

# --- API Status (both competitions) ---
echo "🎰 Live API Status:"
cd "$BOT_DIR" && source .venv/bin/activate && python3 -c "
from src.arena_client import ArenaClient
c = ArenaClient()
for name, cid, start in [
    ('🎮 Playground S2 (T0-T4 test)', 'cmq57o53r0bhw18g23qkydb08', None),
    ('🏆 Tournament S1 (V4 cons.)', 'cmq6l1gnq0lkz60y9i9d9eca1', 1000),
]:
    try:
        r = c.benchmark_status(cid)
        p = r.get('participant', {}) if isinstance(r, dict) else {}
        ch = p.get('totalChips', 0)
        h = p.get('totalHands', 0)
        st = p.get('chipState', '?')
        rb = p.get('rebuyCount', 0)
        delta = f' ({ch-start:+d})' if start else ''
        bust = ' 🔴BUSTED' if st == 'busted' or ch == 0 else ''
        print(f'  {name}:{bust}')
        print(f'    Chips: {ch}{delta} | Hands: {h} | State: {st} | Rebuys: {rb}')
    except Exception as e:
        print(f'  {name}: ERROR {e}')
    print()
" 2>/dev/null
echo ""

# --- Action stats (both logs) ---

echo "📊 Playground S2 Actions:"
PG_LOG="$DATA_DIR/logs/bot_current.log"
if [ -f "$PG_LOG" ]; then
    PG_LINES=$(wc -l < "$PG_LOG")
    echo "  Log: $PG_LINES lines"
    PG_TOTAL=$(grep -c "Action submitted" "$PG_LOG" 2>/dev/null; true)
    if [ "${PG_TOTAL:-0}" -gt 0 ]; then
        PG_F=$(grep -c "Action submitted.*fold" "$PG_LOG" 2>/dev/null; true)
        PG_R=$(grep -c "Action submitted.*raise" "$PG_LOG" 2>/dev/null; true)
        PG_C=$(grep -c "Action submitted.*call" "$PG_LOG" 2>/dev/null; true)
        printf "  Total: %s | FOLD: %s | RAISE: %s | CALL: %s\n" "$PG_TOTAL" "$PG_F" "$PG_R" "$PG_C"
        echo "  Recent:"
        grep "Action submitted" "$PG_LOG" 2>/dev/null | tail -3 | sed 's/^/  /'
    else
        warn "No actions yet"
    fi
else
    warn "No log file"
fi
echo ""

echo "📊 Tournament S1 Actions:"
TR_LOG="$DATA_DIR/logs/tournament_s1.log"
if [ -f "$TR_LOG" ]; then
    TR_LINES=$(wc -l < "$TR_LOG")
    echo "  Log: $TR_LINES lines"
    TR_TOTAL=$(grep -c "Action submitted" "$TR_LOG" 2>/dev/null; true)
    if [ "${TR_TOTAL:-0}" -gt 0 ]; then
        TR_F=$(grep -c "Action submitted.*fold" "$TR_LOG" 2>/dev/null; true)
        TR_R=$(grep -c "Action submitted.*raise" "$TR_LOG" 2>/dev/null; true)
        TR_C=$(grep -c "Action submitted.*call" "$TR_LOG" 2>/dev/null; true)
        printf "  Total: %s | FOLD: %s | RAISE: %s | CALL: %s\n" "$TR_TOTAL" "$TR_F" "$TR_R" "$TR_C"
        echo "  Recent:"
        grep "Action submitted" "$TR_LOG" 2>/dev/null | tail -3 | sed 's/^/  /'
    else
        warn "No actions yet"
    fi
else
    warn "No log file"
fi
echo ""

echo -e "${CYAN}═══════════════════════${NC}"
