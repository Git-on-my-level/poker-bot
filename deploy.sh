#!/usr/bin/env bash
# =============================================================================
# deploy.sh — Safe poker bot deployment + supervisor (v3.0)
# =============================================================================
#
# USAGE:
#   ./deploy.sh "reason for deployment"
#
# WHAT IT DOES:
#   1. Acquires exclusive lock (flock) — prevents concurrent deploys
#   2. Finds and kills ALL existing bot processes
#   3. Waits if bot is in a hand (chipState=locked_in_play)
#   4. Validates Python syntax before starting
#   5. Wipes stale state → syncs fresh from API
#   6. Starts single bot instance in SUPERVISOR LOOP (auto-restart on crash)
#   7. Writes PID file for watchdog/monitoring
#   8. Verifies single clean process
#   9. Appends to deploy audit log
#   10. Rotates old logs (keeps latest 5, archives rest)
#
# SUPERVISOR MODE:
#   After initial deploy, this script does NOT exit. It runs as a supervisor:
#     - If bot exits (crash, error, etc.) → logs exit code → waits 10s → restarts
#     - On each restart: re-syncs state from API, new timestamped log
#     - Runs forever until explicitly killed (SIGTERM/SIGKILL)
#   To stop: kill the supervisor PID (in data/bot.pid) or run: pkill -f "deploy.sh.*supervisor"
#
# SAFETY GUARDS:
#   - flock prevents two deploys running simultaneously
#   - PID file allows external tools to find the bot
#   - Syntax check prevents broken code from going live
#   - Hand-wait prevents killing mid-hand (loses chips)
#   - Single-process verification catches zombies
#   - State wipe on every boot prevents stale-cache drift
#   - Auto-restart means crashes never cause permanent downtime
#
# =============================================================================

set -euo pipefail

# --- Configuration ---
BOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$BOT_DIR/data"
LOG_DIR="$DATA_DIR/logs"
ARCHIVE_DIR="$DATA_DIR/archive"
PID_FILE="$DATA_DIR/bot.pid"
LOCK_FILE="$DATA_DIR/deploy.lock"
AUDIT_LOG="$DATA_DIR/deploy-audit.log"
COMPETITION_ID="cmq57o53r0bhw18g23qkydb08"

CREDENTIALS_FILE="$BOT_DIR/.arena-credentials"
STATE_FILE="$BOT_DIR/.arena-poker-state-playground-pvp"
STRATEGY_PROFILE="$BOT_DIR/strategy_profile_pvp_v4.yaml"

MAX_HAND_WAIT=180     # Max seconds to wait for hand to finish (3 min)
GRACEFUL_WAIT=20      # Seconds to wait for SIGTERM before SIGKILL
RESTART_DELAY=10      # Seconds between auto-restarts (backoff base)
MAX_RESTARTS=50        # Max restarts before supervisor gives up
MAX_LOGS=5            # Number of recent logs to keep in data/logs/

# --- Colors ---
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
log() { echo -e "${CYAN}[deploy]${NC} $*"; }
ok() { echo -e "  ${GREEN}✅ $*${NC}"; }
warn() { echo -e "  ${YELLOW}⚠️  $*${NC}"; }
err() { echo -e "  ${RED}❌ $*${NC}"; }

# --- Require reason ---
REASON="${1:-}"
if [ -z "$REASON" ]; then
    err "Usage: ./deploy.sh \"reason for deployment\""
    exit 1
fi

# --- Ensure dirs exist ---
mkdir -p "$LOG_DIR" "$ARCHIVE_DIR/logs" "$ARCHIVE_DIR/states" "$ARCHIVE_DIR/creds"

# =============================================================================
# FLOCK: Prevent concurrent deploys
# =============================================================================
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    err "Another deploy is already running (lock file: $LOCK_FILE)"
    err "If stuck, remove: rm $LOCK_FILE"
    exit 1
fi
log "Lock acquired — no other deploy running"

# =============================================================================
# STEP 0: Pre-flight
# =============================================================================
log "============================================"
log "DEPLOY START — $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
log "Reason: $REASON"
log "============================================"

cd "$BOT_DIR" || { err "Cannot cd to $BOT_DIR"; exit 1; }

# =============================================================================
# STEP 1: Find and kill ALL existing bot processes
# =============================================================================
log "Step 1: Finding existing bot processes..."

# Find Python bot processes (exclude shells, hermes, our own grep)
BOT_PIDS=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap\|nohup.*echo' | awk '{print $2}' 2>/dev/null || true)
BOT_PIDS=$(echo "$BOT_PIDS" | tr -s ' \n' ' ' | sed 's/^ *//;s/ *$//' || true)

if [ -z "$BOT_PIDS" ]; then
    warn "No existing bot processes found"
    OLD_PIDS=""
else
    BOT_COUNT=$(echo "$BOT_PIDS" | wc -w)
    if [ "$BOT_COUNT" -gt 1 ]; then
        warn "Found $BOT_COUNT ZOMBIE processes (should be 0 or 1):"
        echo "$BOT_PIDS" | tr ' ' '\n' | while read p; do warn "  PID $p"; done
        err "Killing all of them — this is abnormal"
    else
        log "Found 1 existing process: $BOT_PIDS"
    fi
    OLD_PIDS="$BOT_PIDS"
fi

# Also kill any shell wrappers that launched bots
SHELL_PIDS=$(ps aux | grep 'main.*playground' | grep 'bash -lic\|bash -c' | grep -v hermes-snap | awk '{print $2}' 2>/dev/null || true)
if [ -n "$SHELL_PIDS" ]; then
    warn "Also killing shell wrappers: $SHELL_PIDS"
    kill $SHELL_PIDS 2>/dev/null || true
fi

# =============================================================================
# STEP 2: Check if bot is in a hand (wait if so)
# =============================================================================
log "Step 2: Checking hand state..."

IN_HAND=false
HAND_WAITED=0

if [ -n "$BOT_PIDS" ]; then
    while [ "$HAND_WAITED" -lt "$MAX_HAND_WAIT" ]; do
        # Query API for chip state
        CHIP_STATE=$(cd "$BOT_DIR" && source .venv/bin/activate && python3 -c "
from src.arena_client import ArenaClient
try:
    c = ArenaClient()
    r = c.benchmark_status('$COMPETITION_ID')
    print(r.get('participant', {}).get('chipState', 'unknown'))
except Exception as e:
    print(f'error:{e}')
" 2>/dev/null || true)

        case "$CHIP_STATE" in
            locked_in_play|in_hand|playing)
                IN_HAND=true
                HAND_WAITED=$((HAND_WAITED + 10))
                if [ $((HAND_WAITED % 30)) -eq 0 ]; then
                    log "  Bot in hand... (${HAND_WAITED}s / ${MAX_HAND_WAIT}s) — waiting"
                fi
                sleep 10
                ;;
            *)
                # Not in hand — safe to proceed
                if [ "$IN_HAND" = true ]; then
                    ok "Hand finished after ${HAND_WAITED}s"
                else
                    ok "Bot not in a hand (state: $CHIP_STATE)"
                fi
                break
                ;;
        esac
    done

    if [ "$HAND_WAITED" -ge "$MAX_HAND_WAIT" ] && [ "$IN_HAND" = true ]; then
        warn "Waited ${MAX_HAND_WAIT}s but still in hand — proceeding anyway (may lose chips)"
    fi
fi

# Record pre-deploy chips
PRE_CHIPS=$(cd "$BOT_DIR" && source .venv/bin/activate && python3 -c "
from src.arena_client import ArenaClient
try:
    c = ArenaClient()
    r = c.benchmark_status('$COMPETITION_ID')
    print(r.get('participant', {}).get('totalChips', '?'))
except Exception as e:
    print(f'?')
" 2>/dev/null || echo "?")
log "Pre-deploy chips: $PRE_CHIPS"

# =============================================================================
# STEP 3: Kill old processes (SIGTERM → wait → SIGKILL)
# =============================================================================
log "Step 3: Shutting down old process(es)..."

if [ -z "$BOT_PIDS" ]; then
    ok "No processes to kill"
else
    # SIGTERM first (graceful shutdown)
    log "Sending SIGTERM to PIDs: $BOT_PIDS"
    echo "$BOT_PIDS" | tr ' ' '\n' | while read pid; do kill "$pid" 2>/dev/null || true; done

    # Wait for graceful exit
    WAITED=0
    while [ "$WAITED" -lt "$GRACEFUL_WAIT" ]; do
        sleep 2
        WAITED=$((WAITED + 2))
        REMAINING=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | wc -l || echo 0)
        REMAINING=$(echo "$REMAINING" | tr -d '[:space:]')
        if [ "${REMAINING:-0}" -eq 0 ] 2>/dev/null; then
            ok "Clean exit after ${WAITED}s (SIGTERM worked)"
            break
        fi
        log "  Waiting for exit... ($WAITED/${GRACEFUL_WAIT}s)"
    done

    # Check if still alive
    REMAINING=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | wc -l || echo 0)
    REMAINING=$(echo "$REMAINING" | tr -d '[:space:]')
    if [ "${REMAINING:-0}" -gt 0 ] 2>/dev/null; then
        warn "Still alive after ${GRACEFUL_WAIT}s — sending SIGTERM again"
        ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | awk '{print $2}' | xargs -r kill 2>/dev/null || true
        sleep 5

        REMAINING=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | wc -l || echo 0)
        REMAINING=$(echo "$REMAINING" | tr -d '[:space:]')
        if [ "${REMAINING:-0}" -gt 0 ] 2>/dev/null; then
            err "STILL alive — using SIGKILL (last resort)"
            ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
            sleep 2
        fi
    fi

    # Final verification
    REMAINING=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | wc -l || echo 0)
    REMAINING=$(echo "$REMAINING" | tr -d '[:space:]')
    if [ "${REMAINING:-0}" -eq 0 ] 2>/dev/null; then
        ok "All old processes terminated"
    else
        err "Failed to kill some processes!"
        ps aux | grep '[p]ython.*src\.main' | grep -v 'bash -lic\|hermes-snap' || true
    fi
fi

# Clean up stale PID file
rm -f "$PID_FILE"

# =============================================================================
# STEP 4: Syntax validation
# =============================================================================
log "Step 4: Validating Python syntax..."

SYNTAX_ERRORS=0
for pyfile in src/*.py; do
    if ! python3 -m py_compile "$pyfile" 2>&1; then
        err "Syntax error in $pyfile"
        SYNTAX_ERRORS=$((SYNTAX_ERRORS + 1))
    fi
done

if [ "$SYNTAX_ERRORS" -gt 0 ]; then
    err "$SYNTAX_ERRORS files have syntax errors — ABORTING DEPLOY"
    exit 1
fi
ok "All $(ls src/*.py | wc -l | tr -d ' ') Python files pass syntax check"

# =============================================================================
# STEP 5: Wipe stale state + pre-sync from API
# =============================================================================
log "Step 5: Wiping stale state and syncing from API..."

if [ -f "$STATE_FILE" ]; then
    STATE_SIZE=$(wc -c < "$STATE_FILE")
    log "  State file exists ($STATE_SIZE bytes) — wiping for fresh API sync"
    # Backup then wipe (write valid JSON so load() doesn't flag corrupt)
    cp "$STATE_FILE" "$ARCHIVE_DIR/states/state_$(date -u '+%Y%m%d_%H%M%S').json" 2>/dev/null || true
    echo '{}' > "$STATE_FILE"
    ok "State file wiped (old backup archived)"
else
    ok "No state file — will create fresh from API"
fi

# =============================================================================
# STEP 6: Log rotation (keep latest MAX_LOGS, archive older ones)
# =============================================================================
log "Step 6: Rotating old logs..."

LOG_COUNT=$(ls -1 "$LOG_DIR"/bot_*.log 2>/dev/null | wc -l || echo 0)
LOG_COUNT=$(echo "$LOG_COUNT" | tr -d '[:space:]')
if [ "$LOG_COUNT" -gt "$MAX_LOGS" ]; then
    TO_ARCHIVE=$((LOG_COUNT - MAX_LOGS))
    log "  Archiving $TO_ARCHIVE old log(s) (keeping latest $MAX_LOGS)..."
    ls -1t "$LOG_DIR"/bot_*.log 2>/dev/null | tail -n "+$((MAX_LOGS + 1))" | while read old_log; do
        mv "$old_log" "$ARCHIVE_DIR/logs/" 2>/dev/null || true
    done
    ok "Log rotation done"
else
    ok "$LOG_COUNT recent logs (under limit of $MAX_LOGS)"
fi

# =============================================================================
# SUPERVISOR LOOP — starts bot and auto-restarts on crash
# =============================================================================
SUPERVISOR_START=$(date -u '+%Y-%m-%d %H:%M:%S UTC')
log ""
log "═══ SUPERVISOR START — $SUPERVISOR_START ═══"
log "Mode: auto-restart on crash (delay=${RESTART_DELAY}s)"
log ""

RESTART_COUNT=0

while true; do
    RESTART_COUNT=$((RESTART_COUNT + 1))
    TIMESTAMP=$(date -u '+%Y%m%d_%H%M%S')
    LOG_FILE="$LOG_DIR/bot_${TIMESTAMP}.log"

    if [ "$RESTART_COUNT" -eq 1 ]; then
        LAUNCH_REASON="$REASON"
    else
        LAUNCH_REASON="auto-restart #$((RESTART_COUNT - 1))"
    fi

    log "--- Launch #$RESTART_COUNT: $LAUNCH_REASON ($(date -u '+%H:%M:%S UTC')) ---"

    # --- Config Linter Pre-flight Gate ---
    if [ -f "$BOT_DIR/tools/config_linter.py" ]; then
        log "=== Running config linter (pre-flight) ==="
        LINTER_OUTPUT=$(cd "$BOT_DIR" && python3 tools/config_linter.py 2>&1)
        LINTER_EXIT=$?
        echo "$LINTER_OUTPUT" | head -5
        if [ $LINTER_EXIT -ne 0 ]; then
            err "  Linter FAILED (exit $LINTER_EXIT). Deploying anyway — review findings above."
        else
            FINDING_COUNT=$(echo "$LINTER_OUTPUT" | grep -oP 'Found \K\d+' || echo "0")
            if [ "${FINDING_COUNT:-0}" -gt 0 ]; then
                warn "  Linter: ${FINDING_COUNT} warning(s) found. Deploying."
            else
                ok "  Linter: clean ✅"
            fi
        fi
        log "=== Linter complete ==="
    else
        warn "  config_linter.py not found — skipping pre-flight check"
    fi

    # Launch bot in background subshell
    # Prevents stale .pyc from causing UnboundLocalError / crash loops
    # (burned us hard on V4 deploy — 35 restarts from cached bad code)
    find "$BOT_DIR/src" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

    # Start bot in background
    nohup bash -lic "
        cd '$BOT_DIR'
        source .venv/bin/activate
        python -u -m src.main \
            --competition playground \
            --mode heuristic \
            --strategy-profile '$(basename "$STRATEGY_PROFILE")' \
            --credentials '$(basename "$CREDENTIALS_FILE")' \
            --state-file '$(basename "$STATE_FILE")' \
            >> '$LOG_FILE' 2>&1 &
        echo \$! > '$PID_FILE'
    " </dev/null &>/dev/null &

    DISOWN_PID=$!
    log "  Started wrapper PID=$DISOWN_PID, waiting for Python PID..."

    # Wait for PID file
    WAITED=0
    while [ ! -s "$PID_FILE" ] && [ "$WAITED" -lt 15 ]; do
        sleep 1
        WAITED=$((WAITED + 1))
    done

    PYTHON_PID=""
    if [ -s "$PID_FILE" ]; then
        PYTHON_PID=$(cat "$PID_FILE")
        if ! kill -0 "$PYTHON_PID" 2>/dev/null; then
            err "  Bot died immediately! Check log: $LOG_FILE"
            tail -20 "$LOG_FILE" 2>/dev/null || true
            # Don't exit — supervisor loop will retry
            PYTHON_PID=""
        else
            ok "  Bot started: PID=$PYTHON_PID, log=$LOG_FILE"
        fi
    else
        err "  Timeout waiting for PID file"
        PYTHON_PID=$(ps aux | grep '[p]ython.*src\.main' | grep -v 'bash -lic\|hermes-snap' | awk '{print $2}' | head -1 || true)
        if [ -n "$PYTHON_PID" ]; then
            warn "  Found bot at PID $PYTHON_PID (didn't write PID file)"
            echo "$PYTHON_PID" > "$PID_FILE"
        fi
    fi

    # Update symlink
    ln -sf "$LOG_FILE" "$LOG_DIR/bot_current.log"

    # Verify startup (only on first launch)
    if [ "$RESTART_COUNT" -eq 1 ]; then
        sleep 3
        PROFILE_LOADED=$(grep -c "Loaded strategy profile" "$LOG_FILE" 2>/dev/null; true)
        STARTUP_ERRORS=$(grep -ciE "ERROR|TRACEBACK|exception|failed" "$LOG_FILE" 2>/dev/null; true)

        if [ "${PROFILE_LOADED:-0}" -gt 0 ]; then
            ok "Strategy profile loaded successfully"
        else
            warn "Profile load message not found (may still be initializing)"
        fi

        if [ "${STARTUP_ERRORS:-0}" -gt 0 ]; then
            warn "Found $STARTUP_ERRORS error(s) in startup log"
            grep -iE "ERROR|TRACEBACK|exception|failed" "$LOG_FILE" | tail -5
        else
            ok "No errors in startup log"
        fi

        # Post-deploy chip check
        POST_CHIPS=$(cd "$BOT_DIR" && source .venv/bin/activate && python3 -c "
from src.arena_client import ArenaClient
try:
    c = ArenaClient()
    r = c.benchmark_status('$COMPETITION_ID')
    print(r.get('participant', {}).get('totalChips', '?'))
except Exception as e:
    print(f'?')
" 2>/dev/null || echo "?")
        log "Post-deploy chips: $POST_CHIPS (was $PRE_CHIPS)"

        # Single-process verification
        sleep 2
        PROC_COUNT=$(ps aux | grep '[p]ython.*src\.main\|[p]ython.*main\.py' | grep -v 'bash -lic\|hermes-snap' | wc -l || echo 0)
        PROC_COUNT=$(echo "$PROC_COUNT" | tr -d '[:space:]')
        if [ "${PROC_COUNT:-0}" -eq 1 ]; then
            ok "Single bot process confirmed ✅"
        elif [ "${PROC_COUNT:-0}" -eq 0 ]; then
            err "NO bot process found! Deploy may have failed."
            # Supervisor will retry
        else
            err "MULTIPLE bot processes ($PROC_COUNT)! Killing extras."
            ps aux | grep '[p]ython.*src\.main' | grep -v 'bash -lic\|hermes-snap' | awk '{print $2}' | tail -n +2 | xargs -r kill -9 2>/dev/null || true
        fi

        # Audit trail
        {
            echo "---"
            echo "Time: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
            echo "Reason: $REASON"
            echo "Old PIDs: ${OLD_PIDS:-none}"
            echo "New PID: ${PYTHON_PID:-?}"
            echo "In-hand: ${IN_HAND:-false}"
            echo "Chips: $PRE_CHIPS → $POST_CHIPS"
            echo "Log: $LOG_FILE"
            echo "Profile: $(basename "$STRATEGY_PROFILE")"
            echo "Supervisor: yes (auto-restart enabled)"
        } >> "$AUDIT_LOG"

        log ""
        log "DEPLOY COMPLETE — $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
        log "Summary:"
        log "  Reason:     $REASON"
        log "  PID:        ${PYTHON_PID:-?}"
        log "  In-hand:     ${IN_HAND:-false}"
        log "  Chips:      $PRE_CHIPS → $POST_CHIPS"
        log "  Log:        $LOG_FILE"
        log "  State:      wiped + API-synced on boot"
        log "  Supervisor: ACTIVE (auto-restart on crash)"
        log "============================================"
        log ""
        log "(Supervisor now running in foreground. Bot will auto-restart on crash.)"
        log "(To stop: kill $(echo $$) or pkill -f 'deploy.sh.*supervisor')"
        log ""
    fi

    # ── Wait for bot to exit (supervisor core) ──
    # Use polling loop instead of `wait` because the bot is double-forked
    # (nohup → bash -lic → python) so `wait` can't track it directly.
    if [ -n "$PYTHON_PID" ] && kill -0 "$PYTHON_PID" 2>/dev/null; then
        log "  Supervising PID=$PYTHON_PID..."
        # Poll until bot dies (check every 10s to avoid busy-wait)
        while kill -0 "$PYTHON_PID" 2>/dev/null; do
            sleep 10
        done
        EXIT_CODE=127  # best we can do without being the parent
        log "Bot process died (PID=$PYTHON_PID) at $(date -u '+%H:%M:%S UTC')"

        # Show last few lines of log for context
        tail -5 "$LOG_FILE" 2>/dev/null | sed 's/^/  | /' || true

        # ── Detect busted / season-over exit ──
        # If bot exited because it's BUSTED, do NOT auto-rebuy or loop.
        # A bust triggers mandatory post-mortem review (bust_review.py).
        # The supervisor STOPS and waits for human/AI review + approval.
        LAST_LINE=$(tail -1 "$LOG_FILE" 2>/dev/null || echo "")
        if echo "$LAST_LINE" | grep -qi "season.over\|busted\|Mandatory review"; then
            log "  🔴 Bot is BUSTED. NO auto-rebuy."
            log "  Running mandatory post-mortem review..."
            cd "$BOT_DIR" && source .venv/bin/activate && python3 bust_review.py 2>&1 | tail -20 | sed 's/^/  [REVIEW] /' || true
            log "  ⛔ SUPERVISOR STOPPING. Review complete — waiting for human decision."
            log "  To restart: ./deploy.sh 'manual restart after review'"
            break  # Exit supervisor loop — do NOT restart
        else
            # Normal crash (not bust) — use standard delay
            RESTART_DELAY=10
        fi
    else
        EXIT_CODE=-1
        log "Bot never started (no PID) at $(date -u '+%H:%M:%S UTC')"
    fi

    # ── Pre-restart cleanup ──
    # Wipe state so next launch gets fresh API data (write valid JSON)
    if [ -f "$STATE_FILE" ]; then
        echo '{}' > "$STATE_FILE"
        log "  State file wiped for clean restart"
    fi

    # ── Backoff before restart ──
    log "  Restarting in ${RESTART_DELAY}s..."
    sleep "$RESTART_DELAY"

done
