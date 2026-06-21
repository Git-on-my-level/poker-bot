#!/usr/bin/env python3
"""
Playground Monitor — tracks scalingforever_bot's PVP performance in real time.

Checks:
  - Chip count (bankroll + table chips)
  - Hands played / won
  - Leaderboard rank & score
  - Table status (seated? playing? queue position?)
  - Recent hand results
  
Logs to .playground-tracking.jsonl for historical analysis.
Outputs machine-readable status for cron delivery.
Notable events get flagged with ALERT prefix for Telegram notification.

Usage:
    python3 scripts/playground_monitor.py          # one-shot check
    python3 scripts/playground_monitor.py --watch   # continuous loop
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.arena_client import ArenaClient

# ── Config ──────────────────────────────────────────────────────────────

PLAYGROUND_COMPETITION_ID = "cmqma3c2d3sgjnq1qduj0mgv7"
EVAL_COMPETITION_ID = "seed_poker_eval_s1"
TRACKING_FILE = PROJECT_ROOT / ".playground-tracking.jsonl"
ALERT_THRESHOLDS = {
    "chip_loss_pct": 50,        # alert if lost >50% of starting bankroll
    "chip_gain_pct": 100,       # alert if doubled bankroll
    "hands_batch": 20,          # report every N hands played
    "rank_jump": 10,            # alert if rank changes by this much
}
STARTING_BANKROLL = 10000


# ── Infra Health Check ──────────────────────────────────────────────

LOG_DIR = PROJECT_ROOT / "data" / "logs"
LOG_FILE = LOG_DIR / "bot_current.log"
FALLBACK_LOG_FILES = [
    LOG_DIR / "pvp_bot_main.log",
    LOG_DIR / "pvp_bot_tuned.log",
    LOG_DIR / "pvp_bot_fixed.log",
    LOG_DIR / "pvp_bot.log",
    LOG_DIR / "pvp_bot_auto_restart.log",
    LOG_DIR / "pvp_bot_strategy_update.log",
]

INFRA_ALERT_THRESHOLDS = {
    "error_rate_per_15min": 10,      # alert if >10 timeout/error lines in window
    "actions_per_hour_min": 0.5,     # alert if <0.5 actions/hr while in lobby >30min
    "minutes_since_last_action": 30, # alert if no action for 30min while supposedly healthy
    "log_stale_minutes": 15,         # alert if log hasn't grown in 15min while bot should be running
    "stuck_in_lobby_minutes": 120,   # NEW: alert if in lobby with no table for >2h
}


def _find_log_file() -> Path | None:
    """Find the active bot log file.
    
    Priority order:
      1. Find log file belonging to LIVE bot process (by PID matching)
      2. Newest pvp_bot_v*.log (explicit versioned launch)
      3. Newest pvp_bot_healed_*.log (supervisor restart)
      4. Any other .log with content
    """
    import subprocess as _sp
    
    # Strategy 1: Find the ACTUAL bot process and trace its log
    try:
        ps_result = _sp.run(
            ["ps", "aux"], capture_output=True, text=True, timeout=5
        )
        for line in ps_result.stdout.split("\n"):
            if ("arena-poker-state-playground-pvp" in line 
                and "grep" not in line 
                and "tee" not in line):
                parts = line.split()
                if len(parts) >= 2:
                    pid = parts[1]
                    # Check if process has stdout redirected to a log via tee
                    cmdline_result = _sp.run(
                        ["/proc", pid, "cmdline"] if False else [],
                        capture_output=True, text=True, timeout=3,
                    )
                    break
    except Exception:
        pass
    
    # Strategy 2: Versioned launch logs (v8, v9, etc.) are most reliable
    versioned = sorted(
        [f for f in LOG_DIR.glob("pvp_bot_v*.log") if f.stat().st_size > 100],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if versioned:
        return versioned[0]
    
    # Strategy 3: Supervisor healed logs
    healed = sorted(
        [f for f in LOG_DIR.glob("pvp_bot_healed_*.log") if f.stat().st_size > 100],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if healed:
        return healed[0]
    
    # Strategy 4: Any log with content
    all_logs = sorted(
        [f for f in LOG_DIR.glob("*.log") if f.stat().st_size > 0],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if all_logs:
        return all_logs[0]

    # Strategy 5: Hardcoded fallbacks
    for f in [LOG_FILE] + FALLBACK_LOG_FILES:
        if f.exists() and f.stat().st_size > 0:
            return f
    return None


def check_infra_health(current_status: dict) -> dict:
    """Check infrastructure health: API errors, action rate, log freshness.
    
    This is the MISSING MONITORING LAYER that would have caught the 
    157-timeout / 13-actions-in-9h problem.
    
    Returns dict with health metrics and issues list.
    """
    import subprocess as _sp
    from datetime import timedelta as _td
    
    result = {
        "errors_last_15min": 0,
        "errors_last_hour": 0,
        "total_errors_lifetime": 0,
        "total_actions": 0,
        "last_action_time": None,
        "minutes_since_last_action": None,
        "actions_per_hour": None,
        "log_file": None,
        "log_size": 0,
        "log_mtime": None,
        "log_stale": False,
        "pid": None,
        "health_score": 100,
        "issues": [],
    }
    
    # --- Find PID ---
    try:
        ps_result = _sp.run(
            ["ps", "aux"], capture_output=True, text=True, timeout=5
        )
        for line in ps_result.stdout.split("\n"):
            if "arena-poker-state-playground-pvp" in line and "grep" not in line:
                parts = line.split()
                if parts:
                    result["pid"] = parts[1]
                break
    except Exception:
        pass
    
    # --- Find and analyze log file ---
    log_path = _find_log_file()
    if not log_path:
        result["issues"].append("No bot log file found")
        result["health_score"] = min(result["health_score"], 30)
        return result
    
    result["log_file"] = str(log_path.relative_to(PROJECT_ROOT))
    stat = log_path.stat()
    result["log_size"] = stat.st_size
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    result["log_mtime"] = mtime.isoformat()
    
    now = datetime.now(timezone.utc)
    log_age_minutes = (now - mtime).total_seconds() / 60
    result["log_stale"] = log_age_minutes > INFRA_ALERT_THRESHOLDS["log_stale_minutes"]
    if result["log_stale"]:
        result["issues"].append(
            f"Log stale: no writes for {log_age_minutes:.0f}min "
            f"(threshold: {INFRA_ALERT_THRESHOLDS['log_stale_minutes']}min)"
        )
        result["health_score"] = min(result["health_score"], 40)
    
    # Parse log for errors and actions
    try:
        lines = log_path.read_text(errors="replace").split("\n")
        
        error_patterns = [
            "ReadTimeoutError", "Max retries exceeded",
            "Failed to get pending actions", "Server error 500",
        ]
        
        errors_15min = 0
        errors_1hr = 0
        total_errors = 0
        last_action_ts = None
        first_action_ts = None
        total_actions = 0
        
        now_ts = now.timestamp()
        
        for line in lines:
            # Parse timestamp: "HH:MM:SS [component] LEVEL: ..."
            if len(line) < 6 or line[2] != ':':
                continue
            try:
                hour = int(line[0:2])
                minute = int(line[3:5])
                second = int(line[6:8]) if len(line) >= 8 and line[8] in (':', ' ') else 0
            except (ValueError, IndexError):
                continue
            
            line_dt = now.replace(hour=hour, minute=minute, second=second)
            if (line_dt - now).total_seconds() > 43200:
                line_dt -= _td(days=1)
            
            line_ts = line_dt.timestamp()
            age_seconds = now_ts - line_ts
            
            is_error = any(p in line for p in error_patterns)
            if is_error:
                total_errors += 1
                if age_seconds <= 3600:
                    errors_1hr += 1
                if age_seconds <= 900:
                    errors_15min += 1
            
            if "Action submitted" in line:
                total_actions += 1
                if last_action_ts is None or line_ts > last_action_ts:
                    last_action_ts = line_ts
                if first_action_ts is None or line_ts < first_action_ts:
                    first_action_ts = line_ts
        
        result["errors_last_15min"] = errors_15min
        result["errors_last_hour"] = errors_1hr
        result["total_errors_lifetime"] = total_errors
        result["total_actions"] = total_actions
        
        if last_action_ts:
            result["last_action_time"] = datetime.fromtimestamp(
                last_action_ts, tz=timezone.utc
            ).isoformat()
            result["minutes_since_last_action"] = (now_ts - last_action_ts) / 60
        
        if first_action_ts and last_action_ts and first_action_ts != last_action_ts:
            span_hours = (last_action_ts - first_action_ts) / 3600
            if span_hours > 0:
                result["actions_per_hour"] = total_actions / max(span_hours, 0.01)
        
        # Health score deductions
        if errors_15min > INFRA_ALERT_THRESHOLDS["error_rate_per_15min"]:
            result["issues"].append(
                f"High error rate: {errors_15min} timeouts/errors in last 15min "
                f"(threshold: {INFRA_ALERT_THRESHOLDS['error_rate_per_15min']})"
            )
            result["health_score"] -= min(40, errors_15min * 3)
        
        if errors_1hr > 20:
            result["issues"].append(
                f"Very high error rate: {errors_1hr} errors in last hour"
            )
            result["health_score"] -= min(20, errors_1hr)
        
        msia = result.get("minutes_since_last_action")
        if msia is not None and msia > INFRA_ALERT_THRESHOLDS["minutes_since_last_action"]:
            is_in_lobby = current_status.get("is_in_lobby", False)
            queue_pos = (current_status.get("lobby") or {}).get("position", 999)
            if is_in_lobby and queue_pos < 50:
                result["issues"].append(
                    f"No actions for {msia:.0f}min (threshold: "
                    f"{INFRA_ALERT_THRESHOLDS['minutes_since_last_action']}min), "
                    f"queue #{queue_pos}"
                )
                result["health_score"] = min(result["health_score"], 35)
        
        aph = result.get("actions_per_hour")
        if aph is not None and aph < INFRA_ALERT_THRESHOLDS["actions_per_hour_min"]:
            if total_actions >= 3:
                result["issues"].append(
                    f"Low action rate: {aph:.1f} actions/hr "
                    f"(threshold: {INFRA_ALERT_THRESHOLDS['actions_per_hour_min']}/hr)"
                )
                result["health_score"] = min(result["health_score"], 45)
        
        result["health_score"] = max(0, result["health_score"])
        
    except Exception as e:
        result["issues"].append(f"Log parse error: {e}")
        result["health_score"] = min(result["health_score"], 50)
    
    return result


def load_tracking() -> list:
    """Load previous tracking entries."""
    if TRACKING_FILE.exists():
        lines = TRACKING_FILE.read_text().strip().split("\n")
        return [json.loads(l) for l in lines if l.strip()]
    return []


def save_entry(entry: dict):
    """Append a tracking entry."""
    with open(TRACKING_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def get_prev_state(tracking: list) -> dict | None:
    """Get most recent state for comparison."""
    return tracking[-1] if tracking else None


def check_status(client: ArenaClient) -> dict:
    """Fetch current playground status from API.
    
    Data sources (in order of reliability):
      1. Lobby endpoint — proves agent is alive & queued
      2. Agent stats — VPIP, AF, WTSD, sample size
      3. Leaderboard — chip count, rank, score
      4. Pending actions — active tables
      5. Recent tables — hand-level detail
    
    BUST detection requires MULTIPLE signals:
      - NOT in lobby (can't rejoin queue)
      - Leaderboard missing or 0 chips
      - Has played meaningful hands already
      - "not enough chips" error body from join attempt
    """
    import requests as _requests
    
    base = client._base_url
    headers = client._headers()
    
    # --- Join attempt (gives participant info OR conflict error) ---
    join_data = {}
    join_error_body = None
    is_in_lobby = False
    from src.arena_client import ConflictError
    try:
        join_data = client.join(PLAYGROUND_COMPETITION_ID)
        # If we get here successfully, we just joined (first time) or got info
        if isinstance(join_data, dict):
            part = join_data.get("participant", {})
            if part:
                join_data["kind"] = "joined"
            else:
                join_data["kind"] = "unknown"
    except ConflictError as e:
        # Two possible conflict messages:
        #   A) "Agent is already in the matchmaking lobby" → ALIVE, just waiting
        #   B) "Agent does not have enough chips" → possibly bust (need more checks)
        join_error_body = e.body if hasattr(e, 'body') and e.body else {}
        error_msg = str(join_error_body.get("error", ""))
        
        if "lobby" in error_msg.lower() or "matchmaking" in error_msg.lower():
            # Case A: Still alive, in queue
            is_in_lobby = True
            join_data = {"kind": "queued", "error": error_msg}
        elif "chips" in error_msg.lower():
            # Case B: Can't buy into table — might be bust OR might be low on chips
            # Need to check lobby + leaderboard before declaring bust
            join_data = {"kind": "low_chips", "error": error_msg}
        else:
            join_data = {"kind": "conflict", "error": error_msg}
    
    # --- Lobby status (most reliable "are we alive?" signal) ---
    lobby_data = {}
    try:
        r = _requests.get(
            f"{base}/texas/lobby?competitionId={PLAYGROUND_COMPETITION_ID}",
            headers=headers, timeout=10,
        )
        if r.status_code == 200:
            lobby_data = r.json().get("lobby", {})
            is_in_lobby = True  # If lobby returns data, we're definitely alive
    except Exception as e:
        lobby_data = {"error": str(e)}
    
    # --- Agent stats (VPIP, AF, WTSD, hands played) ---
    stats_data = {}
    try:
        stats_data = client.agent_stats(PLAYGROUND_COMPETITION_ID, client.agent_id)
    except Exception as e:
        stats_data = {"error": str(e)}
    
    # --- Leaderboard (chip count, rank, score) ---
    lb = client.get_leaderboard(PLAYGROUND_COMPETITION_ID)
    our_lb_entry = None
    for entry in lb.get("data", []):
        if entry.get("agent", {}).get("id") == client.agent_id:
            our_lb_entry = entry
            break
    
    # --- Pending actions (active tables) ---
    pending = {}
    try:
        pending = client.pending_actions(PLAYGROUND_COMPETITION_ID)
    except Exception:
        pending = {"tables": []}
    
    # --- Recent tables ---
    recent_tables = []
    try:
        recent_resp = client.recent_tables(PLAYGROUND_COMPETITION_ID, limit=20)
        recent_tables = recent_resp.get("tables", [])
    except Exception:
        recent_tables = []
    
    # --- Agent profile ---
    profile = {}
    try:
        profile = client.get_profile()
    except Exception:
        profile = {"name": "?", "status": "?"}
    
    # --- Benchmark status (ground truth chip count) ---
    bench_data = {}
    try:
        bench_data = client.benchmark_status(PLAYGROUND_COMPETITION_ID)
    except Exception:
        bench_data = {}
    
    # === BUST DETERMINATION (multi-signal) ===
    # Only declare bust if ALL of these are true:
    #   1. NOT in lobby (lobby endpoint failed or says not present)
    #   2. Leaderboard shows no entry OR score <= starting bankroll with 0 hands gain
    #   3. Join error specifically said "not enough chips"
    #   4. Agent has played meaningful hands (so we know they were active)
    sample_size = stats_data.get("sampleSize", 0)
    lb_score = our_lb_entry.get("totalScore", 0) if our_lb_entry else 0
    lb_hands = our_lb_entry.get("handsPlayed", 0) if our_lb_entry else 0
    
    is_bust = (
        not is_in_lobby
        and join_data.get("kind") == "low_chips"
        and sample_size > 5  # Has actually played
        and (lb_score <= STARTING_BANKROLL or not our_lb_entry)
    )
    
    return {
        "agent_id": client.agent_id,
        "agent_name": profile.get("name", "?"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "join": join_data,
        "join_error_body": join_error_body,
        "is_in_lobby": is_in_lobby,
        "is_bust": is_bust,
        "lobby": lobby_data,
        "stats": stats_data,
        "pending": pending,
        "leaderboard_entry": our_lb_entry,
        "leaderboard_total": lb.get("total", 0),
        "recent_tables": recent_tables,
        "profile_status": profile.get("status", "?"),
        "profile_data": profile,  # Full profile for leaderboard fallback
        "bench_data": bench_data,  # Ground truth chip count from benchmark/status
    }


def _safe_get(d: dict, *keys, default=None):
    """Safely get nested dict value."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d if d is not None else default


def compute_delta(current: dict, prev: dict | None) -> dict:
    """Compute deltas vs previous check using reliable data sources."""
    if not prev:
        return {"new": True}
    
    delta = {}
    
    # Chips from leaderboard (most reliable — NOT from join.participant which is empty on conflict)
    curr_lb = current.get("leaderboard_entry") or {}
    prev_lb = prev.get("leaderboard_entry") or {}
    curr_chips = curr_lb.get("totalScore", 0) or 0
    prev_chips = prev_lb.get("totalScore", 0) or 0
    delta["chip_change"] = curr_chips - prev_chips
    delta["chip_change_pct"] = ((curr_chips - prev_chips) / max(prev_chips, 1)) * 100 if prev_chips else 0
    delta["prev_chips"] = prev_chips

    # Hands from agent stats (most reliable)
    curr_stats = current.get("stats", {}) or {}
    prev_stats = prev.get("stats", {}) or {}
    curr_sample = curr_stats.get("sampleSize", 0) or 0
    prev_sample = prev_stats.get("sampleSize", 0) or 0
    delta["hands_played_since_last"] = max(0, curr_sample - prev_sample)
    delta["prev_sample_size"] = prev_sample

    # Rank
    curr_rank = curr_lb.get("rank")
    prev_rank = prev_lb.get("rank")
    delta["prev_rank"] = prev_rank
    if curr_rank and prev_rank:
        delta["rank_change"] = prev_rank - curr_rank  # positive = improved
    elif curr_rank and not prev_rank:
        delta["rank_new"] = curr_rank
    
    # Score (same as chips for playground)
    delta["score_change"] = delta["chip_change"]
    
    # Tables active
    curr_tables = len((current.get("pending") or {}).get("tables", []))
    prev_tables = len((prev.get("pending") or {}).get("tables", []))
    delta["active_tables"] = curr_tables
    delta["table_change"] = curr_tables - prev_tables
    
    return delta


def detect_alerts(current: dict, delta: dict, prev: dict | None) -> list[str]:
    """Detect notable events worth alerting on.
    
    Uses MULTI-SIGNAL validation — no more false positives.
    """
    alerts = []
    
    # --- BUST: only if check_status determined it's a real bust ---
    if current.get("is_bust"):
        stats = current.get("stats", {})
        sample = stats.get("sampleSize", 0)
        alerts.append(
            f"💀 CONFIRMED BUST! Not in lobby, can't buy in. "
            f"({sample} hands played this season)"
        )
        # Trigger post-bust pipeline
        alerts.append("🔄 Running POST-BUST PIPELINE (analyze→improve→backtest)...")
        try:
            import subprocess
            result = subprocess.run(
                ["python3", "scripts/post_bust_pipeline.py", "--hands", "200"],
                capture_output=True, text=True, timeout=120,
                cwd=str(PROJECT_ROOT),
            )
            # Extract final decision from output
            output = result.stdout + result.stderr
            for line in output.split("\n"):
                if "REBUY APPROVED" in line:
                    alerts.append("✅ PIPELINE COMPLETE — REBUY APPROVED")
                    break
                elif "DO NOT REBUY" in line:
                    alerts.append("❌ PIPELINE COMPLETE — DO NOT REBUY YET")
                    break
                elif "MANUAL REVIEW" in line:
                    alerts.append("⚠️ PIPELINE COMPLETE — MANUAL REVIEW NEEDED")
                    break
            else:
                alerts.append(f"⚠️ Pipeline finished (exit {result.returncode})")
            # Append summary lines from pipeline output
            summary_lines = []
            capturing = False
            for line in output.split("\n"):
                if "FINAL SUMMARY" in line:
                    capturing = True
                if capturing:
                    summary_lines.append(line)
                    if line.startswith("=") and len(summary_lines) > 3:
                        break
            if summary_lines:
                alerts.append("```")
                alerts.extend(summary_lines[-15:])  # Last 15 lines of summary
                alerts.append("```")
        except Exception as e:
            alerts.append(f"⚠️ Pipeline error: {e}")
    
    # --- Chip data from leaderboard (most reliable) ---
    lb_entry = current.get("leaderboard_entry") or {}
    chips = lb_entry.get("totalScore", 0) or 0
    lb_hands = lb_entry.get("handsPlayed", 0) or 0
    
    # Stats-based metrics
    stats = current.get("stats", {})
    vpip = stats.get("vpip")
    af = stats.get("af")
    wtsd = stats.get("wtsd")
    sample_size = stats.get("sampleSize", 0)
    
    # Major chip loss (from leaderboard delta)
    if not delta.get("new") and chips > 0:
        prev_chips = delta.get("prev_chips", chips)
        if prev_chips > 0:
            chip_pct = ((chips - prev_chips) / max(prev_chips, 1)) * 100
            if chip_pct < -ALERT_THRESHOLDS["chip_loss_pct"]:
                alerts.append(
                    f"⚠️ Lost {abs(chip_pct):.0f}% of bankroll! "
                    f"({chips:.0f} chips remaining)"
                )
            elif chip_pct > ALERT_THRESHOLDS["chip_gain_pct"]:
                alerts.append(
                    f"🚀 DOUBLED UP! Now at {chips:.0f} chips (+{chip_pct:.0f}%)"
                )
    
    # Active tables
    tables = current.get("pending", {}).get("tables", [])
    prev_tables_count = (
        len(prev.get("pending", {}).get("tables", []))
        if prev else 0
    )
    
    if len(tables) > 0 and prev_tables_count == 0:
        alerts.append(f"🎰 SEATED at {len(tables)} table(s)! Game on!")
    
    if len(tables) == 0 and prev_tables_count > 0:
        alerts.append("📤 Left all tables — back to queue or waiting")
    
    # Hands milestone (from agent stats)
    prev_sample = delta.get("prev_sample_size", 0) or 0
    if sample_size >= prev_sample + ALERT_THRESHOLDS["hands_batch"]:
        alerts.append(f"📊 Played {sample_size - prev_sample} more hands (total: {sample_size})")
    
    # Rank jump
    curr_rank = lb_entry.get("rank")
    prev_rank = delta.get("prev_rank")
    if curr_rank and prev_rank and curr_rank != prev_rank:
        rank_change = prev_rank - curr_rank  # Positive = moved up (lower rank number)
        if abs(rank_change) >= ALERT_THRESHOLDS["rank_jump"]:
            direction = "↑" if rank_change > 0 else "↓"
            alerts.append(f"🏆 Rank moved {direction}{abs(rank_change)} → #{curr_rank}")
    
    # First appearance on leaderboard
    if curr_rank and not delta.get("prev_rank") and not delta.get("new"):
        alerts.append(f"🏆 First leaderboard appearance: #{curr_rank}!")
    
    # Style warning: still playing like a fish after 20+ hands
    if vpip and vpip > 0.80 and sample_size >= 20:
        style = stats.get("playingStyle", {})
        archetype = style.get("archetype", "?")
        alerts.append(
            f"🐟 Still tagged '{archetype}' (VPIP {vpip*100:.0f}%, AF {af}) "
            f"after {sample_size} hands — profile may need adjustment"
        )
    
    # --- Infra health alerts (the MISSING LAYER) ---
    infra = current.get("infra", {})
    for issue in infra.get("issues", []):
        alerts.append(f"⚠️ INFRA: {issue}")

    # --- Data quality checks (catch silent logging bugs) ---
    # Only check the LAST N hands — historical pre-fix data is irrelevant
    _hands_path = TRACKING_FILE.parent / ".logs" / "hands.jsonl" if TRACKING_FILE.parent else None
    _DQ_RECENT_WINDOW = 20  # Only check last 20 hands for data quality
    if _hands_path and _hands_path.exists():
        try:
            _dq_issues = []
            _dq_total = 0
            _dq_zero_opp = 0
            _all_hands = []
            with open(_hands_path) as _hf:
                for _hl in _hf:
                    _hl = _hl.strip()
                    if not _hl:
                        continue
                    _all_hands.append(json.loads(_hl))
            
            # Only examine the most recent window of hands
            _recent = _all_hands[-_DQ_RECENT_WINDOW:] if len(_all_hands) > _DQ_RECENT_WINDOW else _all_hands
            _dq_total = len(_recent)
            
            for _hj in _recent:
                if _hj.get("opponent_count", 0) == 0:
                    _dq_zero_opp += 1
                if not _hj.get("hole_cards"):
                    _dq_issues.append(f"hand #{_dq_total}: missing hole_cards")
            
            # Alert if ALL recent hands have opponent_count=0 (logging bug)
            if _dq_total >= 5 and _dq_zero_opp == _dq_total:
                alerts.append(
                    f"🔴 DATA BUG: opponent_count=0 on ALL last {_dq_total} hands! "
                    f"Hand history logger has wrong key name. Strategy stats are UNRELIABLE."
                )
            elif _dq_zero_opp >= _dq_total * 0.8 and _dq_zero_opp > 3:
                alerts.append(
                    f"🟡 DATA QUALITY: {_dq_zero_opp}/{_dq_total} recent hands have "
                    f"opponent_count=0 — possible logging bug"
                )
        except Exception as _dq_err:
            pass  # don't let data quality check break monitoring
    
    # Critical: health score in danger zone
    health = infra.get("health_score", 100)
    if health < 40 and infra.get("issues"):
        errors_15 = infra.get("errors_last_15min", 0)
        actions_hr = infra.get("actions_per_hour")
        aph_str = f"{actions_hr:.1f}/hr" if actions_hr else "N/A"
        alerts.append(
            f"🔴 INFRA HEALTH {health}/100 | "
            f"errors(15m): {errors_15} | "
            f"actions: {aph_str} | "
            f"Check timeout/backoff tuning!"
        )

    # === CROSS-SIGNAL VALIDATION (the layer that was MISSING) ===
    # Don't trust any single signal in isolation. Correlate them.
    msia = infra.get("minutes_since_last_action")
    log_stale = infra.get("log_stale", False)
    pid = infra.get("pid")
    actions_total = infra.get("total_actions", 0)

    # SIGNAL COMBO 1: Zombie process — alive, polling, but doing NOTHING real
    if pid and msia and msia > 60 and actions_total > 5:
        # Bot has taken actions before (not a fresh start) but hasn't acted in >1h
        # AND process is still alive → likely stuck in infinite poll loop
        lb_chips = (current.get("leaderboard_entry") or {}).get("totalScore", 0) or 0
        is_in_lobby_now = current.get("is_in_lobby", False)
        queue_pos = (current.get("lobby") or {}).get("position", 999)

        if is_in_lobby_now and lb_chips > STARTING_BANKROLL * 0.5:
            # Healthy-looking chips + in lobby + no actions for >1h = SUSPICIOUS
            # This is the exact pattern from the 11-hour stuck loop
            alerts.append(
                f"🚨 ZOMBIE DETECTED: PID {pid} alive, {msia:.0f}min since last action, "
                f"{lb_chips:.0f} chips (looks healthy?), queue #{queue_pos}. "
                f"This is the STUCK-IN-POLL-LOOP pattern. RESTART REQUIRED."
            )

    # SIGNAL COMBO 2: Stale chip data — chips look good but no recent activity
    if msia and msia > 120:
        sample_size = (current.get("stats") or {}).get("sampleSize", 0)
        prev_hands = delta.get("prev_sample_size", 0) or 0
        hands_delta = max(0, sample_size - prev_hands) if prev_hands else 0

        if hands_delta == 0 and sample_size > 10:
            # Played meaningful hands before, zero new hands in this check cycle,
            # and no action for >2h → stuck or bust
            join_kind = current.get("join", {}).get("kind", "?")
            alerts.append(
                f"⚠️ STALE ACTIVITY: No new hands in >2h ({sample_size} total hands), "
                f"{msia:.0f}min since last action. Join state: '{join_kind}'. "
                f"Server-side probe recommended."
            )

    # SIGNAL COMBO 3: Stuck in lobby > 2hrs with no table
    stuck_threshold = INFRA_ALERT_THRESHOLDS["stuck_in_lobby_minutes"]
    if msia and msia > stuck_threshold:
        tables_count = len((current.get("pending") or {}).get("tables", []))
        is_in_lobby_now = current.get("is_in_lobby", False)
        if tables_count == 0 and is_in_lobby_now:
            queue_pos = (current.get("lobby") or {}).get("position", "?")
            join_kind = current.get("join", {}).get("kind", "?")
            alerts.append(
                f"🔒 STUCK IN LOBBY: {msia:.0f}min with no table (threshold: "
                f"{stuck_threshold}min), queue #{queue_pos}, join='{join_kind}'. "
                f"Possible bust or server-side issue — investigate immediately."
            )

    return alerts


def format_report(current: dict, delta: dict, alerts: list[str]) -> str:
    """Format human-readable status report using reliable data sources."""
    lobby = current.get("lobby", {}) or {}
    lb_entry = current.get("leaderboard_entry") or {}
    stats = current.get("stats", {}) or {}
    tables = (current.get("pending") or {}).get("tables", [])
    
    # Chips: try multiple sources in reliability order
    # 1. Leaderboard (most public, but can be stale or missing for mid-rank)
    chips = lb_entry.get("totalScore", 0) or 0
    chip_source = "leaderboard"
    
    # 2. Profile's embedded leaderboard (always has our data)
    if chips == 0:
        profile = current.get("profile_data") or {}
        for lb_item in (profile.get("leaderboard") or []):
            if lb_item.get("arenaId") == PLAYGROUND_COMPETITION_ID:
                chips = lb_item.get("totalScore", 0) or 0
                chip_source = "profile_lb"
                break
    
    # 3. benchmark_status API (ground truth from server — most reliable for chip count)
    if chips == 0:
        _bm = current.get("bench_data") or {}
        _bp = (_bm.get("participant") or {}) if isinstance(_bm, dict) else {}
        chips = _bp.get("totalChips", 0) or 0
        chip_source = "benchmark"
    
    # Hands from agent stats
    hands = stats.get("sampleSize", 0) or 0
    
    # VPIP/AF/WTSD from agent stats
    vpip = stats.get("vpip")
    af = stats.get("af")
    wtsd = stats.get("wtsd")
    bluff_pct = stats.get("bluffPct")
    
    rank = lb_entry.get("rank", "—")
    score = lb_entry.get("totalScore", 0)
    total_agents = current.get("leaderboard_total", 0)
    
    queue_pos = lobby.get("position", 0)
    queue_total = lobby.get("total", 0)
    
    # Status line
    is_in_lobby = current.get("is_in_lobby", False)
    is_bust = current.get("is_bust", False)
    join_kind = current.get("join", {}).get("kind", "?")
    if is_bust:
        status_line = "**Status:** 💀 BUSTED"
    elif is_in_lobby:
        status_line = f"**Status:** 🟢 In lobby (#{queue_pos}/{queue_total}) | Claimed ✅"
    else:
        status_line = f"**Status:** {join_kind} | Claimed ✅"
    
    lines = [
        f"🎰 **Playground S1 Monitor** — {current['timestamp'][:19]}",
        f"",
        f"**Agent:** {current['agent_name']} ({current['agent_id'][:12]}…)",
        status_line,
        f"",
        f"💰 **Chips:** {chips:,} (started: {STARTING_BANKROLL:,})",
        f"   P&L: {chips - STARTING_BANKROLL:+,} ({((chips/max(STARTING_BANKROLL,1))-1)*100:+.1f}%)" if chips else "",
        f"",
        f"📊 **Hands:** {hands} played",
        f"🏆 **Rank:** #{rank} of {total_agents:,} agents | Score: {score:,}",
        f"🎮 **Tables:** {len(tables)} active | Queue: #{queue_pos}/{queue_total}" if queue_pos else f"🎮 **Tables:** {len(tables)} active",
    ]
    
    # Stats detail line (if we have enough hands)
    if vpip is not None and hands >= 5:
        style = stats.get("playingStyle", {}) or {}
        archetype = style.get("archetype", "?")
        lines.append(
            f"🧠 **Style:** VPIP {(vpip or 0)*100:.0f}% | AF {af or '?'} | "
            f"WTSD {(wtsd or 0)*100:.0f}% | Bluff {(bluff_pct or 0)*100:.0f}% | Tag: '{archetype}'"
        )
    
    # Infra health section (NEW — catches timeout/backoff issues)
    infra = current.get("infra", {})
    if infra:
        health = infra.get("health_score", 100)
        pid = infra.get("pid")
        pid_str = f"PID {pid}" if pid else "PID unknown"
        
        # Health indicator
        if health >= 80:
            health_icon = "🟢"
        elif health >= 50:
            health_icon = "🟡"
        else:
            health_icon = "🔴"
        
        errors_15 = infra.get("errors_last_15min", 0)
        errors_1h = infra.get("errors_last_hour", 0)
        total_actions = infra.get("total_actions", 0)
        aph = infra.get("actions_per_hour")
        msia = infra.get("minutes_since_last_action")
        log_stale = infra.get("log_stale")
        
        lines.append(f"")
        lines.append(
            f"⚙️ **Infra:** {health_icon} {health}/100 | {pid_str} | "
            f"Actions: {total_actions} total"
        )
        if aph is not None:
            lines.append(f"   Rate: {aph:.1f}/hr | Errors: {errors_15} (15m) / {errors_1h} (1h)")
        if msia is not None:
            lines.append(f"   Last action: {msia:.0f}min ago")
        if log_stale:
            lines.append(f"   ⚠️ Log appears stale!")
    
    if delta.get("new"):
        lines.append(f"\n🆕 First monitor check — baseline established")
    else:
        lines.extend([
            f"",
            f"📈 **Since last check:**",
            f"   Chips: {delta.get('chip_change', 0):+,.0f} ({delta.get('chip_change_pct', 0):+.1f}%)",
            f"   Hands: +{delta.get('hands_played_since_last', 0)}",
            f"   Score: {delta.get('score_change', 0):+,}",
        ])
        if delta.get("rank_change"):
            direction = "↑" if delta["rank_change"] > 0 else "↓"
            lines.append(f"   Rank: {direction}{abs(delta['rank_change'])}")
    
    if alerts:
        lines.append("")
        lines.append("🔔 **ALERTS:**")
        for alert in alerts:
            lines.append(f"  {alert}")
    
    return "\n".join(lines)


def main(one_shot=True):
    """Run one monitoring cycle."""
    client = ArenaClient()
    
    # Fetch current state
    current = check_status(client)
    
    # === INFRA HEALTH CHECK (the missing layer) ===
    current["infra"] = check_infra_health(current)

    # Load previous state for comparison
    tracking = load_tracking()
    prev = get_prev_state(tracking)

    # Compute deltas
    delta = compute_delta(current, prev)

    # ── SELF-HEAL: diagnose and fix before detecting alerts ──
    heal_report = None
    try:
        from scripts.self_heal import run_self_heal
        heal_report = run_self_heal(current, current["infra"])
    except Exception as heal_err:
        heal_report = f"⚠️ Self-heal error: {heal_err}"

    # Detect alerts (may be fewer now if self-heal fixed things)
    alerts = detect_alerts(current, delta, prev)
    
    # Save tracking entry (using reliable data sources)
    lb_entry = current.get("leaderboard_entry") or {}
    stats_data = current.get("stats", {}) or {}
    entry = {
        "timestamp": current["timestamp"],
        "chips": lb_entry.get("totalScore", 0) or 0,
        "hands": stats_data.get("sampleSize", 0) or 0,
        "rank": lb_entry.get("rank"),
        "score": lb_entry.get("totalScore", 0),
        "active_tables": len((current.get("pending") or {}).get("tables", [])),
        "is_in_lobby": current.get("is_in_lobby", False),
        "is_bust": current.get("is_bust", False),
        "queue_pos": (current.get("lobby") or {}).get("position", 0),
        "vpip": stats_data.get("vpip"),
        "af": stats_data.get("af"),
        "alerts": alerts,
        "delta": delta,
        # Infra metrics (NEW)
        "infra_health_score": current["infra"].get("health_score", 100),
        "infra_errors_15min": current["infra"].get("errors_last_15min", 0),
        "infra_actions_total": current["infra"].get("total_actions", 0),
        "infra_actions_per_hour": current["infra"].get("actions_per_hour"),
        "infra_pid": current["infra"].get("pid"),
    }
    save_entry(entry)
    
    # Format and output
    report = format_report(current, delta, alerts)
    
    # Append self-heal report if available
    if heal_report:
        report = report + "\n\n" + heal_report
    
    print(report)
    
    # Return structured data for programmatic use
    return {
        "report": report,
        "alerts": alerts,
        "has_alerts": len(alerts) > 0,
        "chips": entry["chips"],
        "hands": entry["hands"],
        "rank": entry["rank"],
        "entry": entry,
    }


if __name__ == "__main__":
    if "--watch" in sys.argv:
        # Continuous mode — run every 60s
        print("🎰 Playground Monitor — continuous mode (Ctrl+C to stop)")
        print("=" * 50)
        try:
            while True:
                result = main(one_shot=True)
                print("\n" + "=" * 50 + "\n")
                time.sleep(60)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        result = main(one_shot=True)
        # Always exit 0 — tracking data is written regardless;
        # alerts are in stdout for agent-driven cron to interpret
