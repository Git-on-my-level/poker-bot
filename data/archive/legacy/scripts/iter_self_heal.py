#!/usr/bin/env python3
"""Poker Bot Iteration Engine — Self-Healing & Meta-Tracking.

This is the FIRST script every cron run should execute. It:
1. Detects stale/broken state from crashed/interrupted runs
2. Auto-cleans orphaned processes and dangling state
3. Tracks engine health metrics (error rate, cycle time, iterations/hour)
4. Outputs actionable status so the cron agent knows what to do next

Exit codes:
  0 = clean, ready to go (or benchmark complete, ready to analyze)
  1 = healed (was broken, now fixed — caller should proceed)
  2 = bot still running (caller should do Phase 3 work while waiting)
  3 = top 10 reached (stop iterating)
  5 = unrecoverable error
"""

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"
CREDENTIALS_PATH = PROJECT_ROOT / ".arena-credentials"
STATE_PATH = PROJECT_ROOT / ".arena-poker-state"
HISTORY_PATH = PROJECT_ROOT / ".iteration-history.jsonl"
META_PATH = PROJECT_ROOT / ".iteration-meta.json"
ERROR_LOG_PATH = PROJECT_ROOT / ".iteration-errors.jsonl"

# Thresholds
MAX_STALE_AGE_HOURS = 3
MAX_BENCHMARK_HOURS = 2


def load_json(path: Path, default=None) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        log_error("corrupt_file", f"Corrupt JSON at {path.name}: {e}")
    return default or {}


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))


def log_error(error_type: str, message: str) -> None:
    entry = {
        "type": error_type,
        "message": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with open(ERROR_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def get_meta() -> dict:
    _defaults = {
        "total_runs": 0,
        "successful_runs": 0,
        "error_runs": 0,
        "healed_runs": 0,
        "consecutive_errors": 0,
        "last_run_at": None,
        "last_error_at": None,
        "last_error_type": None,
        "avg_cycle_minutes": None,
        "cycle_times": [],
        "iterations_last_24h": 0,
        "iterations_this_run": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    meta = load_json(META_PATH, _defaults)
    # Merge in any missing defaults (file may exist but lack keys)
    for k, v in _defaults.items():
        if k not in meta:
            meta[k] = v
    if len(meta.get("cycle_times", [])) > 20:
        meta["cycle_times"] = meta["cycle_times"][-20:]
    return meta


def save_meta(meta: dict) -> None:
    meta["last_run_at"] = datetime.now(timezone.utc).isoformat()
    save_json(META_PATH, meta)


def record_cycle_time(meta: dict, minutes: float) -> dict:
    meta["cycle_times"].append(minutes)
    if len(meta["cycle_times"]) > 20:
        meta["cycle_times"] = meta["cycle_times"][-20:]
    meta["avg_cycle_minutes"] = sum(meta["cycle_times"]) / len(meta["cycle_times"])
    return meta


def check_stale_state(tracking: dict) -> list[str]:
    issues = []
    current = tracking.get("current_iteration")
    if not current:
        return issues
    started_at = current.get("started_at", "")
    if started_at:
        try:
            start_time = datetime.fromisoformat(started_at)
            if start_time.tzinfo is None:
                start_time = start_time.replace(tzinfo=timezone.utc)
            age_hours = (datetime.now(timezone.utc) - start_time).total_seconds() / 3600
            if age_hours > MAX_STALE_AGE_HOURS:
                issues.append(f"stale_current_iteration: age={age_hours:.1f}h > {MAX_STALE_AGE_HOURS}h threshold")
        except (ValueError, TypeError):
            issues.append(f"stale_current_iteration: invalid started_at='{started_at}'")
    else:
        issues.append("stale_current_iteration: no started_at timestamp")
    return issues


def check_orphan_bot() -> list[str]:
    issues = []
    try:
        result = subprocess.run(
            ["pgrep", "-f", "bot.py.*arena"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            pids = result.stdout.strip().split("\n")
            issues.append(f"orphan_bot_processes: {len(pids)} process(es) found (PIDs: {', '.join(pids[:5])})")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return issues


def check_benchmark_status(tracking: dict) -> dict:
    current = tracking.get("current_iteration")
    if not current:
        return {"status": "no_current"}
    creds = load_json(CREDENTIALS_PATH)
    if not creds.get("apiKey"):
        return {"status": "no_credentials"}
    api_key = creds["apiKey"]
    agent_id = creds.get("agentId", current.get("agent_id", ""))
    url = (
        f"https://arena.dev.fun/api/arena/texas/benchmark/status"
        f"?competitionId=seed_poker_eval_s1&agentId={agent_id}"
    )
    try:
        result = subprocess.run(
            ["curl", "-s", "-H", f"x-arena-api-key: {api_key}", url],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode != 0:
            return {"status": "api_error", "detail": f"curl exit {result.returncode}"}
        data = json.loads(result.stdout)
        match_data = data.get("match", data)
        completed = match_data.get("completedHands", 0)
        status = match_data.get("status", "unknown")
        return {"status": status, "completed_hands": completed, "raw": data}
    except subprocess.TimeoutExpired:
        return {"status": "api_timeout"}
    except (json.JSONDecodeError, KeyError) as e:
        return {"status": "api_parse_error", "detail": str(e)}
    except Exception as e:
        return {"status": "api_exception", "detail": str(e)}


def heal_stale_state(tracking: dict) -> dict:
    current = tracking.get("current_iteration", {})
    iter_num = current.get("iteration", "?")
    agent_name = current.get("agent_name", "?")
    print(f"HEALING: Removing stale current_iteration #{iter_num} ({agent_name})")
    del tracking["current_iteration"]
    save_json(TRACKING_PATH, tracking)
    log_error("stale_state_healed",
              f"Removed stale iter #{iter_num} ({agent_name}), started_at={current.get('started_at')}")
    return tracking


def heal_orphan_bot(kill: bool = True) -> bool:
    try:
        result = subprocess.run(
            ["pkill", "-f", "bot.py.*arena"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            print(f"HEALING: Killed orphan bot.py processes")
            log_error("orphan_killed", "Killed orphan bot.py arena processes")
            return True
        else:
            print(f"HEALING: No orphan bot processes to kill")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def heal_all(tracking: dict) -> tuple[dict, int]:
    healed_any = False
    exit_code = 0
    stale_issues = check_stale_state(tracking)
    if stale_issues:
        for issue in stale_issues:
            print(f"DETECTED: {issue}")
        tracking = heal_stale_state(tracking)
        healed_any = True
        exit_code = 1
    orphan_issues = check_orphan_bot()
    if orphan_issues:
        for issue in orphan_issues:
            print(f"DETECTED: {issue}")
        heal_orphan_bot()
        healed_any = True
        exit_code = 1
    if CREDENTIALS_PATH.exists() and not tracking.get("current_iteration"):
        cred_age = CREDENTIALS_PATH.stat().st_mtime
        age_hours = (time.time() - cred_age) / 3600
        if age_hours > 1:
            print(f"DETECTED: orphaned credentials (age={age_hours:.1f}h) without current_iteration")
            log_error("orphaned_credentials",
                      f"Creds exist without current_iteration, age={age_hours:.1f}h")
            tracking["needs_analysis"] = True
            save_json(TRACKING_PATH, tracking)
            healed_any = True
            exit_code = 1
    return tracking, exit_code


def update_meta_on_success(meta: dict) -> dict:
    meta["total_runs"] += 1
    meta["successful_runs"] += 1
    meta["consecutive_errors"] = 0
    meta["iterations_this_run"] += 1
    save_meta(meta)
    return meta


def update_meta_on_error(meta: dict, error_type: str = "unknown") -> dict:
    meta["total_runs"] += 1
    meta["error_runs"] += 1
    meta["consecutive_errors"] += 1
    meta["last_error_at"] = datetime.now(timezone.utc).isoformat()
    meta["last_error_type"] = error_type
    save_meta(meta)
    return meta


def update_meta_on_heal(meta: dict) -> dict:
    meta["total_runs"] += 1
    meta["healed_runs"] += 1
    save_meta(meta)
    return meta


def get_recent_error_summary(limit: int = 10) -> list[dict]:
    errors = []
    if not ERROR_LOG_PATH.exists():
        return errors
    try:
        lines = ERROR_LOG_PATH.read_text().strip().split("\n")
        for line in lines[-limit:]:
            if line.strip():
                errors.append(json.loads(line))
    except (json.JSONDecodeError, OSError):
        pass
    return errors


def print_health_report(meta: dict) -> None:
    total = meta.get("total_runs", 0)
    success = meta.get("successful_runs", 0)
    errors = meta.get("error_runs", 0)
    healed = meta.get("healed_runs", 0)
    consec_err = meta.get("consecutive_errors", 0)
    avg_cycle = meta.get("avg_cycle_minutes")
    print("\n═══ ENGINE HEALTH REPORT ═══")
    print(f"  Total runs: {total} | ✅ {success} | ❌ {errors} | 🔧 {healed}")
    if total > 0:
        pct = success / total * 100
        print(f"  Success rate: {pct:.0%}")
    print(f"  Consecutive errors: {consec_err}")
    if avg_cycle:
        print(f"  Avg cycle time: {avg_cycle:.0f} min")
    print(f"  Iterations this session: {meta.get('iterations_this_run', 0)}")
    recent_errors = get_recent_error_summary(5)
    if recent_errors:
        error_types = [e["type"] for e in recent_errors]
        counts = Counter(error_types)
        top_error = counts.most_common(1)[0]
        print(f"  Top error: '{top_error[0]}' ({top_error[1]}x recent)")
    print("═══════════════════════════\n")


def main():
    tracking = load_json(TRACKING_PATH, {
        "iteration": 0,
        "best_score": 265.78,
        "best_agent": "Titan Cobra",
        "best_agent_id": "cmpzm3rgsiahj3b3k6eru01xq",
        "top_10_cutoff": 506.0,
    })
    meta = get_meta()
    meta["total_runs"] += 1
    if tracking.get("best_score", 0) >= tracking.get("top_10_cutoff", 999):
        print(f"🏆 TOP 10 ACHIEVED: {tracking['best_score']:.1f} >= {tracking['top_10_cutoff']:.1f}")
        print("STOP_ITERATING")
        save_meta(meta)
        return 3
    print("🔍 SELF-HEAL CHECK...")
    tracking, heal_exit = heal_all(tracking)
    if heal_exit == 1:
        meta = update_meta_on_heal(meta)
        print("✅ HEALED — State cleaned up, ready to proceed")
        save_meta(meta)
        print_health_report(meta)
        return 1
    current = tracking.get("current_iteration")
    if current:
        print(f"📊 Benchmark in progress: iter #{current.get('iteration', '?')} ({current.get('agent_name', '?')})")
        bench_status = check_benchmark_status(tracking)
        status = bench_status.get("status", "unknown")
        if status in ("completed", "finished", "COMPLETE"):
            print(f"✅ BENCHMARK COMPLETE — ready for analysis")
            print(f"   Hands: {bench_status.get('completed_hands', '?')}")
            meta = update_meta_on_success(meta)
            save_meta(meta)
            print_health_report(meta)
            return 0
        elif status in ("running", "in_progress", "RUNNING", "IN_PROGRESS"):
            completed = bench_status.get('completed_hands', 0)
            print(f"⏳ BENCHMARK STILL RUNNING ({completed} hands done)")
            print("   → Do Phase 3 work (introspect, optimize) while waiting")
            save_meta(meta)
            print_health_report(meta)
            return 2
        elif status == "no_credentials":
            print("❌ No credentials found — state may be corrupted")
            tracking = heal_stale_state(tracking)
            meta = update_meta_on_heal(meta)
            save_meta(meta)
            return 1
        elif status in ("api_error", "api_timeout", "api_parse_error"):
            detail = bench_status.get("detail", "")
            print(f"⚠️ API check failed: {detail}")
            log_error("api_check_failed", f"Benchmark status check failed: {detail}")
            meta = update_meta_on_error(meta, f"api_{status}")
            save_meta(meta)
            print_health_report(meta)
            return 0
        else:
            print(f"❓ Unknown benchmark status: {status}")
            print(f"   Raw: {json.dumps(bench_status)[:200]}")
            if status in ("error", "failed", "FAILED", "ERROR", "403", "404"):
                print("   Treating as stale — healing...")
                tracking = heal_stale_state(tracking)
                meta = update_meta_on_heal(meta)
                save_meta(meta)
                return 1
            save_meta(meta)
            return 2
    else:
        print("✅ IDLE — No benchmark in progress, ready to register new agent")
        meta = update_meta_on_success(meta)
        save_meta(meta)
        print_health_report(meta)
        return 0


if __name__ == "__main__":
    sys.exit(main())
