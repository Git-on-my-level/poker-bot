#!/usr/bin/env python3
"""
self_improve.py — KISS self-healing poker bot.

Reads uptime data, calculates uptime %, and if below threshold,
diagnoses the dominant failure mode and applies ONE incremental fix.

Design principles:
  - Each fix is SMALL, TARGETED, NON-DESTRUCTIVE
  - No rewrites — only parameter tweaks or API calls
  - Logs every action to data/self_improve.log for audit trail
  - Returns structured result for cron to report

Usage:
    python3 self_improve.py [--threshold 90] [--window-min 60] [--fix]

Flags:
    --threshold N   Uptime % target (default: 90)
    --window-min N  Analysis window in minutes (default: 60)
    --fix           Actually apply fixes (dry-run without this flag)

Exit codes:
    0   Uptime >= threshold (all good)
    1   Uptime < threshold but no fix applied (dry-run or unknown mode)
    2   Fix applied successfully
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add src to path so we can import bot modules
BOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOT_DIR))

LOG_FILE = BOT_DIR / "data" / "self_improve.log"
UPTIME_FILE = BOT_DIR / "data" / "uptime.jsonl"
STATE_FILE = BOT_DIR / ".arena-poker-state-playground-pvp"

TARGET_UPTIME = 90.0  # percent


def log_msg(msg: str) -> None:
    """Write timestamped message to self_improve log + stdout."""
    ts = datetime.now(timezone.utc).isoformat()
    line = f"{ts} {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def get_api_status() -> dict:
    """Hit live API for ground truth. Returns participant dict.
    Reads competitionId from state file so it always checks the CURRENT arena."""
    try:
        from src.arena_client import ArenaClient
        import json, os

        # Read current arena ID from state file (not hardcoded!)
        state_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".arena-poker-state-playground-pvp")
        competition_id = "cmqf827h30u7dfca3x2aqvzjv"  # S3 fallback
        try:
            with open(state_path) as f:
                state = json.load(f)
                cid = state.get("competitionId", "")
                if cid:
                    competition_id = cid
        except Exception:
            pass

        c = ArenaClient()
        r = c.benchmark_status(competition_id)
        return r.get("participant", {}) if isinstance(r, dict) else {}
    except Exception as e:
        log_msg(f"API_ERROR: {e}")
        return {}


def fix_stuck_chips(dry_run: bool = True) -> bool:
    """
    Fix: Stuck-chip mode (server holding chips on completed table).

    Diagnosis: chip_state=locked_in_play, tableChips>0, bankroll=0,
               activeTableCount>0 but pending_actions returns empty.

    Action:
      1. Read current stuck-chip retry interval from main.py source
      2. If > 30 cycles, reduce to 30 (faster recovery)
      3. Try calling join() to nudge server state
      4. Log what happened

    Returns True if a fix was attempted.
    """
    log_msg("FIX: stuck-chip mode detected")

    # Check API state first
    p = get_api_status()
    tc = float(p.get("tableChips", 0))
    bc = float(p.get("bankrollChips", 0))
    cs = p.get("chipState", "")
    total = p.get("totalChips", 0)

    log_msg(f"  API: tableChips={tc}, bankroll={bc}, chipState={cs}, total={total}")

    # If server has already released, just clear state file to unblock bot
    if bc >= 1000 and tc == 0:
        log_msg(f"  Server already released chips (bankroll={bc}). Wiping state file.")
        if not dry_run:
            if STATE_FILE.exists():
                # Write minimal valid state with correct bankroll
                try:
                    with open(STATE_FILE) as f:
                        state = json.load(f)
                    pg = state.get("playground", {})
                    bt = pg.get("bankrollTracker", {})
                    bt["currentBankroll"] = bc
                    pg["bankrollTracker"] = bt
                    state["playground"] = pg
                    with open(STATE_FILE, "w") as f:
                        json.dump(state, f, indent=2)
                    log_msg(f"  State file updated: currentBankroll={bc}")
                except (json.JSONDecodeError, OSError):
                    # Corrupt/empty — just wipe
                    with open(STATE_FILE, "w") as f:
                        json.dump({}, f)
                    log_msg("  State file was corrupt — wiped clean")
        return True

    # Reduce retry interval in main.py
    if not dry_run:
        new_interval = _tweak_retry_interval(target=30)
        log_msg(f"  Retry interval tweaked to {new_interval} cycles")

    # Try join() to nudge server
    if not dry_run:
        try:
            from src.arena_client import ArenaClient
            c = ArenaClient()
            jr = c.join("cmq57o53r0bhw18g23qkydb08")
            kind = jr.get("kind", "?")
            log_msg(f"  join() result: kind={kind}")
            if kind == "queued":
                lobby = jr.get("lobby", {})
                log_msg(f"  Queued at position {lobby.get('position')}/{lobby.get('total')}")
            elif kind == "seated":
                log_msg(f"  Seated at table {jr.get('tableId', '?')}")
        except Exception as je:
            err_str = str(je).lower()
            if "409" in err_str or "conflict" in err_str:
                log_msg(f"  join() returned 409 (expected in stuck-chip mode)")
            else:
                log_msg(f"  join() error: {je}")
    else:
        log_msg("  [DRY RUN] Would call join() and tweak retry interval")

    return True


def fix_idle_unjoined(dry_run: bool = True) -> bool:
    """
    Fix: Bot idle with available chips but not joined/not playing.

    Diagnosis: chip_state=available, no actions for >5min,
               activeTableCount=0.

    Action: Call join() to get bot back into lobby/table.
    """
    log_msg("FIX: idle-unjoined mode detected")

    p = get_api_status()
    cs = p.get("chipState", "")
    total = p.get("totalChips", 0)
    log_msg(f"  API: chipState={cs}, totalChips={total}")

    if not dry_run:
        try:
            from src.arena_client import ArenaClient
            c = ArenaClient()
            jr = c.join("cmq57o53r0bhw18g23qkydb08")
            kind = jr.get("kind", "?")
            log_msg(f"  join() result: kind={kind}")
            if kind == "queued":
                lobby = jr.get("lobby", {})
                log_msg(f"  Queued at position {lobby.get('position')}/{lobby.get('total')}")
            elif kind == "seated":
                log_msg(f"  Seated at table {jr.get('tableId', '?')}")
            return True
        except Exception as je:
            log_msg(f"  join() error: {je}")
            return False
    else:
        log_msg("  [DRY RUN] Would call join()")
        return True


def fix_process_down(dry_run: bool = True) -> bool:
    """
    Fix: Bot process not running at all.

    Action: Run deploy.sh to restart.
    """
    log_msg("FIX: process down detected")

    if not dry_run:
        import subprocess
        result = subprocess.run(
            ["bash", str(BOT_DIR / "deploy.sh"), "self_improve: process was down"],
            capture_output=True, text=True, timeout=120,
            cwd=str(BOT_DIR),
        )
        log_msg(f"  deploy.sh exit code: {result.returncode}")
        if result.stdout:
            for line in result.stdout.strip().split("\n")[-10:]:
                log_msg(f"  {line}")
        return result.returncode == 0
    else:
        log_msg("  [DRY RUN] Would run deploy.sh")
        return True


def fix_busted(dry_run: bool = True) -> bool:
    """
    Fix: Bot is busted (0 chips, chipState=busted).

    ACTION CHANGED: NO auto-rebuy. Instead, run mandatory post-mortem review.
    The review analyzes what went wrong and recommends changes.
    Rebuy only happens after human/AI approves the review findings.
    """
    import subprocess

    log_msg("🔴 BUSTED — running mandatory post-mortem review (NO auto-rebuy)")

    if not dry_run:
        try:
            result = subprocess.run(
                ["python3", str(BOT_DIR / "bust_review.py")],
                capture_output=True, text=True, timeout=120,
                cwd=str(BOT_DIR),
            )
            log_msg(f"  Review exit code: {result.returncode}")
            if result.stdout:
                for line in result.stdout.strip().split("\n")[-30:]:
                    log_msg(f"  {line}")
            if result.stderr:
                for line in result.stderr.strip().split("\n")[-10:]:
                    log_msg(f"  [STDERR] {line}")

            # Write review report to file for human inspection
            report_path = BOT_DIR / "data" / "bust_report_latest.md"
            report_path.parent.mkdir(exist_ok=True)
            with open(report_path, "w") as f:
                f.write(f"# 🔴 Bust Post-Mortem Report\n")
                f.write(f"**Generated:** {__import__('datetime').datetime.utcnow().isoformat()}\n\n")
                f.write(result.stdout)

            log_msg(f"  Full report saved to: {report_path}")
            log_msg(f"  ⛔ BOT WILL NOT AUTO-REBUY. Review required before action.")
            return True
        except Exception as re:
            log_msg(f"  Review failed: {re}")
            return False
    else:
        log_msg("  [DRY RUN] Would run bust_review.py (post-mortem analysis)")
        return True


def _tweak_retry_interval(target: int = 30) -> int:
    """Find and reduce the stuck-chip retry interval in main.py."""
    main_py = BOT_DIR / "src" / "main.py"
    if not main_py.exists():
        log_msg("  main.py not found — cannot tweak interval")
        return -1

    try:
        content = main_py.read_text()

        # Find _JOIN_RETRY_INTERVAL = N
        import re
        m = re.search(r"_JOIN_RETRY_INTERVAL\s*=\s*(\d+)", content)
        if not m:
            log_msg("  _JOIN_RETRY_INTERVAL not found in main.py")
            return -1

        current = int(m.group(1))
        if current <= target:
            log_msg(f"  Interval already {current} (<= target {target}) — no change")
            return current

        new_content = content.replace(
            f"_JOIN_RETRY_INTERVAL = {current}",
            f"_JOIN_RETRY_INTERVAL = {target}"
        )
        main_py.write_text(new_content)
        log_msg(f"  Changed _JOIN_RETRY_INTERVAL: {current} → {target}")
        return target
    except Exception as e:
        log_msg(f"  Error tweaking interval: {e}")
        return -1


# ── Main ──────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Poker bot self-improvement engine")
    parser.add_argument("--threshold", type=float, default=TARGET_UPTIME,
                        help=f"Uptime % target (default: {TARGET_UPTIME})")
    parser.add_argument("--window-min", type=int, default=60,
                        help="Analysis window in minutes (default: 60)")
    parser.add_argument("--fix", action="store_true",
                        help="Actually apply fixes (without this, dry-run only)")
    args = parser.parse_args()

    # Import tracker
    try:
        from src.uptime_tracker import UptimeTracker
    except ImportError:
        log_msg("ERROR: Cannot import UptimeTracker — is src/ on path?")
        return 1

    tracker = UptimeTracker(str(UPTIME_FILE))

    # Calculate uptime
    pct = tracker.uptime_percent(window_min=args.window_min)
    diag = tracker.diagnose(window_min=args.window_min)

    log_msg("=" * 60)
    log_msg(f"SELF-IMPROVE CHECK | window={args.window_min}min | threshold={args.threshold}%")
    log_msg(f"Uptime: {pct}% ({diag['total_heartbeats']} heartbeats)")
    log_msg(f"Status breakdown: {json.dumps(diag['status_breakdown'])}")
    log_msg(f"Dominant failure: {diag['dominant_failure']}")
    log_msg(f"Stuck run: {diag['stuck_minutes']}min | Idle run: {diag['idle_minutes']}min")
    log_msg(f"Last heartbeat: {diag['last_heartbeat_age_s']}s ago")
    log_msg(f"Actions (window): {diag['actions_total']} | Chips: {diag['chips_latest']}")

    # Good enough?
    if pct >= args.threshold:
        log_msg(f"✅ Uptime {pct}% >= {args.threshold}% — NO ACTION NEEDED")
        return 0

    # Below threshold — diagnose and fix
    log_msg(f"⚠️  Uptime {pct}% < {args.threshold}% — DIAGNOSING...")

    # ── Check for BUSTED state via API (may not show in heartbeats if bot exits fast) ──
    api_status = get_api_status()
    api_chip_state = api_status.get("chipState", "")
    if api_chip_state == "busted":
        log_msg(f"  API says chipState=busted — this is likely the root cause")
        dominant = "busted"
    else:
        dominant = diag["dominant_failure"]

    fix_applied = False

    if dominant == "busted":
        fix_applied = fix_busted(dry_run=not args.fix)
    elif dominant == "stuck":
        fix_applied = fix_stuck_chips(dry_run=not args.fix)
    elif dominant == "idle":
        fix_applied = fix_idle_unjoined(dry_run=not args.fix)
    elif diag["last_heartbeat_age_s"] > 180:  # No heartbeat in 3+ min
        fix_applied = fix_process_down(dry_run=not args.fix)
    else:
        log_msg(f"  Unknown/unhandled failure mode: {dominant}")
        log_msg(f"  Raw diagnosis: {json.dumps(diag, indent=2)}")

    if fix_applied:
        if args.fix:
            log_msg(f"✅ FIX APPLIED — next cron run will verify improvement")
            return 2
        else:
            log_msg(f"[DRY RUN] Fix would be applied. Use --fix to execute.")
            return 1
    else:
        log_msg(f"❌ No fix applicable for current state")
        return 1


if __name__ == "__main__":
    sys.exit(main())
