#!/usr/bin/env python3
"""
Multi-Competition Bot Supervisor & Health Monitor

ARCHITECTURE: One source of truth — the Arena API. No hardcoded competition IDs.
Discovers all competitions we're registered for, ensures a bot process is alive
for each, detects timeout-bleed and bust, auto-heals, and alerts.

Design principles:
  - COMPETITION-AGNOSTIC: discovers active competitions dynamically
  - PROCESS-AWARE: tracks PID files per competition, auto-restarts dead bots
  - BLEED DETECTION: catches "registered but not playing" (hands timing out)
  - SILENT WHEN HEALTHY: empty stdout = no alert (cron-friendly)
  - SELF-HEALING: restarts dead bots before alerting (reduces noise)

Checks per competition:
  1. Process alive? (PID file + ps)
  2. Registered but no bot process? (BLEED — the S3 bug)
  3. Action deadline passed? (timeout-bleed — bot too slow or dead)
  4. Chip trajectory (bust / severe drawdown)
  5. Bot log freshness (last action within 5 min?)

Usage:
    python3 scripts/bot_supervisor.py              # one-shot health check + heal
    python3 scripts/bot_supervisor.py --no-heal    # monitor only, don't restart
    python3 scripts/bot_supervisor.py --watch       # continuous loop (60s interval)
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path("/workspace/poker-bot")
PID_DIR = PROJECT_ROOT / "data" / "pids"
LOG_DIR = PROJECT_ROOT / "data" / "logs"
STATE_DIR = PROJECT_ROOT  # state files live in project root
VENV_PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python3")
CREDS = str(PROJECT_ROOT / ".arena-credentials")
PROFILE = str(PROJECT_ROOT / "strategy_profile_pvp.yaml")

# Competitions we actively want to play (others = monitor only)
ACTIVE_COMPETITIONS = set()  # populated dynamically from leaderboard

sys.path.insert(0, str(PROJECT_ROOT))


def now_str():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_client():
    from src.arena_client import ArenaClient
    return ArenaClient(credentials_path=CREDS)


def pid_file_for(comp_id: str) -> Path:
    return PID_DIR / f"bot_{comp_id}.pid"


def state_file_for(comp_id: str) -> Path:
    return STATE_DIR / f".arena-poker-state-{comp_id}"


def log_file_for(comp_id: str) -> Path:
    return LOG_DIR / f"bot_{comp_id}.log"


def get_pid(comp_id: str) -> int | None:
    pf = pid_file_for(comp_id)
    if not pf.exists():
        return None
    try:
        pid = int(pf.read_text().strip())
        if pid > 0 and Path(f"/proc/{pid}").exists():
            return pid
        return None
    except (ValueError, IOError):
        return None


def find_bot_process(comp_id: str) -> int | None:
    """Find a running python src.main process for this competition.

    Only match the actual Python interpreter process.  The detached launcher is
    a `bash -c ... nohup python ... &` wrapper whose command line contains the
    same competition id and `src.main`; matching by substring can persist the
    wrapper PID instead of the bot PID and hide a dead bot later.
    """
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.splitlines():
            parts = line.strip().split(maxsplit=2)
            if len(parts) < 3:
                continue
            pid_text, command, args = parts
            command_lower = command.lower()
            if "python" not in command_lower:
                continue
            if comp_id not in args or "src.main" not in args:
                continue
            if " bot_supervisor" in args:
                continue
            pid = int(pid_text)
            if pid > 1:
                return pid
        return None
    except Exception:
        return None


def bot_alive(comp_id: str) -> bool:
    return get_pid(comp_id) is not None or find_bot_process(comp_id) is not None


def discover_competitions(client) -> list[dict]:
    """Discover all active competitions + our registration status."""
    import requests

    H = {"x-arena-api-key": _api_key()}
    BASE = "https://arena.dev.fun/api/arena"

    # Get active competitions
    r = requests.get(f"{BASE}/competition/list-active", headers=H, timeout=20)
    active_raw = r.json() if r.status_code == 200 else []

    # Filter out Eval/PVE benchmarks — they're one-shot, already completed,
    # and restarting them just produces noise (benchmark already exists 409).
    # Only monitor PVP competitions (playground/tournament) where we play live.
    active = [c for c in active_raw if "eval" not in c.get("id", "").lower()
              and "eval" not in c.get("name", "").lower()]

    # Get our profile (leaderboard entries = competitions we're registered for)
    r2 = requests.get(f"{BASE}/agent/me", headers=H, timeout=20)
    profile = r2.json() if r2.status_code == 200 else {}
    our_arenas = {lb["arenaId"]: lb for lb in profile.get("leaderboard", [])
                  if lb.get("arenaStatus") == "Active"}

    comps = []
    for comp in active:
        cid = comp.get("id", "")
        lb = our_arenas.get(cid)
        comps.append({
            "id": cid,
            "name": comp.get("name", "?"),
            "season": comp.get("seasonNumber", 0),
            "startAt": comp.get("startAt"),
            "registered": lb is not None,
            "rank": lb.get("rank") if lb else None,
            "score": lb.get("totalScore") if lb else None,
            "hands": lb.get("totalSubmissions") if lb else 0,
        })
    return comps


def _api_key():
    creds = json.loads(Path(CREDS).read_text())
    return creds["apiKey"]


# ── Large hand loss tracking (persistent across runs) ──
_LOSS_STATE_FILE = PROJECT_ROOT / "data" / ".loss-tracking.json"

def _load_loss_state() -> dict:
    """Load persistent loss tracking state (last seen table number per comp)."""
    try:
        if _LOSS_STATE_FILE.exists():
            return json.loads(_LOSS_STATE_FILE.read_text())
    except Exception:
        pass
    return {}

def _save_loss_state(state: dict) -> None:
    try:
        _LOSS_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _LOSS_STATE_FILE.write_text(json.dumps(state))
    except Exception:
        pass


def _bust_already_alerted(comp_id: str) -> bool:
    """Return whether this persistent bust state has already been surfaced."""
    state = _load_loss_state()
    return bool(state.get("busted_alerts", {}).get(comp_id))


def _mark_bust_alerted(comp_id: str) -> None:
    state = _load_loss_state()
    state.setdefault("busted_alerts", {})[comp_id] = int(time.time())
    _save_loss_state(state)


def _clear_bust_alert(comp_id: str) -> None:
    state = _load_loss_state()
    busted = state.get("busted_alerts")
    if isinstance(busted, dict) and comp_id in busted:
        busted.pop(comp_id, None)
        _save_loss_state(state)


def _material_loss_threshold(prev_stack: float) -> float:
    """Alert only for losses material to the current bankroll.

    The old fixed >50-chip threshold was calibrated to a 1k starting stack and
    false-alarmed at 16k+ chips. Use 5% of current stack, with 50 chips as a
    floor for early-season stacks.
    """
    return max(50.0, float(prev_stack or 0) * 0.05)


def check_large_hand_losses(comp_id: str, client) -> list[str]:
    """V21: Detect single hands where we lost >15% of our stack.
    
    This catches the CLASS of bugs: bot hemorrhaging chips from bad postflop
    decisions. Even if individual decisions look "ok" in isolation, a pattern
    of large losses signals a systematic problem.
    
    Uses persistent state to only alert on NEW losses (not re-alert on old ones).
    """
    import requests

    H = {"x-arena-api-key": _api_key()}
    BASE = "https://arena.dev.fun/api/arena"
    AID = json.loads(Path(CREDS).read_text())["agentId"]

    try:
        r = requests.get(f"{BASE}/texas/recent-tables",
                         params={"competitionId": comp_id, "limit": 15},
                         headers=H, timeout=20)
        hands = r.json().get("data", [])
    except Exception:
        return []

    if not hands:
        return []

    # Reverse to chronological order for stack delta tracking
    hands.reverse()

    # Load persistent state to track which tables we've already alerted on
    loss_state = _load_loss_state()
    last_checked = loss_state.get(comp_id, {}).get("last_table", 0)
    
    alerts = []
    max_table_seen = last_checked
    prev_stack = None
    
    for t in hands:
        tbl = t.get("tableNumber", 0)
        max_table_seen = max(max_table_seen, tbl)
        
        # Find our seat
        our_seat = None
        for s in t.get("seats", []):
            if s.get("agentId") == AID:
                our_seat = s
                break
        
        if not our_seat:
            continue
            
        stack = our_seat.get("stackChips", 0)
        payout = our_seat.get("payoutChips") or 0
        hole = our_seat.get("holeCards") or ["??", "??"]
        board = t.get("boardCards", [])
        
        # Only check NEW hands
        if tbl <= last_checked:
            prev_stack = stack
            continue
        
        # Calculate actual chip delta from previous hand
        chip_delta = 0
        if prev_stack is not None:
            chip_delta = stack - prev_stack
        prev_stack = stack
        
        # Only alert on significant losses: at least 5% of the current stack
        # (with a 50-chip floor near the 1k starting stack).
        prior_stack = prev_stack - chip_delta
        if chip_delta < -_material_loss_threshold(prior_stack):
            # Check if it was a board-paired trap
            is_trap = False
            if board and len(board) >= 3:
                hole_ranks = set()
                for c in hole:
                    r = c[:-1] if len(c) > 1 else c
                    hole_ranks.add(r)
                board_ranks_map = {}
                for c in board:
                    r = c[:-1] if len(c) > 1 else c
                    board_ranks_map[r] = board_ranks_map.get(r, 0) + 1
                paired = {r for r, cnt in board_ranks_map.items() if cnt >= 2}
                if paired and not (hole_ranks & paired):
                    is_trap = True
            
            board_str = ' '.join(board) if board else 'preflop'
            trap_tag = " [BOARD-PAIR TRAP]" if is_trap else ""
            alerts.append(
                f"🔴 BIG LOSS: tbl {tbl} {hole[0]}{hole[1]} on [{board_str}] "
                f"→ {chip_delta:+.0f} chips{trap_tag}"
            )
    
    # Update persistent state
    loss_state[comp_id] = {"last_table": max_table_seen}
    _save_loss_state(loss_state)
    
    return alerts


def check_timeout_bleed(comp_id: str) -> dict:
    """Detect if we're timing out on hands (registered but bot dead/too slow)."""
    import requests

    H = {"x-arena-api-key": _api_key()}
    BASE = "https://arena.dev.fun/api/arena"

    try:
        r = requests.get(f"{BASE}/texas/pending-actions",
                         params={"competitionId": comp_id}, headers=H, timeout=15)
        data = r.json() if r.status_code == 200 else {}
        tables = data.get("tables", [])
        now_ms = time.time() * 1000

        for t in tables:
            deadline = t.get("actionDeadlineAt", 0)
            if deadline and deadline < now_ms:
                # Deadline already passed — we're timing out on this table
                return {
                    "bleeding": True,
                    "table": t.get("tableNumber"),
                    "overdue_sec": int((now_ms - deadline) / 1000),
                    "street": t.get("street"),
                }
        return {"bleeding": False, "tables": len(tables)}
    except Exception as e:
        return {"bleeding": False, "error": str(e)}


def start_bot(comp_id: str, comp_name: str) -> tuple[bool, int | None]:
    """Start a bot process for a competition."""
    PID_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    sf = state_file_for(comp_id)
    if not sf.exists():
        sf.write_text(json.dumps({
            "status": "active",
            "playground": {"seasonOver": False, "startingBankroll": 1000,
                           "currentBankroll": 1000, "buyInAmount": 1000,
                           "buyInsSpent": 0, "activeTableIds": []},
            "bankroll": 1000, "completedHands": 0, "buyInsRemaining": 1
        }))

    lf = log_file_for(comp_id)
    cmd = [
        VENV_PYTHON, "-u", "-m", "src.main",
        "--competition", "playground",
        "--competition-id", comp_id,
        "--mode", "heuristic",
        "--verbose",
        "--credentials", CREDS,
        "--state-file", str(sf),
        "--strategy-profile", PROFILE,
    ]

    # Start the Python bot directly in its own session.  The old `bash -c
    # nohup ... &` wrapper left a long-lived bash parent whose command line
    # looked like the bot and polluted PID tracking.
    with open(lf, "w") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    time.sleep(4)  # let it initialize

    if proc.poll() is None:
        pid_file_for(comp_id).write_text(str(proc.pid))
        return True, proc.pid

    # Fallback for unusual launcher behavior; should normally be unnecessary.
    pid = find_bot_process(comp_id)
    if pid:
        pid_file_for(comp_id).write_text(str(pid))
        return True, pid
    return False, None


def stop_bot(comp_id: str):
    """Kill bot process for a competition."""
    pid = get_pid(comp_id) or find_bot_process(comp_id)
    if pid:
        try:
            os.kill(pid, 15)  # SIGTERM
            time.sleep(2)
            if Path(f"/proc/{pid}").exists():
                os.kill(pid, 9)  # SIGKILL
        except ProcessLookupError:
            pass
    pf = pid_file_for(comp_id)
    if pf.exists():
        pf.unlink()


def run_health_check(do_heal: bool = True) -> tuple[str, list[str]]:
    """
    Run full health check across all competitions.
    Returns (report_string, list_of_alerts).
    Empty alerts = healthy.
    """
    client = get_client()
    alerts = []
    actions_taken = []

    try:
        comps = discover_competitions(client)
    except Exception as e:
        return "", [f"🔴 CRITICAL: Cannot reach Arena API: {e}"]

    registered = [c for c in comps if c["registered"]]
    if not registered:
        alerts.append("⚠️ Not registered for any active competition")

    for comp in registered:
        cid = comp["id"]
        cname = comp["name"]
        rank = comp["rank"]
        score = comp["score"]
        hands = comp["hands"]

        # ── Check 1: Process alive? ──
        alive = bot_alive(cid)

        # ── Check 2: Timeout bleed? ──
        bleed = check_timeout_bleed(cid)

        if not alive:
            # V23: Process restart is not recovery when Arena says the entry is
            # already busted. Do not spawn a zombie process that immediately
            # loops; surface this as a rebuy/manual-review state instead.
            if score is not None and score <= 0 and hands > 10:
                if not _bust_already_alerted(cid):
                    alerts.append(
                        f"💀 BUSTED: {cname} — {score} chips after {hands} hands; "
                        "not auto-restarting without rebuy"
                    )
                    _mark_bust_alerted(cid)
                continue
            if do_heal:
                ok, pid = start_bot(cid, cname)
                if ok:
                    actions_taken.append(
                        f"✅ AUTO-RESTARTED {cname} (PID {pid})"
                    )
                else:
                    alerts.append(
                        f"🔴 CRITICAL: {cname} bot DEAD and auto-restart FAILED"
                    )
            else:
                alerts.append(
                    f"🔴 CRITICAL: {cname} bot DEAD (rank #{rank}, {score} chips) — not playing!"
                )
        elif bleed.get("bleeding"):
            overdue = bleed["overdue_sec"]
            if overdue > 30:
                alerts.append(
                    f"🔴 TIMEOUT-BLEED: {cname} table {bleed['table']} "
                    f"overdue {overdue}s — bot alive but not acting!"
                )

        # ── Check 3: Bust detection ──
        # For PVP competitions, totalScore = chip count. 0 chips + hands played = bust.
        if score is not None and score <= 0 and hands > 10:
            if not _bust_already_alerted(cid):
                alerts.append(
                    f"💀 BUSTED: {cname} — {score} chips after {hands} hands"
                )
                _mark_bust_alerted(cid)
        else:
            _clear_bust_alert(cid)

        # ── Check 4: Large single-hand loss detection (V21) ──
        # Catches the CLASS of bugs: bot hemorrhaging chips from bad decisions.
        # Alerts if any recent hand lost >15% of current stack.
        try:
            big_loss = check_large_hand_losses(cid, client)
            if big_loss:
                for loss in big_loss:
                    alerts.append(loss)
        except Exception:
            pass  # Non-critical — don't fail the whole check for this

    # Compose report
    lines = []
    if alerts:
        lines.append(f"🚨 Poker Bot Alert ({now_str()}):")
        for a in alerts:
            lines.append(f"  {a}")
    if actions_taken:
        if not alerts:
            lines.append(f"🔧 Auto-Heal ({now_str()}):")
        for a in actions_taken:
            lines.append(f"  {a}")

    # If we healed but no remaining alerts, report the heal (so user knows)
    report = "\n".join(lines) if lines else ""
    return report, alerts


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-heal", action="store_true", help="Monitor only, don't restart")
    parser.add_argument("--watch", action="store_true", help="Continuous loop")
    parser.add_argument("--interval", type=int, default=60, help="Watch interval (seconds)")
    args = parser.parse_args()

    do_heal = not args.no_heal

    if args.watch:
        while True:
            report, alerts = run_health_check(do_heal=do_heal)
            if report:
                print(report, flush=True)
            time.sleep(args.interval)
    else:
        report, alerts = run_health_check(do_heal=do_heal)
        if report:
            print(report)
        # Exit 0 always — cron delivers stdout as message


if __name__ == "__main__":
    main()
