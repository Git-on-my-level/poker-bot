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
import re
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

# One canonical runtime strategy profile for every auto-heal entrypoint.
# Override only for controlled experiments, never by editing script literals.
PROFILE = os.environ.get(
    "POKER_BOT_STRATEGY_PROFILE",
    str(PROJECT_ROOT / "strategy_profile_pvp_v4.yaml"),
)

# Competitions we actively want to play (others = monitor only)
ACTIVE_COMPETITIONS = set()  # populated dynamically from leaderboard

sys.path.insert(0, str(PROJECT_ROOT))

from src.tournament_circuit_breaker import DEFAULT_HALT_DIR, is_halted, is_tournament

HALT_DIR = DEFAULT_HALT_DIR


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


def check_api_degradation(comp_id: str, tail_lines: int = 400) -> dict:
    """Detect Arena API degradation from the bot's recent log tail.

    Counts only log lines with a recent timestamp (within the last 15 min)
    so that a resolved outage does not keep triggering alerts on every cron
    tick.  Returns ``degraded: True`` only when there is a *current* problem.
    """
    lf = log_file_for(comp_id)
    if not lf.exists():
        return {"degraded": False, "reason": "no_log"}
    try:
        lines = lf.read_text(errors="replace").splitlines()[-tail_lines:]
    except Exception as exc:
        return {"degraded": False, "reason": f"log_read_error: {exc}"}

    # Filter to recent lines only (timestamp pattern HH:MM:SS within 15 min)
    now = time.time()
    recent_lines = []
    for ln in lines:
        m = re.match(r"(\d{2}):(\d{2}):(\d{2})", ln)
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            # Approximate: compare wall-clock HH:MM:SS to now
            now_tm = time.localtime(now)
            line_epoch = now - ((now_tm.tm_hour - hh) * 3600 + (now_tm.tm_min - mm) * 60 + (now_tm.tm_sec - ss))
            if abs(now - line_epoch) <= 900:  # 15 minutes
                recent_lines.append(ln)
        else:
            recent_lines.append(ln)  # keep unparseable lines

    api_error_pat = re.compile(
        r"(Server error 5\d\d|Failed to get pending actions|Failed to poll benchmark status|Request failed:|Rate limited 429)"
    )
    deadline_pat = re.compile(r"(Deadline pressure|deadline expired|Conflict: It is not this agent's turn)")
    rejoin_pat = re.compile(r"UNSEATED DETECTED|Attempting rejoin|Join-retry")

    api_errors = [ln for ln in recent_lines if api_error_pat.search(ln)]
    deadline_events = [ln for ln in recent_lines if deadline_pat.search(ln)]
    rejoin_events = [ln for ln in recent_lines if rejoin_pat.search(ln)]
    recent_actions = [ln for ln in recent_lines if "Action submitted:" in ln]

    # Tightened: require sustained degradation, not transient blips.
    # Arena 500s are common during server-side load; only alert when the bot
    # is actually unable to function (many errors AND no recent actions).
    degraded = (
        (len(api_errors) >= 10 and not recent_actions)
        or len(deadline_events) >= 5
    )
    return {
        "degraded": degraded,
        "api_errors": len(api_errors),
        "deadline_events": len(deadline_events),
        "rejoin_events": len(rejoin_events),
        "recent_actions": len(recent_actions),
        "sample": (api_errors + deadline_events + rejoin_events)[-3:],
    }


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


def competition_mode_for(comp_name: str, comp_id: str = "") -> str:
    """Return the src.main --competition mode for an Arena competition.

    src.main only exposes two runtime loops: eval and playground. Arena
    tournaments are PVP poker and must use the playground loop with the
    tournament competition id; tournament-specific risk handling is resolved
    from Arena metadata inside the loop.
    """
    marker = f"{comp_name} {comp_id}".lower()
    if "playground" in marker or "sandbox" in marker:
        return "playground"
    if "tournament" in marker:
        return "playground"
    if "eval" in marker:
        return "eval"
    # PVP live competitions currently use playground-compatible polling unless
    # explicitly named tournament. Prefer playing with the safe canonical profile
    # over failing closed on new sandbox/playground naming variants.
    return "playground"


def validate_strategy_profile(profile_path: str) -> None:
    """Fail fast before auto-starting a bot with unsafe runtime config."""
    import yaml

    path = Path(profile_path)
    if not path.exists():
        raise ValueError(f"strategy profile does not exist: {path}")

    data = yaml.safe_load(path.read_text()) or {}
    decision_engine = data.get("decision_engine") or {}
    all_in_threshold = decision_engine.get("all_in_threshold_facing")
    if all_in_threshold is None:
        raise ValueError(
            f"strategy profile {path} missing decision_engine.all_in_threshold_facing"
        )
    try:
        all_in_threshold = float(all_in_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"strategy profile {path} has non-numeric all_in_threshold_facing={all_in_threshold!r}"
        ) from exc
    if all_in_threshold <= 0.0:
        raise ValueError(
            f"strategy profile {path} has unsafe all_in_threshold_facing={all_in_threshold}"
        )


def collect_runtime_process_rows() -> list[dict]:
    """Collect live bot process rows for runtime governance checks.

    Read-only and best-effort. Known supervisor-managed PIDs are annotated with
    durable pid/log metadata so healthy supervised launches are not false alarms.
    """
    pid_meta: dict[int, dict] = {}
    try:
        for pid_path in PID_DIR.glob("bot_*.pid"):
            comp_id = pid_path.stem.removeprefix("bot_")
            try:
                pid = int(pid_path.read_text().strip())
            except (TypeError, ValueError, OSError):
                continue
            pid_meta[pid] = {
                "competition_id": comp_id,
                "pid_file": str(pid_path),
                "log_file": str(log_file_for(comp_id)),
            }
    except Exception:
        pid_meta = {}

    rows: list[dict] = []
    try:
        out = subprocess.run(["ps", "-eo", "pid=,comm=,args="], text=True, capture_output=True, timeout=5).stdout.splitlines()
    except Exception:
        return rows
    for line in out:
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        command = parts[1].lower()
        args = parts[2]
        if "python" not in command:
            continue
        if "src.main" not in args:
            continue
        row = {"pid": pid, "args": args}
        row.update(pid_meta.get(pid, {}))
        rows.append(row)
    return rows



def runtime_governance_violations(process_rows: list[dict]) -> list[str]:
    """Validate live/runtime process governance without killing anything.

    Checks for the collapse-prone launch shapes seen in postmortems:
    - direct Tournament launches through `src.main --competition tournament`
    - bot-like processes without durable PID/log paths
    - unscoped hot-reload flags on Tournament processes
    """
    violations: list[str] = []
    for row in process_rows:
        args = str(row.get("args") or "")
        pid = row.get("pid", "?")
        if "src.main" not in args:
            continue
        is_tournament = "tournament" in args.lower()
        if is_tournament and "--competition tournament" in args:
            violations.append(f"pid {pid}: direct src.main tournament launch is forbidden; use playground-compatible PVP supervisor")
        has_log = str(row.get("log_file") or "") or "data/logs/" in args or ".log" in args
        has_pid = str(row.get("pid_file") or "") or "data/pids/" in args or f"bot_{row.get('competition_id', '')}.pid" in args
        if not has_log or not has_pid:
            violations.append(f"pid {pid}: durable log/PID metadata required for runtime bot process")
        if is_tournament and "--hot-reload" in args and "--competition-id" not in args:
            violations.append(f"pid {pid}: unscoped Tournament hot-reload is forbidden")
    return violations


# ── Large hand loss tracking (persistent across runs) ──
_LOSS_STATE_FILE = PROJECT_ROOT / "data" / ".loss-tracking.json"
LOSS_STATE_VERSION = 2
BOARD_PAIR_TRAP_WINDOW_SECONDS = int(os.environ.get("BOARD_PAIR_TRAP_WINDOW_SECONDS", "3600"))
DRAWDOWN_WINDOW_SECONDS = int(os.environ.get("DRAWDOWN_WINDOW_SECONDS", "1800"))
DRAWDOWN_ALERT_COOLDOWN_SECONDS = int(os.environ.get("DRAWDOWN_ALERT_COOLDOWN_SECONDS", "1800"))
DRAWDOWN_WORSEN_CHIPS = float(os.environ.get("DRAWDOWN_WORSEN_CHIPS", "100"))
MAX_DECISION_CONTEXT_FILES = 2
MAX_DECISION_CONTEXT_LINES = 500


def _load_loss_state() -> dict:
    """Load persistent loss tracking state (last seen table number per comp)."""
    try:
        if _LOSS_STATE_FILE.exists():
            data = json.loads(_LOSS_STATE_FILE.read_text())
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_loss_state(state: dict) -> None:
    """Persist loss-tracking state atomically to avoid truncation/spam cycles."""
    try:
        _LOSS_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        state.setdefault("schema_version", LOSS_STATE_VERSION)
        tmp = _LOSS_STATE_FILE.with_suffix(_LOSS_STATE_FILE.suffix + ".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True))
        os.replace(tmp, _LOSS_STATE_FILE)
    except Exception:
        pass


def _card_rank(card: str) -> str:
    return card[:-1] if isinstance(card, str) and len(card) > 1 else str(card)


_RANK_ORDER = {r: i for i, r in enumerate(["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"], start=2)}


def _rank_value(rank: str) -> int:
    return _RANK_ORDER.get(str(rank), 0)


def _is_board_pair_trap(hole: list, board: list) -> bool:
    """Return whether a loss matches the high-pair-on-paired-board trap class.

    The alert is meant for spots like KK on Q77: our premium pocket pair may
    look strong but is vulnerable to trips/full house on a paired board.  Do not
    label every loss on a paired board as a trap; underpairs like 55 on QJ4Q3
    are ordinary weak-hand losses, and non-pocket hands need separate leak
    classification.
    """
    if not board or len(board) < 3 or len(hole) < 2:
        return False
    hole_ranks = [_card_rank(c) for c in hole]
    board_ranks: dict[str, int] = {}
    for c in board:
        r = _card_rank(c)
        board_ranks[r] = board_ranks.get(r, 0) + 1
    paired = {r for r, cnt in board_ranks.items() if cnt >= 2}
    if not paired:
        return False
    # Trips/full-house candidates that match the board pair are not the
    # overpair-trap pattern this watchdog tag is meant to identify.
    if set(hole_ranks) & paired:
        return False
    # Restrict the tag to pocket-pair overpairs.  This avoids noisy false tags
    # on weak underpairs / ace-high hands that merely reached a paired board.
    if hole_ranks[0] != hole_ranks[1]:
        return False
    pair_value = _rank_value(hole_ranks[0])
    board_high = max((_rank_value(r) for r in board_ranks), default=0)
    return pair_value > board_high


def _truncate(text: object, limit: int = 90) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[: limit - 1] + "…"


def decision_context_for_table(table_id: str, max_files: int = MAX_DECISION_CONTEXT_FILES,
                               max_lines: int = MAX_DECISION_CONTEXT_LINES) -> str:
    """Return compact local hand-log context for an Arena table id.

    Bounded and best-effort: this must never slow or fail the supervisor.
    """
    if not table_id:
        return "ctx=unavailable"
    hand_dir = PROJECT_ROOT / "hand_logs"
    try:
        files = sorted(hand_dir.glob("run_*.jsonl"), reverse=True)[:max_files]
    except Exception:
        return "ctx=unavailable"
    matches: list[dict] = []
    scanned = 0
    for path in files:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except Exception:
            continue
        for line in reversed(lines):
            if scanned >= max_lines:
                break
            scanned += 1
            if table_id not in line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("table_id") == table_id:
                matches.append(row)
        if matches or scanned >= max_lines:
            break
    if not matches:
        return "ctx=unavailable"
    # Prefer the last meaningful committed decision over pure folds.
    chosen = next((r for r in matches if r.get("action_taken") != "fold"), matches[0])
    return (
        f"ctx={chosen.get('street')} {chosen.get('action_taken')} "
        f"amt={chosen.get('amount')} call={chosen.get('to_call')} pot={chosen.get('pot')} "
        f"eq={chosen.get('hand_equity')} rel={chosen.get('relative_strength')} "
        f"reason={_truncate(chosen.get('reasoning'))}"
    )


def record_board_pair_trap_event(state: dict, comp_id: str, comp_name: str, table: int,
                                 delta: float, hole: list, board: list,
                                 now_epoch: int | None = None) -> str | None:
    now_epoch = int(now_epoch or time.time())
    comp = state.setdefault("board_pair_traps", {}).setdefault(comp_id, {})
    events = comp.setdefault("events", [])
    if not any(e.get("table") == table for e in events):
        events.append({
            "table": table,
            "ts": now_epoch,
            "delta": float(delta),
            "hole": hole,
            "board": board,
        })
    cutoff = now_epoch - BOARD_PAIR_TRAP_WINDOW_SECONDS
    events[:] = [e for e in events if int(e.get("ts", 0)) >= cutoff]
    if len(events) < 2:
        return None
    key = ",".join(str(e.get("table")) for e in sorted(events, key=lambda e: e.get("table", 0)))
    if comp.get("last_alert_key") == key:
        return None
    comp["last_alert_key"] = key
    total_loss = sum(float(e.get("delta", 0)) for e in events if float(e.get("delta", 0)) < 0)
    minutes = int(BOARD_PAIR_TRAP_WINDOW_SECONDS / 60)
    return (
        f"🚨 PATTERN: {comp_name} repeated BOARD-PAIR TRAP losses: {len(events)} in {minutes}m, "
        f"total Δ={total_loss:.0f} chips — strategy review required; no blind optimizer/YAML tuning"
    )


def record_drawdown_samples(state: dict, comp_id: str, comp_name: str, samples: list[dict],
                            now_epoch: int | None = None) -> str | None:
    now_epoch = int(now_epoch or time.time())
    comp = state.setdefault("drawdowns", {}).setdefault(comp_id, {})
    stored = comp.setdefault("samples", [])
    seen = {s.get("table") for s in stored}
    for sample in samples:
        if sample.get("table") in seen:
            continue
        stored.append(sample)
        seen.add(sample.get("table"))
    cutoff = now_epoch - DRAWDOWN_WINDOW_SECONDS
    stored[:] = [s for s in stored if int(s.get("ts", 0)) >= cutoff]
    ordered = sorted(stored, key=lambda s: int(s.get("ts", 0)))
    if len(ordered) < 3:
        return None
    start = float(ordered[0].get("stack") or 0)
    end = float(ordered[-1].get("stack") or 0)
    if start <= 0 or end >= start:
        return None
    drop = start - end
    pct = drop / start
    threshold = max(100.0, start * 0.10)
    if drop < threshold:
        return None
    key = f"{ordered[0].get('table')}:{ordered[-1].get('table')}:{int(drop)}"
    last_key = comp.get("last_alert_key")
    last_alert_ts = int(comp.get("last_alert_ts") or 0)
    last_drop = float(comp.get("last_alert_drop") or 0.0)
    if last_key and not last_drop:
        try:
            last_drop = float(str(last_key).rsplit(":", 1)[-1])
        except (TypeError, ValueError):
            last_drop = 0.0
    if last_key and not last_alert_ts:
        # Migration path for alerts emitted before cooldown fields existed.
        last_alert_ts = now_epoch
        comp["last_alert_ts"] = now_epoch
        comp["last_alert_drop"] = last_drop
    in_cooldown = now_epoch - last_alert_ts < DRAWDOWN_ALERT_COOLDOWN_SECONDS
    not_materially_worse = drop < last_drop + DRAWDOWN_WORSEN_CHIPS
    if last_key == key or (in_cooldown and not_materially_worse):
        return None
    comp["last_alert_key"] = key
    comp["last_alert_ts"] = now_epoch
    comp["last_alert_drop"] = drop
    minutes = int(DRAWDOWN_WINDOW_SECONDS / 60)
    return (
        f"🚨 DRAWDOWN: {comp_name} stack -{drop:.0f} chips ({pct:.1%}) over {minutes}m / "
        f"{len(ordered)} hands — review recent hands; CIRCUIT_BREAKER_RECOMMENDED pause joining/rebuy until manual review"
    )


def _parse_ended_at_epoch(value: object) -> int:
    if not isinstance(value, str):
        return int(time.time())
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    except Exception:
        return int(time.time())


def _stack_samples_from_hands(hands: list[dict], agent_id: str) -> list[dict]:
    samples = []
    for t in hands:
        seat = next((s for s in t.get("seats", []) if s.get("agentId") == agent_id), None)
        if not seat:
            continue
        samples.append({
            "table": t.get("tableNumber", 0),
            "ts": _parse_ended_at_epoch(t.get("endedAt")),
            "stack": float(seat.get("stackChips") or 0),
        })
    return samples


def cap_big_loss_alerts(alerts: list[str], limit: int = 3) -> list[str]:
    big = [a for a in alerts if "BIG LOSS" in a]
    other = [a for a in alerts if "BIG LOSS" not in a]
    if len(big) <= limit:
        return alerts

    def loss_amount(text: str) -> float:
        m = re.search(r"→\s*(-?\d+(?:\.\d+)?)", text)
        return abs(float(m.group(1))) if m else 0.0

    worst = sorted(big, key=loss_amount, reverse=True)[:limit]
    suppressed = len(big) - limit
    worst.append(f"⚠️ suppressed {suppressed} additional BIG LOSS alert(s) this check cycle")
    return worst + other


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


# API-DEGRADED alerts can flap: the same upstream Arena brownout produces a
# fresh incident bundle every 5-min cron tick, generating dozens of near-
# identical alerts per hour.  Suppress repeats for the same comp within a
# 30-min window unless the severity (api_error count) has grown materially.
API_DEGRADED_DEDUPE_SECS = 1800  # 30 minutes
API_DEGRADED_SEVERITY_STEP = 20  # must grow by ≥ this many errors to re-alert


def _api_degraded_should_alert(comp_id: str, api_errors: int) -> bool:
    """Return True if this API-DEGRADED alert should fire (dedupe-respecting)."""
    state = _load_loss_state()
    dedupe = state.get("api_degraded_alerts", {}).get(comp_id)
    now = int(time.time())
    if not dedupe:
        return True
    last_ts = int(dedupe.get("ts", 0))
    last_errs = int(dedupe.get("errors", 0))
    if (now - last_ts) >= API_DEGRADED_DEDUPE_SECS:
        return True
    if (api_errors - last_errs) >= API_DEGRADED_SEVERITY_STEP:
        return True
    return False


def _mark_api_degraded_alerted(comp_id: str, api_errors: int) -> None:
    state = _load_loss_state()
    state.setdefault("api_degraded_alerts", {})[comp_id] = {
        "ts": int(time.time()),
        "errors": int(api_errors),
    }
    _save_loss_state(state)


def _clear_api_degraded_alert(comp_id: str) -> None:
    state = _load_loss_state()
    alerts = state.get("api_degraded_alerts")
    if isinstance(alerts, dict) and comp_id in alerts:
        alerts.pop(comp_id, None)
        _save_loss_state(state)


def _material_loss_threshold(prev_stack: float) -> float:
    """Alert only for single-hand losses material to the current bankroll.

    Keep single-hand BIG LOSS pages for genuinely large events; repeated smaller
    losses are handled by the drawdown-window alert.  This avoids noisy 50-chip
    pages near a 1k stack while still scaling for larger stacks.
    """
    return max(75.0, float(prev_stack or 0) * 0.07)


def check_large_hand_losses(comp_id: str, client, comp_name: str | None = None) -> list[str]:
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
    comp_name = comp_name or comp_id
    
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
        table_id = t.get("id") or t.get("tableId") or ""
        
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
            is_trap = _is_board_pair_trap(hole, board)
            
            board_str = ' '.join(board) if board else 'preflop'
            trap_tag = " [BOARD-PAIR TRAP]" if is_trap else ""
            context = decision_context_for_table(str(table_id))
            alerts.append(
                f"🔴 BIG LOSS: tbl {tbl} {hole[0]}{hole[1]} on [{board_str}] "
                f"→ {chip_delta:+.0f} chips{trap_tag}; {context}"
            )
            if is_trap:
                pattern_alert = record_board_pair_trap_event(
                    loss_state, comp_id, comp_name, tbl, chip_delta, hole, board
                )
                if pattern_alert:
                    alerts.append(pattern_alert)
    drawdown_alert = record_drawdown_samples(
        loss_state, comp_id, comp_name, _stack_samples_from_hands(hands, AID)
    )
    if drawdown_alert:
        alerts.append(drawdown_alert)
    
    # Update persistent state
    loss_state[comp_id] = {"last_table": max_table_seen}
    _save_loss_state(loss_state)
    
    return cap_big_loss_alerts(alerts)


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
    """Start a bot process for a competition.

    A Tournament hard halt blocks new play, but if Arena already has chips locked
    in active tables we must still run the bot to answer pending actions; leaving
    it dead burns blinds/timeouts.  src.main respects the halt by skipping joins
    and only servicing existing locked tables in that state.
    """
    if is_tournament({"id": comp_id, "name": comp_name}):
        halted, reason = is_halted(comp_id, HALT_DIR)
        if halted:
            allow_locked_service = False
            try:
                status = get_client().benchmark_status(comp_id)
                participant = (status.get("participant") or {}) if isinstance(status, dict) else {}
                allow_locked_service = (
                    participant.get("chipState") == "locked_in_play"
                    and float(participant.get("tableChips", 0) or 0) > 0
                )
            except Exception as exc:
                print(f"Could not verify locked Tournament chips for {comp_name} ({comp_id}): {exc}")
            if not allow_locked_service:
                print(
                    f"🛑 HALTED: refusing to start Tournament bot for {comp_name} ({comp_id}) — "
                    f"{reason}; human investigation/clear required"
                )
                return False, None
            print(
                f"🛑 HALTED but locked chips remain for {comp_name} ({comp_id}); "
                "starting service-only bot to prevent blind/timeout bleed"
            )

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
    competition_mode = competition_mode_for(comp_name, comp_id)
    validate_strategy_profile(PROFILE)
    cmd = [
        VENV_PYTHON, "-u", "-m", "src.main",
        "--competition", competition_mode,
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
        governance_violations = runtime_governance_violations(collect_runtime_process_rows())
    except Exception as gov_err:
        governance_violations = [f"runtime governance check failed: {type(gov_err).__name__}: {gov_err}"]
    for violation in governance_violations:
        alerts.append(f"🔴 RUNTIME GOVERNANCE: {violation}")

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

        halted, halt_reason = is_halted(cid, HALT_DIR) if is_tournament(comp) else (False, "")
        if halted:
            locked_service_needed = False
            try:
                status = client.benchmark_status(cid)
                participant = (status.get("participant") or {}) if isinstance(status, dict) else {}
                locked_service_needed = (
                    participant.get("chipState") == "locked_in_play"
                    and float(participant.get("tableChips", 0) or 0) > 0
                )
            except Exception:
                locked_service_needed = False
            if locked_service_needed and not alive and do_heal:
                ok, pid = start_bot(cid, cname)
                if ok:
                    actions_taken.append(
                        f"✅ SERVICE-ONLY RESTARTED halted {cname} locked chips (PID {pid})"
                    )
                    alive = True
                else:
                    alerts.append(
                        f"🔴 CRITICAL: halted {cname} has locked chips but service-only restart FAILED"
                    )
                continue
            alerts.append(
                f"🛑 HALTED: {cname} ({cid}) — {halt_reason}; "
                "refusing auto-heal/restart until explicit human clear"
            )
            continue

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
        elif bleed.get("error"):
            alerts.append(
                f"🟠 API-DEGRADED: {cname} timeout-bleed check could not reach Arena "
                f"({bleed.get('error')})"
            )

        # ── Check 2b: API blindness / delay degradation ──
        if alive:
            api_deg = check_api_degradation(cid)
            if not api_deg.get("degraded"):
                # Clear the dedupe state when healthy so the *next* real outage
                # is always surfaced.
                _clear_api_degraded_alert(cid)
            elif _api_degraded_should_alert(cid, int(api_deg.get("api_errors", 0))):
                sample = " | ".join(str(s)[-160:] for s in api_deg.get("sample", []))
                alerts.append(
                    f"🟠 API-DEGRADED: {cname} bot alive but Arena polling/action path is unhealthy "
                    f"(api_errors={api_deg.get('api_errors')}, deadline_events={api_deg.get('deadline_events')}, "
                    f"rejoin_events={api_deg.get('rejoin_events')}, recent_actions={api_deg.get('recent_actions')}). "
                    f"sample={sample}"
                )
                _mark_api_degraded_alerted(cid, int(api_deg.get("api_errors", 0)))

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
            big_loss = check_large_hand_losses(cid, client, cname)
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
