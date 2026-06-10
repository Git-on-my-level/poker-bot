"""
uptime_tracker.py — KISS poker bot uptime tracking.

Writes a heartbeat JSONL line every ~60s during the playground loop.
Uptime % = minutes_with_actions / total_minutes (rolling window).

File: data/uptime.jsonl
Format: {"ts":ISO, "status":str, "actions":int, "chips":float,
         "chip_state":str, "active_tables":int, "loop_cycle":int}

Usage (from main.py):
    from uptime_tracker import UptimeTracker
    tracker = UptimeTracker("data/uptime.jsonl")
    tracker.heartbeat(status="playing", actions=2, chips=1754,
                      chip_state="available", active_tables=1)

Usage (from cron / self_improve.py):
    from uptime_tracker import UptimeTracker
    tracker = UptimeTracker("data/uptime.jsonl")
    pct = tracker.uptime_percent(window_min=60)
    report = tracker.diagnose(window_min=60)  # failure mode breakdown
"""

from __future__ import annotations

import json
# [REMOVED by linter] import os
import time
from datetime import datetime, timezone
from pathlib import Path
# [REMOVED by linter] from typing import Any, Dict, List, Optional


class UptimeTracker:
    """Append-only JSONL heartbeat log + uptime calculator."""

    def __init__(self, path: str | Path = "data/uptime.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_heartbeat_ts: float = 0.0
        # Minimum seconds between heartbeats (don't spam disk)
        self._interval_s: int = 55

    def heartbeat(
        self,
        *,
        status: str,          # "playing" | "idle" | "stuck" | "error"
        actions: int = 0,     # actions submitted since last heartbeat
        chips: float = 0.0,
        chip_state: str = "",
        active_tables: int = 0,
        loop_cycle: int = 0,
    ) -> None:
        """Append one heartbeat line. Call once per main-loop cycle (~1s)."""
        now = time.time()
        if now - self._last_heartbeat_ts < self._interval_s:
            return  # throttle to ~1/min

        self._last_heartbeat_ts = now
        entry: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "actions": actions,
            "chips": chips,
            "chip_state": chip_state,
            "active_tables": active_tables,
            "loop_cycle": loop_cycle,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # ── Read / analyze ──────────────────────────────────────────────

    def _read_window(self, window_min: int = 60) -> List[Dict[str, Any]]:
        """Read heartbeat entries from the last *window_min* minutes."""
        if not self.path.exists():
            return []
        cutoff = time.time() - (window_min * 60)
        entries: List[Dict[str, Any]] = []
        try:
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                        # Parse ts to compare
                        ts_str = e.get("ts", "")
                        if ts_str:
                            from datetime import datetime as dt
                            try:
                                et = dt.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                                if et >= cutoff:
                                    entries.append(e)
                            except (ValueError, OSError):
                                entries.append(e)  # include if we can't parse
                        else:
                            entries.append(e)
                    except (json.JSONDecodeError, TypeError):
                        continue
        except (OSError, IOError) as e:
            logger.debug("Silent error in load_entries: %s", e)
        return entries

    def uptime_percent(self, window_min: int = 60) -> float:
        """
        Uptime % = heartbeats with status=="playing" / total heartbeats.
        Returns 0.0 if no data.
        """
        entries = self._read_window(window_min)
        if not entries:
            return 0.0
        playing = sum(1 for e in entries if e.get("status") == "playing")
        return round(100.0 * playing / len(entries), 1)

    def diagnose(self, window_min: int = 60) -> Dict[str, Any]:
        """
        Return a diagnosis of what's been happening in the window.

        {
            "total_heartbeats": N,
            "uptime_pct": float,
            "status_breakdown": {"playing": N, "idle": N, "stuck": N, "error": N},
            "dominant_failure": str | None,   # most common non-playing status
            "stuck_minutes": int,             # consecutive stuck at end of window
            "idle_minutes": int,              # consecutive idle at end of window
            "last_heartbeat_age_s": float,    # seconds since last heartbeat (inf if none)
            "actions_total": int,             # total actions in window
            "chips_latest": float,
            "chip_state_latest": str,
        }
        """
        entries = self._read_window(window_min)
        total = len(entries)

        if not entries:
            return {
                "total_heartbeats": 0,
                "uptime_pct": 0.0,
                "status_breakdown": {},
                "dominant_failure": None,
                "stuck_minutes": 0,
                "idle_minutes": 0,
                "last_heartbeat_age_s": float("inf"),
                "actions_total": 0,
                "chips_latest": 0,
                "chip_state_latest": "unknown",
            }

        # Status breakdown
        breakdown: Dict[str, int] = {}
        for e in entries:
            s = e.get("status", "unknown")
            breakdown[s] = breakdown.get(s, 0) + 1

        playing = breakdown.get("playing", 0)
        uptime = round(100.0 * playing / total, 1) if total else 0.0

        # Dominant failure mode
        failures = {k: v for k, v in breakdown.items() if k != "playing"}
        dominant = max(failures, key=lambda k: failures[k]) if failures else None

        # Consecutive stuck/idle at END of window (most recent state)
        stuck_run = 0
        idle_run = 0
        for e in reversed(entries):
            if e.get("status") == "stuck":
                stuck_run += 1
            elif e.get("status") == "idle":
                idle_run += 1
            else:
                break

        # Last heartbeat age
        last_ts_str = entries[-1].get("ts", "")
        try:
            from datetime import datetime as dt
            last_et = dt.fromisoformat(last_ts_str.replace("Z", "+00:00")).timestamp()
            last_age = time.time() - last_et
        except (ValueError, TypeError):
            last_age = float("inf")

        # Totals
        actions_total = sum(e.get("actions", 0) for e in entries)
        latest = entries[-1]

        return {
            "total_heartbeats": total,
            "uptime_pct": uptime,
            "status_breakdown": breakdown,
            "dominant_failure": dominant,
            "stuck_minutes": stuck_run,
            "idle_minutes": idle_run,
            "last_heartbeat_age_s": round(last_age, 0),
            "actions_total": actions_total,
            "chips_latest": latest.get("chips", 0),
            "chip_state_latest": latest.get("chip_state", ""),
        }

    def prune(self, keep_hours: int = 48) -> int:
        """Remove entries older than *keep_hours*. Returns removed count."""
        if not self.path.exists():
            return 0
        cutoff = time.time() - (keep_hours * 3600)
        kept: list[str] = []
        removed = 0
        try:
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                        ts_str = e.get("ts", "")
                        if ts_str:
                            from datetime import datetime as dt
                            et = dt.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                            if et >= cutoff:
                                kept.append(line)
                                continue
                        removed += 1
                    except (json.JSONDecodeError, ValueError, TypeError):
                        kept.append(line)  # keep unparseable lines
        except (OSError, IOError):
            return 0
        if removed > 0:
            with open(self.path, "w") as f:
                f.write("\n".join(kept))
                if kept:
                    f.write("\n")
        return removed
