#!/usr/bin/env python3
"""Temporary 30-minute post-registration monitor for Poker Playground S5/Tournament S4."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://arena.dev.fun/api/arena"
CREDS = json.loads((ROOT / ".arena-credentials").read_text())
HEADERS = {"x-arena-api-key": CREDS["apiKey"]}
PYTHON = ROOT / ".venv" / "bin" / "python3"
COMPETITIONS = {
    "Playground S5": "cmquozxxm2vmlt6mn6j7gzgdf",
    "Tournament S4": "cmquott8z2w7v8gtlblybpy7n",
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get(path: str, **params):
    r = requests.get(BASE + path, headers=HEADERS, params=params, timeout=35)
    try:
        body = r.json()
    except Exception:
        body = {"text": r.text[:500]}
    return r.status_code, body


def proc_alive(cid: str) -> bool:
    out = subprocess.run(["pgrep", "-af", cid], text=True, capture_output=True, timeout=10).stdout
    return "src.main" in out and cid in out


def sample() -> tuple[list[str], list[str]]:
    lines = [f"## Sample {utc()}"]
    alerts: list[str] = []
    sup = subprocess.run([str(PYTHON), "scripts/bot_supervisor.py"], cwd=str(ROOT), text=True, capture_output=True, timeout=180)
    if sup.returncode != 0:
        alerts.append(f"supervisor exit {sup.returncode}: {sup.stderr.strip()[:300]}")
    if sup.stdout.strip():
        lines.append("supervisor: " + sup.stdout.strip().replace("\n", " | "))
        if any(token in sup.stdout for token in ["🔴", "BUSTED", "TIMEOUT-BLEED", "FAILED"]):
            alerts.append("supervisor reported alert: " + sup.stdout.strip().replace("\n", " | "))
    else:
        lines.append("supervisor: healthy/silent")

    for name, cid in COMPETITIONS.items():
        sc, st = get("/texas/benchmark/status", competitionId=cid)
        raw_participant = st.get("participant") if isinstance(st, dict) else None
        participant = raw_participant if isinstance(raw_participant, dict) else {}
        scp, pending = get("/texas/pending-actions", competitionId=cid)
        raw_tables = pending.get("tables", []) if isinstance(pending, dict) else []
        tables = [t for t in raw_tables if isinstance(t, dict)] if isinstance(raw_tables, list) else []
        alive = proc_alive(cid)
        row = {
            "name": name,
            "id": cid,
            "status_code": sc,
            "pending_status_code": scp,
            "alive": alive,
            "chipState": participant.get("chipState"),
            "totalChips": participant.get("totalChips"),
            "bankrollChips": participant.get("bankrollChips"),
            "tableChips": participant.get("tableChips"),
            "totalHands": participant.get("totalHands"),
            "rebuyCount": participant.get("rebuyCount"),
            "pendingTables": len(tables),
        }
        lines.append(json.dumps(row, sort_keys=True))
        if not alive:
            alerts.append(f"{name} bot process not alive")
        if not participant.get("agentId"):
            alerts.append(f"{name} participant missing")
        if participant.get("chipState") == "busted":
            alerts.append(f"{name} busted")
        now_ms = time.time() * 1000
        overdue = []
        for t in tables:
            deadline = t.get("actionDeadlineAt")
            if isinstance(deadline, (int, float)) and deadline < now_ms - 30_000:
                overdue.append(t)
        if overdue:
            alerts.append(f"{name} has overdue pending actions: {[t.get('tableNumber') for t in overdue]}")
    return lines, alerts


def main() -> int:
    all_lines: list[str] = [f"30-minute new-season monitor started {utc()}"]
    all_alerts: list[str] = []
    for i in range(7):  # 0,5,10,15,20,25,30 minutes
        lines, alerts = sample()
        all_lines.extend(lines)
        all_alerts.extend([f"{utc()} {a}" for a in alerts])
        if i < 6:
            time.sleep(300)
    print("\n".join(all_lines))
    if all_alerts:
        print("\nALERTS:")
        print("\n".join(all_alerts))
        return 2
    print("\nRESULT: healthy for 30 minutes; no busted state, dead process, or overdue action detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
