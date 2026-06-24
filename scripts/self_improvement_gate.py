#!/usr/bin/env python3
"""Script-only self-improvement gate for poker bot incidents.

Runs deterministic health/recovery checks without an LLM. Empty stdout means
healthy/no new incident. Non-empty stdout is a concise Telegram alert and an
incident bundle path for optional LLM review.

This intentionally replaces the old 2h LLM Self-Improvement Loop as the
routine liveness classifier. LLM review should read bundles only when incidents
exist.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE_PATH = DATA / "self_improvement_gate_state.json"
INCIDENT_DIR = DATA / "incidents"
LEGACY_STATE = ROOT / ".arena-poker-state-playground-pvp"
SUPERVISOR = ROOT / "scripts" / "bot_supervisor.py"
PYTHON = ROOT / ".venv" / "bin" / "python3"
COOLDOWN_SECONDS = 6 * 60 * 60


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ts() -> str:
    return utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def load_json(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text())
    except Exception:
        pass
    return default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str))


def run_supervisor() -> tuple[int, str, str]:
    cmd = [str(PYTHON if PYTHON.exists() else sys.executable), str(SUPERVISOR)]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        timeout=150,
    )
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def live_bot_processes() -> list[dict[str, Any]]:
    proc = subprocess.run(["ps", "aux"], text=True, capture_output=True, timeout=5)
    bots: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if "src.main" not in line or "python" not in line.lower():
            continue
        if "grep" in line or "bot_supervisor" in line or "self_improvement_gate" in line:
            continue
        parts = line.split(None, 10)
        if len(parts) < 11:
            continue
        pid = parts[1]
        args = parts[10]
        try:
            argv = shlex.split(args)
        except ValueError:
            argv = args.split()
        if not argv:
            continue
        exe = Path(argv[0]).name
        # Skip detached shell/nohup wrapper lines; only track the actual Python bot.
        if exe in {"bash", "sh", "nohup"}:
            continue
        if "python" not in exe and not argv[0].endswith("/python3"):
            continue
        def opt(name: str) -> str | None:
            for i, token in enumerate(argv):
                if token == name and i + 1 < len(argv):
                    return argv[i + 1]
                if token.startswith(name + "="):
                    return token.split("=", 1)[1]
            return None
        cid = opt("--competition-id")
        sf = opt("--state-file")
        state_path = (ROOT / sf).resolve() if sf and not sf.startswith("/") else Path(sf).resolve() if sf else None
        bots.append({"pid": pid, "competition_id": cid, "state_file": str(state_path) if state_path else None, "args": args})
    return bots


def state_summary(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {"exists": False}
    d = load_json(path, {})
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path),
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "age_seconds": int((utcnow() - datetime.fromtimestamp(stat.st_mtime, timezone.utc)).total_seconds()),
        "status": d.get("status"),
        "bankroll": d.get("bankroll", d.get("chips")),
        "completedHands": d.get("completedHands", d.get("hands_played", d.get("hands"))),
        "apiChipState": d.get("_apiChipState") or d.get("chipState"),
    }


def normalize_incident_line(line: str) -> str:
    # Strip timestamps and volatile PIDs while preserving the incident class/details.
    s = re.sub(r"\(20\d\d-\d\d-\d\d [^)]+UTC\)", "(TIMESTAMP)", line)
    s = re.sub(r"PID \d+", "PID N", s)
    s = re.sub(r"overdue \d+s", "overdue Ns", s)
    return s.strip()


def fingerprint(kind: str, payload: str) -> str:
    digest = hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{kind}:{digest}"


def should_emit(state: dict[str, Any], fp: str, critical: bool = False) -> bool:
    """Return True only for a new incident fingerprint.

    Repeated identical incidents stay silent; changed evidence creates a new
    fingerprint. This avoids hourly/daily nagging for known busted/stale states.
    """
    incidents = state.setdefault("incidents", {})
    now_epoch = int(utcnow().timestamp())
    prev = incidents.get(fp)
    if not prev:
        incidents[fp] = {"first_seen": now_epoch, "last_seen": now_epoch, "count": 1}
        return True
    prev["last_seen"] = now_epoch
    prev["count"] = int(prev.get("count", 0)) + 1
    return False


def mark_emitted(state: dict[str, Any], fp: str) -> None:
    state.setdefault("incidents", {}).setdefault(fp, {})["last_emitted"] = int(utcnow().timestamp())


def write_bundle(fp: str, report: str, evidence: dict[str, Any]) -> Path:
    INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
    safe_fp = re.sub(r"[^A-Za-z0-9_.-]", "_", fp)
    name = utcnow().strftime("%Y%m%d_%H%M%S") + f"_{safe_fp}.json"
    path = INCIDENT_DIR / name
    payload = {
        "created_at": utcnow().isoformat(),
        "fingerprint": fp,
        "report": report,
        "evidence": evidence,
        "review_instruction": "Optional LLM review: summarize root cause, propose infra/code changes, do not auto-rebuy.",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    latest = INCIDENT_DIR / "latest.json"
    latest.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def legacy_state_note(bots: list[dict[str, Any]], state: dict[str, Any]) -> None:
    """Record stale legacy state once, but do not alert: it is not a live incident."""
    if not LEGACY_STATE.exists() or not bots:
        return
    canonical_paths = {b.get("state_file") for b in bots if b.get("state_file")}
    legacy_resolved = str(LEGACY_STATE.resolve())
    if legacy_resolved in canonical_paths:
        return
    legacy = state_summary(LEGACY_STATE)
    # Suppress recurring noise from the exact old file; keep forensic evidence.
    key = fingerprint(
        "suppressed_legacy_state",
        f"{legacy.get('mtime')}:{','.join(sorted(p for p in canonical_paths if p))}",
    )
    suppressed = state.setdefault("suppressed", {})
    suppressed.setdefault(key, {
        "first_seen": utcnow().isoformat(),
        "reason": "legacy .arena-poker-state-playground-pvp is not canonical for current live bot processes",
        "legacy_state": legacy,
        "live_bots": bots,
    })
    suppressed[key]["last_seen"] = utcnow().isoformat()


def main() -> int:
    state: dict[str, Any] = load_json(STATE_PATH, {"incidents": {}, "suppressed": {}})
    messages: list[str] = []

    bots = live_bot_processes()
    legacy_state_note(bots, state)

    try:
        code, out, err = run_supervisor()
    except subprocess.TimeoutExpired as e:
        raw_out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        raw_err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        out = str(raw_out).strip()
        err = str(raw_err).strip()
        code = 124

    evidence = {
        "supervisor_returncode": code,
        "supervisor_stdout": out,
        "supervisor_stderr": err,
        "live_bots": bots,
        "canonical_states": [state_summary(Path(b["state_file"])) for b in bots if b.get("state_file")],
        "legacy_state": state_summary(LEGACY_STATE) if LEGACY_STATE.exists() else {"exists": False},
    }

    incident_text = out or ""
    if code != 0:
        incident_text = (incident_text + "\n" if incident_text else "") + f"🔴 supervisor exited {code}: {err[:500] or 'no stderr'}"

    if incident_text.strip():
        normalized = "\n".join(normalize_incident_line(l) for l in incident_text.splitlines() if l.strip())
        kind = "critical" if any(x in normalized.upper() for x in ["BUSTED", "CRITICAL", "FAILED", "TIMEOUT-BLEED"]) else "incident"
        fp = fingerprint(kind, normalized)
        critical = kind == "critical"
        if should_emit(state, fp, critical=critical):
            mark_emitted(state, fp)
            bundle = write_bundle(fp, incident_text, evidence)
            messages.extend([
                f"🚨 Self-Improvement Gate ({ts()}):",
                incident_text,
                f"Incident bundle: {bundle}",
                "LLM self-improvement is gated; run Daily Incident Review or inspect bundle if root-cause reasoning is needed.",
            ])

    state["last_run_at"] = utcnow().isoformat()
    state["last_live_bots"] = bots
    save_json(STATE_PATH, state)

    if messages:
        print("\n".join(messages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
