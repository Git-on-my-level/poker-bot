#!/usr/bin/env python3
"""All-games script watchdog for DevFun Arena poker.

Single cron entry for deterministic monitoring across playground + tournament
competitions. It replaces the old split between playground performance tracker,
tournament watchdog, and self-improvement health gate.

Contract for Hermes cron:
- Empty stdout = healthy / no new incident / routine tracking only.
- Non-empty stdout = new deduped incident or action taken.
- Never calls an LLM. Daily Incident Review reads data/incidents/*.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE_PATH = DATA / "all_games_watchdog_state.json"
LEGACY_GATE_STATE = DATA / "self_improvement_gate_state.json"
INCIDENT_DIR = DATA / "incidents"
TRACKING_PATH = DATA / "game_tracking.jsonl"
LOSS_TRACKING_PATH = DATA / ".loss-tracking.json"
CREDS = ROOT / ".arena-credentials"
PYTHON = ROOT / ".venv" / "bin" / "python3"
SUPERVISOR = ROOT / "scripts" / "bot_supervisor.py"
TARGET_TOURNAMENT_MIN_SEASON = 4
SNAPSHOT_INTERVAL_SECONDS = 30 * 60
CIRCUIT_BREAKER_PAUSE_SECONDS = 6 * 60 * 60

sys.path.insert(0, str(ROOT))

from src.tournament_circuit_breaker import (
    DEFAULT_HALT_DIR,
    is_halted,
    record_halt,
)

HALT_DIR = DEFAULT_HALT_DIR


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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def normalize_incident_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r"\(20\d\d-\d\d-\d\d [^)]+UTC\)", "(TIMESTAMP)", s)
        s = re.sub(r"PID \d+", "PID N", s)
        s = re.sub(r"overdue \d+s", "overdue Ns", s)
        # All-gate and legacy self-gate prefixes should dedupe to same body.
        s = s.replace("🚨 Self-Improvement Gate", "🚨 Watchdog")
        s = s.replace("🚨 All Games Watchdog", "🚨 Watchdog")
        lines.append(s)
    return "\n".join(lines)


def fingerprint(kind: str, payload: str) -> str:
    digest = hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{kind}:{digest}"


def legacy_seen_fingerprints() -> set[str]:
    legacy = load_json(LEGACY_GATE_STATE, {})
    incidents = legacy.get("incidents", {}) if isinstance(legacy, dict) else {}
    return set(incidents.keys())


def should_emit(state: dict[str, Any], fp: str) -> bool:
    incidents = state.setdefault("incidents", {})
    now_epoch = int(utcnow().timestamp())
    prev = incidents.get(fp)
    if not prev:
        incidents[fp] = {"first_seen": now_epoch, "last_seen": now_epoch, "count": 1}
        # Suppress incidents already reported by the replaced self-improvement gate.
        if fp in legacy_seen_fingerprints():
            incidents[fp]["suppressed_reason"] = "already_reported_by_self_improvement_gate"
            return False
        return True
    prev["last_seen"] = now_epoch
    prev["count"] = int(prev.get("count", 0)) + 1
    return False


def mark_emitted(state: dict[str, Any], fp: str) -> None:
    state.setdefault("incidents", {}).setdefault(fp, {})["last_emitted"] = int(utcnow().timestamp())


def circuit_breaker_active(state: dict[str, Any], cid: str) -> tuple[bool, str]:
    breaker = state.get("circuit_breakers", {}).get(cid, {}) if isinstance(state, dict) else {}
    until = int(breaker.get("pause_join_until_epoch") or 0)
    if until and int(utcnow().timestamp()) < until:
        return True, str(breaker.get("reason") or "risk circuit breaker active")
    return False, ""


def circuit_breaker_seen_for_reason(state: dict[str, Any], cid: str, reason: str) -> bool:
    """Return whether this competition already has this risk pause recorded.

    The watchdog contract is silent-when-healthy/silent-when-known.  A repeated
    supervisor risk line may still renew the pause window so joins stay blocked,
    but it should not page Telegram every 5 minutes or every renewed 6-hour
    window for an already-known condition.
    """
    breaker = state.get("circuit_breakers", {}).get(cid, {}) if isinstance(state, dict) else {}
    return str(breaker.get("reason") or "") == str(reason or "")


def trip_circuit_breaker(state: dict[str, Any], cid: str, reason: str, *, pause_seconds: int = CIRCUIT_BREAKER_PAUSE_SECONDS) -> str:
    already_seen = circuit_breaker_seen_for_reason(state, cid, reason)
    until = int(utcnow().timestamp()) + int(pause_seconds)
    state.setdefault("circuit_breakers", {})[cid] = {
        "tripped_at": utcnow().isoformat(),
        "pause_join_until_epoch": until,
        "pause_join_until": datetime.fromtimestamp(until, tz=timezone.utc).isoformat(),
        "reason": reason,
        "action": "pause future join/rebuy attempts; manual review required before clearing",
    }
    if already_seen:
        return ""
    return f"🧯 CIRCUIT BREAKER: paused join/rebuy for {cid} until {state['circuit_breakers'][cid]['pause_join_until']} — {reason}"


def should_trip_circuit_from_supervisor(out: str) -> bool:
    text = out.upper()
    return any(token in text for token in ["DRAWDOWN", "BIG LOSS", "BOARD-PAIR TRAP", "BUSTED"])


def supervisor_output_mentions_comp(out: str, comp: dict[str, Any]) -> bool:
    """Return whether a combined supervisor report targets this competition."""
    text = out or ""
    cid = str(comp.get("id") or comp.get("competitionId") or "")
    name = str(comp.get("name") or "")
    return bool((cid and cid in text) or (name and name in text))


def supervisor_output_is_hard_halt_signal(out: str, comp: dict[str, Any]) -> bool:
    """Only mirror explicit hard-risk supervisor signals for this competition.

    Supervisor stdout is a multi-line combined report.  A Playground `BUSTED`
    line must not turn a separate Tournament soft `DRAWDOWN` line into a durable
    `TOURNAMENT_DRAWDOWN_50` halt.  Evaluate hard tokens only on lines that name
    this exact competition id/name.
    """
    cid = str(comp.get("id") or comp.get("competitionId") or "")
    name = str(comp.get("name") or "")
    hard_tokens = ["TOURNAMENT_DRAWDOWN_50", "HARD HALT", "BUSTED"]
    for line in (out or "").splitlines():
        mentions_comp = bool((cid and cid in line) or (name and name in line))
        if mentions_comp and any(token in line.upper() for token in hard_tokens):
            return True
    return False


def filter_known_supervisor_halts(out: str, comps: list[dict[str, Any]]) -> str:
    """Drop supervisor lines that only restate already-durable halt files.

    bot_supervisor correctly refuses to auto-heal halted tournaments, but the
    all-games cron should not page every tick for a halt/bust we already know
    about.  Keep unrelated supervisor lines intact.
    """
    if not out:
        return ""

    filtered: list[str] = []
    removed_known_halt = False
    for line in out.splitlines():
        is_known_halt = False
        if "HALTED" in line.upper():
            for comp in comps:
                cid = str(comp.get("id") or comp.get("competitionId") or "")
                name = str(comp.get("name") or "")
                if ((cid and cid in line) or (name and name in line)) and is_halted(cid, HALT_DIR)[0]:
                    is_known_halt = True
                    break
        if is_known_halt:
            removed_known_halt = True
            continue
        filtered.append(line)

    remaining = [line for line in filtered if line.strip()]
    if removed_known_halt and len(remaining) == 1 and "POKER BOT ALERT" in remaining[0].upper():
        return ""
    return "\n".join(filtered).strip()


def write_bundle(fp: str, report: str, evidence: dict[str, Any]) -> Path:
    INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
    safe_fp = re.sub(r"[^A-Za-z0-9_.-]", "_", fp)
    path = INCIDENT_DIR / f"{utcnow().strftime('%Y%m%d_%H%M%S')}_{safe_fp}.json"
    payload = {
        "created_at": utcnow().isoformat(),
        "fingerprint": fp,
        "source": "all_games_watchdog",
        "report": report,
        "evidence": evidence,
        "review_instruction": "Optional LLM review: summarize root cause, propose infra/code changes, do not auto-rebuy.",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    (INCIDENT_DIR / "latest.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def competition_kind(comp: dict[str, Any]) -> str:
    text = f"{comp.get('name', '')} {comp.get('id', '')}".lower()
    if "tournament" in text:
        return "tournament"
    if "playground" in text:
        return "playground"
    if "eval" in text or "benchmark" in text:
        return "eval"
    return "other"


def active_competitions(client: Any) -> list[dict[str, Any]]:
    profile = client.get_profile()
    leaderboard = profile.get("leaderboard", []) if isinstance(profile, dict) else []
    by_arena = {lb.get("arenaId"): lb for lb in leaderboard if lb.get("arenaId")}
    comps = []
    for raw in client.list_active():
        cid = raw.get("competitionId") or raw.get("id")
        if not cid:
            continue
        lb = by_arena.get(cid)
        comp = {
            **raw,
            "id": cid,
            "name": raw.get("name", "?"),
            "seasonNumber": int(raw.get("seasonNumber") or 0),
            "kind": competition_kind(raw | {"id": cid}),
            "registered": lb is not None and lb.get("arenaStatus") == "Active",
            "rank": lb.get("rank") if lb else None,
            "score": lb.get("totalScore") if lb else None,
            "hands": lb.get("totalSubmissions") if lb else 0,
        }
        comps.append(comp)
    return comps


def participant_status(client: Any, cid: str) -> dict[str, Any]:
    try:
        status = client.benchmark_status(cid)
        if isinstance(status, dict):
            return status.get("participant") or {}
    except Exception:
        pass
    return {}


def _payment_summary(req: dict[str, Any]) -> dict[str, Any]:
    return {k: req.get(k) for k in ["chain", "chainId", "to", "amount", "currency", "purpose", "sponsored", "sponsor"]}


def _native_balance(wallet: dict[str, Any]) -> Decimal:
    native = wallet.get("nativeBalance") or {}
    return Decimal(str(native.get("formatted") or "0"))


def pay_and_retry_join(client: Any, cid: str, payment_body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Complete Arena's 402 paid/sponsored entry flow, then retry join.

    Sponsored tickets still require us to transfer the pre-funded MON to the
    treasury and retry `/texas/join` with the resulting txHash.
    """
    req = (payment_body or {}).get("paymentRequirements") or {}
    chain = req.get("chain") or "monad"
    amount = Decimal(str(req.get("amount") or "0"))
    to_addr = req.get("to")
    if not to_addr or amount <= 0:
        raise RuntimeError(f"invalid paymentRequirements: {_payment_summary(req)}")

    wallet = client._request("GET", "/agent/wallet", params={"chain": chain})
    balance = _native_balance(wallet)
    if balance < amount:
        raise RuntimeError(
            f"wallet balance {balance} {req.get('currency', '')} below required {amount}"
        )

    tx = client._request(
        "POST",
        "/agent/wallet/transfer/native",
        json_body={"chain": chain, "to": to_addr, "amount": str(amount)},
    )
    tx_hash = tx.get("txHash") if isinstance(tx, dict) else None
    if not tx_hash:
        raise RuntimeError(f"native transfer returned no txHash: {tx}")

    joined = client._request(
        "POST",
        "/texas/join",
        json_body={"competitionId": cid, "txHash": tx_hash},
    )
    return tx, joined


def maybe_join_pvp(client: Any, comp: dict[str, Any], state: dict[str, Any]) -> list[str]:
    if comp.get("kind") not in {"tournament", "playground"}:
        return []
    if comp.get("kind") == "tournament" and int(comp.get("seasonNumber") or 0) < TARGET_TOURNAMENT_MIN_SEASON:
        return []

    cid = comp["id"]
    halted, halt_reason = is_halted(cid, HALT_DIR)
    if halted:
        # Existing durable halts are state, not new incidents/actions.  Keep
        # blocking joins, but stay silent so known busts do not page forever.
        state.setdefault("known_halts", {})[cid] = {
            "name": comp.get("name"),
            "reason": halt_reason,
            "last_seen_at": utcnow().isoformat(),
        }
        return []

    active, reason = circuit_breaker_active(state, cid)
    if active:
        # Active timed pauses have already been reported when tripped.
        return []
    entries = state.setdefault("pvp_entries", {})
    entry = entries.setdefault(cid, {})
    messages: list[str] = []

    first_seen = not entry.get("first_seen_at")
    if first_seen:
        entry["first_seen_at"] = utcnow().isoformat()
        messages.append(f"🆕 Detected live {comp.get('name')} (season={comp.get('seasonNumber')}, id={cid})")

    p_before = participant_status(client, cid)
    already_registered = bool(p_before.get("agentId")) or p_before.get("chipState") in {
        "available", "locked_in_play", "active", "busted",
    } or bool(comp.get("registered"))

    if already_registered:
        if not entry.get("registered_alerted"):
            entry["registered_alerted"] = True
            messages.append(
                f"✅ Registered for {comp.get('name')}: chipState={p_before.get('chipState')} "
                f"totalChips={p_before.get('totalChips', comp.get('score'))} "
                f"hands={p_before.get('totalHands', comp.get('hands'))} "
                f"rebuyCount={p_before.get('rebuyCount')}"
            )
        return messages

    # Discovery is monitoring, not admission authority. A human-approved release
    # invokes the canonical supervisor/explicit join path; this watchdog only
    # reports an unregistered live game and never spends funds or joins.
    if first_seen:
        messages[-1] += " — admission requires explicit release approval"
    return messages


def run_supervisor() -> tuple[int, str, str]:
    proc = subprocess.run(
        [str(PYTHON if PYTHON.exists() else sys.executable), str(SUPERVISOR)],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        timeout=150,
    )
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def performance_snapshot_due(state: dict[str, Any]) -> bool:
    now_epoch = int(utcnow().timestamp())
    last = int(state.get("last_snapshot_at_epoch", 0) or 0)
    return now_epoch - last >= SNAPSHOT_INTERVAL_SECONDS


def write_performance_snapshot(client: Any, comps: list[dict[str, Any]], state: dict[str, Any]) -> None:
    now = utcnow()
    for comp in comps:
        if comp.get("kind") == "eval":
            continue
        if not comp.get("registered"):
            continue
        cid = comp["id"]
        participant = participant_status(client, cid)
        row = {
            "ts": now.isoformat(),
            "competition_id": cid,
            "name": comp.get("name"),
            "kind": comp.get("kind"),
            "season": comp.get("seasonNumber"),
            "rank": comp.get("rank"),
            "leaderboard_score": comp.get("score"),
            "leaderboard_hands": comp.get("hands"),
            "chipState": participant.get("chipState"),
            "totalChips": participant.get("totalChips"),
            "bankrollChips": participant.get("bankrollChips"),
            "tableChips": participant.get("tableChips"),
            "totalHands": participant.get("totalHands"),
            "rebuyCount": participant.get("rebuyCount"),
        }
        append_jsonl(TRACKING_PATH, row)
    state["last_snapshot_at_epoch"] = int(now.timestamp())
    state["last_snapshot_at"] = now.isoformat()


def incident_kind(text: str) -> str:
    upper = text.upper()
    if any(x in upper for x in ["BUSTED", "CRITICAL", "FAILED", "TIMEOUT-BLEED", "JOIN FAILED"]):
        return "critical"
    return "incident"


def _chart_label(comp: dict[str, Any]) -> str:
    name = str(comp.get("name") or comp.get("id") or "competition")
    season = comp.get("seasonNumber") or comp.get("season") or "?"
    if "playground" in name.lower():
        prefix = "Playground"
    elif "tournament" in name.lower():
        prefix = "Tournament"
    else:
        prefix = name.replace("[Poker]", "").strip() or "Poker"
    return f"{prefix} S{season}"


def _active_registered_pvp_comps(comps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        c for c in comps
        if c.get("registered") and c.get("kind") in {"playground", "tournament"} and c.get("id")
    ]


def render_watchdog_equity_charts(comps: list[dict[str, Any]]) -> list[str]:
    """Render current Playground/Tournament charts for an emitted alert.

    This runs only after incident dedupe says a Telegram alert will be emitted,
    so timestamped chart paths do not poison the fingerprint and create repeat
    pages.  Failures are returned as text instead of blocking the alert.
    """
    chart_script = Path.home() / ".hermes" / "skills" / "poker-bot" / "arena-chip-stack-chart" / "scripts" / "arena_chip_stack_chart.py"
    if not chart_script.exists():
        return [f"⚠️ Equity chart generation skipped: script missing at {chart_script}"]
    python = str(PYTHON if PYTHON.exists() else sys.executable)
    lines: list[str] = []
    for comp in _active_registered_pvp_comps(comps):
        cid = str(comp.get("id"))
        label = _chart_label(comp)
        try:
            proc = subprocess.run(
                [python, str(chart_script), "--competition-id", cid, "--outdir", "reports/watchdog_charts"],
                cwd=str(ROOT),
                text=True,
                capture_output=True,
                timeout=120,
            )
        except Exception as exc:
            lines.append(f"⚠️ {label} equity chart failed: {type(exc).__name__}: {exc}")
            continue
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
            lines.append(f"⚠️ {label} equity chart failed: {err[0][:160]}")
            continue
        png = ""
        csv = ""
        for out_line in (proc.stdout or "").splitlines():
            if out_line.startswith("PNG "):
                png = out_line.removeprefix("PNG ").strip()
            elif out_line.startswith("CSV "):
                csv = out_line.removeprefix("CSV ").strip()
        if png:
            lines.append(f"📈 {label} equity chart: MEDIA:{png}")
            if csv:
                lines.append(f"CSV: {csv}")
        else:
            lines.append(f"⚠️ {label} equity chart produced no PNG")
    return lines


def apply_supervisor_risk_halts(out: str, comps: list[dict[str, Any]], state: dict[str, Any]) -> list[str]:
    """Convert supervisor bankroll-risk signals into durable Tournament halts.

    Playground remains non-fatal by default: it may still receive legacy timed
    join pauses, but no hard halt file is written unless explicitly configured
    in src.tournament_circuit_breaker.
    """
    upper = out.upper()
    if "DRAWDOWN" not in upper and "BUSTED" not in upper:
        return []
    messages: list[str] = []
    for comp in comps:
        if not comp.get("registered"):
            continue
        cid = comp["id"]
        if comp.get("kind") == "tournament":
            if not supervisor_output_is_hard_halt_signal(out, comp):
                continue
            already_halted, _halt_reason = is_halted(cid, HALT_DIR)
            if already_halted:
                continue
            path = record_halt(
                comp,
                "TOURNAMENT_DRAWDOWN_50: supervisor reported bankroll-risk incident; halt further Tournament play pending human investigation",
                {"supervisor_signal": out[:1000]},
                halt_dir=HALT_DIR,
                source="all_games_watchdog.supervisor",
            )
            messages.append(f"🛑 HARD HALT recorded for {comp.get('name')} ({cid}): {path}")
        elif comp.get("kind") == "playground":
            # Keep existing non-fatal monitor/pause behavior only when config opts in.
            continue
    return messages


def main() -> int:
    from src.arena_client import ArenaClient

    state: dict[str, Any] = load_json(STATE_PATH, {"incidents": {}, "tournaments": {}})
    messages: list[str] = []
    evidence: dict[str, Any] = {"source": "all_games_watchdog", "started_at": utcnow().isoformat()}

    try:
        client = ArenaClient(credentials_path=str(CREDS))
        comps = active_competitions(client)
        evidence["active_competitions"] = comps

        for comp in comps:
            messages.extend(maybe_join_pvp(client, comp, state))

        if performance_snapshot_due(state):
            write_performance_snapshot(client, comps, state)
            evidence["performance_snapshot_written"] = str(TRACKING_PATH)

    except Exception as exc:
        messages.append(f"🔴 ARENA DISCOVERY FAILED: {type(exc).__name__}: {exc}")
        evidence["discovery_error"] = f"{type(exc).__name__}: {exc}"

    try:
        code, out, err = run_supervisor()
    except subprocess.TimeoutExpired as exc:
        raw_out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        raw_err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code, out, err = 124, str(raw_out).strip(), str(raw_err).strip()

    evidence["supervisor_returncode"] = code
    evidence["supervisor_stdout"] = out
    evidence["supervisor_stderr"] = err
    if any(token in out for token in ["BIG LOSS", "BOARD-PAIR TRAP", "PATTERN", "DRAWDOWN"]):
        evidence["loss_tracking_state"] = load_json(LOSS_TRACKING_PATH, {})
    hard_halt_messages = apply_supervisor_risk_halts(out, evidence.get("active_competitions", []), state)
    messages.extend(hard_halt_messages)
    if should_trip_circuit_from_supervisor(out):
        for comp in evidence.get("active_competitions", []):
            if (
                comp.get("registered")
                and comp.get("kind") == "playground"
                and supervisor_output_mentions_comp(out, comp)
            ):
                messages.append(trip_circuit_breaker(state, comp["id"], "supervisor reported bankroll-risk incident"))
    filtered_out = filter_known_supervisor_halts(out, evidence.get("active_competitions", []))
    if filtered_out:
        messages.append(filtered_out)
    if code != 0:
        messages.append(f"🔴 SUPERVISOR FAILED exit={code}: {err[:500] or 'no stderr'}")

    state["last_run_at"] = utcnow().isoformat()
    save_json(STATE_PATH, state)

    report_body = "\n".join(m for m in messages if m.strip()).strip()
    if not report_body:
        return 0

    normalized = normalize_incident_text(report_body)
    kind = incident_kind(normalized)
    fp = fingerprint(kind, normalized)
    if not should_emit(state, fp):
        save_json(STATE_PATH, state)
        return 0

    mark_emitted(state, fp)
    bundle = write_bundle(fp, report_body, evidence)
    chart_lines = render_watchdog_equity_charts(evidence.get("active_competitions", []))
    save_json(STATE_PATH, state)
    output_lines = [
        f"🚨 All Games Watchdog ({ts()}):",
        report_body,
        f"Incident bundle: {bundle}",
    ]
    if chart_lines:
        output_lines.append("Equity charts:")
        output_lines.extend(chart_lines)
    print("\n".join(output_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
