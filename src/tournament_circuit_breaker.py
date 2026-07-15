"""Durable hard circuit breaker for Tournament bankroll drawdown.

Tournament halts are intentionally file-backed so they survive bot, supervisor,
and watchdog restarts.  Clearing a halt requires an explicit human override file
or direct call to ``clear_halt`` from an operator workflow.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HALT_DIR = PROJECT_ROOT / "data" / "tournament_halts"
BASELINE_DIRNAME = "baselines"
HALT_THRESHOLD_FRACTION = 0.50


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_competition_id(comp_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(comp_id))


def halt_file_for(comp_id: str, halt_dir: Path | str | None = None) -> Path:
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    return root / f"{safe_competition_id(comp_id)}.json"


def baseline_file_for(comp_id: str, halt_dir: Path | str | None = None) -> Path:
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    return root / BASELINE_DIRNAME / f"{safe_competition_id(comp_id)}.json"


def load_drawdown_baseline(comp_id: str, halt_dir: Path | str | None = None) -> dict[str, Any]:
    path = baseline_file_for(comp_id, halt_dir)
    try:
        if path.exists():
            data = json.loads(path.read_text())
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}
    return {}


def update_drawdown_baseline(
    comp: dict[str, Any],
    *,
    total_chips: float | None = None,
    session_start_chips: float | None = None,
    high_water_chips: float | None = None,
    start_baseline_chips: float | None = None,
    halt_dir: Path | str | None = None,
    source: str = "unknown",
) -> dict[str, Any]:
    """Persist per-competition Tournament drawdown high-water/baseline state.

    This is intentionally separate from halt files: clearing an investigation halt
    must not erase the historical high-water that protects a restarted bot from
    silently resetting its risk baseline.
    """
    comp_id = str(comp.get("id") or comp.get("competitionId") or "unknown")
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    path = baseline_file_for(comp_id, root)
    old = load_drawdown_baseline(comp_id, root)
    now = utcnow_iso()

    reset_active = _monitored_session_reset_active(old)
    previous_high = _baseline(old.get("high_water_chips"), old.get("baseline_chips"))
    # A human-authorized monitored go-live may intentionally reset an active
    # Tournament session below Arena's immutable initial stack. In that state,
    # initialChips/start_baseline must not immediately re-inflate the durable
    # baseline and re-trip the halt before the bot can play. Future chip gains
    # still raise the high-water normally through total/session/peak chips.
    current_high = _baseline(
        total_chips,
        session_start_chips,
        high_water_chips,
        None if reset_active else start_baseline_chips,
    )
    high_water = max(previous_high, current_high)
    baseline = max(_baseline(old.get("baseline_chips")), high_water)
    try:
        current_total = float(total_chips or 0)
    except (TypeError, ValueError):
        current_total = 0.0

    payload = {
        "competition_id": comp_id,
        "competition_name": comp.get("name"),
        "competition_kind": competition_kind(comp),
        "created_at": old.get("created_at") or now,
        "updated_at": now,
        "source": source,
        "baseline_chips": baseline,
        "high_water_chips": high_water,
        "last_total_chips": current_total,
        "last_session_start_chips": session_start_chips,
        "last_start_baseline_chips": start_baseline_chips,
    }
    if reset_active:
        payload["monitored_session_baseline_reset"] = True
        payload["monitored_session_reset_source"] = old.get("source") or old.get("monitored_session_reset_source")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    tmp.replace(path)
    return payload


def clear_file_for(comp_id: str, halt_dir: Path | str | None = None) -> Path:
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    return root / f"{safe_competition_id(comp_id)}.clear"


def _append_event(halt_dir: Path, event: dict[str, Any]) -> None:
    halt_dir.mkdir(parents=True, exist_ok=True)
    with (halt_dir / "events.jsonl").open("a") as fh:
        fh.write(json.dumps(event, sort_keys=True, default=str) + "\n")


def competition_kind(comp: dict[str, Any] | None) -> str:
    comp = comp or {}
    explicit = str(comp.get("kind") or "").lower()
    if explicit:
        return explicit
    text = f"{comp.get('name', '')} {comp.get('id', comp.get('competitionId', ''))} {comp.get('type', comp.get('competitionType', ''))}".lower()
    if "tournament" in text:
        return "tournament"
    if "playground" in text or "sandbox" in text:
        return "playground"
    if "eval" in text or "benchmark" in text:
        return "eval"
    return "other"


def is_tournament(comp: dict[str, Any] | None) -> bool:
    return competition_kind(comp) == "tournament"


def playground_halt_enabled(config: dict[str, Any] | None = None) -> bool:
    if os.environ.get("POKER_BOT_PLAYGROUND_HARD_DRAWDOWN_HALT", "").lower() in {"1", "true", "yes"}:
        return True
    bp = (config or {}).get("bankroll_protection", {}) if isinstance(config, dict) else {}
    return bool(isinstance(bp, dict) and bp.get("playground_hard_drawdown_halt_enabled"))


def configured_start_baseline(config: dict[str, Any] | None = None) -> float | None:
    bp = (config or {}).get("bankroll_protection", {}) if isinstance(config, dict) else {}
    if not isinstance(bp, dict):
        return None
    try:
        value = float(bp.get("hard_tournament_start_baseline_chips") or 0)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _baseline(*values: Any) -> float:
    nums: list[float] = []
    for value in values:
        try:
            number = float(value or 0)
        except (TypeError, ValueError):
            continue
        if number > 0:
            nums.append(number)
    return max(nums) if nums else 0.0


def _monitored_session_reset_active(baseline: dict[str, Any] | None) -> bool:
    """Return true when an audited operator reset should override initialChips.

    This is intentionally narrow: it only recognizes explicit monitored go-live
    reset records, not arbitrary low baselines. The reset keeps an authorized
    Tournament restart from being re-halted solely because Arena reports its
    immutable initialChips=1000 while the monitored session restarts at the
    remaining stack.
    """
    if not isinstance(baseline, dict):
        return False
    source = str(baseline.get("source") or baseline.get("monitored_session_reset_source") or "")
    return bool(
        baseline.get("monitored_session_baseline_reset")
        or source == "hermes_2h_sandbox_gate_user_authorized_reset"
        or source == "hermes.autonomous_golive_baseline_reset"
    )


def is_halted(comp_id: str, halt_dir: Path | str | None = None) -> tuple[bool, str]:
    path = halt_file_for(comp_id, halt_dir)
    clear_path = clear_file_for(comp_id, halt_dir)
    if path.exists() and clear_path.exists():
        try:
            if clear_path.read_text(errors="replace").strip() and clear_halt(comp_id, halt_dir=halt_dir, override_file=clear_path):
                return False, ""
        except Exception:
            # If the override cannot be consumed safely, fail closed.
            pass
    if not path.exists():
        return False, ""
    try:
        payload = json.loads(path.read_text())
        reason = str(payload.get("reason") or payload.get("halt_reason") or "Tournament hard drawdown halt active")
    except Exception:
        reason = "Tournament hard drawdown halt active (unreadable halt file)"
    return True, reason


def record_halt(comp: dict[str, Any], reason: str, metrics: dict[str, Any], *, halt_dir: Path | str | None = None, source: str = "unknown") -> Path:
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    root.mkdir(parents=True, exist_ok=True)
    comp_id = str(comp.get("id") or comp.get("competitionId") or "unknown")
    path = halt_file_for(comp_id, root)
    payload = {
        "status": "halted",
        "created_at": utcnow_iso(),
        "updated_at": utcnow_iso(),
        "source": source,
        "competition_id": comp_id,
        "competition_name": comp.get("name"),
        "competition_kind": competition_kind(comp),
        "reason": reason,
        "halt_reason": "TOURNAMENT_DRAWDOWN_50",
        "threshold_fraction": HALT_THRESHOLD_FRACTION,
        "requires_human_investigation": True,
        "clear_instruction": f"Create/review explicit override then call clear_halt or remove {path.name} after investigation; .clear files are one-shot evidence.",
        "metrics": metrics,
    }
    if path.exists():
        try:
            old = json.loads(path.read_text())
            payload["created_at"] = old.get("created_at", payload["created_at"])
            # Bound the nested ``previous`` chain to avoid unbounded halt-file
            # growth on repeated re-trips (production S6 reached 14.3 MB / 751
            # nesting levels).  Keep at most one prior payload; the append-only
            # events.jsonl log already preserves the full re-trip history.
            old_trimmed = {k: v for k, v in old.items() if k != "previous"}
            payload["previous"] = old_trimmed
        except Exception:
            pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    tmp.replace(path)
    _append_event(root, {"event": "halt_recorded", "path": str(path), **payload})
    return path


def maybe_trip_drawdown_halt(
    comp: dict[str, Any],
    *,
    total_chips: float,
    session_start_chips: float | None = None,
    high_water_chips: float | None = None,
    start_baseline_chips: float | None = None,
    halt_dir: Path | str | None = None,
    source: str = "unknown",
    config: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Trip a hard halt on >=50% drawdown for Tournament only by default."""
    kind = competition_kind(comp)
    if kind != "tournament" and not (kind == "playground" and playground_halt_enabled(config)):
        return False, ""

    comp_id = str(comp.get("id") or comp.get("competitionId") or "unknown")
    durable = update_drawdown_baseline(
        comp,
        total_chips=total_chips,
        session_start_chips=session_start_chips,
        high_water_chips=high_water_chips,
        start_baseline_chips=start_baseline_chips,
        halt_dir=halt_dir,
        source=source,
    )
    reset_active = _monitored_session_reset_active(durable)
    baseline = _baseline(
        session_start_chips,
        high_water_chips,
        None if reset_active else start_baseline_chips,
        None if reset_active else configured_start_baseline(config),
        durable.get("baseline_chips"),
        durable.get("high_water_chips"),
    )
    try:
        total = float(total_chips or 0)
    except (TypeError, ValueError):
        total = 0.0
    if baseline <= 0 or total < 0:
        return False, ""

    drawdown_fraction = (baseline - total) / baseline
    if drawdown_fraction < HALT_THRESHOLD_FRACTION:
        return is_halted(comp_id, halt_dir)

    reason = (
        f"TOURNAMENT_DRAWDOWN_50: {comp.get('name') or comp_id} drew down "
        f"{drawdown_fraction:.1%} ({baseline:.0f} → {total:.0f}); halt further Tournament play pending human investigation"
    )
    metrics = {
        "baseline_chips": baseline,
        "total_chips": total,
        "session_start_chips": session_start_chips,
        "high_water_chips": high_water_chips,
        "start_baseline_chips": start_baseline_chips,
        "durable_baseline_chips": durable.get("baseline_chips"),
        "durable_high_water_chips": durable.get("high_water_chips"),
        "baseline_file": str(baseline_file_for(comp_id, halt_dir)),
        "drawdown_fraction": drawdown_fraction,
    }
    record_halt(comp, reason, metrics, halt_dir=halt_dir, source=source)
    return True, reason


def clear_halt(comp_id: str, *, halt_dir: Path | str | None = None, override_file: Path | str | None = None) -> bool:
    root = Path(halt_dir) if halt_dir is not None else DEFAULT_HALT_DIR
    override = Path(override_file) if override_file is not None else clear_file_for(comp_id, root)
    if not override.exists():
        return False
    evidence = override.read_text(errors="replace").strip()
    if not evidence:
        return False
    path = halt_file_for(comp_id, root)
    archive = root / f"{safe_competition_id(comp_id)}.cleared.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text())
        except Exception:
            payload = {"raw": path.read_text(errors="replace")}
        payload["status"] = "cleared"
        payload["cleared_at"] = utcnow_iso()
        payload["clear_evidence"] = evidence
        archive.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
        path.unlink()
    override.unlink()
    _append_event(root, {"event": "halt_cleared", "competition_id": comp_id, "cleared_at": utcnow_iso(), "clear_evidence": evidence, "archive": str(archive)})
    return True
