#!/usr/bin/env python3
"""Deterministic live-session collector for poker-bot ops analysis.

Reads bot logs and optional hand-log JSONL, emits a stable JSON summary.  This is
intentionally non-LLM and side-effect free so watchdogs/backtests can reuse it.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CHIP_START_RE = re.compile(r"^(\d\d:\d\d:\d\d).*STARTUP SYNC from API: .*total=(\d+(?:\.\d+)?), hands=(\d+)")
CHIP_AUDIT_RE = re.compile(r"^(\d\d:\d\d:\d\d).*CHIP AUDIT: .*\(total=(\d+(?:\.\d+)?)\)")
ACTION_RE = re.compile(r"^(\d\d:\d\d:\d\d).*Action submitted: table=(\S+) action=(\w[\w-]*) amount=([^ ]+) conf=([0-9.]+)")
RISK_RE = re.compile(r"^(\d\d:\d\d:\d\d).*RISK_OVERLAY_(?:BLOCK|DOWNGRADE) (.*)$")
API_ERR_RE = re.compile(r"^(\d\d:\d\d:\d\d).*(Server error 5\d\d|Failed to get pending actions|Failed to poll benchmark status|Request failed:|Rate limited 429|deadline expired|Deadline pressure)")


def _load_hand_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def collect(log_path: Path, hand_log_path: Path | None = None) -> dict[str, Any]:
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    chip_curve: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    risk_events: list[dict[str, Any]] = []
    api_events: list[dict[str, Any]] = []

    for line in text.splitlines():
        if m := CHIP_START_RE.search(line):
            chip_curve.append({"ts": m.group(1), "chips": float(m.group(2)), "hands": int(m.group(3)), "source": "startup"})
        elif m := CHIP_AUDIT_RE.search(line):
            chip_curve.append({"ts": m.group(1), "chips": float(m.group(2)), "hands": None, "source": "audit"})
        if m := ACTION_RE.search(line):
            amount_raw = m.group(4)
            actions.append({
                "ts": m.group(1), "table_id": m.group(2), "action": m.group(3),
                "amount": None if amount_raw == "None" else float(amount_raw),
                "confidence": float(m.group(5)),
            })
        if m := RISK_RE.search(line):
            risk_events.append({"ts": m.group(1), "message": m.group(2)})
        if m := API_ERR_RE.search(line):
            api_events.append({"ts": m.group(1), "message": m.group(2)})

    chip_curve.sort(key=lambda p: p["ts"])
    action_counts = Counter(a["action"] for a in actions)
    by_hour: dict[str, Counter] = defaultdict(Counter)
    for a in actions:
        by_hour[a["ts"][:2]][a["action"]] += 1

    drops: list[dict[str, Any]] = []
    for prev, cur in zip(chip_curve, chip_curve[1:]):
        delta = cur["chips"] - prev["chips"]
        if delta <= -75:
            drops.append({"from_ts": prev["ts"], "to_ts": cur["ts"], "from": prev["chips"], "to": cur["chips"], "delta": delta})

    hand_rows = _load_hand_rows(hand_log_path)
    hand_action_counts = Counter(str(r.get("action_taken", "")) for r in hand_rows if r.get("action_taken"))
    raise_sizes = [float(r.get("amount") or 0) for r in hand_rows if str(r.get("action_taken")) in {"raise", "bet", "all_in", "all-in"}]

    current = chip_curve[-1] if chip_curve else None
    high = max(chip_curve, key=lambda p: p["chips"], default=None)
    low = min(chip_curve, key=lambda p: p["chips"], default=None)
    initial = chip_curve[0] if chip_curve else None

    return {
        "log_path": str(log_path),
        "hand_log_path": str(hand_log_path) if hand_log_path else None,
        "chip_curve": chip_curve,
        "initial": initial,
        "current": current,
        "high": high,
        "low": low,
        "delta_from_initial": (current["chips"] - initial["chips"]) if current and initial else None,
        "delta_from_high": (current["chips"] - high["chips"]) if current and high else None,
        "large_drops": drops,
        "actions": {"total": len(actions), "counts": dict(action_counts), "by_hour": {k: dict(v) for k, v in sorted(by_hour.items())}},
        "risk_events": risk_events,
        "api_events": {"total": len(api_events), "tail": api_events[-25:]},
        "hand_log": {
            "rows": len(hand_rows),
            "action_counts": dict(hand_action_counts),
            "raise_size": {
                "count": len(raise_sizes),
                "max": max(raise_sizes) if raise_sizes else None,
                "avg": (sum(raise_sizes) / len(raise_sizes)) if raise_sizes else None,
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--hand-log", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    data = collect(args.log, args.hand_log)
    text = json.dumps(data, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
