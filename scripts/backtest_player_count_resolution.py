#!/usr/bin/env python3
"""Backtest player-count resolution effects on historical postflop decisions.

Replays historical multiway postflop log rows twice:
  1. current behavior with the recorded num_players
  2. legacy/failure-mode behavior forcing num_players=2

This is intentionally narrow: it validates that dynamic player count avoids false
heads-up aggression without broadly retuning strategy.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.postflop import decide_postflop, make_table_state

POSTFLOP = {"flop", "turn", "river"}
AGGRESSIVE = {"raise", "all_in"}
PASSIVE = {"check", "call", "fold"}


def iter_records(hand_log_dir: Path):
    for path in sorted(hand_log_dir.rglob("*.jsonl")):
        with path.open(errors="ignore") as f:
            for line_no, line in enumerate(f, 1):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                rec["_source"] = f"{path}:{line_no}"
                yield rec


def table_state(rec: dict[str, Any], num_players: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "hole_cards": rec.get("hole_cards") or rec.get("cards") or ["Ah", "Ks"],
        "board": rec.get("board") or rec.get("community_cards") or [],
        "pot": float(rec.get("pot") or 0),
        "current_bet": float(rec.get("to_call") or rec.get("current_bet") or 0),
        "my_stack": float(rec.get("my_stack") or rec.get("stack") or 0),
        "position": str(rec.get("position") or "CO"),
        "num_players": num_players,
        "street": str(rec.get("street") or "flop").lower(),
        "is_preflop_raiser": bool(rec.get("is_preflop_raiser") or rec.get("pfr") or False),
        "bb": float(rec.get("bb") or rec.get("big_blind") or 10),
    }
    allowed_actions = rec.get("allowed_actions")
    if allowed_actions:
        kwargs["allowed_actions"] = allowed_actions
    return make_table_state(**kwargs)


def replay(rec: dict[str, Any], n: int):
    return decide_postflop(table_state(rec, n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-log-dir", default="hand_logs")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--outdir", default="reports/backtest_player_count_20260628")
    args = ap.parse_args()

    rows = []
    errors = 0
    considered = 0
    skipped = 0
    action_old = Counter()
    action_new = Counter()
    transitions = Counter()
    risk_reduced = 0
    aggression_added = 0
    unchanged = 0

    for rec in iter_records(Path(args.hand_log_dir)):
        street = str(rec.get("street") or "").lower()
        n = rec.get("num_players") or rec.get("playerCount")
        if street not in POSTFLOP or not isinstance(n, int) or n <= 2:
            continue
        if len(rows) >= args.limit:
            break
        considered += 1
        try:
            old = replay(rec, 2)
            new = replay(rec, n)
        except Exception as exc:
            errors += 1
            if len(rows) < 20:
                rows.append({"source": rec.get("_source"), "error": str(exc)[:120]})
            continue
        old_a = old.action
        new_a = new.action
        action_old[old_a] += 1
        action_new[new_a] += 1
        transitions[(old_a, new_a)] += 1
        if old_a == new_a:
            unchanged += 1
        if old_a in AGGRESSIVE and new_a in PASSIVE:
            risk_reduced += 1
        if old_a in PASSIVE and new_a in AGGRESSIVE:
            aggression_added += 1
        if old_a != new_a and len(rows) < 50:
            rows.append({
                "source": rec.get("_source"),
                "street": street,
                "num_players": n,
                "hole": rec.get("hole_cards"),
                "board": rec.get("board"),
                "pot": rec.get("pot"),
                "to_call": rec.get("to_call"),
                "stack": rec.get("my_stack"),
                "old_action_forced_hu": old_a,
                "new_action_actual_count": new_a,
                "old_reason": getattr(old, "reasoning", "")[:160],
                "new_reason": getattr(new, "reasoning", "")[:160],
            })

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "considered_multiway_postflop": considered,
        "replayed": sum(action_new.values()),
        "errors": errors,
        "unchanged": unchanged,
        "changed": sum(action_new.values()) - unchanged,
        "risk_reduced_aggressive_to_passive": risk_reduced,
        "aggression_added_passive_to_aggressive": aggression_added,
        "old_forced_hu_actions": dict(action_old),
        "new_actual_count_actions": dict(action_new),
        "top_transitions": [
            {"old": k[0], "new": k[1], "count": v}
            for k, v in transitions.most_common(20)
        ],
        "samples": rows,
    }
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = outdir / f"player_count_resolution_{stamp}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"REPORT {out}")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
