#!/usr/bin/env python3
"""Backtest/audit tournament risk overlay thresholds against Arena table history.

This is intentionally conservative: it does not pretend to know counterfactual EV.
It evaluates *observed risk exposures* by joining Arena completed-table outcomes to
local hand_logs decisions where available, then scores candidate overlay configs on:
- catastrophic losses blocked
- final bust blocked
- winning actions that would be blocked (alpha tax)
- cumulative observed P&L of blocked rows

Rows without a local decision log are still evaluated from outcome deltas when they
are large enough to be relevant, but are labelled source=outcome_only.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://arena.dev.fun/api/arena"

RANK_ORDER = "23456789TJQKA"


def hand_notation(cards: Iterable[str]) -> str:
    cards = list(cards or [])
    if len(cards) < 2:
        return ""
    c1, c2 = str(cards[0]), str(cards[1])
    r1, r2 = c1[0], c2[0]
    if RANK_ORDER.index(r1) < RANK_ORDER.index(r2):
        r1, r2 = r2, r1
        c1, c2 = c2, c1
    if r1 == r2:
        return r1 + r2
    suited = len(c1) > 1 and len(c2) > 1 and c1[1] == c2[1]
    return r1 + r2 + ("s" if suited else "o")


def parse_cards(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        return [x for x in value.replace(",", " ").split() if x]
    return []


def load_credentials(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def api_get(path: str, headers: Dict[str, str], **params: Any) -> Any:
    if requests is None:
        raise RuntimeError("requests is required for live API fetch")
    r = requests.get(f"{BASE}{path}", headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_tables(competition_id: str, creds: Dict[str, Any], limit: int = 100) -> List[Dict[str, Any]]:
    headers = {"x-arena-api-key": creds["apiKey"]}
    out: List[Dict[str, Any]] = []
    offset = 0
    while True:
        data = api_get("/texas/recent-tables", headers, competitionId=competition_id, limit=limit, offset=offset)
        if isinstance(data, list):
            page = data
            has_more = False
        else:
            page = data.get("data", [])
            has_more = bool(data.get("hasMore"))
        out.extend(page)
        if not has_more or not page:
            break
        offset += limit
    return sorted(out, key=lambda t: t.get("endedAt") or t.get("startedAt") or "")


def load_tables_from_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "tableNumber": int(r.get("tableNumber") or 0),
                "id": r.get("tableId"),
                "tableId": r.get("tableId"),
                "startedAt": r.get("startedAt"),
                "endedAt": r.get("endedAt"),
                "holeCards": parse_cards(r.get("holeCards")),
                "boardCards": parse_cards(r.get("boardCards")),
                "stackChips": int(float(r.get("stackChips") or 0)),
                "winner": r.get("winner", ""),
            })
    return rows


def our_stack_from_table(table: Dict[str, Any], agent_id: str = "") -> Optional[float]:
    seats = table.get("seats") or []
    for seat in seats:
        if agent_id and seat.get("agentId") == agent_id:
            return float(seat.get("stackChips") or 0)
    if "stackChips" in table:
        return float(table.get("stackChips") or 0)
    return None


def our_cards_from_table(table: Dict[str, Any], agent_id: str = "") -> List[str]:
    seats = table.get("seats") or []
    for seat in seats:
        if agent_id and seat.get("agentId") == agent_id:
            return parse_cards(seat.get("holeCards"))
    return parse_cards(table.get("holeCards"))


def table_id(table: Dict[str, Any]) -> str:
    return str(table.get("id") or table.get("tableId") or table.get("table_id") or "")


def table_num(table: Dict[str, Any]) -> int:
    try:
        return int(table.get("tableNumber") or table.get("number") or 0)
    except Exception:
        return 0


def load_hand_logs(log_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    by_table: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(log_dir.glob("run_*.jsonl")):
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = str(row.get("table_id") or "")
                if tid:
                    by_table.setdefault(tid, []).append(row)
    for rows in by_table.values():
        rows.sort(key=lambda r: r.get("timestamp", ""))
    return by_table


@dataclass(frozen=True)
class Policy:
    min_stack_multiple: float
    max_risk_pct: float
    max_facing_bb: float
    premium: Tuple[str, ...]

    @property
    def name(self) -> str:
        return (
            f"mult>={self.min_stack_multiple:g} risk<={self.max_risk_pct:.2f} "
            f"facing<={self.max_facing_bb:g} premium={'+'.join(self.premium)}"
        )


def decision_risk(row: Dict[str, Any], initial_chips: float, total_chips: float) -> Dict[str, Any]:
    action = str(row.get("action_taken") or "").lower().replace("-", "_")
    my_stack = float(row.get("my_stack") or 0)
    to_call = float(row.get("to_call") or 0)
    amount = float(row.get("amount") or 0)
    bb = float(row.get("bb") or 10)  # older logs omit bb; S3 blind was 10 in late bust window
    risk_amount = 0.0
    if action == "call":
        risk_amount = to_call or amount
    elif action in {"raise", "bet", "all_in"}:
        risk_amount = amount
    return {
        "street": row.get("street"),
        "action": action,
        "hand": hand_notation(row.get("hole_cards") or []),
        "relative_strength": row.get("relative_strength"),
        "my_stack": my_stack,
        "risk_amount": risk_amount,
        "risk_pct": risk_amount / max(my_stack, 1.0),
        "facing_bb": to_call / bb if bb > 0 and to_call > 0 else 0.0,
        "stack_multiple": total_chips / initial_chips if initial_chips else 1.0,
        "source": "decision_log",
    }


def outcome_risk(prev_stack: float, stack: float, table: Dict[str, Any], initial_chips: float) -> Dict[str, Any]:
    delta = stack - prev_stack
    loss = max(0.0, -delta)
    return {
        "street": "unknown",
        "action": "outcome_loss" if delta < 0 else "outcome_win",
        "hand": hand_notation(our_cards_from_table(table)),
        "relative_strength": None,
        "my_stack": prev_stack,
        "risk_amount": loss,
        "risk_pct": loss / max(prev_stack, 1.0),
        "facing_bb": 0.0,
        "stack_multiple": prev_stack / initial_chips if initial_chips else 1.0,
        "source": "outcome_only",
    }


def would_block(policy: Policy, risk: Dict[str, Any]) -> bool:
    if risk["stack_multiple"] < policy.min_stack_multiple:
        return False
    if risk["action"] in {"fold", "check"}:
        return False
    if risk["risk_pct"] < policy.max_risk_pct and risk["facing_bb"] < policy.max_facing_bb:
        return False
    hand = str(risk.get("hand") or "").upper()
    if str(risk.get("street") or "").lower() == "preflop" and hand in policy.premium:
        return False
    if str(risk.get("relative_strength") or "").upper() == "NUTS":
        return False
    return True


def build_events(tables: List[Dict[str, Any]], hand_logs: Dict[str, List[Dict[str, Any]]], initial_chips: float, agent_id: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    prev_stack: Optional[float] = None
    for t in tables:
        stack = our_stack_from_table(t, agent_id)
        if stack is None:
            continue
        tid = table_id(t)
        logs = hand_logs.get(tid, [])
        delta = None if prev_stack is None else stack - prev_stack
        if logs:
            for log in logs:
                risk = decision_risk(log, initial_chips, prev_stack if prev_stack is not None else stack)
                events.append({
                    **risk,
                    "tableNumber": table_num(t),
                    "tableId": tid,
                    "endedAt": t.get("endedAt"),
                    "stack_before": prev_stack,
                    "stack_after": stack,
                    "delta": delta,
                })
        elif prev_stack is not None:
            risk = outcome_risk(prev_stack, stack, t, initial_chips)
            # Keep only material outcome-only rows; tiny wins/losses do not inform ruin policy.
            if abs(delta or 0) >= 100 or risk["risk_pct"] >= 0.05:
                events.append({
                    **risk,
                    "tableNumber": table_num(t),
                    "tableId": tid,
                    "endedAt": t.get("endedAt"),
                    "stack_before": prev_stack,
                    "stack_after": stack,
                    "delta": delta,
                })
        prev_stack = stack
    return events


def score_policy(policy: Policy, events: List[Dict[str, Any]]) -> Dict[str, Any]:
    blocked = [e for e in events if would_block(policy, e)]
    blocked_losses = [e for e in blocked if (e.get("delta") or 0) < 0]
    blocked_wins = [e for e in blocked if (e.get("delta") or 0) > 0]
    final_bust_blocked = any(e.get("stack_after") == 0 and would_block(policy, e) for e in events)
    avoided_loss = sum(-(e.get("delta") or 0) for e in blocked_losses)
    alpha_tax = sum((e.get("delta") or 0) for e in blocked_wins)
    # Conservative objective: first block final bust, then maximize avoided loss minus alpha tax, penalize broad blocking.
    score = (100000 if final_bust_blocked else 0) + avoided_loss - alpha_tax - 10 * len(blocked)
    return {
        "policy": policy.name,
        "min_stack_multiple": policy.min_stack_multiple,
        "max_risk_pct": policy.max_risk_pct,
        "max_facing_bb": policy.max_facing_bb,
        "premium": "+".join(policy.premium),
        "blocked_count": len(blocked),
        "blocked_losses": len(blocked_losses),
        "blocked_wins": len(blocked_wins),
        "final_bust_blocked": final_bust_blocked,
        "avoided_loss": avoided_loss,
        "alpha_tax": alpha_tax,
        "net_observed": avoided_loss - alpha_tax,
        "score": score,
    }


def default_grid() -> List[Policy]:
    premiums = [("AA", "KK"), ("AA", "KK", "QQ"), ("AA", "KK", "AKS"), ("AA", "KK", "QQ", "AKS")]
    return [
        Policy(m, r, bb, p)
        for m, r, bb, p in itertools.product(
            [3.0, 4.0, 5.0, 6.0, 8.0],
            [0.10, 0.15, 0.20, 0.25, 0.30],
            [25.0, 50.0, 75.0, 100.0, 150.0],
            premiums,
        )
    ]


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition-id")
    ap.add_argument("--credentials", default=str(ROOT / ".arena-credentials"))
    ap.add_argument("--tables-csv", help="offline table-history CSV from arena-chip-stack-chart")
    ap.add_argument("--initial-chips", type=float, default=1000.0)
    ap.add_argument("--hand-log-dir", default=str(ROOT / "hand_logs"))
    ap.add_argument("--outdir", default=str(ROOT / "reports"))
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    agent_id = ""
    if args.tables_csv:
        tables = load_tables_from_csv(Path(args.tables_csv))
    else:
        if not args.competition_id:
            ap.error("--competition-id is required without --tables-csv")
        creds = load_credentials(Path(args.credentials))
        agent_id = creds.get("agentId", "")
        tables = fetch_tables(args.competition_id, creds)

    hand_logs = load_hand_logs(Path(args.hand_log_dir))
    events = build_events(tables, hand_logs, args.initial_chips, agent_id)
    results = sorted((score_policy(p, events) for p in default_grid()), key=lambda r: r["score"], reverse=True)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    scores_path = outdir / f"tournament_risk_overlay_grid_{ts}.csv"
    events_path = outdir / f"tournament_risk_overlay_events_{ts}.csv"
    md_path = outdir / f"tournament_risk_overlay_grid_{ts}.md"
    write_csv(scores_path, results)
    write_csv(events_path, events)

    best = results[: args.top]
    lines = [
        "# Tournament Risk Overlay Grid Audit",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Tables: {len(tables)}",
        f"Risk events evaluated: {len(events)}",
        f"Decision-log events: {sum(1 for e in events if e['source'] == 'decision_log')}",
        f"Outcome-only events: {sum(1 for e in events if e['source'] == 'outcome_only')}",
        "",
        "> This is an observed risk audit, not a full counterfactual poker simulator.",
        "",
        "| Rank | Policy | Blocks | Loss blocks | Win blocks | Final bust | Avoided loss | Alpha tax | Net observed |",
        "|---:|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for i, r in enumerate(best, 1):
        lines.append(
            f"| {i} | {r['policy']} | {r['blocked_count']} | {r['blocked_losses']} | "
            f"{r['blocked_wins']} | {r['final_bust_blocked']} | {r['avoided_loss']:.0f} | "
            f"{r['alpha_tax']:.0f} | {r['net_observed']:.0f} |"
        )
    current = Policy(6.0, 0.20, 25.0, ("AA", "KK"))
    current_score = score_policy(current, events)
    lines += [
        "",
        "## Current configured policy",
        "",
        json.dumps(current_score, indent=2),
        "",
        f"Scores CSV: `{scores_path}`",
        f"Events CSV: `{events_path}`",
    ]
    md_path.write_text("\n".join(lines) + "\n")

    print(f"TABLES {len(tables)}")
    print(f"EVENTS {len(events)} decision_log={sum(1 for e in events if e['source']=='decision_log')} outcome_only={sum(1 for e in events if e['source']=='outcome_only')}")
    print(f"TOP_POLICY {best[0]['policy']} score={best[0]['score']:.0f} net={best[0]['net_observed']:.0f} blocks={best[0]['blocked_count']}")
    print(f"CURRENT {current.name} score={current_score['score']:.0f} net={current_score['net_observed']:.0f} blocks={current_score['blocked_count']} final_bust={current_score['final_bust_blocked']}")
    print(f"REPORT {md_path}")
    print(f"SCORES {scores_path}")
    print(f"EVENTS {events_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
