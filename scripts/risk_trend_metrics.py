#!/usr/bin/env python3
"""Risk trend metrics shared by optimizer, backtests, and watchdogs.

These helpers intentionally use simple observable quantities (stack deltas and
logged decisions) so they can run on live snapshots, CSV equity curves, and
local replay logs without a full poker simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable
import csv
import json


@dataclass(frozen=True)
class StackTrendReport:
    samples: int
    start: float
    end: float
    delta: float
    pct_drop: float
    peak: float
    peak_to_end_drop: float
    materially_negative: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BigLossSmallWinReport:
    hands: int
    wins: int
    losses: int
    avg_win: float
    avg_loss_abs: float
    big_loss_small_win_ratio: float
    big_losses: int
    small_wins: int
    failed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MediumPotBetFoldBleedReport:
    decisions: int
    incidents: int
    total_exposure: float
    failed: bool
    examples: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _table_no(row: dict[str, Any]) -> int:
    return int(_num(row.get("tableNumber") or row.get("table") or row.get("table_number"), 0))


def stack_samples_from_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        {
            "table": _table_no(r),
            "stack": _num(r.get("stackChips") or r.get("stack") or r.get("totalChips")),
            "ts": r.get("endedAt") or r.get("ts"),
        }
        for r in rows
        if (r.get("stackChips") or r.get("stack") or r.get("totalChips")) not in (None, "")
    ]


def stack_deltas(samples: Iterable[dict[str, Any]]) -> list[float]:
    ordered = sorted(list(samples), key=lambda r: (_table_no(r), str(r.get("ts") or "")))
    stacks = [
        _num(r.get("stack") or r.get("my_stack") or r.get("stackChips") or r.get("totalChips"), 0)
        for r in ordered
        if _num(r.get("stack") or r.get("my_stack") or r.get("stackChips") or r.get("totalChips"), 0) > 0
    ]
    return [b - a for a, b in zip(stacks, stacks[1:])]


def detect_stack_trend(
    samples: Iterable[dict[str, Any]],
    *,
    min_samples: int = 20,
    max_pct_drop: float = 0.10,
    max_peak_to_end_drop: float = 0.20,
) -> StackTrendReport:
    ordered = sorted(list(samples), key=lambda r: (_table_no(r), str(r.get("ts") or "")))
    stacks = [_num(r.get("stack"), 0) for r in ordered if _num(r.get("stack"), 0) > 0]
    if not stacks:
        return StackTrendReport(0, 0, 0, 0, 0, 0, 0, False)
    start, end, peak = stacks[0], stacks[-1], max(stacks)
    delta = end - start
    pct_drop = max(0.0, -delta / start) if start > 0 else 0.0
    peak_to_end_drop = max(0.0, (peak - end) / peak) if peak > 0 else 0.0
    materially_negative = (
        len(stacks) >= min_samples
        and (pct_drop >= max_pct_drop or peak_to_end_drop >= max_peak_to_end_drop)
    )
    return StackTrendReport(len(stacks), start, end, delta, pct_drop, peak, peak_to_end_drop, materially_negative)


def big_loss_small_win_metric(
    deltas: Iterable[float],
    *,
    ratio_limit: float = 2.5,
    big_loss_abs: float = 150.0,
    small_win_abs: float = 75.0,
    min_losses: int = 3,
) -> BigLossSmallWinReport:
    vals = [float(d) for d in deltas if float(d) != 0.0]
    wins = [d for d in vals if d > 0]
    losses = [-d for d in vals if d < 0]
    big_loss_values = [d for d in losses if d >= big_loss_abs]
    small_win_values = [d for d in wins if d <= small_win_abs]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss_abs = sum(losses) / len(losses) if losses else 0.0
    # Collapse mode is specifically tail losses dwarfing ordinary wins.  Use
    # the big-loss tail over small-win baseline when both exist; otherwise fall
    # back to overall average loss/win so synthetic/unit data still behaves.
    numerator = (sum(big_loss_values) / len(big_loss_values)) if big_loss_values else avg_loss_abs
    denominator = (sum(small_win_values) / len(small_win_values)) if small_win_values else avg_win
    ratio = (numerator / denominator) if denominator > 0 else (999.0 if losses else 0.0)
    big_losses = len(big_loss_values)
    small_wins = len(small_win_values)
    failed = len(losses) >= min_losses and ratio > ratio_limit and big_losses >= min_losses and small_wins >= max(1, len(wins) * 0.50)
    return BigLossSmallWinReport(len(vals), len(wins), len(losses), avg_win, avg_loss_abs, ratio, big_losses, small_wins, failed)


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def medium_pot_bet_fold_bleed_metric(
    rows: Iterable[dict[str, Any]],
    *,
    min_incidents: int = 3,
    min_total_exposure: float = 150.0,
    max_examples: int = 20,
) -> MediumPotBetFoldBleedReport:
    """Detect MEDIUM-strength medium-pot lines that put chips in then fold.

    Groups decisions by table_id/hand_id root.  A bleed incident requires an
    earlier bet/raise/call with MEDIUM relative strength in a pot between ~6-60BB
    (assuming bb=10 when absent), followed by a fold in the same hand.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    decisions = 0
    for row in rows:
        decisions += 1
        key = str(row.get("table_id") or row.get("tableNumber") or row.get("hand_id") or "")
        if not key:
            continue
        groups.setdefault(key, []).append(row)

    incidents = 0
    total_exposure = 0.0
    examples: list[dict[str, Any]] = []
    for hand_rows in groups.values():
        exposure = 0.0
        saw_medium_put_money = False
        first_put_money: dict[str, Any] | None = None
        for row in hand_rows:
            action = str(row.get("action_taken") or "").lower().replace("-", "_")
            rel = str(row.get("relative_strength") or "").upper()
            bb = max(1.0, _num(row.get("bb"), 10.0))
            pot_bb = _num(row.get("pot"), 0.0) / bb
            amount = _num(row.get("amount") or row.get("to_call") or row.get("bet_amount"), 0.0)
            if action in {"bet", "raise", "call", "all_in"} and rel == "MEDIUM" and 6.0 <= pot_bb <= 60.0 and amount > 0:
                saw_medium_put_money = True
                if first_put_money is None:
                    first_put_money = row
                exposure += amount
            elif action == "fold" and saw_medium_put_money:
                incidents += 1
                total_exposure += exposure
                if len(examples) < max_examples:
                    put = first_put_money or {}
                    examples.append({
                        "key": str(put.get("table_id") or put.get("tableNumber") or put.get("hand_id") or ""),
                        "first_source": put.get("_source"),
                        "fold_source": row.get("_source"),
                        "exposure": exposure,
                        "put_street": put.get("street"),
                        "fold_street": row.get("street"),
                        "hole_cards": put.get("hole_cards"),
                        "board": put.get("board"),
                        "put_action": put.get("action_taken"),
                        "put_amount": put.get("amount") or put.get("to_call") or put.get("bet_amount"),
                        "put_pot": put.get("pot"),
                        "put_relative_strength": put.get("relative_strength"),
                        "put_equity": put.get("hand_equity"),
                        "put_reasoning": str(put.get("reasoning") or "")[:180],
                        "fold_pot": row.get("pot"),
                        "fold_relative_strength": row.get("relative_strength"),
                        "fold_equity": row.get("hand_equity"),
                        "fold_reasoning": str(row.get("reasoning") or "")[:180],
                    })
                break
    failed = incidents >= min_incidents and total_exposure >= min_total_exposure
    return MediumPotBetFoldBleedReport(decisions, incidents, total_exposure, failed, examples)
