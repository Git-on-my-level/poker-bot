#!/usr/bin/env python3
"""Shadow backtest / replay harness for ``AdaptiveStrategyAdvisor``.

Replays historical ``hand_logs/run_*.jsonl`` decision rows through
``AdaptiveStrategyAdvisor.recommend_for_decision`` (shadow-only) and emits an
aggregated JSON summary, plus optional CSV / JSONL detail. Read-only by
default — never writes anything unless an explicit output flag is set.

The replay pipeline per row:

    logged row ──▶ build_decision_context ──▶ DecisionContext
                                                  │
    all rows ───▶ compute_bot_regime_signals ──▶ BotRegime (single snapshot)
                                                  │
            AdaptiveStrategyAdvisor.recommend_for_decision(context, regime)
                                                  │
                                            AdaptiveDecisionAdvice
                                                  │
                                              BacktestRow
                                                  │
                            summarize(rows) ──▶ JSON summary

Reported aggregations (requirement 5):
  * counts by ``advisory_action``
  * counts by ``reason_code``
  * counts by ``module``
  * counts by ``risk_pct`` bucket
  * S4 leak proxy counts:
      - pot_building_medium_or_weak flagged   (anti_bpf + SHADOW_CHECK_INSTEAD)
      - strong_value_continue candidates      (SHADOW_CONTINUE_STRONG_VALUE)
      - risk_cap_blocks                       (module=risk_cap / RISK_CAP_BLOCKED)

CLI flags (requirement 6):
  --log-dir PATH        default hand_logs
  --max-files N         cap files processed (oldest-first)
  --since-date YYYY-MM-DD  include only rows on/after this date
  --json                print JSON summary to stdout
  --json-out PATH       write JSON summary to PATH
  --csv-out PATH        write one row per replayed decision (CSV)
  --details-out PATH    write one JSONL record per decision (full advice + ctx)
  --limit N             cap total rows replayed
  --bb-size N           big-blind size for regime math (default 10)

Defaults safe and read-only: with no flags the script reads ``hand_logs`` and
prints nothing to stdout (set ``--json`` to echo the summary).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptive_strategy import (
    AdaptiveDecisionAdvice,
    AdaptiveStrategyAdvisor,
    BotRegime,
    DecisionContext,
    OpponentBehaviorProfile,
    OpponentBehaviorType,
    classify_bot_regime,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BACKTEST_VERSION = "1.0.0"
DEFAULT_LOG_DIR = "hand_logs"
DEFAULT_BB_SIZE = 10
DEFAULT_ROLLING_WINDOW = 20

# Risk-pct buckets (boundaries 0 / 0.05 / 0.10 / 0.25 / 1.0).
RISK_PCT_BUCKETS: List[str] = [
    "0",
    "(0, 0.05]",
    "(0.05, 0.10]",
    "(0.10, 0.25]",
    "(0.25, 1.0]",
]
_RISK_PCT_BOUNDARIES: List[float] = [0.0, 0.05, 0.10, 0.25, 1.0]

# Poker decisions on these streets are eligible for replay.
REPLAY_STREETS = frozenset({"preflop", "flop", "turn", "river"})

# Filename pattern for hand_logs/run_*.jsonl
_RUN_FILE_RE = re.compile(r"^run_.*\.jsonl$")

# ISO date (YYYY-MM-DD) validator.
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class IterationStats:
    """Counters from reading hand-log files."""

    files_read: int = 0
    rows_skipped: int = 0


@dataclass
class BotRegimeSignals:
    """Pre-computed regime inputs derived from a chronological row stream."""

    high_water: float = 0.0
    rolling_deltas: List[float] = field(default_factory=list)
    build_pot_then_fold_rate: float = 0.0
    bpf_eligible_hands: int = 0
    bpf_count: int = 0


@dataclass
class BacktestRow:
    """One replayed decision + its shadow advisory. Serializes to CSV/JSONL."""

    timestamp: str
    hand_id: str
    street: str
    action_taken: str
    amount: int
    my_stack: float
    relative_strength: Optional[str]
    hand_tier: Optional[str]
    hand_equity: Optional[float]
    num_players: int
    advisory_action: str
    module: str
    reason_code: str
    confidence: float
    risk_pct: float
    risk_pct_bucket: str
    source: str
    # context + advice kept for JSONL detail output, excluded from CSV via
    # explicit column selection in ``write_csv``.
    context_snapshot: Dict[str, Any] = field(default_factory=dict)
    advice_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Iteration & filtering
# ---------------------------------------------------------------------------

def _parse_row_date(timestamp: str) -> Optional[str]:
    """Return the YYYY-MM-DD prefix of an ISO timestamp, or ``None`` if unparseable."""
    if not timestamp:
        return None
    # The first 10 chars of an ISO 8601 timestamp are YYYY-MM-DD.
    if len(timestamp) >= 10:
        prefix = timestamp[:10]
        if _DATE_RE.match(prefix):
            return prefix
    return None


def _discover_files(log_dir: Path) -> List[Path]:
    """Return ``run_*.jsonl`` files in *log_dir*, sorted oldest-first by name."""
    if not log_dir.exists() or not log_dir.is_dir():
        return []
    files = [p for p in log_dir.iterdir()
             if p.is_file() and _RUN_FILE_RE.match(p.name)]
    return sorted(files, key=lambda p: p.name)


def collect_decision_records(
    log_dir: Path,
    *,
    since_date: Optional[str] = None,
    max_files: Optional[int] = None,
    limit: int = 0,
) -> tuple[List[Dict[str, Any]], IterationStats]:
    """Load parsed decision rows plus honest file/skip counters.

    ``rows_skipped`` counts malformed JSON / non-dict rows / unsupported-street
    rows that were encountered in selected files. Date-filtered rows before
    ``since_date`` are treated as intentionally filtered rather than skipped.
    """
    files = _discover_files(log_dir)
    if max_files is not None and max_files >= 0:
        files = files[:max_files]
    stats = IterationStats(files_read=len(files), rows_skipped=0)
    records: List[Dict[str, Any]] = []
    emitted = 0
    for path in files:
        try:
            with path.open(errors="ignore") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        stats.rows_skipped += 1
                        continue
                    if not isinstance(rec, dict):
                        stats.rows_skipped += 1
                        continue
                    street = str(rec.get("street") or "").lower()
                    if street not in REPLAY_STREETS:
                        stats.rows_skipped += 1
                        continue
                    if since_date:
                        row_date = _parse_row_date(str(rec.get("timestamp") or ""))
                        if row_date is None or row_date < since_date:
                            continue
                    rec["_source"] = path.name
                    rec["_source_line"] = line_no
                    records.append(rec)
                    emitted += 1
                    if limit and emitted >= limit:
                        return records, stats
        except OSError as exc:
            logger.warning("could not read %s: %s", path, exc)
            stats.rows_skipped += 1
            continue
    return records, stats


def iter_decision_records(
    log_dir: Path,
    *,
    since_date: Optional[str] = None,
    max_files: Optional[int] = None,
    limit: int = 0,
) -> Iterator[Dict[str, Any]]:
    """Yield parsed decision rows from ``run_*.jsonl`` files in *log_dir*."""
    records, _stats = collect_decision_records(
        log_dir, since_date=since_date, max_files=max_files, limit=limit
    )
    yield from records


# ---------------------------------------------------------------------------
# DecisionContext builder
# ---------------------------------------------------------------------------

def _coerce_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _coerce_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_decision_context(row: Dict[str, Any], *, bb_size: int = DEFAULT_BB_SIZE) -> DecisionContext:
    """Map a logged decision row → :class:`DecisionContext`.

    Robust to missing / mistyped fields; falls back to safe defaults. The
    ``bb_size`` argument is accepted for symmetry with regime math but is not
    used here (the advisor consumes bb only via ``BotRegime``).
    """
    board = row.get("board") or []
    if isinstance(board, str):
        board = [b.strip() for b in board.replace(",", " ").split() if b.strip()]

    return DecisionContext(
        street=str(row.get("street") or "preflop").lower(),
        action=str(row.get("action_taken") or "check"),
        amount=_coerce_int(row.get("amount")),
        pot=_coerce_int(row.get("pot")),
        to_call=_coerce_int(row.get("to_call")),
        stack=_coerce_int(row.get("my_stack")),
        hand_equity=_coerce_float(row.get("hand_equity")),
        hand_tier=row.get("hand_tier"),
        relative_strength=row.get("relative_strength"),
        board=tuple(str(c) for c in board),
        num_players=int(row.get("num_players") or 2),
        opponent_id=row.get("opponent_id"),
    )


def build_opponent_profile(row: Dict[str, Any]) -> Optional[OpponentBehaviorProfile]:
    """Best-effort opponent behavior profile from enriched log rows.

    Current live logs usually lack opponent profile fields, so this returns
    ``None`` for legacy rows. Future/enriched replays can set either
    ``opponent_behavior_type`` / ``opponent_type`` or an ``opponent_profile``
    dict containing ``behavior_type`` plus optional confidence/sample fields.
    """
    raw_profile = row.get("opponent_profile")
    if isinstance(raw_profile, dict):
        raw_type = raw_profile.get("behavior_type") or raw_profile.get("type")
        agent_id = str(raw_profile.get("agent_id") or row.get("opponent_id") or "")
        confidence = _coerce_float(raw_profile.get("confidence"))
        hands = _coerce_int(raw_profile.get("hands_observed"))
    else:
        raw_type = row.get("opponent_behavior_type") or row.get("opponent_type")
        agent_id = str(row.get("opponent_id") or "")
        confidence = _coerce_float(row.get("opponent_confidence"))
        hands = _coerce_int(row.get("opponent_hands_observed"))
    if not raw_type:
        return None
    try:
        behavior_type = OpponentBehaviorType(str(raw_type).upper())
    except ValueError:
        try:
            behavior_type = OpponentBehaviorType[str(raw_type).upper()]
        except KeyError:
            return None
    return OpponentBehaviorProfile(
        agent_id=agent_id,
        behavior_type=behavior_type,
        confidence=confidence if confidence is not None else 1.0,
        hands_observed=hands,
    )


def _last_float_or_default(record: Dict[str, Any], key: str, default: float) -> float:
    value = _coerce_float(record.get(key))
    return value if value is not None else default


def _last_int_or_default(record: Dict[str, Any], key: str, default: int) -> int:
    value = _coerce_float(record.get(key))
    return int(value) if value is not None else default


# ---------------------------------------------------------------------------
# BotRegime signals — high-water, rolling deltas, build-pot-then-fold rate
# ---------------------------------------------------------------------------

_STREET_ORDER = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
_POT_BUILD_ACTIONS = frozenset({"raise", "bet", "all_in"})


def _base_hand_id(hand_id: Any) -> str:
    """Collapse per-street logger IDs to the Arena hand/table base id.

    Live hand logs use IDs like ``cmqx0ws4_preflop_c4e7039f`` and
    ``cmqx0ws4_flop_20e02092`` for different decisions in the same hand. BPF
    analysis must group those together; otherwise every street looks like a
    one-row hand and build-pot-then-fold is invisible.
    """
    hid = str(hand_id or "")
    for marker in ("_preflop_", "_flop_", "_turn_", "_river_"):
        if marker in hid:
            return hid.split(marker, 1)[0]
    return hid


def _group_by_hand(rows: Iterable[Dict[str, Any]]) -> "dict[str, list[dict]]":
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        hid = _base_hand_id(r.get("hand_id"))
        out.setdefault(hid, []).append(r)
    return out


def _hand_is_bpf_eligible(rows_for_hand: List[Dict[str, Any]]) -> bool:
    """True iff the bot made at least one *postflop* pot-building action."""
    for r in rows_for_hand:
        street = str(r.get("street") or "").lower()
        action = str(r.get("action_taken") or "").lower()
        if street != "preflop" and street in _STREET_ORDER and action in _POT_BUILD_ACTIONS:
            return True
    return False


def _hand_folded_after_pot_build(rows_for_hand: List[Dict[str, Any]]) -> bool:
    """True iff the bot folded on a later street than its first postflop pot-build."""
    ordered = sorted(
        rows_for_hand,
        key=lambda r: (_STREET_ORDER.get(str(r.get("street") or "").lower(), 99),),
    )
    pot_build_idx: Optional[int] = None
    for i, r in enumerate(ordered):
        street = str(r.get("street") or "").lower()
        action = str(r.get("action_taken") or "").lower()
        if street != "preflop" and street in _STREET_ORDER and action in _POT_BUILD_ACTIONS:
            pot_build_idx = i
            break
    if pot_build_idx is None:
        return False
    for r in ordered[pot_build_idx + 1:]:
        if str(r.get("action_taken") or "").lower() == "fold":
            return True
    return False


def _hand_end_stack(rows_for_hand: List[Dict[str, Any]]) -> Optional[float]:
    """Final ``my_stack`` observed for the hand (chronological by street order)."""
    if not rows_for_hand:
        return None
    ordered = sorted(
        rows_for_hand,
        key=lambda r: (_STREET_ORDER.get(str(r.get("street") or "").lower(), 99),),
    )
    last = ordered[-1]
    return _coerce_float(last.get("my_stack"))


def compute_bot_regime_signals(rows: Sequence[Dict[str, Any]]) -> BotRegimeSignals:
    """Derive high-water, rolling per-hand stack deltas, and BPF rate from rows.

    Returned fields:
      * ``high_water`` — max ``my_stack`` seen across all rows
      * ``rolling_deltas`` — last-N hand-end stack diffs in chips (most recent
        last). N = ``DEFAULT_ROLLING_WINDOW``.
      * ``build_pot_then_fold_rate`` — # BPF hands / # BPF-eligible hands
      * ``bpf_eligible_hands`` / ``bpf_count`` — raw counts
    """
    sig = BotRegimeSignals()
    if not rows:
        return sig

    rows_list = list(rows)
    high_water = 0.0
    for r in rows_list:
        stack = _coerce_float(r.get("my_stack"))
        if stack is not None and stack > high_water:
            high_water = stack
    sig.high_water = high_water

    # Group by base hand id in chronological order of first appearance.
    hands_in_order: List[str] = []
    seen: Dict[str, None] = {}
    for r in rows_list:
        hid = _base_hand_id(r.get("hand_id"))
        if hid not in seen:
            seen[hid] = None
            hands_in_order.append(hid)

    grouped = _group_by_hand(rows_list)

    # BPF counts + end stacks in hand-chronological order.
    bpf_eligible = 0
    bpf_count = 0
    end_stacks: List[float] = []
    for hid in hands_in_order:
        hand_rows = grouped.get(hid, [])
        eligible = _hand_is_bpf_eligible(hand_rows)
        if eligible:
            bpf_eligible += 1
            if _hand_folded_after_pot_build(hand_rows):
                bpf_count += 1
        end_stack = _hand_end_stack(hand_rows)
        if end_stack is not None:
            end_stacks.append(end_stack)

    sig.bpf_eligible_hands = bpf_eligible
    sig.bpf_count = bpf_count
    sig.build_pot_then_fold_rate = (
        bpf_count / bpf_eligible if bpf_eligible > 0 else 0.0
    )

    # Rolling per-hand stack deltas (chips). The first hand has no prior.
    deltas: List[float] = []
    for i in range(1, len(end_stacks)):
        deltas.append(end_stacks[i] - end_stacks[i - 1])
    sig.rolling_deltas = deltas[-DEFAULT_ROLLING_WINDOW:]

    return sig


def build_bot_regime(
    *,
    signals: BotRegimeSignals,
    stack: int,
    bb_size: int = DEFAULT_BB_SIZE,
    num_players: int = 6,
) -> BotRegime:
    """Build a :class:`BotRegime` snapshot from precomputed signals + this stack."""
    return classify_bot_regime(
        stack=stack,
        bb_size=bb_size,
        num_players=num_players,
        high_water=int(signals.high_water) if signals.high_water else None,
        rolling_deltas=signals.rolling_deltas if signals.rolling_deltas else None,
        build_pot_then_fold_rate=signals.build_pot_then_fold_rate,
    )


# ---------------------------------------------------------------------------
# Risk-pct bucketing
# ---------------------------------------------------------------------------

def classify_risk_pct(risk_pct: float) -> str:
    """Bucket a [0, 1] risk-pct into one of :data:`RISK_PCT_BUCKETS`."""
    if risk_pct <= 0.0:
        return "0"
    for label, lo, hi in zip(
        RISK_PCT_BUCKETS[1:],
        _RISK_PCT_BOUNDARIES[:-1],
        _RISK_PCT_BOUNDARIES[1:],
    ):
        if lo < risk_pct <= hi:
            return label
    # risk_pct > 1.0 (shouldn't happen, but clamp into the top bucket).
    return RISK_PCT_BUCKETS[-1]


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def _replay(
    records: List[Dict[str, Any]],
    *,
    bb_size: int = DEFAULT_BB_SIZE,
) -> List[BacktestRow]:
    """Replay each record through the advisor and return ``BacktestRow`` results."""
    if not records:
        return []

    advisor = AdaptiveStrategyAdvisor()
    signals = compute_bot_regime_signals(records)
    # Use the most recent stack observed as the regime's "current" stack.
    cur_stack = _last_float_or_default(records[-1], "my_stack", 1000.0)
    cur_np = _last_int_or_default(records[-1], "num_players", 6)
    regime = build_bot_regime(
        signals=signals,
        stack=int(cur_stack),
        bb_size=bb_size,
        num_players=cur_np,
    )

    out: List[BacktestRow] = []
    for rec in records:
        try:
            ctx = build_decision_context(rec, bb_size=bb_size)
            advice = advisor.recommend_for_decision(
                base_action=str(rec.get("action_taken") or "check"),
                context=ctx,
                regime=regime,
                opponent_profile=build_opponent_profile(rec),
            )
        except (ValueError, TypeError) as exc:
            logger.debug("skipping unparseable row %s: %s",
                         rec.get("_source"), exc)
            continue

        bucket = classify_risk_pct(advice.risk_pct)
        out.append(BacktestRow(
            timestamp=str(rec.get("timestamp") or ""),
            hand_id=str(rec.get("hand_id") or ""),
            street=str(rec.get("street") or ""),
            action_taken=str(rec.get("action_taken") or ""),
            amount=_coerce_int(rec.get("amount")),
            my_stack=_coerce_float(rec.get("my_stack")) or 0.0,
            relative_strength=rec.get("relative_strength"),
            hand_tier=rec.get("hand_tier"),
            hand_equity=_coerce_float(rec.get("hand_equity")),
            num_players=int(rec.get("num_players") or 2),
            advisory_action=advice.advisory_action.value,
            module=advice.module,
            reason_code=advice.reason_code,
            confidence=advice.confidence,
            risk_pct=advice.risk_pct,
            risk_pct_bucket=bucket,
            source=str(rec.get("_source") or ""),
            context_snapshot=dict(advice.context_snapshot),
            advice_reason=advice.reason,
        ))
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _zero_buckets() -> Dict[str, int]:
    return {label: 0 for label in RISK_PCT_BUCKETS}


def _s4_leak_proxies(rows: List[BacktestRow]) -> Dict[str, int]:
    pot_med_weak = 0
    strong_continue = 0
    risk_cap_blocks = 0
    for r in rows:
        if (
            r.module == "anti_build_pot_then_fold"
            and r.advisory_action == "SHADOW_CHECK_INSTEAD"
        ):
            pot_med_weak += 1
        if r.advisory_action == "SHADOW_CONTINUE_STRONG_VALUE":
            strong_continue += 1
        if r.module == "risk_cap" and r.reason_code == "RISK_CAP_BLOCKED":
            risk_cap_blocks += 1
    return {
        "pot_building_medium_or_weak_flagged": pot_med_weak,
        "strong_value_continue_candidates": strong_continue,
        "risk_cap_blocks": risk_cap_blocks,
    }


def summarize(
    rows: List[BacktestRow],
    *,
    files_read: int = 0,
    skipped: int = 0,
    log_dir: Optional[str] = None,
    signals: Optional[BotRegimeSignals] = None,
    regime: Optional[BotRegime] = None,
) -> Dict[str, Any]:
    """Produce the JSON summary dict from replayed rows."""
    by_action = Counter(r.advisory_action for r in rows)
    by_reason = Counter(r.reason_code for r in rows)
    by_module = Counter(r.module for r in rows)
    buckets = _zero_buckets()
    for r in rows:
        buckets[classify_risk_pct(r.risk_pct)] += 1

    regime_out: Dict[str, Any] = {}
    if regime is not None:
        regime_out = {
            "regime": regime.regime.value,
            "stack_status": regime.stack_status.value,
            "trend": regime.trend.value,
            "stack_bb": round(regime.stack_bb, 4),
            "high_water_drawdown": round(regime.high_water_drawdown, 4),
            "build_pot_then_fold_rate": round(regime.build_pot_then_fold_rate, 4),
            "rolling_delta_bb_per_hand": (
                round(regime.rolling_delta_bb_per_hand, 4)
                if regime.rolling_delta_bb_per_hand is not None else None
            ),
            "confidence": round(regime.confidence, 4),
        }

    signals_out: Dict[str, Any] = {}
    if signals is not None:
        signals_out = {
            "high_water": signals.high_water,
            "rolling_delta_count": len(signals.rolling_deltas),
            "bpf_eligible_hands": signals.bpf_eligible_hands,
            "bpf_count": signals.bpf_count,
            "build_pot_then_fold_rate": round(signals.build_pot_then_fold_rate, 4),
        }

    return {
        "version": BACKTEST_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "log_dir": log_dir,
        "decisions_replayed": len(rows),
        "decisions_skipped": skipped,
        "files_read": files_read,
        "by_advisory_action": dict(by_action),
        "by_reason_code": dict(by_reason),
        "by_module": dict(by_module),
        "by_risk_pct_bucket": buckets,
        "s4_leak_proxies": _s4_leak_proxies(rows),
        "bot_regime_final": regime_out,
        "bot_regime_signals": signals_out,
    }


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "timestamp", "hand_id", "street", "action_taken", "amount", "my_stack",
    "relative_strength", "hand_tier", "hand_equity", "num_players",
    "advisory_action", "module", "reason_code", "confidence", "risk_pct",
    "risk_pct_bucket", "source",
]


def write_csv(rows: List[BacktestRow], path: Path) -> None:
    """Write replayed rows to *path* as CSV with the canonical column schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            d = r.to_dict()
            writer.writerow({col: d.get(col, "") for col in _CSV_COLUMNS})


def write_details(rows: List[BacktestRow], path: Path) -> None:
    """Write replayed rows to *path* as JSONL with full advice + context snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            d = r.to_dict()
            payload = {
                "timestamp": d["timestamp"],
                "hand_id": d["hand_id"],
                "street": d["street"],
                "action_taken": d["action_taken"],
                "amount": d["amount"],
                "my_stack": d["my_stack"],
                "relative_strength": d["relative_strength"],
                "hand_tier": d["hand_tier"],
                "hand_equity": d["hand_equity"],
                "num_players": d["num_players"],
                "source": d["source"],
                "advisory_action": d["advisory_action"],
                "module": d["module"],
                "reason_code": d["reason_code"],
                "confidence": d["confidence"],
                "risk_pct": d["risk_pct"],
                "risk_pct_bucket": d["risk_pct_bucket"],
                "advice_reason": d["advice_reason"],
                "context": d["context_snapshot"],
            }
            f.write(json.dumps(payload) + "\n")


# ---------------------------------------------------------------------------
# Top-level run_backtest
# ---------------------------------------------------------------------------

def run_backtest(
    log_dir: Path,
    *,
    since_date: Optional[str] = None,
    max_files: Optional[int] = None,
    limit: int = 0,
    bb_size: int = DEFAULT_BB_SIZE,
    csv_out: Optional[Path] = None,
    details_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run a shadow backtest over *log_dir* and return the summary dict.

    Read-only by default; only writes when ``csv_out`` / ``details_out`` are
    set. The summary includes ``csv_path`` / ``details_path`` keys when those
    outputs were written, for testability.
    """
    records, iteration_stats = collect_decision_records(
        log_dir,
        since_date=since_date,
        max_files=max_files,
        limit=limit,
    )

    rows = _replay(records, bb_size=bb_size)
    replay_skipped = max(0, len(records) - len(rows))

    signals = compute_bot_regime_signals(records) if records else BotRegimeSignals()
    regime: Optional[BotRegime] = None
    if records:
        cur_stack = _last_float_or_default(records[-1], "my_stack", 1000.0)
        cur_np = _last_int_or_default(records[-1], "num_players", 6)
        regime = build_bot_regime(
            signals=signals,
            stack=int(cur_stack),
            bb_size=bb_size,
            num_players=cur_np,
        )

    summary = summarize(
        rows,
        files_read=iteration_stats.files_read,
        skipped=iteration_stats.rows_skipped + replay_skipped,
        log_dir=str(log_dir),
        signals=signals,
        regime=regime,
    )

    if csv_out is not None:
        write_csv(rows, Path(csv_out))
        summary["csv_path"] = str(csv_out)
    if details_out is not None:
        write_details(rows, Path(details_out))
        summary["details_path"] = str(details_out)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Shadow backtest / replay harness for AdaptiveStrategyAdvisor. "
            "Read-only by default."
        ),
    )
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR,
                    help=f"hand_logs directory (default: {DEFAULT_LOG_DIR})")
    ap.add_argument("--max-files", type=int, default=None,
                    help="cap number of run_*.jsonl files read (oldest-first)")
    ap.add_argument("--since-date", default=None,
                    help="include only rows on/after YYYY-MM-DD")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap total rows replayed (0 = unlimited)")
    ap.add_argument("--bb-size", type=int, default=DEFAULT_BB_SIZE,
                    help=f"big-blind size for regime math (default: {DEFAULT_BB_SIZE})")
    ap.add_argument("--json", action="store_true",
                    help="print JSON summary to stdout")
    ap.add_argument("--json-out", default=None,
                    help="write JSON summary to PATH")
    ap.add_argument("--csv-out", default=None,
                    help="write one CSV row per replayed decision")
    ap.add_argument("--details-out", default=None,
                    help="write one JSONL record per replayed decision")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Returns process exit code."""
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.since_date and not _DATE_RE.match(args.since_date):
        print(
            f"error: --since-date must be YYYY-MM-DD, got {args.since_date!r}",
            file=sys.stderr,
        )
        return 2

    log_dir = Path(args.log_dir)
    csv_out = Path(args.csv_out) if args.csv_out else None
    details_out = Path(args.details_out) if args.details_out else None
    json_out = Path(args.json_out) if args.json_out else None

    try:
        summary = run_backtest(
            log_dir,
            since_date=args.since_date,
            max_files=args.max_files,
            limit=args.limit,
            bb_size=args.bb_size,
            csv_out=csv_out,
            details_out=details_out,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2))

    if args.json:
        print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
