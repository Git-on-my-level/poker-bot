"""Tests for scripts/backtest_adaptive_strategy.py — TDD slice 3 (shadow replay).

Validates the shadow backtest / replay harness for the adaptive strategy
advisor. The harness replays historical ``hand_logs/run_*.jsonl`` decision
rows through :class:`AdaptiveStrategyAdvisor.recommend_for_decision` and emits
an aggregated JSON summary plus optional CSV / JSONL detail.

Coverage areas:
- ``iter_decision_records`` walks the log dir, applies date / file / row limits
- ``build_decision_context`` faithfully maps a logged row → ``DecisionContext``
- ``compute_bot_regime_signals`` derives BPF rate, high-water, rolling deltas
- ``run_backtest`` end-to-end produces a stable summary shape
- Counts: advisory_action, reason_code, module, risk_pct buckets
- S4 leak proxy counters (pot_building_medium_or_weak flagged,
  strong_value_continue candidates, risk_cap_blocks)
- CSV / details JSONL output writes the right schema
- CLI ``main`` accepts the required flags and is read-only / safe-by-default
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

# Import the script as a module so tests can call functions directly.
from scripts.backtest_adaptive_strategy import (
    BACKTEST_VERSION,
    RISK_PCT_BUCKETS,
    BacktestRow,
    build_decision_context,
    compute_bot_regime_signals,
    iter_decision_records,
    main as cli_main,
    run_backtest,
    summarize,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic hand log rows
# ---------------------------------------------------------------------------

def _row(
    *,
    hand_id: str = "h1",
    street: str = "preflop",
    action: str = "fold",
    amount: int = 0,
    pot: float = 3.0,
    to_call: float = 2.0,
    my_stack: float = 1000.0,
    timestamp: str = "2026-06-29T00:00:00+00:00",
    hand_equity=None,
    hand_tier=None,
    relative_strength=None,
    board=None,
    num_players: int = 4,
    bb: float = 10.0,
    table_id: str = "t1",
    **extra,
) -> dict:
    row = {
        "timestamp": timestamp,
        "hand_id": hand_id,
        "table_id": table_id,
        "street": street,
        "hole_cards": ["Ah", "Kh"],
        "board": board or [],
        "pot": pot,
        "to_call": to_call,
        "my_stack": my_stack,
        "action_taken": action,
        "amount": amount,
        "hand_equity": hand_equity,
        "hand_tier": hand_tier,
        "relative_strength": relative_strength,
        "bb": bb,
        "num_players": num_players,
        "position": "CO",
        "reasoning": "synthetic",
        "confidence": 0.7,
    }
    row.update(extra)
    return row


def _write_log(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    d = tmp_path / "hand_logs"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# 1. iter_decision_records — file discovery, filters, ordering
# ---------------------------------------------------------------------------

class TestIterDecisionRecords:
    def test_reads_only_run_jsonl_files(self, log_dir: Path):
        # Two valid run_*.jsonl + an unrelated file that must be ignored.
        _write_log(log_dir / "run_20260629.jsonl", [_row(), _row(hand_id="h2")])
        _write_log(log_dir / "run_20260628.jsonl", [_row(hand_id="h3")])
        (log_dir / "README.md").write_text("ignore me")
        (log_dir / "other.jsonl").write_text(json.dumps(_row(hand_id="h4")) + "\n")

        records = list(iter_decision_records(log_dir))
        hand_ids = [r["hand_id"] for r in records]
        assert hand_ids == ["h3", "h1", "h2"]  # files sorted oldest-first

    def test_skips_malformed_lines(self, log_dir: Path):
        good = _row(hand_id="h1")
        with (log_dir / "run_20260629.jsonl").open("w") as f:
            f.write(json.dumps(good) + "\n")
            f.write("{not valid json\n")
            f.write(json.dumps(_row(hand_id="h2")) + "\n")

        records = list(iter_decision_records(log_dir))
        assert [r["hand_id"] for r in records] == ["h1", "h2"]

    def test_max_files_caps_file_count(self, log_dir: Path):
        _write_log(log_dir / "run_20260627.jsonl", [_row(hand_id="a")])
        _write_log(log_dir / "run_20260628.jsonl", [_row(hand_id="b")])
        _write_log(log_dir / "run_20260629.jsonl", [_row(hand_id="c")])

        records = list(iter_decision_records(log_dir, max_files=2))
        # Oldest two files only.
        assert sorted(r["hand_id"] for r in records) == ["a", "b"]

    def test_limit_caps_total_rows(self, log_dir: Path):
        rows = [_row(hand_id=f"h{i}") for i in range(10)]
        _write_log(log_dir / "run_20260629.jsonl", rows)
        records = list(iter_decision_records(log_dir, limit=3))
        assert len(records) == 3

    def test_since_date_filters_rows_by_timestamp(self, log_dir: Path):
        _write_log(log_dir / "run_20260628.jsonl", [
            _row(hand_id="old1", timestamp="2026-06-27T10:00:00+00:00"),
            _row(hand_id="old2", timestamp="2026-06-28T08:00:00+00:00"),
        ])
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="new1", timestamp="2026-06-29T08:00:00+00:00"),
        ])
        records = list(iter_decision_records(log_dir, since_date="2026-06-28"))
        ids = sorted(r["hand_id"] for r in records)
        assert ids == ["new1", "old2"]

    def test_since_date_inclusive_at_midnight(self, log_dir: Path):
        _write_log(log_dir / "run_20260628.jsonl", [
            _row(hand_id="at", timestamp="2026-06-28T00:00:00+00:00"),
            _row(hand_id="before", timestamp="2026-06-27T23:59:59+00:00"),
        ])
        records = list(iter_decision_records(log_dir, since_date="2026-06-28"))
        assert [r["hand_id"] for r in records] == ["at"]

    def test_yields_chronological_across_files(self, log_dir: Path):
        # Even if files are sorted oldest-first, rows must yield in file order.
        _write_log(log_dir / "run_20260628.jsonl", [
            _row(hand_id="b1", timestamp="2026-06-28T10:00:00+00:00"),
        ])
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="a1", timestamp="2026-06-29T09:00:00+00:00"),
        ])
        records = list(iter_decision_records(log_dir))
        assert [r["hand_id"] for r in records] == ["b1", "a1"]

    def test_source_path_attached(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        records = list(iter_decision_records(log_dir))
        assert records[0]["_source"].endswith("run_20260629.jsonl")


# ---------------------------------------------------------------------------
# 2. build_decision_context — row → DecisionContext mapping
# ---------------------------------------------------------------------------

class TestBuildDecisionContext:
    def test_basic_mapping(self):
        row = _row(
            street="flop", action="raise", amount=80, pot=120, to_call=10,
            my_stack=1000, hand_equity=0.62, hand_tier="STRONG",
            relative_strength="STRONG", board=["Ah", "Kh", "2c"],
            num_players=3,
        )
        ctx = build_decision_context(row, bb_size=10)
        assert ctx.street == "flop"
        assert ctx.action == "raise"
        assert ctx.amount == 80
        assert ctx.pot == 120
        assert ctx.to_call == 10
        assert ctx.stack == 1000
        assert ctx.hand_equity == pytest.approx(0.62)
        assert ctx.hand_tier == "STRONG"
        assert ctx.relative_strength == "STRONG"
        assert ctx.board == ("Ah", "Kh", "2c")
        assert ctx.num_players == 3

    def test_normalizes_all_in_action(self):
        ctx = build_decision_context(_row(action="all_in", amount=500))
        assert ctx.action == "all_in"
        assert ctx.is_pot_building

    def test_falls_back_to_default_bb_when_missing(self):
        row = _row()
        row.pop("bb", None)
        ctx = build_decision_context(row, bb_size=25)
        # No exception; bb_size only affects regime not context.
        assert ctx.street == "preflop"

    def test_handles_missing_optional_signals(self):
        row = _row(hand_equity=None, hand_tier=None, relative_strength=None)
        ctx = build_decision_context(row)
        assert ctx.hand_equity is None
        assert ctx.hand_tier is None
        assert ctx.relative_strength is None

    def test_coerces_float_amounts_to_int(self):
        row = _row(amount=80.7, pot=120.4, to_call=10.6, my_stack=1000.9)
        ctx = build_decision_context(row)
        assert ctx.amount == 80
        assert ctx.pot == 120
        assert ctx.to_call == 10
        assert ctx.stack == 1000

    def test_preserves_opponent_id_when_present(self):
        row = _row()
        row["opponent_id"] = "opp_42"
        ctx = build_decision_context(row)
        assert ctx.opponent_id == "opp_42"


# ---------------------------------------------------------------------------
# 3. compute_bot_regime_signals — high-water, deltas, BPF rate
# ---------------------------------------------------------------------------

class TestComputeBotRegimeSignals:
    def test_empty_rows_safe(self):
        sig = compute_bot_regime_signals([])
        assert sig.high_water == 0
        assert sig.rolling_deltas == []
        assert sig.build_pot_then_fold_rate == 0.0
        assert sig.bpf_eligible_hands == 0
        assert sig.bpf_count == 0

    def test_high_water_is_max_seen_stack(self):
        rows = [
            _row(hand_id="h1", my_stack=1000),
            _row(hand_id="h1", my_stack=1200, street="flop"),
            _row(hand_id="h2", my_stack=900),
            _row(hand_id="h2", my_stack=1500, street="turn"),
            _row(hand_id="h3", my_stack=1100),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.high_water == 1500

    def test_build_pot_then_fold_detected(self):
        # h1: postflop raise then later fold → BPF
        rows = [
            _row(hand_id="h1", street="preflop", action="call"),
            _row(hand_id="h1", street="flop", action="raise", amount=50, my_stack=950),
            _row(hand_id="h1", street="turn", action="fold", my_stack=950),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.bpf_eligible_hands == 1
        assert sig.bpf_count == 1
        assert sig.build_pot_then_fold_rate == pytest.approx(1.0)

    def test_build_pot_then_fold_groups_live_per_street_hand_ids(self):
        rows = [
            _row(hand_id="cmqx0ws4_preflop_aaaa", street="preflop", action="call"),
            _row(hand_id="cmqx0ws4_flop_bbbb", street="flop", action="raise", amount=50, my_stack=950),
            _row(hand_id="cmqx0ws4_turn_cccc", street="turn", action="fold", my_stack=950),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.bpf_eligible_hands == 1
        assert sig.bpf_count == 1
        assert sig.build_pot_then_fold_rate == pytest.approx(1.0)

    def test_build_pot_without_fold_is_not_bpf(self):
        rows = [
            _row(hand_id="h1", street="preflop", action="call"),
            _row(hand_id="h1", street="flop", action="raise", amount=50),
            _row(hand_id="h1", street="turn", action="call"),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.bpf_eligible_hands == 1
        assert sig.bpf_count == 0
        assert sig.build_pot_then_fold_rate == 0.0

    def test_preflop_raise_then_flop_fold_not_bpf(self):
        # The pot-build must be *postflop* per the advisor's definition.
        rows = [
            _row(hand_id="h1", street="preflop", action="raise", amount=10),
            _row(hand_id="h1", street="flop", action="fold"),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.bpf_eligible_hands == 0
        assert sig.bpf_count == 0

    def test_bpf_rate_is_count_over_eligible(self):
        rows = []
        # hand h1: BPF
        rows += [
            _row(hand_id="h1", street="preflop", action="call"),
            _row(hand_id="h1", street="flop", action="raise", amount=20),
            _row(hand_id="h1", street="turn", action="fold"),
        ]
        # hand h2: build without fold
        rows += [
            _row(hand_id="h2", street="preflop", action="call"),
            _row(hand_id="h2", street="flop", action="raise", amount=20),
            _row(hand_id="h2", street="turn", action="check"),
        ]
        sig = compute_bot_regime_signals(rows)
        assert sig.bpf_eligible_hands == 2
        assert sig.bpf_count == 1
        assert sig.build_pot_then_fold_rate == pytest.approx(0.5)

    def test_rolling_deltas_are_per_hand_end_stack_diffs(self):
        rows = [
            _row(hand_id="h1", my_stack=1000),
            _row(hand_id="h1", my_stack=1100, street="flop"),
            _row(hand_id="h2", my_stack=900),
            _row(hand_id="h3", my_stack=1200),
        ]
        sig = compute_bot_regime_signals(rows)
        # End stacks per hand: h1=1100, h2=900, h3=1200
        # Deltas: 1100-? (no prev), 900-1100=-200, 1200-900=300
        # First hand has no prior → excluded from deltas.
        assert sig.rolling_deltas == [-200, 300]


# ---------------------------------------------------------------------------
# 4. run_backtest — end-to-end replay & summary shape
# ---------------------------------------------------------------------------

class TestRunBacktest:
    def test_minimal_summary_shape(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="check",
                 relative_strength="STRONG", hand_tier="STRONG", hand_equity=0.8,
                 my_stack=1000),
        ])
        result = run_backtest(log_dir)
        # Top-level keys required by spec.
        for key in (
            "version", "timestamp", "log_dir", "decisions_replayed",
            "decisions_skipped", "files_read", "by_advisory_action",
            "by_reason_code", "by_module", "by_risk_pct_bucket",
            "s4_leak_proxies", "bot_regime_final",
        ):
            assert key in result, f"missing summary key {key!r}"
        assert result["decisions_replayed"] == 1
        assert result["files_read"] == 1
        assert result["version"] == BACKTEST_VERSION

    def test_does_not_raise_on_empty_dir(self, log_dir: Path):
        result = run_backtest(log_dir)
        assert result["decisions_replayed"] == 0
        assert result["files_read"] == 0
        assert result["by_advisory_action"] == {}

    def test_filter_passes_through(self, log_dir: Path):
        _write_log(log_dir / "run_20260627.jsonl", [
            _row(hand_id="old", timestamp="2026-06-27T10:00:00+00:00"),
        ])
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="new", timestamp="2026-06-29T10:00:00+00:00"),
        ])
        result = run_backtest(log_dir, since_date="2026-06-29")
        assert result["decisions_replayed"] == 1

    def test_limit_caps_rows(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id=f"h{i}") for i in range(20)
        ])
        result = run_backtest(log_dir, limit=5)
        assert result["decisions_replayed"] == 5

    def test_max_files_caps_files(self, log_dir: Path):
        _write_log(log_dir / "run_20260627.jsonl", [_row(hand_id="a")])
        _write_log(log_dir / "run_20260628.jsonl", [_row(hand_id="b")])
        _write_log(log_dir / "run_20260629.jsonl", [_row(hand_id="c")])
        result = run_backtest(log_dir, max_files=1)
        assert result["files_read"] == 1
        assert result["decisions_replayed"] == 1

    def test_read_only_no_writes_by_default(self, log_dir: Path, tmp_path: Path):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        before = {p.name for p in tmp_path.rglob("*") if p.is_file()}
        run_backtest(log_dir)
        after = {p.name for p in tmp_path.rglob("*") if p.is_file()}
        assert before == after  # no stray files created

    def test_zero_stack_final_row_stays_survival_not_default_stack(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", my_stack=1000),
            _row(hand_id="h2", my_stack=0, to_call=0),
        ])
        result = run_backtest(log_dir)
        assert result["bot_regime_final"]["stack_bb"] == 0
        assert result["bot_regime_final"]["stack_status"] == "CRITICAL"
        assert result["bot_regime_final"]["regime"] == "SURVIVAL"

    def test_decisions_skipped_counts_malformed_and_unsupported_rows(self, log_dir: Path):
        path = log_dir / "run_20260629.jsonl"
        with path.open("w") as f:
            f.write(json.dumps(_row(hand_id="ok")) + "\n")
            f.write("{not-json}\n")
            f.write(json.dumps(["not", "a", "dict"]) + "\n")
            f.write(json.dumps({"street": "chat", "timestamp": "2026-06-29T00:00:00+00:00"}) + "\n")
        result = run_backtest(log_dir)
        assert result["decisions_replayed"] == 1
        assert result["decisions_skipped"] == 3


# ---------------------------------------------------------------------------
# 5. Aggregation buckets
# ---------------------------------------------------------------------------

class TestAggregation:
    def test_counts_by_advisory_action(self, log_dir: Path):
        # Row 1: medium postflop raise → SHADOW_CHECK_INSTEAD (anti_bpf)
        # Row 2: preflop fold → SHADOW_NO_CHANGE (default)
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000, pot=100, to_call=0),
            _row(hand_id="h2", street="preflop", action="fold", amount=0,
                 my_stack=1000),
        ])
        result = run_backtest(log_dir)
        assert result["by_advisory_action"]["SHADOW_CHECK_INSTEAD"] == 1
        assert result["by_advisory_action"]["SHADOW_NO_CHANGE"] == 1

    def test_counts_by_reason_code(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000),
        ])
        result = run_backtest(log_dir)
        assert result["by_reason_code"]["ANTI_BPF_MEDIUM_BUILD_POT"] == 1

    def test_counts_by_module(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000),
            _row(hand_id="h2", street="preflop", action="fold"),
        ])
        result = run_backtest(log_dir)
        assert result["by_module"]["anti_build_pot_then_fold"] == 1
        assert result["by_module"]["default"] == 1

    def test_risk_pct_bucket_assignment(self, log_dir: Path):
        # Build rows that hit each risk_pct bucket.
        # risk_pct = amount / max(1, stack) for pot-building actions,
        # else to_call / max(1, stack). Fold with to_call=0 → 0 risk.
        rows = [
            # bucket "0": no risk (fold with nothing to call)
            _row(hand_id="h1", street="preflop", action="fold",
                 my_stack=1000, to_call=0, amount=0),
            # bucket "(0, 0.05]": amount=50 / stack=1000 → 0.05
            _row(hand_id="h2", street="flop", action="raise", amount=50,
                 my_stack=1000, to_call=0,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.85),
            # bucket "(0.10, 0.25]": amount=200 / stack=1000 → 0.20
            _row(hand_id="h3", street="turn", action="raise", amount=200,
                 my_stack=1000, to_call=0,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.85),
            # bucket "(0.25, 1.0]": amount=400 / stack=1000 → 0.40
            _row(hand_id="h4", street="river", action="raise", amount=400,
                 my_stack=1000, to_call=0,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.90),
        ]
        _write_log(log_dir / "run_20260629.jsonl", rows)
        result = run_backtest(log_dir)
        buckets = result["by_risk_pct_bucket"]
        assert buckets["0"] == 1
        assert buckets["(0, 0.05]"] == 1
        assert buckets["(0.10, 0.25]"] == 1
        assert buckets["(0.25, 1.0]"] == 1


# ---------------------------------------------------------------------------
# 6. S4 leak proxy counters
# ---------------------------------------------------------------------------

class TestS4LeakProxies:
    def test_pot_building_medium_or_weak_flagged(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            # Medium pot-build → flagged by anti_bpf
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000),
            # Weak pot-build → also flagged
            _row(hand_id="h2", street="flop", action="raise", amount=50,
                 relative_strength="WEAK", hand_tier="WEAK",
                 hand_equity=0.20, my_stack=1000),
            # Strong pot-build → not flagged
            _row(hand_id="h3", street="flop", action="raise", amount=50,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.85, my_stack=1000),
        ])
        result = run_backtest(log_dir)
        s4 = result["s4_leak_proxies"]
        assert s4["pot_building_medium_or_weak_flagged"] == 2

    def test_strong_value_continue_candidates(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="call", amount=0, to_call=80,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.85, my_stack=1000,
                 opponent_behavior_type="PRESSURE_REG", opponent_id="villain"),
        ])
        result = run_backtest(log_dir)
        assert result["s4_leak_proxies"]["strong_value_continue_candidates"] == 1
        assert result["by_advisory_action"]["SHADOW_CONTINUE_STRONG_VALUE"] == 1

    def test_risk_cap_blocks_when_continue_blocked(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="call", amount=0, to_call=400,
                 relative_strength="STRONG", hand_tier="STRONG",
                 hand_equity=0.85, my_stack=1000,
                 opponent_behavior_type="PRESSURE_REG", opponent_id="villain"),
        ])
        result = run_backtest(log_dir)
        assert result["s4_leak_proxies"]["risk_cap_blocks"] == 1
        assert result["by_module"]["risk_cap"] == 1

    def test_s4_proxy_keys_present(self, log_dir: Path):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        result = run_backtest(log_dir)
        for k in (
            "pot_building_medium_or_weak_flagged",
            "strong_value_continue_candidates",
            "risk_cap_blocks",
        ):
            assert k in result["s4_leak_proxies"]


# ---------------------------------------------------------------------------
# 7. Output writers (CSV + JSONL details)
# ---------------------------------------------------------------------------

class TestOutputWriters:
    def test_csv_out_schema(self, log_dir: Path, tmp_path: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000, timestamp="2026-06-29T10:00:00+00:00"),
            _row(hand_id="h2", street="preflop", action="fold"),
        ])
        csv_path = tmp_path / "out.csv"
        result = run_backtest(log_dir, csv_out=csv_path)
        assert csv_path.exists()
        assert result["csv_path"] == str(csv_path)
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2
        required_cols = {
            "timestamp", "hand_id", "street", "action_taken", "amount",
            "my_stack", "relative_strength", "hand_tier", "hand_equity",
            "num_players", "advisory_action", "module", "reason_code",
            "confidence", "risk_pct", "risk_pct_bucket", "source",
        }
        assert required_cols.issubset(set(rows[0].keys()))

    def test_details_out_jsonl(self, log_dir: Path, tmp_path: Path):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000),
            _row(hand_id="h2", street="preflop", action="fold"),
        ])
        det_path = tmp_path / "details.jsonl"
        result = run_backtest(log_dir, details_out=det_path)
        assert det_path.exists()
        assert result["details_path"] == str(det_path)
        lines = det_path.read_text().strip().split("\n")
        assert len(lines) == 2
        rec = json.loads(lines[0])
        # Detail record carries advice + context snapshot for replay.
        assert "advisory_action" in rec
        assert "module" in rec
        assert "reason_code" in rec
        assert "context" in rec
        assert "timestamp" in rec
        assert "hand_id" in rec


# ---------------------------------------------------------------------------
# 8. CLI — main()
# ---------------------------------------------------------------------------

class TestCli:
    def test_main_returns_zero_on_empty_dir(self, log_dir: Path, capsys):
        rc = cli_main(["--log-dir", str(log_dir)])
        assert rc == 0

    def test_main_writes_json_summary_when_requested(
        self, log_dir: Path, tmp_path: Path, capsys,
    ):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        out_path = tmp_path / "summary.json"
        rc = cli_main([
            "--log-dir", str(log_dir),
            "--json-out", str(out_path),
        ])
        assert rc == 0
        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert data["decisions_replayed"] == 1

    def test_main_prints_json_to_stdout_with_json_flag(
        self, log_dir: Path, capsys,
    ):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        rc = cli_main(["--log-dir", str(log_dir), "--json"])
        assert rc == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["decisions_replayed"] == 1

    def test_main_csv_and_details_flags(
        self, log_dir: Path, tmp_path: Path,
    ):
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id="h1", street="flop", action="raise", amount=50,
                 relative_strength="MEDIUM", hand_tier="MARGINAL",
                 hand_equity=0.30, my_stack=1000),
        ])
        csv_path = tmp_path / "out.csv"
        det_path = tmp_path / "details.jsonl"
        rc = cli_main([
            "--log-dir", str(log_dir),
            "--csv-out", str(csv_path),
            "--details-out", str(det_path),
        ])
        assert rc == 0
        assert csv_path.exists()
        assert det_path.exists()

    def test_main_since_date_and_limit(self, log_dir: Path):
        _write_log(log_dir / "run_20260627.jsonl", [
            _row(hand_id="old", timestamp="2026-06-27T10:00:00+00:00"),
        ])
        _write_log(log_dir / "run_20260629.jsonl", [
            _row(hand_id=f"n{i}", timestamp="2026-06-29T10:00:00+00:00")
            for i in range(10)
        ])
        rc = cli_main([
            "--log-dir", str(log_dir),
            "--since-date", "2026-06-29",
            "--limit", "3",
        ])
        assert rc == 0

    def test_main_invalid_since_date_returns_nonzero(self, log_dir: Path):
        rc = cli_main([
            "--log-dir", str(log_dir),
            "--since-date", "not-a-date",
        ])
        assert rc != 0

    def test_main_safe_default_log_dir_when_missing(self, tmp_path: Path):
        # Default log_dir = hand_logs. If it doesn't exist we should not crash
        # with an unhandled exception — exit nonzero instead.
        cwd = tmp_path  # no hand_logs/ here
        rc = cli_main(["--log-dir", str(cwd / "missing")])
        assert rc == 0  # empty/missing dir → no rows → rc 0 (safe & read-only)


# ---------------------------------------------------------------------------
# 9. Subprocess invocation (end-to-end CLI through __main__)
# ---------------------------------------------------------------------------

class TestSubprocessInvocation:
    def test_script_runs_as_executable(self, log_dir: Path, tmp_path: Path):
        _write_log(log_dir / "run_20260629.jsonl", [_row()])
        repo_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "scripts/backtest_adaptive_strategy.py",
             "--log-dir", str(log_dir), "--json", "--limit", "1"],
            cwd=str(repo_root),
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert data["decisions_replayed"] == 1


# ---------------------------------------------------------------------------
# 10. Bucket configuration sanity
# ---------------------------------------------------------------------------

class TestRiskPctBuckets:
    def test_buckets_are_disjoint_and_cover_zero_to_one(self):
        # Boundaries used by the harness.
        # 0 → "0"
        # (0, 0.05] → "(0, 0.05]"
        # (0.05, 0.10] → "(0.05, 0.10]"
        # (0.10, 0.25] → "(0.10, 0.25]"
        # (0.25, 1.0] → "(0.25, 1.0]"
        assert RISK_PCT_BUCKETS == [
            "0", "(0, 0.05]", "(0.05, 0.10]", "(0.10, 0.25]", "(0.25, 1.0]",
        ]
