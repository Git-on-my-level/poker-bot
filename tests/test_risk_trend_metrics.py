from pathlib import Path

from scripts.backtest_generalized_postflop_policy import filter_rows_since
from scripts.risk_trend_metrics import (
    big_loss_small_win_metric,
    detect_stack_trend,
    medium_pot_bet_fold_bleed_metric,
    stack_deltas,
    stack_samples_from_csv,
)


def test_detect_stack_trend_flags_peak_to_end_collapse():
    samples = [{"table": i, "stack": stack} for i, stack in enumerate([1000, 1300, 1700, 2100, 1900, 1500, 1200, 1000, 850, 800] * 3)]
    report = detect_stack_trend(samples, min_samples=20, max_pct_drop=0.10, max_peak_to_end_drop=0.20)
    assert report.materially_negative is True
    assert report.peak == 2100
    assert report.peak_to_end_drop > 0.50


def test_big_loss_small_win_metric_fails_win_small_lose_big():
    report = big_loss_small_win_metric([20, 35, 40, -220, 30, -300, 25, -180, 55], ratio_limit=2.5, min_losses=3)
    assert report.failed is True
    assert report.big_loss_small_win_ratio > 4.0
    assert report.big_losses == 3


def test_big_loss_small_win_metric_allows_balanced_distribution():
    report = big_loss_small_win_metric([150, -120, 90, -80, 200, -140], ratio_limit=2.5, min_losses=3)
    assert report.failed is False


def test_medium_pot_bet_fold_bleed_detects_repeated_medium_strength_exposure():
    rows = []
    for hand in range(3):
        rows.extend([
            {
                "table_id": f"h{hand}", "street": "flop", "action_taken": "call",
                "relative_strength": "MEDIUM", "pot": 140, "bb": 10, "to_call": 45,
                "hole_cards": ["Ks", "Jh"], "board": ["3d", "As", "Ts"],
                "reasoning": "Call with strong draw + medium hand vs station",
                "_source": f"run_20260628.jsonl:{hand * 2 + 1}",
            },
            {
                "table_id": f"h{hand}", "street": "turn", "action_taken": "fold",
                "relative_strength": "WEAK", "pot": 230, "bb": 10,
                "reasoning": "Fold weak hand below raw pot odds",
                "_source": f"run_20260628.jsonl:{hand * 2 + 2}",
            },
        ])
    report = medium_pot_bet_fold_bleed_metric(rows, min_incidents=3, min_total_exposure=120)
    assert report.failed is True
    assert report.incidents == 3
    assert report.total_exposure == 135
    assert report.examples[0]["first_source"] == "run_20260628.jsonl:1"
    assert report.examples[0]["fold_source"] == "run_20260628.jsonl:2"
    assert report.examples[0]["put_reasoning"].startswith("Call with strong draw")


def test_filter_rows_since_uses_timestamp_or_source_file_date():
    rows = [
        {"timestamp": "2026-06-27T12:00:00Z", "_source_file": "run_20260629.jsonl", "id": "old-ts"},
        {"_source_file": "run_20260628.jsonl", "id": "old-file"},
        {"_source_file": "run_20260629.jsonl", "id": "new-file"},
        {"timestamp": "2026-06-30T00:00:00Z", "id": "new-ts"},
    ]
    assert [r["id"] for r in filter_rows_since(rows, "20260629")] == ["new-file", "new-ts"]
    assert [r["id"] for r in filter_rows_since(rows, "2026-06-29")] == ["new-file", "new-ts"]


def test_stack_csv_reader_and_delta_metric(tmp_path):
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text("tableNumber,stackChips\n1,1000\n2,1030\n3,900\n", encoding="utf-8")
    samples = stack_samples_from_csv(csv_path)
    assert stack_deltas(samples) == [30, -130]
