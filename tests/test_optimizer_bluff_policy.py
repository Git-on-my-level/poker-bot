import copy
import json

import optimizer


BASE_PROFILE = {
    "postflop": {
        "bluff": {
            "base_prob_heads_up": 0.10,
            "river_boost": 1.30,
            "wet_modifier": 0.75,
        },
        "flop": {"bluff": 0.18},
        "turn": {"bluff": 0.32},
    },
    "optimizer": {
        "bluff_policy": {
            "enabled": True,
            "targets": {
                "total_bluff_pct": [0.10, 0.16, 0.22],
                "safe_semibluff_pct": [0.06, 0.10, 0.14],
                "pure_bluff_pct": [0.01, 0.03, 0.05],
            },
            "risk_caps": {
                "max_stack_at_risk_per_bluff": 0.25,
                "max_total_stack_at_risk_per_100_hands": 0.35,
                "no_bluff_if_stack_multiple_ge": 6.0,
                "no_bluff_if_facing_bet_frac_gt": 0.60,
                "no_bluff_if_spr_lt": 3.0,
                "no_river_pure_bluff": True,
            },
            "opportunity_gates": {
                "weak_draw_facing_bet_freq": 0.10,
                "weak_blocker_flop_freq": 0.05,
                "air_draw_facing_bet_freq": 0.04,
            },
        }
    },
}


def _patch_optimizer_io(monkeypatch, profile=None, state=None, chips=4100):
    saved = {}
    profile = copy.deepcopy(profile or BASE_PROFILE)
    state = copy.deepcopy(state or {
        "changes": [],
        "last_chips": chips,
        "chip_history": [
            {"table": i, "stack": chips + (i % 2)} for i in range(5)
        ],
    })

    monkeypatch.setattr(optimizer, "load_yaml", lambda: profile)
    monkeypatch.setattr(optimizer, "save_yaml", lambda p: saved.setdefault("profile", copy.deepcopy(p)))
    monkeypatch.setattr(optimizer, "load_optimizer_state", lambda: state)
    monkeypatch.setattr(optimizer, "save_optimizer_state", lambda s: saved.setdefault("state", copy.deepcopy(s)))
    monkeypatch.setattr(optimizer, "get_chip_count", lambda: chips)
    return saved


def test_low_bluff_pct_tunes_safe_policy_gate_not_global_bluff_param(monkeypatch):
    saved = _patch_optimizer_io(monkeypatch)
    stats = {"bluffPct": 0.047, "wtsd": 0.17, "wsd": 0.55}

    applied = optimizer.apply_fix("bluffPct", "low", dry_run=False, stats=stats)

    assert applied is True
    assert saved["profile"]["optimizer"]["bluff_policy"]["opportunity_gates"]["weak_draw_facing_bet_freq"] == 0.11
    assert saved["profile"]["postflop"]["bluff"]["base_prob_heads_up"] == 0.10
    last_change = saved["state"]["changes"][-1]
    assert last_change["param"] == "optimizer.bluff_policy.opportunity_gates.weak_draw_facing_bet_freq"
    assert last_change["stat_fixed"] == "bluffPct"


def test_low_bluff_pct_refuses_more_bluffs_when_wtsd_call_down_leak_is_high(monkeypatch):
    saved = _patch_optimizer_io(monkeypatch)
    stats = {"bluffPct": 0.047, "wtsd": 0.41, "wsd": 0.55}

    applied = optimizer.apply_fix("bluffPct", "low", dry_run=False, stats=stats)

    assert applied is False
    assert "profile" not in saved
    assert "state" not in saved


def test_low_bluff_pct_refuses_more_bluffs_on_recent_chip_drawdown(monkeypatch):
    saved = _patch_optimizer_io(monkeypatch, state={"changes": [], "last_chips": 5000}, chips=4100)
    stats = {"bluffPct": 0.047, "wtsd": 0.17, "wsd": 0.55}

    applied = optimizer.apply_fix("bluffPct", "low", dry_run=False, stats=stats)

    assert applied is False
    assert "profile" not in saved
    assert "state" not in saved


def test_optimizer_blocks_any_fix_on_material_recent_chip_trend(monkeypatch):
    saved = _patch_optimizer_io(
        monkeypatch,
        state={
            "changes": [],
            "last_chips": 5000,
            "chip_history": [
                {"table": 1, "stack": 5000},
                {"table": 2, "stack": 4900},
                {"table": 3, "stack": 4600},
                {"table": 4, "stack": 4300},
            ],
        },
        chips=4100,
    )
    stats = {"wtsd": 0.40, "wsd": 0.55}

    applied = optimizer.apply_fix("wtsd", "high", dry_run=False, stats=stats)

    assert applied is False
    assert "profile" not in saved


def test_record_chip_history_keeps_bounded_recent_window():
    state = {"chip_history": [{"table": i, "stack": 1000 + i} for i in range(30)]}
    optimizer.record_chip_history(state, 900, max_samples=25)
    assert len(state["chip_history"]) == 25
    assert state["chip_history"][-1]["stack"] == 900


def test_low_bluff_pct_allows_bump_with_bounded_historical_outlier_risk(monkeypatch):
    saved = _patch_optimizer_io(monkeypatch)
    stats = {
        "bluffPct": 0.050,
        "wtsd": 0.17,
        "wsd": 0.55,
        "maxStackRiskedByBluffPct": 0.198,
        "stackRiskedByBluffsPct": 1.03,
        "_sample_size": 6243,
    }

    applied = optimizer.apply_fix("bluffPct", "low", dry_run=False, stats=stats)

    assert applied is True
    assert saved["profile"]["optimizer"]["bluff_policy"]["opportunity_gates"]["weak_draw_facing_bet_freq"] == 0.11


def test_compute_local_stats_splits_bluff_buckets_and_stack_risk(tmp_path, monkeypatch):
    log_dir = tmp_path / "hand_logs"
    log_dir.mkdir()
    records = [
        {"hand_id": "h1_preflop_a", "street": "preflop", "action_taken": "raise", "confidence": 0.9},
        {
            "hand_id": "h1_flop_b",
            "street": "flop",
            "action_taken": "raise",
            "confidence": 0.45,
            "reasoning": "V20: BLUFF-RAISE weak draw facing bet",
            "to_call": 20,
            "my_stack": 1000,
        },
        {"hand_id": "h2_preflop_a", "street": "preflop", "action_taken": "call", "confidence": 0.9},
        {
            "hand_id": "h2_turn_b",
            "street": "turn",
            "action_taken": "raise",
            "confidence": 0.40,
            "reasoning": "pure bluff air draw facing bet",
            "to_call": 50,
            "my_stack": 1000,
        },
    ]
    with open(log_dir / "run_20260623.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    monkeypatch.setattr(optimizer, "HAND_LOGS_DIR", log_dir)

    stats = optimizer.compute_local_stats()

    assert stats["bluffPct"] == 0.6667
    assert stats["safeSemiBluffRaisePct"] == 0.3333
    assert stats["pureBluffRaisePct"] == 0.3333
    assert stats["stackRiskedByBluffsPct"] == 0.07
    assert stats["maxStackRiskedByBluffPct"] == 0.05
