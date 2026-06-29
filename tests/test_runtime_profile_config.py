"""Regression tests for canonical runtime profile wiring.

The bot has multiple operational entrypoints (supervisor, self-heal, optimizer).
They must all target the same currently intended PVP profile, otherwise an
infra restart can silently run a different strategy than deploy/backtests.
"""

from pathlib import Path

import optimizer
from scripts import bot_supervisor, playground_self_improver, self_heal
from scripts.backtest_generalized_postflop_policy import load_production_profile
from src.strategy_profile import StrategyProfile


PROJECT_ROOT = Path("/workspace/poker-bot")
CANONICAL_PROFILE = PROJECT_ROOT / "strategy_profile_pvp_v4.yaml"
LEGACY_PROFILE_NAME = "strategy_profile_pvp.yaml"


def test_all_operational_entrypoints_use_canonical_v4_profile():
    assert Path(bot_supervisor.PROFILE) == CANONICAL_PROFILE
    assert optimizer.PROFILE_PATH == CANONICAL_PROFILE
    assert self_heal.STRATEGY_PROFILE == CANONICAL_PROFILE
    assert playground_self_improver.PVP_PROFILE_PATH == CANONICAL_PROFILE


def test_self_heal_bot_command_uses_canonical_v4_profile():
    assert "--strategy-profile strategy_profile_pvp_v4.yaml" in self_heal.BOT_CMD
    assert "--strategy-profile strategy_profile_pvp.yaml" not in self_heal.BOT_CMD


def test_strategy_regression_suite_uses_canonical_v4_profile():
    regression_path = PROJECT_ROOT / "tests" / "test_strategy_regression.py"
    content = regression_path.read_text()

    assert "strategy_profile_pvp_v4.yaml" in content
    assert LEGACY_PROFILE_NAME not in content


def test_canonical_v4_profile_exists_and_activates_pvp_policy():
    assert CANONICAL_PROFILE.exists()

    StrategyProfile.reset_instance()
    profile = StrategyProfile.load(str(CANONICAL_PROFILE))

    assert profile.version == "v4-pvp-disciplined"
    assert profile.get("pvp_mode") is True
    assert profile.get("decision_engine.all_in_threshold_facing") == 0.55
    assert profile.get("postflop.realization.air_no_draw_flop_cushion") == 0.08
    assert profile.get("postflop.realization.weak_no_draw_cushion") == 0.12
    assert profile.get("postflop.realization.dominated_nodraw_turn_cap") == 0.30
    assert profile.get("postflop.realization.dominated_nodraw_inflated_pot_factor") == 0.75
    assert profile.get("postflop.realization.dominated_nodraw_spr_commit_threshold") == 1.5
    assert profile.get("postflop.realization.medium_single_draw_call_pot_frac_cap") == 0.40
    assert profile.get("postflop.thin_value.disable_weak_on_paired_river") is True


def test_main_defaults_pvp_runtime_to_canonical_v4_profile():
    main_path = PROJECT_ROOT / "src" / "main.py"
    content = main_path.read_text(encoding="utf-8")

    assert '"strategy_profile_pvp_v4.yaml"' in content
    assert "STRATEGY_PROFILE_ACTIVE" in content
    assert "Refusing to start PVP bot without canonical PVP strategy profile" in content


def test_profiles_do_not_define_competition_specific_strategy_contexts():
    for profile_path in (CANONICAL_PROFILE, PROJECT_ROOT / LEGACY_PROFILE_NAME):
        content = profile_path.read_text(encoding="utf-8")
        assert "competition_name_keywords" not in content
        assert "contexts:" not in content


def test_backtest_refuses_missing_or_non_pvp_production_profile(tmp_path):
    StrategyProfile.reset_instance()
    missing = tmp_path / "missing.yaml"
    try:
        load_production_profile(str(missing))
    except FileNotFoundError as exc:
        assert "Refusing to backtest" in str(exc)
    else:
        raise AssertionError("missing production profile should fail loud")

    non_pvp = tmp_path / "non_pvp.yaml"
    non_pvp.write_text("version: v1-default\npvp_mode: false\n", encoding="utf-8")
    StrategyProfile.reset_instance()
    try:
        load_production_profile(str(non_pvp))
    except ValueError as exc:
        assert "not a PVP profile" in str(exc)
    else:
        raise AssertionError("non-PVP production profile should fail loud")


def test_playground_self_improver_uses_adaptive_advisor_signals():
    profile = {
        "decision_engine": {
            "raise_threshold_no_bet": 0.45,
            "cbet_size_modifier": 0.65,
        },
        "postflop": {"realization": {"weak_no_draw_cushion": 0.12}},
        "risk_overlay": {"max_risk_pct_big_stack": 0.20},
    }
    summary = {
        "decisions_replayed": 1000,
        "by_advisory_action": {"SHADOW_CHECK_INSTEAD": 75},
        "s4_leak_proxies": {"risk_cap_blocks": 2},
        "bot_regime_signals": {"build_pot_then_fold_rate": 0.08},
        "bot_regime_final": {"high_water_drawdown": 0.30},
    }

    changes = playground_self_improver.adjust_from_adaptive_advisor(profile, summary)

    assert changes
    assert profile["decision_engine"]["raise_threshold_no_bet"] == 0.47
    assert profile["decision_engine"]["cbet_size_modifier"] == 0.62
    assert profile["postflop"]["realization"]["weak_no_draw_cushion"] == 0.14
    assert profile["risk_overlay"]["max_risk_pct_big_stack"] == 0.18


def test_playground_self_improver_ignores_tiny_adaptive_samples():
    profile = {"decision_engine": {"raise_threshold_no_bet": 0.45}}
    summary = {
        "decisions_replayed": playground_self_improver.ADAPTIVE_MIN_DECISIONS - 1,
        "by_advisory_action": {"SHADOW_CHECK_INSTEAD": 50},
        "bot_regime_signals": {"build_pot_then_fold_rate": 1.0},
    }

    changes = playground_self_improver.adjust_from_adaptive_advisor(profile, summary)

    assert changes == []
    assert profile["decision_engine"]["raise_threshold_no_bet"] == 0.45
