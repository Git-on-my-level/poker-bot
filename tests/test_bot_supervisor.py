"""Tests for scripts/bot_supervisor.py watchdog process detection and launch config."""

from pathlib import Path
from types import SimpleNamespace
import json

from scripts import bot_supervisor


COMP_ID = "cmqma3c2d3sgjnq1qduj0mgv7"
PROJECT_ROOT = Path("/workspace/poker-bot")


def test_find_bot_process_ignores_bash_nohup_wrapper(monkeypatch):
    """The supervisor must track the python bot PID, not its launch shell.

    `ps aux` shows the detached bash wrapper before the real python process on
    this host. The old substring matcher saw "python" inside the bash command
    line and could persist the wrapper PID, then miss a dead bot later.
    """
    ps_output = f"""
416718 bash bash -c cd /workspace/poker-bot && source .venv/bin/activate && nohup /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml > /workspace/poker-bot/data/logs/bot.log 2>&1 < /dev/null &
416719 python3 /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml
"""

    monkeypatch.setattr(
        bot_supervisor.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=ps_output),
    )

    assert bot_supervisor.find_bot_process(COMP_ID) == 416719


def test_find_bot_process_returns_none_for_only_bash_wrapper(monkeypatch):
    ps_output = f"""
416718 bash bash -c cd /workspace/poker-bot && source .venv/bin/activate && nohup /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml > /workspace/poker-bot/data/logs/bot.log 2>&1 < /dev/null &
"""

    monkeypatch.setattr(
        bot_supervisor.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=ps_output),
    )

    assert bot_supervisor.find_bot_process(COMP_ID) is None


def test_material_loss_threshold_scales_with_stack():
    assert bot_supervisor._material_loss_threshold(1_000) == 50
    assert bot_supervisor._material_loss_threshold(16_146) == 807.3000000000001


def test_supervisor_default_profile_is_canonical_v4():
    """Auto-heal restarts must use the same canonical profile as deploy.sh."""
    assert Path(bot_supervisor.PROFILE) == PROJECT_ROOT / "strategy_profile_pvp_v4.yaml"


def test_competition_mode_for_pvp_uses_playground_loop():
    assert bot_supervisor.competition_mode_for("[Poker] Playground S4") == "playground"
    assert bot_supervisor.competition_mode_for("[Poker] Tournament S4") == "playground"


def test_validate_strategy_profile_rejects_zero_all_in_threshold(tmp_path):
    dangerous = tmp_path / "dangerous.yaml"
    dangerous.write_text("decision_engine:\n  all_in_threshold_facing: 0.0\n")

    try:
        bot_supervisor.validate_strategy_profile(str(dangerous))
    except ValueError as exc:
        assert "all_in_threshold_facing" in str(exc)
    else:
        raise AssertionError("dangerous strategy profile was accepted")


def test_start_bot_uses_inferred_competition_mode_and_canonical_profile(monkeypatch, tmp_path):
    """Tournament auto-starts must use the supported PVP loop and canonical profile."""
    captured = {}

    class FakeProcess:
        pid = 4242

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(bot_supervisor, "PID_DIR", tmp_path / "pids")
    monkeypatch.setattr(bot_supervisor, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(bot_supervisor, "STATE_DIR", tmp_path)
    monkeypatch.setattr(bot_supervisor.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(bot_supervisor.time, "sleep", lambda _seconds: None)

    ok, pid = bot_supervisor.start_bot("tournament-id", "[Poker] Tournament S4")

    assert ok is True
    assert pid == 4242
    cmd = captured["cmd"]
    assert cmd[cmd.index("--competition") + 1] == "playground"
    assert cmd[cmd.index("--strategy-profile") + 1] == str(PROJECT_ROOT / "strategy_profile_pvp_v4.yaml")



def test_decision_context_for_table_is_bounded_and_prefers_last_non_fold(monkeypatch, tmp_path):
    logs = tmp_path / "hand_logs"
    logs.mkdir()
    table_id = "table-123"
    (logs / "run_20260626.jsonl").write_text("\n".join([
        json.dumps({"table_id": "other", "action_taken": "raise"}),
        json.dumps({
            "table_id": table_id, "street": "flop", "action_taken": "fold",
            "amount": 0, "to_call": 20, "pot": 80, "hand_equity": 0.12,
            "relative_strength": "WEAK", "reasoning": "folding junk",
        }),
        json.dumps({
            "table_id": table_id, "street": "turn", "action_taken": "call",
            "amount": 40, "to_call": 40, "pot": 160, "hand_equity": 0.58,
            "relative_strength": "MEDIUM", "reasoning": "calling down",
        }),
    ]) + "\n")

    monkeypatch.setattr(bot_supervisor, "PROJECT_ROOT", tmp_path)

    ctx = bot_supervisor.decision_context_for_table(table_id)

    assert "ctx=turn call" in ctx
    assert "eq=0.58" in ctx
    assert "calling down" in ctx


def test_board_pair_trap_pattern_dedupes_by_event_set():
    state = {}
    now = 1_000_000
    first = bot_supervisor.record_board_pair_trap_event(
        state, "comp-1", "Tournament", 10, -100, ["8s", "8c"],
        ["4s", "3c", "4d", "Qs", "Qd"], now_epoch=now,
    )
    assert first is None

    second = bot_supervisor.record_board_pair_trap_event(
        state, "comp-1", "Tournament", 11, -200, ["Ad", "Jc"],
        ["Ts", "4s", "6c", "4h", "Ks"], now_epoch=now + 60,
    )
    assert second is not None
    assert "repeated BOARD-PAIR TRAP losses: 2" in second
    assert "total Δ=-300" in second

    duplicate = bot_supervisor.record_board_pair_trap_event(
        state, "comp-1", "Tournament", 11, -200, ["Ad", "Jc"],
        ["Ts", "4s", "6c", "4h", "Ks"], now_epoch=now + 120,
    )
    assert duplicate is None


def test_drawdown_window_escalates_and_dedupes():
    state = {}
    samples = [
        {"table": 1, "ts": 1_000, "stack": 2000},
        {"table": 2, "ts": 1_300, "stack": 1900},
        {"table": 3, "ts": 1_600, "stack": 1750},
    ]

    alert = bot_supervisor.record_drawdown_samples(
        state, "comp-1", "Tournament", samples, now_epoch=1_600,
    )
    assert alert is not None
    assert "DRAWDOWN" in alert
    assert "-250 chips" in alert
    assert "12.5%" in alert

    duplicate = bot_supervisor.record_drawdown_samples(
        state, "comp-1", "Tournament", samples, now_epoch=1_700,
    )
    assert duplicate is None

    moving_window_duplicate = bot_supervisor.record_drawdown_samples(
        state, "comp-1", "Tournament", [
            {"table": 4, "ts": 1_700, "stack": 1745},
        ], now_epoch=1_700,
    )
    assert moving_window_duplicate is None

    materially_worse = bot_supervisor.record_drawdown_samples(
        state, "comp-1", "Tournament", [
            {"table": 5, "ts": 1_760, "stack": 1600},
        ], now_epoch=1_760,
    )
    assert materially_worse is not None
    assert "-400 chips" in materially_worse


def test_cap_big_loss_alerts_keeps_worst_three():
    alerts = [
        "🔴 BIG LOSS: tbl 1 AA on [] → -50 chips",
        "🔴 BIG LOSS: tbl 2 KK on [] → -200 chips",
        "🔴 BIG LOSS: tbl 3 QQ on [] → -75 chips",
        "🔴 BIG LOSS: tbl 4 JJ on [] → -400 chips",
    ]

    capped = bot_supervisor.cap_big_loss_alerts(alerts, limit=3)

    assert len(capped) == 4
    assert "tbl 4" in capped[0]
    assert "tbl 2" in capped[1]
    assert "tbl 3" in capped[2]
    assert "suppressed 1 additional BIG LOSS" in capped[3]
