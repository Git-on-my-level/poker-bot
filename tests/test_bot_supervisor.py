"""Tests for scripts/bot_supervisor.py watchdog process detection and launch config."""

from pathlib import Path
from types import SimpleNamespace
import json

from scripts import bot_supervisor


COMP_ID = "cmqma3c2d3sgjnq1qduj0mgv7"
PROJECT_ROOT = Path("/workspace/poker-bot")


def test_api_degraded_dedupe_suppresses_repeat_within_window(monkeypatch, tmp_path):
    """Same degradation within 30 min is suppressed unless severity grew ≥20."""
    state_file = tmp_path / "loss_state.json"
    monkeypatch.setattr(bot_supervisor, "_LOSS_STATE_FILE", state_file)

    # First alert fires
    assert bot_supervisor._api_degraded_should_alert("cid-x", api_errors=15) is True
    bot_supervisor._mark_api_degraded_alerted("cid-x", api_errors=15)

    # Same severity within the window: suppressed
    assert bot_supervisor._api_degraded_should_alert("cid-x", api_errors=18) is False

    # Severity grew past the step: re-alert
    assert bot_supervisor._api_degraded_should_alert("cid-x", api_errors=40) is True
    bot_supervisor._mark_api_degraded_alerted("cid-x", api_errors=40)

    # Recovery clears dedupe so the next outage always alerts
    bot_supervisor._clear_api_degraded_alert("cid-x")
    assert bot_supervisor._api_degraded_should_alert("cid-x", api_errors=15) is True


def test_api_degraded_dedupe_expires_after_window(monkeypatch, tmp_path):
    """After the 30-min window, a new degraded state always fires."""
    import time as _time
    state_file = tmp_path / "loss_state.json"
    monkeypatch.setattr(bot_supervisor, "_LOSS_STATE_FILE", state_file)

    bot_supervisor._mark_api_degraded_alerted("cid-old", api_errors=50)
    # Backdate the recorded timestamp to outside the window
    state = bot_supervisor._load_loss_state()
    state["api_degraded_alerts"]["cid-old"]["ts"] = int(_time.time()) - 3600
    bot_supervisor._save_loss_state(state)

    assert bot_supervisor._api_degraded_should_alert("cid-old", api_errors=50) is True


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
    # Single-hand alerts should ignore routine 50-chip noise near the starting stack,
    # while still scaling for large stacks.  Drawdown alerts catch repeated smaller
    # losses over the time window.
    assert bot_supervisor._material_loss_threshold(1_000) == 75
    assert bot_supervisor._material_loss_threshold(16_146) == 1130.22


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


def test_collect_runtime_process_rows_ignores_shell_commands_containing_src_main(monkeypatch, tmp_path):
    ps_output = """21401 bash /usr/bin/bash -c echo src.main --competition playground --competition-id fake
21354 python3 /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id cmquott8z2w7v8gtlblybpy7n
"""
    monkeypatch.setattr(
        bot_supervisor.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=ps_output),
    )
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    (pid_dir / "bot_cmquott8z2w7v8gtlblybpy7n.pid").write_text("21354")
    monkeypatch.setattr(bot_supervisor, "PID_DIR", pid_dir)

    rows = bot_supervisor.collect_runtime_process_rows()

    assert [row["pid"] for row in rows] == [21354]
    assert rows[0]["competition_id"] == "cmquott8z2w7v8gtlblybpy7n"


def test_runtime_governance_flags_direct_tournament_and_missing_durable_metadata():
    violations = bot_supervisor.runtime_governance_violations([
        {
            "pid": 100,
            "args": "python -m src.main --competition tournament --hot-reload",
        }
    ])

    assert any("direct src.main tournament launch" in v for v in violations)
    assert any("durable log/PID" in v for v in violations)
    assert any("unscoped Tournament hot-reload" in v for v in violations)


def test_runtime_governance_accepts_supervisor_playground_tournament_shape():
    violations = bot_supervisor.runtime_governance_violations([
        {
            "pid": 101,
            "competition_id": "cid-1",
            "args": "python -m src.main --competition playground --competition-id cid-1 --strategy-profile strategy_profile_pvp_v4.yaml",
            "log_file": "/workspace/poker-bot/data/logs/bot_cid-1.log",
            "pid_file": "/workspace/poker-bot/data/pids/bot_cid-1.pid",
        }
    ])

    assert violations == []


def test_api_degradation_flags_process_alive_but_api_blind(monkeypatch, tmp_path):
    comp_id = "cid-api-blind"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setattr(bot_supervisor, "LOG_DIR", log_dir)
    # Use timestamps within the last few minutes so the recency filter passes.
    import time as _time
    now = _time.localtime()
    def _ts(offset_s):
        t = _time.localtime(_time.time() - offset_s)
        return f"{t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"
    lines = []
    for i in range(12):
        lines.append(f"{_ts(i*3)} [src.arena_client] WARNING: Server error 500 ({i+1} consecutive) — backing off")
        lines.append(f"{_ts(i*3+1)} [poker-bot] ERROR: Failed to get pending actions: Server error 500")
    log = log_dir / f"bot_{comp_id}.log"
    log.write_text("\n".join(lines))

    result = bot_supervisor.check_api_degradation(comp_id, tail_lines=100)

    assert result["degraded"] is True
    assert result["api_errors"] >= 10


def test_run_health_check_alerts_api_degradation(monkeypatch, tmp_path):
    comp_id = "cid-api-alert"
    comp = {"id": comp_id, "name": "[Poker] Tournament S4", "registered": True, "rank": 1, "score": 1000, "hands": 10}
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setattr(bot_supervisor, "LOG_DIR", log_dir)
    # Isolate the dedupe state so previous runs don't suppress this alert
    monkeypatch.setattr(bot_supervisor, "_LOSS_STATE_FILE", tmp_path / "loss_state.json")
    import time as _time
    def _ts(offset_s):
        t = _time.localtime(_time.time() - offset_s)
        return f"{t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"
    lines = []
    for i in range(12):
        lines.append(f"{_ts(i*3)} [src.arena_client] WARNING: Server error 500 ({i+1} consecutive) — backing off")
        lines.append(f"{_ts(i*3+1)} [poker-bot] ERROR: Failed to get pending actions: Server error 500")
    (log_dir / f"bot_{comp_id}.log").write_text("\n".join(lines))
    monkeypatch.setattr(bot_supervisor, "get_client", lambda: object())
    monkeypatch.setattr(bot_supervisor, "discover_competitions", lambda _client: [comp])
    monkeypatch.setattr(bot_supervisor, "bot_alive", lambda _cid: True)
    monkeypatch.setattr(bot_supervisor, "check_timeout_bleed", lambda _cid: {"bleeding": False})
    monkeypatch.setattr(bot_supervisor, "check_large_hand_losses", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(bot_supervisor, "collect_runtime_process_rows", lambda: [], raising=False)

    _report, alerts = bot_supervisor.run_health_check(do_heal=False)

    assert any("API-DEGRADED" in alert for alert in alerts)


def test_run_health_check_alerts_timeout_bleed_probe_api_error(monkeypatch):
    comp = {"id": "cid-timeout-api", "name": "[Poker] Tournament S4", "registered": True, "rank": 1, "score": 1000, "hands": 10}
    monkeypatch.setattr(bot_supervisor, "get_client", lambda: object())
    monkeypatch.setattr(bot_supervisor, "discover_competitions", lambda _client: [comp])
    monkeypatch.setattr(bot_supervisor, "bot_alive", lambda _cid: True)
    monkeypatch.setattr(bot_supervisor, "check_timeout_bleed", lambda _cid: {"bleeding": False, "error": "Server error 503"})
    monkeypatch.setattr(bot_supervisor, "check_api_degradation", lambda _cid: {"degraded": False})
    monkeypatch.setattr(bot_supervisor, "check_large_hand_losses", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(bot_supervisor, "collect_runtime_process_rows", lambda: [], raising=False)

    _report, alerts = bot_supervisor.run_health_check(do_heal=False)

    assert any("API-DEGRADED" in alert and "timeout-bleed check" in alert for alert in alerts)


def test_run_health_check_emits_runtime_governance_violations(monkeypatch):

    comp = {"id": "tour-governance", "name": "[Poker] Tournament S4", "registered": True, "rank": 1, "score": 1000, "hands": 1}
    monkeypatch.setattr(bot_supervisor, "get_client", lambda: object())
    monkeypatch.setattr(bot_supervisor, "discover_competitions", lambda _client: [comp])
    monkeypatch.setattr(bot_supervisor, "bot_alive", lambda _cid: True)
    monkeypatch.setattr(bot_supervisor, "check_timeout_bleed", lambda _cid: {"bleeding": False})
    monkeypatch.setattr(bot_supervisor, "check_large_hand_losses", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        bot_supervisor,
        "collect_runtime_process_rows",
        lambda: [{"pid": 777, "args": "python -m src.main --competition tournament --hot-reload"}],
        raising=False,
    )

    _report, alerts = bot_supervisor.run_health_check(do_heal=False)

    assert any("RUNTIME GOVERNANCE" in alert for alert in alerts)
    assert any("direct src.main tournament launch" in alert for alert in alerts)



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


def test_board_pair_trap_flags_overpair_not_underpair_or_trips():
    assert bot_supervisor._is_board_pair_trap(["Kh", "Ks"], ["7s", "Qd", "7h"])
    assert not bot_supervisor._is_board_pair_trap(["5h", "5s"], ["Jh", "Qh", "4s", "Qc", "3d"])
    assert not bot_supervisor._is_board_pair_trap(["7c", "7d"], ["7s", "Qd", "7h"])
    assert not bot_supervisor._is_board_pair_trap(["Ad", "Jc"], ["Ts", "4s", "6c", "4h", "Ks"])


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
