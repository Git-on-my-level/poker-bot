"""Tournament hard drawdown circuit breaker tests."""

import json
from types import SimpleNamespace

from src.tournament_circuit_breaker import (
    baseline_file_for,
    clear_halt,
    halt_file_for,
    is_halted,
    maybe_trip_drawdown_halt,
    update_drawdown_baseline,
)
from scripts import all_games_watchdog, bot_supervisor


def test_tournament_50_percent_drawdown_triggers_durable_halt(tmp_path):
    comp = {"id": "tour-1", "name": "[Poker] Tournament S4", "kind": "tournament"}
    halted, reason = maybe_trip_drawdown_halt(
        comp,
        total_chips=500,
        session_start_chips=1000,
        high_water_chips=1200,
        halt_dir=tmp_path,
        source="unit-test",
    )

    assert halted is True
    assert "TOURNAMENT_DRAWDOWN_50" in reason
    halt_path = halt_file_for("tour-1", tmp_path)
    assert halt_path.exists()
    payload = json.loads(halt_path.read_text())
    assert payload["competition_id"] == "tour-1"
    assert payload["status"] == "halted"
    assert payload["requires_human_investigation"] is True
    assert payload["metrics"]["drawdown_fraction"] >= 0.50
    assert is_halted("tour-1", tmp_path)[0] is True


def test_tournament_drawdown_uses_durable_high_water_after_restart(tmp_path):
    comp = {"id": "tour-restart", "name": "[Poker] Tournament S4", "kind": "tournament"}

    state = update_drawdown_baseline(
        comp,
        total_chips=7036,
        session_start_chips=1000,
        high_water_chips=7036,
        start_baseline_chips=1000,
        halt_dir=tmp_path,
        source="unit-test.pre_restart_peak",
    )
    assert state["high_water_chips"] == 7036
    assert baseline_file_for("tour-restart", tmp_path).exists()

    halted, reason = maybe_trip_drawdown_halt(
        comp,
        total_chips=1300,
        session_start_chips=1300,
        high_water_chips=1300,
        start_baseline_chips=1000,
        halt_dir=tmp_path,
        source="unit-test.after_restart",
    )

    assert halted is True
    assert "7036" in reason
    payload = json.loads(halt_file_for("tour-restart", tmp_path).read_text())
    assert payload["metrics"]["durable_high_water_chips"] == 7036
    assert payload["metrics"]["baseline_chips"] == 7036


def test_playground_is_not_halted_by_default(tmp_path):
    comp = {"id": "pg-1", "name": "[Poker] Playground S5", "kind": "playground"}
    halted, reason = maybe_trip_drawdown_halt(
        comp,
        total_chips=400,
        session_start_chips=1000,
        high_water_chips=1000,
        halt_dir=tmp_path,
        source="unit-test",
    )

    assert halted is False
    assert reason == ""
    assert not halt_file_for("pg-1", tmp_path).exists()


def test_explicit_override_can_clear_halt(tmp_path):
    comp = {"id": "tour-2", "name": "[Poker] Tournament S4", "kind": "tournament"}
    maybe_trip_drawdown_halt(comp, total_chips=499, session_start_chips=1000, high_water_chips=1000, halt_dir=tmp_path)
    override = tmp_path / "tour-2.clear"
    override.write_text("human reviewed GLM52 collapse and approves clear\n")

    cleared = clear_halt("tour-2", halt_dir=tmp_path, override_file=override)

    assert cleared is True
    halted, reason = is_halted("tour-2", tmp_path)
    assert halted is False
    assert reason == ""
    assert not override.exists()


def test_supervisor_refuses_auto_restart_while_tournament_halted(monkeypatch, tmp_path):
    comp_id = "tour-halted"
    comp = {"id": comp_id, "name": "[Poker] Tournament S4", "registered": True, "rank": 9, "score": 500, "hands": 40}
    maybe_trip_drawdown_halt(comp, total_chips=500, session_start_chips=1000, high_water_chips=1000, halt_dir=tmp_path)

    monkeypatch.setattr(bot_supervisor, "HALT_DIR", tmp_path)
    monkeypatch.setattr(bot_supervisor, "discover_competitions", lambda _client: [comp])
    monkeypatch.setattr(bot_supervisor, "get_client", lambda: object())
    monkeypatch.setattr(bot_supervisor, "bot_alive", lambda _cid: False)
    monkeypatch.setattr(bot_supervisor, "check_timeout_bleed", lambda _cid: {"bleeding": False})
    monkeypatch.setattr(bot_supervisor, "check_large_hand_losses", lambda *_args, **_kwargs: [])

    started = []
    monkeypatch.setattr(bot_supervisor, "start_bot", lambda *args: started.append(args) or (True, 1234))

    report, alerts = bot_supervisor.run_health_check(do_heal=True)

    assert started == []
    assert any("HALTED" in alert and "human" in alert.lower() for alert in alerts)
    assert "AUTO-RESTARTED" not in report


def test_watchdog_join_paused_while_halt_persists(tmp_path, monkeypatch):
    comp = {"id": "tour-watch", "name": "[Poker] Tournament S4", "kind": "tournament", "seasonNumber": 4, "registered": False}
    maybe_trip_drawdown_halt(comp, total_chips=499, session_start_chips=1000, high_water_chips=1000, halt_dir=tmp_path)
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)

    client = SimpleNamespace(join=lambda _cid: (_ for _ in ()).throw(AssertionError("join must not be called")))
    state = {}

    messages = all_games_watchdog.maybe_join_pvp(client, comp, state)

    assert messages
    assert "JOIN PAUSED" in messages[0]
    assert "HALTED" in messages[0]


def test_watchdog_does_not_trip_playground_halt_from_supervisor_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)
    state = {}
    comps = [{"id": "pg-watch", "name": "[Poker] Playground S5", "kind": "playground", "registered": True}]

    messages = all_games_watchdog.apply_supervisor_risk_halts(
        "🚨 DRAWDOWN: [Poker] Playground S5 stack -600 chips (60.0%)",
        comps,
        state,
    )

    assert messages == []
    assert not halt_file_for("pg-watch", tmp_path).exists()
