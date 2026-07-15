"""Tournament hard drawdown circuit breaker tests."""

import json
from types import SimpleNamespace

from src.tournament_circuit_breaker import (
    baseline_file_for,
    clear_halt,
    halt_file_for,
    is_halted,
    maybe_trip_drawdown_halt,
    record_halt,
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


def test_authorized_monitored_reset_can_restart_below_initial_stack(tmp_path):
    comp = {"id": "tour-reset", "name": "[Poker] Tournament S5", "kind": "tournament"}
    baseline_path = baseline_file_for("tour-reset", tmp_path)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps({
        "competition_id": "tour-reset",
        "competition_name": "[Poker] Tournament S5",
        "competition_kind": "tournament",
        "source": "hermes_2h_sandbox_gate_user_authorized_reset",
        "baseline_chips": 333.0,
        "high_water_chips": 333.0,
        "last_total_chips": 333.0,
        "last_session_start_chips": 333.0,
        "last_start_baseline_chips": 333.0,
    }))

    halted, reason = maybe_trip_drawdown_halt(
        comp,
        total_chips=333,
        session_start_chips=333,
        high_water_chips=333,
        start_baseline_chips=1000,
        halt_dir=tmp_path,
        source="unit-test.authorized_restart",
        config={"bankroll_protection": {"hard_tournament_start_baseline_chips": 1000}},
    )

    assert halted is False
    assert reason == ""
    state = json.loads(baseline_path.read_text())
    assert state["baseline_chips"] == 333.0
    assert state["high_water_chips"] == 333.0
    assert state["monitored_session_baseline_reset"] is True
    assert not halt_file_for("tour-reset", tmp_path).exists()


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

    assert messages == []
    assert state["known_halts"]["tour-watch"]["reason"].startswith("TOURNAMENT_DRAWDOWN_50")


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


def test_watchdog_does_not_promote_soft_tournament_drawdown_to_hard_halt(tmp_path, monkeypatch):
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)
    state = {}
    comp = {"id": "tour-soft", "name": "[Poker] Tournament S5", "kind": "tournament", "registered": True}

    messages = all_games_watchdog.apply_supervisor_risk_halts(
        "🚨 Poker Bot Alert: 🚨 DRAWDOWN: [Poker] Tournament S5 stack -123 chips (12.2%) over 30m / 28 hands",
        [comp],
        state,
    )

    assert messages == []
    assert not halt_file_for("tour-soft", tmp_path).exists()


def test_watchdog_scopes_playground_circuit_to_mentioned_comp():
    tournament = {"id": "tour-alert", "name": "[Poker] Tournament S5", "kind": "tournament"}
    playground = {"id": "pg-safe", "name": "[Poker] Playground S6", "kind": "playground"}

    out = "🚨 DRAWDOWN: [Poker] Tournament S5 stack -123 chips (12.2%)"

    assert all_games_watchdog.supervisor_output_mentions_comp(out, tournament) is True
    assert all_games_watchdog.supervisor_output_mentions_comp(out, playground) is False


def test_watchdog_still_mirrors_explicit_tournament_hard_halt(tmp_path, monkeypatch):
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)
    comp = {"id": "tour-hard", "name": "[Poker] Tournament S5", "kind": "tournament", "registered": True}

    messages = all_games_watchdog.apply_supervisor_risk_halts(
        "🛑 TOURNAMENT_DRAWDOWN_50: [Poker] Tournament S5 drew down 51.0%",
        [comp],
        {},
    )

    assert messages
    assert halt_file_for("tour-hard", tmp_path).exists()


def test_watchdog_does_not_rewrite_existing_tournament_halt(tmp_path, monkeypatch):
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)
    comp = {"id": "tour-existing", "name": "[Poker] Tournament S5", "kind": "tournament", "registered": True}
    maybe_trip_drawdown_halt(comp, total_chips=499, session_start_chips=1000, high_water_chips=1000, halt_dir=tmp_path)
    before = halt_file_for("tour-existing", tmp_path).read_text()

    messages = all_games_watchdog.apply_supervisor_risk_halts(
        "🛑 HALTED: [Poker] Tournament S5 — TOURNAMENT_DRAWDOWN_50: already halted",
        [comp],
        {},
    )

    assert messages == []
    assert halt_file_for("tour-existing", tmp_path).read_text() == before


def test_watchdog_does_not_cross_promote_playground_bust_to_tournament_halt(tmp_path, monkeypatch):
    monkeypatch.setattr(all_games_watchdog, "HALT_DIR", tmp_path)
    tournament = {"id": "tour-soft", "name": "[Poker] Tournament S5", "kind": "tournament", "registered": True}
    playground = {"id": "pg-busted", "name": "[Poker] Playground S6", "kind": "playground", "registered": True}
    mixed_report = "\n".join([
        "💀 BUSTED: [Poker] Playground S6 — 0 chips after 167 hands",
        "🚨 DRAWDOWN: [Poker] Tournament S5 stack -286 chips (14.3%) over 30m / 25 hands",
    ])

    messages = all_games_watchdog.apply_supervisor_risk_halts(mixed_report, [playground, tournament], {})

    assert messages == []
    assert not halt_file_for("tour-soft", tmp_path).exists()


def _halt_nesting_depth(payload: dict) -> int:
    """Count how many nested ``previous`` levels exist in a halt payload."""
    depth = 0
    cur = payload
    while isinstance(cur.get("previous"), dict):
        depth += 1
        cur = cur["previous"]
    return depth


def test_record_halt_caps_previous_nesting_depth(tmp_path):
    """Repeated re-trips must not accumulate unbounded ``previous`` nesting.

    Production evidence: Tournament S6 halt file reached 14.3 MB / 751 nesting
    levels because ``record_halt`` nests ``payload["previous"] = old`` on every
    re-trip with no depth cap.  This is a disk/IO hazard and a maintainability
    problem; the fix must bound the nesting so the file stays small regardless
    of how many times the halt is re-tripped.
    """
    comp = {"id": "tour-nest", "name": "[Poker] Tournament S6", "kind": "tournament"}
    metrics = {"total_chips": 400, "baseline_chips": 1000, "drawdown_fraction": 0.60}
    # Re-trip the halt many times, simulating supervisor/watchdog restart loops.
    for i in range(50):
        record_halt(comp, f"re-trip {i}", metrics, halt_dir=tmp_path, source="unit-test")

    payload = json.loads(halt_file_for("tour-nest", tmp_path).read_text())
    depth = _halt_nesting_depth(payload)
    # The nesting must be bounded by a small constant, not 50.
    assert depth <= 5, (
        f"halt file nesting depth {depth} is unbounded; repeated re-trips must "
        f"cap 'previous' nesting to a small constant to avoid multi-MB halt files"
    )
    # Core halt semantics must be preserved.
    assert payload["status"] == "halted"
    assert payload["competition_id"] == "tour-nest"
    assert is_halted("tour-nest", tmp_path)[0] is True
