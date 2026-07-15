from types import SimpleNamespace

from scripts import all_games_watchdog as w


def test_watchdog_never_attempts_admission_for_unregistered_live_game(monkeypatch):
    """Discovery/monitoring must never turn a new season into an auto-entry."""
    class Client:
        def join(self, cid):  # pragma: no cover - must not be called
            raise AssertionError("watchdog must not auto-admit")

    monkeypatch.setattr(w, "participant_status", lambda client, cid: {})
    messages = w.maybe_join_pvp(
        Client(),
        {"id": "comp-new", "name": "[Poker] Playground S8", "kind": "playground", "seasonNumber": 8},
        {},
    )

    assert messages == ["🆕 Detected live [Poker] Playground S8 (season=8, id=comp-new) — admission requires explicit release approval"]


def test_circuit_breaker_pauses_future_join_attempts():
    state = {}
    msg = w.trip_circuit_breaker(state, "comp-1", "drawdown", pause_seconds=3600)
    assert "paused join/rebuy" in msg

    active, reason = w.circuit_breaker_active(state, "comp-1")
    assert active is True
    assert reason == "drawdown"


def test_maybe_join_respects_circuit_breaker_before_arena_join(monkeypatch):
    state = {}
    w.trip_circuit_breaker(state, "comp-1", "big loss", pause_seconds=3600)

    class Client:
        def join(self, cid):  # pragma: no cover - should not be called
            raise AssertionError("join must be paused")

    messages = w.maybe_join_pvp(Client(), {"id": "comp-1", "name": "[Poker] Tournament S4", "kind": "tournament", "seasonNumber": 4}, state)

    assert messages == []
    assert w.circuit_breaker_active(state, "comp-1")[0] is True


def test_repeated_circuit_breaker_same_reason_is_silent_but_renews_pause():
    state = {}
    first = w.trip_circuit_breaker(state, "comp-1", "big loss", pause_seconds=1)
    first_until = state["circuit_breakers"]["comp-1"]["pause_join_until_epoch"]

    second = w.trip_circuit_breaker(state, "comp-1", "big loss", pause_seconds=3600)

    assert "paused join/rebuy" in first
    assert second == ""
    assert state["circuit_breakers"]["comp-1"]["pause_join_until_epoch"] > first_until


def test_supervisor_loss_output_trips_circuit():
    assert w.should_trip_circuit_from_supervisor("🚨 DRAWDOWN: stack -400 chips") is True
    assert w.should_trip_circuit_from_supervisor("all healthy") is False


def test_filter_known_supervisor_halt_removes_header_when_only_known_halt(monkeypatch):
    monkeypatch.setattr(w, "is_halted", lambda cid, halt_dir: (cid == "tour-1", "known halt"))
    out = (
        "🚨 Poker Bot Alert (2026-07-09 03:16:58 UTC):\n"
        "  🛑 HALTED: [Poker] Tournament S5 (tour-1) — TOURNAMENT_DRAWDOWN_50: busted"
    )

    filtered = w.filter_known_supervisor_halts(
        out,
        [{"id": "tour-1", "name": "[Poker] Tournament S5", "kind": "tournament"}],
    )

    assert filtered == ""


def test_filter_known_supervisor_halt_keeps_unrelated_lines(monkeypatch):
    monkeypatch.setattr(w, "is_halted", lambda cid, halt_dir: (cid == "tour-1", "known halt"))
    out = (
        "🚨 Poker Bot Alert (2026-07-09 03:16:58 UTC):\n"
        "  🛑 HALTED: [Poker] Tournament S5 (tour-1) — TOURNAMENT_DRAWDOWN_50: busted\n"
        "  🔴 SUPERVISOR FAILED exit=1: boom"
    )

    filtered = w.filter_known_supervisor_halts(
        out,
        [{"id": "tour-1", "name": "[Poker] Tournament S5", "kind": "tournament"}],
    )

    assert "HALTED" not in filtered
    assert "SUPERVISOR FAILED" in filtered


def test_active_registered_pvp_comps_selects_both_games_only():
    comps = [
        {"id": "pg", "name": "[Poker] Playground S7", "kind": "playground", "registered": True},
        {"id": "tour", "name": "[Poker] Tournament S6", "kind": "tournament", "registered": True},
        {"id": "eval", "name": "[Poker] Eval S1", "kind": "eval", "registered": True},
        {"id": "other", "name": "other", "kind": "other", "registered": False},
    ]

    assert [c["id"] for c in w._active_registered_pvp_comps(comps)] == ["pg", "tour"]


def test_render_watchdog_equity_charts_emits_media_lines(monkeypatch, tmp_path):
    chart_script = tmp_path / ".hermes" / "skills" / "poker-bot" / "arena-chip-stack-chart" / "scripts" / "arena_chip_stack_chart.py"
    chart_script.parent.mkdir(parents=True)
    chart_script.write_text("# fake")
    monkeypatch.setattr(w.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(w, "PYTHON", tmp_path / "missing-python")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        cid = cmd[cmd.index("--competition-id") + 1]
        return SimpleNamespace(
            returncode=0,
            stdout=f"noise\nPNG /tmp/{cid}.png\nCSV /tmp/{cid}.csv\n",
            stderr="",
        )

    monkeypatch.setattr(w.subprocess, "run", fake_run)

    lines = w.render_watchdog_equity_charts([
        {"id": "pg", "name": "[Poker] Playground S7", "kind": "playground", "seasonNumber": 7, "registered": True},
        {"id": "tour", "name": "[Poker] Tournament S6", "kind": "tournament", "seasonNumber": 6, "registered": True},
    ])

    assert any("Playground S7" in line and "MEDIA:/tmp/pg.png" in line for line in lines)
    assert any("Tournament S6" in line and "MEDIA:/tmp/tour.png" in line for line in lines)
    assert len(calls) == 2
