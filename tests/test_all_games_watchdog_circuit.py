from scripts import all_games_watchdog as w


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

    assert len(messages) == 1
    assert "JOIN PAUSED" in messages[0]


def test_supervisor_loss_output_trips_circuit():
    assert w.should_trip_circuit_from_supervisor("🚨 DRAWDOWN: stack -400 chips") is True
    assert w.should_trip_circuit_from_supervisor("all healthy") is False
