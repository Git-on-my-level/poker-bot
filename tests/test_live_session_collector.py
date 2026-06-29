import json
from pathlib import Path

from scripts.live_session_collector import collect


def test_live_session_collector_builds_curve_and_flags_large_drops(tmp_path: Path):
    log = tmp_path / "bot.log"
    log.write_text("\n".join([
        "00:37:30 [poker-bot] INFO: STARTUP SYNC from API: bankroll=0, total=1040, hands=2347, chipState=locked_in_play",
        "00:40:00 [poker-bot] INFO: Action submitted: table=t1 action=raise amount=25 conf=0.90",
        "00:47:28 [poker-bot] WARNING: CHIP AUDIT: 999 stuck on table, 0 bankroll (total=999). Known quirk — no client-side fix. Continuing to poll.",
        "01:02:35 [poker-bot] WARNING: CHIP AUDIT: 881 stuck on table, 0 bankroll (total=881). Known quirk — no client-side fix. Continuing to poll.",
        "01:02:36 [src.decision_engine] WARNING: RISK_OVERLAY_DOWNGRADE risk overlay: downgrade proactive all_in to capped raise",
        "01:03:00 [src.arena_client] WARNING: Server error 500 (1 consecutive) — backing off 2.0s",
    ]))
    hand_log = tmp_path / "hands.jsonl"
    hand_log.write_text("\n".join([
        json.dumps({"action_taken": "raise", "amount": 25}),
        json.dumps({"action_taken": "fold", "amount": 0}),
    ]) + "\n")

    result = collect(log, hand_log)

    assert result["initial"]["chips"] == 1040
    assert result["current"]["chips"] == 881
    assert result["delta_from_initial"] == -159
    assert result["large_drops"] == [{"from_ts": "00:47:28", "to_ts": "01:02:35", "from": 999.0, "to": 881.0, "delta": -118.0}]
    assert result["actions"]["counts"]["raise"] == 1
    assert result["risk_events"]
    assert result["api_events"]["total"] == 1
    assert result["hand_log"]["raise_size"]["max"] == 25
