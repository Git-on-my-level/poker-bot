import json

from src import hand_logger
from src.hand_logger import log_decision


def test_log_decision_records_bb_normalized_amount_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(hand_logger, "HAND_LOGS_DIR", tmp_path)

    log_decision(
        table_state={
            "competition_id": "comp-1",
            "table_id": "table-1",
            "hand_id": "hand-1",
            "street": "preflop",
            "hole_cards": ["Ah", "Kh"],
            "board": [],
            "pot": 30,
            "to_call": 20,
            "my_stack": 1000,
            "bb": 10,
            "position": "CO",
            "num_players": 3,
            "amount_kind": "total",
            "total_invested_this_hand": 50,
            "is_preflop_raiser": True,
            "allowed_actions": ["fold", "call", "raise"],
            "decision_source": "preflop",
            "profile_version": "pvp_v4",
        },
        action_taken="raise",
        amount=25,
        confidence=0.9,
        reasoning="3-bet AKs",
    )

    rows = list(tmp_path.glob("run_*.jsonl"))
    assert len(rows) == 1
    record = json.loads(rows[0].read_text().strip())

    assert record["competition_id"] == "comp-1"
    assert record["bb"] == 10
    assert record["pot_bb"] == 3.0
    assert record["to_call_bb"] == 2.0
    assert record["my_stack_bb"] == 100.0
    assert record["amount_kind"] == "total"
    assert record["amount_bb"] == 2.5
    assert record["total_invested_this_hand_bb"] == 5.0
    assert record["is_preflop_raiser"] is True
    assert record["allowed_actions"] == ["fold", "call", "raise"]
    assert record["decision_source"] == "preflop"
    assert record["profile_version"] == "pvp_v4"


def test_log_decision_defaults_amount_kind_unknown_and_never_assumes_bb_10(tmp_path, monkeypatch):
    monkeypatch.setattr(hand_logger, "HAND_LOGS_DIR", tmp_path)

    log_decision(
        table_state={
            "table_id": "table-2",
            "hand_id": "hand-2",
            "street": "flop",
            "pot": 100,
            "to_call": 20,
            "my_stack": 500,
            "bb": 20,
        },
        action_taken="call",
        amount=20,
        confidence=0.5,
        reasoning="call",
    )

    record = json.loads(next(tmp_path.glob("run_*.jsonl")).read_text().strip())
    assert record["amount_kind"] == "unknown"
    assert record["bb"] == 20
    assert record["pot_bb"] == 5.0
    assert record["to_call_bb"] == 1.0
    assert record["amount_bb"] == 1.0
