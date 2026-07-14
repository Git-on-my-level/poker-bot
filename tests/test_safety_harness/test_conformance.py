"""TDD: conformance test — replay Table 81874 JSONL records through
legacy adapter and harness, proving 1665 against observed stack 333 rejects.
"""
from __future__ import annotations

import pytest

from src.safety_harness.arena_state_machine import ArenaStateMachine
from src.safety_harness.decision_context import (
    ActionIntent,
    ActionKind,
    Rejection,
    RejectionReason,
)
from src.safety_harness.legacy_adapter import (
    action_kind_from_string,
    context_from_record,
    legal_actions_from_strings,
    translate,
)
from src.safety_harness.replay_loader import load_records_by_table
from src.safety_harness.validator import validate_action

TABLE_81874_ID = "cmriqiwumtl6ust8nkydbgndc"
HAND_LOG_DIR = "hand_logs"


class TestLegacyAdapterRoundTrip:
    """Prove the legacy adapter preserves all fields correctly for real records."""

    def test_all_table_81874_records_parse_without_error(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        assert len(records) == 7, f"Expected 7 records, got {len(records)}"

        for i, rec in enumerate(records):
            ctx, kind, amount = translate(rec)
            assert ctx.table_id == TABLE_81874_ID
            assert ctx.my_stack == 333.0
            assert isinstance(kind, ActionKind)
            assert rec["hand_id"] in ctx.hand_id or ctx.hand_id == rec["hand_id"]

    def test_adapter_preserves_legal_actions_exactly(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        # Record 0: all 4 actions
        ctx = context_from_record(records[0])
        assert ActionKind.FOLD in ctx.legal_actions
        assert ActionKind.CALL in ctx.legal_actions
        assert ActionKind.RAISE in ctx.legal_actions
        assert ActionKind.ALL_IN in ctx.legal_actions

        # Record 6: only fold/call
        ctx = context_from_record(records[6])
        assert ctx.legal_actions == frozenset({ActionKind.FOLD, ActionKind.CALL})

    def test_adapter_preserves_amount_fields(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        # Record 5: no min_amount/max_amount in JSONL; adapter derives from
        # to_call=666 and my_stack=333, then corrects min>max to max=min.
        ctx = context_from_record(records[5])
        assert ctx.to_call == 666.0
        assert ctx.my_stack == 333.0
        assert ctx.min_amount == 666.0  # from to_call
        assert ctx.max_amount == 666.0  # corrected: min > my_stack forces max=min

    def test_action_string_mapping_covers_all_production_actions(self):
        assert action_kind_from_string("fold") == ActionKind.FOLD
        assert action_kind_from_string("check") == ActionKind.CHECK
        assert action_kind_from_string("call") == ActionKind.CALL
        assert action_kind_from_string("raise") == ActionKind.RAISE
        assert action_kind_from_string("bet") == ActionKind.RAISE
        assert action_kind_from_string("all_in") == ActionKind.ALL_IN
        assert action_kind_from_string("all-in") == ActionKind.ALL_IN

    def test_translate_maps_offending_record_correctly(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        off = records[5]  # The 1665/333 incident
        ctx, kind, amount = translate(off)

        assert ctx.my_stack == 333.0
        assert ctx.to_call == 666.0
        assert ctx.pot == 1358.0
        assert kind == ActionKind.RAISE
        assert amount == 1665

    def test_translate_handles_bet_action_string(self):
        rec = {
            "table_id": "t1", "hand_id": "h1_bet", "street": "flop",
            "allowed_actions": ["fold", "call", "bet", "all_in"],
            "my_stack": 1000, "pot": 50, "to_call": 0,
            "bb": 2.0, "position": "BTN", "num_players": 3,
            "hole_cards": ["Ah", "Kh"], "board": ["2d", "7h", "Qs"],
            "competition_id": "c1", "action_taken": "bet", "amount": 25,
        }
        ctx, kind, amount = translate(rec)
        assert kind == ActionKind.RAISE
        assert amount == 25
        assert ActionKind.RAISE in ctx.legal_actions

    def test_translate_raises_key_error_for_unknown_action(self):
        rec = {
            "table_id": "t1", "hand_id": "h1", "street": "preflop",
            "allowed_actions": ["fold"], "my_stack": 100, "pot": 10,
            "to_call": 5, "bb": 2.0, "position": "UTG", "num_players": 2,
            "hole_cards": ["Ah", "Kh"], "board": [],
            "competition_id": "c1", "action_taken": "muck",
        }
        with pytest.raises(KeyError):
            translate(rec)


class TestTable81874Conformance:
    """Replay real JSONL records through adapter + harness — the CI gate proof."""

    def test_1665_raise_against_333_stack_rejected_in_pure_validator(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        off = records[5]
        ctx, kind, amount = translate(off)

        assert kind == ActionKind.RAISE
        assert amount == 1665
        assert ctx.my_stack == 333.0

        result = validate_action(ctx, kind, amount)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK

    def test_1665_raise_against_333_stack_rejected_in_arena_sm(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        off = records[5]
        ctx, kind, amount = translate(off)

        sm = ArenaStateMachine(seed=42)
        sm.observe(ctx)
        result = sm.submit(ctx, kind, amount)
        assert isinstance(result, Rejection)
        assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK

    def test_full_sequence_replay_stops_at_offending_record(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        sm = ArenaStateMachine(seed=42)
        results = []

        for i, rec in enumerate(records):
            ctx, kind, amount = translate(rec)
            sm.observe(ctx)
            result = sm.submit(ctx, kind, amount)
            results.append((i, type(result).__name__))

            if isinstance(result, Rejection):
                assert i == 5, f"Rejection at record {i}, expected record 5"
                assert result.reason == RejectionReason.AMOUNT_EXCEEDS_STACK
                break

        assert any("Rejection" in r[1] for r in results)
        assert len(sm.ledger()) == 5  # first 5 records passed

    def test_first_five_records_all_pass_validation(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        for i in range(5):
            ctx, kind, amount = translate(records[i])
            result = validate_action(ctx, kind, amount)
            assert isinstance(result, ActionIntent), (
                f"Record {i} ({records[i]['hand_id']}): expected pass, got {type(result).__name__}"
            )

    def test_post_incident_fold_record_passes_validation(self):
        records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
        ctx, kind, amount = translate(records[6])
        assert kind == ActionKind.FOLD
        result = validate_action(ctx, kind, amount)
        assert isinstance(result, ActionIntent)
