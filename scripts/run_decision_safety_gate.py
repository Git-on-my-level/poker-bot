#!/usr/bin/env python3
"""Canonical decision-safety CI gate.

Runs golden replays, 10k seeded property suite, and deterministic fault suite.
Emits a JSON report with seeds, counts, and artifact paths.

Usage:
    python3 scripts/run_decision_safety_gate.py          # full gate
    python3 scripts/run_decision_safety_gate.py --json   # JSON to stdout
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

HAND_LOG_DIR = os.path.join(ROOT_DIR, "hand_logs")
ARTIFACT_DIR = os.path.join(ROOT_DIR, "data", "safety_gate")

from src.safety_harness.decision_context import ActionKind, DecisionContext
REPORT_PATH = os.path.join(ARTIFACT_DIR, "gate_report.json")
SEED_PROPERTY = 0x7AB1C99
PROPERTY_COUNT = 10000
TABLE_81874_ID = "cmriqiwumtl6ust8nkydbgndc"

# ── Report schema ───────────────────────────────────────────────────

def _new_report() -> dict[str, Any]:
    return {
        "gate": "decision-safety",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": True,
        "seeds": {
            "property_suite": SEED_PROPERTY,
            "fault_suite": SEED_PROPERTY,
            "golden_replay": None,
        },
        "golden_replay": {},
        "property_suite": {},
        "fault_suite": {},
        "artifacts": {},
        "durations_ms": {},
    }


# ── Golden replay ───────────────────────────────────────────────────

def _run_golden_replay(report: dict[str, Any]):
    t0 = time.time()
    from src.safety_harness.replay_loader import load_records_by_table
    from src.safety_harness.legacy_adapter import translate
    from src.safety_harness.arena_state_machine import ArenaStateMachine
    from src.safety_harness.decision_context import Rejection, RejectionReason

    records = load_records_by_table(HAND_LOG_DIR, TABLE_81874_ID)
    sm = ArenaStateMachine(seed=42)
    passed = 0
    rejected = False
    rejection_info = None

    for i, rec in enumerate(records):
        ctx, kind, amount = translate(rec)
        sm.observe(ctx)
        result = sm.submit(ctx, kind, amount)

        if isinstance(result, Rejection):
            rejection_info = {
                "record_index": i,
                "hand_id": rec.get("hand_id", ""),
                "action": rec.get("action_taken", ""),
                "amount": amount,
                "stack": ctx.my_stack,
                "reason": result.reason.name,
                "detail": result.detail,
            }
            rejected = True
            break
        passed += 1

    golden = {
        "table_id": TABLE_81874_ID,
        "total_records": len(records),
        "passed_before_rejection": passed,
        "incident_1665_333_rejected": rejected and (rejection_info is not None),
        "rejection": rejection_info,
    }

    report["golden_replay"] = golden
    report["durations_ms"]["golden_replay"] = round((time.time() - t0) * 1000)

    if not golden["incident_1665_333_rejected"]:
        report["passed"] = False


# ── Property suite (10k seeded) ─────────────────────────────────────

def _run_property_suite(report: dict[str, Any]):
    t0 = time.time()
    import random as _random
    from src.safety_harness.decision_context import (
        ActionIntent, ActionKind, DecisionContext,
        Rejection, RejectionReason,
    )
    from src.safety_harness.validator import validate_action
    from src.safety_harness.arena_state_machine import ArenaStateMachine

    rng = _random.Random(SEED_PROPERTY)
    failures: list[str] = []
    case_count = PROPERTY_COUNT

    for i in range(case_count):
        sub = _random.Random(rng.getrandbits(258))
        ctx = _random_context(sub)

        # Property 1: all validations return ActionIntent or Rejection
        for kind in ActionKind:
            amount = round(sub.uniform(0, ctx.my_stack * 2), 2)
            result = validate_action(ctx, kind, amount)
            if not isinstance(result, (ActionIntent, Rejection)):
                failures.append(f"P1 case {i}: bad type {type(result)}")

        # Property 2: accepted CALL/RAISE/ALL_IN never exceed stack
        for kind in (ActionKind.CALL, ActionKind.RAISE, ActionKind.ALL_IN):
            amount = round(sub.uniform(ctx.my_stack, ctx.my_stack * 3), 2)
            result = validate_action(ctx, kind, amount)
            if isinstance(result, ActionIntent):
                if kind == ActionKind.CALL:
                    assert result.amount == ctx.to_call
                if result.amount > ctx.my_stack:
                    failures.append(f"P2 case {i}: {kind.name} amount {result.amount} > stack {ctx.my_stack}")

        # Property 3: check only succeeds when to_call == 0
        ctx_check = _ctx_with_legal(ctx, frozenset([ActionKind.CHECK, ActionKind.FOLD, ActionKind.RAISE]))
        result = validate_action(ctx_check, ActionKind.CHECK, amount=0.0)
        if isinstance(result, ActionIntent) and ctx_check.to_call > 0:
            failures.append(f"P3 case {i}: CHECK accepted but to_call={ctx_check.to_call}")

        # Property 5: no state mutation from validate_action
        orig_hash = hash(ctx)
        for _ in range(sub.randint(1, 5)):
            validate_action(ctx, sub.choice(list(ActionKind)),
                           round(sub.uniform(0, ctx.my_stack * 2), 2))
        if hash(ctx) != orig_hash:
            failures.append(f"P5 case {i}: context mutated")

        # Property 6: one identity → one command
        sm = ArenaStateMachine(seed=42)
        ctx_id = _ctx_with_legal(ctx, frozenset({ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE, ActionKind.CHECK}))
        sm.observe(ctx_id)
        r1 = sm.submit(ctx_id, ActionKind.FOLD, amount=0.0)
        if isinstance(r1, ActionIntent):
            r2 = sm.submit(ctx_id, ActionKind.FOLD, amount=0.0)
            if not isinstance(r2, Rejection):
                failures.append(f"P6 case {i}: second submit allowed")

        if len(failures) > 50:
            break

    prop = {
        "cases": case_count,
        "failures": len(failures),
        "failure_details": failures[:20],
    }
    report["property_suite"] = prop
    report["durations_ms"]["property_suite"] = round((time.time() - t0) * 1000)

    if failures:
        report["passed"] = False
        artifact = os.path.join(ARTIFACT_DIR, "property_failures.txt")
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        with open(artifact, "w") as f:
            for fail in failures:
                f.write(fail + "\n")
        report["artifacts"]["property_failures"] = artifact


# ── Fault suite (deterministic gateway) ─────────────────────────────

def _run_fault_suite(report: dict[str, Any]):
    t0 = time.time()
    from src.safety_harness.decision_context import (
        ActionIntent, ActionKind, DecisionContext,
        Rejection, RejectionReason,
    )
    from src.safety_harness.validator import validate_action
    from src.safety_harness.arena_state_machine import ArenaStateMachine

    failures: list[str] = []
    test_count = 0

    # --- legal fold ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.FOLD}))
    r = validate_action(ctx, ActionKind.FOLD, amount=0)
    if not isinstance(r, ActionIntent):
        failures.append("F1: legal fold rejected")

    # --- illegal action ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.FOLD, ActionKind.CALL}))
    r = validate_action(ctx, ActionKind.RAISE, amount=20)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.ILLEGAL_ACTION:
        failures.append("F2: illegal raise not rejected")

    # --- check requires to_call=0 ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.CHECK}))
    r = validate_action(ctx, ActionKind.CHECK, amount=0)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.ILLEGAL_ACTION:
        failures.append("F3: check with to_call>0 not rejected")

    # --- call exactness ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=25, legal=frozenset({ActionKind.CALL}))
    r = validate_action(ctx, ActionKind.CALL, amount=25)
    if not isinstance(r, ActionIntent):
        failures.append("F4: exact call rejected")

    # --- call amount mismatch ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=25, legal=frozenset({ActionKind.CALL}))
    r = validate_action(ctx, ActionKind.CALL, amount=20)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.AMOUNT_OUT_OF_RANGE:
        failures.append("F5: mismatched call not rejected")

    # --- amount exceeds stack ──
    test_count += 1
    ctx = _make_context(my_stack=50, to_call=10, legal=frozenset({ActionKind.RAISE}))
    r = validate_action(ctx, ActionKind.RAISE, amount=100)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.AMOUNT_EXCEEDS_STACK:
        failures.append("F6: amount exceeds stack not rejected")

    # --- raise below min ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.RAISE}),
                        min_amount=20, max_amount=100)
    r = validate_action(ctx, ActionKind.RAISE, amount=15)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.AMOUNT_OUT_OF_RANGE:
        failures.append("F7: raise below min not rejected")

    # --- raise above max ──
    test_count += 1
    ctx = _make_context(my_stack=200, to_call=10, legal=frozenset({ActionKind.RAISE}),
                        min_amount=20, max_amount=100)
    r = validate_action(ctx, ActionKind.RAISE, amount=150)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.AMOUNT_OUT_OF_RANGE:
        failures.append("F8: raise above max not rejected")

    # --- all-in at max stack accepted ──
    test_count += 1
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.ALL_IN}))
    r = validate_action(ctx, ActionKind.ALL_IN)
    if not isinstance(r, ActionIntent) or r.amount != 100:
        failures.append("F9: all-in not accepted")

    # --- all-in exceeds stack ──
    test_count += 1
    ctx = _make_context(my_stack=50, to_call=10, legal=frozenset({ActionKind.ALL_IN}))
    r = validate_action(ctx, ActionKind.ALL_IN, amount=100)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.AMOUNT_EXCEEDS_STACK:
        failures.append("F10: all-in exceeds stack not rejected")

    # --- SM: observe then submit ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.FOLD}))
    assert sm.observe(ctx) is True
    r = sm.submit(ctx, ActionKind.FOLD, amount=0)
    if not isinstance(r, ActionIntent):
        failures.append("SM1: observe+submit fold rejected")

    # --- SM: submit without observe ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.FOLD}))
    r = sm.submit(ctx, ActionKind.FOLD, amount=0)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.DUPLICATE_COMMAND:
        failures.append("SM2: submit without observe not rejected")

    # --- SM: duplicate dispatch ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(my_stack=100, to_call=10, legal=frozenset({ActionKind.FOLD, ActionKind.CALL}))
    sm.observe(ctx)
    sm.submit(ctx, ActionKind.FOLD, amount=0)
    r = sm.submit(ctx, ActionKind.CALL, amount=10)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.DUPLICATE_COMMAND:
        failures.append("SM3: duplicate dispatch not rejected")

    # --- SM: duplicate delivery ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(hand_id="h-dup", my_stack=100, to_call=10,
                        legal=frozenset({ActionKind.FOLD}))
    sm.observe(ctx)
    r = sm.observe(ctx)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.DUPLICATE_DELIVERY:
        failures.append("SM4: duplicate delivery not rejected")

    # --- SM: stale version ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx1 = _make_context(hand_id="h-stale", observation_version="v2", my_stack=100,
                         to_call=10, legal=frozenset({ActionKind.FOLD}))
    sm.observe(ctx1)
    sm.submit(ctx1, ActionKind.FOLD, amount=0)
    ctx2 = _make_context(hand_id="h-stale", observation_version="v1", my_stack=100,
                         to_call=10, legal=frozenset({ActionKind.FOLD}))
    r = sm.observe(ctx2)
    if not isinstance(r, Rejection) or r.reason != RejectionReason.STALE_OBSERVATION:
        failures.append("SM5: stale version not rejected")

    # --- SM: restart from ledger ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(hand_id="h-restart", my_stack=100, to_call=10,
                        legal=frozenset({ActionKind.FOLD}))
    sm.observe(ctx)
    sm.submit(ctx, ActionKind.FOLD, amount=0)
    sm2 = ArenaStateMachine.restart_from_ledger(sm.ledger(), seed=42)
    if len(sm2.ledger()) != 1:
        failures.append("SM6: restart ledger mismatch")
    r = sm2.observe(ctx)
    if not isinstance(r, Rejection):
        failures.append("SM7: restart allowed duplicate observe")

    # --- SM: ambiguous transport ──
    test_count += 1
    sm = ArenaStateMachine(seed=42)
    ctx = _make_context(hand_id="h-ambig", my_stack=100, to_call=10,
                        legal=frozenset({ActionKind.CALL}))
    sm.observe(ctx)
    r = sm.submit(ctx, ActionKind.CALL, amount=10, ambiguous=True)
    if not isinstance(r, ActionIntent) or sm.ledger()[0]["status"] != "pending":
        failures.append("SM8: ambiguous submit status not pending")

    fault = {
        "tests_run": test_count,
        "failures": len(failures),
        "failure_details": failures,
    }
    report["fault_suite"] = fault
    report["durations_ms"]["fault_suite"] = round((time.time() - t0) * 1000)

    if failures:
        report["passed"] = False
        artifact = os.path.join(ARTIFACT_DIR, "fault_failures.txt")
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        with open(artifact, "w") as f:
            for fail in failures:
                f.write(fail + "\n")
        report["artifacts"]["fault_failures"] = artifact


# ── Helpers ─────────────────────────────────────────────────────────

_STREETS = ["preflop", "flop", "turn", "river"]
_POSITIONS = ["UTG", "MP", "HJ", "CO", "BTN", "SB", "BB"]
_RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
_SUITS = ["h", "d", "c", "s"]

def _random_context(rng: random.Random) -> DecisionContext:
    from src.safety_harness.decision_context import DecisionContext, ActionKind

    all_cards = [r + s for r in _RANKS for s in _SUITS]
    hole = rng.sample(all_cards, 2)
    board_len = rng.randint(0, 5)
    board = rng.sample([c for c in all_cards if c not in hole], board_len)
    my_stack = round(rng.uniform(1, 20000), 2)
    to_call = round(rng.uniform(0, my_stack * 2), 2)
    pot = round(rng.uniform(1, 10000), 2)
    bb = round(rng.choice([1.0, 2.0, 2.5, 5.0, 10.0, 50.0, 100.0]), 2)
    kinds = list(ActionKind)
    legal = frozenset(rng.sample(kinds, rng.randint(1, len(kinds))))
    mn = round(rng.uniform(0, max(my_stack, to_call) * 2), 2)
    mx = round(rng.uniform(mn, my_stack * 2), 2)

    return DecisionContext(
        table_id=f"t-{rng.randint(0, 9999)}",
        hand_id=f"h-{rng.randint(0, 99999)}",
        observation_version=f"v{rng.randint(0, 999)}",
        street=rng.choice(_STREETS),
        legal_actions=legal,
        min_amount=mn,
        max_amount=mx,
        my_stack=my_stack,
        pot=pot,
        to_call=to_call,
        bb=bb,
        position=rng.choice(_POSITIONS),
        num_players=rng.randint(2, 9),
        hole_cards=tuple(hole),
        board=tuple(board),
        competition_id=f"comp-{rng.randint(0, 999)}",
    )


def _ctx_with_legal(ctx: DecisionContext, actions: frozenset[ActionKind]) -> DecisionContext:
    from src.safety_harness.decision_context import DecisionContext
    return DecisionContext(
        table_id=ctx.table_id, hand_id=ctx.hand_id,
        observation_version=ctx.observation_version, street=ctx.street,
        legal_actions=actions, min_amount=ctx.min_amount,
        max_amount=ctx.max_amount, my_stack=ctx.my_stack,
        pot=ctx.pot, to_call=ctx.to_call, bb=ctx.bb,
        position=ctx.position, num_players=ctx.num_players,
        hole_cards=ctx.hole_cards, board=ctx.board,
        competition_id=ctx.competition_id,
    )


def _make_context(**kw) -> DecisionContext:
    from src.safety_harness.decision_context import DecisionContext, ActionKind
    return DecisionContext(
        table_id=kw.get("table_id", "t-1"),
        hand_id=kw.get("hand_id", "h-1"),
        observation_version=kw.get("observation_version", "v1"),
        street=kw.get("street", "preflop"),
        legal_actions=kw.get("legal", frozenset({ActionKind.FOLD, ActionKind.CALL})),
        min_amount=kw.get("min_amount", 2.0),
        max_amount=kw.get("max_amount", 100.0),
        my_stack=kw.get("my_stack", 100),
        pot=kw.get("pot", 50.0),
        to_call=kw.get("to_call", 10.0),
        bb=kw.get("bb", 2.0),
        position=kw.get("position", "BTN"),
        num_players=kw.get("num_players", 6),
        hole_cards=kw.get("hole_cards", ("Ah", "Kh")),
        board=kw.get("board", ()),
        competition_id=kw.get("competition_id", "comp-1"),
    )


# ── Main ────────────────────────────────────────────────────────────

def main() -> int:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    report = _new_report()

    _run_golden_replay(report)
    _run_property_suite(report)
    _run_fault_suite(report)

    # Compute content hash for report integrity
    report["artifacts"]["report"] = REPORT_PATH
    content = json.dumps(report, sort_keys=True, indent=2)
    report["content_sha256"] = hashlib.sha256(content.encode()).hexdigest()
    content = json.dumps(report, sort_keys=True, indent=2)

    with open(REPORT_PATH, "w") as f:
        f.write(content)
        f.write("\n")

    if "--json" in sys.argv:
        print(content)
    else:
        status = "PASSED" if report["passed"] else "FAILED"
        print(f"Decision Safety Gate: {status}")
        print(f"  Golden replay:  {report['golden_replay']['incident_1665_333_rejected']} (1665/333 rejected)")
        print(f"  Property suite: {report['property_suite']['failures']}/{report['property_suite']['cases']} failures")
        print(f"  Fault suite:    {report['fault_suite']['failures']}/{report['fault_suite']['tests_run']} failures")
        print(f"  Report:         {REPORT_PATH}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
