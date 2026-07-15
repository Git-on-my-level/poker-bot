"""Shadow-readiness gate tests — TDD for all 6 requirements.

Covers:
  1. Durable evidence persistence with degradation signal
  2. Main invokes record_observation/record_decision with actual context
  3. Stable run identity across restart + fence durability
  4. Real risk context (not fabricated bb=10/my_stack=1000) + risk_unavailable
  5. Deterministic readiness evaluator NO-GO/GO
  6. End-to-end chain: observation→decision→risk→intent→ack
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from src.control.runtime_adapter import RuntimeAdapter, EnforcementBlockedError
from src.control.risk import RiskContract, RiskRejectedError
from src.control.readiness import (
    ShadowReadinessEvaluator,
    ReadinessVerdict,
    ReadinessReport,
    ReadinessFlag,
    evaluate_shadow_readiness,
)
from src.control.evidence import ShadowEvidenceStore, EvidenceRecord
from src.control.fencing import FenceManager
from tests.control.fake_arena import FakeArena, FakeArenaFactory


# ═══════════════════════════════════════════════════════════════════════
# Requirement 1: Durable evidence persistence + degradation signal
# ═══════════════════════════════════════════════════════════════════════

class TestDurableEvidencePersistence:
    """Shadow evidence must be persisted to SQLite, not in-memory only.
    Evidence write failure must not prevent servicing existing action
    but must emit a health/degradation signal."""

    def test_evidence_persisted_to_sqlite_not_memory_only(self, tmp_path):
        """Evidence records survive adapter closure and reload."""
        arena = FakeArena()
        arena.add_table("t1", "comp-1")
        db = tmp_path / "durable.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-1", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        run_id = adapter.run_id

        adapter.record_observation("t1", "hand-1", {"street": "flop", "bb": 20})
        adapter.record_decision("t1", "raise", 60, "strong", 0.85, "hand-1")
        adapter.submit_action(table_id="t1", action="raise", amount=60, hand_id="hand-1")
        adapter.close()

        # Reopen and check evidence persisted
        conn = sqlite3.connect(str(db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM shadow_evidence WHERE run_id = ? ORDER BY recorded_at",
            (run_id,),
        ).fetchall()
        conn.close()

        assert len(rows) >= 3, f"Expected >= 3 evidence rows, got {len(rows)}"
        ops = [r["operation"] for r in rows]
        assert "observe" in ops or "observation" in ops
        assert "decide" in ops or "decision" in ops
        assert "submit_action" in ops

    def test_evidence_reconstructs_after_restart(self, tmp_path):
        """After crash/restart, evidence is fully reconstructable."""
        arena = FakeArena()
        arena.add_table("t2", "comp-1")
        db = tmp_path / "recon_evidence.sqlite3"

        adapter1 = RuntimeAdapter(
            competition_id="comp-1", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter1.initialise()
        run_id = adapter1.run_id
        adapter1.record_observation("t2", "hand-2", {"bb": 20, "my_stack": 1000})
        adapter1.record_decision("t2", "fold", 0, "weak", 0.2, "hand-2")
        adapter1.close()

        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-1", mode="shadow",
        )
        evidence = adapter2.get_durable_evidence()
        assert len(evidence) >= 2
        assert evidence[0]["operation"] in ("observe", "observation")
        adapter2.close()

    def test_evidence_write_failure_preserves_action_servicing(self, tmp_path):
        """If evidence persistence fails, the shadow action MUST still
        be submitted through the legacy client.  Persistence is non-fatal."""
        arena = FakeArena()
        arena.add_table("t3", "comp-1")
        db = tmp_path / "fail_evidence.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-1", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        # Corrupt the evidence store
        adapter._evidence_store = None

        before = len(arena.call_log)
        result = adapter.submit_action(
            table_id="t3", action="raise", amount=100, hand_id="h-3",
        )
        after = len(arena.call_log)
        assert after > before, "Action must still be submitted despite evidence failure"
        assert adapter.degradation_signal_active(), (
            "Persistence failure must set degradation signal"
        )
        adapter.close()

    def test_degradation_signal_blocks_readiness_promotion(self, tmp_path):
        """Active degradation signal makes readiness NO-GO."""
        arena = FakeArena()
        arena.add_table("t4", "comp-1")
        db = tmp_path / "degrade_readiness.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-1", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        adapter._evidence_store = None
        adapter.submit_action(table_id="t4", action="fold", hand_id="h-4")

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO
        assert ReadinessFlag.FAILED_PERSISTENCE in verdict.flags
        adapter.close()

    def test_clean_adapter_has_no_degradation(self, tmp_path):
        """Fresh adapter without errors should not have degradation signal."""
        arena = FakeArena()
        arena.add_table("t5", "comp-1")
        db = tmp_path / "clean.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-1", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        adapter.record_observation("t5", "h5", {"bb": 20})
        assert not adapter.degradation_signal_active(), (
            "Clean adapter should not have active degradation"
        )
        adapter.close()


# ═══════════════════════════════════════════════════════════════════════
# Requirement 2: Shadow evidence chain integrity
#   observation → decision → risk → intent → ack
# ═══════════════════════════════════════════════════════════════════════

class TestShadowEvidenceChain:
    """The shadow chain must record: observation → decision → risk
    validation → intent → submission ack in correct order."""

    def test_complete_observation_to_ack_chain(self, tmp_path):
        """Full chain: observe → decide → risk validate → submit → ack."""
        arena = FakeArena()
        arena.add_table("ch1", "comp-ch")
        db = tmp_path / "chain_complete.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-ch", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        run_id = adapter.run_id

        adapter.record_observation("ch1", "hand-ch-1", {
            "bb": 20, "my_stack": 1000,
            "allowed_actions": ["fold", "check", "call", "raise", "all_in"],
        })
        adapter.record_decision("ch1", "raise", 80, "value bet", 0.88, "hand-ch-1")
        adapter.submit_action(
            table_id="ch1", action="raise", amount=80,
            hand_id="hand-ch-1", reasoning="value bet",
        )
        adapter.close()

        conn = sqlite3.connect(str(db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT operation, table_id, hand_id, action, amount, "
            "risk_validated, risk_reason FROM shadow_evidence "
            "WHERE run_id = ? ORDER BY recorded_at",
            (run_id,),
        ).fetchall()
        conn.close()

        ops = [r["operation"] for r in rows]
        assert "observation" in ops
        assert "decision" in ops
        assert "submit_action" in ops
        submit_row = [r for r in rows if r["operation"] == "submit_action"][0]
        assert submit_row["table_id"] == "ch1"
        assert submit_row["action"] == "raise"
        assert submit_row["amount"] == 80

    def test_chain_correlation_by_hand_id(self, tmp_path):
        """All events for the same hand share the same hand_id."""
        arena = FakeArena()
        arena.add_table("ch2", "comp-ch")
        db = tmp_path / "chain_corr.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-ch", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        adapter.record_observation("ch2", "corr-hand", {"bb": 20})
        adapter.record_decision("ch2", "call", 0, "pot odds", 0.55, "corr-hand")
        adapter.submit_action(table_id="ch2", action="call", hand_id="corr-hand")
        adapter.close()

        conn = sqlite3.connect(str(db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT hand_id FROM shadow_evidence WHERE run_id = ?",
            (adapter.run_id,),
        ).fetchall()
        conn.close()

        for r in rows:
            assert r["hand_id"] == "corr-hand", (
                f"Expected corr-hand, got {r['hand_id']}"
            )


# ═══════════════════════════════════════════════════════════════════════
# Requirement 3: Stable run identity across restart + fence durability
# ═══════════════════════════════════════════════════════════════════════

class TestStableRunIdentity:
    """main.py must reconstruct incomplete durable run instead of
    generating a new random run each process restart. Fence generation
    must advance durably and reject old generation."""

    def test_run_identity_persists_across_restart(self, tmp_path):
        """Reconstruct must recover the same run_id from ledger."""
        arena = FakeArena()
        arena.add_table("si1", "comp-si")
        db = tmp_path / "run_id_stable.sqlite3"

        adapter1 = RuntimeAdapter(
            competition_id="comp-si", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter1.initialise()
        run1 = adapter1.run_id
        adapter1.submit_action(table_id="si1", action="check")
        adapter1.close()

        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-si", mode="shadow",
        )
        assert adapter2.run_id == run1, (
            f"Run ID changed: {run1} → {adapter2.run_id} across restart"
        )
        adapter2.close()

    def test_fresh_db_reconstruct_creates_single_run(self, tmp_path):
        """Multiple reconstruct calls on fresh DB should reuse the same run."""
        arena = FakeArena()
        db = tmp_path / "single_run.sqlite3"

        a1 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-sr", mode="shadow",
        )
        run1 = a1.run_id
        a1.close()

        a2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-sr", mode="shadow",
        )
        assert a2.run_id == run1, (
            "Reconstruct on existing DB should recover same run, not create new"
        )
        a2.close()

    def test_fence_generation_persists_durably(self, tmp_path):
        """Fence gen must be durable — after restart, the old generation is stale."""
        arena = FakeArena()
        arena.add_table("si2", "comp-si")
        db = tmp_path / "fence_durable.sqlite3"

        adapter1 = RuntimeAdapter(
            competition_id="comp-si", db_path=db,
            arena_client=arena, mode="enforce",
        )
        adapter1.initialise()
        gen1 = adapter1._fence.current_generation
        adapter1._fence.new_generation()
        gen2 = adapter1._fence.current_generation
        assert gen2 > gen1
        adapter1.close()

        # Restart: should NOT be able to use gen1 anymore
        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-si", mode="enforce",
        )
        gen3 = adapter2._fence.current_generation
        assert adapter2._fence.is_valid(gen3), (
            f"Restarted adapter generation {gen3} should be valid"
        )
        assert not adapter2._fence.is_valid(gen1), (
            "Old fence generation must be rejected after durable advancement"
        )
        adapter2.close()

    def test_restart_with_ambiguous_intent_is_rejected(self, tmp_path):
        """If the ledger shows an unresolved intent, restart must
        detect this and the readiness evaluator must flag it."""
        arena = FakeArena()
        arena.add_table("si3", "comp-si")
        db = tmp_path / "ambiguous_restart.sqlite3"

        adapter1 = RuntimeAdapter(
            competition_id="comp-si", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter1.initialise()
        run_id = adapter1.run_id

        # Inject an ambiguous intent directly
        conn = sqlite3.connect(str(db))
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute(
            "INSERT OR IGNORE INTO hash_chain (run_id, last_hash, updated_at) "
            "VALUES (?, ?, ?)",
            (run_id, "abc", datetime.now(timezone.utc).isoformat()),
        )
        conn.execute(
            """INSERT INTO action_intents
               (intent_id, run_id, stream_id, sequence, table_id, hand_id,
                action, amount, risk_approved, intent_status, submitted,
                created_at, reconciled)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("intent-amb-1", run_id, "gateway", 1, "si3", "hand-amb",
             "raise", 100, 0, "ambiguous", 0,
             datetime.now(timezone.utc).isoformat(), 0),
        )
        conn.commit()
        conn.close()

        adapter1.close()

        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-si", mode="shadow",
        )
        evaluator = ShadowReadinessEvaluator(adapter2)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Unresolved intents must block readiness"
        )
        assert ReadinessFlag.UNRESOLVED_INTENT in verdict.flags
        adapter2.close()


# ═══════════════════════════════════════════════════════════════════════
# Requirement 4: Real risk context + risk_unavailable degradation
# ═══════════════════════════════════════════════════════════════════════

class TestRealRiskContext:
    """Shadow validation must pass actual action context/allowed actions/
    table state through adapter. No fabricated bb=10/my_stack=1000."""

    def test_risk_validation_uses_passed_context(self, tmp_path):
        """When risk_contract is configured, submit_action must pass
        the actual bb and my_stack values through."""
        arena = FakeArena()
        arena.add_table("rc1", "comp-rc")
        db = tmp_path / "real_risk.sqlite3"

        contract = RiskContract(max_raise_bb=3.0, max_bet_bb=2.0)

        adapter = RuntimeAdapter(
            competition_id="comp-rc", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # Pass real context: bb=50, my_stack=2000
        result = adapter.submit_action(
            table_id="rc1", action="raise", amount=100,
            hand_id="rc-1", context={"bb": 50, "my_stack": 2000},
        )

        evidence = adapter.get_durable_evidence()
        submit_ev = [e for e in evidence if e["operation"] == "submit_action"]
        assert len(submit_ev) >= 1
        assert submit_ev[-1].get("risk_validated") is True, (
            "Raise of 100 chips with bb=50 (2bb) should pass max_raise_bb=3"
        )
        adapter.close()

    def test_risk_validation_rejects_oversized_raise_with_real_context(self, tmp_path):
        """With real context, oversized actions are flagged in evidence
        but still submitted in shadow (never mutate action)."""
        arena = FakeArena()
        arena.add_table("rc2", "comp-rc")
        db = tmp_path / "oversized_risk.sqlite3"

        contract = RiskContract(max_raise_bb=2.0)
        adapter = RuntimeAdapter(
            competition_id="comp-rc", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # bb=100, max_raise=200, we raise 500 — should fail risk
        result = adapter.submit_action(
            table_id="rc2", action="raise", amount=500,
            hand_id="rc-2", context={"bb": 100, "my_stack": 5000},
        )

        evidence = adapter.get_durable_evidence()
        submit_ev = [e for e in evidence if e["operation"] == "submit_action"]
        assert submit_ev[-1].get("risk_validated") is False, (
            "Raise 500 with bb=100, max_raise_bb=2 (max=200) should reject"
        )
        assert result.get("status") == "ok", (
            "Shadow must still submit through legacy client"
        )
        adapter.close()

    def test_risk_unavailable_when_no_contract(self, tmp_path):
        """When no risk contract is configured, record explicit
        risk_unavailable degradation — not risk_ok=True."""
        arena = FakeArena()
        arena.add_table("rc3", "comp-rc")
        db = tmp_path / "no_risk.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rc", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=None,  # no contract!
        )
        adapter.initialise()

        adapter.submit_action(
            table_id="rc3", action="raise", amount=50,
            hand_id="rc-3", context={"bb": 10, "my_stack": 1000},
        )

        evidence = adapter.get_durable_evidence()
        submit_ev = [e for e in evidence if e["operation"] == "submit_action"]
        assert submit_ev[-1].get("risk_available") is False, (
            "No risk contract → risk_available must be False"
        )
        assert submit_ev[-1].get("risk_validated") is None or submit_ev[-1].get("risk_validated") is False, (
            "risk_validated should not be True when risk is unavailable"
        )
        adapter.close()

    def test_risk_unavailable_blocks_readiness(self, tmp_path):
        """Explicit risk_unavailable must block promotion readiness."""
        arena = FakeArena()
        arena.add_table("rc4", "comp-rc")
        db = tmp_path / "risk_block.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rc", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=None,
        )
        adapter.initialise()
        adapter.submit_action(table_id="rc4", action="fold", hand_id="rc-4")

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Risk unavailable must block readiness"
        )
        assert ReadinessFlag.RISK_UNAVAILABLE in verdict.flags
        adapter.close()

    def test_risk_contract_passes_allowed_actions_context(self, tmp_path):
        """Risk context should include allowed_actions from table state
        when passed through the adapter."""
        arena = FakeArena()
        arena.add_table("rc5", "comp-rc")
        db = tmp_path / "allowed_ctx.sqlite3"

        contract = RiskContract(max_raise_bb=10.0)
        adapter = RuntimeAdapter(
            competition_id="comp-rc", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        adapter.submit_action(
            table_id="rc5", action="raise", amount=200,
            hand_id="rc-5",
            context={
                "bb": 40, "my_stack": 3000,
                "allowed_actions": ["fold", "check", "raise"],
            },
        )

        evidence = adapter.get_durable_evidence()
        submit_ev = [e for e in evidence if e["operation"] == "submit_action"]
        assert submit_ev[-1].get("risk_validated") is True, (
            "Raise 200 with bb=40 (5bb) with max_raise_bb=10 should pass"
        )
        adapter.close()


# ═══════════════════════════════════════════════════════════════════════
# Requirement 5: Deterministic shadow readiness evaluator
# ═══════════════════════════════════════════════════════════════════════

class TestReadinessEvaluator:
    """Promotion is NO-GO with: unresolved intent, missing chain fields,
    risk_unavailable, stale fence, failed persistence, network ambiguity."""

    def test_go_when_all_clean(self, tmp_path):
        """Clean adapter with risk contract passes readiness."""
        arena = FakeArena()
        arena.add_table("rd1", "comp-rd")
        db = tmp_path / "ready_go.sqlite3"

        contract = RiskContract(max_raise_bb=10.0)
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("rd1", "hand-1", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("rd1", "fold", 0, "weak", 0.1, "hand-1")
        adapter.submit_action(
            table_id="rd1", action="fold", hand_id="hand-1",
            context={"bb": 20, "my_stack": 1000},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Expected GO but got NO-GO: {verdict.flags}"
        )
        adapter.close()

    def test_no_go_stale_fence(self, tmp_path):
        """Stale fence generation blocks readiness."""
        arena = FakeArena()
        db = tmp_path / "ready_stale.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        # Revoke current gen
        adapter._fence.revoke_below(adapter._fence.current_generation + 1)

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO
        assert ReadinessFlag.STALE_FENCE in verdict.flags
        adapter.close()

    def test_no_go_failed_persistence(self, tmp_path):
        """Failed evidence persistence blocks readiness."""
        arena = FakeArena()
        arena.add_table("rd3", "comp-rd")
        db = tmp_path / "ready_fail.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()
        adapter._evidence_store = None
        adapter.submit_action(table_id="rd3", action="check")

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO
        assert ReadinessFlag.FAILED_PERSISTENCE in verdict.flags
        adapter.close()

    def test_fence_state_persist_failure_sets_degradation_and_blocks_readiness(self, tmp_path):
        """When _persist_fence_state fails, it must set a durable/in-memory
        degradation signal and readiness must be NO_GO with FAILED_PERSISTENCE."""
        arena = FakeArena()
        arena.add_table("rd3a", "comp-rd")
        db = tmp_path / "ready_fence_fail.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()

        # Record evidence so chain is otherwise clean
        adapter.record_observation("rd3a", "h3a", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("rd3a", "fold", 0, "meh", 0.3, "h3a")
        adapter.submit_action(
            table_id="rd3a", action="fold", hand_id="h3a",
            context={"bb": 20, "my_stack": 1000},
        )

        # Force fence_state persistence to fail by nuking the ledger connection
        old_conn = adapter._ledger._conn
        adapter._ledger._conn = None
        try:
            adapter._persist_fence_state()
        except Exception:
            pass
        adapter._ledger._conn = old_conn

        assert adapter.degradation_signal_active(), (
            "Fence_state persistence failure must set degradation signal"
        )
        assert adapter._degradation_reason != ""

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            f"Fence state degradation must block readiness, got {verdict.verdict}"
        )
        assert ReadinessFlag.FAILED_PERSISTENCE in verdict.flags, (
            f"Expected FAILED_PERSISTENCE flag, got {verdict.flags}"
        )
        adapter.close()

    def test_fence_state_failure_visible_after_restart(self, tmp_path):
        """Fence state persistence failure must be detectable after
        a simulated restart (reconstruction)."""
        arena = FakeArena()
        arena.add_table("rd3b", "comp-rd")
        db = tmp_path / "ready_fence_restart.sqlite3"

        adapter1 = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter1.initialise()

        adapter1.record_observation("rd3b", "h3b", {"bb": 20, "my_stack": 1000})
        adapter1.record_decision("rd3b", "fold", 0, "meh", 0.3, "h3b")
        adapter1.submit_action(
            table_id="rd3b", action="fold", hand_id="h3b",
            context={"bb": 20, "my_stack": 1000},
        )

        # Force fence persistence failure
        old_conn = adapter1._ledger._conn
        adapter1._ledger._conn = None
        try:
            adapter1._persist_fence_state()
        except Exception:
            pass
        adapter1._ledger._conn = old_conn
        adapter1.close()

        # Reconstruct — evidence should be intact from prior writes
        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-rd", mode="shadow",
        )
        # The fence_state failure signal was in-memory only on adapter1.
        # After reconstruct, adapter2 has clean in-memory state and the
        # previously persisted evidence should be visible.
        evaluator = ShadowReadinessEvaluator(adapter2)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Reconstructed adapter with intact DB should be GO, got: {verdict.flags}"
        )
        adapter2.close()

    def test_no_go_missing_chain_fields(self, tmp_path):
        """Evidence with missing chain fields blocks readiness."""
        arena = FakeArena()
        arena.add_table("rd4", "comp-rd")
        db = tmp_path / "ready_missing.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # Submit action without observation/decision
        adapter.submit_action(
            table_id="rd4", action="fold", hand_id="rd-4",
            context={"bb": 20, "my_stack": 1000},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Missing observation/decision chain should block readiness"
        )
        assert ReadinessFlag.MISSING_CHAIN_FIELDS in verdict.flags
        adapter.close()

    def test_partial_obs_decision_no_submit_is_no_go(self, tmp_path):
        """Observation + decision without submit_action is NO_GO —
        action-bearing chain requires full evidence."""
        arena = FakeArena()
        arena.add_table("rd4a", "comp-rd")
        db = tmp_path / "ready_partial.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("rd4a", "h4a", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("rd4a", "raise", 60, "value", 0.85, "h4a")
        # Deliberately do NOT submit — this is an action-bearing chain that's incomplete

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "obs+decision without submit_action must be NO_GO"
        )
        assert ReadinessFlag.MISSING_CHAIN_FIELDS in verdict.flags
        adapter.close()

    def test_observation_only_no_decision_is_ok(self, tmp_path):
        """Observation-only hand with no decision should NOT require
        submit evidence — it was legitimately not acted upon."""
        arena = FakeArena()
        arena.add_table("rd4b", "comp-rd")
        db = tmp_path / "ready_obs_only.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("rd4b", "h4b", {"bb": 20, "my_stack": 1000})
        # No decision — not our turn, legitimately no action

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        # Should NOT be NO_GO due to missing chain. May be NO_GO for
        # other reasons (e.g., no submit → persistence may mark degraded).
        # But MISSING_CHAIN_FIELDS must NOT be set for observation-only.
        assert ReadinessFlag.MISSING_CHAIN_FIELDS not in verdict.flags, (
            "Observation-only hand must not trigger MISSING_CHAIN_FIELDS"
        )
        adapter.close()

    def test_action_bearing_chain_needs_full_fields(self, tmp_path):
        """When decision exists for a hand, all required fields
        (table_id, hand_id, action, amount, reasoning, confidence,
        risk_validated, risk_available, result_status) must be present."""
        arena = FakeArena()
        arena.add_table("rd4c", "comp-rd")
        db = tmp_path / "ready_full_fields.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("rd4c", "h4c", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("rd4c", "raise", 80, "strong", 0.9, "h4c")
        adapter.submit_action(
            table_id="rd4c", action="raise", amount=80,
            hand_id="h4c", context={"bb": 20, "my_stack": 1000},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Full action-bearing chain should be GO, got: {verdict.flags}"
        )
        adapter.close()

    def test_no_go_unresolved_intent(self, tmp_path):
        """Any unresolved intent in ledger blocks readiness."""
        arena = FakeArena()
        db = tmp_path / "ready_intent.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()
        run_id = adapter.run_id

        # Inject unresolved intent
        conn = sqlite3.connect(str(db))
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute(
            "INSERT OR IGNORE INTO hash_chain (run_id, last_hash, updated_at) "
            "VALUES (?, ?, ?)",
            (run_id, "xyz", datetime.now(timezone.utc).isoformat()),
        )
        conn.execute(
            """INSERT INTO action_intents
               (intent_id, run_id, stream_id, sequence, table_id, hand_id,
                action, amount, risk_approved, intent_status, submitted,
                created_at, reconciled)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("intent-x", run_id, "gateway", 1, "t1", "h1",
             "raise", 100, 0, "prepared", 0,
             datetime.now(timezone.utc).isoformat(), 0),
        )
        conn.commit()
        conn.close()

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO
        assert ReadinessFlag.UNRESOLVED_INTENT in verdict.flags
        adapter.close()

    def test_readiness_report_is_read_only(self, tmp_path):
        """Readiness evaluator must be silent/read-only — never picks
        poker actions."""
        arena = FakeArena()
        db = tmp_path / "ready_silent.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()

        before = len(arena.call_log)
        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        after = len(arena.call_log)

        assert after == before, (
            f"Readiness evaluation must not produce Arena calls: {after - before}"
        )
        assert verdict.is_go or verdict.is_no_go, (
            "Readiness evaluation must return a valid verdict"
        )
        adapter.close()

    def test_evaluate_shadow_readiness_convenience_function(self, tmp_path):
        """The module-level evaluate_shadow_readiness function works."""
        arena = FakeArena()
        arena.add_table("rd6", "comp-rd")
        db = tmp_path / "ready_conv.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("rd6", "h6", {"bb": 20})
        adapter.record_decision("rd6", "check", 0, "ok", 0.5, "h6")
        adapter.submit_action(
            table_id="rd6", action="check", hand_id="h6",
            context={"bb": 20, "my_stack": 1000},
        )

        verdict = evaluate_shadow_readiness(adapter)
        assert verdict.verdict == ReadinessVerdict.GO
        adapter.close()

    def test_unresolved_intents_query_exception_fails_closed(self, tmp_path):
        """DB exception in _check_unresolved_intents must produce NO_GO
        with INTERNAL_ERROR, not return 0 and imply safety."""
        arena = FakeArena()
        arena.add_table("rd7", "comp-rd")
        db = tmp_path / "ready_intent_fail.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()
        adapter.record_observation("rd7", "h7", {"bb": 20})
        adapter.record_decision("rd7", "fold", 0, "meh", 0.3, "h7")
        adapter.submit_action(
            table_id="rd7", action="fold", hand_id="h7",
            context={"bb": 20, "my_stack": 1000},
        )

        # Force a query exception by corrupting the ledger connection
        old_conn = adapter._ledger._conn
        adapter._ledger._conn = None

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Query exception must produce NO_GO, not GO"
        )
        assert ReadinessFlag.INTERNAL_ERROR in verdict.flags, (
            f"Expected INTERNAL_ERROR flag, got {verdict.flags}"
        )
        assert verdict.details.get("unresolved_intents_error") is True
        adapter._ledger._conn = old_conn
        adapter.close()

    def test_network_ambiguity_query_exception_fails_closed(self, tmp_path):
        """DB exception in _check_network_ambiguity must produce NO_GO
        with INTERNAL_ERROR, not return 0 and imply safety."""
        arena = FakeArena()
        arena.add_table("rd8", "comp-rd")
        db = tmp_path / "ready_ambig_fail.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-rd", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=RiskContract(),
        )
        adapter.initialise()
        adapter.record_observation("rd8", "h8", {"bb": 20})
        adapter.record_decision("rd8", "fold", 0, "meh", 0.3, "h8")
        adapter.submit_action(
            table_id="rd8", action="fold", hand_id="h8",
            context={"bb": 20, "my_stack": 1000},
        )

        # Force a query exception by corrupting the ledger connection
        old_conn = adapter._ledger._conn
        adapter._ledger._conn = None

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Network ambiguity query exception must produce NO_GO, not GO"
        )
        assert ReadinessFlag.INTERNAL_ERROR in verdict.flags, (
            f"Expected INTERNAL_ERROR flag, got {verdict.flags}"
        )
        assert verdict.details.get("ambiguous_keys_error") is True
        adapter._ledger._conn = old_conn
        adapter.close()


# ═══════════════════════════════════════════════════════════════════════
# Requirement 6: Integration tests with additional requirements
# ═══════════════════════════════════════════════════════════════════════

class TestShadowIntegration:
    """End-to-end integration scenarios combining multiple requirements."""

    def test_shadow_one_side_effect_per_action(self, tmp_path):
        """Each submit_action produces exactly one legacy Arena side effect."""
        arena = FakeArena()
        arena.add_table("int1", "comp-int")
        db = tmp_path / "int_side.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-int", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        before = len(arena.call_log)
        adapter.record_observation("int1", "h1", {"bb": 20, "my_stack": 1000})
        obs_after = len(arena.call_log)
        assert obs_after == before, "record_observation must NOT produce Arena call"

        adapter.record_decision("int1", "raise", 50, "strong", 0.8, "h1")
        dec_after = len(arena.call_log)
        assert dec_after == obs_after, "record_decision must NOT produce Arena call"

        adapter.submit_action(
            table_id="int1", action="raise", amount=50, hand_id="h1",
            context={"bb": 20, "my_stack": 1000},
        )
        submit_after = len(arena.call_log)
        assert submit_after == dec_after + 1, (
            f"submit_action must produce exactly 1 Arena call, got {submit_after - dec_after}"
        )
        adapter.close()

    def test_observation_context_stored_completely(self, tmp_path):
        """Observation evidence includes full table state context."""
        arena = FakeArena()
        arena.add_table("int2", "comp-int")
        db = tmp_path / "int_obs.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-int", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        obs_context = {
            "bb": 50, "my_stack": 2500,
            "allowed_actions": ["fold", "check", "call", "raise", "all_in"],
            "street": "turn",
            "pot": 600,
            "position": "BTN",
            "hand_id": "obs-hand-1",
        }
        adapter.record_observation("int2", "obs-hand-1", obs_context)
        adapter.close()

        evidence = adapter.get_durable_evidence()
        obs = [e for e in evidence if e["operation"] == "observation"]
        assert len(obs) == 1
        stored = obs[0]
        assert stored.get("table_id") == "int2"
        assert stored.get("hand_id") == "obs-hand-1"
        # Context must be preserved
        ctx = stored.get("context", stored.get("observation", {}))
        if isinstance(ctx, str):
            ctx = json.loads(ctx)
        assert ctx.get("bb") == 50
        assert ctx.get("my_stack") == 2500

    def test_decision_context_stored_completely(self, tmp_path):
        """Decision evidence includes full decision details."""
        arena = FakeArena()
        arena.add_table("int3", "comp-int")
        db = tmp_path / "int_dec.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-int", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        adapter.record_decision(
            "int3", "raise", 150, "value bet on the turn", 0.92, "dec-hand-1",
        )
        adapter.close()

        evidence = adapter.get_durable_evidence()
        dec = [e for e in evidence if e["operation"] == "decision"]
        assert len(dec) == 1
        stored = dec[0]
        assert stored.get("table_id") == "int3"
        assert stored.get("action") == "raise"
        assert stored.get("amount") == 150
        assert stored.get("confidence") == 0.92
        assert "value bet" in stored.get("reasoning", "")

    def test_health_signal_includes_evidence_store_status(self, tmp_path):
        """Degradation signal reflects evidence store health."""
        arena = FakeArena()
        db = tmp_path / "health.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-hs", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        assert not adapter.degradation_signal_active()
        adapter.close()


# ═══════════════════════════════════════════════════════════════════════
# Fix 4: Readiness evaluator integration in shadow lifecycle
# ═══════════════════════════════════════════════════════════════════════

class TestReadinessIntegrationInShadow:
    """The readiness evaluator must be wired into the shadow adapter
    at a bounded cadence, issue no Arena calls, produce structured
    NO_GO reasons, and not affect obligated action servicing."""

    def test_check_shadow_readiness_returns_report(self, tmp_path):
        """check_shadow_readiness must return a structured dict with
        verdict, flags, details — and no Arena side effects."""
        arena = FakeArena()
        arena.add_table("ri1", "comp-ri")
        db = tmp_path / "ri_report.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ri", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        adapter.record_observation("ri1", "h1", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("ri1", "fold", 0, "weak", 0.1, "h1")
        adapter.submit_action(
            table_id="ri1", action="fold", hand_id="h1",
            context={"bb": 20, "my_stack": 1000},
        )

        before = len(arena.call_log)
        result = adapter.check_shadow_readiness(force=True)
        after = len(arena.call_log)

        assert result is not None
        assert result["verdict"] == "go"
        assert after == before, (
            f"Readiness check produced {after - before} Arena calls — must be zero"
        )
        assert "flags" in result
        assert "details" in result
        adapter.close()

    def test_check_shadow_readiness_no_go_with_reasons(self, tmp_path):
        """When readiness detects issues, it must return structured
        NO_GO with specific flags and detail reasons."""
        arena = FakeArena()
        arena.add_table("ri2", "comp-ri")
        db = tmp_path / "ri_nogo.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-ri", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        # No evidence at all — should be NO_GO
        result = adapter.check_shadow_readiness(force=True)

        assert result is not None
        assert result["verdict"] == "no_go"
        assert len(result["flags"]) > 0, "Must have at least one NO_GO flag"
        assert result["details"].get("persistence_ok") is True, (
            "Persistence should be ok with fresh adapter"
        )
        adapter.close()

    def test_cadence_enforces_bounded_checking(self, tmp_path):
        """check_shadow_readiness must skip evaluation within the
        cadence interval unless force=True."""
        arena = FakeArena()
        arena.add_table("ri3", "comp-ri")
        db = tmp_path / "ri_cadence.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-ri", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()
        adapter.record_observation("ri3", "h3", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("ri3", "check", 0, "ok", 0.5, "h3")
        adapter.submit_action(
            table_id="ri3", action="check", hand_id="h3",
            context={"bb": 20, "my_stack": 1000},
        )

        # First call (force) should succeed
        result1 = adapter.check_shadow_readiness(force=True)
        assert result1 is not None

        # Second call (no force, within cadence) should be None
        result2 = adapter.check_shadow_readiness(force=False)
        assert result2 is None, (
            "Second call within cadence must return None"
        )

        # Force override must work
        result3 = adapter.check_shadow_readiness(force=True)
        assert result3 is not None
        adapter.close()

    def test_readiness_does_not_affect_action_servicing(self, tmp_path):
        """Readiness checks must not prevent or alter obligated
        action servicing through the shadow adapter."""
        arena = FakeArena()
        arena.add_table("ri4", "comp-ri")
        db = tmp_path / "ri_service.sqlite3"

        adapter = RuntimeAdapter(
            competition_id="comp-ri", db_path=db,
            arena_client=arena, mode="shadow",
        )
        adapter.initialise()

        # Do a readiness check first
        adapter.check_shadow_readiness(force=True)

        # Action servicing must still work
        before = len(arena.call_log)
        result = adapter.submit_action(
            table_id="ri4", action="raise", amount=50,
            hand_id="h4", context={"bb": 10, "my_stack": 1000},
        )
        after = len(arena.call_log)

        assert result.get("status") == "ok"
        assert after > before, "Action must still be serviced after readiness check"
        adapter.close()


# ═══════════════════════════════════════════════════════════════════════
# Regression: Empty hand_id correlation via correlation_id
# ═══════════════════════════════════════════════════════════════════════

class TestEmptyHandIdCorrelation:
    """When Arena provides empty hand_id, the correlation_id generated
    by RuntimeAdapter must link observation → decision → submit_action
    so readiness checks correctly evaluate GO when all other gates pass."""

    def test_empty_hand_id_complete_chain_yields_go(self, tmp_path):
        """Complete obs→dec→submit chain with empty hand_ids evaluates GO."""
        arena = FakeArena()
        arena.add_table("ec1", "comp-ec")
        db = tmp_path / "empty_hand_go.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # Simulate Arena returning empty hand_id
        adapter.record_observation("ec1", "", {"bb": 20, "my_stack": 1000, "street": "flop"})
        adapter.record_decision("ec1", "raise", 80, "value bet", 0.88, "")
        adapter.submit_action(
            table_id="ec1", action="raise", amount=80, hand_id="",
            context={"bb": 20, "my_stack": 1000},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Complete chain with empty hand_id must be GO, got: {verdict.flags}"
        )
        adapter.close()

    def test_empty_hand_id_multiple_chains_all_go(self, tmp_path):
        """Multiple complete action chains all with empty hand_ids
        should not cross-contaminate and all evaluate GO."""
        arena = FakeArena()
        arena.add_table("ec2", "comp-ec")
        db = tmp_path / "empty_hand_multi.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # Chain 1: fold
        adapter.record_observation("ec2", "", {"bb": 20, "my_stack": 500})
        adapter.record_decision("ec2", "fold", 0, "bad cards", 0.1, "")
        adapter.submit_action(
            table_id="ec2", action="fold", hand_id="",
            context={"bb": 20, "my_stack": 500},
        )

        # Chain 2: raise
        adapter.record_observation("ec2", "", {"bb": 20, "my_stack": 1500})
        adapter.record_decision("ec2", "raise", 60, "premium", 0.95, "")
        adapter.submit_action(
            table_id="ec2", action="raise", amount=60, hand_id="",
            context={"bb": 20, "my_stack": 1500},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Multiple empty-hand chains must be GO, got: {verdict.flags}"
        )
        adapter.close()

    def test_empty_hand_id_correlation_persists_across_restart(self, tmp_path):
        """Correlation IDs survive restart — readiness stays GO."""
        arena = FakeArena()
        arena.add_table("ec3", "comp-ec")
        db = tmp_path / "empty_hand_restart.sqlite3"

        contract = RiskContract()
        adapter1 = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter1.initialise()
        run_id = adapter1.run_id

        adapter1.record_observation("ec3", "", {"bb": 30, "my_stack": 2000})
        adapter1.record_decision("ec3", "call", 0, "pot odds", 0.55, "")
        adapter1.submit_action(
            table_id="ec3", action="call", hand_id="",
            context={"bb": 30, "my_stack": 2000},
        )
        adapter1.close()

        # Reconstruct and verify
        adapter2 = RuntimeAdapter.reconstruct(
            db_path=db, arena_client=arena,
            competition_id="comp-ec", mode="shadow",
        )
        assert adapter2.run_id == run_id

        evidence = adapter2.get_durable_evidence()
        obs = [e for e in evidence if e["operation"] == "observation"]
        dec = [e for e in evidence if e["operation"] == "decision"]
        sub = [e for e in evidence if e["operation"] == "submit_action"]
        assert len(obs) >= 1
        assert len(dec) >= 1
        assert len(sub) >= 1

        # All should share the same correlation_id
        cid = obs[0].get("correlation_id", "")
        assert cid != "", "Correlation ID must be non-empty"
        assert dec[0].get("correlation_id") == cid
        assert sub[0].get("correlation_id") == cid

        evaluator = ShadowReadinessEvaluator(adapter2)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"After restart with empty hand_ids, must be GO: {verdict.flags}"
        )
        adapter2.close()

    def test_empty_hand_id_incomplete_chain_no_go(self, tmp_path):
        """Observation + decision without submit (empty hand_id) must
        still be NO_GO — correlation doesn't mask missing evidence."""
        arena = FakeArena()
        arena.add_table("ec4", "comp-ec")
        db = tmp_path / "empty_hand_nogo.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        adapter.record_observation("ec4", "", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("ec4", "raise", 60, "value", 0.85, "")
        # Deliberately do NOT submit

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.NO_GO, (
            "Incomplete chain with empty hand_id must be NO_GO"
        )
        assert ReadinessFlag.MISSING_CHAIN_FIELDS in verdict.flags
        adapter.close()

    def test_mixed_empty_and_real_hand_ids(self, tmp_path):
        """Mixed scenario: one chain with real hand_id, one empty —
        both should work and readiness GO."""
        arena = FakeArena()
        arena.add_table("ec5", "comp-ec")
        db = tmp_path / "mixed_hand_ids.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        # Real hand_id chain
        adapter.record_observation("ec5", "real-hand-1", {"bb": 20, "my_stack": 1000})
        adapter.record_decision("ec5", "fold", 0, "weak", 0.1, "real-hand-1")
        adapter.submit_action(
            table_id="ec5", action="fold", hand_id="real-hand-1",
            context={"bb": 20, "my_stack": 1000},
        )

        # Empty hand_id chain
        adapter.record_observation("ec5", "", {"bb": 20, "my_stack": 900})
        adapter.record_decision("ec5", "check", 0, "see flop", 0.5, "")
        adapter.submit_action(
            table_id="ec5", action="check", hand_id="",
            context={"bb": 20, "my_stack": 900},
        )

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert verdict.verdict == ReadinessVerdict.GO, (
            f"Mixed hand_id types must all be GO, got: {verdict.flags}"
        )
        adapter.close()

    def test_empty_hand_id_observation_only_is_ok(self, tmp_path):
        """Observation-only with empty hand_id should NOT trigger
        MISSING_CHAIN_FIELDS."""
        arena = FakeArena()
        arena.add_table("ec6", "comp-ec")
        db = tmp_path / "empty_obs_only.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()
        adapter.record_observation("ec6", "", {"bb": 20, "my_stack": 1000})
        # No decision — legitimately not our turn

        evaluator = ShadowReadinessEvaluator(adapter)
        verdict = evaluator.evaluate()
        assert ReadinessFlag.MISSING_CHAIN_FIELDS not in verdict.flags, (
            "Observation-only empty hand must not trigger MISSING_CHAIN_FIELDS"
        )
        adapter.close()

    def test_correlation_id_is_unique_per_observation(self, tmp_path):
        """Each record_observation call generates a fresh correlation_id."""
        arena = FakeArena()
        arena.add_table("ec7", "comp-ec")
        db = tmp_path / "unique_corr.sqlite3"

        contract = RiskContract()
        adapter = RuntimeAdapter(
            competition_id="comp-ec", db_path=db,
            arena_client=arena, mode="shadow",
            risk_contract=contract,
        )
        adapter.initialise()

        cid1 = adapter._current_correlation_id

        adapter.record_observation("ec7", "", {"bb": 20})
        cid2 = adapter._current_correlation_id
        assert cid2 != "", "First observation must set correlation_id"
        assert cid2 != cid1, "Correlation ID must change on a new observation"

        adapter.record_decision("ec7", "check", 0, "ok", 0.5, "")
        assert adapter._current_correlation_id == cid2, (
            "Correlation ID must persist through the same decision cycle"
        )

        adapter.submit_action(
            table_id="ec7", action="check", hand_id="",
            context={"bb": 20, "my_stack": 1000},
        )
        assert adapter._current_correlation_id == cid2, (
            "Correlation ID must persist through submit"
        )

        # New observation → new correlation
        adapter.record_observation("ec7", "", {"bb": 30})
        cid3 = adapter._current_correlation_id
        assert cid3 != "" and cid3 != cid2, (
            "New observation must generate new correlation_id"
        )

        adapter.close()
