"""Phase 5.2: Commitment-envelope risk interface tests.

Risk raises RiskRejectedError on rejection — it never mutates actions.
"""
from __future__ import annotations

import pytest

from src.control.risk import RiskContract, RiskEnvelope, RiskRejectedError


class TestRiskContract:
    def test_approves_reasonable_raise(self):
        rc = RiskContract(max_raise_bb=10.0)
        ctx = {"bb": 20, "my_stack": 1000}
        rc.approve("raise", 150, ctx)  # does not raise

    def test_rejects_excessive_raise(self):
        rc = RiskContract(max_raise_bb=10.0)
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="exceeds max"):
            rc.approve("raise", 300, ctx)

    def test_approves_fold_always(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        rc.approve("fold", None, ctx)  # does not raise

    def test_approves_check_always(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        rc.approve("check", None, ctx)

    def test_approves_call_always(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        rc.approve("call", None, ctx)

    def test_all_in_controlled_by_config(self):
        rc = RiskContract(allow_all_in=False)
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="not permitted"):
            rc.approve("all_in", 500, ctx)

        rc2 = RiskContract(allow_all_in=True)
        rc2.approve("all_in", 500, ctx)

    def test_zero_bb_rejected(self):
        rc = RiskContract()
        ctx = {"bb": 0, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="not approved"):
            rc.approve("raise", 100, ctx)

    def test_never_mutate_preserves_action(self):
        rc = RiskContract()
        action, amount = rc.never_mutate_action("raise", 200)
        assert action == "raise"
        assert amount == 200

    def test_envelope_computes_correct_limits(self):
        rc = RiskContract(max_raise_bb=8.0, max_bet_bb=4.0)
        env = rc.compute_envelope({"bb": 50, "my_stack": 500})
        assert env.max_raise_amount == 400  # 8 * 50
        assert env.max_bet_amount == 200    # 4 * 50
        assert env.approved

    def test_low_stack_caps_envelope(self):
        rc = RiskContract(max_raise_bb=100.0, max_total_commitment_bb=200.0)
        env = rc.compute_envelope({"bb": 50, "my_stack": 300})
        assert env.max_raise_amount == 300

    def test_rejects_nonpositive_raise_amount(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="positive amount"):
            rc.approve("raise", 0, ctx)
        with pytest.raises(RiskRejectedError, match="positive amount"):
            rc.approve("raise", -10, ctx)
        with pytest.raises(RiskRejectedError, match="positive amount"):
            rc.approve("raise", None, ctx)

    def test_rejects_nonpositive_bet_amount(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="positive amount"):
            rc.approve("bet", 0, ctx)

    def test_all_in_amount_exceeds_stack(self):
        rc = RiskContract(allow_all_in=True)
        ctx = {"bb": 20, "my_stack": 500}
        with pytest.raises(RiskRejectedError, match="exceeds stack"):
            rc.approve("all_in", 600, ctx)

    def test_all_in_nonpositive_rejected(self):
        rc = RiskContract(allow_all_in=True)
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError):
            rc.approve("all_in", 0, ctx)

    def test_unknown_action_rejected(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="unknown action"):
            rc.approve("bluff", 100, ctx)

    def test_empty_action_rejected(self):
        rc = RiskContract()
        ctx = {"bb": 20, "my_stack": 1000}
        with pytest.raises(RiskRejectedError, match="empty action"):
            rc.approve("", None, ctx)
