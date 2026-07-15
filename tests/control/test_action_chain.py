"""Phase 5.1: Pure action runtime wrapper tests.

ActionChain is immutable (frozen). Risk rejection raises RiskRejectedError
— the caller must never silently fall back to fold.

Policy returning {} or any output without a valid action field must raise
PolicyOutputError and cause zero gateway submissions.
"""
from __future__ import annotations

import pytest

from src.control.actions import ActionRuntime, ActionChain, PolicyOutputError
from src.control.risk import RiskContract, RiskRejectedError
from src.control.gateway import FencedGateway, GatewayCommand


class FakePolicy:
    def evaluate(self, observation):
        return {"action": "raise", "amount": 100}


class AlwaysApproveRisk:
    def approve(self, action, amount, context):
        pass


class FakeGateway:
    def __init__(self):
        self.commands = []

    def submit(self, cmd):
        self.commands.append(cmd)
        from src.control.gateway import GatewayResult
        return GatewayResult(command=cmd, success=True, arena_response={"ok": True}, error=None)


class TestActionRuntime:
    def test_process_produces_chain(self):
        runtime = ActionRuntime(FakePolicy(), AlwaysApproveRisk(), None)
        chain = runtime.process(
            {"table_id": "t1", "bb": 20}, "run-1", 1, 1
        )
        assert isinstance(chain, ActionChain)
        assert chain.action == "raise"
        assert chain.amount == 100
        assert chain.risk_approved
        assert chain.chain_id.startswith("ac-")

    def test_risk_rejected_raises_and_propagates(self):
        class RejectAll:
            def approve(self, action, amount, context):
                raise RiskRejectedError("test rejection", action, amount)
        runtime = ActionRuntime(FakePolicy(), RejectAll(), None)
        with pytest.raises(RiskRejectedError):
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )

    def test_submit_changes_state_to_submitted(self):
        gw = FakeGateway()
        runtime = ActionRuntime(FakePolicy(), AlwaysApproveRisk(), gw)
        chain = runtime.process(
            {"table_id": "t1", "bb": 20}, "run-1", 1, 1
        )
        chain = runtime.submit(chain, "run-1", 1, 1)
        assert chain.submitted
        assert chain.submission_result == {"ok": True}

    def test_chain_is_immutable(self):
        runtime = ActionRuntime(FakePolicy(), AlwaysApproveRisk(), None)
        chain = runtime.process(
            {"table_id": "t1", "bb": 20, "hole_cards": ["Ah", "Kh"]}, "run-1", 1, 1
        )
        assert chain.observation is not None
        assert chain.policy_output is not None
        assert chain.intent_id is not None

        # Attempt to mutate should fail (frozen dataclass)
        with pytest.raises(Exception):
            chain.submitted = True

    def test_mark_submitted_returns_new_chain(self):
        runtime = ActionRuntime(FakePolicy(), AlwaysApproveRisk(), None)
        chain = runtime.process(
            {"table_id": "t1", "bb": 20}, "run-1", 1, 1
        )
        assert not chain.submitted
        submitted = chain.mark_submitted({"status": "ok"})
        assert submitted.submitted
        assert not chain.submitted  # original unchanged
        assert submitted.chain_id == chain.chain_id
        assert submitted.submission_result == {"status": "ok"}


class TestPolicyOutputError:
    def test_empty_dict_raises_typed_error(self):
        class EmptyPolicy:
            def evaluate(self, observation):
                return {}
        runtime = ActionRuntime(EmptyPolicy(), AlwaysApproveRisk(), None)
        with pytest.raises(PolicyOutputError) as exc_info:
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )
        assert exc_info.value.policy_output == {}

    def test_empty_dict_causes_zero_gateway_submits(self):
        class EmptyPolicy:
            def evaluate(self, observation):
                return {}
        gw = FakeGateway()
        runtime = ActionRuntime(EmptyPolicy(), AlwaysApproveRisk(), gw)
        with pytest.raises(PolicyOutputError):
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )
        assert len(gw.commands) == 0

    def test_none_action_raises_typed_error(self):
        class NullActionPolicy:
            def evaluate(self, observation):
                return {"action": None, "amount": 0}
        runtime = ActionRuntime(NullActionPolicy(), AlwaysApproveRisk(), None)
        with pytest.raises(PolicyOutputError) as exc_info:
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )
        assert exc_info.value.policy_output == {"action": None, "amount": 0}

    def test_none_action_causes_zero_gateway_submits(self):
        class NullActionPolicy:
            def evaluate(self, observation):
                return {"action": None, "amount": 0}
        gw = FakeGateway()
        runtime = ActionRuntime(NullActionPolicy(), AlwaysApproveRisk(), gw)
        with pytest.raises(PolicyOutputError):
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )
        assert len(gw.commands) == 0

    def test_empty_string_action_raises_typed_error(self):
        class EmptyStrPolicy:
            def evaluate(self, observation):
                return {"action": "", "amount": 0}
        runtime = ActionRuntime(EmptyStrPolicy(), AlwaysApproveRisk(), None)
        with pytest.raises(PolicyOutputError):
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )

    def test_missing_action_key_causes_zero_gateway_submits(self):
        class MissingActionPolicy:
            def evaluate(self, observation):
                return {"amount": 100}
        gw = FakeGateway()
        runtime = ActionRuntime(MissingActionPolicy(), AlwaysApproveRisk(), gw)
        with pytest.raises(PolicyOutputError):
            runtime.process(
                {"table_id": "t1", "bb": 20}, "run-1", 1, 1
            )
        assert len(gw.commands) == 0

    def test_valid_action_still_works_with_this_check(self):
        runtime = ActionRuntime(FakePolicy(), AlwaysApproveRisk(), None)
        chain = runtime.process(
            {"table_id": "t1", "bb": 20}, "run-1", 1, 1
        )
        assert chain.action == "raise"
        assert chain.amount == 100


class TestActionChainImmutable:
    def test_frozen_prevents_mutation(self):
        chain = ActionChain(
            chain_id="ac-test", observation={}, policy_output={},
            risk_approved=True, action="fold", amount=None, intent_id="i-test",
        )
        with pytest.raises(Exception):
            chain.submitted = True
        with pytest.raises(Exception):
            chain.action = "raise"
