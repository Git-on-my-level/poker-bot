"""Phase 5.3: Certified rescue policy tests."""
from __future__ import annotations

import pytest

from src.control.rescue_policy import RescuePolicy, RescuePolicyError


class TestRescuePolicy:
    def test_fold_when_allowed(self):
        rp = RescuePolicy(certification_hash="abc123")
        result = rp.evaluate({"allowed_actions": ["fold", "raise", "call"]})
        assert result["action"] == "fold"
        assert result["source"] == "rescue_policy"

    def test_check_when_fold_unavailable(self):
        rp = RescuePolicy(certification_hash="abc123")
        result = rp.evaluate({"allowed_actions": ["check", "raise"]})
        assert result["action"] == "check"

    def test_call_when_only_call_available(self):
        rp = RescuePolicy(certification_hash="abc123")
        result = rp.evaluate({"allowed_actions": ["call"]})
        assert result["action"] == "call"

    def test_raises_when_no_legal_action(self):
        rp = RescuePolicy(certification_hash="abc123")
        with pytest.raises(RescuePolicyError):
            rp.evaluate({"allowed_actions": []})

    def test_is_certified(self):
        rp = RescuePolicy(certification_hash="sha256:abc")
        assert rp.is_certified("sha256:abc")
        assert not rp.is_certified("sha256:wrong")

    def test_emits_same_fields_as_regular_policy(self):
        rp = RescuePolicy(certification_hash="abc")
        result = rp.evaluate({"allowed_actions": ["fold", "raise"]})
        for field in ["action", "amount", "reasoning", "source"]:
            assert field in result

    def test_raises_when_only_aggressive_actions_available(self):
        rp = RescuePolicy(certification_hash="abc")
        with pytest.raises(RescuePolicyError):
            rp.evaluate({"allowed_actions": ["raise"]})
