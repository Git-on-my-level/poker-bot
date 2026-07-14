"""Regression tests for fuzz_harness module — TDD RED phase.

Catches the Python 3.11 jumpahead() removal and verifies:
- Both generators produce valid DecisionContext objects
- Same seed yields identical deterministic contexts
- Adversarial count of 10k works without error
"""
from __future__ import annotations

import operator

from src.safety_harness.fuzz_harness import (
    DecisionContext,
    adversarial_contexts,
    valid_contexts,
)


class TestAdversarialContextsGenerator:
    def test_consumes_without_error(self):
        contexts = list(adversarial_contexts(seed=42, count=500))
        assert len(contexts) == 500
        assert all(isinstance(c, DecisionContext) for c in contexts)

    def test_consumes_10k_without_error(self):
        contexts = list(adversarial_contexts(seed=0x7AB1C99, count=10000))
        assert len(contexts) == 10000
        assert all(isinstance(c, DecisionContext) for c in contexts)

    def test_same_seed_produces_deterministic_contexts(self):
        a = list(adversarial_contexts(seed=42, count=100))
        b = list(adversarial_contexts(seed=42, count=100))
        assert len(a) == len(b)
        for i, (ca, cb) in enumerate(zip(a, b)):
            assert ca == cb, f"Context {i} differs with same seed"

    def test_different_seeds_produce_different_contexts(self):
        a = list(adversarial_contexts(seed=1, count=50))
        b = list(adversarial_contexts(seed=2, count=50))
        assert len(a) == len(b)
        assert any(ca != cb for ca, cb in zip(a, b))


class TestValidContextsGenerator:
    def test_consumes_without_error(self):
        contexts = list(valid_contexts(seed=42, count=500))
        assert len(contexts) == 500
        assert all(isinstance(c, DecisionContext) for c in contexts)

    def test_valid_contexts_have_valid_amounts(self):
        contexts = list(valid_contexts(seed=42, count=200))
        for i, c in enumerate(contexts):
            assert c.min_amount <= c.max_amount <= c.my_stack, (
                f"Context {i}: min={c.min_amount} max={c.max_amount} stack={c.my_stack}"
            )

    def test_same_seed_produces_deterministic_contexts(self):
        a = list(valid_contexts(seed=42, count=100))
        b = list(valid_contexts(seed=42, count=100))
        assert len(a) == len(b)
        for i, (ca, cb) in enumerate(zip(a, b)):
            assert ca == cb, f"Context {i} differs with same seed"

    def test_different_seeds_produce_different_contexts(self):
        a = list(valid_contexts(seed=1, count=50))
        b = list(valid_contexts(seed=2, count=50))
        assert len(a) == len(b)
        assert any(ca != cb for ca, cb in zip(a, b))


class TestCombinedGenerators:
    def test_all_contexts_have_required_fields(self):
        for gen in (adversarial_contexts, valid_contexts):
            for c in gen(seed=7, count=50):
                assert c.table_id
                assert c.hand_id
                assert c.street
                assert c.legal_actions
                assert c.num_players >= 2
                assert len(c.hole_cards) == 2
                assert 0 <= len(c.board) <= 5
