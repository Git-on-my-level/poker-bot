"""Phase 4.2: Fencing and ambiguous result reconciliation tests."""
from __future__ import annotations

from src.control.fencing import FenceManager, FenceState, AmbiguousResultResolver


class TestFenceManager:
    def test_new_generation_increments(self):
        fm = FenceManager()
        assert fm.new_generation() == 1
        assert fm.new_generation() == 2

    def test_current_generation_is_valid(self):
        fm = FenceManager()
        fm.new_generation()
        assert fm.is_valid(1)
        assert not fm.is_valid(0)
        assert not fm.is_valid(2)

    def test_revoke_below_makes_them_invalid(self):
        fm = FenceManager()
        g1 = fm.new_generation()
        g2 = fm.new_generation()
        fm.revoke_below(g2)
        assert fm.is_valid(g2)
        assert not fm.is_valid(g1)

    def test_state_returns_correct_fence_state(self):
        fm = FenceManager()
        fm.new_generation()
        assert fm.state(1) == FenceState.ACTIVE
        assert fm.state(0) == FenceState.STALE
        assert fm.state(2) == FenceState.STALE

    def test_revoked_state(self):
        fm = FenceManager()
        g1 = fm.new_generation()
        fm.revoke_below(2)
        assert fm.state(g1) == FenceState.REVOKED


class TestAmbiguousResultResolver:
    def test_initial_state_has_no_pending(self):
        r = AmbiguousResultResolver()
        assert r.pending_count() == 0

    def test_register_creates_ambiguity(self):
        r = AmbiguousResultResolver()
        r.register_attempt("nonce-1")
        assert r.is_ambiguous("nonce-1")
        assert r.pending_count() == 1

    def test_resolve_clears_ambiguity(self):
        r = AmbiguousResultResolver()
        r.register_attempt("nonce-1")
        r.resolve("nonce-1", confirmed=True)
        assert not r.is_ambiguous("nonce-1")
        assert r.pending_count() == 0

    def test_resolved_non_ambiguous_nonce(self):
        r = AmbiguousResultResolver()
        r.register_attempt("nonce-1")
        r.resolve("nonce-1", confirmed=False)
        assert not r.is_ambiguous("nonce-1")

    def test_multiple_ambiguous_results(self):
        r = AmbiguousResultResolver()
        r.register_attempt("a")
        r.register_attempt("b")
        assert r.pending_count() == 2
        r.resolve("a", True)
        assert r.pending_count() == 1
        assert not r.is_ambiguous("a")
        assert r.is_ambiguous("b")
