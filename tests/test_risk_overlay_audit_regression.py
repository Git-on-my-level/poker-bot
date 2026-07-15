"""TDD regression tests for risk-overlay ordering/action-shape bugs found in lane C audit.

These tests are RED against the current codebase. They document the exact failure
shapes observed in production logs so any generalized fix must make them GREEN.

Two confirmed bugs:

BUG A — Cumulative-cap fold fires BEFORE strong-hand proactive/facing-price guards.
    A postflop STRONG raise (equity 0.70–0.85 range, or even higher when
    to_call/stack > preserve_call_max_stack_pct) that has accumulated prior
    investments gets folded by the cumulative-risk cap before the
    is_strong_no_call / is_strong_facing_price guards can downgrade it to
    check / call.

    The preserve_high_equity guards (lines 667–704) only fire when equity >=
    preserve_call_floor (0.85). Strong hands with 0.70 <= equity < 0.85 fall
    through to the cumulative cap and are folded.

BUG B — is_strong_no_call guard gated by SPR <= 3.0.
    A postflop STRONG raise with to_call=0 on a high-SPR board (> 3.0) and
    risk_pct above the stack-multiple ramp cap falls through both the
    is_strong_no_call guard (SPR too high) and the risk_pct threshold, landing
    on the final unconditional fold. The hand should be checked, not folded.

Log evidence (production):
    bot_cmr4ou75y1s6vt9h91hqybbsd.log:6904
        V10-DBG: action=raise rel_str=STRONG ehs=0.873
        RISK_OVERLAY_BLOCK cumulative_risk=26% cap=25% → fold (BUG A, to_call=0)
    bot_cmr4ou75y1s6vt9h91hqybbsd.log:7336
        V10-DBG: action=raise rel_str=STRONG ehs=0.952
        RISK_OVERLAY_BLOCK risk_pct=14% facing_bb=0.0 → fold (BUG B)
    bot_cmquozxxm2vmlt6mn6j7gzgdf.log:93534
        V10-DBG: action=raise rel_str=STRONG ehs=0.825
        RISK_OVERLAY_BLOCK risk_pct=9% facing_bb=0.0 → fold (BUG B)
    bot_cmr4ou75y1s6vt9h91hqybbsd.log:4569
        V10-DBG: action=raise rel_str=STRONG ehs=0.943 (check-raise trap active)
        RISK_OVERLAY_BLOCK cumulative_risk=28% cap=25% → fold (BUG A)
"""

import unittest
from src.decision_engine import Decision, _apply_risk_overlay


def _profile():
    """Risk-overlay profile matching strategy_profile_pvp_v4.yaml."""
    return {
        "risk_overlay": {
            "enabled": True,
            "min_stack_multiple": 1.0,
            "max_risk_pct_big_stack": 0.20,
            "risk_pct_by_stack_multiple": {"5": 0.08},
            "max_cumulative_risk_pct": 0.25,
            "max_facing_bb_big_stack": 25.0,
            "premium_preflop_hands": ["AA", "KK"],
            "allow_postflop_relative_strength": ["NUTS"],
            "preserve_high_equity_call_floor": 0.85,
            "preserve_high_equity_call_max_stack_pct": 0.40,
            "proactive_no_call_strong_relative_strength": ["STRONG", "NUTS"],
            "proactive_no_call_min_equity": 0.70,
            "proactive_no_call_max_spr": 3.0,
            "proactive_no_call_value_bet_pot_frac": 0.60,
            "proactive_no_call_value_bet_stack_cap": 0.18,
        }
    }


class TestRiskOverlayBugA_CumulativeCapBeforeStrongGuard(unittest.TestCase):
    """BUG A: cumulative-risk cap folds STRONG raises before strong-hand guard."""

    def test_cumulative_cap_does_not_fold_strong_raise_to_call_zero(self):
        """STRONG raise (ehs=0.78, to_call=0, cumulative > cap) must NOT fold.

        Reproduces log bot_cmr4ou75:6904 shape: postflop raise, rel=STRONG,
        equity in 0.70-0.85 band (below preserve_call_floor), accumulated
        investment pushes cumulative_risk_pct past the 25% cap.

        Expected: check (downgrade), not fold.
        """
        state = {
            "street": "flop",
            "hole_cards": ["As", "Kd"],
            "board": ["Ks", "7c", "2h"],
            "pot": 300,
            "to_call": 0,
            "current_bet": 0,
            "my_stack": 10700,
            "total_chips": 10700,
            "initial_chips": 1000,
            "bb": 10,
            "num_players": 2,
            "min_raise": 40,
            "max_raise": 10700,
            "allowed_actions": ["fold", "check", "raise"],
            "hero_invested_this_hand": 2700,
        }
        decision = Decision(
            action="raise",
            amount=63,
            confidence=0.85,
            reasoning="value raise strong hand",
            hand_equity=0.78,
            relative_strength="STRONG",
            spr=35.7,
        )
        result = _apply_risk_overlay(
            decision, state, state["allowed_actions"], _profile()
        )
        self.assertNotEqual(
            result.action, "fold",
            "STRONG raise with 78% equity must not be folded by cumulative cap; "
            "should be downgraded to check",
        )

    def test_cumulative_cap_does_not_fold_strong_raise_facing_price(self):
        """STRONG raise (ehs=0.78, to_call>0, cumulative > cap) must NOT fold.

        Reproduces a facing-price variant: when to_call > 0 and the strong-hand
        is raising for value but equity is below preserve_call_floor, the
        cumulative cap folds before is_strong_facing_price can convert to call.

        Expected: call (downgrade), not fold.
        """
        state = {
            "street": "turn",
            "hole_cards": ["As", "Kd"],
            "board": ["Ks", "9c", "2h", "4s"],
            "pot": 260,
            "to_call": 50,
            "current_bet": 50,
            "my_stack": 10700,
            "total_chips": 10700,
            "initial_chips": 1000,
            "bb": 10,
            "num_players": 2,
            "min_raise": 100,
            "max_raise": 10700,
            "allowed_actions": ["fold", "call", "raise"],
            "hero_invested_this_hand": 2700,
        }
        decision = Decision(
            action="raise",
            amount=200,
            confidence=0.85,
            reasoning="value raise strong hand",
            hand_equity=0.78,
            relative_strength="STRONG",
            spr=41.0,
        )
        result = _apply_risk_overlay(
            decision, state, state["allowed_actions"], _profile()
        )
        self.assertNotEqual(
            result.action, "fold",
            "STRONG raise facing a payable price must not be folded by cumulative cap; "
            "should be downgraded to call",
        )


class TestRiskOverlayBugB_StrongNoCallSprGate(unittest.TestCase):
    """BUG B: is_strong_no_call guard gated by SPR <= 3.0 lets strong hands fold."""

    def test_high_spr_strong_raise_to_call_zero_must_not_fold(self):
        """STRONG raise (ehs=0.95, to_call=0, high SPR, risk_pct > ramp cap) must NOT fold.

        Reproduces log bot_cmr4ou75:7336 shape: postflop raise, rel=STRONG,
        ehs=0.952, to_call=0, stack_multiple=10.75, risk_pct=14% (above the 8%
        ramp cap for stack_multiple >= 5). SPR is high (> 3.0) so the
        is_strong_no_call guard does not fire, and the overlay falls to the
        unconditional final fold.

        Expected: check (downgrade) or capped raise, not fold.
        """
        state = {
            "street": "flop",
            "hole_cards": ["As", "Kd"],
            "board": ["Ks", "7c", "2h"],
            "pot": 100,
            "to_call": 0,
            "current_bet": 0,
            "my_stack": 10750,
            "total_chips": 10750,
            "initial_chips": 1000,
            "bb": 10,
            "num_players": 2,
            "min_raise": 40,
            "max_raise": 10750,
            "allowed_actions": ["fold", "check", "raise"],
        }
        decision = Decision(
            action="raise",
            amount=1505,
            confidence=0.85,
            reasoning="value raise strong hand",
            hand_equity=0.952,
            relative_strength="STRONG",
            spr=107.5,
        )
        result = _apply_risk_overlay(
            decision, state, state["allowed_actions"], _profile()
        )
        self.assertNotEqual(
            result.action, "fold",
            "STRONG raise with 95% equity and to_call=0 must not be folded; "
            "should be downgraded to check regardless of SPR",
        )


if __name__ == "__main__":
    unittest.main()
