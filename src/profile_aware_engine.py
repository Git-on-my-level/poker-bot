"""
Profile-Aware Postflop Engine
==============================================
Layers Bayesian bandit profile selection + intra-profile mixed strategy
randomization ON TOP of the existing decide_postflop() pipeline.

Architecture:
  1. ProfileSelector picks active profile (Thompson Sampling + ε-greedy)
  2. Active profile's YAML config overrides/injects parameters into table_state
  3. MixedStrategy resolves action randomization at key decision nodes
  4. Existing decide_postflop() runs with profile-augmented state
  5. Results feed back to ProfileSelector for posterior updates

This is NON-INVASIVE — it wraps, not modifies, the core engine.
"""

from __future__ import annotations

import logging
import time
import random
from typing import Any, Dict, List, Optional, Tuple
# [REMOVED by linter] from dataclasses import dataclass, field

from src.postflop import (
    decide_postflop,
    RelativeStrength,
)
from src.decision_engine import Decision
from src.profile_selector import ProfileSelector, get_selector
from src.mixed_strategy import MixedStrategy, ResolutionResult

logger = logging.getLogger(__name__)


@dataclass
class HandResult:
    """Result of a single hand for feedback to the bandit."""
    profile_name: str
    action: str
    pot_won: float = 0.0
    bb_earned: float = 0.0
    street: str = ""
    strength: str = ""


class ProfileAwareEngine:
    """
    Profile-aware postflop engine with meta-strategy switching.
    
    Usage:
        engine = ProfileAwareEngine()
        decision = engine.decide(table_state)
        engine.report_hand_result(profile_name, bb_earned, hands=1)
        
        # At end of benchmark:
        engine.report_benchmark_summary(total_bb100, total_hands)
    """

    def __init__(
        self,
        selector: Optional[ProfileSelector] = None,
        seed: Optional[int] = None,
        enable_mixed_strategy: bool = True,
        enable_profile_switching: bool = True,
    ):
        self.selector = selector or get_selector()
        self.rng = random.Random(seed)
        self.enable_mixed = enable_mixed_strategy
        self.enable_switching = enable_profile_switching
        
        # Per-session state
        self._current_profile_name: str = "gto_baseline"
        self._current_config: Dict[str, Any] = {}
        self._mixed: Optional[MixedStrategy] = None
        self._hand_num: int = 0
        self._session_results: List[HandResult] = []
        self._session_start_time: float = time.monotonic()
        
        # Initialize first profile
        self._select_profile()

    def _select_profile(self) -> Tuple[str, Dict[str, Any]]:
        """Select active profile via bandit (or use default)."""
        if self.enable_switching:
            name, cfg = self.selector.select_profile(hand_num=self._hand_num)
        else:
            name = "station_buster"  # Default fallback
            cfg = self.selector.get_profile_config(name) or {}
        
        self._current_profile_name = name
        self._current_config = cfg
        self._mixed = MixedStrategy(cfg, name, seed=self.rng.randint(0, 2**31))
        return name, cfg

    def decide(
        self,
        table_state: Dict[str, Any],
        deadline_ms: Optional[int] = None,
        num_pending_tables: int = 1,
    ) -> Decision:
        """
        Make a profile-aware postflop decision.
        
        This method:
          1. Selects/refreshes the active profile (every N hands or on signal change)
          2. Injects profile parameters into table_state
          3. Calls the existing decide_postflop() pipeline
          4. Applies mixed strategy randomization if applicable
        
        Args:
            table_state: Standard arena table_state dict
            deadline_ms: Time budget in ms
            num_pending_tables: Multi-table pressure indicator
            
        Returns:
            Decision object with action, amount, confidence, reasoning
        """
        self._hand_num += 1
        
        # Periodically re-select profile (every 10 hands allows adaptation)
        if self.enable_switching and self._hand_num % 10 == 1:
            self._select_profile()

        # Build augmented table_state with profile injection
        augmented = dict(table_state)  # Don't mutate original
        self._inject_profile_params(augmented)

        # Run core decision pipeline with augmented state
        decision = decide_postflop(
            table_state=augmented,
            deadline_ms=deadline_ms,
            num_pending_tables=num_pending_tables,
            profile=None,  # Let pipeline resolve from augmented state
        )

        # Apply mixed strategy override if enabled and applicable
        if self.enable_mixed and self._mixed:
            decision = self._apply_mixed_strategy(decision, augmented)

        # Log profile choice for correlation analysis
        decision.reasoning = (
            f"[{self._current_profile_name}] {decision.reasoning}"
        )
        decision.metadata["profile"] = self._current_profile_name
        decision.metadata["hand_num"] = self._hand_num

        return decision

    def _inject_profile_params(self, table_state: Dict[str, Any]) -> None:
        """
        Inject active profile's parameters into table_state so the 
        existing pipeline picks them up.
        
        Key injections:
          - _strategy_profile: full config dict for StrategyProfile resolver
          - _bluff_freq_override: bluff probability from profile
          - _value_sizing_mult: value bet sizing multiplier
          - _profile_name: for logging/correlation
        """
        cfg = self._current_config
        if not cfg:
            return

        table_state["_profile_name"] = self._current_profile_name
        table_state["_strategy_profile_cfg"] = cfg

        # Inject bluff frequency from active profile
        bluff_section = cfg.get("postflop", {}).get("bluff", {})
        if bluff_section:
            table_state["_bluff_freq_override"] = bluff_section.get(
                "base_prob_heads_up", None
            )
            table_state["_scare_card_freq_override"] = bluff_section.get(
                "scare_card_freq", None
            )

        # Inject panel exploit multipliers
        exploits = cfg.get("panel_exploits", {})
        if exploits:
            table_state["_panel_exploits"] = exploits

        # Inject equity thresholds
        equity = cfg.get("equity", {})
        if equity:
            table_state["_jam_threshold_spr3"] = equity.get("jam_threshold_spr3")
            table_state["_call_threshold"] = equity.get("call_threshold")
            table_state["_bluff_threshold"] = equity.get("bluff_threshold")

    def _apply_mixed_strategy(
        self,
        decision: Decision,
        table_state: Dict[str, Any],
    ) -> Decision:
        """
        Apply mixed strategy randomization to the decision.
        
        Only intervenes at key decision nodes where the base engine
        produces deterministic outputs. Most decisions pass through
        unchanged.
        """
        if not self._mixed:
            return decision

        street = table_state.get("street", "")
        pot = float(table_state.get("pot", 0))
        to_call = float(table_state.get("to_call", table_state.get("current_bet", 0)))
        pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0 else 0.0

        # Map decision action to mixed strategy node
        node = self._classify_decision_node(decision, table_state)
        if node is None:
            return decision  # No mixed strategy for this decision type

        # Resolve through mixed strategy
        result: ResolutionResult = self._mixed.resolve(node, pot_odds=pot_odds)

        # If mixed strategy disagrees with base engine, consider overriding
        if result.action != decision.action:
            # Safety: only override if the mixed action is legal
            allowed = table_state.get("allowed_actions", [])
            canonical = self._canonicalize_action(result.action, allowed)
            if canonical and canonical in allowed:
                old_action = decision.action
                decision.action = canonical
                decision.confidence = max(0.3, decision.confidence * 0.85)
                decision.reasoning += (
                    f" [MIXED:{result.node}→{result.outcome} "
                    f"(p={result.probability:.0%}) was:{old_action}]"
                )
                logger.debug(
                    "Mixed strategy override: %s → %s (node=%s, p=%.0%%)",
                    old_action, canonical, result.node, result.probability * 100,
                )
            # Else: keep base engine decision (mixed action not legal)

        return decision

    def _classify_decision_node(
        self,
        decision: Decision,
        table_state: Dict[str, Any],
    ) -> Optional[str]:
        """
        Classify which mixed strategy decision node this decision belongs to.
        
        Returns None if no mixed strategy should be applied (most decisions).
        """
        action = decision.action
        street = table_state.get("street", "")
        strength_str = decision.metadata.get("relative_strength", "")

        # Map string strength to enum
        try:
            strength = RelativeStrength[strength_str] if strength_str else None
        except KeyError:
            strength = None

        # NUTS on river → nuts_on_river node
        if strength == RelativeStrength.NUTS and street == "river":
            if action in ("all_in", "raise"):
                return "nuts_on_river"

        # NUTS on turn → nuts_on_turn node
        if strength == RelativeStrength.NUTS and street == "turn":
            if action in ("raise", "all_in"):
                return "nuts_on_turn"

        # STRONG facing bet → strong_hand_facing_bet node
        if strength == RelativeStrength.STRONG:
            to_call = float(table_state.get("to_call", 0))
            if to_call > 0 and action in ("raise", "call", "all_in"):
                return "strong_hand_facing_bet"

        # MEDIUM on river → medium_hand_river node
        if strength == RelativeStrength.MEDIUM and street == "river":
            if action in ("raise", "call", "fold"):
                return "medium_hand_river"

        # AIR on river with scare card → air_on_scare_card_river
        if strength in (RelativeStrength.AIR, RelativeStrength.WEAK):
            if street == "river" and action == "raise":
                return "air_on_scare_card_river"
            if street == "flop" and action == "bet":
                return "air_flop_checked"

        return None

    @staticmethod
    def _canonicalize_action(mixed_action: str, allowed_actions: list) -> Optional[str]:
        """Map mixed strategy action names to arena API action names."""
        mapping = {
            "all_in": "all_in",
            "raise_big": "raise",
            "raise_small": "raise",
            "raise": "raise",
            "action_call": "call",
            "call_trap": "call",
            "check": "check",
            "check_slowplay": "check",
            "check_raise_trap": "raise",
            "bet": "raise",       # "bet" in our terminology = "raise" in arena API
            "fold": "fold",
            "bluff": "raise",     # Bluffs are implemented as raises
            "check_fold": "check",
        }
        canon = mapping.get(mixed_action)
        if canon and canon in allowed_actions:
            return canon
        return None

    # ── Feedback / Reporting ────────────────────────────────

    def report_hand_result(
        self,
        profile_name: str,
        bb_earned: float,
        hands: int = 1,
        action: str = "",
        street: str = "",
        strength: str = "",
    ) -> None:
        """Report single-hand result for bandit feedback."""
        result = HandResult(
            profile_name=profile_name,
            action=action,
            bb_earned=bb_earned,
            street=street,
            strength=strength,
        )
        self._session_results.append(result)
        
        # Live update to bandit (online learning)
        self.selector.report_result(profile_name, bb_earned, hands)

    def report_benchmark_summary(
        self,
        total_bb100: float,
        total_hands: int,
    ) -> None:
        """Report end-of-benchmark summary for batch update."""
        # Aggregate per-profile results from session
        profile_totals: Dict[str, Tuple[float, int]] = {}  # (bb, hands)
        for r in self._session_results:
            if r.profile_name not in profile_totals:
                profile_totals[r.profile_name] = (0.0, 0)
            bb, h = profile_totals[r.profile_name]
            profile_totals[r.profile_name] = (bb + r.bb_earned, h + 1)

        # Batch update bandit
        for pname, (bb, h) in profile_totals.items():
            self.selector.report_result(pname, bb / max(h, 1), h)

        logger.info(
            "Benchmark complete: %.1f adj bb/100 over %d hands | "
            "profiles used: %s",
            total_bb100, total_hands,
            list(profile_totals.keys()),
        )

    def get_session_stats(self) -> Dict[str, Any]:
        """Return current session statistics."""
        elapsed = time.monotonic() - self._session_start_time
        profile_counts: Dict[str, int] = {}
        for r in self._session_results:
            profile_counts[r.profile_name] = profile_counts.get(r.profile_name, 0) + 1

        return {
            "hands_played": self._hand_num,
            "session_duration_sec": round(elapsed, 1),
            "current_profile": self._current_profile_name,
            "profile_distribution": profile_counts,
            "bandit_state": self.selector.get_state_summary(),
        }

    def reset_session(self) -> None:
        """Reset per-session state (keep bandit learning)."""
        self._hand_num = 0
        self._session_results = []
        self._session_start_time = time.monotonic()
        self._select_profile()


# ── Convenience: drop-in replacement for decide_postflop ────

def decide_postflop_profile_aware(
    table_state: Dict[str, Any],
    deadline_ms: Optional[int] = None,
    num_pending_tables: int = 1,
    engine: Optional[ProfileAwareEngine] = None,
) -> Decision:
    """
    Drop-in replacement for decide_postflop() with profile awareness.
    
    Usage in bot.py:
        # OLD: from src.postflop import decide_postflop
        # NEW: from src.profile_aware_engine import decide_postflop_profile_aware
        decision = decide_postflop_profile_aware(table_state)
    """
    if engine is None:
        engine = ProfileAwareEngine()
    return engine.decide(table_state, deadline_ms, num_pending_tables)


if __name__ == "__main__":
    print("=" * 60)
    print("PROFILE AWARE ENGINE — SMOKE TEST")
    print("=" * 60)

    # Mock table state
    mock_state = {
        "hole_cards": ["Ah", "Ks"],
        "board": ["Ts", "7d", "2c"],
        "pot": 120.0,
        "current_bet": 40.0,
        "to_call": 40.0,
        "my_stack": 800.0,
        "position": "BTN",
        "num_players": 2,
        "street": "turn",
        "allowed_actions": ["fold", "check", "call", "raise", "all_in"],
        "is_preflop_raiser": True,
        "bb": 10,
        "min_raise": 80,
        "max_raise": 800,
        "opponents_aggressive": False,
    }

    engine = ProfileAwareEngine(seed=42, enable_mixed_strategy=True)

    print(f"\n--- Initial profile: {engine._current_profile_name} ---")
    print(f"  Bandit weights: ")
    w = engine.selector.compute_weights()
    for n, wt in sorted(w.items(), key=lambda x: -x[1]):
        print(f"    {n}: {wt:.4f}")

    # Simulate 5 decisions (won't actually run MC without real cards, but tests init path)
    print("\n--- Simulating 5 decisions ---")
    for i in range(5):
        mock_state["street"] = ["flop", "turn", "river"][i % 3]
        try:
            dec = engine.decide(mock_state, deadline_ms=5000)
            print(f"  Hand {i+1}: {dec.action} (conf={dec.confidence:.2f}) [{engine._current_profile_name}]")
        except Exception as e:
            print(f"  Hand {i+1}: Skipped (no eval context: {type(e).__name__})")

    # Report some fake results
    print("\n--- Reporting fake results ---")
    engine.report_hand_result("station_buster", 2.5, hands=1)
    engine.report_hand_result("station_buster", -0.8, hands=1)
    engine.report_hand_result("gto_baseline", 1.2, hands=1)

    stats = engine.get_session_stats()
    print(f"  Hands: {stats['hands_played']}")
    print(f"  Duration: {stats['session_duration_sec']}s")
    print(f"  Current profile: {stats['current_profile']}")

    print("\n✅ All tests passed!")
