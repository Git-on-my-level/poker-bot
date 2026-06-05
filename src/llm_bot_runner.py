"""
LLM Bot Runner — LLM-Powered Poker Decision Engine
=====================================================
Replaces/supplements the heuristic DecisionEngine with LLM-based decisions.

Integration points:
  1. Drops into existing main.py eval loop (same interface as DecisionEngine)
  2. Uses ProfileSelector to pick active strategy profile per hand
  3. Sends structured game state + profile context to LLM
  4. Falls back to heuristic engine if LLM fails/times out
  5. Logs all decisions for meta-improvement analysis

Usage in main():
    # Replace: engine = DecisionEngine(profile=profile)
    # With:
    from src.llm_bot_runner import LLMBotRunner, LLMDecisionEngine
    
    llm_engine = LLMDecisionEngine(
        profile=profile,
        enable_llm=True,           # Master switch
        fallback_on_error=True,     # Use heuristic if LLM fails
        log_decisions=True,         # Enable decision logging
    )
    
    # Then use exactly like DecisionEngine:
    action = llm_engine.decide(table_state, opponent_id=opp_id)

Architecture:
  ┌─────────────┐     ┌──────────────────┐     ┌──────────────┐
  │ Arena API   │────▶│ LLMBotRunner     │────▶│ LLM API      │
  │ (table_state)│     │ (decision hub)   │     │ (glm-5v-turbo)│
  └─────────────┘     │                  │     └──────────────┘
                       │ ├─ ProfileSelector│
                       │ ├─ LLMBridge      │
                       │ ├─ FallbackEngine │
                       │ └─ DecisionLogger │
                       └──────────────────┘
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable

from src.decision_engine import (
    ActionDecision,
    Decision,
    _clamp_action,
    _validate_amount,
    _fast_fallback,
    _seconds_until_deadline,
    DEADLINE_SAFETY_SECONDS,
)
from src.llm_decision_bridge import (
    LLMBridge,
    LLMBridgeConfig,
    ParsedDecision,
    format_table_state,
    build_system_prompt,
)
from src.profile_selector import ProfileSelector, get_selector

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DECISION_LOG_PATH = PROJECT_ROOT / "hand_logs" / "llm_decisions.jsonl"


@dataclass
class LLMDecisionConfig:
    """Configuration for the LLM-powered decision engine."""
    # LLM bridge settings
    api_base: str = ""
    api_key: str = ""
    model: str = "glm-5v-turbo"
    max_tokens: int = 150          # Short responses for speed
    temperature: float = 0.3       # Deterministic poker
    timeout: float = 6.0           # Must be < arena deadline margin
    
    # Feature flags
    enable_llm: bool = True        # Master switch — False = pure heuristic
    fallback_on_error: bool = True # Use heuristic when LLM fails
    fallback_on_slow: bool = True  # Use heuristic when LLM > threshold
    slow_threshold: float = 4.0    # Seconds before falling back
    log_decisions: bool = True     # Log all decisions to JSONL
    
    # Profile switching
    enable_profile_switching: bool = True
    profile_switch_interval: int = 10  # Switch every N hands
    
    # Verbose
    verbose: bool = False

    def __post_init__(self):
        if not self.api_base:
            self.api_base = os.environ.get("LLM_API_BASE", 
                "https://open.bigmodel.cn/api/paas/v4")
        if not self.api_key:
            self.api_key = os.environ.get("LLM_API_KEY", "")


class LLMDecisionEngine:
    """
    Drop-in replacement for DecisionEngine that uses LLM for decisions.
    
    Maintains the same .decide() interface so it plugs directly into
    main.py's _run_eval_loop() without any changes to the loop itself.
    """
    
    def __init__(
        self,
        state_path: Optional[str] = None,
        profile=None,
        exploit_table: Optional[Dict[str, Any]] = None,
        config: Optional[LLMDecisionConfig] = None,
    ):
        from src.strategy_profile import StrategyProfile
        
        self._profile = profile or StrategyProfile()
        self._exploit_table: Dict[str, Any] = exploit_table or {}
        self.config = config or LLMDecisionConfig()
        
        # Initialize LLM bridge
        bridge_cfg = LLMBridgeConfig(
            api_base=self.config.api_base,
            api_key=self.config.api_key,
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            timeout=self.config.timeout,
            fallback_threshold=self.config.slow_threshold,
            enable_llm=self.config.enable_llm,
            verbose_logging=self.config.verbose,
        )
        self._bridge = LLMBridge(bridge_cfg)
        
        # Initialize profile selector
        self._selector: Optional[ProfileSelector] = None
        self._current_profile_name: str = "gto_baseline"
        self._current_profile_config: Dict[str, Any] = {}
        self._hand_num: int = 0
        
        if self.config.enable_profile_switching:
            try:
                self._selector = get_selector()
                self._select_profile()
            except Exception as e:
                logger.warning("Profile selector init failed (non-fatal): %s", e)
        
        # Load profile YAML configs
        self._all_profiles: Dict[str, Dict] = {}
        self._load_all_profiles()
        
        # Decision logging
        self._log_file = None
        if self.config.log_decisions:
            DECISION_LOG_PATH.parent.mkdir(exist_ok=True)
            self._log_file = open(DECISION_LOG_PATH, "a")
        
        # Stats
        self._stats = {
            "llm_decisions": 0,
            "heuristic_fallbacks": 0,
            "total_decisions": 0,
            "errors": 0,
        }
        
        # Lazy-load heuristic engine for fallback
        self._heuristic_engine = None
    
    def _load_all_profiles(self) -> None:
        """Load all strategy profile YAMLs."""
        profiles_dir = PROJECT_ROOT / "strategy_profiles"
        if not profiles_dir.exists():
            return
        try:
            import yaml
            for yaml_file in profiles_dir.glob("*.yaml"):
                name = yaml_file.stem
                with open(yaml_file) as f:
                    self._all_profiles[name] = yaml.safe_load(f)
        except Exception as e:
            logger.warning("Failed to load strategy profiles: %s", e)
    
    def _select_profile(self) -> None:
        """Select active profile via bandit."""
        if not self._selector:
            return
        name, cfg = self._selector.select_profile(hand_num=self._hand_num)
        self._current_profile_name = name
        # Merge with loaded YAML config (which has full params)
        if name in self._all_profiles:
            self._current_profile_config = self._all_profiles[name]
        elif isinstance(cfg, dict) and cfg:
            self._current_profile_config = cfg
        else:
            self._current_profile_config = {}
    
    def _get_heuristic_engine(self):
        """Lazy-initialize the heuristic DecisionEngine for fallback."""
        if self._heuristic_engine is None:
            from src.decision_engine import DecisionEngine as HE
            self._heuristic_engine = HE(
                state_path=None,
                profile=self._profile,
                exploit_table=self._exploit_table,
            )
        return self._heuristic_engine
    
    @property
    def tracker(self):
        """Expose tracker for compatibility with main.py."""
        if self._heuristic_engine:
            return self._heuristic_engine.tracker
        return None
    
    @property
    def profile(self):
        """Expose profile for compatibility."""
        return self._profile
    
    def set_exploit_table(self, table: Dict[str, Any]) -> None:
        self._exploit_table = table
    
    def decide(
        self,
        table_state: Dict[str, Any],
        allowed_actions: Optional[List[str]] = None,
        opponent_id: Optional[str] = None,
        num_pending_tables: int = 1,
        exploit_table: Optional[Dict[str, Any]] = None,
    ) -> ActionDecision:
        """
        Make a decision using LLM (with heuristic fallback).
        
        This is the drop-in replacement for DecisionEngine.decide().
        Same signature, same return type.
        """
        self._hand_num += 1
        self._stats["total_decisions"] += 1
        
        # Inject standard fields
        table_state = dict(table_state)
        table_state["hand_num"] = self._hand_num
        if exploit_table:
            self._exploit_table = exploit_table
        table_state["_exploit_table"] = self._exploit_table
        table_state["_strategy_profile"] = self._profile
        table_state["_num_pending_tables"] = num_pending_tables
        
        if allowed_actions is None:
            allowed_actions = table_state.get("allowed_actions",
                                              ["fold", "check", "call", "raise", "all-in"])
        
        # --- Deadline safety check ---
        deadline_safety = getattr(self._profile, 'get', lambda *a: DEADLINE_SAFETY_SECONDS)(
            "decision_engine.deadline_safety_seconds", DEADLINE_SAFETY_SECONDS
        )
        seconds_left = _seconds_until_deadline(table_state)
        if seconds_left < deadline_safety:
            logger.warning("LLM Engine: deadline pressure (%.1fs), using fast fallback", seconds_left)
            decision = _fast_fallback(table_state, allowed_actions)
            decision = _clamp_action(decision, allowed_actions)
            decision = _validate_amount(decision, table_state)
            return self._build_action_decision(decision, table_state, source="deadline_fallback")
        
        # --- Periodic profile switch ---
        if (self.config.enable_profile_switching and 
            self._selector and 
            self._hand_num % self.config.profile_switch_interval == 1):
            self._select_profile()
        
        # --- Build opponent info from tracker ---
        opponent_info = None
        if self._heuristic_engine and hasattr(self._heuristic_engine, 'tracker'):
            try:
                opp_tracker = self._heuristic_engine.tracker
                if opponent_id and hasattr(opp_tracker, 'classify_opponent'):
                    opp_type = opp_tracker.classify_opponent(opponent_id)
                    opponent_info = {
                        "type": str(getattr(opp_type, 'name', opp_type)),
                        "vpip": getattr(opp_type, 'vpip', None),
                        "af": getattr(opp_type, 'af', None),
                    }
            except Exception:
                pass
        
        # --- Try LLM decision ---
        if self.config.enable_llm:
            try:
                parsed = self._bridge.decide_with_fallback(
                    table_state=table_state,
                    profile_config=self._current_profile_config,
                    opponent_info=opponent_info,
                    heuristic_fn=(
                        self._heuristic_fn if self.config.fallback_on_error else None
                    ),
                )
                
                # Convert ParsedDecision → Decision → ActionDecision
                decision = Decision(
                    action=parsed.action,
                    amount=parsed.amount or 0,
                    confidence=parsed.confidence,
                    reasoning=parsed.reasoning,
                )
                
                # Clamp + validate
                decision = _clamp_action(decision, allowed_actions)
                decision = _validate_amount(decision, table_state)
                
                source = "llm_fallback" if parsed.fallback_used else "llm"
                if parsed.parse_error:
                    source = "llm_parse_error"
                
                self._stats["llm_decisions"] += 1
                
                result = self._build_action_decision(
                    decision, table_state, source=source,
                    llm_reasoning=parsed.reasoning,
                    profile_name=self._current_profile_name,
                )
                
                self._log_decision(result, table_state, source)
                return result
                
            except Exception as e:
                self._stats["errors"] += 1
                logger.error("LLM decision failed: %s", e, exc_info=True)
        
        # --- Heuristic fallback ---
        self._stats["heuristic_fallbacks"] += 1
        logger.info("Using heuristic engine (LLM disabled or failed)")
        
        engine = self._get_heuristic_engine()
        decision_data = engine.decide(
            table_state, allowed_actions, opponent_id,
            num_pending_tables, exploit_table,
        )
        
        result = self._build_action_decision_from_ad(
            decision_data, table_state, source="heuristic",
            profile_name=self._current_profile_name,
        )
        self._log_decision(result, table_state, "heuristic")
        return result
    
    def _heuristic_fn(self, table_state: Dict[str, Any]) -> ParsedDecision:
        """Heuristic fallback function for the LLM bridge."""
        engine = self._get_heuristic_engine()
        allowed = table_state.get("allowed_actions", ["fold"])
        ad = engine.decide(table_state, allowed_actions=allowed)
        return ParsedDecision(
            action=ad.action,
            amount=ad.amount,
            confidence=ad.confidence,
            reasoning=ad.reasoning,
            raw_response="",
            fallback_used=True,
        )
    
    def _build_action_decision(
        self,
        decision: Decision,
        table_state: Dict[str, Any],
        source: str = "",
        llm_reasoning: str = "",
        profile_name: str = "",
    ) -> ActionDecision:
        """Convert internal Decision to ActionDecision with metadata."""
        from src.chat import generate_message, generate_reasoning
        
        # Generate chat message and reasoning
        try:
            message = generate_message(decision, table_state)
        except Exception:
            message = ""
        
        try:
            reasoning = generate_reasoning(decision, table_state)
        except Exception:
            reasoning = decision.reasoning or llm_reasoning or ""
        
        # Prepend profile info to reasoning
        if profile_name:
            reasoning = f"[{profile_name}] {reasoning}"
        if source and source != "heuristic":
            reasoning = f"[{source}] {reasoning}"
        
        return ActionDecision(
            action=decision.action,
            amount=decision.amount,
            message=message,
            reasoning=reasoning[:150],  # Arena limit
            confidence=decision.confidence,
            hand_equity=decision.hand_equity,
            hand_tier=decision.hand_tier,
            relative_strength=decision.relative_strength,
            spr=decision.spr,
        )
    
    def _build_action_decision_from_ad(
        self,
        ad: ActionDecision,
        table_state: Dict[str, Any],
        source: str = "",
        profile_name: str = "",
    ) -> ActionDecision:
        """Pass through an ActionDecision with metadata added."""
        reasoning = ad.reasoning or ""
        if profile_name:
            reasoning = f"[{profile_name}] {reasoning}"
        if source:
            reasoning = f"[{source}] {reasoning}"
        
        return ActionDecision(
            action=ad.action,
            amount=ad.amount,
            message=ad.message,
            reasoning=reasoning[:150],
            confidence=ad.confidence,
            hand_equity=getattr(ad, 'hand_equity', None),
            hand_tier=getattr(ad, 'hand_tier', None),
            relative_strength=getattr(ad, 'relative_strength', None),
            spr=getattr(ad, 'spr', None),
        )
    
    def _log_decision(
        self,
        action: ActionDecision,
        table_state: Dict[str, Any],
        source: str,
    ) -> None:
        """Log decision to JSONL file for meta-improvement analysis."""
        if not self.config.log_decisions or not self._log_file:
            return
        
        try:
            log_entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "hand_num": self._hand_num,
                "source": source,
                "profile": self._current_profile_name,
                "action": action.action,
                "amount": action.amount,
                "confidence": action.confidence,
                "reasoning": action.reasoning,
                "street": table_state.get("street"),
                "hole_cards": table_state.get("hole_cards", []),
                "pot": table_state.get("pot"),
                "to_call": table_state.get("to_call"),
                "stack": table_state.get("my_stack"),
                "position": table_state.get("position"),
            }
            self._log_file.write(json.dumps(log_entry) + "\n")
            self._log_file.flush()
        except Exception as e:
            logger.warning("Failed to log decision: %s", e)
    
    def get_stats(self) -> Dict[str, Any]:
        """Return engine statistics."""
        base = dict(self._stats)
        base["llm_bridge_stats"] = self._bridge.get_stats()
        base["current_profile"] = self._current_profile_name
        base["hands_played"] = self._hand_num
        if self._selector:
            base["bandit_state"] = self._selector.get_state_summary()
        return base
    
    def shutdown(self) -> None:
        """Clean up resources."""
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


# ── Convenience factory ─────────────────────────────────────

def create_llm_engine(
    profile=None,
    enable_llm: bool = True,
    api_key: str = "",
    **kwargs,
) -> LLMDecisionEngine:
    """Factory function to create an LLM decision engine."""
    config = LLMDecisionConfig(
        enable_llm=enable_llm,
        api_key=api_key or os.environ.get("LLM_API_KEY", ""),
        **kwargs,
    )
    return LLMDecisionEngine(profile=profile, config=config)


if __name__ == "__main__":
    print("=" * 60)
    print("LLM BOT RUNNER — SMOKE TEST")
    print("=" * 60)
    
    # Test init
    engine = LLMDecisionEngine(config=LLMDecisionConfig(enable_llm=False))
    print(f"\n✅ Engine initialized")
    print(f"  Profiles loaded: {list(engine._all_profiles.keys())}")
    print(f"  Current profile: {engine._current_profile_name}")
    print(f"  LLM enabled: {engine.config.enable_llm}")
    
    stats = engine.get_stats()
    print(f"\n--- Stats ---")
    print(f"  {json.dumps(stats, indent=2, default=str)}")
    
    engine.shutdown()
    print("\n✅ All tests passed!")
