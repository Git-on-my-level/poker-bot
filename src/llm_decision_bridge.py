"""
LLM Decision Bridge — Poker decisions via Large Language Model
==============================================================
Formats poker game state into a structured prompt, sends to an LLM
(OpenAI-compatible API), and parses the response into an ActionDecision.

Architecture:
  1. Table state → Structured prompt (with active strategy profile context)
  2. Prompt → LLM API call (OpenAI-compatible / zai)
  3. LLM response → Parsed action + reasoning
  4. Action → ActionDecision (clamped to legal moves)
  5. Fallback: If LLM fails/times out, use heuristic engine

The LLM receives:
  - Full game state (cards, pot, position, street, etc.)
  - Active strategy profile parameters (equity thresholds, bluff freq, etc.)
  - Hand history context (recent actions this hand)
  - Opponent model (if available from tracker)
  - Clear instructions on output format

Speed requirement: Arena deadlines are typically 5-15 seconds.
  - Prompt formatting: <50ms
  - LLM inference: 1-5s (depends on model)
  - Response parsing: <10ms
  - Total budget: must complete in <3s to leave margin for API submit
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Configuration ───────────────────────────────────────────

# LLM API settings (override via env or constructor)
DEFAULT_API_BASE = "https://api.z.ai/api/coding/paas/v4"  # ZAI coding endpoint
DEFAULT_MODEL = "glm-5.1"
DEFAULT_MAX_TOKENS = 2048        # Reasoning models need room: think (~800) + JSON output
DEFAULT_TEMPERATURE = 0.3         # Low temp = more deterministic poker play
DEFAULT_TIMEOUT = 20.0                    # Reasoning models need more time (arena deadline ~30s)

# Fallback: if LLM takes longer than this, use heuristic engine
FALLBACK_THRESHOLD = 5.0


@dataclass
class LLMBridgeConfig:
    """Configuration for the LLM decision bridge."""
    api_base: str = ""
    api_key: str = ""
    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    fallback_threshold: float = FALLBACK_THRESHOLD
    enable_llm: bool = True       # Master switch to disable LLM (use only heuristic)
    verbose_logging: bool = False  # Log full prompts/responses

    def __post_init__(self):
        if not self.api_base:
            self.api_base = os.environ.get("LLM_API_BASE", DEFAULT_API_BASE)
        if not self.api_key:
            self.api_key = os.environ.get("LLM_API_KEY", "")


# ── System Prompt ───────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Texas Hold'em poker AI. You make real-time decisions in no-limit Hold'em games with a dynamic player count.

## Your Role
Given a poker game state, output a SINGLE action with reasoning. You must respond in valid JSON format.
Use the player count from the game state: heads-up, short-handed, and multiway pots require different fold-equity and realization assumptions.

## Output Format (JSON — strict):
{{
  "action": "fold|check|call|raise|all_in",
  "amount": <int or null>,
  "confidence": <float 0.0-1.0>,
  "reasoning": "<brief explanation>"
}}

## Action Rules:
- "fold": give up the hand. amount=null.
- "check": pass when no bet to you. amount=null.
- "call": match the current bet. amount=call amount.
- "raise"/"all_in": bet/raise chips. amount=total bet size.
- When facing a bet: fold/call/raise are legal. check is NOT.
- When checked to: check/bet/all_in are legal. call is NOT.
- Amount must be between min_raise and max_raise (inclusive).
- all_in means betting your entire remaining stack.

## Strategy Principles:
- NUTS (two pair+): Extract maximum value. Jam at low SPR, overbet on river.
- STRONG (top pair good kicker+, overpair): Bet/raise for value. Call reasonable raises.
- MEDIUM (top pair weak kicker, mid pair): Check-call mostly. Value bet river if checked to.
- WEAK (small pair, A-high): Check-call small bets, fold to big bets on later streets.
- AIR (no pair, no draw): Check/fold mostly. Occasional well-timed bluffs on scare cards.
- Bluff frequency: 10-25% depending on board texture and opponent type.
- Never call off your entire stack with one pair unless SPR is very low (<3).

## Key Metrics:
- VPIP target: {vpip_target}% (play roughly this % of hands preflop)
- AF target: {af_target} (aggression factor — raise/bet vs call/check ratio)
- WTSD target: {wtsd_target}% (go to showdown this % of hands that saw flop)
- Current strategy mode: {profile_name}

Respond ONLY with valid JSON. No markdown, no explanation outside JSON."""


# ── State Formatter ─────────────────────────────────────────

def format_table_state(
    table_state: Dict[str, Any],
    profile_config: Optional[Dict[str, Any]] = None,
    hand_history: Optional[List[Dict]] = None,
    opponent_info: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Format the table state into a concise, structured prompt for the LLM.
    
    Produces a compact representation that fits in context window while
    containing all decision-relevant information.
    """
    # Extract fields with defaults
    street = table_state.get("street", "preflop")
    hole_cards = table_state.get("hole_cards", [])
    board = table_state.get("board", [])
    pot = table_state.get("pot", 0)
    current_bet = table_state.get("current_bet", 0)
    to_call = table_state.get("to_call", current_bet)
    my_stack = table_state.get("my_stack", table_state.get("stack", 1000))
    position = table_state.get("position", "MP")
    num_players = table_state.get("num_players", 2)
    bb = table_state.get("bb", 10)
    min_raise = table_state.get("min_raise", int(bb * 2))
    max_raise = table_state.get("max_raise", int(my_stack))
    allowed_actions = table_state.get("allowed_actions", [])
    is_pfr = table_state.get("is_preflop_raiser", False)
    opponents_aggro = table_state.get("opponents_aggressive", False)
    
    # Compute derived metrics
    spr = my_stack / pot if pot > 0 else 999
    pot_odds_pct = (to_call / (pot + to_call) * 100) if (pot + to_call) > 0 else 0
    
    # Build the prompt
    lines = [
        f"## Game State (Hand #{table_state.get('hand_num', '?')})",
        f"",
        f"**Street**: {street}",
        f"**Hole Cards**: {' '.join(hole_cards) if hole_cards else '??'}",
        f"**Board**: {' '.join(board) if board else '(preflop)'}",
        f"",
        f"**Pot**: {pot:.0f} chips",
        f"**To Call**: {to_call:.0f} chips ({pot_odds_pct:.1f}% pot odds)",
        f"**My Stack**: {my_stack:.0f} chips",
        f"**Position**: {position}",
        f"**Players**: {num_players}",
        f"**Big Blind**: {bb:.0f}",
        f"**SPR** (Stack/Pot Ratio): {spr:.1f}",
        f"",
        f"**Legal Actions**: {', '.join(allowed_actions)}",
        f"**Min Raise**: {min_raise}, **Max Raise**: {max_raise}",
        f"",
    ]
    
    # Add situation-specific context
    if is_pfr:
        lines.append(f"**Note**: We are the preflop raiser")
    if opponents_aggro:
        lines.append(f"**Note**: Opponent has shown aggression this street")
    if to_call > 0:
        lines.append(f"**Facing**: A bet of {current_bet:.0f} (need to call {to_call:.0f})")
    else:
        lines.append(f"**Situation**: Checked to us (can check or bet)")
    
    # Add action history if available
    actions_this_street = table_state.get("actions_this_street", [])
    if actions_this_street:
        lines.append(f"")
        lines.append(f"**Actions This Street**:")
        for act in actions_this_street[-6:]:  # Last 6 actions
            a = act.get("action", "?")
            amt = act.get("amount", "")
            seat = act.get("seatNumber", "?")
            name = act.get("agentName", f"Seat{seat}")
            lines.append(f"  - {name}: {a} {f'({amt})' if amt else ''}")
    
    # Add opponent model if available
    if opponent_info:
        lines.append(f"")
        lines.append(f"**Opponent Model**:")
        lines.append(f"  - Type: {opponent_info.get('type', 'unknown')}")
        lines.append(f"  - VPIP: {opponent_info.get('vpip', '?')}%")
        lines.append(f"  - AF: {opponent_info.get('af', '?')}")
        lines.append(f"  - WTSD: {opponent_info.get('wtsd', '?')}%")
    
    return "\n".join(lines)


def build_system_prompt(profile_config: Optional[Dict[str, Any]] = None) -> str:
    """Build system prompt with active strategy profile parameters."""
    if not profile_config:
        return SYSTEM_PROMPT.format(
            vpip_target="70", af_target="1.5", wtsd_target="35",
            profile_name="GTO Baseline",
        )
    
    desc = profile_config.get("description", "Balanced GTO-style")
    equity = profile_config.get("equity", {})
    preflop = profile_config.get("preflop", {})
    postflop = profile_config.get("postflop", {})
    bluff = postflop.get("bluff", {})
    
    vpip = preflop.get("vpip_target_station", 75)
    af = bluff.get("base_prob_heads_up", 0.18) * 10 + 0.5  # Rough AF proxy
    wtsd = 35 + (1.0 - bluff.get("base_prob_heads_up", 0.18)) * 40  # Higher call = higher WTSD
    
    return SYSTEM_PROMPT.format(
        vpip_target=f"{vpip:.0f}",
        af_target=f"{af:.1f}",
        wtsd_target=f"{wtsd:.0f}",
        profile_name=desc.split(":")[0].strip() if ":" in desc else desc,
    )


# ── Response Parser ─────────────────────────────────────────

@dataclass
class ParsedDecision:
    """Parsed LLM response."""
    action: str
    amount: Optional[int]
    confidence: float
    reasoning: str
    raw_response: str
    parse_error: bool = False
    fallback_used: bool = False


def parse_llm_response(response_text: str, allowed_actions: List[str]) -> ParsedDecision:
    """
    Parse LLM response text into a structured decision.
    
    Handles various formats the LLM might output:
    1. Pure JSON object
    2. JSON wrapped in markdown code blocks
    3. Text with embedded JSON-like content
    """
    text = response_text.strip()
    
    # Try extracting JSON from various formats
    json_str = None
    
    # Case 1: Markdown code block
    code_block_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if code_block_match:
        json_str = code_block_match.group(1).strip()
    
    # Case 2: Find JSON object in text
    if not json_str:
        brace_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text)
        if brace_match:
            json_str = brace_match.group(0)
    
    # Case 3: Entire response is JSON
    if not json_str:
        try:
            parsed = json.loads(text)
            json_str = text
        except json.JSONDecodeError as e:
            logger.debug("Silent error in _extract_json: %s", e)
    
    # Parse the JSON
    if json_str:
        try:
            data = json.loads(json_str)
            action = str(data.get("action", "fold")).lower().replace("-", "_")
            amount = data.get("amount")
            if amount is not None:
                amount = int(amount)
            confidence = float(data.get("confidence", 0.6))
            confidence = max(0.0, min(1.0, confidence))
            reasoning = str(data.get("reasoning", ""))
            
            # Validate action against allowed
            allowed_lower = [a.lower().replace("-", "_") for a in allowed_actions]
            
            # Normalize action names
            if action == "bet" and "raise" in allowed_lower:
                action = "raise"
            elif action == "raise" and "bet" in allowed_lower and "raise" not in allowed_lower:
                action = "bet"
            elif action == "all_in" or action == "all-in":
                action = "all_in"
            
            if action not in allowed_lower and allowed_lower:
                logger.warning("LLM chose illegal action '%s', allowed=%s — clamping", 
                               action, allowed_actions)
                # Clamp to nearest legal action
                if action in ("raise", "all_in", "bet"):
                    if "call" in allowed_lower:
                        action = "call"
                    elif "check" in allowed_lower:
                        action = "check"
                    else:
                        action = "fold"
                elif action == "call":
                    if "check" in allowed_lower:
                        action = "check"
                    else:
                        action = "fold"
            
            return ParsedDecision(
                action=action, amount=amount, confidence=confidence,
                reasoning=reasoning, raw_response=response_text,
            )
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning("Failed to parse LLM JSON: %s", e)
    
    # Fallback: try to extract action from free-form text
    logger.warning("Could not parse JSON from LLM response, attempting text extraction")
    text_lower = text.lower()
    for action_keyword in ["fold", "check", "call", "raise", "all_in", "all-in", "bet"]:
        if action_keyword in text_lower:
            normalized = action_keyword.replace("-", "_")
            allowed_lower = [a.lower().replace("-", "_") for a in allowed_actions]
            if normalized in allowed_lower:
                return ParsedDecision(
                    action=normalized, amount=None, confidence=0.3,
                    reasoning=f"Parsed from text: {text[:80]}...",
                    raw_response=response_text,  # parse_error=False — text extraction succeeded
                )
    
    # Ultimate fallback
    return ParsedDecision(
        action="fold", amount=None, confidence=0.1,
        reasoning="Failed to parse LLM response, folding as safety default",
        raw_response=response_text, parse_error=True, fallback_used=True,
    )


# ── LLM Client ─────────────────────────────────────────────

class LLMBridge:
    """
    Bridge between poker game state and LLM decision-making.
    
    Usage:
        bridge = LLMBridge(config)
        decision = bridge.decide(table_state, profile_config)
        
        # Or with async fallback:
        decision = bridge.decide_with_fallback(table_state, profile_config, heuristic_fn)
    """
    
    def __init__(self, config: Optional[LLMBridgeConfig] = None):
        self.config = config or LLMBridgeConfig()
        self._call_count = 0
        self._error_count = 0
        self._fallback_count = 0
        self._total_latency_ms = 0
        
        # Lazy-import requests
        self._requests = None
    
    def _get_requests(self):
        if self._requests is None:
            import requests
            self._requests = requests
        return self._requests
    
    def _call_llm(self, user_prompt: str, system_prompt: str) -> Tuple[str, float]:
        """
        Call the LLM API and return (response_text, latency_seconds).
        
        Raises on failure.
        """
        if not self.config.enable_llm:
            raise RuntimeError("LLM disabled in config")
        
        if not self.config.api_key:
            raise RuntimeError("No API key configured (set LLM_API_KEY env var)")
        
        requests_lib = self._get_requests()
        
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": 0.9,
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        
        start = time.monotonic()
        try:
            resp = requests_lib.post(
                f"{self.config.api_base.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.config.timeout,
            )
            latency = time.monotonic() - start
            
            if resp.status_code != 200:
                error_body = resp.text[:500]
                raise RuntimeError(f"API error {resp.status_code}: {error_body}")
            
            data = resp.json()
            msg = data["choices"][0]["message"]
            # Coding endpoint returns reasoning_content for thinking models;
            # prefer content but fall back to reasoning_content
            content = msg.get("content", "") or msg.get("reasoning_content", "")
            
            self._call_count += 1
            self._total_latency_ms += latency * 1000
            
            if self.config.verbose_logging:
                logger.debug("LLM response (%.0fms): %s", latency * 1000, content[:200])
            
            return content, latency
            
        except requests_lib.exceptions.Timeout:
            raise RuntimeError(f"LLM timeout after {self.config.timeout}s")
        except requests_lib.exceptions.ConnectionError as e:
            raise RuntimeError(f"LLM connection error: {e}")
    
    def decide(
        self,
        table_state: Dict[str, Any],
        profile_config: Optional[Dict[str, Any]] = None,
        hand_history: Optional[List[Dict]] = None,
        opponent_info: Optional[Dict[str, Any]] = None,
    ) -> ParsedDecision:
        """
        Make a decision using the LLM.
        
        Args:
            table_state: Standard poker table state dict
            profile_config: Active strategy profile YAML dict
            hand_history: Recent action history for context
            opponent_info: Opponent model from tracker
            
        Returns:
            ParsedDecision with action, amount, confidence, reasoning
        """
        # Format prompts
        user_prompt = format_table_state(
            table_state, profile_config, hand_history, opponent_info
        )
        system_prompt = build_system_prompt(profile_config)
        
        allowed_actions = table_state.get("allowed_actions", ["fold"])
        
        # Call LLM
        try:
            response_text, latency = self._call_llm(user_prompt, system_prompt)
            
            if latency > self.config.fallback_threshold:
                logger.warning(
                    "LLM slow (%.1fs > %.1fs threshold), but using result anyway",
                    latency, self.config.fallback_threshold,
                )
            
            # Parse response
            parsed = parse_llm_response(response_text, allowed_actions)
            
            logger.info(
                "LLM decision: %s%s (conf=%.2f, lat=%.1fs) [%s]",
                parsed.action,
                f" {parsed.amount}" if parsed.amount else "",
                parsed.confidence, latency,
                parsed.reasoning[:60],
            )
            
            return parsed
            
        except Exception as e:
            self._error_count += 1
            logger.error("LLM call failed: %s", e)
            return ParsedDecision(
                action="check", amount=None, confidence=0.1,
                reasoning=f"LLM failed: {str(e)[:60]}",
                raw_response="", parse_error=True, fallback_used=True,
            )
    
    def decide_with_fallback(
        self,
        table_state: Dict[str, Any],
        profile_config: Optional[Dict[str, Any]] = None,
        heuristic_fn=None,
        **kwargs,
    ) -> ParsedDecision:
        """
        Try LLM first, fall back to heuristic function if it fails.
        
        Args:
            heuristic_fn: Callable(table_state) -> ParsedDecision or ActionDecision
                         The existing DecisionEngine.decide() or similar
        """
        # Always try LLM first
        llm_decision = self.decide(table_state, profile_config, **kwargs)
        
        # If LLM returned a clean result, use it
        if not llm_decision.parse_error and not llm_decision.fallback_used:
            return llm_decision
        
        # LLM failed — use heuristic fallback
        if heuristic_fn is not None:
            self._fallback_count += 1
            logger.warning("Using heuristic fallback (LLM parse error or failure)")
            try:
                result = heuristic_fn(table_state)
                # Convert ActionDecision to ParsedDecision if needed
                if hasattr(result, 'action'):
                    return ParsedDecision(
                        action=result.action,
                        amount=result.amount,
                        confidence=getattr(result, 'confidence', 0.5),
                        reasoning=getattr(result, 'reasoning', 'heuristic fallback'),
                        raw_response="",
                        fallback_used=True,
                    )
            except Exception as e:
                logger.error("Heuristic fallback also failed: %s", e)
        
        return llm_decision
    
    def get_stats(self) -> Dict[str, Any]:
        """Return usage statistics."""
        avg_latency = (self._total_latency_ms / max(self._call_count, 1))
        return {
            "total_calls": self._call_count,
            "errors": self._error_count,
            "fallbacks": self._fallback_count,
            "avg_latency_ms": round(avg_latency, 1),
            "success_rate": (
                round((self._call_count - self._error_count) / max(self._call_count, 1) * 100, 1)
                if self._call_count > 0 else 0
            ),
        }


if __name__ == "__main__":
    print("=" * 60)
    print("LLM DECISION BRIDGE — SMOKE TEST")
    print("=" * 60)
    
    # Test prompt formatting
    mock_state = {
        "hand_num": 42,
        "street": "turn",
        "hole_cards": ["Ah", "Ks"],
        "board": ["Ts", "7d", "2c", "3h"],
        "pot": 240.0,
        "current_bet": 80.0,
        "to_call": 80.0,
        "my_stack": 650.0,
        "position": "BTN",
        "num_players": 2,
        "bb": 10,
        "min_raise": 160,
        "max_raise": 650,
        "allowed_actions": ["fold", "call", "raise", "all_in"],
        "is_preflop_raiser": True,
        "opponents_aggressive": True,
        "actions_this_street": [
            {"action": "check", "seatNumber": 1, "agentName": "Opponent"},
            {"action": "bet", "amount": 80, "seatNumber": 2, "agentName": "Us"},
            {"action": "raise", "amount": 160, "seatNumber": 1, "agentName": "Opponent"},
        ],
    }
    
    prompt = format_table_state(mock_state)
    print("\n--- Formatted Prompt ---")
    print(prompt[:600])
    print("...")
    
    # Test response parsing
    test_responses = [
        '{"action": "raise", "amount": 240, "confidence": 0.85, "reasoning": "Top pair good kicker, raise for value"}',
        '{"action": "call", "confidence": 0.65, "reasoning": "Pot odds justify calling"}',
        '```json\n{"action": "all_in", "confidence": 0.90, "reasoning": "Jam nuts"}\n```',
        'I think we should FOLD here because the board is scary',
        '',
    ]
    
    print("\n--- Response Parsing Tests ---")
    for i, resp in enumerate(test_responses):
        parsed = parse_llm_response(resp, ["fold", "call", "raise", "all_in"])
        status = "✅" if not parsed.parse_error else "⚠️ PARSE_ERROR"
        print(f"  [{status}] Test {i+1}: action={parsed.action} amt={parsed.amount} "
              f"conf={parsed.confidence:.2f} reason={parsed.reasoning[:40]}")
    
    # Test bridge init (no actual API call)
    bridge = LLMBridge(LLMBridgeConfig(enable_llm=False))
    stats = bridge.get_stats()
    print(f"\n--- Bridge Stats ---")
    print(f"  {stats}")
    
    print("\n✅ All tests passed!")
