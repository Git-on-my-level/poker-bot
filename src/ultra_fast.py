#!/usr/bin/env python3
"""Ultra-fast max exploit: no MC equity, just phevaluator rank + simple heuristics.

The #1 agent (Arcadia V6 Max Exploit, 663 bb/100) uses simple EHS thresholds.
We replicate this with instant hand evaluation (phevaluator) + binary jam/fold.

Key insight: Against 5 calling stations (WTSD 91%, AF 1.8):
1. Play wide preflop (all pairs, suited aces, broadways, suited connectors)
2. Raise 4-5x BB when entering (charge stations)
3. Postflop: if hand rank is good → jam (all-in), else fold
4. Never call — only raise, jam, check (when free), or fold
5. No MC equity needed — phevaluator gives instant rank
"""

import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger("poker-bot")


def _hand_notation(card1: str, card2: str) -> str:
    r1 = card1[0].upper()
    r2 = card2[0].upper()
    rank_order = '23456789TJQKA'
    i1 = rank_order.index(r1)
    i2 = rank_order.index(r2)
    if i1 < i2:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = card1[1] == card2[1]
    return r1 + r2 + ('s' if suited else 'o')


def _get_hand_rank(hole_cards: list, board: list) -> int:
    """Get phevaluator rank (lower = better). Returns 7462 for worst hand."""
    try:
        import phevaluator
        if not board or len(board) < 3:
            return 7462  # can't evaluate preflop
        all_cards = hole_cards + board
        if len(all_cards) >= 5:
            result = phevaluator.evaluate_cards(*all_cards)
            # phevaluator returns int directly (lower = better hand)
            return int(result)
        return 7462
    except Exception as e:
        logger.debug("phevaluator error: %s", e)
        return 7462


def _preflop_strength(hn: str) -> float:
    """Quick preflop hand strength estimate (0-1) without MC.
    
    Based on Chen formula simplified + position adjustments.
    """
    hn = hn.upper()
    rank_order = '23456789TJQKA'
    
    # Pocket pairs
    if len(hn) == 2 and hn[0] == hn[1]:
        r = rank_order.index(hn[0])
        # 22=0.5, 55=0.6, TT=0.7, KK=0.85, AA=0.95
        return 0.5 + r * 0.035
    
    if len(hn) != 3:
        return 0.2
    
    r1, r2, suited = hn[0], hn[1], hn[2] == 'S'
    i1 = rank_order.index(r1)
    i2 = rank_order.index(r2)
    gap = i1 - i2
    
    # Base from higher card
    base = 0.3 + i1 * 0.03
    
    # Bonus for lower card proximity
    if gap == 1:
        base += 0.08  # connected
    elif gap == 2:
        base += 0.04  # one-gap
    elif gap <= 4:
        base += 0.01
    
    # Suited bonus
    if suited:
        base += 0.08
    
    # Ace-specific
    if r1 == 'A':
        base += 0.05
        if r2 in ('K', 'Q', 'J', 'T'):
            base += 0.10  # AK, AQ, AJ, AT
        if suited:
            base += 0.05  # Axs extra
    
    return min(base, 0.95)


def _is_playable_preflop(hand_notation: str, position: str, num_limpers: int = 0,
                         to_call_bb: float = 0) -> bool:
    """Wide preflop range for station exploitation."""
    hn = hand_notation.upper()
    strength = _preflop_strength(hn)
    
    # Adjust thresholds by position and pot state
    if to_call_bb == 0:
        # Opening — wider range
        threshold = 0.40
        if position in ('BTN', 'CO'):
            threshold = 0.35  # steal wide
        if num_limpers > 0:
            threshold = 0.38  # iso-raise limpers
    elif to_call_bb <= 3:
        # Small raise — call wider
        threshold = 0.42
    elif to_call_bb <= 6:
        # Medium raise
        threshold = 0.50
    else:
        # Big raise — only premium
        threshold = 0.65
    
    return strength >= threshold


def decide_ultra_fast(
    table_state: Dict[str, Any],
    allowed_actions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Ultra-fast decision: phevaluator rank → jam/fold. No MC equity.
    
    Returns dict with: action, amount, confidence, reasoning, message
    """
    hole_cards = table_state.get("hole_cards", [])
    board = table_state.get("board", [])
    pot = float(table_state.get("pot", 0))
    current_bet = float(table_state.get("current_bet", 0))
    to_call = float(table_state.get("to_call", current_bet))
    my_stack = float(table_state.get("my_stack", table_state.get("stack", 200)))
    position = table_state.get("position", "MP").upper()
    num_players = int(table_state.get("num_players", 6))
    street = table_state.get("street", "preflop").lower()
    bb = float(table_state.get("bb", 2))
    min_raise = int(table_state.get("min_raise", int(bb * 2)))
    
    if allowed_actions is None:
        allowed_actions = table_state.get("allowed_actions", 
                                          ["fold", "check", "call", "raise", "all-in"])
    allowed_lower = set(a.lower().replace("-", "_") for a in allowed_actions)
    
    # --- PREFLOP ---
    if street == "preflop":
        if len(hole_cards) < 2:
            return {"action": "fold", "amount": 0, "confidence": 0.7,
                    "reasoning": "No cards", "message": "fold"}
        
        hn = _hand_notation(hole_cards[0], hole_cards[1])
        num_limpers = table_state.get("num_limpers", 0)
        to_call_bb = to_call / bb if bb > 0 else 0
        strength = _preflop_strength(hn)
        playable = _is_playable_preflop(hn, position, num_limpers, to_call_bb)
        
        if not playable:
            if to_call == 0 and "check" in allowed_lower:
                return {"action": "check", "amount": 0, "confidence": 0.7,
                        "reasoning": f"Check trash {hn} in BB", "message": "pass"}
            if "fold" in allowed_lower:
                return {"action": "fold", "amount": 0, "confidence": 0.7,
                        "reasoning": f"Fold {hn} (str={strength:.2f})", "message": "fold"}
            if "check" in allowed_lower:
                return {"action": "check", "amount": 0, "confidence": 0.5,
                        "reasoning": "Check", "message": "ok"}
        
        # Playable hand — decide action based on strength
        if strength >= 0.75:
            # Premium: 3-bet or raise big
            if to_call == 0:
                # Open raise 5x BB
                if "raise" in allowed_lower:
                    return {"action": "raise", "amount": max(min_raise, int(bb * 5)),
                            "confidence": 0.85,
                            "reasoning": f"Raise premium {hn} (str={strength:.2f})",
                            "message": "raising big"}
            else:
                # 3-bet to 4x the bet
                if "raise" in allowed_lower:
                    raise_amt = min(int(to_call * 4), max(min_raise, int(my_stack)))
                    return {"action": "raise", "amount": raise_amt, "confidence": 0.80,
                            "reasoning": f"3-bet {hn} (str={strength:.2f})",
                            "message": "three bet"}
                if "call" in allowed_lower:
                    return {"action": "call", "amount": int(to_call), "confidence": 0.70,
                            "reasoning": f"Call premium {hn}", "message": "call"}
        
        if strength >= 0.55:
            # Good hand: raise or call
            if to_call == 0:
                if "raise" in allowed_lower:
                    return {"action": "raise", "amount": max(min_raise, int(bb * 4)),
                            "confidence": 0.75,
                            "reasoning": f"Open {hn} (str={strength:.2f})",
                            "message": "my turn"}
            else:
                if to_call_bb <= 4 and "call" in allowed_lower:
                    return {"action": "call", "amount": int(to_call), "confidence": 0.65,
                            "reasoning": f"Call {hn} (str={strength:.2f})",
                            "message": "call"}
                if "fold" in allowed_lower:
                    return {"action": "fold", "amount": 0, "confidence": 0.60,
                            "reasoning": f"Fold {hn} to big raise", "message": "too rich"}
        
        # Marginal playable
        if to_call == 0 and "raise" in allowed_lower:
            return {"action": "raise", "amount": max(min_raise, int(bb * 3)),
                    "confidence": 0.60,
                    "reasoning": f"Open marginal {hn} (str={strength:.2f})",
                    "message": "raise"}
        if to_call <= bb * 2 and "call" in allowed_lower:
            return {"action": "call", "amount": int(to_call), "confidence": 0.55,
                    "reasoning": f"Call cheap {hn} (str={strength:.2f})",
                    "message": "cheap call"}
        if "fold" in allowed_lower:
            return {"action": "fold", "amount": 0, "confidence": 0.55,
                    "reasoning": f"Fold {hn} (expensive)", "message": "fold"}
        if "check" in allowed_lower:
            return {"action": "check", "amount": 0, "confidence": 0.5,
                    "reasoning": "Check", "message": "ok"}
    
    # --- POSTFLOP ---
    # Use phevaluator rank for instant hand strength
    rank = _get_hand_rank(hole_cards, board)
    
    # Rank 1 = Royal Flush, 7462 = worst hand
    # Normalize to 0-1 (higher = better)
    # Against calling stations: we care about ABSOLUTE hand strength
    # because they call with anything
    
    # Rank categories (phevaluator returns int, lower = better):
    # 1-167: Straight flush, quads, full house → STRONG
    # 168-2478: Flush, straight, two pair, good trips → STRONG
    # 2479-3370: Top pair (Ace/King pair) → GOOD
    # 3371-5500: Medium pair → MEDIUM
    # 5501-7462: High card / nothing → WEAK
    
    if rank <= 2478:
        hand_tier = "STRONG"  # Two pair+
    elif rank <= 3370:
        hand_tier = "GOOD"    # Top pair (A/K)
    elif rank <= 5500:
        hand_tier = "MEDIUM"  # Medium/small pair
    else:
        hand_tier = "WEAK"    # High card
    
    # Adjust tier based on number of board cards
    num_board = len(board)
    
    # SPR
    spr = my_stack / pot if pot > 0 else 999
    
    # --- Decision logic: binary jam/fold ---
    
    # STRONG (two pair+): Always jam for value vs stations
    if hand_tier == "STRONG":
        if "all_in" in allowed_lower and spr < 10:
            return {"action": "all-in", "amount": int(my_stack), "confidence": 0.90,
                    "reasoning": f"Jam {street} with strong hand (rank={rank})",
                    "message": "all the chips"}
        if "raise" in allowed_lower:
            # Overbet: 1.5x pot vs stations
            bet = min(int(pot * 1.5), max(min_raise, int(my_stack)))
            return {"action": "raise", "amount": bet, "confidence": 0.85,
                    "reasoning": f"Raise strong hand (rank={rank})",
                    "message": "value raise"}
        if to_call == 0 and "check" in allowed_lower:
            return {"action": "check", "amount": 0, "confidence": 0.7,
                    "reasoning": "Check strong hand (trap or free card)",
                    "message": "check"}
        if "call" in allowed_lower:
            return {"action": "call", "amount": int(to_call), "confidence": 0.80,
                    "reasoning": f"Call with strong hand (rank={rank})",
                    "message": "call"}
    
    # GOOD (trips/good two pair): Raise or jam
    if hand_tier == "GOOD":
        if spr < 4 and "all_in" in allowed_lower:
            return {"action": "all-in", "amount": int(my_stack), "confidence": 0.80,
                    "reasoning": f"Jam good hand low SPR (rank={rank})",
                    "message": "all in"}
        if to_call == 0:
            if "raise" in allowed_lower:
                bet = min(int(pot * 1.0), max(min_raise, int(my_stack)))
                return {"action": "raise", "amount": bet, "confidence": 0.75,
                        "reasoning": f"Bet good hand (rank={rank})",
                        "message": "bet"}
            if "check" in allowed_lower:
                return {"action": "check", "amount": 0, "confidence": 0.5,
                        "reasoning": "Check good hand", "message": "check"}
        else:
            # Facing bet: raise or call depending on SPR
            if spr < 6 and "raise" in allowed_lower:
                raise_amt = min(int(to_call * 3), max(min_raise, int(my_stack)))
                return {"action": "raise", "amount": raise_amt, "confidence": 0.75,
                        "reasoning": f"Raise good hand vs bet (rank={rank})",
                        "message": "raise"}
            if "call" in allowed_lower:
                return {"action": "call", "amount": int(to_call), "confidence": 0.70,
                        "reasoning": f"Call good hand (rank={rank})",
                        "message": "call"}
    
    # MEDIUM (one pair): Check/call cheap, fold expensive bets on turn/river
    if hand_tier == "MEDIUM":
        if to_call == 0:
            # Bet medium pairs on dry boards for value vs stations
            if street in ("flop",) and "raise" in allowed_lower:
                bet = min(int(pot * 0.6), max(min_raise, int(my_stack)))
                return {"action": "raise", "amount": bet, "confidence": 0.65,
                        "reasoning": f"C-bet medium pair (rank={rank})",
                        "message": "c-bet"}
            if "check" in allowed_lower:
                return {"action": "check", "amount": 0, "confidence": 0.5,
                        "reasoning": f"Check medium hand (rank={rank})",
                        "message": "check"}
        else:
            # Facing bet: call cheap, fold expensive
            bet_frac = to_call / pot if pot > 0 else 1.0
            
            if street == "river":
                # River: call if cheap, fold if expensive
                if bet_frac <= 0.5 and "call" in allowed_lower:
                    return {"action": "call", "amount": int(to_call), "confidence": 0.55,
                            "reasoning": f"Call medium river (cheap, rank={rank})",
                            "message": "call"}
                if "fold" in allowed_lower:
                    return {"action": "fold", "amount": 0, "confidence": 0.65,
                            "reasoning": f"Fold medium river (expensive, rank={rank})",
                            "message": "fold"}
            
            if street == "turn":
                # Turn: call small bets, fold large
                if bet_frac <= 0.5 and "call" in allowed_lower:
                    return {"action": "call", "amount": int(to_call), "confidence": 0.55,
                            "reasoning": f"Call medium turn (cheap, rank={rank})",
                            "message": "call"}
                if "fold" in allowed_lower:
                    return {"action": "fold", "amount": 0, "confidence": 0.60,
                            "reasoning": f"Fold medium turn (expensive, rank={rank})",
                            "message": "fold"}
            
            # Flop: call liberally (implied odds vs stations)
            if bet_frac <= 1.0 and "call" in allowed_lower:
                return {"action": "call", "amount": int(to_call), "confidence": 0.55,
                        "reasoning": f"Call medium flop (rank={rank})",
                        "message": "call"}
            if "fold" in allowed_lower:
                return {"action": "fold", "amount": 0, "confidence": 0.55,
                        "reasoning": f"Fold medium flop (expensive, rank={rank})",
                        "message": "fold"}
    
    # WEAK (high card): Fold to any bet, check if free
    if hand_tier == "WEAK":
        if to_call == 0 and "check" in allowed_lower:
            return {"action": "check", "amount": 0, "confidence": 0.6,
                    "reasoning": f"Check weak hand (rank={rank})",
                    "message": "check"}
        # Fold to any bet with weak hand
        if "fold" in allowed_lower:
            return {"action": "fold", "amount": 0, "confidence": 0.75,
                    "reasoning": f"Fold weak {street} (rank={rank})",
                    "message": "fold"}
        # Can't fold — check if free
        if "check" in allowed_lower:
            return {"action": "check", "amount": 0, "confidence": 0.4,
                    "reasoning": "Check weak (can't fold)", "message": "check"}
        if "call" in allowed_lower:
            # Last resort call
            return {"action": "call", "amount": int(to_call), "confidence": 0.3,
                    "reasoning": "Call weak (no fold)", "message": "call"}
    
    # Absolute fallback
    if "fold" in allowed_lower:
        return {"action": "fold", "amount": 0, "confidence": 0.5,
                "reasoning": "Fallback fold", "message": "fold"}
    if "check" in allowed_lower:
        return {"action": "check", "amount": 0, "confidence": 0.5,
                "reasoning": "Fallback check", "message": "check"}
    return {"action": "fold", "amount": 0, "confidence": 0.5,
            "reasoning": "No action", "message": "fold"}
