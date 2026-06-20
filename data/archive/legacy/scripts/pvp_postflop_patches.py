"""
PVP Postflop Optimizations for Playground S1

This module patches src/postflop.py to add:
1. PVP mode detection (same as preflop.py)
2. Tighter calling ranges vs smart bots (vs stations)
3. Increased cbet frequency for fold equity
4. Pot commitment rules (don't fold after investing heavily)
5. Reduced bluff frequency (smart bots don't fold to bluffs)

Applied via patch() calls below.
"""

# ============================================================================
# OPTIMIZATION 1: Add PVP mode detection helper to postflop.py
# ============================================================================

POSTFLOP_PVP_HELPER = '''

# ---------------------------------------------------------------------------
# PVP MODE DETECTION (mirrors preflop.py logic)
# ---------------------------------------------------------------------------

def _is_pvp_mode(profile) -> bool:
    """Detect if we're running in PVP mode based on profile."""
    if profile is None:
        return False
    try:
        prof_version = getattr(profile, 'version', '') or ''
        if isinstance(prof_version, str) and ('pvp' in prof_version.lower()):
            return True
        return bool(getattr(profile, 'pvp_mode', False))
    except Exception:
        return False


def _pvp_invested_ratio(table_state: Dict[str, Any]) -> float:
    """Calculate how much of our stack we've invested in this pot.
    
    Returns ratio 0-1 of stack committed.
    """
    my_stack = float(table_state.get("my_stack", table_state.get("stack", 1000)))
    pot = float(table_state.get("pot", 0))
    current_bet = float(table_state.get("current_bet", 0))
    to_call = float(table_state.get("to_call", current_bet))
    
    # Rough estimate: (pot - our contribution) / our starting stack
    # This is approximate since we don't track exact investment per street
    # But we can use SPR as proxy: low SPR = more committed
    spr = (my_stack + to_call) / pot if pot > 0 else 999.0
    if spr <= 1.0:
        return 0.90  # Very committed (pot-committed)
    elif spr <= 2.0:
        return 0.70  # Committed
    elif spr <= 4.0:
        return 0.40  # Somewhat committed
    else:
        return 0.15  # Not committed


def _pvp_should_not_fold(
    ctx, equity: float, eq_needed: float,
    strength, street: str, to_call: float, pot: float
) -> bool:
    """PVP pot commitment rule: don't fold when heavily invested.
    
    In PVP, folding after investing >50% of effective stack is a major leak.
    Smart opponents will exploit someone who folds turn/river after
    putting in 3 streets of value.
    
    Returns True if we should NOT fold (i.e., call or raise instead).
    """
    invested = _pvp_invested_ratio(ctx._table_state)
    
    # Rule 1: Pot-committed (SPR <= 1) — never fold unless pure air on river
    if invested >= 0.85:
        if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG):
            return True
        if strength == RelativeStrength.MEDIUM and equity >= 0.20:
            return True
        if strength == RelativeStrength.WEAK and street != "river" and equity >= 0.15:
            return True
    
    # Rule 2: Highly committed (invested 60%+) with any showdown value
    if invested >= 0.60:
        if street == "river":
            # On river, only stay committed with MEDIUM+ or decent WEAK
            if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG, RelativeStrength.MEDIUM):
                return True
            if strength == RelativeStrength.WEAK and equity >= 0.25:
                return True
        else:
            # Non-river: stay committed with MEDIUM or any draw
            if strength in (RelativeStrength.NUTS, RelativeStrength.STRONG, RelativeStrength.MEDIUM):
                return True
            has_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
            if has_draw or ctx.draws.get("combo_draw", False):
                return True
    
    # Rule 3: Facing a small bet with any equity when highly invested
    if invested >= 0.50 and to_call <= pot * 0.33 and equity >= eq_needed * 0.7:
        return True
    
    return False

'''

# ============================================================================
# OPTIMIZATION 2: Patch _action_facing_bet for PVP mode
# Key changes in PVP mode:
# - MEDIUM hands: fold more on turn/river (stations call light, smart bots don't)
# - WEAK hands: fold much more aggressively (no WTSD target)
# - NUTS/STRONG: same value betting (works against everyone)
# ============================================================================

PVP_FACING_BET_PATCH_OLD = '''    # --- WEAK: V3 Ultra-Station — call down light vs stations (target WTSD 80%+) ---
    if strength == RelativeStrength.WEAK:
        p = ctx._profile'''

PVP_FACING_BET_PATCH_NEW = '''    # --- WEAK: PVP mode — fold aggressively (smart bots value bet thin) ---
    # --- EVAL mode: V3 Ultra-Station — call down light vs stations (target WTSD 80%+) ---
    if strength == RelativeStrength.WEAK:
        # PVP MODE: Tight fold rules for weak hands
        if _is_pvp_mode(ctx._profile):
            # River: fold to any significant bet (smart bots don't bluff rivers often)
            if street == "river":
                if to_call > 0:
                    # Check pot commitment before folding
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.55, "PVP: Fold weak hand on river (smart bots value bet thin)")
                # Checked to us on river with weak hand: check (don't bluff)
                if "check" in allowed_actions:
                    return ("check", 0, 0.45, "PVP: Check weak hand on river")
            
            # Turn: fold to any bet unless we have a draw or great odds
            if street == "turn":
                has_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if to_call > 0 and not has_draw:
                    bet_frac = to_call / pot if pot > 0 else 1.0
                    if bet_frac > 0.25:  # Any bet > 1/4 pot
                        if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.55, "PVP: Fold weak hand on turn facing bet")
                    # Small bets: only call with decent equity
                    elif equity < eq_needed * 0.8:
                        if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                            if "fold" in allowed_actions:
                                return ("fold", 0, 0.50, "PVP: Fold weak hand to small turn bet (insufficient equity)")
            
            # Flop: fold to large bets without draws or equity
            if street == "flop":
                has_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if to_call > pot * 0.75 and not has_draw and equity < eq_needed * 0.8:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.50, "PVP: Fold weak hand to big flop bet")

        p = ctx._profile'''

# ============================================================================
# OPTIMIZATION 3: Patch MEDIUM hands for PVP mode in _action_facing_bet
# ============================================================================

PVP_MEDIUM_RIVER_OLD = '''        # RIVER: V3 — call down much lighter vs stations for WTSD target
        if street == "river":
            bet_size_relative = to_call / pot if pot > 0 else 1.0
            # V3: Only fold to huge overbets with clearly insufficient equity
            if equity < effective_eq_needed * 0.7 and bet_size_relative > 1.5:
                # Insufficient equity on river + big bet → fold
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60, "V3: Fold medium hand to river overbet (low equity)")
            # V3: Call most other bets (stations show up with worse often)
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on river (station target WTSD)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on river")'''

PVP_MEDIUM_RIVER_NEW = '''        # RIVER: PVP — fold medium hands to big bets (smart bots value bet thin)
        #       EVAL: V3 — call down much lighter vs stations for WTSD target
        if street == "river":
            # PVP override: tighter river calling
            if _is_pvp_mode(ctx._profile):
                bet_size_relative = to_call / pot if pot > 0 else 1.0
                # Fold to any bet > half pot with < 55% equity
                if bet_size_relative > 0.50 and equity < 0.55:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.58, "PVP: Fold medium river to bet (smart bots value thin)")
                # Fold to overbets with < 65% equity
                if bet_size_relative > 1.25 and equity < 0.65:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.60, "PVP: Fold medium river overbet")
                # Otherwise call (we have a real hand)
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.52, "PVP: Call medium hand on river (showdown value)")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.52, "Fold medium hand on river")
            
            # EVAL mode (vs stations): original V3 logic
            bet_size_relative = to_call / pot if pot > 0 else 1.0
            # V3: Only fold to huge overbets with clearly insufficient equity
            if equity < effective_eq_needed * 0.7 and bet_size_relative > 1.5:
                # Insufficient equity on river + big bet → fold
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.60, "V3: Fold medium hand to river overbet (low equity)")
            # V3: Call most other bets (stations show up with worse often)
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on river (station target WTSD)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on river")'''

# ============================================================================
# OPTIMIZATION 4: Patch MEDIUM TURN for PVP mode
# ============================================================================

PVP_MEDIUM_TURN_OLD = '''        # TURN: V3 — call down lighter than before (target WTSD 80%+)
        bet_size_relative = to_call / pot if pot > 0 else 1.0
        if street == "turn":
            # V3: Only fold to very large bets on wet boards
            if is_wet and bet_size_relative > 0.80:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.55, "V3: Fold medium hand to big bet on wet turn")
            # V3: Fold to huge overbets (1.5x pot+) with low equity
            if bet_size_relative > 1.5 and equity < effective_eq_needed * 0.8:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "V3: Fold medium to huge turn overbet")
            # V3: Call most other bets vs stations
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on turn (station target)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on turn")'''

PVP_MEDIUM_TURN_NEW = '''        # TURN: PVP — fold medium to big bets (smart bots barrel)
        #       EVAL: V3 — call down lighter than before (target WTSD 80%+)
        bet_size_relative = to_call / pot if pot > 0 else 1.0
        if street == "turn":
            # PVP override: tighter turn calling
            if _is_pvp_mode(ctx._profile):
                # Fold to 2/3+ pot on wet boards
                if is_wet and bet_size_relative > 0.65:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.55, "PVP: Fold medium turn wet board big bet")
                # Fold to pot-sized+ bets with marginal equity
                if bet_size_relative > 0.85 and equity < effective_eq_needed * 1.1:
                    if not _pvp_should_not_fold(ctx, equity, eq_needed, strength, street, to_call, pot):
                        if "fold" in allowed_actions:
                            return ("fold", 0, 0.53, "PVP: Fold medium turn to big bet")
                # Call reasonable bets
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.52, "PVP: Call medium hand on turn")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.52, "Fold medium hand on turn")
            
            # EVAL mode (vs stations): original V3 logic
            # V3: Only fold to very large bets on wet boards
            if is_wet and bet_size_relative > 0.80:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.55, "V3: Fold medium hand to big bet on wet turn")
            # V3: Fold to huge overbets (1.5x pot+) with low equity
            if bet_size_relative > 1.5 and equity < effective_eq_needed * 0.8:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "V3: Fold medium to huge turn overbet")
            # V3: Call most other bets vs stations
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.55, "V3: Call medium hand on turn (station target)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.55, "Fold medium hand on turn")'''

# ============================================================================
# OPTIMIZATION 5: Patch MEDIUM FLOP for PVP mode  
# ============================================================================

PVP_MEDIUM_FLOP_OLD = '''        # FLOP: V3 — very liberal calling (massive implied odds vs stations)
        # Only fold to enormous bets on wet boards
        if is_wet and bet_size_relative > 1.2:
            if "fold" in allowed_actions:
                return ("fold", 0, 0.50, "V3: Fold medium to huge bet on wet flop")
        # V3: Call with almost any equity on flop (implied odds are massive)
        call_mult_high = p.get("postflop.call_equity_mult_medium_high", 0.70) if p else 0.70  # V3: was 0.85
        call_mult_low = p.get("postflop.call_equity_mult_medium_low", 0.55) if p else 0.55  # V3: was 0.75
        if equity >= effective_eq_needed * call_mult_high:
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.60, "V3: Call medium hand vs station (sufficient equity)")
        elif equity >= effective_eq_needed * call_mult_low and to_call <= pot * 0.75:  # V3: was pot * 0.5
            if "call" in allowed_actions:
                return ("call", int(to_call), 0.50, "V3: Call medium hand vs station (close equity)")
        else:
            # V3: Still call small bets even with low equity (implied odds)
            if to_call <= pot * 0.25 and "call" in allowed_actions:
                return ("call", int(to_call), 0.40, "V3: Call tiny bet on flop (implied odds)")
            if "fold" in allowed_actions:
                return ("fold", 0, 0.50, "Fold medium hand — insufficient equity")'''

PVP_MEDIUM_FLOP_NEW = '''        # FLOP: PVP — tighter calling (smart pots don't pay off implied odds)
        #       EVAL: V3 — very liberal calling (massive implied odds vs stations)
        if _is_pvp_mode(ctx._profile):
            # PVP: Fold to big bets on flops without strong draws/equity
            if is_wet and bet_size_relative > 0.75:
                has_draw = ctx.draws.get("flush_draw", False) or ctx.draws.get("straight_draw", False)
                if not has_draw and equity < effective_eq_needed * 1.0:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.50, "PVP: Fold medium to big bet on wet flop")
            # PVP: Need actual equity to call (no implied odds vs smart bots)
            if equity < effective_eq_needed * 0.85:
                if to_call > pot * 0.40:
                    if "fold" in allowed_actions:
                        return ("fold", 0, 0.48, "PVP: Fold medium flop (insufficient equity vs smart bot)")
            if equity >= effective_eq_needed * 0.85:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.55, "PVP: Call medium hand on flop (sufficient equity)")
            elif to_call <= pot * 0.20 and "call" in allowed_actions:
                return ("call", int(to_call), 0.42, "PVP: Call tiny flop bet")
            else:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.48, "PVP: Fold medium hand — insufficient equity")
        else:
            # Only fold to enormous bets on wet boards
            if is_wet and bet_size_relative > 1.2:
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "V3: Fold medium to huge bet on wet flop")
            # V3: Call with almost any equity on flop (implied odds are massive)
            call_mult_high = p.get("postflop.call_equity_mult_medium_high", 0.70) if p else 0.70  # V3: was 0.85
            call_mult_low = p.get("postflop.call_equity_mult_medium_low", 0.55) if p else 0.55  # V3: was 0.75
            if equity >= effective_eq_needed * call_mult_high:
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.60, "V3: Call medium hand vs station (sufficient equity)")
            elif equity >= effective_eq_needed * call_mult_low and to_call <= pot * 0.75:  # V3: was pot * 0.5
                if "call" in allowed_actions:
                    return ("call", int(to_call), 0.50, "V3: Call medium hand vs station (close equity)")
            else:
                # V3: Still call small bets even with low equity (implied odds)
                if to_call <= pot * 0.25 and "call" in allowed_actions:
                    return ("call", int(to_call), 0.40, "V3: Call tiny bet on flop (implied odds)")
                if "fold" in allowed_actions:
                    return ("fold", 0, 0.50, "Fold medium hand — insufficient equity")'''

# ============================================================================
# OPTIMIZATION 6: Patch _action_checked_to for PVP cbet aggression
# ============================================================================

PVP_CBET_CHECKED_TO_OLD = '''    # --- MEDIUM: Value bet against stations (they call with worse) ---
    if strength == RelativeStrength.MEDIUM:
        p = ctx._profile
        # Against stations with low SPR: shove with any medium hand
        spr_shove_medium = p.get("postflop.spr_shove_medium", 2.5) if p else 2.5
        if ctx.spr < spr_shove_medium and _can_shove(allowed_actions):
            return ("all_in", int(my_stack), 0.70, "All-in medium hand (low SPR vs station)")'''

PVP_CBET_CHECKED_TO_NEW = '''    # --- MEDIUM: Value bet against stations (they call with worse) ---
    # In PVP mode: bet MORE often for fold equity (smart bots fold to aggression)
    if strength == RelativeStrength.MEDIUM:
        p = ctx._profile
        is_pvp = _is_pvp_mode(p)
        
        # Against stations with low SPR: shove with any medium hand
        spr_shove_medium = p.get("postflop.spr_shove_medium", 2.5) if p else 2.5
        if ctx.spr < spr_shove_medium and _can_shove(allowed_actions):
            tag = "PVP" if is_pvp else "station"
            return ("all_in", int(my_stack), 0.70, f"All-in medium hand (low SPR vs {tag})")
        
        # PVP: C-bet MORE aggressively as PFR — smart bots fold to aggression
        if is_pvp and is_preflop_raiser and street == "flop" and num_players <= 2:
            # C-bet ALL mediums on dry boards (not just some)
            if is_dry and _can_bet(allowed_actions):
                return ("raise", 0, 0.78, "PVP: Aggressive c-bet medium on dry flop (fold equity)")
            # C-bet most mediums on wet boards too (polarized range)
            if is_wet and ctx.hand_equity >= 0.45 and _can_bet(allowed_actions):
                return ("raise", 0, 0.65, "PVP: C-bet medium with equity on wet flop")'''

print("PVP optimization patches defined successfully.")
print(f"Helper code: {len(POSTFLOP_PVP_HELPER)} chars")
