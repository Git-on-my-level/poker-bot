"""Situation-aware bet sizing engine for poker bot.

Provides choose_size() which returns a bet amount given the game situation
and the legal bounds from the allowedActions API.

Overbet strategy (T-OVERBET):
  - River overbets 125-200% pot with strong hands vs stations
  - Nut advantage sizing multiplier (1.15-1.30x) when we hold the nuts
  - Range advantage c-bets at 80%+ on dry boards as preflop raiser
  - Showdown value bets (A-high) at 25-33% pot on dry rivers
"""

from __future__ import annotations

# [REMOVED by linter] import math
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BIG_BLIND = 10  # default BB; overridden via situation.get("bb", 10)

# All-in thresholds — defaults, overridden by profile when available
SPR_SHOVE_STRONG_DEFAULT = 1.0       # SPR below this with strong hand -> shove
COMMITTED_RATIO_DEFAULT = 0.70       # invested > 70% of effective stack -> committed

# Overbet sizing ranges
RIVER_OVERBET_MIN = 1.25     # 125% pot
RIVER_OVERBET_MAX = 3.00     # 300% pot (S5: raised from 2.00 to support 2.0-3.0x range)

# Nut advantage multiplier range
NUT_ADVANTAGE_MULT_MIN = 1.15
NUT_ADVANTAGE_MULT_MAX = 1.30

# Showdown value bet fraction range
SHOWDOWN_VALUE_FRAC_MIN = 0.25
SHOWDOWN_VALUE_FRAC_MAX = 0.33

# Range advantage c-bet fraction (dry boards as PFR)
RANGE_ADV_CBET_DRY = 0.80   # 80% pot — high frequency, large sizing


# ---------------------------------------------------------------------------
# Helper: clamp
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> int:
    """Round and clamp to [lo, hi] integer bounds."""
    return int(max(lo, min(hi, round(value))))


# ---------------------------------------------------------------------------
# All-in trigger check
# ---------------------------------------------------------------------------

def _should_shove(situation: Dict[str, Any], profile: Any = None) -> bool:
    """Return True if the situation warrants an all-in shove."""
    spr = situation.get("spr", 999)
    hand_strength = situation.get("hand_strength", 0.0)
    is_bluff = situation.get("is_bluff", False)
    invested_ratio = situation.get("invested_ratio", 0.0)

    # Read thresholds from profile when available
    spr_shove = profile.postflop_spr_shove_strong() if profile else SPR_SHOVE_STRONG_DEFAULT
    committed_ratio = profile.postflop_committed_ratio() if profile else COMMITTED_RATIO_DEFAULT
    shove_strong_min = profile.get("postflop.shove_strong_min_equity", 0.75) if profile else 0.75
    shove_draw_min = profile.get("postflop.shove_draw_min_equity", 0.40) if profile else 0.40
    shove_draw_max = profile.get("postflop.shove_draw_max_equity", 0.75) if profile else 0.75
    shove_committed_min = profile.get("postflop.shove_committed_min_equity", 0.5) if profile else 0.5

    # SPR < threshold with strong made hand -> always shove
    if spr < spr_shove and hand_strength >= shove_strong_min and not is_bluff:
        return True

    # SPR < threshold with strong draw and fold equity
    if spr < spr_shove and shove_draw_min <= hand_strength < shove_draw_max and not is_bluff:
        num_opponents = situation.get("num_opponents", 1)
        if num_opponents <= 2:
            return True

    # Committed: invested > threshold of effective stack -> lean toward shove
    if invested_ratio > committed_ratio and hand_strength >= shove_committed_min and not is_bluff:
        return True

    return False


# ---------------------------------------------------------------------------
# Nut advantage detection
# ---------------------------------------------------------------------------

def _nut_advantage_multiplier(situation: Dict[str, Any]) -> float:
    """Return a sizing multiplier when we have nut advantage.

    Nut advantage = we hold the nuts or near-nuts, opponent's range
    is capped. Against calling stations this means we should size up
    because they'll call with worse regardless.

    Multiplier scales from 1.15 (near-nuts) to 1.30 (absolute nuts)
    based on hand_strength.
    """
    hand_strength = situation.get("hand_strength", 0.0)
    is_value = situation.get("is_value", False)
    is_overbet = situation.get("is_overbet", False)

    # Only apply when we have a very strong hand
    if not is_value or hand_strength < 0.80:
        return 1.0

    # Overbet already handles nut-advantage sizing directly
    if is_overbet:
        return 1.0

    # Scale multiplier: 0.80 -> 1.15, 0.95+ -> 1.30
    t = min(1.0, max(0.0, (hand_strength - 0.80) / 0.15))
    return NUT_ADVANTAGE_MULT_MIN + t * (NUT_ADVANTAGE_MULT_MAX - NUT_ADVANTAGE_MULT_MIN)


# ---------------------------------------------------------------------------
# Preflop sizing
# ---------------------------------------------------------------------------

def _preflop_size(situation: Dict[str, Any], pot_size: float, min_amount: int, max_amount: int,
                  profile: Any = None) -> int:
    """Calculate preflop bet size."""
    bb = situation.get("bb", BIG_BLIND)
    position = situation.get("position", "MP")  # EP, MP, CO, BTN, SB, BB
    action_type = situation.get("preflop_action", "open")  # open, 3bet, 4bet
    open_size = situation.get("open_size", 0)  # size of the bet we're raising over
    three_bet_size = situation.get("three_bet_size", 0)

    # Map common position names to YAML position keys
    pos_key_map = {"EP": "UTG", "MP": "MP", "CO": "CO", "BTN": "BTN", "SB": "SB", "BB": "BB"}

    if action_type == "open":
        if profile:
            mult = profile.preflop_open_size(pos_key_map.get(position, position))
        else:
            position_multipliers = {
                "EP": 3.0, "MP": 2.8, "CO": 2.5, "BTN": 2.2, "SB": 2.5, "BB": 2.2,
            }
            mult = position_multipliers.get(position, 2.5)
        size = bb * mult
        size = max(size, bb * 2)

    elif action_type == "3bet":
        if open_size > 0:
            mult = profile.preflop_threebet_multiplier() if profile else (2.8 if position in ("EP", "MP") else 2.5)
            size = open_size * mult
        else:
            size = bb * 3

    elif action_type == "4bet":
        fourbet_mult = profile.preflop_fourbet_multiplier() if profile else 2.2
        if three_bet_size > 0:
            size = three_bet_size * fourbet_mult
        elif open_size > 0:
            size = open_size * fourbet_mult * 2.5
        else:
            size = bb * 6
    else:
        size = bb * 2.5

    return _clamp(size, min_amount, max_amount)


# ---------------------------------------------------------------------------
# Postflop sizing
# ---------------------------------------------------------------------------

def _postflop_size(situation: Dict[str, Any], pot_size: float, min_amount: int, max_amount: int,
                   profile: Any = None) -> int:
    """Calculate postflop bet size based on street, hand strength, and board texture.

    Against the calling station panel, we use larger sizing for value bets
    (stations call with worse, so charge them) and smaller/no bluff sizing
    (bluffs don't work against stations).

    T-OVERBET enhancements:
    - River overbets 125-200% pot with is_overbet flag
    - Nut advantage multiplier for strong value bets
    - Showdown value sizing (A-high) at 25-33% pot
    - Range advantage c-bet at 80%+ pot on dry boards

    T3: Applies small opponent-type-dependent multiplicative modifier to
    value bet sizing in [0.95, 1.05] range. Extracted from situation dict's
    'opponent_type' key (set by decision_engine).
    """
    street = situation.get("street", "flop")
    hand_strength = situation.get("hand_strength", 0.5)
    board_texture = situation.get("board_texture", "dry")  # dry, wet
    is_bluff = situation.get("is_bluff", False)
    is_value = situation.get("is_value", False)
    is_cbet = situation.get("is_cbet", False)
    is_blocking = situation.get("is_blocking", False)  # blocking/bet for marginal hand
    num_opponents = situation.get("num_opponents", 1)
    is_overbet = situation.get("is_overbet", False)
    is_showdown_value = situation.get("is_showdown_value", False)
    range_advantage = situation.get("range_advantage", False)

    # T3: Extract opponent type for sizing modifier
    opponent_type = situation.get("opponent_type", None)

    # Read sizing fractions from profile when available
    bluff_frac = profile.get("postflop.sizing.bluff_frac", 0.33) if profile else 0.33

    # --- T2: Position-Aware Sizing (applies to ALL bet types) ---
    # Must run before early returns so bluffs + showdown value also get
    # position adjustment.  Committee review caught that placing this after
    # the bluff early-return made oop_bluff_mult/ip_bluff_mult dead code.
    pos_str = situation.get("position", "")
    _is_ip = pos_str in ("BTN", "CO")
    _is_oop = not _is_ip and pos_str != ""

    # Pre-compute position multipliers (lazy — only when position known)
    _pos_oop_val = _pos_ip_val = _pos_oop_bluf = _pos_ip_bluf = None
    _pos_min_floor = 0.25
    if _is_oop or _is_ip:
        _pos_oop_val, _pos_oop_bluf = 0.88, 0.80
        _pos_ip_val, _pos_ip_bluf = 1.08, 1.0
        if profile:
            try:
                pas = profile.get("postflop.position_aware_sizing", None)
                if isinstance(pas, dict):
                    _pos_oop_val = pas.get("oop_value_mult", 0.88)
                    _pos_oop_bluf = pas.get("oop_bluff_mult", 0.80)
                    _pos_ip_val = pas.get("ip_value_mult", 1.08)
                    _pos_ip_bluf = pas.get("ip_bluff_mult", 1.0)
                    _pos_min_floor = pas.get("min_bet_floor", 0.25)
            except Exception:
                pass

    def _apply_position(size, is_val, is_blf):
        """Apply T2 position-aware multiplier + min floor."""
        if not (_is_oop or _is_ip):
            return size
        if _is_oop:
            if is_val: size *= _pos_oop_val
            elif is_blf: size *= _pos_oop_bluf
        elif _is_ip:
            if is_val: size *= _pos_ip_val
            elif is_blf: size *= _pos_ip_bluf
        mf = pot_size * _pos_min_floor
        if size < mf:
            size = mf
        return size

    # Against calling stations: never bluff big, always value bet big
    # Stations call with worse, so we charge maximum.
    if is_bluff:
        # Minimal bluff sizing — just enough to sometimes get folds
        # Against stations, this should rarely trigger anyway
        size = pot_size * bluff_frac
        size = _apply_position(size, is_value=False, is_blf=True)
        return _clamp(size, min_amount, max_amount)

    # --- Showdown value bet (A-high on dry river) ---
    if is_showdown_value:
        # Small 25-33% pot bet — extract from worse high cards / pairs
        # that stations refuse to fold
        frac = SHOWDOWN_VALUE_FRAC_MIN + hand_strength * (SHOWDOWN_VALUE_FRAC_MAX - SHOWDOWN_VALUE_FRAC_MIN)
        size = pot_size * frac
        size = _apply_position(size, is_val=True, is_blf=False)
        return _clamp(size, min_amount, max_amount)

    if is_overbet and street == "river":
        river_overbet_max = profile.get("postflop.sizing.river_overbet_max", 3.0) if profile else 3.0
        if hand_strength >= 0.85:
            # Premium overbet: 2.0x -> river_overbet_max as hand_strength 0.85 -> 1.0
            t = min(1.0, max(0.0, (hand_strength - 0.85) / 0.15))
            frac = 2.0 + t * (river_overbet_max - 2.0)
        else:
            # Standard overbet: 1.25x -> 2.0x as hand_strength 0.70 -> 0.85
            t = min(1.0, max(0.0, (hand_strength - 0.70) / 0.15))
            frac = RIVER_OVERBET_MIN + t * (2.0 - RIVER_OVERBET_MIN)
        size = pot_size * frac
        return _clamp(size, min_amount, max_amount)

    # --- Sizing fractions from profile ---
    cbet_dry_adv_frac = profile.get("postflop.sizing.cbet_dry_advantage", RANGE_ADV_CBET_DRY) if profile else RANGE_ADV_CBET_DRY
    cbet_wet_frac = profile.get("postflop.sizing.cbet_wet", 0.75) if profile else 0.75
    cbet_dry_frac = profile.get("postflop.sizing.cbet_dry", 0.65) if profile else 0.65
    value_strong_flop_frac = profile.get("postflop.sizing.value_strong_flop", 0.80) if profile else 0.80
    value_flop_frac = profile.get("postflop.sizing.value_flop", 0.70) if profile else 0.70
    other_flop_frac = profile.get("postflop.sizing.other_flop", 0.55) if profile else 0.55
    turn_value_base = profile.get("postflop.sizing.turn.value_base", 0.65) if profile else 0.65
    turn_value_scale = profile.get("postflop.sizing.turn.value_strength_scale", 0.30) if profile else 0.30
    turn_blocking_frac = profile.get("postflop.sizing.turn.blocking", 0.33) if profile else 0.33
    turn_other_frac = profile.get("postflop.sizing.turn.generic", 0.60) if profile else 0.60
    river_value_strong_base = profile.get("postflop.sizing.river.value_strong_base", 0.90) if profile else 0.90
    river_value_strong_scale = profile.get("postflop.sizing.river.value_strong_scale", 0.85) if profile else 0.85
    river_value_thin_base = profile.get("postflop.sizing.river.value_thin_base", 0.60) if profile else 0.60
    river_value_thin_scale = profile.get("postflop.sizing.river.value_thin_scale", 0.30) if profile else 0.30
    river_blocking_frac = profile.get("postflop.sizing.river.blocking", 0.30) if profile else 0.30
    river_other_frac = profile.get("postflop.sizing.river.generic", 0.65) if profile else 0.65
    default_frac = profile.get("postflop.sizing.default", 0.50) if profile else 0.50

    # --- FLOP ---
    if street == "flop":
        if is_cbet:
            if range_advantage and board_texture == "dry":
                # Range advantage c-bet: high frequency, large sizing on dry boards as PFR
                frac = cbet_dry_adv_frac
            elif board_texture == "wet":
                frac = cbet_wet_frac  # larger c-bet on wet — charge draws
            else:
                frac = cbet_dry_frac  # larger c-bet on dry — charge stations
        elif is_value and hand_strength >= 0.7:
            frac = value_strong_flop_frac  # large value bet — charge stations
        elif is_value:
            frac = value_flop_frac  # standard value — stations pay
        else:
            frac = other_flop_frac

    # --- TURN ---
    elif street == "turn":
        if is_value:
            # Value bet: scale with hand strength
            frac = turn_value_base + (hand_strength * turn_value_scale)
        elif is_blocking:
            frac = turn_blocking_frac
        else:
            frac = turn_other_frac

    # --- RIVER ---
    elif street == "river":
        if is_value:
            if hand_strength >= 0.8:
                # Large value bet: overbet vs stations
                frac = river_value_strong_base + (hand_strength * river_value_strong_scale)
            else:
                # Thin value — still good against stations
                frac = river_value_thin_base + (hand_strength * river_value_thin_scale)
        elif is_blocking:
            frac = river_blocking_frac
        else:
            frac = river_other_frac
    else:
        frac = default_frac

    size = pot_size * frac

    # Apply value sizing multiplier from panel exploits (V14: was dead param!)
    # Against stations: charge MORE with strong hands
    if is_value and profile:
        val_mult = profile.get("panel_exploits.STATION.value_sizing_multiplier", 1.0)
        if val_mult > 1.0:
            size *= val_mult

    # Apply nut advantage multiplier for strong value bets
    nut_mult = _nut_advantage_multiplier(situation)
    if nut_mult > 1.0:
        size *= nut_mult

    # T3: Apply opponent-type sizing modifier (multiplicative, [0.95, 1.05])
    if is_value and opponent_type is not None:
        try:
            # Import from postflop where the helper lives (avoids circular deps)
            from src.postflop import _get_opponent_sizing_modifier
            sizing_mod = _get_opponent_sizing_modifier(opponent_type, profile)
            if sizing_mod != 1.0:
                size *= sizing_mod
        except Exception:
            pass  # Silently skip if import/helper fails

    # T2: Apply position-aware sizing to main (non-early-return) value path
    size = _apply_position(size, is_val=True, is_blf=False)

    return _clamp(size, min_amount, max_amount)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def choose_size(situation: Dict[str, Any], min_amount: int, max_amount: int,
                profile: Any = None) -> int:
    """Choose a bet size given the situation and legal bounds.

    Args:
        situation: Dict with keys:
            - street: "preflop" | "flop" | "turn" | "river"
            - pot_size: current pot size (float)
            - hand_strength: 0.0-1.0 estimate of hand equity
            - board_texture: "dry" | "wet" (postflop only)
            - spr: stack-to-pot ratio (float)
            - is_bluff: bool
            - is_value: bool
            - num_opponents: int
            - bb: big blind size (default 10)
            - position: "EP"|"MP"|"CO"|"BTN"|"SB"|"BB" (preflop)
            - preflop_action: "open"|"3bet"|"4bet" (preflop)
            - open_size: size of opening bet (for 3bet calc)
            - three_bet_size: size of 3bet (for 4bet calc)
            - is_cbet: bool (continuation bet)
            - is_blocking: bool (blocking bet with marginal hand)
            - invested_ratio: 0.0-1.0 fraction of effective stack already invested
            - is_overbet: bool (river overbet 125-200% pot)
            - is_showdown_value: bool (thin showdown value bet like A-high)
            - range_advantage: bool (we have range advantage as PFR on dry board)
        min_amount: minimum legal bet/raise amount from allowedActions
        max_amount: maximum legal bet/raise amount (typically effective stack)

    Returns:
        Integer bet amount, clamped to [min_amount, max_amount].
    """
    pot_size = situation.get("pot_size", 0)
    street = situation.get("street", "flop")

    # --- All-in trigger ---
    if _should_shove(situation, profile):
        return int(max_amount)

    # --- Dispatch by street ---
    if street == "preflop":
        return _preflop_size(situation, pot_size, min_amount, max_amount, profile)
    else:
        return _postflop_size(situation, pot_size, min_amount, max_amount, profile)
