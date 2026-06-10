"""Situation-aware bet sizing engine for poker bot.

Provides choose_size() which returns a bet amount given the game situation
and the legal bounds from the allowedActions API.

Overbet strategy (T-OVERBET):
  - River overbets 125-200% pot with strong hands vs stations
  - Nut advantage sizing multiplier (1.15-1.30x) when we hold the nuts
  - Range advantage c-bets at 80%+ on dry boards as preflop raiser
  - Showdown value bets (A-high) at 25-33% pot on dry rivers

T4: Polarized Sizing (range-based bet sizing)
  - Size A (large value): 0.70-0.85 pot for ehs > 0.75
  - Size B (thin value): 0.20-0.35 pot for ehs 0.50-0.65
  - Size C (bluff): 0.30-0.45 pot for bluffs
  - Equity floor for large bets: 0.55
  - Feature-gated behind t4_full_polarization flag (default false)
  - All sizing multiplicative with T2/T3 modifiers
"""

from __future__ import annotations

# [REMOVED by linter] import math
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BIG_BLIND = 10  # default BB; overridden via situation.get("bb", 10)

# Absolute minimum bet/raise sizes (in BB units)
# Prevents token bets that don't accomplish anything in deep-stacked play
MIN_PREFLOP_RAISE_BB = 2.5   # Never open less than 2.5x BB
MIN_POSTFLOP_BET_BB = 0.75   # Never bet less than 0.75x BB postflop
MIN_VALUE_BET_POT_FRAC = 0.50  # Value hands always bet at least half-pot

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
# T4: Polarized Sizing Constants
# ---------------------------------------------------------------------------

# Size A (large value): strong made hands — charge maximum
POLARIZED_SIZE_A_MIN = 0.70   # 70% pot
POLARIZED_SIZE_A_MAX = 0.85   # 85% pot
POLARIZED_SIZE_A_EHS_MIN = 0.75  # Minimum EHS to enter Size A band

# Size B (thin value / block-bet): marginal made hands
POLARIZED_SIZE_B_MIN = 0.20   # 20% pot
POLARIZED_SIZE_B_MAX = 0.35   # 35% pot
POLARIZED_SIZE_B_EHS_LO = 0.50  # Lower bound of Size B EHS range
POLARIZED_SIZE_B_EHS_HI = 0.65  # Upper bound of Size B EHS range

# Size C (bluff): consistent with small value for polarization
POLARIZED_SIZE_C_MIN = 0.30   # 30% pot
POLARIZED_SIZE_C_MAX = 0.45   # 45% pot

# Equity floor: don't use large bet sizing below this equity
POLARIZED_EQUITY_FLOOR_LARGE = 0.55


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

    # Enforce absolute minimum: never raise less than MIN_PREFLOP_RAISE_BB big blinds
    # This prevents token raises (e.g. raising to 4ch when BB=2, stack=2900)
    size = max(size, bb * MIN_PREFLOP_RAISE_BB)

    return _clamp(size, min_amount, max_amount)


# ---------------------------------------------------------------------------
# T4: Polarized Sizing
# ---------------------------------------------------------------------------

def _polarized_size(situation: Dict[str, Any], pot_size: float,
                    profile: Any = None) -> tuple:
    """Return (size_frac, applied) for polarized range-based bet sizing.

    T4 implements three size tiers that interpolate within ranges based on
    hand strength (EHS), making the bot harder to exploit than fixed sizing:

      Size A (large value): 0.70–0.85 pot  for EHS > 0.75
      Size B (thin value):  0.20–0.35 pot  for EHS 0.50–0.65
      Size C (bluff):       0.30–0.45 pot  when is_bluff=True

    Interpolation within each band uses EHS to pick a precise fraction.
    An equity floor of 0.55 prevents large bets with marginal hands.

    Feature gate: ``t4_full_polarization`` flag in YAML config.
      - False (default): only Size C (bluff) is active; value bets use
        legacy sizing from _postflop_size().
      - True: all three tiers active; replaces standard value/bluff frac.

    Args:
        situation: Game situation dict with hand_strength, is_bluff, is_value.
        pot_size: Current pot size (float).
        profile: StrategyProfile or None.

    Returns:
        (frac, applied) where:
          - frac: float bet-as-fraction-of-pot (or None if not applied)
          - applied: bool — True if polarized sizing was used
    """
    hand_strength = situation.get("hand_strength", 0.5)
    is_bluff = situation.get("is_bluff", False)
    is_value = situation.get("is_value", False)

    # Read feature flag and ranges from profile (or use defaults)
    if profile:
        try:
            pol_cfg = profile.get("polarized_sizing", None)
            if isinstance(pol_cfg, dict):
                full_pol = pol_cfg.get("t4_full_polarization", False)
                size_a_min = pol_cfg.get("size_a_min", POLARIZED_SIZE_A_MIN)
                size_a_max = pol_cfg.get("size_a_max", POLARIZED_SIZE_A_MAX)
                size_a_ehs_min = pol_cfg.get("size_a_ehs_min", POLARIZED_SIZE_A_EHS_MIN)
                size_b_min = pol_cfg.get("size_b_min", POLARIZED_SIZE_B_MIN)
                size_b_max = pol_cfg.get("size_b_max", POLARIZED_SIZE_B_MAX)
                size_b_ehs_lo = pol_cfg.get("size_b_ehs_lo", POLARIZED_SIZE_B_EHS_LO)
                size_b_ehs_hi = pol_cfg.get("size_b_ehs_hi", POLARIZED_SIZE_B_EHS_HI)
                size_c_min = pol_cfg.get("size_c_min", POLARIZED_SIZE_C_MIN)
                size_c_max = pol_cfg.get("size_c_max", POLARIZED_SIZE_C_MAX)
                equity_floor = pol_cfg.get("equity_floor_large", POLARIZED_EQUITY_FLOOR_LARGE)
            else:
                full_pol = False
                size_a_min, size_a_max = POLARIZED_SIZE_A_MIN, POLARIZED_SIZE_A_MAX
                size_a_ehs_min = POLARIZED_SIZE_A_EHS_MIN
                size_b_min, size_b_max = POLARIZED_SIZE_B_MIN, POLARIZED_SIZE_B_MAX
                size_b_ehs_lo, size_b_ehs_hi = POLARIZED_SIZE_B_EHS_LO, POLARIZED_SIZE_B_EHS_HI
                size_c_min, size_c_max = POLARIZED_SIZE_C_MIN, POLARIZED_SIZE_C_MAX
                equity_floor = POLARIZED_EQUITY_FLOOR_LARGE
        except Exception:
            full_pol = False
            size_a_min, size_a_max = POLARIZED_SIZE_A_MIN, POLARIZED_SIZE_A_MAX
            size_a_ehs_min = POLARIZED_SIZE_A_EHS_MIN
            size_b_min, size_b_max = POLARIZED_SIZE_B_MIN, POLARIZED_SIZE_B_MAX
            size_b_ehs_lo, size_b_ehs_hi = POLARIZED_SIZE_B_EHS_LO, POLARIZED_SIZE_B_EHS_HI
            size_c_min, size_c_max = POLARIZED_SIZE_C_MIN, POLARIZED_SIZE_C_MAX
            equity_floor = POLARIZED_EQUITY_FLOOR_LARGE
    else:
        full_pol = False
        size_a_min, size_a_max = POLARIZED_SIZE_A_MIN, POLARIZED_SIZE_A_MAX
        size_a_ehs_min = POLARIZED_SIZE_A_EHS_MIN
        size_b_min, size_b_max = POLARIZED_SIZE_B_MIN, POLARIZED_SIZE_B_MAX
        size_b_ehs_lo, size_b_ehs_hi = POLARIZED_SIZE_B_EHS_LO, POLARIZED_SIZE_B_EHS_HI
        size_c_min, size_c_max = POLARIZED_SIZE_C_MIN, POLARIZED_SIZE_C_MAX
        equity_floor = POLARIZED_EQUITY_FLOOR_LARGE

    # --- Size C (bluff) — always available regardless of feature flag ---
    # This is the incremental deployment entry point: small bluffs first.
    if is_bluff:
        # Interpolate within [size_c_min, size_c_max] based on hand strength
        # Stronger bluffs (semi-bluffs with draw equity) bet slightly larger
        t = min(1.0, max(0.0, hand_strength))
        frac = size_c_min + t * (size_c_max - size_c_min)
        return (frac, True)

    # --- Size A and Size B require full polarization enabled ---
    if not full_pol:
        return (None, False)

    # --- Size A (large value) ---
    # Only for strong hands above both the tier threshold AND equity floor
    if is_value and hand_strength >= size_a_ehs_min and hand_strength >= equity_floor:
        # Interpolate: at ehs_min → size_a_min, at 1.0 → size_a_max
        t = min(1.0, max(0.0, (hand_strength - size_a_ehs_min) / (1.0 - size_a_ehs_min)))
        frac = size_a_min + t * (size_a_max - size_a_min)
        return (frac, True)

    # --- Size B (thin value / block-bet) ---
    # For marginal made hands in the thin-value EHS band
    if is_value and size_b_ehs_lo <= hand_strength <= size_b_ehs_hi:
        # Interpolate: at ehs_lo → size_b_min, at ehs_hi → size_b_max
        t = min(1.0, max(0.0, (hand_strength - size_b_ehs_lo) / (size_b_ehs_hi - size_b_ehs_lo)))
        frac = size_b_min + t * (size_b_max - size_b_min)
        return (frac, True)

    # No polarized tier matched — caller should use legacy sizing
    return (None, False)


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
    #
    # T4: Use polarized Size C for bluffs (range-based 0.30-0.45 pot)
    # instead of fixed bluff_frac.  Active even when t4_full_polarization
    # is false — this is the incremental deployment entry point.
    if is_bluff:
        pol_frac, pol_applied = _polarized_size(situation, pot_size, profile)
        if pol_applied:
            size = pot_size * pol_frac
        else:
            size = pot_size * bluff_frac
        size = _apply_position(size, is_val=False, is_blf=True)
        # Bluff minimum: never bet less than 0.5 BB (prevents token bluffs)
        bb_actual = situation.get("bb", BIG_BLIND)
        size = max(size, bb_actual * 0.5)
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

    # T4: Polarized Sizing — override frac for value bets when active
    # Only applies when t4_full_polarization is true (Size A / Size B).
    # Size C (bluffs) is handled in the early-return bluff path above.
    # This runs AFTER street logic so we have a fallback, but BEFORE
    # T2/T3 multipliers so those still apply on top of polarized base.
    pol_frac, pol_applied = _polarized_size(situation, pot_size, profile)
    if pol_applied and pol_frac is not None:
        frac = pol_frac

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

    # Enforce absolute minimums for postflop bets:
    # 1. Never bet less than MIN_POSTFLOP_BET_BB big blinds (prevents token 4ch bets)
    # 2. Value hands always bet at least MIN_VALUE_BET_POT_FRAC of the pot
    bb_actual = situation.get("bb", BIG_BLIND)
    abs_min = max(bb_actual * MIN_POSTFLOP_BET_BB, pot_size * MIN_VALUE_BET_POT_FRAC) if is_value else (bb_actual * MIN_POSTFLOP_BET_BB)
    size = max(size, abs_min)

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
