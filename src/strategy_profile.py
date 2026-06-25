"""Strategy profile loader — hot-reloadable YAML config system.

Provides StrategyProfile, a singleton-ish class that:
- Loads strategy_profile.yaml on first access (lazy)
- Merges with built-in defaults so partial YAML files are valid
- Supports reload() and reload_if_valid() for hot-reload
- Offers typed accessor methods for each parameter section
- Validates the loaded config: thresholds in [0,1], multipliers > 0
- If validation fails on reload, keeps previous config and logs error

Usage:
    from src.strategy_profile import StrategyProfile

    profile = StrategyProfile.load("strategy_profile.yaml")
    threshold = profile.equity_all_in_threshold()
    profile.reload_if_valid()  # only applies if new config validates
"""

from __future__ import annotations

import copy
import logging
# [REMOVED by linter] import os
# [REMOVED by linter] import time
from pathlib import Path
# [REMOVED by linter] from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)



DEFAULTS: Dict[str, Any] = {
    "version": "v1-default",
    "description": "Built-in defaults matching original hardcoded values",

    "equity": {
        "mc_simulations": 300,
        "mc_min_simulations": 50,
        "all_in_threshold": 0.82,              # overridden by YAML config
        "jam_threshold_spr3": 0.60,            # overridden by YAML config
        "jam_threshold_spr2": 0.55,            # overridden by YAML config
        "value_bet_threshold": 0.65,           # overridden by YAML config
        "call_threshold": 0.40,                # overridden by YAML config
        "bluff_threshold": 0.15,               # overridden by YAML config
        "min_bluff_freq": 0.03,                # overridden by YAML config
        "premium_equity_override": 0.85,       # overridden by YAML config
        "strong_equity_override": 0.75,        # overridden by YAML config
        "weak_equity_floor": 0.20,             # overridden by YAML config
        "air_to_weak_threshold": 0.40,         # overridden by YAML config
    },

    "preflop": {
        "vpip_target_station": 0.40,           # overridden by YAML config
        "vpip_target_tag": 0.25,                # overridden by YAML config
        "vpip_target_rock": 0.20,               # overridden by YAML config
        "open_all_pairs": True,
        "open_suited_aces": True,
        "open_suited_connectors_ip": True,
        "open_sizes": {
            "UTG": 3.0, "MP": 2.75, "CO": 2.5, "BTN": 2.2, "SB": 2.5, "BB": 0,
        },
        "3bet_multiplier_station": 4.5,         # overridden by YAML config
        "3bet_multiplier_standard": 3.0,        # overridden by YAML config
        "iso_raise_per_limper": 2.5,            # overridden by YAML config
        "threebet_multiplier": 3.0,             # overridden by YAML config
        "fourbet_multiplier": 2.5,              # overridden by YAML config
        "limper_add_bb": 1.0,                   # overridden by YAML config
        "short_stack_threshold": 20,
        "deep_stack_threshold": 50,
        "short_stack_max_group": 4,
        "deep_stack_max_group": 6,              # overridden by YAML config
    },

    "postflop": {
        "cbet_freq": {
            "dry_board_range_advantage": 0.80,
            "dry_board_no_advantage": 0.55,
            "wet_board": 0.40,
            "dry": 0.75,
            "wet": 0.45,
        },
        "jam_spr_threshold": 3.0,                # overridden by YAML config
        "sizing": {
            "value_station": [0.75, 1.0, 1.25, 1.5, 2.0],
            "value_standard": [0.50, 0.75, 1.0],
            "bluff": [0.33, 0.50],
            "river_overbet_station": [1.25, 1.5, 2.0],
            "river_thin_value": [0.25, 0.33, 0.50],
            "showdown_value": [0.25, 0.33],
            "value": [0.75, 1.0, 1.5],
            "jam_spr_threshold": 3.0,
            "bluff_frac": 0.33,
            "cbet_dry_advantage": 0.80,
            "cbet_wet": 0.75,
            "cbet_dry": 0.65,
            "value_strong_flop": 0.80,            # overridden by YAML config
            "value_flop": 0.70,                   # overridden by YAML config
            "other_flop": 0.55,                   # overridden by YAML config
            "default": 0.50,
            "river_overbet_max": 3.0,             # overridden by YAML config
        },
        "spr_shove_strong": 1.0,
        "spr_shove_medium": 2.5,
        "committed_ratio": 0.70,
        "shove_strong_min_equity": 0.75,
        "shove_draw_min_equity": 0.40,
        "shove_draw_max_equity": 0.75,
        "shove_committed_min_equity": 0.5,
        "call_equity_mult_draw": 0.75,
        "call_equity_mult_medium_high": 0.85,
        "call_equity_mult_medium_low": 0.75,
        "call_equity_mult_turn": 0.85,
        "call_equity_mult_weak_draw": 0.75,
        "tiny_bet_fraction": 0.2,                 # overridden by YAML config
        "tiny_bet_fraction_turn": 0.3,
        "tiny_bet_fraction_river": 0.15,
        "river_overbet_min_ehs": 0.70,           # overridden by YAML config
        "showdown_value_min_ehs": 0.40,           # overridden by YAML config
        "check_raise": {
            "enabled": True,
            "min_ehs": 0.70,
            "multiplier": 2.5,
        },
        "multi_street": {
            "enabled": True,
            "pot_commitment_threshold": 0.40,
        },
        "flop": {
            "cbet_dry": 0.42,
            "cbet_wet": 0.58,
            "value_strong": 0.62,
            "bluff": 0.58,
            "generic": 0.50,
        },
        "turn": {
            "value_base": 0.50,                # overridden by YAML config
            "value_strength_scale": 0.30,
            "bluff": 0.65,
            "blocking": 0.29,                   # overridden by YAML config
            "generic": 0.55,                     # overridden by YAML config
        },
        "river": {
            "value_strong_base": 0.75,           # overridden by YAML config
            "value_strong_scale": 0.25,          # overridden by YAML config
            "value_thin_base": 0.50,             # overridden by YAML config
            "value_thin_scale": 0.16,            # overridden by YAML config
            "bluff_base": 0.75,
            "bluff_polarization": 0.75,
            "blocking": 0.25,                    # overridden by YAML config
            "generic": 0.60,                     # overridden by YAML config
        },
        "bluff": {
            "base_prob_heads_up": 0.12,
            "base_prob_multiway": 0.05,
            "wet_modifier": 0.5,
            "river_boost": 1.3,
            "scare_card_freq": 0.25,
        },
    },

    "spr": {
        "low_threshold": 6.0,
        "high_threshold": 13.0,
        "committed_strength": 0.50,
        "marginal_strength": 0.65,               # overridden by YAML config
        "uncommitted_strength": 0.80,             # overridden by YAML config
    },

    "jam_fold": {
        "spr_threshold": 3.0,
        "spr_ultra_low": 2.0,
        # T1: SPR-Aware Jam Thresholds (committee-corrected)
        # was 0.60/0.55 → now 0.58/0.57 (variance reduction)
        "jam_threshold_default": 0.58,
        "jam_threshold_ultra_low": 0.57,
        "station_threshold_modifier": -0.03,
        "call_equity_spr_under_2": 0.40,
        "call_equity_spr_under_3": 0.45,
        "combo_draw_boost": 0.10,
        "strong_draw_boost": 0.05,
        "allow_draw_call": True,
        "mc_simulations": 200,
        "description": "Binary jam-or-fold mode for SPR < 3 — no intermediate sizing",
    },

    "pot_odds": {
        "implied_odds_pot_fraction": 0.5,         # overridden by YAML config
        "implied_odds_stack_fraction": 0.3,       # overridden by YAML config
        "equity_discount_for_implied": 0.85,      # overridden by YAML config
    },

    "decision_engine": {
        "raise_threshold_no_bet": 0.70,          # overridden by YAML config
        "semibluff_threshold_no_bet": 0.40,        # overridden by YAML config
        "semibluff_bluff_mult_min": 1.0,           # overridden by YAML config
        "raise_threshold_facing": 0.65,            # overridden by YAML config
        "call_threshold_facing": 0.35,             # overridden by YAML config
        "all_in_threshold_facing": 0.0,
        "value_width_modulation": 0.15,            # overridden by YAML config
        "never_bluff_strength_factor": 0.3,        # overridden by YAML config
        "bluff_boost_min_strength": 0.3,           # overridden by YAML config
        "bluff_boost_max_strength": 0.5,           # overridden by YAML config
        "bluff_boost_modulation": 0.1,
        "raise_base_fraction": 0.5,                # overridden by YAML config
        "raise_strength_scale": 0.5,               # overridden by YAML config
        "cbet_frequency_mult_threshold": 1.0,
        "cbet_size_modifier": 0.7,                 # overridden by YAML config
    },

    "tournament_risk_overlay": {
        "enabled": True,
        "contexts": [
            {
                "name": "tournament",
                "competition_name_keywords": ["tournament"],
                "min_stack_multiple": 6.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            },
            {
                "name": "playground",
                "competition_name_keywords": ["playground"],
                "min_stack_multiple": 1.0,
                "max_risk_pct_big_stack": 0.20,
                "max_facing_bb_big_stack": 25.0,
                "premium_preflop_hands": ["AA", "KK"],
                "allow_postflop_relative_strength": ["NUTS"],
            },
        ],
    },

    "panel_exploits": {
        "STATION": {
            "value_sizing_multiplier": 1.5,
            "bluff_freq_modifier": 0.3,
            "river_overbet_freq": 0.40,
            "jam_width_modifier": 1.3,
        },
        "ROCK": {
            "bluff_freq_modifier": 1.5,
            "value_sizing_multiplier": 0.75,
            "steal_wide": True,
        },
        "TAG": {
            "value_sizing_multiplier": 1.0,
            "bluff_freq_modifier": 0.8,
        },
        "LAG": {
            "call_down_lighter": True,
            "trap_with_nuts": True,
        },
        "MANIAC": {
            "tighten_preflop": True,
            "value_sizing_multiplier": 1.3,
        },
        "default_station": {
            "value_sizing_multiplier": 1.5,
            "bluff_freq_modifier": 0.5,
            "river_overbet_freq": 0.40,
        },
        "tight_folder": {
            "bluff_freq_modifier": 1.5,
            "value_sizing_multiplier": 0.75,
        },
        "lag_adjusted": {
            "value_sizing_multiplier": 1.2,
            "bluff_freq_modifier": 0.7,
            "check_raise_freq": 0.30,
        },
        "rock_adjusted": {
            "bluff_freq_modifier": 2.0,
            "steal_width": 1.5,
            "respect_aggression": True,
        },
    },

    "board_texture": {
        "high_rank_threshold": 8,
    },
}


# ---------------------------------------------------------------------------
# Deep merge utility
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict.

    - Dict keys present in both: recurse.
    - Non-dict keys in *override* replace those in *base*.
    - Keys only in *base* are kept.
    - Keys only in *override* are added (allows extending the schema).
    """
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Keys that represent thresholds and should be in [0, 1]
_THRESHOLD_KEYS = [
    "equity.all_in_threshold",
    "equity.jam_threshold_spr3",
    "equity.jam_threshold_spr2",
    "equity.value_bet_threshold",
    "equity.call_threshold",
    "equity.bluff_threshold",
    "equity.min_bluff_freq",
    "equity.premium_equity_override",
    "equity.strong_equity_override",
    "equity.weak_equity_floor",
    "postflop.check_raise.min_ehs",
    "postflop.multi_street.pot_commitment_threshold",
    "postflop.bluff.scare_card_freq",
    "postflop.river_overbet_min_ehs",
    "preflop.vpip_target_station",
    "preflop.vpip_target_tag",
    "preflop.vpip_target_rock",
]

# Keys that represent multipliers and should be > 0
_MULTIPLIER_KEYS = [
    "preflop.threebet_multiplier",
    "preflop.fourbet_multiplier",
    "preflop.3bet_multiplier_station",
    "preflop.3bet_multiplier_standard",
    "preflop.iso_raise_per_limper",
    "preflop.limper_add_bb",
    "postflop.check_raise.multiplier",
]


def _validate_ranges(data: Dict[str, Any], path: str = "") -> List[str]:
    """Return a list of warning/error strings for suspicious values."""
    warnings: List[str] = []

    # --- Check thresholds in [0, 1] ---
    for key_path in _THRESHOLD_KEYS:
        val = _get_by_path(data, key_path)
        if val is not None:
            if not isinstance(val, (int, float)):
                warnings.append(f"{key_path} = {val!r} — expected a number")
            elif val < 0 or val > 1:
                warnings.append(f"{key_path} = {val} — threshold must be in [0, 1]")

    # --- Check multipliers > 0 ---
    for key_path in _MULTIPLIER_KEYS:
        val = _get_by_path(data, key_path)
        if val is not None:
            if not isinstance(val, (int, float)):
                warnings.append(f"{key_path} = {val!r} — expected a number")
            elif val <= 0:
                warnings.append(f"{key_path} = {val} — multiplier must be > 0")

    # --- Check panel exploit multipliers ---
    panel = data.get("panel_exploits", {})
    for bot_type, exploit in panel.items():
        if not isinstance(exploit, dict):
            continue
        for sub_key in ("value_sizing_multiplier", "jam_width_modifier"):
            val = exploit.get(sub_key)
            if val is not None and isinstance(val, (int, float)) and val <= 0:
                warnings.append(f"panel_exploits.{bot_type}.{sub_key} = {val} — multiplier must be > 0")
        for sub_key in ("bluff_freq_modifier", "river_overbet_freq"):
            val = exploit.get(sub_key)
            if val is not None and isinstance(val, (int, float)) and val < 0:
                warnings.append(f"panel_exploits.{bot_type}.{sub_key} = {val} — must be >= 0")

    # --- Check open sizes are positive (except BB which can be 0) ---
    for pos, size in data.get("preflop", {}).get("open_sizes", {}).items():
        if not isinstance(size, (int, float)):
            warnings.append(f"preflop.open_sizes.{pos} = {size!r} — expected a number")
        elif pos != "BB" and size <= 0:
            warnings.append(f"preflop.open_sizes.{pos} = {size} — must be positive")
        elif pos == "BB" and size < 0:
            warnings.append(f"preflop.open_sizes.BB = {size} — must be >= 0")

    # --- Check bluff probabilities are non-negative ---
    for key in ("base_prob_heads_up", "base_prob_multiway", "wet_modifier", "river_boost"):
        val = data.get("postflop", {}).get("bluff", {}).get(key)
        if val is not None and isinstance(val, (int, float)) and val < 0:
            warnings.append(f"postflop.bluff.{key} = {val} — negative probability")

    # --- Check monotonic threshold ordering ---
    equity = data.get("equity", {})
    thresholds = [
        ("bluff_threshold", equity.get("bluff_threshold", 0.15)),
        ("call_threshold", equity.get("call_threshold", 0.40)),
        ("value_bet_threshold", equity.get("value_bet_threshold", 0.65)),
        ("all_in_threshold", equity.get("all_in_threshold", 0.82)),
    ]
    for i in range(len(thresholds) - 1):
        name_lo, val_lo = thresholds[i]
        name_hi, val_hi = thresholds[i + 1]
        if val_lo >= val_hi:
            warnings.append(
                f"equity.{name_lo} ({val_lo}) >= equity.{name_hi} ({val_hi}) "
                f"— thresholds should be ordered: bluff < call < value < all_in"
            )

    # --- SPR thresholds ---
    spr = data.get("spr", {})
    low = spr.get("low_threshold", 6.0)
    high = spr.get("high_threshold", 13.0)
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low >= high:
        warnings.append(f"spr.low_threshold ({low}) >= spr.high_threshold ({high})")

    return warnings


def _get_by_path(data: Dict[str, Any], path: str) -> Any:
    """Get a value from a nested dict by dot-separated path."""
    keys = path.split(".")
    node = data
    for key in keys:
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return None
    return node


# ---------------------------------------------------------------------------
# StrategyProfile class
# ---------------------------------------------------------------------------

class StrategyProfile:
    """Hot-reloadable strategy configuration loaded from YAML.

    Typical usage::

        profile = StrategyProfile.load("strategy_profile.yaml")
        all_in = profile.equity_all_in_threshold()
        profile.reload_if_valid()  # safe hot-reload from disk
    """

    def __init__(self, path: Optional[str] = None, data: Optional[Dict[str, Any]] = None):
        """Create a StrategyProfile.

        Args:
            path: Path to the YAML file. If None, uses defaults only.
            data: Pre-loaded dict (used internally for testing).
                  If provided, *path* is still tracked for reload purposes.
        """
        self._path = Path(path) if path else None
        self._mtime: float = 0.0
        self._data: Dict[str, Any] = {}

        if data is not None:
            self._data = _deep_merge(DEFAULTS, data)
        elif self._path and self._path.exists():
            self._load_from_disk()
        else:
            self._data = copy.deepcopy(DEFAULTS)
            if self._path:
                logger.warning("Strategy profile path %s does not exist; using defaults", self._path)

        self._warn_on_issues()

    # ------------------------------------------------------------------
    # Load / reload
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        """Read the YAML file and merge with defaults."""
        if not self._path or not self._path.exists():
            return
        try:
            raw_text = self._path.read_text(encoding="utf-8")
            raw_data = yaml.safe_load(raw_text) or {}
            if not isinstance(raw_data, dict):
                logger.error("Strategy profile YAML root must be a dict, got %s", type(raw_data).__name__)
                raw_data = {}
            self._data = _deep_merge(DEFAULTS, raw_data)
            self._mtime = self._path.stat().st_mtime
            logger.info("Loaded strategy profile v%s from %s", self._data.get("version", "?"), self._path)
        except Exception as exc:
            logger.error("Failed to load strategy profile from %s: %s", self._path, exc)
            if not self._data:
                self._data = copy.deepcopy(DEFAULTS)

    def reload(self, force: bool = False) -> bool:
        """Re-read the YAML from disk if it has been modified.

        Args:
            force: If True, reload regardless of mtime.

        Returns:
            True if the file was reloaded, False if skipped (unchanged).
        """
        if not self._path or not self._path.exists():
            return False

        try:
            current_mtime = self._path.stat().st_mtime
        except OSError:
            return False

        if not force and current_mtime == self._mtime:
            return False

        self._load_from_disk()
        return True

    def reload_if_valid(self, force: bool = False) -> bool:
        """Re-read the YAML from disk only if the new config passes validation.

        If validation fails, keeps the previous config and logs errors.
        Only applies between hands — call this from the game loop.

        Args:
            force: If True, reload regardless of mtime.

        Returns:
            True if the file was reloaded (and validated), False otherwise.
        """
        if not self._path or not self._path.exists():
            return False

        try:
            current_mtime = self._path.stat().st_mtime
        except OSError:
            return False

        if not force and current_mtime == self._mtime:
            return False

        # Read and validate BEFORE replacing current data
        try:
            raw_text = self._path.read_text(encoding="utf-8")
            raw_data = yaml.safe_load(raw_text) or {}
            if not isinstance(raw_data, dict):
                logger.error("Strategy profile reload rejected: YAML root must be a dict, got %s",
                             type(raw_data).__name__)
                return False

            candidate = _deep_merge(DEFAULTS, raw_data)
            validation_warnings = _validate_ranges(candidate)

            if validation_warnings:
                logger.error("Strategy profile reload rejected — validation errors:")
                for w in validation_warnings:
                    logger.error("  - %s", w)
                return False

            # Validation passed — apply the new config
            self._data = candidate
            self._mtime = self._path.stat().st_mtime
            logger.info("Reloaded strategy profile v%s from %s (validated OK)",
                        self._data.get("version", "?"), self._path)
            return True

        except Exception as exc:
            logger.error("Strategy profile reload failed from %s: %s", self._path, exc)
            return False

    def is_stale(self) -> bool:
        """Check if the on-disk file is newer than our loaded copy."""
        if not self._path or not self._path.exists():
            return False
        try:
            return self._path.stat().st_mtime > self._mtime
        except OSError:
            return False

    # ------------------------------------------------------------------
    # Class-level convenience: load()
    # ------------------------------------------------------------------

    _instance: Optional["StrategyProfile"] = None

    @classmethod
    def load(cls, path: str = "strategy_profile.yaml") -> "StrategyProfile":
        """Load (or return cached) StrategyProfile from the given path."""
        if cls._instance is None or (cls._instance._path and str(cls._instance._path) != path):
            cls._instance = cls(path=path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Clear the cached singleton (mainly for testing)."""
        cls._instance = None

    # ------------------------------------------------------------------
    # Generic accessors
    # ------------------------------------------------------------------

    @property
    def data(self) -> Dict[str, Any]:
        """Raw merged data dict (read-only copy)."""
        return copy.deepcopy(self._data)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Get a value by dotted key path, e.g. 'equity.all_in_threshold'.

        Args:
            dotted_key: Dot-separated path into the config tree.
            default: Value returned if key not found.

        Returns:
            The config value, or *default*.
        """
        keys = dotted_key.split(".")
        node = self._data
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return copy.deepcopy(node) if isinstance(node, (dict, list)) else node

    def section(self, name: str) -> Dict[str, Any]:
        """Return a deep copy of a top-level section."""
        sec = self._data.get(name, {})
        return copy.deepcopy(sec) if isinstance(sec, dict) else sec

    # ------------------------------------------------------------------
    # Typed accessors — equity
    # ------------------------------------------------------------------

    @property
    def version(self) -> str:
        return self._data.get("version", "unknown")

    @property
    def description(self) -> str:
        return self._data.get("description", "")

    def equity_mc_simulations(self) -> int:
        return self.get("equity.mc_simulations", 300)

    def equity_mc_min_simulations(self) -> int:
        return self.get("equity.mc_min_simulations", 50)

    def equity_all_in_threshold(self) -> float:
        return self.get("equity.all_in_threshold", 0.82)

    def equity_jam_threshold_spr3(self) -> float:
        return self.get("equity.jam_threshold_spr3", 0.60)

    def equity_jam_threshold_spr2(self) -> float:
        return self.get("equity.jam_threshold_spr2", 0.55)

    def equity_value_bet_threshold(self) -> float:
        return self.get("equity.value_bet_threshold", 0.65)

    def equity_call_threshold(self) -> float:
        return self.get("equity.call_threshold", 0.40)

    def equity_bluff_threshold(self) -> float:
        return self.get("equity.bluff_threshold", 0.15)

    def equity_min_bluff_freq(self) -> float:
        return self.get("equity.min_bluff_freq", 0.03)

    def equity_premium_override(self) -> float:
        return self.get("equity.premium_equity_override", 0.85)

    def equity_strong_override(self) -> float:
        return self.get("equity.strong_equity_override", 0.75)

    def equity_weak_floor(self) -> float:
        return self.get("equity.weak_equity_floor", 0.20)

    # ------------------------------------------------------------------
    # Typed accessors — preflop
    # ------------------------------------------------------------------

    def preflop_vpip_target(self, opponent_type: str = "tag") -> float:
        """Get VPIP target for a given opponent type."""
        key_map = {"station": "preflop.vpip_target_station",
                   "tag": "preflop.vpip_target_tag",
                   "rock": "preflop.vpip_target_rock"}
        return self.get(key_map.get(opponent_type, "preflop.vpip_target_tag"), 0.25)

    def preflop_open_size(self, position: str) -> float:
        return self.get(f"preflop.open_sizes.{position}", 2.5)

    def preflop_threebet_multiplier(self, vs_station: bool = False) -> float:
        if vs_station:
            return self.get("preflop.3bet_multiplier_station",
                            self.get("preflop.threebet_multiplier", 3.0))
        return self.get("preflop.threebet_multiplier", 3.0)

    def preflop_fourbet_multiplier(self) -> float:
        return self.get("preflop.fourbet_multiplier", 2.5)

    def preflop_iso_raise_per_limper(self) -> float:
        return self.get("preflop.iso_raise_per_limper", 2.5)

    def preflop_limper_add_bb(self) -> float:
        return self.get("preflop.limper_add_bb", 1.0)

    def preflop_short_stack_threshold(self) -> int:
        return self.get("preflop.short_stack_threshold", 20)

    def preflop_deep_stack_threshold(self) -> int:
        return self.get("preflop.deep_stack_threshold", 50)

    def preflop_short_stack_max_group(self) -> int:
        return self.get("preflop.short_stack_max_group", 4)

    def preflop_deep_stack_max_group(self) -> int:
        return self.get("preflop.deep_stack_max_group", 6)

    # ------------------------------------------------------------------
    # Typed accessors — postflop
    # ------------------------------------------------------------------

    def postflop_cbet_freq(self, texture: str) -> float:
        return self.get(f"postflop.cbet_freq.{texture}", 0.5)

    def postflop_jam_spr_threshold(self) -> float:
        # Check sizing.jam_spr_threshold first (preferred), then top-level
        val = self.get("postflop.sizing.jam_spr_threshold", None)
        if val is not None:
            return val
        return self.get("postflop.jam_spr_threshold", 3.0)

    def postflop_spr_shove_strong(self) -> float:
        return self.get("postflop.spr_shove_strong", 1.0)

    def postflop_committed_ratio(self) -> float:
        return self.get("postflop.committed_ratio", 0.70)

    def postflop_check_raise_enabled(self) -> bool:
        return self.get("postflop.check_raise.enabled", True)

    def postflop_check_raise_min_ehs(self) -> float:
        return self.get("postflop.check_raise.min_ehs", 0.70)

    def postflop_check_raise_multiplier(self) -> float:
        return self.get("postflop.check_raise.multiplier", 2.5)

    def postflop_bluff_prob(self, heads_up: bool = True, is_wet: bool = False,
                            is_river: bool = False) -> float:
        """Compute the bluff probability for a given situation."""
        base = self.get(
            "postflop.bluff.base_prob_heads_up" if heads_up
            else "postflop.bluff.base_prob_multiway",
            0.12 if heads_up else 0.05,
        )
        if is_wet:
            base *= self.get("postflop.bluff.wet_modifier", 0.5)
        if is_river:
            base *= self.get("postflop.bluff.river_boost", 1.3)
        return min(base, 1.0)

    # ------------------------------------------------------------------
    # Typed accessors — SPR
    # ------------------------------------------------------------------

    def spr_low_threshold(self) -> float:
        return self.get("spr.low_threshold", 6.0)

    def spr_high_threshold(self) -> float:
        return self.get("spr.high_threshold", 13.0)

    def spr_committed_strength(self) -> float:
        return self.get("spr.committed_strength", 0.50)

    def spr_marginal_strength(self) -> float:
        return self.get("spr.marginal_strength", 0.65)

    def spr_uncommitted_strength(self) -> float:
        return self.get("spr.uncommitted_strength", 0.80)

    # ------------------------------------------------------------------
    # Typed accessors — jam-or-fold
    # ------------------------------------------------------------------

    def jam_fold_spr_threshold(self) -> float:
        return self.get("jam_fold.spr_threshold", 3.0)

    def jam_fold_spr_ultra_low(self) -> float:
        return self.get("jam_fold.spr_ultra_low", 2.0)

    def jam_fold_threshold_default(self) -> float:
        # T1-adjusted: was 0.60 → 0.58
        return self.get("jam_fold.jam_threshold_default", 0.58)

    def jam_fold_threshold_ultra_low(self) -> float:
        # T1-adjusted: was 0.55 → 0.57
        return self.get("jam_fold.jam_threshold_ultra_low", 0.57)

    def jam_fold_station_modifier(self) -> float:
        return self.get("jam_fold.station_threshold_modifier", -0.03)

    def jam_fold_combo_draw_boost(self) -> float:
        return self.get("jam_fold.combo_draw_boost", 0.10)

    def jam_fold_strong_draw_boost(self) -> float:
        return self.get("jam_fold.strong_draw_boost", 0.05)

    def jam_fold_mc_simulations(self) -> int:
        return self.get("jam_fold.mc_simulations", 200)

    # ------------------------------------------------------------------
    # Typed accessors — decision engine
    # ------------------------------------------------------------------

    def de_raise_threshold_no_bet(self) -> float:
        return self.get("decision_engine.raise_threshold_no_bet", 0.70)

    def de_raise_threshold_facing(self) -> float:
        return self.get("decision_engine.raise_threshold_facing", 0.65)

    def de_call_threshold_facing(self) -> float:
        return self.get("decision_engine.call_threshold_facing", 0.35)

    # ------------------------------------------------------------------
    # Typed accessors — panel exploits
    # ------------------------------------------------------------------

    def panel_exploit(self, bot_type: str) -> Dict[str, Any]:
        """Get exploit adjustments for a specific bot type.

        Returns a dict with keys like value_sizing_multiplier, bluff_freq_modifier, etc.
        Returns empty dict if the bot_type is not configured.
        """
        exploit = self.get(f"panel_exploits.{bot_type}", {})
        return exploit if isinstance(exploit, dict) else {}

    # ------------------------------------------------------------------
    # Validation / warnings
    # ------------------------------------------------------------------

    def _warn_on_issues(self) -> None:
        """Log warnings for suspicious config values."""
        warnings = _validate_ranges(self._data)
        for w in warnings:
            logger.warning("Strategy profile: %s", w)

    def validate(self) -> List[str]:
        """Public validation — returns list of warning strings."""
        return _validate_ranges(self._data)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"StrategyProfile(version={self.version!r}, "
            f"path={str(self._path) if self._path else 'defaults-only'})"
        )
