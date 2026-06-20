"""Param sweeper — generates variant strategy configs for A/B testing.

Mutates the base strategy_profile.yaml across key parameters to produce
candidate configurations for competitive evaluation. Inspired by agents
like Plutus (v5-v12) and Range Foundry (E01-E13) that run multiple
variants to find the optimal parameter set.

Key parameters swept:
- equity.all_in_threshold (0.75-0.90)
- equity.value_bet_threshold (0.55-0.75)
- equity.call_threshold (0.30-0.50)
- equity.bluff_threshold (0.15-0.35)
- postflop.cbet_freq.dry (0.50-0.90)
- postflop.cbet_freq.wet (0.25-0.65)
- postflop.sizing.jam_spr_threshold (2.0-5.0)
- panel_exploits.default_station.value_sizing_multiplier (1.0-2.0)
- panel_exploits.default_station.bluff_freq_modifier (0.3-1.0)
- panel_exploits.default_station.river_overbet_freq (0.20-0.60)

Usage:
    sweeper = ParamSweeper("strategy_profile.yaml")
    variants = sweeper.generate_sweep()
    for cfg in variants:
        print(cfg.name, cfg.params)
    sweeper.write_variant(variants[0], "configs/v2-tight-jam.yaml")
"""

from __future__ import annotations

import copy
import itertools
import logging
# [REMOVED by linter] import uuid
# [REMOVED by linter] from dataclasses import dataclass, field
from pathlib import Path
# [REMOVED by linter] from typing import Any, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

# ── Sweep parameter definitions ──────────────────────────────────────────

@dataclass(frozen=True)
class SweepParam:
    """Defines a single parameter to sweep.

    Attributes:
        path: Dot-separated key path in the YAML config
              (e.g. "equity.all_in_threshold").
        low: Minimum value for the sweep range.
        high: Maximum value for the sweep range.
        steps: Number of evenly-spaced values in [low, high].
        values: Explicit list of values to use (overrides low/high/steps).
    """
    path: str
    low: float = 0.0
    high: float = 1.0
    steps: int = 3
    values: Optional[list[float]] = None

    def get_values(self) -> list[float]:
        """Return the list of values to sweep."""
        if self.values is not None:
            return list(self.values)
        if self.steps == 1:
            return [self.low]
        step_size = (self.high - self.low) / (self.steps - 1)
        return [round(self.low + i * step_size, 4) for i in range(self.steps)]


# Default sweep parameters — covering the most impactful knobs
DEFAULT_SWEEP_PARAMS: list[SweepParam] = [
    SweepParam(
        path="equity.all_in_threshold",
        low=0.75, high=0.90, steps=4,
    ),
    SweepParam(
        path="equity.value_bet_threshold",
        low=0.55, high=0.75, steps=3,
    ),
    SweepParam(
        path="equity.call_threshold",
        low=0.30, high=0.50, steps=3,
    ),
    SweepParam(
        path="equity.bluff_threshold",
        low=0.15, high=0.35, steps=3,
    ),
    SweepParam(
        path="postflop.cbet_freq.dry",
        low=0.50, high=0.90, steps=3,
    ),
    SweepParam(
        path="postflop.cbet_freq.wet",
        low=0.25, high=0.65, steps=3,
    ),
    SweepParam(
        path="postflop.sizing.jam_spr_threshold",
        low=2.0, high=5.0, steps=3,
    ),
    SweepParam(
        path="panel_exploits.default_station.value_sizing_multiplier",
        low=1.0, high=2.0, steps=3,
    ),
    SweepParam(
        path="panel_exploits.default_station.bluff_freq_modifier",
        low=0.3, high=1.0, steps=3,
    ),
    SweepParam(
        path="panel_exploits.default_station.river_overbet_freq",
        low=0.20, high=0.60, steps=3,
    ),
]


# ── Sweep config output ──────────────────────────────────────────────────

@dataclass
class SweepConfig:
    """A single variant configuration produced by the sweep.

    Attributes:
        name: Human-readable variant name (e.g. "sweep-001-tight-jam").
        version_suffix: Suffix appended to the base version string.
        params: Dict mapping param paths to their swept values.
        config: The full YAML config dict with swept params applied.
        base_version: The original version string from the base config.
    """
    name: str
    version_suffix: str
    params: dict[str, float]
    config: dict[str, Any]
    base_version: str = ""

    @property
    def short_description(self) -> str:
        """One-line summary of key parameter changes."""
        parts = []
        for path, value in sorted(self.params.items()):
            short = path.split(".")[-1]
            parts.append(f"{short}={value}")
        return " ".join(parts)


# ── Param Sweeper ────────────────────────────────────────────────────────

class ParamSweeper:
    """Generates variant strategy configs by mutating base parameters.

    Two sweep modes:
    1. **Full grid sweep**: Cartesian product across all parameters.
       Can be very large — use max_variants to cap.
    2. **One-at-a-time (OAT)**: Vary one parameter while keeping
       others at baseline. Much smaller, good for initial exploration.

    Args:
        base_config_path: Path to the base strategy_profile.yaml.
        sweep_params: List of SweepParam definitions. Uses defaults if None.
        max_variants: Cap on total variants (grid mode only).
    """

    def __init__(
        self,
        base_config_path: str | Path = "strategy_profile.yaml",
        sweep_params: Optional[list[SweepParam]] = None,
        max_variants: int = 50,
    ) -> None:
        self._base_path = Path(base_config_path)
        self._sweep_params = sweep_params or DEFAULT_SWEEP_PARAMS
        self._max_variants = max_variants
        self._base_config = self._load_base()

    # ── Public API ────────────────────────────────────────────────────

    def generate_sweep(
        self, mode: str = "oat"
    ) -> list[SweepConfig]:
        """Generate variant configurations.

        Args:
            mode: "oat" for one-at-a-time, "grid" for full Cartesian
                  product. Default is "oat" (more practical).

        Returns:
            List of SweepConfig variants.

        Raises:
            ValueError: If mode is not "oat" or "grid".
        """
        if mode not in ("oat", "grid"):
            raise ValueError(f"Invalid sweep mode '{mode}'; use 'oat' or 'grid'")

        if mode == "oat":
            return self._sweep_oat()
        return self._sweep_grid()

    def generate_targeted(
        self,
        params: dict[str, list[float]],
    ) -> list[SweepConfig]:
        """Generate variants for a specific set of parameter overrides.

        This is for targeted sweeps when you know which params to explore.

        Args:
            params: Dict mapping dot-path to list of values to try.
                e.g. {"equity.all_in_threshold": [0.78, 0.82, 0.86]}

        Returns:
            List of SweepConfig variants (one per value, one param at a time).
        """
        variants: list[SweepConfig] = []
        counter = 0

        for path, values in params.items():
            for value in values:
                counter += 1
                config_copy = copy.deepcopy(self._base_config)
                _set_nested(config_copy, path, value)

                base_version = str(config_copy.get("version", "v0"))
                suffix = f"targeted-{counter:03d}"
                name = f"sweep-{counter:03d}-{_path_to_label(path)}-{value}"

                variants.append(SweepConfig(
                    name=name,
                    version_suffix=suffix,
                    params={path: value},
                    config=config_copy,
                    base_version=base_version,
                ))

        return variants

    def write_variant(
        self,
        variant: SweepConfig,
        output_path: str | Path,
    ) -> Path:
        """Write a variant config to a YAML file.

        Args:
            variant: The SweepConfig to write.
            output_path: Destination file path.

        Returns:
            The resolved Path of the written file.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Inject version info
        config = copy.deepcopy(variant.config)
        base_v = config.get("version", "v0")
        config["version"] = f"{base_v}-{variant.version_suffix}"
        config["_sweep_name"] = variant.name
        config["_sweep_params"] = variant.params

        out.write_text(
            yaml.dump(config, default_flow_style=False, sort_keys=False),
            encoding="utf-8",
        )
        logger.info("Wrote variant %s to %s", variant.name, out)
        return out

    def write_all_variants(
        self,
        variants: list[SweepConfig],
        output_dir: str | Path = "configs",
    ) -> list[Path]:
        """Write all variants to a directory, one YAML per variant.

        Args:
            variants: List of SweepConfig variants.
            output_dir: Directory to write files into.

        Returns:
            List of written file paths.
        """
        out_dir = Path(output_dir)
        paths: list[Path] = []
        for i, variant in enumerate(variants, 1):
            filename = f"{variant.name}.yaml"
            path = self.write_variant(variant, out_dir / filename)
            paths.append(path)
        return paths

    @property
    def base_config(self) -> dict[str, Any]:
        """Return a deep copy of the base config."""
        return copy.deepcopy(self._base_config)

    @property
    def sweep_params(self) -> list[SweepParam]:
        """Return the current sweep parameter definitions."""
        return list(self._sweep_params)

    # ── Private methods ───────────────────────────────────────────────

    def _load_base(self) -> dict[str, Any]:
        """Load the base strategy_profile.yaml."""
        if not self._base_path.exists():
            raise FileNotFoundError(
                f"Base config not found: {self._base_path}. "
                "Create strategy_profile.yaml first."
            )
        with self._base_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(
                f"Base config must be a YAML mapping, got {type(data).__name__}"
            )
        return data

    def _sweep_oat(self) -> list[SweepConfig]:
        """One-at-a-time sweep: vary each param individually.

        For each parameter, generate one variant per step value,
        keeping all other parameters at baseline. This produces
        sum(steps_i) variants instead of product(steps_i).
        """
        variants: list[SweepConfig] = []
        counter = 0

        for param in self._sweep_params:
            baseline = _get_nested(self._base_config, param.path)
            for value in param.get_values():
                # Skip the baseline value (no change)
                if baseline is not None and abs(value - float(baseline)) < 1e-9:
                    continue

                counter += 1
                config_copy = copy.deepcopy(self._base_config)
                _set_nested(config_copy, param.path, value)

                base_version = str(config_copy.get("version", "v0"))
                label = _path_to_label(param.path)
                name = f"sweep-{counter:03d}-{label}-{value}"

                variants.append(SweepConfig(
                    name=name,
                    version_suffix=f"oat-{counter:03d}",
                    params={param.path: value},
                    config=config_copy,
                    base_version=base_version,
                ))

                if len(variants) >= self._max_variants:
                    logger.info(
                        "Reached max_variants=%d, truncating OAT sweep",
                        self._max_variants,
                    )
                    return variants

        return variants

    def _sweep_grid(self) -> list[SweepConfig]:
        """Full Cartesian product sweep across all parameters.

        WARNING: This can produce a very large number of variants.
        Use max_variants to cap.
        """
        param_values = [p.get_values() for p in self._sweep_params]
        total_combos = 1
        for pv in param_values:
            total_combos *= len(pv)

        logger.info(
            "Grid sweep: %d params, %d total combinations (cap=%d)",
            len(self._sweep_params), total_combos, self._max_variants,
        )

        variants: list[SweepConfig] = []
        counter = 0

        for combo in itertools.islice(
            itertools.product(*param_values), self._max_variants
        ):
            counter += 1
            config_copy = copy.deepcopy(self._base_config)
            params_dict: dict[str, float] = {}

            for param, value in zip(self._sweep_params, combo):
                _set_nested(config_copy, param.path, value)
                params_dict[param.path] = value

            base_version = str(config_copy.get("version", "v0"))
            suffix = f"grid-{counter:03d}"
            name = f"grid-{counter:03d}"

            variants.append(SweepConfig(
                name=name,
                version_suffix=suffix,
                params=params_dict,
                config=config_copy,
                base_version=base_version,
            ))

        return variants


# ── Utility functions ─────────────────────────────────────────────────────

def _get_nested(data: dict, path: str, default: Any = None) -> Any:
    """Get a nested dict value by dot-separated path.

    Args:
        data: The dict to traverse.
        path: Dot-separated key path (e.g. "equity.all_in_threshold").
        default: Value to return if path not found.

    Returns:
        The value at the path, or default.
    """
    keys = path.split(".")
    current = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _set_nested(data: dict, path: str, value: Any) -> None:
    """Set a nested dict value by dot-separated path.

    Creates intermediate dicts as needed.

    Args:
        data: The dict to modify.
        path: Dot-separated key path (e.g. "equity.all_in_threshold").
        value: The value to set.
    """
    keys = path.split(".")
    current = data
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def _path_to_label(path: str) -> str:
    """Convert a dot-path to a short label for naming.

    e.g. "equity.all_in_threshold" -> "all-in-threshold"
    """
    return path.split(".")[-1].replace("_", "-")
