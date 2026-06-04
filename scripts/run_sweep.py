#!/usr/bin/env python3
"""Multi-benchmark parameter sweep runner.

Generates variant strategy configs from a base strategy_profile.yaml,
runs the poker bot with each variant, captures the adjusted bb/100
result, and prints a ranked summary table.

Usage:
    # Sweep a single parameter across 3 values:
    python scripts/run_sweep.py \
        --params 'postflop.bluff.base_prob_heads_up=0.15,0.25,0.35'

    # Sweep multiple parameters:
    python scripts/run_sweep.py \
        --params 'postflop.bluff.base_prob_heads_up=0.15,0.25,0.35' \
                 'postflop.check_raise.min_ehs=0.60,0.70,0.80'

    # Run 2 benchmarks concurrently:
    python scripts/run_sweep.py \
        --params 'equity.all_in_threshold=0.78,0.82,0.86' \
        --parallel 2

    # Use a custom base config and competition ID:
    python scripts/run_sweep.py \
        --base-config configs/my_profile.yaml \
        --competition-id eval-s1 \
        --params 'equity.value_bet_threshold=0.55,0.65,0.75'
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_CONFIG = PROJECT_ROOT / "strategy_profile.yaml"
PYTHON_BIN = str(PROJECT_ROOT / ".venv" / "bin" / "python")
BOT_MODULE = "src.main"

# Regex to capture adjustedBbPer100 from bot stdout
# Matches lines like: "adjustedBbPer100": 42.5  or  adjustedBbPer100=42.5
ADJ_BB_RE = re.compile(
    r"adjuste?[dD]?[bB]b[pP]er100[\":\s=]+(-?[\d.]+)", re.IGNORECASE
)
# Also capture from the final JSON result line
FINAL_RESULT_RE = re.compile(
    r"adjustedBbPer100[\":\s]+(-?[\d.]+)", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    """Result from a single benchmark run."""
    variant_name: str
    params: Dict[str, float]
    config_path: str
    adjusted_bb_per_100: Optional[float] = None
    raw_bb_per_100: Optional[float] = None
    completed_hands: int = 0
    status: str = "pending"
    error: Optional[str] = None
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Param parsing
# ---------------------------------------------------------------------------

def parse_param_overrides(params_args: List[str]) -> Dict[str, List[float]]:
    """Parse --params arguments like 'path=v1,v2,v3'.

    Args:
        params_args: List of strings in format 'dot.path=val1,val2,val3'

    Returns:
        Dict mapping dot-path to list of float values.

    Raises:
        ValueError: If a param string has invalid format.
    """
    result: Dict[str, List[float]] = {}
    for arg in params_args:
        if "=" not in arg:
            raise ValueError(
                f"Invalid param format: '{arg}'. "
                f"Expected 'dot.path=val1,val2,val3'"
            )
        path, values_str = arg.split("=", 1)
        path = path.strip()
        try:
            values = [float(v.strip()) for v in values_str.split(",")]
        except ValueError as e:
            raise ValueError(
                f"Invalid values in param '{arg}': {e}"
            ) from e
        if not values:
            raise ValueError(f"No values provided for param '{path}'")
        result[path] = values
    return result


# ---------------------------------------------------------------------------
# Variant generation
# ---------------------------------------------------------------------------

def generate_variants(
    base_config_path: Path,
    param_overrides: Dict[str, List[float]],
    output_dir: Path,
) -> List[Tuple[str, Dict[str, float]]]:
    """Generate variant config YAMLs using ParamSweeper.

    Args:
        base_config_path: Path to the base strategy_profile.yaml.
        param_overrides: Dict mapping dot-path to list of values to try.
        output_dir: Directory to write variant YAML files.

    Returns:
        List of (config_path, params_dict) tuples.
    """
    # Add project root to sys.path so we can import src modules
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.adaptation.param_sweeper import ParamSweeper

    sweeper = ParamSweeper(base_config_path=str(base_config_path))
    variants = sweeper.generate_targeted(params=param_overrides)

    # Write each variant to the output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    variant_specs: List[Tuple[str, Dict[str, float]]] = []

    for variant in variants:
        config_path = output_dir / f"{variant.name}.yaml"
        sweeper.write_variant(variant, str(config_path))
        variant_specs.append((str(config_path), variant.params))

    return variant_specs


# ---------------------------------------------------------------------------
# Single benchmark runner (runs in subprocess)
# ---------------------------------------------------------------------------

def run_benchmark(
    variant_name: str,
    config_path: str,
    params: Dict[str, float],
    competition_id: str,
    state_path: str,
    python_bin: str = PYTHON_BIN,
    cwd: str = str(PROJECT_ROOT),
) -> SweepResult:
    """Run a single benchmark with the given variant config.

    Clears the state file, launches the bot as a subprocess, captures
    stdout, and parses the adjustedBbPer100 result.

    Args:
        variant_name: Human-readable variant name.
        config_path: Path to the variant YAML config.
        params: The parameter overrides for this variant.
        competition_id: Competition ID for the bot.
        state_path: Path to the state file for this run.
        python_bin: Path to the Python interpreter.
        cwd: Working directory for the subprocess.

    Returns:
        SweepResult with the benchmark outcome.
    """
    # Clear any existing state file
    if os.path.exists(state_path):
        os.remove(state_path)

    # Build the command
    cmd = [
        python_bin, "-m", BOT_MODULE,
        "--competition", "eval",
        "--competition-id", competition_id,
        "--strategy-profile", config_path,
        "--state-file", state_path,
        "--verbose",
    ]

    result = SweepResult(
        variant_name=variant_name,
        params=params,
        config_path=config_path,
    )

    start_time = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour max per benchmark
        )
        result.elapsed_seconds = time.time() - start_time

        stdout = proc.stdout
        stderr = proc.stderr

        # Parse adjustedBbPer100 from stdout
        # Look for the final result JSON or log lines
        adj_bb = None
        raw_bb = None
        completed_hands = 0

        # Try to find adjustedBbPer100 in all output
        adj_matches = ADJ_BB_RE.findall(stdout)
        if adj_matches:
            adj_bb = float(adj_matches[-1])  # take the last occurrence

        # Try to find rawBbPer100
        raw_matches = re.findall(
            r"rawBbPer100[\":\s=]+(-?[\d.]+)", stdout, re.IGNORECASE
        )
        if raw_matches:
            raw_bb = float(raw_matches[-1])

        # Try to find completedHands
        hands_matches = re.findall(
            r"completedHands[\":\s=]+(\d+)", stdout, re.IGNORECASE
        )
        if hands_matches:
            completed_hands = int(hands_matches[-1])

        # Also try to parse the final result JSON line
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if "adjustedBbPer100" in line:
                try:
                    # Try to find a JSON blob in the line
                    json_match = re.search(r'\{[^}]*adjustedBbPer100[^}]*\}', line)
                    if json_match:
                        data = json.loads(json_match.group())
                        adj_bb = data.get("adjustedBbPer100", adj_bb)
                        raw_bb = data.get("rawBbPer100", raw_bb)
                        completed_hands = data.get("completedHands", completed_hands)
                except (json.JSONDecodeError, ValueError):
                    pass
                break

        result.adjusted_bb_per_100 = adj_bb
        result.raw_bb_per_100 = raw_bb
        result.completed_hands = completed_hands

        if proc.returncode != 0:
            result.status = "error"
            # Include last few lines of stderr for context
            stderr_tail = stderr.strip().splitlines()[-5:] if stderr.strip() else []
            result.error = (
                f"Bot exited with code {proc.returncode}. "
                f"Last stderr: {chr(10).join(stderr_tail)}"
            )
        elif adj_bb is not None:
            result.status = "completed"
        else:
            result.status = "no_result"
            result.error = "Could not parse adjustedBbPer100 from output"

    except subprocess.TimeoutExpired:
        result.elapsed_seconds = time.time() - start_time
        result.status = "timeout"
        result.error = "Benchmark timed out after 3600s"
    except Exception as e:
        result.elapsed_seconds = time.time() - start_time
        result.status = "error"
        result.error = str(e)

    # Clean up state file
    if os.path.exists(state_path):
        try:
            os.remove(state_path)
        except OSError:
            pass

    return result


def _run_benchmark_worker(args_tuple):
    """Worker function for ProcessPoolExecutor.

    Unpacks a tuple of arguments and calls run_benchmark().
    """
    return run_benchmark(*args_tuple)


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------

def format_results_table(results: List[SweepResult]) -> str:
    """Format sweep results as a ranked table.

    Sorted by adjustedBbPer100 descending. Missing values shown as 'N/A'.

    Args:
        results: List of SweepResult objects.

    Returns:
        Formatted string with the results table.
    """
    # Sort by adjusted bb/100 descending, None values go last
    sorted_results = sorted(
        results,
        key=lambda r: (r.adjusted_bb_per_100 is not None, r.adjusted_bb_per_100 or 0),
        reverse=True,
    )

    lines: List[str] = []
    lines.append("")
    lines.append("=" * 90)
    lines.append("  PARAMETER SWEEP RESULTS — Ranked by adjusted bb/100")
    lines.append("=" * 90)

    # Header
    header = (
        f"{'Rank':<5} "
        f"{'Variant':<40} "
        f"{'adj bb/100':>11} "
        f"{'raw bb/100':>11} "
        f"{'Hands':>6} "
        f"{'Time':>7} "
        f"{'Status':<10}"
    )
    lines.append(header)
    lines.append("-" * 90)

    for rank, r in enumerate(sorted_results, 1):
        adj_str = f"{r.adjusted_bb_per_100:.2f}" if r.adjusted_bb_per_100 is not None else "N/A"
        raw_str = f"{r.raw_bb_per_100:.2f}" if r.raw_bb_per_100 is not None else "N/A"
        time_str = f"{r.elapsed_seconds:.0f}s"
        hands_str = str(r.completed_hands) if r.completed_hands else "N/A"

        # Truncate variant name if too long
        name = r.variant_name
        if len(name) > 38:
            name = name[:35] + "..."

        line = (
            f"{rank:<5} "
            f"{name:<40} "
            f"{adj_str:>11} "
            f"{raw_str:>11} "
            f"{hands_str:>6} "
            f"{time_str:>7} "
            f"{r.status:<10}"
        )
        lines.append(line)

    lines.append("-" * 90)

    # Print parameter details for top 3
    if sorted_results:
        lines.append("")
        lines.append("Top variants — parameter details:")
        for rank, r in enumerate(sorted_results[:3], 1):
            param_strs = [f"{k}={v}" for k, v in r.params.items()]
            lines.append(f"  #{rank} {r.variant_name}: {', '.join(param_strs)}")

    # Summary statistics
    completed = [r for r in results if r.adjusted_bb_per_100 is not None]
    if completed:
        values = [r.adjusted_bb_per_100 for r in completed]
        lines.append("")
        lines.append(f"Summary: {len(completed)}/{len(results)} completed successfully")
        lines.append(f"  Best:   {max(values):.2f} bb/100")
        lines.append(f"  Worst:  {min(values):.2f} bb/100")
        lines.append(f"  Mean:   {sum(values)/len(values):.2f} bb/100")
    else:
        lines.append("")
        lines.append(f"Summary: 0/{len(results)} completed with results")

    # Error summary
    errors = [r for r in results if r.status in ("error", "timeout", "no_result")]
    if errors:
        lines.append("")
        lines.append(f"Errors ({len(errors)}):")
        for r in errors:
            lines.append(f"  {r.variant_name}: [{r.status}] {r.error or 'unknown'}")

    lines.append("=" * 90)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-benchmark parameter sweep runner for the poker bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--base-config",
        type=str,
        default=str(DEFAULT_BASE_CONFIG),
        help="Path to base strategy_profile.yaml (default: project root)",
    )
    parser.add_argument(
        "--params",
        nargs="+",
        required=True,
        help=(
            "Parameter overrides in format 'dot.path=val1,val2,val3'. "
            "Specify multiple --params arguments for multi-param sweeps. "
            "Example: --params 'postflop.bluff.base_prob_heads_up=0.15,0.25,0.35' "
                     "'postflop.check_raise.min_ehs=0.60,0.70,0.80'"
        ),
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of benchmarks to run concurrently (default: 1)",
    )
    parser.add_argument(
        "--competition-id",
        type=str,
        default="seed_poker_eval_s1",
        help="Competition ID for the eval benchmark (default: seed_poker_eval_s1)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for variant configs and state files (default: temp dir)",
    )
    parser.add_argument(
        "--keep-configs",
        action="store_true",
        help="Keep generated variant config files after sweep completes",
    )

    args = parser.parse_args()

    # ── Validate inputs ─────────────────────────────────────────────────

    base_config = Path(args.base_config)
    if not base_config.exists():
        print(f"ERROR: Base config not found: {base_config}", file=sys.stderr)
        return 1

    if not Path(PYTHON_BIN).exists():
        print(f"ERROR: Python interpreter not found: {PYTHON_BIN}", file=sys.stderr)
        print("  (Expected .venv/bin/python in project root)", file=sys.stderr)
        return 1

    try:
        param_overrides = parse_param_overrides(args.params)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.parallel < 1:
        print("ERROR: --parallel must be >= 1", file=sys.stderr)
        return 1

    # ── Setup output directory ───────────────────────────────────────────

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(tempfile.mkdtemp(prefix="poker_sweep_"))

    output_dir.mkdir(parents=True, exist_ok=True)
    configs_dir = output_dir / "configs"
    states_dir = output_dir / "states"
    configs_dir.mkdir(parents=True, exist_ok=True)
    states_dir.mkdir(parents=True, exist_ok=True)

    # ── Generate variants ────────────────────────────────────────────────

    print(f"Generating variants from: {base_config}")
    print(f"Parameter overrides:")
    for path, values in param_overrides.items():
        print(f"  {path}: {values}")

    variant_specs = generate_variants(base_config, param_overrides, configs_dir)
    total_variants = len(variant_specs)
    print(f"Generated {total_variants} variant configurations")
    print(f"Output directory: {output_dir}")
    print(f"Parallel workers: {args.parallel}")
    print()

    if total_variants == 0:
        print("No variants generated. Check your --params arguments.", file=sys.stderr)
        return 1

    # ── Run benchmarks ───────────────────────────────────────────────────

    # Build the work items
    work_items: List[Tuple] = []
    for i, (config_path, params) in enumerate(variant_specs):
        # Derive variant name from config filename
        variant_name = Path(config_path).stem
        state_path = str(states_dir / f"state_{i:03d}.json")
        work_items.append((
            variant_name,
            config_path,
            params,
            args.competition_id,
            state_path,
        ))

    results: List[SweepResult] = []

    if args.parallel == 1:
        # Sequential execution
        for i, (variant_name, config_path, params, comp_id, state_path) in enumerate(work_items):
            print(f"[{i+1}/{total_variants}] Running: {variant_name}")
            result = run_benchmark(
                variant_name=variant_name,
                config_path=config_path,
                params=params,
                competition_id=comp_id,
                state_path=state_path,
            )
            results.append(result)
            status_icon = "✓" if result.status == "completed" else "✗"
            adj_str = f"{result.adjusted_bb_per_100:.2f}" if result.adjusted_bb_per_100 is not None else "N/A"
            print(f"  {status_icon} adj bb/100 = {adj_str} ({result.status}, {result.elapsed_seconds:.0f}s)")
    else:
        # Parallel execution using ProcessPoolExecutor
        print(f"Launching {total_variants} benchmarks with {args.parallel} parallel workers...")
        print()

        with ProcessPoolExecutor(max_workers=args.parallel) as executor:
            # Submit all work
            future_to_idx: Dict[Future, int] = {}
            for i, work_item in enumerate(work_items):
                future = executor.submit(_run_benchmark_worker, work_item)
                future_to_idx[future] = i

            # Collect results as they complete
            completed_count = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                except Exception as e:
                    # Create error result
                    variant_name, config_path, params, _, _ = work_items[idx]
                    result = SweepResult(
                        variant_name=variant_name,
                        params=params,
                        config_path=config_path,
                        status="error",
                        error=str(e),
                    )

                results.append(result)
                completed_count += 1

                status_icon = "✓" if result.status == "completed" else "✗"
                adj_str = (
                    f"{result.adjusted_bb_per_100:.2f}"
                    if result.adjusted_bb_per_100 is not None
                    else "N/A"
                )
                print(
                    f"[{completed_count}/{total_variants}] {status_icon} "
                    f"{result.variant_name}: adj bb/100 = {adj_str} "
                    f"({result.status}, {result.elapsed_seconds:.0f}s)"
                )

    # ── Print results ────────────────────────────────────────────────────

    table = format_results_table(results)
    print(table)

    # ── Save results as JSON ─────────────────────────────────────────────

    results_json_path = output_dir / "sweep_results.json"
    results_data = []
    for r in results:
        results_data.append({
            "variant_name": r.variant_name,
            "params": r.params,
            "config_path": r.config_path,
            "adjusted_bb_per_100": r.adjusted_bb_per_100,
            "raw_bb_per_100": r.raw_bb_per_100,
            "completed_hands": r.completed_hands,
            "status": r.status,
            "error": r.error,
            "elapsed_seconds": r.elapsed_seconds,
        })

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, sort_keys=True)
    print(f"\nResults saved to: {results_json_path}")

    # ── Cleanup ──────────────────────────────────────────────────────────

    if not args.keep_configs and not args.output_dir:
        # Only auto-clean if we created a temp dir and user didn't request keeping
        try:
            shutil.rmtree(output_dir)
            print(f"Cleaned up temp directory: {output_dir}")
        except OSError:
            pass
    elif not args.keep_configs and args.output_dir:
        # Clean just the state files and variant configs, keep the output dir
        try:
            shutil.rmtree(configs_dir)
            shutil.rmtree(states_dir)
        except OSError:
            pass

    # Return 0 if at least one result was successful
    any_success = any(r.status == "completed" for r in results)
    return 0 if any_success else 1


if __name__ == "__main__":
    sys.exit(main())
