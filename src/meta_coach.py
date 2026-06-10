"""
Meta Coach — LLM-powered poker strategy analyst and profile mutator.

System A component. Called ONCE per iteration (not per decision).
Analyzes benchmark results + leak reports → suggests precise parameter mutations.

This is where the LLM adds unique value: pattern recognition across hand histories,
identifying non-obvious parameter interactions, and suggesting creative profile variants
that pure hill-climbing would never find.

Flow:
  1. Collect inputs (benchmark results, leak report, current profile, history)
  2. Build structured prompt with all context
  3. Call LLM (glm-5.1) — ONE call per iteration
  4. Parse structured response (mutations JSON)
  5. Validate mutations (bounds, deltas, sanity checks)
  6. Generate mutated profile YAML file
  7. Return new profile path for next iteration

Usage:
    coach = MetaCoach()
    result = coach.analyze_and_evolve(
        benchmark_score=209.4,
        stats={"vpip": 0.68, "af": 1.8, "wtsd": 0.42},
        leak_report=leak_report,
        current_profile_path="strategy_profiles/station_buster.yaml",
        history=top_performers,
    )
    # result.new_profile_path → use in next iteration
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Parameter bounds — prevents LLM from suggesting crazy values
PARAM_BOUNDS = {
    # Equity thresholds (0-1 scale)
    "equity.call_threshold": (0.05, 0.50),
    "equity.bluff_threshold": (0.02, 0.50),
    "equity.raise_threshold_facing": (0.50, 0.99),
    "equity.raise_threshold_no_bet": (0.50, 0.99),
    "equity.all_in_threshold": (0.55, 0.95),
    "equity.jam_threshold_spr2": (0.25, 0.70),
    "equity.jam_threshold_spr3": (0.20, 0.60),
    "equity.value_bet_threshold": (0.35, 0.75),
    "equity.weak_equity_floor": (0.10, 0.40),
    "equity.air_to_weak_threshold": (0.25, 0.50),
    "equity.premium_equity_override": (0.70, 0.95),
    "equity.strong_equity_override": (0.60, 0.90),
    "equity.min_bluff_freq": (0.01, 0.25),
    # Decision engine params
    "decision_engine.call_threshold_facing": (0.05, 0.50),
    "decision_engine.never_bluff_strength_factor": (0.15, 0.45),
    "decision_engine.raise_base_fraction": (0.30, 0.80),
    "decision_engine.raise_threshold_facing": (0.60, 0.98),
    "decision_engine.raise_threshold_no_bet": (0.60, 0.98),
    "decision_engine.semibluff_threshold_no_bet": (0.35, 0.70),
    # Monte Carlo
    "equity.mc_simulations": (100, 800),
    "equity.mc_min_simulations": (20, 150),
}

# Max delta per iteration (prevents wild swings)
MAX_DELTA_FRACTION = 0.25  # max 25% change per param per iteration


@dataclass
class Mutation:
    """One suggested parameter change."""
    param_path: str       # dot-notation, e.g., "equity.call_threshold"
    old_value: float
    new_value: float
    reason: str           # why this change helps
    confidence: float = 0.7  # 0-1 how confident the LLM is


@dataclass
class EvolutionResult:
    """Output from one meta-coach cycle."""
    success: bool
    mutations: List[Mutation] = field(default_factory=list)
    new_profile_name: str = ""
    new_profile_path: Optional[Path] = None
    raw_llm_response: str = ""
    analysis_text: str = ""     # LLM's narrative analysis
    validation_errors: List[str] = field(default_factory=list)
    score_prediction: float = 0.0  # LLM's predicted score for mutant


class MetaCoach:
    """
    LLM-powered strategy evolution engine.

    The only component that calls the LLM during System A iterations.
    Everything else is deterministic.
    """

    def __init__(
        self,
        api_key: str = "",
        api_base: str = "https://api.z.ai/api/coding/paas/v4",
        model: str = "glm-5.1",
        max_tokens: int = 2048,
        timeout: float = 30.0,
        output_dir: Path | str = PROJECT_ROOT / "strategy_profiles",
    ):
        self.api_key = api_key or os.environ.get("GLM_API_KEY", "") or os.environ.get("ZAI_API_KEY", "")
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.output_dir = Path(output_dir)

    def analyze_and_evolve(
        self,
        benchmark_score: float,
        stats: Dict[str, Any],
        leak_report=None,
        current_profile_path: str = "",
        history: Optional[List[Dict[str, Any]]] = None,
        parent_profile_name: str = "",
        generation: int = 0,
    ) -> EvolutionResult:
        """
        Main entry point. One LLM call → validated mutations → new profile YAML.

        Args:
            benchmark_score: Adjusted bb/100 from completed benchmark
            stats: Agent stats dict {vpip, af, wtsd, wsd, bluffPct}
            leak_report: LeakDetector.LeakReport object (optional)
            current_profile_path: Path to the YAML that was just tested
            history: Top-performing profiles from past iterations
            parent_profile_name: Name of the profile we're mutating from
            generation: Which mutation generation this is (0=base, 1+=evolved)
        """
        # Load current profile
        profile_data = {}
        if current_profile_path:
            try:
                import yaml
                profile_data = yaml.safe_load(Path(current_profile_path).read_text()) or {}
            except Exception as e:
                logger.warning("Failed to load profile %s: %s", current_profile_path, e)

        # Build prompt
        prompt = self._build_prompt(
            benchmark_score=benchmark_score,
            stats=stats,
            leak_report=leak_report,
            profile_data=profile_data,
            history=history or [],
            parent_name=parent_profile_name,
            generation=generation,
        )

        # Call LLM
        raw_response = self._call_llm(prompt)
        if not raw_response:
            return EvolutionResult(
                success=False,
                raw_llm_response="",
                validation_errors=["LLM call failed or returned empty"],
            )

        # Parse response
        mutations, analysis, score_pred = self._parse_response(raw_response, profile_data)

        # Validate mutations
        valid_mutations, errors = self._validate_mutations(mutations, profile_data)

        if not valid_mutations:
            logger.warning("All mutations failed validation: %s", errors)
            return EvolutionResult(
                success=False,
                raw_llm_response=raw_response,
                analysis_text=analysis,
                validation_errors=errors,
            )

        # Generate new profile
        new_name, new_path = self._generate_mutated_profile(
            profile_data, valid_mutations, parent_profile_name, generation
        )

        # Auto-register in profile registry (System A → System B bridge)
        try:
            from src.profile_registry import ProfileRegistry
            reg = ProfileRegistry()
            reg.register_evolved(
                name=new_name,
                yaml_path=str(new_path),
                generation=generation + 1,
                parent_name=parent_profile_name,
            )
            logger.info("🔗 Evolved profile %s registered in pool (awaiting benchmark)", new_name)
        except Exception as e:
            logger.warning("Failed to register evolved profile: %s", e)

        return EvolutionResult(
            success=True,
            mutations=valid_mutations,
            new_profile_name=new_name,
            new_profile_path=new_path,
            raw_llm_response=raw_response,
            analysis_text=analysis,
            validation_errors=errors,
            score_prediction=score_pred,
        )

    def _build_prompt(
        self,
        benchmark_score: float,
        stats: Dict[str, Any],
        leak_report,
        profile_data: Dict,
        history: List[Dict],
        parent_name: str,
        generation: int,
    ) -> str:
        """Build the structured prompt for the LLM."""

        # System prompt (constant)
        system = """You are an expert Texas Hold'em poker strategy analyst and game theorist.

Your job is to analyze a poker bot's benchmark performance and suggest PRECISE parameter changes to its strategy profile YAML file. You are NOT playing poker — you are COACHING the player by tuning their strategy dials.

RULES FOR MUTATIONS:
1. Only suggest changes to parameters that exist in the provided profile YAML
2. Each mutation must include: param_path (dot notation), old_value, new_value, reason
3. Changes must be SMALL (max ±25% from current value) — evolution, not revolution
4. Explain WHY each change should improve performance based on the data
5. Suggest 2-6 mutations maximum per analysis cycle
6. If performance is already good (>200 adj bb/100), suggest refinements not overhauls
7. If performance is poor (<0 adj bb/100), focus on the biggest leaks first

OUTPUT FORMAT (strict JSON):
{
  "analysis": "Your narrative analysis of what went well/wrong...",
  "mutations": [
    {
      "param_path": "equity.call_threshold",
      "old_value": 0.15,
      "new_value": 0.22,
      "reason": "Bot folds too many marginal hands preflop, losing ~40bb/100 to overfolding"
    }
  ],
  "predicted_score": 250.0,
  "new_profile_suggestion": "station_buster_tight_v2"
}"""

        # User context (variable per iteration)
        vpip = stats.get("vpip", 0) or 0
        af = stats.get("af", 0) or 0
        wtsd = stats.get("wtsd", 0) or 0
        bluff_pct = stats.get("bluffPct", stats.get("bluff_pct", 0)) or 0

        context_parts = [
            f"## BENCHMARK RESULTS",
            f"- Score: {benchmark_score:+.1f} adjusted bb/100",
            f"- VPIP: {vpip:.1%}",
            f"- AF (aggression factor): {af:.2f}",
            f"- WTSD (went to showdown): {wtsd:.1%}",
            f"- Bluff frequency: {bluff_pct:.1%}",
            f"",
            f"## CURRENT PROFILE: {parent_name or 'unknown'} (generation {generation})",
        ]

        if profile_data:
            context_parts.append(f"- Description: {profile_data.get('description', 'N/A')}")
            # Show key params (abbreviated)
            for section in ["equity", "decision_engine"]:
                if section in profile_data:
                    params = profile_data[section]
                    if isinstance(params, dict):
                        top_params = list(params.items())[:8]
                        for k, v in top_params:
                            context_parts.append(f"  - {section}.{k}: {v}")

        # Leak analysis
        if leak_report and hasattr(leak_report, 'to_prompt_context'):
            from src.leak_detector import LeakDetector
            detector = LeakDetector()  # for the method
            context_parts.append("")
            context_parts.append(detector.to_prompt_context(leak_report))

        # Historical context
        if history:
            context_parts.append("")
            context_parts.append("## HISTORICAL TOP PERFORMERS")
            for i, h in enumerate(history[:5], 1):
                name = h.get("agent_name", h.get("profile", "?"))
                score = h.get("score", h.get("adj_bb_per_100", "?"))
                context_parts.append(f"{i}. {name}: {score:+.1f} adj bb/100")

        # Target info
        context_parts.extend([
            "",
            "## TARGETS",
            "- Goal: Beat current best (~+265 adj bb/100)",
            "- Top-10 cutoff: ~+506 adj bb/100",
            "- Gap to close: ~240 adj bb/100",
            "",
            "Analyze the results and suggest parameter mutations. Output ONLY valid JSON.",
        ])

        user_prompt = "\n".join(context_parts)

        return system, user_prompt

    def _call_llm(self, prompt) -> str:
        """Call the LLM API and return response text."""
        import urllib.request

        if isinstance(prompt, tuple):
            system_msg, user_msg = prompt
        else:
            system_msg = ""
            user_msg = prompt

        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.4,  # low temp for consistent analysis
        }).encode()

        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())

            # Extract content
            choices = data.get("choices", [])
            if choices:
                msg = choices[0].get("message", {})
                content = msg.get("content", "")
                reasoning = msg.get("reasoning_content", "")
                return content or reasoning or ""

            logger.warning("LLM returned no choices: %s", str(data)[:200])
            return ""

        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return ""

    def _parse_response(
        self,
        raw: str,
        profile_data: Dict,
    ) -> Tuple[List[Mutation], str, float]:
        """Parse LLM response into structured mutations."""
        mutations = []
        analysis = ""
        score_pred = 0.0

        if not raw:
            return mutations, analysis, score_pred

        # Try to extract JSON from response
        json_str = None

        # Strategy 1: Find JSON code block
        import re
        block_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', raw, re.DOTALL)
        if block_match:
            json_str = block_match.group(1).strip()

        # Strategy 2: Find JSON object directly
        if not json_str:
            obj_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', raw)
            if obj_match:
                json_str = obj_match.group(0)

        # Strategy 3: Entire response is JSON
        if not json_str:
            try:
                parsed = json.loads(raw.strip())
                if isinstance(parsed, dict):
                    json_str = raw.strip()
            except (json.JSONDecodeError, ValueError) as e:
                logger.debug("Silent error in _extract_json_from_coach: %s", e)

        if json_str:
            try:
                data = json.loads(json_str)
                analysis = data.get("analysis", raw[:500])
                score_pred = float(data.get("predicted_score", 0))

                for m in data.get("mutations", []):
                    mutations.append(Mutation(
                        param_path=m.get("param_path", ""),
                        old_value=float(m.get("old_value", 0)),
                        new_value=float(m.get("new_value", 0)),
                        reason=m.get("reason", ""),
                        confidence=float(m.get("confidence", 0.7)),
                    ))
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.warning("Failed to parse mutation JSON: %s", e)
                analysis = raw[:1000]

        if not mutations:
            analysis = raw[:1000]

        return mutations, analysis, score_pred

    def _validate_mutations(
        self,
        mutations: List[Mutation],
        profile_data: Dict,
    ) -> Tuple[List[Mutation], List[str]]:
        """Validate mutations against bounds and sanity checks."""
        valid = []
        errors = []

        for m in mutations:
            # Check bounds
            bounds = PARAM_BOUNDS.get(m.param_path)
            if bounds:
                lo, hi = bounds
                if not (lo <= m.new_value <= hi):
                    errors.append(
                        f"{m.param_path}: {m.new_value} out of bounds [{lo}, {hi}]"
                    )
                    continue

            # Check delta limit
            if m.old_value != 0:
                delta_frac = abs(m.new_value - m.old_value) / abs(m.old_value)
                if delta_frac > MAX_DELTA_FRACTION:
                    errors.append(
                        f"{m.param_path}: delta {delta_frac:.0%} exceeds max {MAX_DELTA_FRACTION:.0%}"
                    )
                    continue

            # Check that param exists in profile (or is a known valid param)
            if profile_data and m.param_path not in [p for p in PARAM_BOUNDS]:
                # Try to resolve nested access
                parts = m.param_path.split(".")
                current = profile_data
                for part in parts[:-1]:
                    if isinstance(current, dict):
                        current = current.get(part, {})
                    else:
                        break
                else:
                    if isinstance(current, dict) and parts[-1] in current:
                        pass  # param exists
                    else:
                        errors.append(f"{m.param_path}: parameter not found in profile")
                        continue

            valid.append(m)

        return valid, errors

    def _generate_mutated_profile(
        self,
        base_data: Dict,
        mutations: List[Mutation],
        parent_name: str,
        generation: int,
    ) -> Tuple[str, Path]:
        """
        Apply validated mutations to create a new profile YAML file.
        Returns (new_name, new_path).
        """
        import yaml

        data = copy.deepcopy(base_data)

        # Apply each mutation
        for m in mutations:
            parts = m.param_path.split(".")
            current = data
            for part in parts[:-1]:
                if part not in current:
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = round(m.new_value, 4)
            logger.debug("Applied mutation: %s %.4f→%.4f (%s)", m.param_path, m.old_value, m.new_value, m.reason)

        # Generate name
        base_name = parent_name.replace("_v" + str(generation), "") if parent_name else "mutant"
        new_name = f"{base_name}_v{generation + 1}"
        timestamp = time.strftime("%H%M")

        # Update metadata
        desc = data.get("description", "")
        data["description"] = f"{desc} [Evolved g{generation+1}]"

        # Write file
        filename = f"{new_name}.yaml"
        filepath = self.output_dir / filename

        # Backup: don't overwrite existing evolved profiles
        counter = 1
        while filepath.exists():
            filename = f"{new_name}_{counter}.yaml"
            filepath = self.output_dir / filename
            counter += 1

        filepath.write_text(yaml.dump(data, default_flow_style=False, allow_unicode=True))

        logger.info(
            "Generated mutated profile: %s (%d mutations applied)",
            filename, len(mutations),
        )

        return new_name, filepath


def main():
    """CLI for manual meta-coach invocation."""
    import argparse

    parser = argparse.ArgumentParser(description="Meta-coach: Analyze + evolve poker profiles")
    parser.add_argument("--score", type=float, required=True, help="Benchmark adj bb/100")
    parser.add_argument("--vpip", type=float, default=0.5)
    parser.add_argument("--af", type=float, default=1.5)
    parser.add_argument("--wtsd", type=float, default=0.35)
    parser.add_argument("--bluff", type=float, default=0.15)
    parser.add_argument("--profile", required=True, help="Path to current profile YAML")
    parser.add_argument("--leak-log", help="Path to decision log for leak detection")
    parser.add_argument("--parent-name", default="", help="Parent profile name")
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args()

    # Run leak detection if log provided
    leak_report = None
    if args.leak_log:
        from src.leak_detector import LeakDetector
        ld = LeakDetector()
        leak_report = ld.analyze_log(args.leak_log)
        print(leak_report.summary_text)
        print()

    # Run meta-coach
    coach = MetaCoach()
    result = coach.analyze_and_evolve(
        benchmark_score=args.score,
        stats={
            "vpip": args.vpip,
            "af": args.af,
            "wtsd": args.wtsd,
            "bluffPct": args.bluff,
        },
        leak_report=leak_report,
        current_profile_path=args.profile,
        parent_profile_name=args.parent_name,
        generation=args.generation,
    )

    print(f"\n{'='*60}")
    print(f"META-COACH RESULT: {'✅ SUCCESS' if result.success else '❌ FAILED'}")
    print(f"{'='*60}")
    print(f"Analysis: {result.analysis_text[:500]}")
    print(f"\nMutations ({len(result.mutations)}):")
    for m in result.mutations:
        print(f"  {m.param_path}: {m.old_value} → {m.new_value} ({m.reason})")
    if result.validation_errors:
        print(f"\nValidation errors: {result.validation_errors}")
    if result.new_profile_path:
        print(f"\nNew profile: {result.new_profile_path}")
        print(f"Name: {result.new_profile_name}")


if __name__ == "__main__":
    main()
