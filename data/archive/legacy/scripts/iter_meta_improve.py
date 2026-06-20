#!/usr/bin/env python3
"""
Meta-Improvement Loop — Post-Benchmark Reflection & Profile Tuning
====================================================================
Runs AFTER each benchmark completes to:
1. Analyze benchmark results (bb/100, hand-level decisions, win/loss patterns)
2. Feed performance data back into Bayesian bandit (profile selector)
3. Use LLM reflection to identify strategic weaknesses
4. Generate concrete profile parameter adjustments
5. Track improvement trajectory over time

This is the "learning" component of the iteration engine.
The iteration engine RUNS benchmarks; this script LEARNS from them.

Usage:
  python3 scripts/iter_meta_improve.py --agent-name "Titan Cobra" \
    --score 265.78 --hands 500 --log hand_logs/llm_decisions.jsonl

Output:
  - Updates .bandit-state.json (posteriors)
  - Writes .meta-improvements.jsonl (improvement log)
  - Prints recommended changes (consumed by next iter_register.py call)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Data Structures ─────────────────────────────────────────

@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    agent_name: str
    raw_score: float           # Raw bb/100
    adjusted_score: float      # Adjusted bb/100 (arena-normalized)
    hands_played: int
    duration_seconds: float = 0.0
    competition_id: str = ""
    timestamp: str = ""
    
    # Per-street breakdown (if available)
    preflop_ev: float = 0.0
    flop_ev: float = 0.0
    turn_ev: float = 0.0
    river_ev: float = 0.0
    
    # Profile usage during run
    profile_distribution: Dict[str, float] = field(default_factory=dict)
    
    # Decision source breakdown
    llm_decision_pct: float = 0.0
    heuristic_fallback_pct: float = 0.0
    error_rate: float = 0.0


@dataclass  
class ImprovementRecommendation:
    """A single recommended change."""
    category: str              # "profile_param", "bandit_weight", "new_profile", "llm_prompt"
    target: str                # e.g., "station_buster.bluff_freq_river"
    current_value: Any
    suggested_value: Any
    reason: str
    confidence: float = 0.5    # 0-1 how confident in this change
    applied: bool = False


@dataclass
class MetaImprovementReport:
    """Full report from one meta-improvement cycle."""
    benchmark: BenchmarkResult
    recommendations: List[ImprovementRecommendation] = field(default_factory=list)
    bandit_updates: Dict[str, Dict] = field(default_factory=dict)
    summary: str = ""
    next_agent_config: Dict[str, Any] = field(default_factory=dict)


# ── Result Analyzer ─────────────────────────────────────────

def load_benchmark_results(tracking_file: Path) -> Optional[Dict]:
    """Load latest iteration results from tracking JSON."""
    try:
        with open(tracking_file) as f:
            data = json.load(f)
        return data
    except Exception as e:
        logger.warning("Could not load tracking file %s: %s", tracking_file, e)
        return None


def analyze_decision_log(log_path: Path) -> Dict[str, Any]:
    """
    Analyze the LLM decision log for patterns.
    
    Returns stats on:
    - Action distribution per street
    - Profile usage distribution
    - LLM vs heuristic split
    - Common decision patterns that correlate with wins/losses
    """
    if not log_path.exists():
        return {"error": "No decision log found"}
    
    stats = {
        "total_decisions": 0,
        "by_street": {},
        "by_action": {},
        "by_profile": {},
        "by_source": {"llm": 0, "heuristic": 0, "deadline_fallback": 0},
        "avg_confidence": 0.0,
        "bluff_frequency": 0.0,
        "value_bet_frequency": 0.0,
        "call_frequency": 0.0,
        "fold_frequency": 0.0,
    }
    
    confidences = []
    bluffs = 0
    value_bets = 0
    calls = 0
    folds = 0
    
    try:
        with open(log_path) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                
                stats["total_decisions"] += 1
                
                # By street
                street = entry.get("street", "unknown")
                stats["by_street"][street] = stats["by_street"].get(street, 0) + 1
                
                # By action
                action = entry.get("action", "unknown")
                stats["by_action"][action] = stats["by_action"].get(action, 0) + 1
                
                # By profile
                profile = entry.get("profile", "unknown")
                stats["by_profile"][profile] = stats["by_profile"].get(profile, 0) + 1
                
                # By source
                source = entry.get("source", "unknown")
                if "llm" in source:
                    stats["by_source"]["llm"] += 1
                elif "heuristic" in source:
                    stats["by_source"]["heuristic"] += 1
                else:
                    stats["by_source"]["deadline_fallback"] += 1
                
                # Confidence
                conf = entry.get("confidence", 0)
                if isinstance(conf, (int, float)):
                    confidences.append(conf)
                
                # Classify actions
                amt = entry.get("amount", 0)
                if action in ("raise", "all_in") and amt > 0:
                    # Heuristic: raise/all-in with amount > pot likely value bet
                    pot = entry.get("pot", 0)
                    if pot > 0 and amt > pot * 0.6:
                        value_bets += 1
                    elif pot > 0 and amt <= pot * 0.6:
                        bluffs += 1  # Small raises might be bluffs
                    else:
                        value_bets += 1
                elif action == "call":
                    calls += 1
                elif action == "fold":
                    folds += 1
                    
    except Exception as e:
        logger.error("Error analyzing decision log: %s", e)
    
    total = max(stats["total_decisions"], 1)
    stats["avg_confidence"] = sum(confidences) / max(len(confidences), 1)
    stats["bluff_frequency"] = bluffs / total
    stats["value_bet_frequency"] = value_bets / total
    stats["call_frequency"] = calls / total
    stats["fold_frequency"] = folds / total
    
    return stats


# ── Bandit Updater ──────────────────────────────────────────

def update_bandit_from_result(
    selector,
    profile_name: str,
    score_bb100: float,
    hands: int,
) -> None:
    """
    Update Bayesian bandit posteriors with actual benchmark result.
    
    Maps bb/100 to a reward signal:
    - > +200: strong positive reward (1.0)
    - +50 to +200: moderate positive (0.7)
    - -50 to +50: neutral (0.4)
    - -50 to -150: negative (0.2)
    - < -150: very negative (0.05)
    """
    # Normalize score to [0, 1] reward
    if score_bb100 >= 200:
        reward = min(1.0, 0.8 + (score_bb100 - 200) / 500)
    elif score_bb100 >= 50:
        reward = 0.5 + (score_bb100 - 50) / 300
    elif score_bb100 >= -50:
        reward = 0.35 + (score_bb100 + 50) / 200
    elif score_bb100 >= -150:
        reward = 0.1 + (score_bb100 + 150) / 200
    else:
        reward = max(0.02, 0.05 + score_bb100 / 500)
    
    reward = max(0.01, min(0.99, reward))
    
    logger.info(
        "Bandit update: profile=%s score=%.1f bb/100 → reward=%.3f (hands=%d)",
        profile_name, score_bb100, reward, hands,
    )
    
    try:
        selector.report_result(profile_name, bb100_earned=score_bb100, hands=hands)
    except Exception as e:
        logger.error("Bandit update failed: %s", e)


# ── Reflection Engine ───────────────────────────────────────

def generate_reflection(
    benchmark: BenchmarkResult,
    decision_stats: Dict[str, Any],
    bandit_state: Optional[Dict] = None,
) -> str:
    """
    Generate a structured reflection prompt for the LLM.
    
    This prompt is designed to be fed to an LLM (via Hermes cron job)
    to produce strategic insights and recommendations.
    """
    parts = [
        "# Poker Bot — Post-Benchmark Reflection Report",
        "",
        f"## Benchmark Results",
        f"- **Agent**: {benchmark.agent_name}",
        f"- **Adjusted Score**: {benchmark.adjusted_score:.2f} bb/100",
        f"- **Raw Score**: {benchmark.raw_score:.2f} bb/100", 
        f"- **Hands Played**: {benchmark.hands_played}",
        f"- **Timestamp**: {benchmark.timestamp or 'N/A'}",
        "",
    ]
    
    if decision_stats and "error" not in decision_stats:
        parts.extend([
            f"## Decision Analysis ({decision_stats['total_decisions']} decisions)",
            f"",
            f"### By Street:",
        ])
        for street, count in sorted(decision_stats.get("by_street", {}).items()):
            parts.append(f"  - {street}: {count}")
        
        parts.extend([
            f"",
            f"### By Action:",
        ])
        for action, count in sorted(decision_stats.get("by_action", {}).items()):
            parts.append(f"  - {action}: {count}")
        
        parts.extend([
            f"",
            f"### By Strategy Profile:",
        ])
        for prof, count in sorted(decision_stats.get("by_profile", {}).items()):
            pct = count / max(decision_stats['total_decisions'], 1) * 100
            parts.append(f"  - {prof}: {count} ({pct:.1f}%)")
        
        parts.extend([
            f"",
            f"### Decision Source Split:",
        ])
        for src, count in sorted(decision_stats.get("by_source", {}).items()):
            pct = count / max(decision_stats['total_decisions'], 1) * 100
            parts.append(f"  - {src}: {count} ({pct:.1f}%)")
        
        parts.extend([
            f"",
            f"### Key Metrics:",
            f"- Avg Confidence: {decision_stats.get('avg_confidence', 0):.2f}",
            f"- Bluff Frequency: {decision_stats.get('bluff_frequency', 0)*100:.1f}%",
            f"- Value Bet Frequency: {decision_stats.get('value_bet_frequency', 0)*100:.1f}%",
            f"- Call Frequency: {decision_stats.get('call_frequency', 0)*100:.1f}%",
            f"- Fold Frequency: {decision_stats.get('fold_frequency', 0)*100:.1f}%",
        ])
    
    if bandit_state:
        parts.extend([
            f"",
            f"## Bandit State (Profile Weights)",
        ])
        profiles = bandit_state.get("profiles", {})
        for pname, pdata in sorted(profiles.items(), 
                                    key=lambda x: x[1].get("weight", 0), reverse=True):
            weight = pdata.get("weight", 0) * 100
            mean = pdata.get("mean", 0)
            alpha = pdata.get("alpha", 0)
            beta = pdata.get("beta", 0)
            hands = pdata.get("hands", 0)
            parts.append(
                f"  - **{pname}**: weight={weight:.1f}% "
                f"(mean={mean:.3f}, α={alpha:.1f}, β={beta:.1f}, hands={hands})"
            )
        
        dominant = bandit_state.get("dominant_profile", "?")
        entropy = bandit_state.get("entropy", 0)
        parts.extend([
            f"",
            f"- Dominant: **{dominant}**",
            f"- Entropy: {entropy:.3f} (higher = more exploration)",
        ])
    
    parts.extend([
        "",
        "## Questions for Reflection",
        "",
        "1. What are the top 3 weaknesses shown in this benchmark?",
        "2. Which profile(s) performed best? Should their weights increase?",
        "3. Are we bluffing too much or too little given our win rate?",
        "4. Is the LLM making good decisions or should we rely more on heuristics?",
        "5. What specific parameter changes would improve the next run?",
        "",
        "## Output Format",
        "",
        "Respond with a JSON object:",
        "{",
        '  "insights": ["<insight 1>", "<insight 2>", ...],',
        '  "recommendations": [',
        '    {',
        '      "target": "<param_path>",',
        '      "current_value": <current>,',
        '      "suggested_value": <suggested>,',
        '      "reason": "<why>",',
        '      "confidence": <0-1>',
        '    }',
        '  ],',
        '  "summary": "<one-line verdict>"',
        "}",
    ])
    
    return "\n".join(parts)


# ── Improvement Applier ─────────────────────────────────────

IMPROVEMENT_LOG_PATH = PROJECT_ROOT / ".meta-improvements.jsonl"


def apply_improvements(recommendations: List[ImprovementRecommendation]) -> Tuple[int, int]:
    """
    Apply recommended improvements to profile YAML files.
    
    Returns (applied_count, skipped_count).
    """
    applied = 0
    skipped = 0
    
    for rec in recommendations:
        try:
            # Parse target like "station_buster.bluff_freq_river"
            parts = rec.target.split(".", 1)
            if len(parts) != 2:
                logger.warning("Skipping malformed target: %s", rec.target)
                skipped += 1
                continue
            
            profile_name, param_path = parts
            profile_path = PROJECT_ROOT / "strategy_profiles" / f"{profile_name}.yaml"
            
            if not profile_path.exists():
                logger.warning("Profile not found: %s", profile_path)
                skipped += 1
                continue
            
            # Load, modify, save
            import yaml
            with open(profile_path) as f:
                profile_data = yaml.safe_load(f)
            
            # Navigate nested dict via dot notation
            keys = param_path.split(".")
            current = profile_data
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            
            old_value = current.get(keys[-1])
            current[keys[-1]] = rec.suggested_value
            
            with open(profile_path, "w") as f:
                yaml.dump(profile_data, f, default_flow_style=False, sort_keys=False)
            
            logger.info(
                "Applied: %s → %s (was %s) [%s]",
                rec.target, rec.suggested_value, old_value, rec.reason[:60],
            )
            applied += 1
            rec.applied = True
            
        except Exception as e:
            logger.error("Failed to apply %s: %s", rec.target, e)
            skipped += 1
    
    return applied, skipped


def log_improvement_report(report: MetaImprovementReport) -> None:
    """Append improvement report to the log."""
    try:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "benchmark_agent": report.benchmark.agent_name,
            "benchmark_score": report.benchmark.adjusted_score,
            "num_recommendations": len(report.recommendations),
            "recommendations": [asdict(r) for r in report.recommendations],
            "summary": report.summary,
            "bandit_updates": report.bandit_updates,
        }
        with open(IMPROVEMENT_LOG_PATH, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception as e:
        logger.warning("Failed to log improvement report: %s", e)


# ── Main ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Meta-Improvement Loop")
    parser.add_argument("--agent-name", required=True, help="Agent name from benchmark")
    parser.add_argument("--score", type=float, required=True, help="Adjusted bb/100 score")
    parser.add_argument("--raw-score", type=float, default=0.0, help="Raw bb/100")
    parser.add_argument("--hands", type=int, required=True, help="Hands played")
    parser.add_argument("--profile", default="gto_baseline", help="Active profile used")
    parser.add_argument("--log", default=str(PROJECT_ROOT / "hand_logs" / "llm_decisions.jsonl"),
                       help="Path to decision log")
    parser.add_argument("--tracking-file", 
                       default=str(PROJECT_ROOT / ".iteration-tracking.json"),
                       help="Path to tracking JSON")
    parser.add_argument("--dry-run", action="store_true", 
                       help="Analyze but don't apply changes")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print("=" * 60)
    print("META-IMPROVEMENT LOOP")
    print("=" * 60)
    
    # 1. Build benchmark result
    benchmark = BenchmarkResult(
        agent_name=args.agent_name,
        adjusted_score=args.score,
        raw_score=args.raw_score or args.score,
        hands_played=args.hands,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    
    print(f"\n📊 Benchmark: {args.agent_name} @ {args.score:+.2f} adj bb/100 ({args.hands} hands)")
    
    # 2. Analyze decision log
    print("\n📋 Analyzing decision log...")
    decision_stats = analyze_decision_log(Path(args.log))
    if "error" not in decision_stats:
        print(f"   {decision_stats['total_decisions']} decisions analyzed")
        print(f"   Sources: LLM={decision_stats['by_source'].get('llm',0)} "
              f"Heuristic={decision_stats['by_source'].get('heuristic',0)} "
              f"Fallback={decision_stats['by_source'].get('deadline_fallback',0)}")
        print(f"   Bluff freq: {decision_stats['bluff_frequency']*100:.1f}% | "
              f"Avg conf: {decision_stats['avg_confidence']:.2f}")
    else:
        print(f"   ⚠️ {decision_stats['error']}")
    
    # 3. Update bandit posteriors
    print("\n🧠 Updating Bayesian bandit...")
    try:
        from src.profile_selector import get_selector
        selector = get_selector()
        update_bandit_from_result(selector, args.profile, args.score, args.hands)
        bandit_state = selector.get_state_summary()
        
        dominant = bandit_state.get("dominant_profile", "?")
        print(f"   Dominant profile: {dominant}")
        for pname, pdata in sorted(bandit_state.get("profiles", {}).items(),
                                    key=lambda x: x[1]["weight"], reverse=True):
            print(f"     {pname}: weight={pdata['weight']*100:.1f}% "
                  f"(mean={pdata['mean']:.3f})")
            
        # state auto-saved by report_result()
        print(f"   ✅ Bandit state saved")
    except Exception as e:
        logger.error("Bandit update failed: %s", e)
        bandit_state = None
    
    # 4. Generate reflection (for LLM consumption later)
    print("\n🤔 Generating reflection...")
    reflection = generate_reflection(benchmark, decision_stats, bandit_state)
    reflection_path = PROJECT_ROOT / ".last-reflection.md"
    with open(reflection_path, "w") as f:
        f.write(reflection)
    print(f"   Reflection written to {reflection_path.name}")
    
    # 5. Rule-based improvements (always applied, no LLM needed)
    recommendations = []
    
    # Auto-adjust bluff frequency based on score
    if "error" not in decision_stats:
        bluff_freq = decision_stats.get("bluff_frequency", 0)
        if args.score < 0 and bluff_freq > 0.25:
            recommendations.append(ImprovementRecommendation(
                category="profile_param",
                target=f"{args.profile}.postflop.bluff.base_prob_heads_up",
                current_value=round(bluff_freq, 2),
                suggested_value=round(bluff_freq * 0.7, 2),
                reason=f"Score negative ({args.score:+.1f}) with high bluff rate ({bluff_freq*100:.0f}%) — reduce bluffs",
                confidence=0.7,
            ))
        elif args.score > 200 and bluff_freq < 0.10:
            recommendations.append(ImprovementRecommendation(
                category="profile_param",
                target=f"{args.profile}.postflop.bluff.base_prob_heads_up",
                current_value=round(bluff_freq, 2),
                suggested_value=round(min(bluff_freq * 1.3, 0.30), 2),
                reason=f"Strong score ({args.score:+.1f}) with low bluff rate — can afford more aggression",
                confidence=0.6,
            ))
    
    # Auto-adjust bandit weights based on which profile was used
    if bandit_state and args.profile in bandit_state.get("profiles", {}):
        pdata = bandit_state["profiles"][args.profile]
        if args.score > 100 and pdata["weight"] < 0.40:
            recommendations.append(ImprovementRecommendation(
                category="bandit_weight",
                target=f"bandit.{args.profile}.boost",
                current_value=round(pdata["weight"], 3),
                suggested_value=min(round(pdata["weight"] * 1.2, 3), 0.50),
                reason=f"Profile {args.profile} scored well ({args.score:+.1f}) — boost selection weight",
                confidence=0.65,
            ))
    
    # 6. Apply improvements (unless dry-run)
    if not args.dry_run and recommendations:
        print(f"\n🔧 Applying {len(recommendations)} rule-based improvements...")
        applied, skipped = apply_improvements(recommendations)
        print(f"   ✅ Applied: {applied} | Skipped: {skipped}")
    elif recommendations:
        print(f"\n🔧 [DRY RUN] Would apply {len(recommendations)} improvements:")
        for r in recommendations:
            print(f"   • {r.target}: {r.current_value} → {r.suggested_value} [{r.reason[:50]}]")
    
    # 7. Build and log report
    report = MetaImprovementReport(
        benchmark=benchmark,
        recommendations=recommendations,
        bandit_updates=bandit_state or {},
        summary=f"{args.agent_name}: {args.score:+.2f} adj bb/100, "
                f"{len(recommendations)} improvements proposed",
    )
    log_improvement_report(report)
    
    # 8. Print summary
    print(f"\n{'='*60}")
    print(f"SUMMARY: {report.summary}")
    print(f"Bandit dominant: {bandit_state.get('dominant_profile', '?') if bandit_state else 'N/A'}")
    print(f"Next step: Register new agent with updated parameters")
    print(f"{'='*60}")
    
    # Output JSON for cron pipeline consumption
    output = {
        "agent_name": args.agent_name,
        "score": args.score,
        "hands": args.hands,
        "profile": args.profile,
        "dominant_profile": bandit_state.get("dominant_profile", "") if bandit_state else "",
        "improvements_applied": sum(1 for r in recommendations if r.applied),
        "improvements_total": len(recommendations),
        "reflection_path": str(reflection_path),
        "next_config": {
            "use_llm": True,
            "suggested_profile": bandit_state.get("dominant_profile", args.profile) if bandit_state else args.profile,
        },
    }
    
    print(f"\n--- PIPELINE OUTPUT ---")
    print(json.dumps(output, indent=2))
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
