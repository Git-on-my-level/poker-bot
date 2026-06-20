"""
Leak Detector — Scans decision logs to find where chips are bleeding.

System A component. Runs AFTER a benchmark completes, BEFORE the LLM meta-coach.
Pure data analysis — no LLM calls, no API calls, just pattern recognition on JSONL logs.

Output: Structured leak report that feeds into meta_coach.py prompt.

Leak categories:
  1. "folding_winners"   — Folded hands that would have won at showdown
  2. "calling_losers"    — Called down and lost with weak hands
  3. "bluffing_stations" — Bluffed into calling stations (wasted money)
  4. "missing_value"     — Had nuts/good hand but didn't extract enough
  5. "sizing_wrong"      — Bet too small (gave odds) or too big (scared off)
  6. "bad_bluff_spots"   — Bluff in wrong situation (wet board, etc.)
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
# [REMOVED by linter] from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class LeakSpot:
    """One identified leak with quantified damage."""
    category: str           # e.g., "folding_winners"
    display_name: str       # e.g., "Folding Winners"
    chips_lost: float = 0.0 # total BB lost to this leak
    hands_affected: int = 0 # number of hands showing this pattern
    examples: List[Dict[str, Any]] = field(default_factory=list)  # up to 3 example hands
    severity: str = "medium"  # low / medium / high / critical


@dataclass
class LeakReport:
    """Complete leak analysis for one benchmark run."""
    lane_id: int = 0
    profile_name: str = ""
    total_hands: int = 0
    total_chips_won: float = 0.0
    leaks: List[LeakSpot] = field(default_factory=list)
    summary_text: str = ""
    top_leak: Optional[LeakSpot] = None

    @property
    def total_leak_damage(self) -> float:
        return sum(l.chips_lost for l in self.leaks)

    @property
    def most_damaging(self) -> LeakSpot:
        if not self.leaks:
            return LeakSpot(category="none", display_name="No leaks detected")
        return max(self.leaks, key=lambda l: l.chips_lost)


class LeakDetector:
    """
    Analyzes decision log JSONL files to find systematic leaks.

    Usage:
        detector = LeakDetector()
        report = detector.analyze_log("hand_logs/llm_decisions_lane_1.jsonl")
        print(report.summary_text)  # human-readable
        report.to_dict()            # machine-readable for LLM prompt
    """

    # Equity thresholds for classification
    FOLD_WINNER_EQUITY = 0.55       # folded with >55% equity = likely folded winner
    CALL_LOSER_EQUITY = 0.25        # called with <25% equity = likely calling loser
    VALUE_HAND_EQUITY = 0.75        # >75% equity = value hand (should be extracting)
    NUTS_EQUITY = 0.90              # >90% equity = near-nuts

    def __init__(self, max_examples: int = 3):
        self.max_examples = max_examples

    def analyze_log(
        self,
        log_path: Path | str,
        lane_id: int = 0,
        profile_name: str = "",
    ) -> LeakReport:
        """Main entry point — analyze a single decision log file."""
        path = Path(log_path)
        if not path.exists():
            logger.warning("Log file not found: %s", path)
            return LeakReport(lane_id=lane_id, profile_name=profile_name)

        records = self._load_records(path)
        if not records:
            return LeakReport(lane_id=lane_id, profile_name=profile_name)

        # Group by hand number for per-hand analysis
        hands = self._group_by_hand(records)

        # Run each leak detector
        leaks = []
        leaks.append(self._detect_folding_winners(hands))
        leaks.append(self._detect_calling_losers(hands))
        leaks.append(self._detect_missing_value(hands))
        leaks.append(self._detect_bad_bluffs(hands))
        leaks.append(self._detect_sizing_issues(hands))

        # Filter out zero-damage leaks
        leaks = [l for l in leaks if l.chips_lost > 0 or l.hands_affected > 0]

        # Sort by damage descending
        leaks.sort(key=lambda l: l.chips_lost, reverse=True)

        # Assign severity
        for leak in leaks:
            if leak.chips_lost > 200:
                leak.severity = "critical"
            elif leak.chips_lost > 100:
                leak.severity = "high"
            elif leak.chips_lost > 50:
                leak.severity = "medium"
            else:
                leak.severity = "low"

        # Build report
        total_hands = len(hands)
        total_chips = sum(
            r.get("chips_won", 0) or 0
            for r in records
            if r.get("street") == "river" and r.get("outcome") is not None
        )

        report = LeakReport(
            lane_id=lane_id,
            profile_name=profile_name,
            total_hands=total_hands,
            total_chips_won=total_chips,
            leaks=leaks,
            top_leak=leaks[0] if leaks else None,
        )
        report.summary_text = self._build_summary(report)
        return report

    def _load_records(self, path: Path) -> List[Dict[str, Any]]:
        """Load and parse JSONL decision log."""
        records = []
        try:
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except Exception as e:
            logger.error("Failed to read log %s: %e", e)
        return records

    def _group_by_hand(self, records: List[Dict]) -> Dict[int, List[Dict]]:
        """Group decision records by hand_number."""
        hands: Dict[int, List[Dict]] = defaultdict(list)
        for r in records:
            hand_num = r.get("hand_number", 0)
            if hand_num:
                hands[hand_num].append(r)
        return dict(hands)

    def _detect_folding_winners(self, hands: Dict[int, List[Dict]]) -> LeakSpot:
        """
        Detect hands where we folded but had strong equity.
        
        Pattern: action=fold + equity_at_decision > threshold + 
                 (showdown would have won OR board ran out favorably)
        """
        spot = LeakSpot(category="folding_winners", display_name="Folding Winners")

        for hand_num, decisions in sorted(hands.items()):
            for d in decisions:
                if d.get("action") != "fold":
                    continue

                equity = d.get("equity", 0) or 0
                pot = d.get("pot", 0) or 0

                # Only flag significant folds (meaningful pot)
                if equity < self.FOLD_WINNER_EQUITY or pot < 10:
                    continue

                # Estimate chips lost (rough: equity share of pot)
                estimated_loss = equity * pot * 0.5  # conservative estimate
                spot.chips_lost += estimated_loss
                spot.hands_affected += 1

                if len(spot.examples) < self.max_examples:
                    spot.examples.append({
                        "hand": hand_num,
                        "street": d.get("street", "?"),
                        "equity": round(equity, 3),
                        "pot": pot,
                        "hole_cards": d.get("hole_cards", ""),
                        "board": d.get("board", ""),
                        "reason": d.get("reasoning", "")[:100],
                    })

        return spot

    def _detect_calling_losers(self, hands: Dict[int, List[Dict]]) -> LeakSpot:
        """
        Detect hands where we called down with weak hands and lost.
        
        Pattern: multiple calls + final equity low + negative outcome
        """
        spot = LeakSpot(category="calling_losers", display_name="Calling Losers")

        for hand_num, decisions in sorted(hands.items()):
            call_count = sum(1 for d in decisions if d.get("action") == "call")
            if call_count < 2:  # need at least 2 calls to be "calling down"
                continue

            # Check final outcome
            last_river = [d for d in decisions if d.get("street") == "river"]
            if not last_river:
                continue

            river = last_river[-1]
            equity = river.get("equity", 0) or 0
            outcome = river.get("outcome")  # "won" / "lost" / None
            chips = river.get("chips_won", 0) or 0

            if outcome == "lost" and equity < self.CALL_LOSER_EQUITY:
                spot.chips_lost += abs(chips) if chips < 0 else 20  # estimate
                spot.hands_affected += 1

                if len(spot.examples) < self.max_examples:
                    spot.examples.append({
                        "hand": hand_num,
                        "calls": call_count,
                        "final_equity": round(equity, 3),
                        "chips_lost": abs(chips) if chips < 0 else "unknown",
                        "hole_cards": river.get("hole_cards", ""),
                    })

        return spot

    def _detect_missing_value(self, hands: Dict[int, List[Dict]]) -> LeakSpot:
        """
        Detect hands where we had a strong hand but didn't extract value.
        
        Pattern: high equity + small bet or check + won at showdown (could have bet more)
        """
        spot = LeakSpot(category="missing_value", display_name="Missing Value Bets")

        for hand_num, decisions in sorted(hands.items()):
            # Find the strongest point in the hand
            max_equity = 0
            best_decision = None
            for d in decisions:
                eq = d.get("equity", 0) or 0
                if eq > max_equity:
                    max_equity = eq
                    best_decision = d

            if not best_decision or max_equity < self.VALUE_HAND_EQUITY:
                continue

            action = best_decision.get("action", "")
            amount = best_decision.get("amount", 0) or 0
            pot = best_decision.get("pot", 0) or 0

            # Checked or bet tiny with a monster
            if action in ("check", "call") and pot > 20:
                missed_value = pot * (max_equity - 0.5) * 0.3  # rough estimate
                spot.chips_lost += missed_value
                spot.hands_affected += 1

                if len(spot.examples) < self.max_examples:
                    spot.examples.append({
                        "hand": hand_num,
                        "max_equity": round(max_equity, 3),
                        "action": action,
                        "amount": amount,
                        "pot": pot,
                        "street": best_decision.get("street", "?"),
                        "hole_cards": best_decision.get("hole_cards", ""),
                    })

        return spot

    def _detect_bad_bluffs(self, hands: Dict[int, List[Dict]]) -> LeakSpot:
        """
        Detect bluffs in bad spots.
        
        Pattern: bet/raise with low equity + wet board + got called/raised
        """
        spot = LeakSpot(category="bad_bluff_spots", display_name="Bad Bluff Spots")

        for hand_num, decisions in sorted(hands.items()):
            for d in decisions:
                action = d.get("action", "")
                if action not in ("bet", "raise"):
                    continue

                equity = d.get("equity", 0) or 0
                is_bluff = d.get("is_bluff", False) or (equity < 0.35 and action in ("bet", "raise"))

                if not is_bluff:
                    continue

                outcome = d.get("outcome")
                chips = d.get("chips_won", 0) or 0

                # Bluff failed (got called and lost, or got raised and folded)
                if outcome == "lost" or chips < -10:
                    spot.chips_lost += abs(chips) if chips < 0 else 15
                    spot.hands_affected += 1

                    if len(spot.examples) < self.max_examples:
                        spot.examples.append({
                            "hand": hand_num,
                            "street": d.get("street", "?"),
                            "equity": round(equity, 3),
                            "action": action,
                            "amount": d.get("amount", 0) or 0,
                            "chips_lost": abs(chips) if chips < 0 else "unknown",
                            "board": d.get("board", ""),
                        })

        return spot

    def _detect_sizing_issues(self, hands: Dict[int, List[Dict]]) -> LeakSpot:
        """
        Detect bets that are poorly sized.
        
        Too small: giving good odds to draw (bet < 33% pot with strong hand)
        Too big: only worse hands fold (bet > pot with marginal hand)
        """
        spot = LeakSpot(category="sizing_wrong", display_name="Sizing Issues")

        for hand_num, decisions in sorted(hands.items()):
            for d in decisions:
                action = d.get("action", "")
                if action not in ("bet", "raise"):
                    continue

                amount = d.get("amount", 0) or 0
                pot = d.get("pot", 0) or 0
                equity = d.get("equity", 0) or 0

                if pot <= 0:
                    continue

                bet_fraction = amount / pot

                # Strong hand, tiny bet (giving odds)
                if equity > self.VALUE_HAND_EQUITY and bet_fraction < 0.25:
                    spot.chips_lost += pot * 0.15  # estimated value left on table
                    spot.hands_affected += 1

                    if len(spot.examples) < self.max_examples:
                        spot.examples.append({
                            "hand": hand_num,
                            "issue": "underbet",
                            "equity": round(equity, 3),
                            "bet_fraction": round(bet_fraction, 3),
                            "amount": amount,
                            "pot": pot,
                        })

                # Weak hand, huge bet (bluff too big, or thin value scare-off)
                elif equity < 0.45 and bet_fraction > 0.85:
                    spot.chips_lost += amount * 0.3  # risked too much
                    spot.hands_affected += 1

                    if len(spot.examples) < self.max_examples:
                        spot.examples.append({
                            "hand": hand_num,
                            "issue": "overbet",
                            "equity": round(equity, 3),
                            "bet_fraction": round(bet_fraction, 2),
                            "amount": amount,
                            "pot": pot,
                        })

        return spot

    def _build_summary(self, report: LeakReport) -> str:
        """Human-readable leak summary."""
        lines = [
            f"Leak Report: {report.profile_name or f'Lane {report.lane_id}'} "
            f"({report.total_hands} hands)",
            f"Total leak damage: {report.total_leak_damage:.1f} BB",
            "",
        ]

        for i, leak in enumerate(report.leaks, 1):
            icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(leak.severity, "⚪")
            lines.append(
                f"  {i}. [{icon}] {leak.display_name}: "
                f"{leak.chips_lost:.1f} BB across {leak.hands_affected} hands ({leak.severity})"
            )
            if leak.examples:
                ex = leak.examples[0]
                lines.append(f"     Example: hand={ex.get('hand','?')} "
                            f"equity={ex.get('equity','?')}")

        return "\n".join(lines)

    def to_prompt_context(self, report: LeakReport) -> str:
        """
        Format leak report as structured text for LLM meta-coach prompt.
        This is what gets injected into the meta-coach's system message.
        """
        lines = ["## LEAK ANALYSIS"]
        lines.append(f"- Total hands analyzed: {report.total_hands}")
        lines.append(f"- Total leak damage: {report.total_leak_damage:.1f} BB")
        lines.append(f"")

        if not report.leaks:
            lines.append("- No significant leaks detected. Profile is well-calibrated.")
            return "\n".join(lines)

        lines.append("### Ranked Leaks (by chip damage)")
        for i, leak in enumerate(report.leaks, 1):
            lines.append(f"{i}. **{leak.display_name}** ({leak.severity})")
            lines.append(f"   - Chips lost: ~{leak.chips_lost:.1f} BB")
            lines.append(f"   - Hands affected: {leak.hands_affected}")
            if leak.examples:
                ex = leak.examples[0]
                detail_parts = []
                for k, v in ex.items():
                    if k not in ("reason",):
                        detail_parts.append(f"{k}={v}")
                lines.append(f"   - Example: {', '.join(detail_parts)}")
            lines.append("")

        # Add diagnostic hints
        lines.append("### Diagnostic Hints")
        top = report.most_damaging
        if top.category == "folding_winners":
            lines.append("- Consider lowering `call_threshold` or `raise_threshold_no_bet`")
            lines.append("- Bot may be playing too tight preflop or postflop")
        elif top.category == "calling_losers":
            lines.append("- Consider raising `call_threshold_facing` or adding WTSD cap")
            lines.append("- Bot may be calling down too light vs aggressive opponents")
        elif top.category == "missing_value":
            lines.append("- Consider raising `value_bet_threshold` or `raise_base_fraction`")
            lines.append("- Bot may be missing thin value bets or slowplaying too much")
        elif top.category == "bad_bluff_spots":
            lines.append("- Consider lowering `bluff_threshold` or adjusting mixed strategy frequencies")
            lines.append("- Bot may be bluffing in wrong spots or against wrong opponent types")
        elif top.category == "sizing_wrong":
            lines.append("- Review `raise_base_fraction` and bet sizing multipliers")
            lines.append("- Underbets give odds; overbets scare off action")

        return "\n".join(lines)


def main():
    """CLI for manual leak analysis."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze decision logs for leaks")
    parser.add_argument("log_path", help="Path to JSONL decision log")
    parser.add_argument("--lane-id", type=int, default=0)
    parser.add_argument("--profile", default="", help="Profile name for report header")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    detector = LeakDetector()
    report = detector.analyze_log(args.log_path, lane_id=args.lane_id, profile_name=args.profile)

    if args.json:
        print(json.dumps({
            "lane_id": report.lane_id,
            "profile": report.profile_name,
            "total_hands": report.total_hands,
            "total_leak_damage": report.total_leak_damage,
            "leaks": [
                {
                    "category": l.category,
                    "display_name": l.display_name,
                    "chips_lost": l.chips_lost,
                    "hands_affected": l.hands_affected,
                    "severity": l.severity,
                    "examples": l.examples,
                }
                for l in report.leaks
            ],
        }, indent=2))
    else:
        print(report.summary_text)
        print()
        print(detector.to_prompt_context(report))


if __name__ == "__main__":
    main()
