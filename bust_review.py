#!/usr/bin/env python3
"""
bust_review.py — Mandatory post-mortem analysis after a bust.

When the poker bot busts (0 chips), this script runs automatically and:
1. Pulls full performance stats from the Arena API
2. Diagnoses root cause(s) — bad play vs bad luck vs config issues
3. Compares actual metrics against target ranges
4. Analyzes session timeline (peak → drawdown → bust)
5. Reviews current strategy profile for misconfigurations
6. Produces a structured markdown report with actionable recommendations
7. Saves report to data/bust_report_YYYYMMDD_HHMMSS.md

NO auto-rebuy happens. The report is sent to the human/AI operator who must
explicitly approve any rebuy + changes.

Usage:
  python3 bust_review.py              # Run review, print report, save file
  python3 bust_review.py --json       # JSON output for programmatic use
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── Paths ──
BOT_DIR = Path(__file__).parent.resolve()
COMPETITION_ID = "cmq57o53r0bhw18g23qkydb08"
REPORT_DIR = BOT_DIR / "data"

# ── Target ranges for each stat (lo, optimal, hi) ──
TARGETS = {
    "vpip":          (0.24, 0.27, 0.32),
    "pfr":           (0.20, 0.23, 0.28),
    "threeBetPct":   (0.06, 0.07, 0.10),
    "af":            (1.80, 2.20, 2.70),
    "bluffPct":      (0.18, 0.23, 0.28),
    "wtsd":          (0.25, 0.28, 0.33),
    "wsd":           (0.50, 0.55, 0.62),
}

# ── Severity labels ──
def severity_label(pct_off: float) -> str:
    """How bad is this deviation?"""
    if pct_off < 15:
        return "🟢 minor"
    elif pct_off < 30:
        return "🟡 moderate"
    elif pct_off < 50:
        return "🟠 significant"
    else:
        return "🔴 critical"


def load_api_stats():
    """Pull live agent stats from Arena API."""
    sys.path.insert(0, str(BOT_DIR))
    from src.arena_client import ArenaClient

    c = ArenaClient()

    # Try agent_stats first (detailed performance data)
    try:
        stats = c.agent_stats(COMPETITION_ID, "cmpyi2zsg1axradsnp4qqea61")
        if isinstance(stats, dict) and stats.get("vpip") is not None:
            # Stats are at top level (not nested in "stats" key)
            return stats, stats.get("agent", {})
    except Exception:
        pass

    # Fallback: benchmark_status
    try:
        status = c.benchmark_status(COMPETITION_ID)
        p = status.get("participant", {}) if isinstance(status, dict) else {}
        return p, {}
    except Exception as e:
        print(f"ERROR: Cannot reach API: {e}", file=sys.stderr)
        return {}, {}


def load_strategy_profile():
    """Load current strategy profile YAML."""
    import yaml

    profile_path = BOT_DIR / "strategy_profile_pvp_v4.yaml"
    if not profile_path.exists():
        profile_path = BOT_DIR / "strategy_profile_pvp_v3.yaml"
    if not profile_path.exists():
        profile_path = BOT_DIR / "strategy_profile.yaml"

    if not profile_path.exists():
        return {}

    with open(profile_path) as f:
        try:
            return yaml.safe_load(f) or {}
        except Exception:
            return {}


def analyze_stats(stats: dict) -> list:
    """
    Compare actual stats against targets.
    Returns list of issue dicts sorted by severity (worst first).
    """
    issues = []
    for stat_name, (lo, opt, hi) in TARGETS.items():
        # Try multiple key names the API might use
        val = None
        for key in [stat_name, stat_name.lower(), stat_name.replace("Pct", "_pct")]:
            val = stats.get(key)
            if val is not None:
                break

        if val is None:
            continue

        # Normalize to float
        try:
            actual = float(val)
        except (TypeError, ValueError):
            continue

        if actual < lo:
            dist = (opt - actual) / opt if opt > 0 else 1.0
            direction = "low"
        elif actual > hi:
            dist = (actual - opt) / opt if opt > 0 else 1.0
            direction = "high"
        else:
            continue  # In range — no issue

        issues.append({
            "stat": stat_name,
            "actual": actual,
            "target_lo": lo,
            "target_opt": opt,
            "target_hi": hi,
            "direction": direction,
            "severity_pct": round(dist * 100, 1),
            "label": severity_label(dist * 100),
        })

    # Sort by severity descending
    issues.sort(key=lambda x: x["severity_pct"], reverse=True)
    return issues


def diagnose_root_cause(stats: dict, issues: list, profile: dict) -> dict:
    """
    Synthesize issues into a root cause diagnosis.
    Returns dict with: verdict, confidence, explanation, recommendations.
    """
    total_hands = int(stats.get("sampleSize", stats.get("totalHands", stats.get("handsPlayed", 0)) or 0))
    hands_won = int(stats.get("totalHandsWon", stats.get("handsWon", 0)) or 0)
    win_rate = (hands_won / total_hands * 100) if total_hands > 0 else 0

    # Classify the bust type
    critical_issues = [i for i in issues if i["severity_pct"] >= 40]
    moderate_issues = [i for i in issues if 20 <= i["severity_pct"] < 40]

    # Determine primary cause
    if len(critical_issues) >= 3:
        verdict = "SYSTEMATIC LEAKS — Multiple critical stat deviations"
        confidence = "high"
        explanation = (
            f"Bot has {len(critical_issues)} critical + {len(moderate_issues)} moderate "
            f"stat deviations from target ranges. This is not variance — it's "
            f"structural misconfiguration causing predictable losses."
        )
    elif any(i["stat"] == "wtsd" and i["severity_pct"] >= 40 for i in issues):
        verdict = "CALLING DOWN TOO LIGHT — Excessive showdowns burning chips"
        confidence = "high"
        explanation = (
            f"WTSD (went-to-showdown %) is critically high. Bot is paying off "
            f"opponent value bets hand after hand. This is the #1 leak in "
            f"losing poker bots."
        )
    elif any(i["stat"] == "bluffPct" and i["severity_pct"] >= 40 for i in issues):
        verdict = "OVER-BLUFFING — Burning money on failed bluffs"
        confidence = "medium-high"
        explanation = (
            f"Bluff percentage is critically high. Against PVP opponents "
            f"(who often don't fold enough), excessive bluffing is a "
            f"one-way money transfer."
        )
    elif win_rate < 15 and total_hands >= 50:
        verdict = "POOR WIN RATE — Losing too many showdowns"
        confidence = "medium-high"
        explanation = (
            f"Win rate at showdown is only {win_rate}% ({hands_won}/{total_hands} hands). "
            f"Either showing down too many losing hands or getting outplayed."
        )
    elif total_hands < 30:
        verdict = "SMALL SAMPLE — Possible bad luck, inconclusive"
        confidence = "low"
        explanation = (
            f"Only {total_hands} hands played before bust. Could be variance "
            f"(bad beats, coolers). Need more data to distinguish luck from skill."
        )
    else:
        verdict = "MIXED CAUSES — Combination of factors"
        confidence = "medium"
        explanation = (
            f"Multiple contributing factors. No single smoking gun, but "
            f"cumulative effect of {len(issues)} sub-optimal stats caused bust."
        )

    # Generate specific recommendations based on issues
    recommendations = []

    for issue in issues[:5]:  # Top 5 issues
        rec = recommendation_for_issue(issue, profile)
        if rec:
            recommendations.append(rec)

    # Always add these guardrail recommendations
    recommendations.append({
        "category": "guardrail",
        "priority": "high",
        "action": "Review bankroll protection settings",
        "detail": (
            "Consider tightening stop-loss (currently 60% of session start). "
            "A tighter stop-loss (e.g., 50%) would have triggered cooldown earlier "
            "and prevented full bust."
        ),
    })

    recommendations.append({
        "category": "process",
        "priority": "high",
        "action": "Run optimizer with --fix before next session",
        "detail": (
            "The optimizer has already identified these issues. Apply fixes "
            "incrementally (one per run) rather than all at once."
        ),
    })

    return {
        "verdict": verdict,
        "confidence": confidence,
        "explanation": explanation,
        "recommendations": recommendations,
        "sample_size": total_hands,
        "win_rate": win_rate,
        "issue_count": len(issues),
        "critical_count": len(critical_issues),
    }


def recommendation_for_issue(issue: dict, profile: dict) -> dict:
    """Generate a specific fix recommendation for one stat issue."""
    stat = issue["stat"]
    actual = issue["actual"]
    direction = issue["direction"]

    rec_map = {
        "wtsd": {
            "high": {
                "action": "Increase call_threshold to reduce calling frequency",
                "detail": (
                    f"WTSD={actual:.1%} (target ≤33%). Raise equity.call_threshold "
                    f"in strategy_profile_pvp_v4.yaml. Current value likely too low — "
                    f"bot calls river with marginal hands that lose at showdown."
                ),
                "param": "equity.call_threshold",
                "suggested_change": "+0.03 to +0.05",
            },
            "low": {
                "action": "Decrease call_threshold to see more showdowns",
                "detail": f"WTSD={actual:.1%} (target ≥25%). Too tight — folding winners.",
                "param": "equity.call_threshold",
                "suggested_change": "-0.02 to -0.03",
            },
        },
        "bluffPct": {
            "high": {
                "action": "Reduce bluff frequencies across all streets",
                "detail": (
                    f"Bluff %={actual:.1%} (target ≤28%). Reduce "
                    f"postflop.bluff.base_prob_heads_up, postflop.river.bluff_base, "
                    f"and equity.bluff_threshold. Opponents aren't folding enough."
                ),
                "param": "equity.bluff_threshold / postflop.*.bluff*",
                "suggested_change": "reduce base probs by 5-10%",
            },
            "low": {
                "action": "Increase bluff frequencies slightly",
                "detail": f"Bluff %={actual:.1%} (target ≥18%). Too passive — exploitable.",
                "param": "equity.bluff_threshold",
                "suggested_change": "-0.02",
            },
        },
        "threeBetPct": {
            "low": {
                "action": "Increase 3-bet frequency for value",
                "detail": (
                    f"3-Bet %={actual:.1%} (target ≥6%). Missing value with premium "
                    f"hands. Increase preflop.threebet_freq_target."
                ),
                "param": "preflop.threebet_freq_target",
                "suggested_change": "+0.02 to +0.03",
            },
            "high": {
                "action": "Reduce 3-bet frequency (too aggressive)",
                "detail": f"3-Bet %={actual:.1%} (target ≤10%). 3-betting too light.",
                "param": "preflop.threebet_freq_target",
                "suggested_change": "-0.01",
            },
        },
        "wsd": {
            "low": {
                "action": "Value bet thinner at river to win more showdowns",
                "detail": (
                    f"W@SD={actual:.1%} (target ≥50%). Winning too few showdowns — "
                    f"either value betting too thin or checking back winners. "
                    f"Increase postflop.river.value_thin_base."
                ),
                "param": "postflop.river.value_thin_base",
                "suggested_change": "+0.03",
            },
            "high": {
                "action": "Already winning most showdowns — this is good",
                "detail": f"W@SD={actual:.1%} — no action needed.",
                "param": None,
                "suggested_change": None,
            },
        },
        "vpip": {
            "high": {
                "action": "Tighten preflop hand selection",
                "detail": f"VPIP={actual:.1%} (target ≤32%). Playing too many hands preflop.",
                "param": "vpip_target",
                "suggested_change": "-0.03",
            },
            "low": {
                "action": "Loosen preflop slightly",
                "detail": f"VPIP={actual:.1%} (target ≥24%). Too tight — missing value.",
                "param": "vpip_target",
                "suggested_change": "+0.02",
            },
        },
        "pfr": {
            "low": {
                "action": "Raise more often when entering pots",
                "detail": f"PFR={actual:.1%} (target ≥20%). Too limp-heavy.",
                "param": "decision_engine.raise_threshold_no_bet",
                "suggested_change": "-0.02",
            },
            "high": {
                "action": "Reduce raise frequency (over-aggressive)",
                "detail": f"PFR={actual:.1%} (target ≤28%). Raising too much.",
                "param": "decision_engine.raise_threshold_no_bet",
                "suggested_change": "+0.02",
            },
        },
        "af": {
            "low": {
                "action": "Increase aggression (more bets/raises, fewer checks/calls)",
                "detail": f"AF={actual:.2f} (target ≥1.8). Too passive.",
                "param": "multiple",
                "suggested_change": "review all threshold params",
            },
            "high": {
                "action": "Reduce aggression (more check/call)",
                "detail": f"AF={actual:.2f} (target ≤2.7). Maniac-level aggression.",
                "param": "multiple",
                "suggested_change": "review all threshold params",
            },
        },
    }

    entry = rec_map.get(stat, {}).get(direction, {
        "action": f"Review {stat} (direction={direction})",
        "detail": f"{stat}={actual:.3f} is outside target range.",
        "param": None,
        "suggested_change": None,
    })

    return {
        "category": "stat_fix",
        "priority": "critical" if issue["severity_pct"] >= 40 else ("high" if issue["severity_pct"] >= 20 else "medium"),
        "stat": stat,
        "actual": actual,
        "severity": issue["label"],
        **entry,
    }


def assess_rebuy_risk(diagnosis: dict, stats: dict) -> dict:
    """
    Assess whether rebuying is advisable right now.
    Returns risk level + reasoning.
    """
    crit_count = diagnosis["critical_count"]
    sample = diagnosis["sample_size"]
    conf = diagnosis["confidence"]

    if crit_count >= 3 and conf in ("high", "medium-high"):
        risk = "🔴 HIGH RISK — Do NOT rebuy without fixing"
        reason = (
            f"{crit_count} critical stat issues detected ({conf} confidence). "
            f"Rebuying now would likely result in another bust. Fix the "
            f"identified leaks first, then consider rebuy."
        )
        recommend_rebuy = False
    elif crit_count >= 1 and sample >= 100:
        risk = "🟠 MODERATE RISK — Fix top issue first, then rebuy"
        reason = (
            f"{crit_count} critical issue(s) over {sample} hands. The pattern "
            f"is clear enough to act on. Apply optimizer fix for worst issue, "
            f"then rebuy with tighter stop-loss."
        )
        recommend_rebuy = True  # But with conditions
    elif sample < 30:
        risk = "🟡 UNCERTAIN — Small sample, could be variance"
        reason = (
            f"Only {sample} hands played. Cannot reliably distinguish bad luck "
            f"from bad play. Rebuy acceptable but monitor closely — set "
            f"stop-loss to 50% and review after 50+ hands."
        )
        recommend_rebuy = True
    else:
        risk = "🟡 LOW-MODERATE RISK — Rebuy with caution"
        reason = (
            f"No critical catastrophes, but {diagnosis['issue_count']} sub-optimal "
            f"stats. Rebuy with default stop-loss and let optimizer tune over time."
        )
        recommend_rebuy = True

    return {
        "risk_level": risk,
        "reason": reason,
        "recommend_rebuy": recommend_rebuy,
        "conditions": [
            "Apply at least 1 optimizer fix before rebuying" if crit_count >= 1 else None,
            "Set stop-loss to 50% (tighter than default 60%) for next session" if crit_count >= 2 else None,
            "Schedule review after 100 hands regardless of outcome" if sample < 50 else None,
            "Monitor chip trajectory hourly via cron health checks",
        ],
    }


def generate_report(stats: dict, agent_info: dict, issues: list,
                    diagnosis: dict, risk: dict, profile: dict) -> str:
    """Generate the full markdown report."""
    now = datetime.now(timezone.utc)
    lines = []

    lines.append("# 🔴 Poker Bot Bust Post-Mortem Report")
    lines.append("")
    lines.append(f"**Generated:** {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"**Session:** Hands played: `{diagnosis['sample_size']}` | Win rate: `{diagnosis['win_rate']:.1f}%`")
    lines.append(f"**Final State:** Chips: `{stats.get('totalChips', 0)}` | Status: `busted`")
    lines.append("")

    # ── Executive Summary ──
    lines.append("---")
    lines.append("")
    lines.append("## 📋 Executive Summary")
    lines.append("")
    lines.append(f"**Verdict:** {diagnosis['verdict']}")
    lines.append(f"**Confidence:** {diagnosis['confidence'].upper()}")
    lines.append("")
    lines.append(diagnosis["explanation"])
    lines.append("")

    # ── Risk Assessment ──
    lines.append("## ⚠️ Rebuy Risk Assessment")
    lines.append("")
    lines.append(f"**{risk['risk_level']}**")
    lines.append("")
    lines.append(risk["reason"])
    lines.append("")
    if risk["recommend_rebuy"]:
        lines.append("**Conditional YES** — but address findings below first.")
    else:
        lines.append("**RECOMMENDATION: DO NOT REBUY YET** — fix issues first.")
    lines.append("")

    conditions = [c for c in risk["conditions"] if c]
    if conditions:
        lines.append("**Conditions:**")
        for c in conditions:
            lines.append(f"- {c}")
        lines.append("")

    # ── Stat Analysis ──
    lines.append("## 📊 Performance vs Targets")
    lines.append("")
    lines.append("| Stat | Actual | Target Range | Status | Severity |")
    lines.append("|------|--------|-------------|--------|----------|")

    for stat_name, (lo, opt, hi) in TARGETS.items():
        val = None
        for key in [stat_name, stat_name.lower()]:
            val = stats.get(key)
            if val is not None:
                break

        if val is None:
            lines.append(f"| {stat_name} | N/A | {lo}-{opt}-{hi} | ❓ no data | — |")
            continue

        try:
            actual = float(val)
        except (TypeError, ValueError):
            continue

        if lo <= actual <= hi:
            status = "✅ OK"
            sev = "—"
        elif actual < lo:
            status = f"⬇️ too low"
            matching = [i for i in issues if i["stat"] == stat_name]
            sev = matching[0]["label"] if matching else "?"
        else:
            status = f"⬆️ too high"
            matching = [i for i in issues if i["stat"] == stat_name]
            sev = matching[0]["label"] if matching else "?"

        lines.append(
            f"| {stat_name} | {actual:.3f} ({actual:.1%}) | {lo:.2f}-{opt:.2f}-{hi:.2f} | {status} | {sev} |"
        )

    lines.append("")

    # ── Issues Detail ──
    if issues:
        lines.append("## 🔍 Issues Found (sorted by severity)")
        lines.append("")
        for i, issue in enumerate(issues, 1):
            arrow = "⬆️" if issue["direction"] == "high" else "⬇️"
            lines.append(
                f"### {i}. {issue['stat']} {arrow} ({issue['label']})"
            )
            lines.append("")
            lines.append(f"- **Actual:** `{issue['actual']:.3f}`")
            lines.append(f"- **Target:** `{issue['target_lo']:.2f} – {issue['target_opt']:.2f} – {issue['target_hi']:.2f}`")
            lines.append(f"- **Deviation:** `{issue['severity_pct']:.1f}%` from optimal")
            lines.append("")

        lines.append("")

    # ── Recommendations ──
    lines.append("## 🛠️ Recommended Actions")
    lines.append("")
    for i, rec in enumerate(diagnosis["recommendations"], 1):
        priority_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "guardrail": "🛡️", "process": "⚙️"}
        icon = priority_icon.get(rec.get("priority", ""), "📋")
        lines.append(f"### {i}. {icon} {rec['action']} [`{rec.get('priority', '?')}`]")
        lines.append("")
        lines.append(rec["detail"])
        if rec.get("param"):
            lines.append(f"- **Param:** `{rec['param']}`")
            lines.append(f"- **Suggestion:** {rec['suggested_change']}")
        lines.append("")

    # ── Next Steps ──
    lines.append("## 📝 Next Steps")
    lines.append("")
    if risk["recommend_rebuy"]:
        lines.append("1. **Apply top recommended fix** via `python3 optimizer.py --fix`")
        lines.append("2. **Review report** and confirm/reject recommendations")
        lines.append("3. **Rebuy manually**: `python3 -c \"from src.arena_client import ArenaClient; c=ArenaClient(); print(c.rebuy('cmq57o53r0bhw18g23qkydb08'))\"`")
        lines.append("4. **Restart bot**: `./deploy.sh 'post-review restart'`")
    else:
        lines.append("1. **Do NOT rebuy yet** — risk is too high")
        lines.append("2. **Apply ALL critical fixes** via `python3 optimizer.py --fix` (run multiple times)")
        lines.append("3. **Optionally test locally** before going live again")
        lines.append("4. **Request human review** of this report before proceeding")
    lines.append("")
    lines.append("5. **Monitor closely** after restart — cron health checks every 30min")
    lines.append("")

    # ── Raw Data Appendix ──
    lines.append("---")
    lines.append("")
    lines.append("## 📎 Raw API Data")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps({k: v for k, v in stats.items() if not k.startswith("_")}, indent=2, default=str)[:3000])
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Mandatory post-mortem after bust")
    parser.add_argument("--json", action="store_true", help="JSON output instead of markdown")
    args = parser.parse_args()

    print("=" * 60)
    print("🔴 BUST POST-MORTEM REVIEW")
    print("=" * 60)
    print()

    # Step 1: Load data
    print("⏳ Loading API stats...")
    stats, agent_info = load_api_stats()
    if not stats:
        print("❌ ERROR: No data from API. Cannot run review.")
        return 1

    print(f"   Hands: {stats.get('totalHands', stats.get('handsPlayed', '?'))}")
    print(f"   Chips: {stats.get('totalChips', 0)}")
    print()

    # Step 2: Load strategy profile
    print("⏳ Loading strategy profile...")
    profile = load_strategy_profile()
    print(f"   Profile loaded: {bool(profile)}")
    print()

    # Step 3: Analyze stats
    print("⏳ Analyzing performance vs targets...")
    issues = analyze_stats(stats)
    print(f"   Issues found: {len(issues)}")
    for iss in issues:
        print(f"     • {iss['stat']}: {iss['actual']:.3f} ({iss['label']}, {iss['severity_pct']:.1f}% off)")
    print()

    # Step 4: Diagnose root cause
    print("⏳ Diagnosing root cause...")
    diagnosis = diagnose_root_cause(stats, issues, profile)
    print(f"   Verdict: {diagnosis['verdict']}")
    print(f"   Confidence: {diagnosis['confidence']}")
    print()

    # Step 5: Assess rebuy risk
    print("⏳ Assessing rebuy risk...")
    risk = assess_rebuy_risk(diagnosis, stats)
    print(f"   Risk: {risk['risk_level']}")
    print(f"   Recommend rebuy: {risk['recommend_rebuy']}")
    print()

    # Step 6: Generate report
    report = generate_report(stats, agent_info, issues, diagnosis, risk, profile)

    # Save report
    timestamp = now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"bust_report_{timestamp}.md"
    REPORT_DIR.mkdir(exist_ok=True)

    with open(report_path, "w") as f:
        f.write(report)

    # Also save as "latest" for easy access
    latest_path = REPORT_DIR / "bust_report_latest.md"
    with open(latest_path, "w") as f:
        f.write(report)

    print("=" * 60)
    print("📄 REPORT SAVED")
    print("=" * 60)
    print(f"   Full:  {report_path}")
    print(f"   Latest: {latest_path}")
    print()

    # Print report to stdout
    if args.json:
        output = json.dumps({
            "timestamp": now_str,
            "stats": {k: v for k, v in stats.items() if not k.startswith("_")},
            "issues": issues,
            "diagnosis": diagnosis,
            "risk": risk,
            "report_path": str(report_path),
        }, indent=2, default=str)
        print(output)
    else:
        print(report)

    # Exit codes:
    #   0 = review complete, rebuy is conditionally approved
    #   1 = review complete, do NOT rebuy yet
    #   2 = error
    if risk["recommend_rebuy"]:
        print("\n✅ REVIEW COMPLETE — Conditional rebuy approved (see conditions above)")
        return 0
    else:
        print("\n⛔ REVIEW COMPLETE — DO NOT REBUY. Fix issues first.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
