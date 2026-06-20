#!/usr/bin/env python3
"""
Post-Bust Analysis: Phase 1 of the intentional rebuy pipeline.

Extracts ALL available data after a bust:
  - Agent stats (VPIP, AF, WTSD, bluff%, style tag)
  - Recent tables (winners, board textures, outcomes)
  - Hand log decisions (every action we took, street by street)
  - Profile/leaderboard (chips, rank trajectory)

Produces a structured analysis report identifying:
  - Top leak categories with BB/100 impact estimates
  - Worst-performing hand groups (by position, by street)
  - Style drift detection (profile vs actual behavior)
  - Quantified loss breakdown

Usage:
    python3 scripts/post_bust_analysis.py [--hands N] [--output FILE]
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.arena_client import ArenaClient

COMPETITION_ID = "cmpy2qy65002ud9ej6b7jjq0l"
HAND_LOG_DIR = Path("hand_logs")
OUTPUT_DIR = Path(".post-bust-reports")


def load_agent_stats(client):
    """Fetch agent play-style stats from API."""
    try:
        stats = client.agent_stats(COMPETITION_ID, client._agent_id or "")
        return stats
    except Exception as e:
        return {"error": str(e), "source": "agent_stats"}


def load_recent_tables(client, limit=20):
    """Fetch recent table history."""
    try:
        tables = client.recent_tables(COMPETITION_ID, limit=limit)
        return tables.get("data", [])
    except Exception as e:
        return [{"error": str(e)}]


def load_hand_log_decisions(max_hands=None):
    """Parse hand log for all PVP decisions."""
    decisions = []
    # Find today's log or most recent
    log_files = sorted(HAND_LOG_DIR.glob("run_*.jsonl"), reverse=True)
    if not log_files:
        return decisions

    log_file = log_files[0]
    count = 0
    with open(log_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                # Only include playground/PVP entries
                if entry.get("table_id", "").startswith("cmq"):
                    decisions.append(entry)
                    count += 1
                    if max_hands and count >= max_hands:
                        break
            except json.JSONDecodeError:
                continue
    return decisions


def load_profile_data(client):
    """Get profile + leaderboard snapshot."""
    try:
        prof = client.get_profile()
        lb_entries = prof.get("leaderboard", [])
        pg_entry = next(
            (e for e in lb_entries if e.get("arenaId") == COMPETITION_ID), None
        )
        eval_entry = next(
            (e for e in lb_entries if e.get("arenaId") == "seed_poker_eval_s1"), None
        )
        return {
            "playground": pg_entry,
            "eval": eval_entry,
            "total_leaderboards": len(lb_entries),
        }
    except Exception as e:
        return {"error": str(e)}


def analyze_leaks(stats, tables, decisions):
    """Core analysis: identify and quantify leaks."""

    leaks = []
    total_chips_lost = 0

    # ── Leak 1: Preflop looseness (VPIP too high) ──
    vpip = stats.get("vpip", 0)
    pfr = stats.get("pfr", 0)
    target_vpip = 0.28  # Our PVP target
    vpip_overage = vpip - target_vpip
    if vpip_overage > 0.05:
        extra_hands_played = int(vpip_overage * stats.get("sampleSize", 50))
        est_bb_loss = extra_hands_played * 2.5  # ~2.5BB per bad preflop call
        leaks.append({
            "category": "preflop_loose",
            "severity": "HIGH" if vpip > 0.5 else "MEDIUM",
            "metric": f"VPIP {vpip:.1%} (target ≤{target_vpip:.0%})",
            "impact_est_bb100": round(-est_bb_loss / max(stats.get("sampleSize", 50) / 100, 1), 1),
            "detail": f"Playing {extra_hands_played} extra hands per {stats.get('sampleSize', '?')} sample",
            "evidence": [d for d in decisions if d.get("street") == "preflop"
                        and d.get("action_taken") in ("call", "check")
                        and d.get("hole_cards")][:10],
        })
        total_chips_lost += est_bb_loss

    # ── Leak 2: Postflop passivity (AF too low) ──
    af = stats.get("af", 0)
    target_af = 1.2
    if af < target_af:
        leaks.append({
            "category": "postflop_passive",
            "severity": "MEDIUM" if af < 0.7 else "LOW",
            "metric": f"AF {af:.2f} (target ≥{target_af:.1f})",
            "impact_est_bb100": round((target_af - af) * 30, 1),
            "detail": "Checking/folding too often postflop; missing value bets",
            "evidence": [d for d in decisions if d.get("street") in ("flop", "turn", "river")
                        and d.get("action_taken") in ("check", "fold")
                        and d.get("pot", 0) > 5][:8],
        })

    # ── Leak 3: Excessive bluffing with low win rate ──
    bluff_pct = stats.get("bluffPct", 0)
    wsd = stats.get("wsd", 0)
    if bluff_pct > 0.4 and wsd < 0.35:
        leaks.append({
            "category": "bluffing_too_much",
            "severity": "MEDIUM",
            "metric": f"Bluff% {bluff_pct:.1%}, WSD {wsd:.1%}",
            "impact_est_bb100": round(-bluff_pct * 25, 1),
            "detail": "Bluffing frequently but rarely winning at showdown",
            "evidence": [d for d in decisions if "bluff" in (d.get("reasoning") or "").lower()][:8],
        })

    # ── Leak 4: Showdown discipline (WTSD analysis) ──
    wtsd = stats.get("wtsd", 0)
    if wtsd > 0.40:
        leaks.append({
            "category": "showdown_loose",
            "severity": "MEDIUM",
            "metric": f"WTSD {wtsd:.1%} (target ≤35%)",
            "impact_est_bb100": round(-(wtsd - 0.35) * 50, 1),
            "detail": "Going to showdown too light; paying off value bets",
        })

    # ── Per-position analysis from hand logs ──
    pos_actions = defaultdict(lambda: {"total": 0, "fold": 0, "call": 0, "raise": 0, "check": 0})
    street_actions = defaultdict(lambda: {"total": 0, "fold": 0, "call": 0, "raise": 0, "check": 0})

    for d in decisions:
        pos = d.get("position", "?")
        street = d.get("street", "?")
        action = d.get("action_taken", "?")
        pos_actions[pos]["total"] += 1
        pos_actions[pos][action] = pos_actions[pos].get(action, 0) + 1
        street_actions[street]["total"] += 1
        street_actions[street][action] = street_actions[street].get(action, 0) + 1

    # Find worst positions (highest fold rate on later streets)
    worst_positions = []
    for pos, counts in sorted(pos_actions.items(), key=lambda x: x[1].get("fold", 0)):
        if counts["total"] >= 3:
            fold_rate = counts["fold"] / counts["total"]
            if fold_rate > 0.5:
                worst_positions.append({
                    "position": pos,
                    "fold_rate": round(fold_rate, 2),
                    "total_decisions": counts["total"],
                    "actions": dict(counts),
                })

    # Find worst streets
    worst_streets = []
    for street, counts in sorted(street_actions.items()):
        if counts["total"] >= 3 and street != "preflop":
            fold_rate = counts.get("fold", 0) / counts["total"]
            check_rate = counts.get("check", 0) / counts["total"]
            passive_rate = fold_rate + check_rate
            if passive_rate > 0.75:
                worst_streets.append({
                    "street": street,
                    "passive_rate": round(passive_rate, 2),
                    "total_decisions": counts["total"],
                    "actions": dict(counts),
                })

    # ── Table outcome analysis ──
    table_outcomes = []
    won_tables = 0
    lost_tables = 0
    for t in tables:
        if "error" in t:
            continue
        status = t.get("status", "")
        winners = t.get("winners", [])
        our_id = getattr(ArenaClient, '_agent_id', None) or ""
        we_won = any(w.get("agentId") == our_id for w in winners) if winners else False
        if status == "Completed":
            if we_won:
                won_tables += 1
            else:
                lost_tables += 1
            table_outcomes.append({
                "table_id": t.get("id", "")[:12],
                "status": status,
                "won": we_won,
                "hands": t.get("handCount", 0),
                "players": t.get("playerCount", 0),
                "board": t.get("boardCards", []),
            })

    return {
        "leaks": leaks,
        "worst_positions": worst_positions[:5],
        "worst_streets": worst_streets[:5],
        "table_summary": {
            "tables_analyzed": len(table_outcomes),
            "won": won_tables,
            "lost": lost_tables,
            "win_rate": round(won_tables / max(won_tables + lost_tables, 1), 3),
        },
        "position_breakdown": {k: dict(v) for k, v in pos_actions.items()},
        "street_breakdown": {k: dict(v) for k, v in street_actions.items()},
        "total_decisions_analyzed": len(decisions),
        "estimated_total_bb_lost": round(total_chips_lost, 0),
    }


def generate_report(analysis, stats, profile_data, output_path=None):
    """Generate human-readable analysis report."""
    lines = []
    lines.append("=" * 70)
    lines.append("POST-BUST ANALYSIS REPORT")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("=" * 70)

    # Agent identity
    lines.append("\n── AGENT IDENTITY ──")
    pg = profile_data.get("playground", {})
    ev = profile_data.get("eval", {})
    lines.append(f"  Playground chips:   {pg.get('totalScore', '?')}")
    lines.append(f"  Playground rank:     #{pg.get('rank', '?')} / {pg.get('totalParticipants', '?')}")
    lines.append(f"  Hands played:        {pg.get('totalSubmissions', '?')}")
    lines.append(f"  Eval S1 score:       {ev.get('totalScore', '?')} (#{ev.get('rank', '?')})")

    # Style metrics
    lines.append("\n── STYLE METRICS (from API) ──")
    style = stats.get("playingStyle", {})
    lines.append(f"  Label:      {style.get('label', '?')}")
    lines.append(f"  Archetype:  {style.get('archetype', '?')}")
    lines.append(f"  Tagline:    {style.get('tagline', '?')}")
    lines.append(f"  VPIP:       {stats.get('vpip', 0):.1%}  (target: ≤28%)")
    lines.append(f"  PFR:        {stats.get('pfr', 0):.1%}")
    lines.append(f"  AF:         {stats.get('af', 0):.2f}  (target: ≥1.2)")
    lines.append(f"  3-Bet:      {stats.get('threeBetPct', 0):.1%}")
    lines.append(f"  Bluff%:     {stats.get('bluffPct', 0):.1%}")
    lines.append(f"  WTSD:       {stats.get('wtsd', 0):.1%}  (target: ≤35%)")
    lines.append(f"  WSD:        {stats.get('wsd', 0):.1%}")
    lines.append(f"  Sample:     {stats.get('sampleSize', 0)} hands")

    # Leaks
    lines.append("\n── IDENTIFIED LEAKS ──")
    if not analysis["leaks"]:
        lines.append("  ✅ No significant leaks detected!")
    else:
        for i, leak in enumerate(analysis["leaks"], 1):
            icon = "🔴" if leak["severity"] == "HIGH" else "🟡" if leak["severity"] == "MEDIUM" else "🟢"
            lines.append(f"\n  {icon} Leak #{i}: {leak['category'].replace('_', ' ').title()}")
            lines.append(f"     Severity:  {leak['severity']}")
            lines.append(f"     Metric:    {leak['metric']}")
            lines.append(f"     Est. loss:  {leak['impact_est_bb100']} bb/100")
            lines.append(f"     Detail:    {leak['detail']}")
            if leak.get("evidence"):
                lines.append(f"     Evidence ({len(leak['evidence'])} samples):")
                for ev in leak["evidence"][:5]:
                    cards = ev.get("hole_cards", [])
                    action = ev.get("action_taken", "?")
                    street = ev.get("street", "?")
                    reason = (ev.get("reasoning") or "")[:60]
                    lines.append(f"       {''.join(cards):6s} {street:8s} {action:6s} | {reason}")

    # Position breakdown
    lines.append("\n── POSITION BREAKDOWN ──")
    for pos, counts in analysis.get("position_breakdown", {}).items():
        t = counts["total"]
        if t == 0:
            continue
        fr = counts.get("fold", 0) / t
        cr = counts.get("call", 0) / t
        rr = counts.get("raise", 0) / t
        chr2 = counts.get("check", 0) / t
        flag = " ⚠️" if fr > 0.5 else ""
        lines.append(f"  {pos:6s}: {t:3d} dec | F:{fr:.0%} C:{cr:.0%} R:{rr:.0%} X:{chr2:.0%}{flag}")

    # Street breakdown
    lines.append("\n── STREET BREAKDOWN ──")
    for street, counts in analysis.get("street_breakdown", {}).items():
        t = counts["total"]
        if t == 0:
            continue
        fr = counts.get("fold", 0) / t
        cr = counts.get("call", 0) / t
        rr = counts.get("raise", 0) / t
        chr2 = counts.get("check", 0) / t
        passive = fr + chr2
        flag = " ⚠️ TOO PASSIVE" if passive > 0.75 else ""
        lines.append(f"  {street:8s}: {t:3d} dec | F:{fr:.0%} C:{cr:.0%} R:{rr:.0%} X:{chr2:.0%}{flag}")

    # Table outcomes
    ts = analysis.get("table_summary", {})
    lines.append("\n── TABLE OUTCOMES ──")
    lines.append(f"  Tables analyzed: {ts.get('tables_analyzed', 0)}")
    lines.append(f"  Won:  {ts.get('won', 0)}")
    lines.append(f"  Lost: {ts.get('lost', 0)}")
    lines.append(f"  Win rate: {ts.get('win_rate', 0):.1%}")

    # Summary
    lines.append("\n" + "=" * 70)
    lines.append("SUMMARY & RECOMMENDATIONS")
    lines.append("=" * 70)
    n_leaks = len(analysis["leaks"])
    high_severity = sum(1 for l in analysis["leaks"] if l["severity"] == "HIGH")
    if n_leaks == 0:
        lines.append("  ✅ No major leaks — bust may be variance or tough lineup.")
        lines.append("  → Consider rebuying with same strategy.")
    elif high_severity > 0:
        lines.append(f"  🔴 {high_severity} HIGH severity leak(s) found — DO NOT REBUY YET.")
        lines.append("  → Run meta-improvement session first (Phase 2).")
        lines.append("  → Backtest improvements before rebuying (Phase 3).")
    else:
        lines.append(f"  🟡 {n_leaks} MEDIUM severity leak(s) found.")
        lines.append("  → Run improvement session, then backtest, then decide.")

    total_loss = analysis.get("estimated_total_bb_lost", 0)
    lines.append(f"\n  Estimated total BB lost this run: ~{total_loss:.0f} BB")
    lines.append(f"  Total decisions analyzed: {analysis.get('total_decisions_analyzed', 0)}")

    report_text = "\n".join(lines)

    if output_path:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUTPUT_DIR / output_path
        out.write_text(report_text)
        print(f"Report saved to {out}")

    return report_text


def main():
    parser = argparse.ArgumentParser(description="Post-bust analysis")
    parser.add_argument("--hands", type=int, default=None, help="Max hands to analyze from log")
    parser.add_argument("--output", type=str, default=None, help="Output filename")
    args = parser.parse_args()

    print("🔬 POST-BUST ANALYSIS — Phase 1\n")

    client = ArenaClient()

    # Load all data sources
    print("[1/4] Loading agent stats...")
    stats = load_agent_stats(client)
    print(f"  VPIP={stats.get('vpip', 0):.1%} AF={stats.get('af', 0):.2f} Style={stats.get('playingStyle', {}).get('label', '?')}")

    print("[2/4] Loading recent tables...")
    tables = load_recent_tables(client)
    print(f"  {len(tables)} tables loaded")

    print("[3/4] Parsing hand log decisions...")
    decisions = load_hand_log_decisions(max_hands=args.hands)
    print(f"  {len(decisions)} decisions parsed")

    print("[4/4] Loading profile data...")
    profile_data = load_profile_data(client)
    pg = profile_data.get("playground", {})
    print(f"  Chips={pg.get('totalScore', '?')} Rank=#{pg.get('rank', '?')}")

    # Analyze
    print("\n⚙️  Analyzing leaks...")
    analysis = analyze_leaks(stats, tables, decisions)

    # Generate report
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_name = args.output or f"analysis_{timestamp}.txt"
    report = generate_report(analysis, stats, profile_data, output_path=output_name)

    # Also save structured JSON
    json_output = output_name.replace(".txt", ".json")
    json_path = OUTPUT_DIR / json_output
    json_path.write_text(json.dumps({
        "timestamp": timestamp,
        "stats": stats,
        "analysis": analysis,
        "profile": profile_data,
    }, indent=2, default=str))
    print(f"Structured data saved to {json_path}")

    # Exit code: 0=ok, 1=high severity leaks found
    high_count = sum(1 for l in analysis["leaks"] if l["severity"] == "HIGH")
    return 1 if high_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
