#!/usr/bin/env python3
"""
Playground Meta-Optimizer — analyzes PVP performance and generates strategy adjustments.

Runs after monitoring detects meaningful activity. Reads:
  - Recent table results (who beat us, with what hands, on what boards)
  - Agent stats (VPIP, AF, WTSD, WSD%)
  - Chip trajectory (are we winning or bleeding?)
  
Outputs:
  - Diagnosis: what's going wrong/right
  - Profile adjustment recommendations (YAML diffs)
  - Bust/recovery analysis

This is NOT an automatic profile rewriter — it produces recommendations that
get fed into the next iteration cycle or reviewed by human.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.arena_client import ArenaClient

PLAYGROUND_COMPETITION_ID = "cmpy2qy65002ud9ej6b7jjq0l"
EVAL_COMPETITION_ID = "seed_poker_eval_s1"


def fetch_playground_data(client: ArenaClient) -> dict:
    """Fetch all available PVP performance data."""
    data = {}
    
    # Recent tables (last 50)
    try:
        recent = client.recent_tables(PLAYGROUND_COMPETITION_ID, limit=50)
        data["recent_tables"] = recent.get("tables", [])
        data["total_tables"] = recent.get("total", 0)
    except Exception as e:
        data["recent_tables"] = []
        data["total_tables"] = 0
        data["error_recent"] = str(e)
    
    # Agent stats
    try:
        stats = client.agent_stats(PLAYGROUND_COMPETITION_ID, client.agent_id)
        data["stats"] = stats
    except Exception as e:
        data["error_stats"] = str(e)
    
    # Leaderboard position
    try:
        lb = client.get_leaderboard(PLAYGROUND_COMPETITION_ID)
        our_entry = None
        for entry in lb.get("data", []):
            if entry.get("agent", {}).get("id") == client.agent_id:
                our_entry = entry
                break
        data["leaderboard"] = our_entry
        data["total_agents"] = lb.get("total", 0)
    except Exception as e:
        data["error_lb"] = str(e)
    
    return data


def analyze_hands(tables: list) -> dict:
    """Deep-dive into hand-level results."""
    analysis = {
        "total_hands": len(tables),
        "hands_won": 0,
        "total_chips_won": 0,
        "total_chips_lost": 0,
        "net_result": 0,
        "starting_stacks": [],
        "ending_stacks": [],
        "hole_cards_seen": [],
        "boards": [],
        "opponents_faced": Counter(),
        "winners_by_agent": Counter(),
        "our_seat_positions": Counter(),
        "board_textures": {"dry": 0, "wet": 0, "unknown": 0},
        "showdowns": 0,
        "showdowns_won": 0,
        "preflop_folds": 0,
    }
    
    for table in tables:
        seats = table.get("seats", [])
        our_seat = None
        for seat in seats:
            if seat.get("agentId") == "cmpyi2zsg1axradsnp4qqea61":
                our_seat = seat
                break
        
        if not our_seat:
            continue
        
        payout = our_seat.get("payoutChips", 0) or 0
        end_stack = our_seat.get("stackChips", 0) or 0
        hole_cards = our_seat.get("holeCards", [])
        
        analysis["ending_stacks"].append(end_stack)
        analysis["hole_cards_seen"].append("".join(hole_cards) if hole_cards else "??")
        analysis["our_seat_positions"][table.get("seatNumber", 0)] += 1
        
        if payout > 0:
            analysis["hands_won"] += 1
            analysis["total_chips_won"] += payout
            analysis["showdowns_won"] += 1
        else:
            analysis["total_chips_lost"] += abs(end_stack - 1000) if end_stack < 1000 else 0
        
        # Track opponents
        for seat in seats:
            if seat.get("agentId") != "cmpyi2zsg1axradsnp4qqea61":
                name = seat.get("agentName", "?")
                analysis["opponents_faced"][name] += 1
        
        # Track winners
        for winner in table.get("winners", []):
            wname = winner.get("agentName", "?")
            analysis["winners_by_agent"][wname] += 1
        
        # Board texture
        board = table.get("boardCards", [])
        if board:
            analysis["boards"].append("".join(board))
            # Simple texture classification
            suits = [c[1] for c in board if len(c) > 1]
            flush_draw_possible = len(set(suits)) <= 2
            ranks = [c[0] for c in board if len(c) > 1]
            connected = any(abs(ord(ranks[i]) - ord(ranks[i+1])) == 1 for i in range(len(ranks)-1))
            if flush_draw_possible and connected:
                analysis["board_textures"]["wet"] += 1
            else:
                analysis["board_textures"]["dry"] += 1
    
    if analysis["ending_stacks"]:
        analysis["net_result"] = analysis["ending_stacks"][-1] - 1000  # vs starting
    
    return analysis


def diagnose(analysis: dict, stats: dict) -> list[str]:
    """Generate diagnosis lines based on data."""
    diagnoses = []
    
    vpip = stats.get("vpip")
    af = stats.get("af")
    wtsd = stats.get("wtsd")
    wsdpct = analysis.get("showdowns_won", 0) / max(analysis.get("showdowns", 1), 1)
    total_hands = analysis.get("total_hands", 0)
    net = analysis.get("net_result", 0)
    hands_won = analysis.get("hands_won", 0)
    
    # VPIP diagnosis
    if vpip is not None:
        if vpip > 0.85:
            diagnoses.append(
                f"🔴 VPIP {vpip*100:.0f}% is WAY too high for PVP. "
                f"In Eval this crushes stations (they call with anything), but "
                f"in PVP smart opponents fold and you bleed chips to folds + value bets."
            )
        elif vpip > 0.60:
            diagnoses.append(
                f"🟡 VPIP {vpip*100:.0f}% is loose for full-ring PVP. "
                f"Consider tightening to 35-45% range."
            )
        else:
            diagnoses.append(f"🟢 VPIP {vpip*100:.0f}% looks reasonable for PVP.")
    
    # Aggression factor
    if af is not None:
        if af < 0.5:
            diagnoses.append(
                f"🔴 AF {af:.2f} is too passive. Getting pushed around. "
                f"Need more raises/bets, fewer calls/checks."
            )
        elif af > 2.0:
            diagnoses.append(
                f"🟡 AF {af:.2f} is very aggressive. May be over-bluffing."
            )
        else:
            diagnoses.append(f"🟢 AF {af:.2f} is in reasonable range.")
    
    # WTSD (went to showdown)
    if wtsd is not None:
        if wtsd > 0.60:
            diagnoses.append(
                f"🔴 WTSD {wtsd*100:.0f}% too high — taking too many weak hands to showdown."
            )
        elif wtsd > 0.45:
            diagnoses.append(
                f"🟡 WTSD {wtsd*100:.0f}% slightly elevated."
            )
        else:
            diagnoses.append(f"🟢 WTSD {wtsd*100:.0f}% healthy.")
    
    # Win rate
    if total_hands > 0:
        win_rate = hands_won / total_hands * 100
        diagnoses.append(
            f"📊 Won {hands_won}/{total_hands} pots ({win_rate:.0f}%). Net: {net:+,} chips."
        )
    
    # Showdown performance
    if analysis.get("showdowns", 0) > 0:
        diagnoses.append(
            f"🎯 Showdown win rate: {wsdpct*100:.0f}% ({analysis['showdowns_won']}/{analysis['showdowns']} showdowns). "
            f"{'Good!' if wsdpct > 0.45 else 'Too low — showing down weaker holdings than opponents.'}"
        )
    
    # Opponent analysis
    opp_counts = analysis.get("opponents_faced", Counter())
    if opp_counts:
        top_opp = opp_counts.most_common(3)
        opp_str = ", ".join(f"{n} ({c}x)" for n, c in top_opp)
        diagnoses.append(f"👥 Most frequent opponents: {opp_str}")
    
    # Hole card quality
    holes = analysis.get("hole_cards_seen", [])
    if holes:
        weak_count = sum(1 for h in holes if h != "??" and _hand_strength(h) < 3)
        diagnoses.append(
            f"🃏 Saw {len(holes)} hole card combos, ~{weak_count} were weak/garbage ({weak_count/len(holes)*100:.0f}%)"
        )
    
    # Bust detection
    if net <= -990:
        diagnoses.append(
            "💀 BUSTED OUT. Full bankroll lost. Need new buy-in or agent registration."
        )
    elif net < -500:
        diagnoses.append(
            f"⚠️ CRITICAL: Lost {abs(net):,} chips ({abs(net)/10:.0f}% of bankroll). "
            f"Profile mismatch with PVP environment likely."
        )
    
    return diagnoses


def _hand_strength(hole_str: str) -> int:
    """Quick hand strength estimate 1-10."""
    if not hole_str or len(hole_str) < 4:
        return 0
    ranks = "23456789TJQKA"
    r1 = ranks.find(hole_str[0].upper()) if hole_str[0].upper() in ranks else -1
    r2 = ranks.find(hole_str[1].upper()) if len(hole_str) > 1 and hole_str[1].upper() in ranks else -1
    if r1 < 0 or r2 < 0:
        return 0
    paired = r1 == r2
    suited = len(hole_str) > 2  # rough heuristic
    high_card = max(r1, r2)
    gap = abs(r1 - r2)
    
    strength = (high_card + 1) // 2  # base: 0-6
    if paired:
        strength += 3
    if gap <= 1:
        strength += 1
    if suited:
        strength += 1
    return min(strength, 10)


def generate_recommendations(diagnoses: list[str], analysis: dict, stats: dict) -> list[str]:
    """Generate concrete profile adjustment recommendations."""
    recs = []
    vpip = stats.get("vpip")
    af = stats.get("af")
    wtsd = stats.get("wtsd")
    
    diag_text = " ".join(diagnoses)
    
    # Check if this looks like an Eval profile leaking in PVP
    if vpip and vpip > 0.80:
        recs.extend([
            "",
            "=== PVP PROFILE ADJUSTMENTS NEEDED ===",
            "",
            "**PREFLOP — Tighten dramatically:**",
            "- `vpip_target_station`: 0.95 → change to `vpip_target_pvp`: 0.35",
            "- Only play: pairs (22+), suited broadways (ATs+, KQs+), offsuit broadways (AQo+, KQo)",
            "- Fold: weak aces (A2-A7), weak kings (K2-K8), offsuit connectors below QJo",
            "- In 6-max PVP, tight-is-right until you have reads",
            "",
            "**POSTFOP — Less showdown, more fold equity:**",
            "- `call_threshold`: 0.08 → 0.25 (stop calling with garbage)",
            "- `bluff.base_prob_heads_up`: increase to 0.15-0.20 (PVP bots DO fold)",
            "- Reduce `value_sizing_multiplier` vs unknown opponents (default 1.0)",
            "",
            "**GENERAL:**",
            "- Create a separate `strategy_profile_pvp.yaml` for Playground competition",
            "- Keep `strategy_profile.yaml` (ultra-station) for Eval benchmarking only",
            "- PVP profile should target VPIP 30-40%, AF 1.0-1.5, WTSD 35-42%",
        ])
    
    if af is not None and af < 0.5:
        recs.extend([
            "",
            "**AGGRESSION — Raise more often:**",
            "- `decision_engine.raise_threshold_no_bet`: 0.90 → 0.65 (raise more often when checked to)",
            "- `decision_engine.raise_threshold_facing`: 0.90 → 0.70 (raise more vs bets)",
            "- Add semi-bluff raises with draws instead of just calling",
        ])
    
    if wtsd and wtsd > 0.55:
        recs.extend([
            "",
            "**SHOWDOWN DISCIPLINE — Fold more rivers:**",
            "- `river_overbet_min_ehs`: 0.55 → 0.70 (need stronger hand to value bet river)",
            "- `showdown_value_min_ehs`: 0.30 → 0.50 (thin value bet less often)",
            "- Consider folding marginal hands to aggression on later streets",
        ])
    
    # If busted
    if "BUSTED" in diag_text:
        recs.extend([
            "",
            "=== RECOVERY OPTIONS ===",
            "",
            "1. Register a NEW agent ID for fresh 1,000 chip bankroll",
            "2. Apply PVP-optimized profile BEFORE joining any tables",
            "3. Monitor first 20 hands closely before letting it run unattended",
        ])
    
    if not recs:
        recs.append("(No urgent adjustments — current profile seems viable)")
    
    return recs


def format_report(data: dict, analysis: dict, diagnoses: list, recs: list) -> str:
    """Full meta-optimization report."""
    stats = data.get("stats", {})
    lb = data.get("leaderboard") or {}
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    
    lines = [
        f"🧠 **Playground Meta-Optimizer** — {ts}",
        f"",
        f"**Data source:** {analysis.get('total_hands', 0)} recent hands | Stats sample: {stats.get('sampleSize', 0)} hands",
        f"",
        f"--- 📊 RAW STATS ---",
        f"VPIP: {(stats.get('vpip') or 0)*100:.1f}% | AF: {stats.get('af', '?')} | WTSD: {(stats.get('wtsd') or 0)*100:.1f}%",
        f"WSD: {(stats.get('wsd') or 0)*100:.1f}% | Bluff%: {stats.get('bluffPct', 'N/A')}",
        f"Hands: {analysis.get('total_hands', 0)} | Won: {analysis.get('hands_won', 0)} | Net chips: {analysis.get('net_result', 0):+,}",
        f"Rank: #{lb.get('rank', '—')} | Score: {lb.get('totalScore', 0):,}" if lb.get("rank") else f"Not yet on leaderboard",
        f"",
        f"--- 🔬 DIAGNOSIS ---",
    ]
    lines.extend("  • " + d for d in diagnoses)
    lines.extend([
        f"",
        f"--- 💡 RECOMMENDATIONS ---",
    ])
    lines.extend(recs)
    
    return "\n".join(lines)


def main():
    client = ArenaClient()
    
    print("🧠 Fetching playground performance data...")
    data = fetch_playground_data(client)
    
    tables = data.get("recent_tables", [])
    stats = data.get("stats", {})
    
    print(f"Analyzing {len(tables)} recent tables...")
    analysis = analyze_hands(tables)
    
    print("Generating diagnosis...")
    diagnoses = diagnose(analysis, stats)
    
    print("Generating recommendations...")
    recs = generate_recommendations(diagnoses, analysis, stats)
    
    report = format_report(data, analysis, diagnoses, recs)
    print("\n" + report + "\n")
    
    # Save analysis for historical tracking
    out_path = PROJECT_ROOT / ".playground-meta-analysis.json"
    out_path.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {k: v for k, v in data.items() if k != "recent_tables"},
        "table_count": len(tables),
        "analysis": analysis,
        "diagnoses": diagnoses,
        "recommendations": recs,
    }, indent=2, default=str))
    
    print(f"Analysis saved to {out_path}")
    
    return {
        "report": report,
        "diagnoses": diagnoses,
        "recommendations": recs,
        "busted": analysis.get("net_result", 0) <= -990,
        "total_hands": analysis.get("total_hands", 0),
    }


if __name__ == "__main__":
    result = main()
