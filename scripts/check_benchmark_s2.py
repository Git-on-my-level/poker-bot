#!/usr/bin/env python3
"""Check if Poker Benchmark S2 is open and auto-start a match if so."""

import sys
import json
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.arena_client import ArenaClient

BENCHMARK_S2_ID = "cmokprss3000dhdlq2xbtyh3n"
EVAL_S1_ID = "seed_poker_eval_s1"
OUR_AGENT_ID = "cmpyi2zsg1axradsnp4qqea61"

def main():
    c = ArenaClient()

    # Check all active competitions
    try:
        comps = c._request("GET", "/competition/list-all")
    except Exception as e:
        print(f"ERROR: Cannot reach API: {e}")
        sys.exit(1)

    if isinstance(comps, dict):
        comps = comps.get("data", comps.get("competitions", []))
    if not isinstance(comps, list):
        print(f"ERROR: Unexpected API response: {type(comps)}")
        sys.exit(1)

    # Find Benchmark S2 status
    bench_s2 = None
    for comp in comps:
        if comp.get("id") == BENCHMARK_S2_ID:
            bench_s2 = comp
            break

    if not bench_s2:
        print(f"ERROR: Benchmark S2 ({BENCHMARK_S2_ID}) not found in competition list")
        sys.exit(1)

    status = bench_s2.get("status", "unknown")
    name = bench_s2.get("name", "Poker Benchmark S2")

    if status.lower() not in ("active",):
        # Not yet open — silent exit (no notification)
        print(f"SILENT: {name} status={status}, not yet active")
        sys.exit(0)

    # Competition is active! Try to start a match
    print(f"🎯 {name} is ACTIVE! Attempting to start benchmark match...")

    try:
        result = c.benchmark_start(competition_id=BENCHMARK_S2_ID)
        match = result.get("match", result)
        match_id = match.get("id", "?")
        target_hands = match.get("targetHands", "?")
        print(f"✅ BENCHMARK S2 MATCH STARTED!")
        print(f"   Match ID: {match_id}")
        print(f"   Target hands: {target_hands}")
        print(f"   Agent: Scaling Forever ({OUR_AGENT_ID})")
    except Exception as e:
        err_msg = str(e)
        if "already exists" in err_msg.lower():
            # We already have a match — check its status
            try:
                status_result = c.benchmark_status(competition_id=BENCHMARK_S2_ID)
                match_info = status_result.get("match", {})
                match_status = match_info.get("status", "unknown")
                completed = match_info.get("completedHands", 0)
                target = match_info.get("targetHands", "?")
                adj_bb = match_info.get("adjustedBbPer100", "?")
                print(f"ℹ️ Match already exists: status={match_status}, hands={completed}/{target}, bb/100={adj_bb}")
                if match_status == "Completed":
                    print(f"🏆 Benchmark S2 completed! Score: {adj_bb} bb/100")
                elif match_status in ("Running", "InProgress"):
                    print(f"⏳ Match in progress: {completed}/{target} hands done")
                else:
                    print(f"   Full status: {json.dumps(match_info, indent=2, default=str)[:500]}")
            except Exception as se:
                print(f"Match exists but can't get status: {se}")
        elif "not currently active" in err_msg.lower():
            print(f"SILENT: Listed as active but API rejects start — may be transitional state")
            sys.exit(0)
        else:
            print(f"ERROR starting match: {type(e).__name__}: {err_msg}")
            sys.exit(1)

if __name__ == "__main__":
    main()
