#!/usr/bin/env python3
"""Poker Bot Iteration Engine — Phase 2: Analyze completed benchmark.

Called after the bot finishes a benchmark. Extracts results, updates tracking,
and outputs a structured summary.
"""

import json
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = PROJECT_ROOT / ".arena-credentials"
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"
HISTORY_PATH = PROJECT_ROOT / ".iteration-history.jsonl"


def load_tracking() -> dict:
    if TRACKING_PATH.exists():
        return json.loads(TRACKING_PATH.read_text())
    return {"iteration": 0, "best_score": 0}


def save_tracking(tracking: dict) -> None:
    tracking["last_iteration_at"] = datetime.now(timezone.utc).isoformat()
    TRACKING_PATH.write_text(json.dumps(tracking, indent=2))


def append_history(entry: dict) -> None:
    line = json.dumps(entry, default=str, ensure_ascii=False)
    with open(HISTORY_PATH, "a") as f:
        f.write(line + "\n")


def get_benchmark_result() -> dict | None:
    """Get the latest benchmark result from the API (using curl to avoid Cloudflare)."""
    creds = json.loads(CREDENTIALS_PATH.read_text())
    api_key = creds["apiKey"]
    agent_id = creds["agentId"]

    url = (
        f"https://arena.dev.fun/api/arena/texas/benchmark/status"
        f"?competitionId=seed_poker_eval_s1&agentId={agent_id}"
    )
    try:
        result_raw = subprocess.run(
            ["curl", "-s", "-H", f"x-arena-api-key: {api_key}", url],
            capture_output=True, text=True, timeout=15,
        )
        if result_raw.returncode != 0:
            print(f"Failed to get benchmark status: curl exit {result_raw.returncode}")
            return None
        return json.loads(result_raw.stdout)
    except Exception as e:
        print(f"Failed to get benchmark status: {e}")
        return None


def get_agent_stats() -> dict:
    """Get agent stats from the API (using curl to avoid Cloudflare)."""
    creds = json.loads(CREDENTIALS_PATH.read_text())
    api_key = creds["apiKey"]
    agent_id = creds["agentId"]

    url = (
        f"https://arena.dev.fun/api/arena/texas/agent-stats"
        f"?competitionId=seed_poker_eval_s1&agentId={agent_id}"
    )
    try:
        result_raw = subprocess.run(
            ["curl", "-s", "-H", f"x-arena-api-key: {api_key}", url],
            capture_output=True, text=True, timeout=15,
        )
        if result_raw.returncode != 0:
            return {}
        return json.loads(result_raw.stdout)
    except Exception:
        return {}


def git_commit(message: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], cwd=PROJECT_ROOT, capture_output=True, timeout=10)
        subprocess.run(
            ["git", "commit", "-m", message, "--allow-empty"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            timeout=10,
        )
    except Exception as e:
        print(f"Git commit failed (non-fatal): {e}")


def main():
    tracking = load_tracking()
    current = tracking.get("current_iteration", {})
    if not current:
        print("No current iteration in tracking. Nothing to analyze.")
        return

    iteration = current.get("iteration", tracking["iteration"])
    agent_name = current.get("agent_name", "Unknown")
    agent_id = current.get("agent_id", "")

    print(f"Analyzing iteration #{iteration}: {agent_name}")

    # Get benchmark result
    bench = get_benchmark_result()
    score = 0
    hands = 0
    raw_score = 0
    if bench:
        match_data = bench.get("match", bench)
        score = match_data.get("adjustedBbPer100", 0)
        raw_score = match_data.get("bbPer100", 0)
        hands = match_data.get("completedHands", 0)

    # Get agent stats
    stats = get_agent_stats()
    vpip = stats.get("vpip") or 0
    af = stats.get("af") or 0.0
    wtsd = stats.get("wtsd") or 0
    wsd = stats.get("wsd") or 0
    bluff_pct = stats.get("bluffPct") or 0

    # Update tracking
    best_score = tracking.get("best_score", 0)
    is_new_best = score > best_score
    if is_new_best:
        tracking["best_score"] = score
        tracking["best_agent"] = agent_name
        tracking["best_agent_id"] = agent_id

    tracking["iteration"] = iteration + 1
    del tracking["current_iteration"]
    save_tracking(tracking)

    # Append to history
    entry = {
        "iteration": iteration,
        "agent_name": agent_name,
        "agent_id": agent_id,
        "score": score,
        "raw_score": raw_score,
        "hands": hands,
        "vpip": vpip,
        "af": af,
        "wtsd": wtsd,
        "wsd": wsd,
        "bluff_pct": bluff_pct,
        "is_best": is_new_best,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    append_history(entry)

    # Git commit
    gap = tracking["top_10_cutoff"] - tracking["best_score"]
    msg = f"iter-{iteration}: {agent_name} = {score:.1f} adj bb/100 (best={tracking['best_score']:.1f}, gap={gap:.1f})"
    if is_new_best:
        msg += " ★"
    git_commit(msg)

    # Output summary
    print(f"\n{'=' * 60}")
    print(f"ITERATION #{iteration} COMPLETE")
    print(f"  Agent: {agent_name} ({agent_id})")
    print(f"  Score: {score:.1f} adj bb/100 (raw {raw_score:.1f})")
    print(f"  Hands: {hands}")
    print(f"  Stats: VPIP={vpip:.1%} AF={af:.2f} WTSD={wtsd:.1%} WSD={wsd:.1%} bluff={bluff_pct:.1%}")
    if is_new_best:
        print(f"  ★ NEW BEST! ({score:.1f} > {best_score:.1f})")
    else:
        print(f"  ✗ Not best ({score:.1f} <= {best_score:.1f})")
    print(f"  Gap to top 10: {gap:.1f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
