#!/usr/bin/env python3
"""Poker Bot Iteration Engine — Phase 1: Register + Start benchmark.

This script handles the "start" phase of an iteration:
1. Reads tracking state
2. Registers a new agent
3. Starts the benchmark
4. Clears state file

Phase 2 (run_bot_and_analyze.py) handles running + analysis.
"""

import json
import random
import string
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = PROJECT_ROOT / ".arena-credentials"
STATE_PATH = PROJECT_ROOT / ".arena-poker-state"
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"

ADJECTIVES = [
    "Iron", "Steel", "Obsidian", "Granite", "Titanium",
    "Cobalt", "Platinum", "Chrome", "Nickel", "Mercury",
    "Sapphire", "Onyx", "Crimson", "Amber", "Emerald",
]
ANIMALS = [
    "Viper", "Cobra", "Mamba", "Panther", "Wolf",
    "Falcon", "Eagle", "Hawk", "Raven", "Shark",
    "Tiger", "Lion", "Bear", "Python", "Hyena",
]


def name_for_iteration(iteration: int) -> str:
    adj = ADJECTIVES[iteration % len(ADJECTIVES)]
    animal = ANIMALS[(iteration // len(ADJECTIVES)) % len(ANIMALS)]
    return f"{adj} {animal} {iteration}"


def handle_for_name(name: str) -> str:
    # Add short random suffix to avoid handle collisions on re-registration
    suffix = ''.join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return name.lower().replace(" ", "_").replace("-", "_")[:26] + f"_{suffix}"


def load_tracking() -> dict:
    if TRACKING_PATH.exists():
        return json.loads(TRACKING_PATH.read_text())
    return {
        "iteration": 0,
        "best_score": 265.78,
        "best_agent": "Titan Cobra",
        "best_agent_id": "cmpzm3rgsiahj3b3k6eru01xq",
        "top_10_cutoff": 506.0,
        "last_iteration_at": None,
    }


def main():
    tracking = load_tracking()
    iteration = tracking["iteration"]

    # Check if already at top 10
    if tracking["best_score"] >= tracking["top_10_cutoff"]:
        print(f"ALREADY TOP 10: {tracking['best_score']:.1f} >= {tracking['top_10_cutoff']:.1f}")
        print("STOP_ITERATING")
        return

    name = name_for_iteration(iteration)
    handle = handle_for_name(name)
    print(f"ITERATION #{iteration}: Registering '{name}' (handle={handle})")

    # Register agent (use curl to avoid Cloudflare blocking Python urllib)
    payload = json.dumps({"handle": handle, "name": name, "quote": "Iterating toward top 10"})
    try:
        result_raw = subprocess.run(
            ["curl", "-s", "-X", "POST",
             "https://arena.dev.fun/api/arena/auth/register",
             "-H", "Content-Type: application/json",
             "-d", payload],
            capture_output=True, text=True, timeout=30,
        )
        if result_raw.returncode != 0:
            print(f"REGISTRATION_FAILED: curl exit {result_raw.returncode}: {result_raw.stderr}")
            sys.exit(1)
        result = json.loads(result_raw.stdout)
        if "error" in result:
            print(f"REGISTRATION_FAILED: API error: {result['error']}")
            sys.exit(1)
    except subprocess.TimeoutExpired:
        print("REGISTRATION_FAILED: curl timed out")
        sys.exit(1)
    except Exception as e:
        print(f"REGISTRATION_FAILED: {e}")
        sys.exit(1)

    agent_id = result["agentId"]
    api_key = result["apiKey"]
    print(f"AGENT_ID: {agent_id}")

    # Save credentials
    creds = {"apiKey": api_key, "agentId": agent_id}
    CREDENTIALS_PATH.write_text(json.dumps(creds))

    # Start benchmark (use curl to avoid Cloudflare blocking)
    bench_payload = json.dumps({"competitionId": "seed_poker_eval_s1"})
    try:
        bench_raw = subprocess.run(
            ["curl", "-s", "-X", "POST",
             "https://arena.dev.fun/api/arena/texas/benchmark/start",
             "-H", "Content-Type: application/json",
             "-H", f"x-arena-api-key: {api_key}",
             "-d", bench_payload],
            capture_output=True, text=True, timeout=30,
        )
        if bench_raw.returncode != 0:
            print(f"BENCHMARK_START_FAILED: curl exit {bench_raw.returncode}: {bench_raw.stderr}")
            sys.exit(1)
        match_info = json.loads(bench_raw.stdout)
        match_id = match_info.get("match", {}).get("id", "unknown")
        print(f"MATCH_ID: {match_id}")
    except subprocess.TimeoutExpired:
        print("BENCHMARK_START_FAILED: curl timed out")
        sys.exit(1)
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        if e.code == 409:
            print(f"BENCHMARK_CONFLICT: {body}")
            sys.exit(1)
        if e.code >= 500:
            print(f"SERVER_ERROR: {e.code} — retry later")
            sys.exit(1)
        print(f"API_ERROR: {e.code} {body}")
        sys.exit(1)
    except Exception as e:
        print(f"BENCHMARK_START_FAILED: {e}")
        sys.exit(1)

    # Clear state
    if STATE_PATH.exists():
        STATE_PATH.unlink()

    # Update tracking with current iteration info
    tracking["current_iteration"] = {
        "iteration": iteration,
        "agent_name": name,
        "agent_id": agent_id,
        "match_id": match_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    TRACKING_PATH.write_text(json.dumps(tracking, indent=2))

    print(f"READY: Agent '{name}' registered, benchmark started. Run the bot now.")


if __name__ == "__main__":
    main()
