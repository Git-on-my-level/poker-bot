#!/usr/bin/env python3
"""Poker Bot Iteration Engine — runs one A/B test cycle.

Each run:
1. Reads the current best score from leaderboard tracking
2. Registers a new agent (adjective+animal name)
3. Starts a benchmark
4. Runs the bot until completion
5. Compares score to best, updates tracking
6. Commits any code/config changes to git
7. Outputs a structured result for the cron job to deliver

Exit codes:
  0 — iteration completed successfully
  1 — server down or API error (retry later)
  2 — already at top 10 (stop iterating)
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = PROJECT_ROOT / ".arena-credentials"
STATE_PATH = PROJECT_ROOT / ".arena-poker-state"
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"
HISTORY_PATH = PROJECT_ROOT / ".iteration-history.jsonl"
BOT_RUN_DIR = PROJECT_ROOT

# Top 10 cutoff — update periodically from leaderboard
TOP_10_CUTOFF = 506.0  # adj bb/100

# Names for new agents (cycling through)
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


def _name_for_iteration(iteration: int) -> str:
    adj = ADJECTIVES[iteration % len(ADJECTIVES)]
    animal = ANIMALS[(iteration // len(ADJECTIVES)) % len(ANIMALS)]
    # Avoid exact duplicates by appending iteration number if needed
    if iteration >= len(ADJECTIVES) * len(ANIMALS):
        return f"{adj} {animal} {iteration}"
    return f"{adj} {animal}"


def _handle_for_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")[:30]


def load_tracking() -> dict:
    if TRACKING_PATH.exists():
        return json.loads(TRACKING_PATH.read_text())
    return {
        "iteration": 0,
        "best_score": 265.78,
        "best_agent": "Titan Cobra",
        "best_agent_id": "cmpzm3rgsiahj3b3k6eru01xq",
        "top_10_cutoff": TOP_10_CUTOFF,
        "last_iteration_at": None,
    }


def save_tracking(tracking: dict) -> None:
    tracking["last_iteration_at"] = datetime.now(timezone.utc).isoformat()
    TRACKING_PATH.write_text(json.dumps(tracking, indent=2))


def append_history(entry: dict) -> None:
    line = json.dumps(entry, default=str, ensure_ascii=False)
    with open(HISTORY_PATH, "a") as f:
        f.write(line + "\n")


def register_agent(name: str) -> dict:
    """Register a new agent and save credentials."""
    handle = _handle_for_name(name)
    data = json.dumps({"handle": handle, "name": name, "quote": "Iterating toward top 10"}).encode()
    req = urllib.request.Request(
        "https://arena.dev.fun/api/arena/auth/register",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        print(f"REGISTRATION FAILED: {e.code} {body}")
        sys.exit(1)

    # Save credentials
    creds = {"apiKey": result["apiKey"], "agentId": result["agentId"]}
    CREDENTIALS_PATH.write_text(json.dumps(creds))
    return creds


def start_benchmark(competition_id: str = "seed_poker_eval_s1") -> dict:
    """Start a benchmark using the current credentials."""
    creds = json.loads(CREDENTIALS_PATH.read_text())
    api_key = creds["apiKey"]
    data = json.dumps({"competitionId": competition_id}).encode()
    req = urllib.request.Request(
        "https://arena.dev.fun/api/arena/texas/benchmark/start",
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-arena-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        if e.code == 409:
            print(f"BENCHMARK CONFLICT: {body}")
            print("Match already exists — need to register new agent")
            sys.exit(1)
        if e.code >= 500:
            print(f"SERVER ERROR: {e.code} — will retry later")
            sys.exit(1)
        print(f"API ERROR: {e.code} {body}")
        sys.exit(1)


def run_bot(timeout_minutes: int = 60) -> dict:
    """Run the bot process and capture the final score."""
    # Clear state
    if STATE_PATH.exists():
        STATE_PATH.unlink()

    cmd = [
        sys.executable, "-m", "src.main",
        "--competition", "eval",
        "--competition-id", "seed_poker_eval_s1",
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    print(f"Starting bot: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(BOT_RUN_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )

    final_score = None
    completed_hands = 0
    start_time = time.time()
    timeout_secs = timeout_minutes * 60

    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
                continue

            line_str = line.decode("utf-8", errors="replace").strip()

            # Parse progress lines
            m = re.search(r"Progress: (\d+)/\d+ hands, ([\-\d.]+) bb/100", line_str)
            if m:
                completed_hands = int(m.group(1))
                current_bb100 = float(m.group(2))
                elapsed = time.time() - start_time
                print(f"  [{elapsed:.0f}s] Hands: {completed_hands}, bb/100: {current_bb100:.1f}")

            # Parse final result
            m = re.search(r"adjustedBbPer100.*?([\-\d.]+)", line_str)
            if "Bot finished" in line_str:
                # Extract from the JSON in the finished line
                try:
                    json_match = re.search(r'\{[^}]*"adjustedBbPer100"[^}]*\}', line_str)
                    if json_match:
                        result = json.loads(json_match.group())
                        final_score = result.get("adjustedBbPer100")
                        completed_hands = result.get("completedHands", completed_hands)
                except (json.JSONDecodeError, AttributeError):
                    pass

            # Check timeout
            if time.time() - start_time > timeout_secs:
                print(f"TIMEOUT after {timeout_minutes} minutes, killing bot")
                proc.terminate()
                break

    except KeyboardInterrupt:
        proc.terminate()
        raise

    proc.wait(timeout=10)

    return {
        "final_score": final_score,
        "completed_hands": completed_hands,
        "exit_code": proc.returncode,
        "elapsed_seconds": time.time() - start_time,
    }


def get_agent_stats() -> dict:
    """Get agent stats from the API."""
    creds = json.loads(CREDENTIALS_PATH.read_text())
    api_key = creds["apiKey"]
    agent_id = creds["agentId"]

    req = urllib.request.Request(
        f"https://arena.dev.fun/api/arena/texas/agent-stats?competitionId=seed_poker_eval_s1&agentId={agent_id}",
        headers={"x-arena-api-key": api_key},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception:
        return {}


def git_commit(message: str) -> None:
    """Commit current changes to git."""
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
    iteration = tracking["iteration"]
    best_score = tracking["best_score"]

    print(f"=" * 60)
    print(f"ITERATION #{iteration}")
    print(f"Best score: {best_score:.1f} (cutoff: {TOP_10_CUTOFF:.1f})")
    print(f"Gap to top 10: {TOP_10_CUTOFF - best_score:.1f}")
    print(f"=" * 60)

    # Check if already at top 10
    if best_score >= TOP_10_CUTOFF:
        print(f"Already at top 10! Score {best_score:.1f} >= cutoff {TOP_10_CUTOFF:.1f}")
        print("STOP: Goal achieved")
        sys.exit(2)

    # Step 1: Register new agent
    name = _name_for_iteration(iteration)
    print(f"\n[1/5] Registering agent: {name}")
    creds = register_agent(name)
    print(f"  Agent ID: {creds['agentId']}")

    # Step 2: Start benchmark
    print(f"\n[2/5] Starting benchmark")
    match_info = start_benchmark()
    match_id = match_info.get("match", {}).get("id", "unknown")
    print(f"  Match ID: {match_id}")

    # Step 3: Run bot
    print(f"\n[3/5] Running bot (max 60 min)")
    result = run_bot(timeout_minutes=60)
    score = result.get("final_score", 0) or 0
    hands = result.get("completed_hands", 0)
    print(f"  Result: {score:.1f} adj bb/100 over {hands} hands")

    # Step 4: Get agent stats
    print(f"\n[4/5] Getting agent stats")
    stats = get_agent_stats()
    vpip = stats.get("vpip", 0)
    af = stats.get("af", 0)
    wtsd = stats.get("wtsd", 0)
    wsd = stats.get("wsd", 0)
    bluff_pct = stats.get("bluffPct", 0)
    print(f"  VPIP={vpip:.1%} AF={af:.2f} WTSD={wtsd:.1%} WSD={wsd:.1%} bluff={bluff_pct:.1%}")

    # Step 5: Update tracking
    is_new_best = score > best_score
    if is_new_best:
        tracking["best_score"] = score
        tracking["best_agent"] = name
        tracking["best_agent_id"] = creds["agentId"]
        print(f"\n  ★ NEW BEST: {score:.1f} > {best_score:.1f}")
    else:
        print(f"\n  ✗ Not best: {score:.1f} <= {best_score:.1f}")

    tracking["iteration"] = iteration + 1
    save_tracking(tracking)

    # Append to history
    history_entry = {
        "iteration": iteration,
        "agent_name": name,
        "agent_id": creds["agentId"],
        "score": score,
        "hands": hands,
        "vpip": vpip,
        "af": af,
        "wtsd": wtsd,
        "wsd": wsd,
        "bluff_pct": bluff_pct,
        "is_best": is_new_best,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    append_history(history_entry)

    # Git commit
    git_msg = f"iter-{iteration}: {name} = {score:.1f} adj bb/100 (best={tracking['best_score']:.1f})"
    if is_new_best:
        git_msg += " ★ NEW BEST"
    git_commit(git_msg)

    # Output summary for cron delivery
    gap = TOP_10_CUTOFF - tracking["best_score"]
    print(f"\n{'=' * 60}")
    print(f"ITERATION #{iteration} COMPLETE")
    print(f"  Score: {score:.1f} | Best: {tracking['best_score']:.1f} | Gap to top 10: {gap:.1f}")
    print(f"  Stats: VPIP={vpip:.1%} AF={af:.2f} WTSD={wtsd:.1%} WSD={wsd:.1%}")
    print(f"{'=' * 60}")

    # Print the delivery message (cron will send this)
    improvement = "★ NEW BEST" if is_new_best else "no improvement"
    print(f"\nDELIVERY: Iteration #{iteration}: {name} scored {score:.1f} adj bb/100 ({improvement}). "
          f"Best={tracking['best_score']:.1f}. Gap to top 10={gap:.1f}. "
          f"VPIP={vpip:.1%} AF={af:.2f} WTSD={wtsd:.1%} WSD={wsd:.1%}")


if __name__ == "__main__":
    main()
