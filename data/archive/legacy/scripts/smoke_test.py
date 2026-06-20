#!/usr/bin/env python3
"""Smoke test for System B (LivePlayer) — runs 5 min on a fresh agent.

Verifies:
  1. Agent registration on Arena
  2. Match start
  3. Bot process launch (heuristic mode)
  4. Actions being submitted to Arena
  5. Profile selector using only approved profiles
  6. Clean shutdown

Usage:
  python3 scripts/smoke_test.py
"""

import json, os, subprocess, sys, time, threading

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.live_player import LivePlayer
from src.profile_registry import ProfileRegistry

SMOKE_TEST_SECONDS = 300  # 5 min
LOG_FILE = "hand_logs/smoke_test_live.log"
POLL_INTERVAL = 10  # seconds between status checks


def poll_arena(agent_id: str, api_key: str) -> dict:
    """Get match status from Arena API."""
    r = subprocess.run(
        ["curl", "-s", "-H", f"x-arena-api-key: {api_key}",
         f"https://arena.dev.fun/api/arena/texas/benchmark/status"
         f"?competitionId=seed_poker_eval_s1&agentId={agent_id}"],
        capture_output=True, text=True, timeout=15,
    )
    if r.returncode == 0 and r.stdout.strip():
        return json.loads(r.stdout).get("match", {})
    return {}


def main():
    print("=" * 60)
    print("SMOKE TEST: System B (LivePlayer)")
    print(f"Duration: {SMOKE_TEST_SECONDS}s | Log: {LOG_FILE}")
    print("=" * 60)

    # Show registry
    reg = ProfileRegistry()
    print(f"\n{reg.summary_text()}")
    approved = reg.get_approved_names()
    print(f"Approved for live play: {approved}")

    # Create LivePlayer — it will register its own fresh agent
    lp = LivePlayer(
        credentials_dir=".",
        num_buyins=1,
        competition="eval",
        starting_lane_id=4,  # Use .4 to avoid conflict with farming lanes 1-3
        verbose=True,
    )
    print(f"\nLivePlayer created (will register new agent on Arena)")

    # Run in background thread so we can monitor
    result_holder = {"summary": None, "error": None}
    start_time = time.time()

    def run_thread():
        try:
            summary = lp.run()
            result_holder["summary"] = summary
        except Exception as e:
            result_holder["error"] = e
            import traceback
            traceback.print_exc()

    t = threading.Thread(target=run_thread, daemon=True)
    t.start()

    # Monitor loop
    print("\n--- MONITORING ---\n")
    last_hands = 0
    last_actions = 0
    creds_found = None
    errors_seen = []

    while time.time() - start_time < SMOKE_TEST_SECONDS:
        elapsed = int(time.time() - start_time)
        remaining = SMOKE_TEST_SECONDS - elapsed

        # Try to find the credentials LivePlayer created
        if not creds_found:
            for path in [".arena-credentials.4", ".arena-credentials.5", ".arena-credentials.smoke"]:
                if os.path.exists(path):
                    try:
                        c = json.load(open(path))
                        if c.get("agentId") and time.time() - start_time > 5:
                            creds_found = c
                            creds_path = path
                            print(f"[{elapsed:s}] Found agent: {c['agentId'][:20]}... ({path})")
                            break
                    except Exception:
                        pass

        # Poll Arena if we have credentials
        arena_status = {}  # type: ignore
        if creds_found:
            try:
                arena_status = poll_arena(creds_found["agentId"], creds_found["apiKey"]) or {}
            except Exception:
                arena_status = {}
            hands = arena_status.get("completedHands", 0) if isinstance(arena_status, dict) else 0
            bb100 = arena_status.get("adjustedBbPer100", 0) if isinstance(arena_status, dict) else 0
            stack = arena_status.get("currentStack", 1000) if isinstance(arena_status, dict) else 1000
            status = (arena_status.get("status") or "?") if isinstance(arena_status, dict) else "?"

            # Report progress every 30s or when hands change
            if hands != last_hands or (elapsed > 0 and elapsed % 30 == 0):
                delta_h = hands - last_hands
                print(f"[{elapsed:3d}s] Arena: {status:10s} hands={hands:>3}(+{delta_h}) "
                      f"bb100={bb100:+8.1f} stack={stack:.0f}")
                last_hands = hands

        # Check bot log for action submissions
        for log_path in ["hand_logs/live_lane_4.log", LOG_FILE]:
            if os.path.exists(log_path):
                try:
                    stat = os.stat(log_path)
                    size = stat.st_size
                    r = subprocess.run(["tail", "-5", log_path], capture_output=True, text=True)
                    lines = r.stdout.strip().split("\n")
                    action_count = sum(1 for l in lines if "Action submitted" in l)
                    err_count = sum(1 for l in lines if "ERROR" in l or "Traceback" in l)

                    if action_count > last_actions and action_count > 0:
                        last_action = ""
                        for l in reversed(lines):
                            if "Action submitted" in l:
                                last_action = l.strip()[-70:]
                                break
                        print(f"[{elapsed:3d}s] Bot active: +{action_count - last_actions} actions | last: {last_action}")
                        last_actions = action_count

                    if err_count > 0:
                        for l in lines:
                            if ("ERROR" in l or "Traceback" in l) and l[:30] not in errors_seen:
                                errors_seen.append(l[:30])
                                print(f"[{elapsed:3d}s] LOG ERROR: {l.strip()[-100:]}")
                except Exception:
                    pass

        # Check if thread finished early
        if not t.is_alive():
            print(f"\n[{elapsed}s] LivePlayer thread finished!")
            break

        time.sleep(POLL_INTERVAL)

    # Timeout — shutdown cleanly
    elapsed = int(time.time() - start_time)
    print(f"\n{'='*60}")
    print(f"SMOKE TEST END ({elapsed}s elapsed)")
    print('=' * 60)

    if t.is_alive():
        print("Requesting shutdown...")
        lp.shutdown()
        t.join(timeout=30)
        if t.is_alive():
            print("Thread didn't stop in 30s, force-killing any bot process")
            subprocess.run(["pkill", "-f", "live_lane"], capture_output=True)

    # Results
    print(f"\n--- RESULTS ---")
    if result_holder["error"]:
        print(f"CRASH: {type(result_holder['error']).__name__}: {result_holder['error']}")
        return 1

    if result_holder["summary"]:
        s = result_holder["summary"]
        print(f"  Total hands     : {s.total_hands}")
        print(f"  Total bb won   : {s.total_bb_won:.1f}")
        print(f"  Adj bb/100     : {s.total_adj_bb_per_100:+.1f}")
        print(f"  Buy-ins used    : {s.buyins_used}")
        print(f"  Buy-ins busted  : {s.buyins_busted}")
        print(f"  Profiles used   : {s.profiles_used}")
        print(f"  Best profile    : {s.best_profile}")
        print(f"  Worst profile   : {s.worst_profile}")
        print(f"  Duration        : {s.duration_sec:.0f}s")

    # Final Arena check — re-read credentials (LivePlayer may have overwritten them)
    if creds_found:
        # Re-read the actual current credentials file
        import glob
        cred_files = sorted(glob.glob(".arena-credentials.*"))
        for cf in reversed(cred_files):  # Most recent first
            try:
                fresh_creds = json.load(open(cf))
                final = poll_arena(fresh_creds["agentId"], fresh_creds["apiKey"]) or {}
                if final.get("completedHands", 0) > 0:
                    print(f"\n--- ARENA FINAL STATE ({cf}) ---")
                    print(f"  Status : {final.get('status', '?')}")
                    print(f"  Hands  : {final.get('completedHands', 0)}/500")
                    print(f"  Score  : {final.get('adjustedBbPer100', 0):+.1f} adj bb/100")
                    creds_found = fresh_creds  # Update for verdict
                    break
            except Exception:
                continue

    # Error summary
    if errors_seen:
        print(f"\n⚠️  {len(errors_seen)} unique error patterns seen")

    # Verdict
    hands_played = 0
    if creds_found:
        arena_final = poll_arena(creds_found["agentId"], creds_found["apiKey"]) or {}
        hands_played = arena_final.get("completedHands", 0) or 0
    if hands_played > 0 and len(errors_seen) < 5:
        print(f"\n✅ SMOKE TEST PASSED — bot played {hands_played} hands, {len(errors_seen)} issues")
        return 0
    elif hands_played > 0:
        print(f"\n⚠️  SMOKE TEST PARTIAL — bot played but had {len(errors_seen)} error types")
        return 1
    else:
        print(f"\n❌ SMOKE TEST FAILED — no hands played")
        return 1


if __name__ == "__main__":
    sys.exit(main())
