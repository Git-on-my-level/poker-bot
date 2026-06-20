#!/usr/bin/env python3
"""
Parallel Benchmark Runner — Register + Launch N bots simultaneously
=====================================================================
Registers multiple agents (one per strategy profile), starts benchmarks
for all of them, and launches bot processes in parallel.

Each parallel lane has:
  - Own .arena-credentials file (.arena-credentials.{lane_id})
  - Own state file (.arena-poker-state.{lane_id})
  - Own decision log (hand_logs/llm_decisions_{lane_name}.jsonl)
  - Own profile from strategy_profiles/

Usage:
  # Run 3 profiles in parallel:
  python3 scripts/iter_parallel.py --lanes 3 --mode llm
  
  # Specific profiles:
  python3 scripts/iter_parallel.py \
    --profiles station_buster gto_baseline lag_exploiter \
    --mode llm

Output:
  - JSON with lane IDs, agent names, PIDs
  - Each lane runs independently; monitor with process(poll)
"""
import argparse
import json
import os
import random
import string
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_TEMPLATE = PROJECT_ROOT / ".arena-credentials"
TRACKING_PATH = PROJECT_ROOT / ".iteration-tracking.json"
PARALLEL_STATE_PATH = PROJECT_ROOT / ".parallel-runs.json"

ADJECTIVES = [
    "Iron", "Steel", "Obsidian", "Granite", "Titanium",
    "Cobalt", "Platinum", "Chrome", "Nickel", "Mercury",
    "Sapphire", "Onyx", "Crimson", "Amber", "Emerald",
    "Void", "Quantum", "Neon", "Frost", "Storm",
]
ANIMALS = [
    "Viper", "Cobra", "Mamba", "Panther", "Wolf",
    "Falcon", "Eagle", "Hawk", "Raven", "Shark",
    "Tiger", "Lion", "Bear", "Python", "Hyena",
    "Phoenix", "Dragon", "Griffin", "Basilisk", "Kraken",
]

ALL_PROFILES = [
    "station_buster", "gto_baseline", "lag_exploiter",
    "jam_or_fold", "small_ball", "counter_punch",
]


def load_hermes_env():
    """Load ZAI_API_KEY and other vars from ~/.hermes/.env into os.environ."""
    hermes_env = Path.home() / ".hermes" / ".env"
    if not hermes_env.exists():
        return
    try:
        for line in hermes_env.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            # Only set if not already in environment
            if key and not os.environ.get(key):
                os.environ[key] = val
    except Exception:
        pass  # Non-critical: bot will fall back to heuristic mode


# Load Hermes env (ZAI_API_KEY etc.) at import time
load_hermes_env()


def random_suffix(k: int = 4) -> str:
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=k))


def generate_agent_name(profile: str, lane_id: int) -> str:
    """Generate a unique agent name encoding profile info."""
    adj = ADJECTIVES[lane_id % len(ADJECTIVES)]
    animal = ANIMALS[(lane_id * 3 + hash(profile)) % len(ANIMALS)]
    ts = datetime.now().strftime("%H%M")
    return f"{adj} {animal} [{profile.replace('_', '-')}] {ts}"


def handle_for_name(name: str) -> str:
    sanitized = name.lower().replace(" ", "_").replace("-", "_").replace("[", "").replace("]", "")
    return sanitized[:26] + f"_{random_suffix()}"


def load_tracking() -> dict:
    if TRACKING_PATH.exists():
        return json.loads(TRACKING_PATH.read_text())
    return {
        "iteration": 0,
        "best_score": 265.78,
        "best_agent": "Titan Cobra",
        "top_10_cutoff": 506.0,
    }


def register_agent(name: str) -> Dict[str, str]:
    """Register a single agent via Arena API. Returns {agentId, apiKey}."""
    handle = handle_for_name(name)
    payload = json.dumps({"handle": handle, "name": name, "quote": "Parallel LLM agent"})
    
    print(f"  📝 Registering: {name} (handle={handle})")
    
    result = subprocess.run(
        ["curl", "-s", "-X", "POST",
         "https://arena.dev.fun/api/arena/auth/register",
         "-H", "Content-Type: application/json",
         "-d", payload],
        capture_output=True, text=True, timeout=60,
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Registration curl failed: {result.stderr}")
    
    data = json.loads(result.stdout)
    if "error" in data:
        raise RuntimeError(f"Registration API error: {data['error']}")
    
    print(f"  ✅ Registered: {data['agentId']}")
    return {"agentId": data["agentId"], "apiKey": data["apiKey"]}


def start_benchmark(api_key: str, competition_id: str = "seed_poker_eval_s1") -> str:
    """Start benchmark for an agent. Returns match ID."""
    payload = json.dumps({"competitionId": competition_id})
    
    result = subprocess.run(
        ["curl", "-s", "-X", "POST",
         "https://arena.dev.fun/api/arena/texas/benchmark/start",
         "-H", "Content-Type: application/json",
         "-H", f"x-arena-api-key: {api_key}",
         "-d", payload],
        capture_output=True, text=True, timeout=90,
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Benchmark start curl failed: {result.stderr}")
    
    data = json.loads(result.stdout)
    match_id = data.get("match", {}).get("id", "unknown")
    print(f"  🎮 Match started: {match_id}")
    return match_id


def launch_bot_lane(
    lane_id: int,
    profile_name: str,
    credentials_path: Path,
    state_path: Path,
    decision_log_path: Path,
    mode: str = "llm",
) -> subprocess.Popen:
    """
    Launch a single bot process as a background lane.
    
    Returns the Popen object so we can monitor it.
    """
    cmd = [
        sys.executable, "-m", "src.main",
        "--competition", "eval",
        "--mode", mode,
        "--strategy-profile", f"strategy_profiles/{profile_name}.yaml",
        "--credentials", str(credentials_path),
        "--state-file", str(state_path),
        "--verbose",
    ]
    
    # Ensure decision log dir exists
    decision_log_path.parent.mkdir(exist_ok=True)
    
    # Set env var so llm_bot_runner knows which log to write to
    env = os.environ.copy()
    env["LANE_DECISION_LOG"] = str(decision_log_path)
    env["LANE_ID"] = str(lane_id)
    env["LANE_PROFILE"] = profile_name
    
    # Ensure LLM_API_KEY is set (from ZAI_API_KEY, GLM_API_KEY, or direct env)
    if not env.get("LLM_API_KEY"):
        env["LLM_API_KEY"] = env.get("ZAI_API_KEY", "") or env.get("GLM_API_KEY", "")
    
    # Redirect output to per-lane log files to prevent pipe deadlock
    log_path = decision_log_path.parent / f"bot_lane_{lane_id}.log"
    
    print(f"  🚀 Lane {lane_id}: Launching {' '.join(cmd[-6:])}")
    print(f"  📝 Lane {lane_id}: Log → {log_path}")
    
    with open(log_path, 'w') as logfile:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=logfile,
            stderr=subprocess.STDOUT,
            env=env,
        )
    
    # Store log path for later reading
    proc._log_path = str(log_path)
    
    print(f"  ✅ Lane {lane_id}: PID={proc.pid}")
    return proc


class ParallelRunManager:
    """Manages N parallel benchmark lanes."""
    
    def __init__(self, lanes: List[Dict]):
        self.lanes = lanes  # list of lane configs
        self.processes: Dict[int, subprocess.Popen] = {}
        self.state_path = PARALLEL_STATE_PATH
    
    def save_state(self):
        """Save parallel run state to disk."""
        state = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "num_lanes": len(self.lanes),
            "lanes": [],
        }
        for lane in self.lanes:
            lane_state = dict(lane)
            lane_state["pid"] = self.processes.get(lane["id"]).pid if lane["id"] in self.processes else None
            lane_state["status"] = "running" if lane["id"] in self.processes else "pending"
            state["lanes"].append(lane_state)
        
        self.state_path.write_text(json.dumps(state, indent=2))
    
    def poll_all(self) -> Dict[int, str]:
        """Poll all processes. Returns {lane_id: status}."""
        statuses = {}
        for lane_id, proc in list(self.processes.items()):
            retcode = proc.poll()
            if retcode is None:
                statuses[lane_id] = "running"
            elif retcode == 0:
                statuses[lane_id] = "completed"
            else:
                statuses[lane_id] = f"failed({retcode})"
        return statuses
    
    def wait_all(self, timeout_per_lane: int = 14400) -> Dict[int, Tuple[int, str]]:  # 4h for 500-hand benchmarks
        """
        Wait for all lanes to complete.
        
        Returns {lane_id: (exit_code, last_output_line)}
        """
        results = {}
        remaining = dict(self.processes)
        
        start_time = time.time()
        
        while remaining and (time.time() - start_time) < timeout_per_lane:
            for lane_id, proc in list(remaining.items()):
                retcode = proc.poll()
                
                if retcode is not None:
                    # Process finished — read from log file
                    output = ""
                    try:
                        log_path = getattr(proc, '_log_path', None)
                        if log_path and os.path.exists(log_path):
                            with open(log_path, 'r') as f:
                                output = f.read()
                            # Last meaningful line
                            for line in reversed(output.strip().split("\n")):
                                line = line.strip()
                                if line and not line.startswith("[") and "INFO" not in line[:20]:
                                    output = line
                                    break
                    except Exception:
                        pass
                    
                    results[lane_id] = (retcode, output[-200:] if output else "")
                    del remaining[lane_id]
                    print(f"\n  🔚 Lane {lane_id}: EXIT {retcode}")
            
            if remaining:
                time.sleep(10)
        
        # Timeout — kill stragglers
        for lane_id, proc in remaining.items():
            print(f"  ⏰ Lane {lane_id}: TIMEOUT, killing...")
            proc.kill()
            results[lane_id] = (-9, "timeout_killed")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Parallel Benchmark Runner")
    parser.add_argument("--lanes", type=int, default=3,
                       help="Number of parallel lanes (default: 3)")
    parser.add_argument("--profiles", nargs="+",
                       help="Specific profiles to run (default: auto-pick top N by bandit)")
    parser.add_argument("--mode", choices=["heuristic", "llm"], default="heuristic",
                       help="Decision engine mode (default: heuristic — fast deterministic play)")
    parser.add_argument("--competition-id", default="seed_poker_eval_s1",
                       help="Competition ID")
    parser.add_argument("--dry-run", action="store_true",
                       help="Plan but don't actually launch")
    parser.add_argument("--monitor", action="store_true", default=True,
                       help="Enable resource monitoring (default: on)")
    parser.add_argument("--no-monitor", dest="monitor", action="store_false",
                       help="Disable resource monitoring")
    parser.add_argument("--monitor-interval", type=float, default=5.0,
                       help="Resource monitor sample interval in seconds (default: 5)")
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"PARALLEL BENCHMARK RUNNER — {args.lanes} LANES ({args.mode} mode)")
    print("=" * 60)
    
    tracking = load_tracking()
    
    # ── Step 1: Pick profiles ──────────────────────────────
    if args.profiles:
        profiles = args.profiles[:args.lanes]
    else:
        # Use Thompson Sampling to pick best profiles
        try:
            from src.profile_selector import get_selector
            selector = get_selector()
            summary = selector.get_state_summary()
            
            # Sort by weight descending, take top N
            prof_data = summary.get("profiles", {})
            sorted_profiles = sorted(
                prof_data.items(), 
                key=lambda x: x[1].get("weight", 0), 
                reverse=True
            )
            profiles = [p[0] for p in sorted_profiles[:args.lanes]]
            
            print("\n🧠 Bandit-selected profiles:")
            for pname, pdata in sorted_profiles[:args.lanes]:
                print(f"   {pname}: weight={pdata['weight']*100:.1f}% "
                      f"(mean={pdata['mean']:.3f})")
        except Exception as e:
            print(f"⚠️ Bandit unavailable ({e}), using default profiles")
            profiles = ALL_PROFILES[:args.lanes]
    
    # Pad if fewer profiles than lanes
    while len(profiles) < args.lanes:
        remaining = [p for p in ALL_PROFILES if p not in profiles]
        if remaining:
            profiles.append(random.choice(remaining))
        else:
            break
    
    print(f"\n📋 Running {len(profiles)} profiles: {', '.join(profiles)}")
    
    # ── Step 2: Register agents (parallel-safe) ─────────────
    print(f"\n{'─'*40}")
    print("STEP 1: Registering agents...")
    print(f"{'─'*40}")
    
    lanes = []
    for i, profile_name in enumerate(profiles):
        lane_id = i + 1
        agent_name = generate_agent_name(profile_name, lane_id)
        
        if args.dry_run:
            print(f"  [DRY RUN] Would register: {agent_name}")
            lanes.append({
                "id": lane_id,
                "profile": profile_name,
                "agent_name": agent_name,
                "agent_id": f"dry-run-{lane_id}",
                "match_id": f"dry-match-{lane_id}",
            })
            continue
        
        # Register
        creds = register_agent(agent_name)
        
        # Save per-lane credentials
        creds_path = PROJECT_ROOT / f".arena-credentials.{lane_id}"
        creds_path.write_text(json.dumps(creds))
        
        # Start benchmark
        match_id = start_benchmark(creds["apiKey"], args.competition_id)
        
        # Set up per-lane paths
        state_path = PROJECT_ROOT / f".arena-poker-state.{lane_id}"
        decision_log = PROJECT_ROOT / "hand_logs" / f"llm_decisions_{profile_name}_{lane_id}.jsonl"
        
        lanes.append({
            "id": lane_id,
            "profile": profile_name,
            "agent_name": agent_name,
            "agent_id": creds["agentId"],
            "match_id": match_id,
            "credentials_path": str(creds_path),
            "state_path": str(state_path),
            "decision_log": str(decision_log),
            "mode": args.mode,
        })
    
    if args.dry_run:
        print(f"\n✅ DRY RUN COMPLETE — would launch {len(lanes)} lanes")
        for lane in lanes:
            print(f"   Lane {lane['id']}: {lane['profile']} → {lane['agent_name']}")
        return 0
    
    # ── Step 3: Launch bot processes ───────────────────────
    print(f"\n{'─'*40}")
    print("STEP 2: Launching bot processes...")
    print(f"{'─'*40}")
    
    manager = ParallelRunManager(lanes)
    
    for lane in lanes:
        proc = launch_bot_lane(
            lane_id=lane["id"],
            profile_name=lane["profile"],
            credentials_path=Path(lane["credentials_path"]),
            state_path=Path(lane["state_path"]),
            decision_log_path=Path(lane["decision_log"]),
            mode=lane.get("mode", args.mode),
        )
        manager.processes[lane["id"]] = proc
    
    manager.save_state()
    
    # ── Step 4: Monitor ─────────────────────────────────────
    print(f"\n{'─'*40}")
    print("STEP 3: All lanes launched. Monitoring...")
    print(f"{'─'*40}")
    print(f"\n  {len(manager.processes)} processes running. Waiting for completion...")
    print(f"  (Timeout: 60min per lane)\n")
    
    # ── Resource Monitoring (background thread) ────────────
    resource_report = None
    monitor_thread = None
    
    if args.monitor:
        try:
            from scripts.iter_resource_monitor import ResourceMonitor
            
            # Build lane PID map for the monitor
            lane_pids = {}
            for lane in lanes:
                proc = manager.processes.get(lane["id"])
                if proc:
                    lane_pids[lane["id"]] = {
                        "pid": proc.pid,
                        "profile": lane["profile"],
                        "agent_name": lane["agent_name"],
                    }
            
            res_monitor = ResourceMonitor(
                lane_pids=lane_pids,
                interval=args.monitor_interval,
            )
            
            # Run monitor in background thread
            import threading
            monitor_thread = threading.Thread(
                target=res_monitor.run,
                kwargs={"timeout": 7200},  # 2h max
                daemon=True,
            )
            monitor_thread.start()
            print(f"  📊 Resource monitor started (interval={args.monitor_interval}s)")
        except Exception as e:
            print(f"  ⚠️ Resource monitor failed to start: {e}")
    
    results = manager.wait_all(timeout_per_lane=14400)  # 4h for 500-hand benchmarks
    
    # ── Collect resource report if monitoring was active ────
    if args.monitor and (PROJECT_ROOT / ".resource-report.json").exists():
        try:
            with open(PROJECT_ROOT / ".resource-report.json") as f:
                resource_report = json.load(f)
        except Exception:
            pass
    
    # ── Step 5: Report results ──────────────────────────────
    print(f"\n{'='*60}")
    print("PARALLEL RUN RESULTS")
    print(f"{'='*60}")
    
    completed_results = []
    for lane in lanes:
        lid = lane["id"]
        exit_code, output = results.get(lid, (-1, "no result"))
        status = "✅ COMPLETED" if exit_code == 0 else f"❌ FAILED ({exit_code})"
        
        print(f"\n  Lane {lid} ({lane['profile']}): {status}")
        print(f"    Agent: {lane['agent_name']}")
        print(f"    Match: {lane['match_id']}")
        if output:
            print(f"    Output: {output[:150]}")
        
        completed_results.append({
            "lane_id": lid,
            "profile": lane["profile"],
            "agent_name": lane["agent_name"],
            "exit_code": exit_code,
            "status": "ok" if exit_code == 0 else "failed",
            "output_snippet": output[:200] if output else "",
        })
    
    # Save results (merge with resource report)
    output_data = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "results": completed_results,
    }
    if resource_report:
        output_data["resource_report"] = {
            "duration_sec": resource_report.get("duration_sec"),
            "system_summary": resource_report.get("system_summary", {}),
            "lanes": {k: {"avg_cpu_pct": v.get("avg_cpu_pct"), "peak_rss_mb": v.get("peak_rss_mb"),
                         "total_io_read_mb": v.get("total_io_read_mb"), "final_status": v.get("final_status")}
                     for k, v in resource_report.get("lanes", {}).items()},
        }
    
    results_path = PROJECT_ROOT / ".parallel-results.json"
    results_path.write_text(json.dumps(output_data, indent=2))
    
    # Summary for pipeline consumption
    print(f"\n--- PIPELINE OUTPUT ---")
    ok_count = sum(1 for r in completed_results if r["status"] == "ok")
    summary = {
        "total_lanes": len(lanes),
        "completed": ok_count,
        "failed": len(lanes) - ok_count,
        "results_file": str(results_path),
        "profiles_tested": [r["profile"] for r in completed_results],
    }
    if resource_report:
        summary["resource"] = {
            "peak_cpu_pct": resource_report["system_summary"]["peak_cpu_pct"],
            "peak_memory_gb": resource_report["system_summary"]["peak_memory_gb"],
            "network_mb_sent": resource_report["system_summary"]["network_sent_mb"],
            "network_mb_recv": resource_report["system_summary"]["network_recv_mb"],
            "per_lane_peak_rss": {k: v["peak_rss_mb"] for k, v in resource_report["lanes"].items()},
        }
    print(json.dumps(summary, indent=2))
    
    return 0 if ok_count == len(lanes) else 1


if __name__ == "__main__":
    sys.exit(main())
