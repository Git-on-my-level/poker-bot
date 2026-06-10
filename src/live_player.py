"""
Live Player Orchestrator — System B: Plays real hands against other agents.

Manages:
  - Multi-buy-in / rebuy lifecycle
  - ProfileSelector integration (switch strategies mid-session)
  - Session P&L tracking across buy-ins
  - Match lifecycle: register → benchmark → play → bust → rebuy

This is the "mission control" for live play. It does NOT make poker decisions
(that's DecisionEngine's job). It manages the session-level strategy.

Usage:
    player = LivePlayer(
        credentials_dir="/workspace/poker-bot",
        num_buyins=3,
        selector_config={
            "target_switch_interval": 10,
            "switch_variance": 5,
            "emergency_stack_frac": 0.5,
            "selection_mode": "performance",
        },
    )
    player.run()  # blocks until interrupted or all buyins exhausted
"""

from __future__ import annotations

import json
import logging
import os
# [REMOVED by linter] import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

DEFAULT_CREDENTIALS_TEMPLATE = PROJECT_ROOT / ".arena-credentials"
DEFAULT_COMPETITION_ID = "playground-s1"  # PVP mode (not eval)
EVAL_COMPETITION_ID = "eval-s1"           # PVE benchmark mode


@dataclass
class BuyIn:
    """Represents one buy-in (one agent registration + match)."""
    lane_id: int
    agent_name: str
    handle: str
    agent_id: str
    api_key: str
    credentials_path: Path
    state_path: Path
    match_id: str = ""
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    status: str = "ready"  # ready | playing | completed | busted | error
    starting_stack: float = 1000.0  # Arena default
    current_stack: float = 1000.0
    hands_played: int = 0
    total_bb_won: float = 0.0
    adj_bb_per_100: float = 0.0
    profile_used: str = ""
    started_at: str = ""
    finished_at: str = ""


@dataclass
class SessionSummary:
    """End-of-session results."""
    total_hands: int = 0
    total_bb_won: float = 0.0
    total_adj_bb_per_100: float = 0.0
    buyins_used: int = 0
    buyins_busted: int = 0
    profiles_used: List[str] = field(default_factory=list)
    best_profile: str = ""
    worst_profile: str = ""
    duration_sec: float = 0.0
    pnl_by_buyin: List[Dict[str, Any]] = field(default_factory=list)


class LivePlayer:
    """
    Orchestrates live poker sessions with multi-buy-in support.

    Flow per buy-in:
      1. Register new agent on Arena (or reuse existing credential set)
      2. Start benchmark/match
      3. Launch bot process with heuristic engine + profile selector
      4. Monitor for completion or bust-out
      5. Collect results → update profile performance DB
      6. If more buy-ins available → register new agent → repeat

    The bot process uses --mode heuristic (fast, deterministic) with
    a ProfileSelector that switches strategies every ~10 hands ±5.
    """

    def __init__(
        self,
        credentials_dir: Path | str = PROJECT_ROOT,
        num_buyins: int = 3,
        competition: str = "playground",  # "eval" or "playground"
        starting_lane_id: int = 1,  # credential file offset (use 4+ to avoid conflicts with farming)
        selector_config: Optional[Dict[str, Any]] = None,
        starting_stack: float = 1000.0,
        hands_limit: int = 0,  # 0 = unlimited (play until bust/stop)
        log_dir: Path | str = PROJECT_ROOT / "hand_logs",
        verbose: bool = True,
    ):
        self.credentials_dir = Path(credentials_dir)
        self.num_buyins = num_buyins
        self.competition = competition
        self.selector_config = selector_config or {
            "target_switch_interval": 10,
            "switch_variance": 5,
            "emergency_stack_frac": 0.5,
            "selection_mode": "performance",
        }
        self.starting_stack = starting_stack
        self.hands_limit = hands_limit
        self.log_dir = Path(log_dir)
        self.verbose = verbose
        self.starting_lane_id = starting_lane_id

        # State
        self.buyins: List[BuyIn] = []
        self.current_buyin_idx: int = 0
        self.session_start_time: float = 0.0
        self.total_session_hands: int = 0
        self._shutdown: bool = False

        # Ensure directories exist
        self.log_dir.mkdir(exist_ok=True)

        # Import ProfileSelector lazily (after path setup)
        from src.profile_selector import ProfileSelector
        self.selector_type = ProfileSelector

    def run(self) -> SessionSummary:
        """Main entry point — runs until shutdown or all buyins exhausted."""
        self.session_start_time = time.time()
        logger.info("🎰 LivePlayer session started — %d buy-ins, mode=%s", self.num_buyins, self.competition)

        try:
            while not self._shutdown and self.current_buyin_idx < self.num_buyins:
                buyin = self._start_buyin(self.current_buyin_idx)
                if buyin is None:
                    logger.error("Failed to start buy-in %d, stopping", self.current_buyin_idx)
                    break

                result = self._monitor_buyin(buyin)
                self._finalize_buyin(buyin, result)

                self.current_buyin_idx += 1

                if not self._shutdown and self.current_buyin_idx < self.num_buyins:
                    logger.info("🔄 Starting next buy-in (%d/%d)...", self.current_buyin_idx + 1, self.num_buyins)
                    time.sleep(2)  # brief pause between buy-ins

        except KeyboardInterrupt:
            logger.info("Session interrupted by user")
            self._shutdown = True

        return self._build_summary()

    def _start_buyin(self, idx: int) -> Optional[BuyIn]:
        """Register agent + start match for one buy-in."""
        lane_id = self.starting_lane_id + idx
        ts = time.strftime("%H%M")

        # Generate unique identity
        adjectives = ["Iron", "Steel", "Obsidian", "Granite", "Titanium", "Cobalt"]
        animals = ["Viper", "Cobra", "Mamba", "Wolf", "Falcon", "Phoenix"]
        adj = adjectives[idx % len(adjectives)]
        animal = animals[(idx * 3) % len(animals)]
        agent_name = f"{adj} {animal} [live] {ts}"
        handle = f"{adj.lower()}_{animal.lower()}_live_{ts}".replace(" ", "_")[:26]

        # Register on Arena
        logger.info("📝 Registering buy-in #%d: %s", lane_id, agent_name)
        reg_result = self._register_agent(agent_name, handle)
        if not reg_result:
            return None

        # Save credentials
        creds_path = self.credentials_dir / f".arena-credentials.{lane_id}"
        state_path = self.credentials_dir / f".arena-poker-state.{lane_id}"

        # Write credentials file
        creds_path.write_text(json.dumps({
            "agentId": reg_result["agentId"],
            "apiKey": reg_result["apiKey"],
        }))

        # Start benchmark/match
        comp_id = EVAL_COMPETITION_ID if self.competition == "eval" else DEFAULT_COMPETITION_ID
        match_id = self._start_match(reg_result["apiKey"], comp_id)

        buyin = BuyIn(
            lane_id=lane_id,
            agent_name=agent_name,
            handle=handle,
            agent_id=reg_result["agentId"],
            api_key=reg_result["apiKey"],
            credentials_path=creds_path,
            state_path=state_path,
            match_id=match_id,
            starting_stack=self.starting_stack,
            current_stack=self.starting_stack,
            status="ready",
            started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        # Pick initial profile via selector
        selector = self._make_selector()
        initial_profile = selector._select_profile()
        buyin.profile_used = initial_profile.name if initial_profile else "gto_baseline"

        # Launch bot process
        proc = self._launch_bot(buyin)
        if proc:
            buyin.process = proc
            buyin.pid = proc.pid
            buyin.status = "playing"

        self.buyins.append(buyin)
        logger.info(
            "✅ Buy-in #%d ready: %s (match=%s, pid=%s, profile=%s)",
            lane_id, agent_name, match_id[:16], buyin.pid, buyin.profile_used,
        )
        return buyin

    def _register_agent(self, name: str, handle: str) -> Optional[Dict[str, str]]:
        """Register a new agent via Arena API."""
        payload = json.dumps({"handle": handle, "name": name, "quote": "Live player"})
        try:
            result = subprocess.run(
                ["curl", "-s", "-X", "POST",
                 "https://arena.dev.fun/api/arena/auth/register",
                 "-H", "Content-Type: application/json",
                 "-d", payload],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode != 0:
                logger.error("Registration failed: %s", result.stderr)
                return None

            data = json.loads(result.stdout)
            if "error" in data:
                logger.error("Registration API error: %s", data["error"])
                return None

            return {"agentId": data["agentId"], "apiKey": data["apiKey"]}
        except Exception as e:
            logger.error("Registration exception: %s", e)
            return None

    def _start_match(self, api_key: str, competition_id: str) -> str:
        """Start a benchmark/match for an agent."""
        payload = json.dumps({"competitionId": competition_id})
        try:
            result = subprocess.run(
                ["curl", "-s", "-X", "POST",
                 "https://arena.dev.fun/api/arena/texas/benchmark/start",
                 "-H", "Content-Type: application/json",
                 "-H", f"x-arena-api-key: {api_key}",
                 "-d", payload],
                capture_output=True, text=True, timeout=90,
            )
            data = json.loads(result.stdout)
            return data.get("match", {}).get("id", "unknown")
        except Exception as e:
            logger.warning("Match start failed: %s", e)
            return "unknown"

    def _launch_bot(self, buyin: BuyIn) -> Optional[subprocess.Popen]:
        """Launch the bot process for this buy-in.

        Checks for orphaned processes using the same credential/state files
        before launching to avoid two bots fighting over one Arena match.
        """
        # Orphan detection: kill any existing bot using these resources
        self._cleanup_orphans(buyin)

        cmd = [
            sys.executable, "-m", "src.main",
            "--competition", self.competition,
            "--mode", "heuristic",  # KEY: deterministic, fast
            "--strategy-profile", f"strategy_profiles/{buyin.profile_used}.yaml",
            "--credentials", str(buyin.credentials_path),
            "--state-file", str(buyin.state_path),
        ]
        if self.hands_limit > 0:
            cmd.extend(["--hands-limit", str(self.hands_limit)])
        if self.verbose:
            cmd.append("--verbose")

        log_path = self.log_dir / f"live_lane_{buyin.lane_id}.log"
        env_cmd = dict(__import__('os').environ)
        env_cmd["LANE_ID"] = str(buyin.lane_id)
        env_cmd["LANE_PROFILE"] = buyin.profile_used

        logger.debug("Launching: %s", " ".join(cmd))

        try:
            with open(log_path, 'w') as logfile:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=logfile,
                    stderr=subprocess.STDOUT,
                    env=env_cmd,
                )
            buyin.process_log = str(log_path)  # type: ignore
            return proc
        except Exception as e:
            logger.error("Failed to launch bot: %s", e)
            return None

    def _cleanup_orphans(self, buyin: BuyIn) -> None:
        """Detect and kill orphaned bot processes using the same credential/state files."""
        creds_str = str(buyin.credentials_path)
        state_str = str(buyin.state_path)
        lane_id = buyin.lane_id

        # Find all python processes that look like our bot
        try:
            result = subprocess.run(
                ["ps", "aux"], capture_output=True, text=True, timeout=10,
            )
            killed_pids = []
            for line in result.stdout.split("\n"):
                if "src.main" not in line or "grep" in line:
                    continue
                # Check if this process uses our credential or state file
                if creds_str in line or state_str in line or f"live_lane_{lane_id}" in line:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            pid = int(parts[1])
                            # Don't kill ourselves
                            if pid != os.getpid():
                                logger.warning(
                                    "Killing orphan bot PID=%d (lane %d, creds=%s)",
                                    pid, lane_id, creds_str,
                                )
                                os.kill(pid, signal.SIGTERM)
                                killed_pids.append(pid)
                        except (ValueError, ProcessLookupError) as e:
                            logger.debug("Silent error in _cleanup_orphans (kill): %s", e)

            if killed_pids:
                time.sleep(2)  # Give them time for graceful shutdown
                # Force-kill any survivors
                for pid in killed_pids[:]:
                    try:
                        os.kill(pid, 0)  # Still alive?
                        os.kill(pid, signal.SIGKILL)
                        logger.info("Force-killed orphan PID=%d", pid)
                    except ProcessLookupError as e:
                        logger.debug("Silent error in _cleanup_orphans (force-kill): %s", e)  # Already dead
                logger.info("Cleaned up %d orphan(s) for lane %d", len(killed_pids), lane_id)

        except Exception as e:
            logger.debug("Orphan cleanup failed (non-fatal): %s", e)

    def _monitor_buyin(self, buyin: BuyIn) -> Dict[str, Any]:
        """Monitor a running buy-in until it completes or busts."""
        if not buyin.process:
            return {"status": "error", "reason": "No process"}

        poll_interval = 15  # seconds between checks
        max_wait = 7200  # 2 hour max per buy-in
        start = time.time()

        while time.time() - start < max_wait:
            retcode = buyin.process.poll()
            if retcode is not None:
                # Process exited
                logger.info(
                    "Buy-in #%d process ended (exit code %d)",
                    buyin.lane_id, retcode,
                )
                break

            # Periodic status check via Arena API
            if int(time.time() - start) % 30 == 0:
                self._poll_arena_status(buyin)

            time.sleep(poll_interval)

        else:
            # Timeout — kill it
            logger.warning("Buy-in #%d timed out after %ds, killing", buyin.lane_id, max_wait)
            buyin.process.kill()
            buyin.status = "error"

        return self._collect_results(buyin)

    def _poll_arena_status(self, buyin: BuyIn) -> None:
        """Check Arena API for current match status."""
        try:
            result = subprocess.run(
                ["curl", "-s",
                 "-H", f"x-arena-api-key: {buyin.api_key}",
                 f"https://arena.dev.fun/api/arena/texas/benchmark/status"
                 f"?competitionId={'eval-s1' if self.competition == 'eval' else 'playground-s1'}"
                 f"&agentId={buyin.agent_id}"],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                match = data.get("match", {})
                buyin.hands_played = match.get("completedHands", buyin.hands_played)
                buyin.adj_bb_per_100 = match.get("adjustedBbPer100", buyin.adj_bb_per_100)
                buyin.current_stack = match.get("currentStack", buyin.current_stack)

                # Log progress periodically
                if buyin.hands_played % 50 == 0 and buyin.hands_played > 0:
                    logger.info(
                        "  📊 Lane %d: %d hands, %.1f adj bb/100, stack=%.0f",
                        buyin.lane_id, buyin.hands_played,
                        buyin.adj_bb_per_100, buyin.current_stack,
                    )

                # Detect bust (stack near zero)
                if buyin.current_stack <= 5 and buyin.hands_played > 10:
                    logger.warning(
                        "💀 Lane %d appears BUSTED at hand %d (stack=%.0f)",
                        buyin.lane_id, buyin.hands_played, buyin.current_stack,
                    )
                    buyin.status = "busted"

        except Exception as e:
            logger.debug("Arena status poll failed: %s", e)

    def _collect_results(self, buyin: BuyIn) -> Dict[str, Any]:
        """Collect final results from a completed buy-in.

        Uses Arena API as primary source of truth so we get accurate numbers
        even when bot exits via SIGTERM or unexpected termination.
        """
        comp_id = EVAL_COMPETITION_ID if self.competition == "eval" else DEFAULT_COMPETITION_ID
        arena_data_fetched = False

        # Step 1: Arena API is PRIMARY source of truth
        try:
            result = subprocess.run(
                ["curl", "-s",
                 "-H", f"x-arena-api-key: {buyin.api_key}",
                 f"https://arena.dev.fun/api/arena/texas/benchmark/status"
                 f"?competitionId={comp_id}"
                 f"&agentId={buyin.agent_id}"],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                data = json.loads(result.stdout)
                match = data.get("match") or {}
                if match:
                    arena_hands = match.get("completedHands")
                    if arena_hands is not None and arena_hands > 0:
                        buyin.hands_played = int(arena_hands)
                        buyin.adj_bb_per_100 = float(match.get("adjustedBbPer100", 0))
                        buyin.total_bb_won = float(match.get("bbPer100", 0)) * buyin.hands_played / 100
                        buyin.current_stack = float(match.get("currentStack", buyin.starting_stack))
                        arena_data_fetched = True
                        logger.info(
                            "Arena results: %d hands, %.1f adj bb/100, stack=%.0f",
                            buyin.hands_played, buyin.adj_bb_per_100, buyin.current_stack,
                        )
        except Exception as e:
            logger.warning("Arena results fetch failed: %s", e)

        # Step 2: Read process log for additional context / fallback
        log_content = ""
        if hasattr(buyin, 'process_log') and Path(buyin.process_log).exists():
            try:
                log_content = Path(buyin.process_log).read_text()[-2000:]
                if not arena_data_fetched and log_content:
                    import re
                    m = re.search(r'"completedHands"\s*:\s*(\d+)', log_content)
                    if m:
                        buyin.hands_played = max(buyin.hands_played, int(m.group(1)))
                    m2 = re.search(r'Progress:\s*(\d+)/(\d+)\s*hands', log_content)
                    if m2:
                        buyin.hands_played = max(buyin.hands_played, int(m2.group(1)))
            except Exception as e:
                logger.debug("Silent error in _parse_buyin_log: %s", e)

        # Step 3: Determine final status — handle SIGTERM gracefully
        if buyin.status == "busted":
            final_status = "busted"
        elif buyin.process is not None:
            rc = buyin.process.returncode
            if rc == 0:
                final_status = "completed"
            elif rc is not None and rc < 0:
                # Negative returncode = killed by signal (SIGTERM=-15, SIGKILL=-9)
                final_status = "stopped" if buyin.hands_played > 0 else "stopped_empty"
            elif rc is not None:
                final_status = "error"
            else:
                final_status = "running"
        else:
            final_status = "no_process"

        buyin.status = final_status
        buyin.finished_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        return {
            "status": final_status,
            "hands": buyin.hands_played,
            "adj_bb_per_100": buyin.adj_bb_per_100,
            "total_bb_won": buyin.total_bb_won,
            "stack_final": buyin.current_stack,
            "profile": buyin.profile_used,
            "log_tail": log_content[-500:] if log_content else "",
            "arena_source": arena_data_fetched,
        }

    def _finalize_buyin(self, buyin: BuyIn, result: Dict[str, Any]) -> None:
        """Post-processing after a buy-in ends."""
        self.total_session_hands += buyin.hands_played

        # Update profile performance database
        selector = self._make_selector()
        selector.update_profile_score(
            buyin.profile_used,
            result.get("adj_bb_per_100", 0),
            buyin.hands_played,
        )

        logger.info(
            "🏁 Buy-in #%d FINISHED: %s | %d hands | %.1f adj bb/100 | stack: %.0f→%.0f",
            buyin.lane_id, result["status"].upper(),
            buyin.hands_played, buyin.adj_bb_per_100,
            buyin.starting_stack, buyin.current_stack,
        )

    def _make_selector(self):
        """Create a fresh ProfileSelector instance (always approved-only for live play)."""
        return self.selector_type(
            library_dir=PROJECT_ROOT / "strategy_profiles",
            **self.selector_config,
            approved_only=True,  # System B: only use registry-approved profiles
        )

    def _build_summary(self) -> SessionSummary:
        """Build end-of-session summary."""
        summaries = []
        for b in self.buyins:
            summaries.append({
                "lane": b.lane_id,
                "agent": b.agent_name,
                "profile": b.profile_used,
                "status": b.status,
                "hands": b.hands_played,
                "adj_bb_per_100": b.adj_bb_per_100,
                "stack_start": b.starting_stack,
                "stack_end": b.current_stack,
            })

        # Find best/worst profiles
        profile_scores: Dict[str, List[float]] = {}
        for b in self.buyins:
            scores = profile_scores.setdefault(b.profile_used, [])
            scores.append(b.adj_bb_per_100)

        best_profile = max(profile_scores.keys(), key=lambda k: sum(profile_scores[k]) / len(profile_scores[k])) if profile_scores else ""
        worst_profile = min(profile_scores.keys(), key=lambda k: sum(profile_scores[k]) / len(profile_scores[k])) if profile_scores else ""

        summary = SessionSummary(
            total_hands=self.total_session_hands,
            total_bb_won=sum(b.total_bb_won for b in self.buyins),
            buyins_used=len(self.buyins),
            buyins_busted=sum(1 for b in self.buyins if b.status == "busted"),
            profiles_used=list(set(b.profile_used for b in self.buyins)),
            best_profile=best_profile,
            worst_profile=worst_profile,
            duration_sec=time.time() - self.session_start_time,
            pnl_by_buyin=summaries,
        )

        # Calculate aggregate adjusted bb/100
        if summary.total_hands > 0:
            summary.total_adj_bb_per_100 = (
                sum(b.adj_bb_per_100 * b.hands_played for b in self.buyins)
                / summary.total_hands
            )

        return summary

    def shutdown(self) -> None:
        """Signal graceful shutdown."""
        self._shutdown = True
        for b in self.buyins:
            if b.process and b.process.poll() is None:
                logger.info("Shutting down lane %d...", b.lane_id)
                b.process.terminate()
                try:
                    b.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    b.process.kill()

    def print_summary(self, summary: SessionSummary = None) -> None:
        """Pretty-print session summary."""
        s = summary or self._build_summary()
        print(f"\n{'='*60}")
        print(f"  LIVE PLAYER SESSION COMPLETE")
        print(f"{'='*60}")
        print(f"  Duration: {s.duration_sec:.0f}s ({s.duration_sec/60:.1f} min)")
        print(f"  Total hands: {s.total_hands}")
        print(f"  Aggregate: {s.total_adj_bb_per_100:.1f} adj bb/100")
        print(f"  Buy-ins: {s.buyins_used} used ({s.buyins_busted} busted)")
        print(f"  Profiles: {', '.join(s.profiles_used)}")
        print(f"  Best profile: {s.best_profile}")
        print(f"  Worst profile: {s.worst_profile}")
        print(f"\n  Per buy-in:")
        for entry in s.pnl_by_buyin:
            print(f"    Lane {entry['lane']}: {entry['profile']} "
                  f"| {entry['hands']}h | {entry['adj_bb_per_100']:+.1f} adj "
                  f"| {entry['stack_start']:.0f}→{entry['stack_end']:.0f} chips "
                  f"| {entry['status'].upper()}")
        print(f"{'='*60}\n")


def main():
    """CLI entry point for live play mode."""
    import argparse

    parser = argparse.ArgumentParser(description="Live Player — Play real hands vs agents")
    parser.add_argument("--buyins", type=int, default=3, help="Number of buy-ins (default: 3)")
    parser.add_argument("--competition", choices=["eval", "playground"], default="playground",
                       help="Competition mode (default: playground/PVP)")
    parser.add_argument("--switch-interval", type=int, default=10,
                       help="Target hands between profile switches (default: 10)")
    parser.add_argument("--switch-variance", type=int, default=5,
                       help="Random variance ±N hands (default: 5)")
    parser.add_argument("--emergency-threshold", type=float, default=0.5,
                       help="Emergency re-eval when stack below this fraction (default: 0.5)")
    parser.add_argument("--selection-mode", choices=["uniform", "performance", "opponent_reactive"],
                       default="performance", help="Profile selection strategy")
    parser.add_argument("--starting-stack", type=float, default=1000.0)
    parser.add_argument("--hands-limit", type=int, default=0, help="Max hands per buy-in (0=unlimited)")
    parser.add_argument("--verbose", action="store_true", default=True)

    args = parser.parse_args()

    selector_config = {
        "target_switch_interval": args.switch_interval,
        "switch_variance": args.switch_variance,
        "emergency_stack_frac": args.emergency_threshold,
        "selection_mode": args.selection_mode,
    }

    player = LivePlayer(
        num_buyins=args.buyins,
        competition=args.competition,
        selector_config=selector_config,
        starting_stack=args.starting_stack,
        hands_limit=args.hands_limit,
        verbose=args.verbose,
    )

    try:
        summary = player.run()
        player.print_summary(summary)
    except KeyboardInterrupt:
        player.shutdown()
        player.print_summary()
    finally:
        # Persist final state
        summary_path = PROJECT_ROOT / ".live-session-summary.json"
        summary_path.write_text(json.dumps(player._build_summary().__dict__, indent=2, default=str))


if __name__ == "__main__":
    main()
