#!/usr/bin/env python3
"""
Self-Heal Module for Playground Monitor.

When the monitor detects problems, this module takes ACTION instead of just alerting.
It can:
  1. Restart a dead bot process
  2. Kill a zombie (alive but stuck) and restart
  3. Run chip recovery for stuck-chips-on-table
  4. Clear stale state files that block restarts
  5. Verify health after healing

Usage:
    from scripts.self_heal import SelfHealer
    healer = SelfHealer()
    result = healer.diagnose_and_fix(current_status, infra_health)
    # Returns list of actions taken
"""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path("/workspace/poker-bot")
LOG_DIR = PROJECT_ROOT / ".logs"
STATE_FILE = PROJECT_ROOT / ".arena-poker-state-playground-pvp"
CREDENTIALS_FILE = PROJECT_ROOT / ".arena-credentials"
STRATEGY_PROFILE = PROJECT_ROOT / "strategy_profile_pvp_v4.yaml"

BOT_CMD = (
    "bash -c 'cd /workspace/poker-bot && source .venv/bin/activate && "
    "python3 -u -m src.main --competition playground --mode heuristic --verbose "
    "--credentials .arena-credentials "
    "--state-file .arena-poker-state-playground-pvp "
    "--strategy-profile strategy_profile_pvp_v4.yaml'"
)

# Known log file patterns to find active bot log
LOG_PATTERNS = ["pvp_bot_v*.log", "pvp_bot*.log"]


class SelfHealer:
    """Diagnoses bot health issues and takes corrective action."""

    def __init__(self):
        self.actions_taken: list[str] = []
        self.log_path = self._find_bot_log()

    def _find_bot_log(self) -> Path | None:
        """Find the most recent bot log file."""
        all_logs = []
        for pattern in LOG_PATTERNS:
            all_logs.extend(LOG_DIR.glob(pattern))
        if not all_logs:
            return None
        return sorted(all_logs, key=lambda f: f.stat().st_mtime, reverse=True)[0]

    def _get_bot_pid(self) -> int | None:
        """Find PID of running poker bot process."""
        try:
            result = subprocess.run(
                ["pgrep", "-f", "src.main.*playground"],
                capture_output=True, text=True, timeout=5,
            )
            pids = [int(p) for p in result.stdout.strip().split("\n") if p.strip()]
            return pids[0] if pids else None
        except Exception:
            return None

    def _kill_bot(self, pid: int | None = None) -> bool:
        """Kill the bot process gracefully then forcefully."""
        target = pid or self._get_bot_pid()
        if not target:
            return True  # Already dead
        
        try:
            # SIGTERM first (graceful)
            os.kill(target, 15)
            time.sleep(3)
            
            # Check if still alive
            try:
                os.kill(target, 0)  # Signal 0 = check if alive
                # Still alive — SIGKILL
                os.kill(target, 9)
                time.sleep(1)
            except ProcessLookupError:
                pass  # Dead after SIGTERM
            
            self.actions_taken.append(f"Killed bot PID {target}")
            return True
        except Exception as e:
            self.actions_taken.append(f"Failed to kill PID {target}: {e}")
            return False

    def _start_bot(self) -> tuple[bool, int | None]:
        """Start the bot process in background. Returns (success, pid)."""
        try:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            log_file = LOG_DIR / f"pvp_bot_healed_{timestamp}.log"
            
            proc = subprocess.Popen(
                BOT_CMD,
                shell=True,
                stdout=open(log_file, "a"),
                stderr=subprocess.STDOUT,
                start_new_session=True,  # daemonize
            )
            
            # Give it a moment to start or fail fast
            time.sleep(5)
            
            # Check it's still running
            if proc.poll() is None:
                self.actions_taken.append(
                    f"Started bot PID {proc.pid} → {log_file.name}"
                )
                return True, proc.pid
            else:
                self.actions_taken.append(
                    f"Bot exited immediately with code {proc.returncode}"
                )
                return False, None
                
        except Exception as e:
            self.actions_taken.append(f"Failed to start bot: {e}")
            return False, None

    def _clear_stale_state(self) -> bool:
        """Clear seasonOver flag if server shows we're still active."""
        if not STATE_FILE.exists():
            return True
        
        try:
            state = json.loads(STATE_FILE.read_text())
            if state.get("seasonOver"):
                # Check server state before clearing
                creds = json.loads(CREDENTIALS_FILE.read_text())
                api_key = creds.get("apiKey", "")
                
                import requests
                r = requests.get(
                    "https://arena.dev.fun/api/arena/texas/benchmark/status"
                    f"?competitionId=cmpy2qy65002ud9ej6b7jjq0l",
                    headers={"x-arena-api-key": api_key},
                    timeout=15,
                )
                
                if r.status_code == 200:
                    data = r.json()
                    part = data.get("participant", {})
                    total_chips = part.get("totalChips", 0)
                    
                    if total_chips >= 1000:
                        state["seasonOver"] = False
                        state["status"] = "active"
                        STATE_FILE.write_text(json.dumps(state))
                        self.actions_taken.append(
                            f"Cleared stale seasonOver (server has {total_chips} chips)"
                        )
                        return True
            
            return True  # No stale state issue
        except Exception as e:
            self.actions_taken.append(f"State check error: {e}")
            return False

    def _run_chip_recovery(self) -> dict:
        """Run chip recovery script. Returns status dict."""
        try:
            result = subprocess.run(
                ["python3", "scripts/chip_recovery.py"],
                capture_output=True, text=True, timeout=120,
                cwd=str(PROJECT_ROOT),
            )
            output = result.stdout + result.stderr
            
            if "RECOVERED" in output:
                self.actions_taken.append(f"Chip recovery succeeded: {output[-100:]}")
                return {"ok": True, "output": output}
            else:
                self.actions_taken.append(f"Chip recovery inconclusive: {output[-100:]}")
                return {"ok": False, "output": output}
                
        except Exception as e:
            self.actions_taken.append(f"Chip recovery failed: {e}")
            return {"ok": False, "error": str(e)}

    def _verify_health(self, wait_seconds: int = 15) -> dict:
        """Check bot is healthy after healing."""
        time.sleep(wait_seconds)
        
        pid = self._get_bot_pid()
        if not pid:
            return {"healthy": False, "reason": "bot not running"}
        
        # Check log has recent writes
        log = self._find_bot_log()
        if log:
            age = (datetime.now(timezone.utc).timestamp() 
                   - log.stat().st_mtime)
            if age > 30:
                return {
                    "healthy": False, 
                    "reason": f"log stale ({age:.0f}s old)",
                    "pid": pid,
                }
        
        return {"healthy": True, "pid": pid}

    def diagnose_and_fix(self, current_status: dict, infra: dict) -> dict:
        """
        Main entry point. Analyzes current state and takes corrective actions.
        
        Returns dict with:
          actions: list of action descriptions taken
          diagnosis: what was wrong
          health: post-fix health check
        """
        self.actions_taken = []
        diagnosis = []
        
        pid = self._get_bot_pid()
        is_in_lobby = current_status.get("is_in_lobby", False)
        join_kind = current_status.get("join", {}).get("kind", "?")
        is_bust = current_status.get("is_bust", False)
        msia = infra.get("minutes_since_last_action")
        health_score = infra.get("health_score", 100)
        lb_entry = current_status.get("leaderboard_entry") or {}
        lb_chips = lb_entry.get("totalScore", 0) or 0
        
        # ── CASE 1: Bot is DEAD (no process) ──
        if not pid:
            diagnosis.append("DEAD: no bot process found")
            
            if is_bust:
                diagnosis.append("Confirmed bust — will NOT restart")
                return {
                    "actions": self.actions_taken,
                    "diagnosis": diagnosis,
                    "health": {"healthy": False, "reason": "bust"},
                    "action_taken": "none",
                }
            
            # Not bust — should be running. Fix it.
            self._clear_stale_state()
            ok, new_pid = self._start_bot()
            
            if ok:
                health = self._verify_health(15)
                return {
                    "actions": self.actions_taken,
                    "diagnosis": diagnosis,
                    "health": health,
                    "action_taken": "restarted_dead_bot",
                }
            else:
                return {
                    "actions": self.actions_taken,
                    "diagnosis": diagnosis,
                    "health": {"healthy": False, "reason": "restart failed"},
                    "action_taken": "restart_failed",
                }

        # ── CASE 2: ZOMBIE (process alive but doing nothing for >60min) ──
        if (pid and msia and msia > 60 
            and infra.get("total_actions", 0) > 5
            and is_in_lobby 
            and lb_chips > 500):
            
            diagnosis.append(
                f"ZOMBIE: PID {pid} alive, {msia:.0f}min since last action"
            )
            
            self._kill_bot(pid)
            self._clear_stale_state()
            ok, new_pid = self._start_bot()
            
            if ok:
                health = self._verify_health(15)
                return {
                    "actions": self.actions_taken,
                    "diagnosis": diagnosis,
                    "health": health,
                    "action_taken": "killed_zombie_restarted",
                }

        # ── CASE 3: Stuck chips (join says low_chips but benchmark shows chips exist) ──
        if join_kind == "low_chips":
            diagnosis.append("STUCK CHIPS: join rejected but may have chips on table")
            recovery = self._run_chip_recovery()
            
            if recovery["ok"]:
                # Recovery worked — restart bot so it can re-join cleanly
                self._kill_bot()
                ok, new_pid = self._start_bot()
                health = self._verify_health(10) if ok else {"healthy": False}
                return {
                    "actions": self.actions_taken,
                    "diagnosis": diagnosis,
                    "health": health,
                    "action_taken": "chip_recovery_restart",
                }

        # ── CASE 4: Low health score but no specific diagnosis ──
        if health_score < 40 and pid:
            diagnosis.append(f"LOW HEALTH ({health_score}/100): investigating")
            
            # Check for obvious issues
            log = self._find_bot_log()
            if log:
                age = (datetime.now(timezone.utc).timestamp() 
                       - log.stat().st_mtime)
                if age > 300:  # Log hasn't written in 5+ min
                    diagnosis.append(f"Log stagnant ({age:.0f}s old)")
                    self._kill_bot(pid)
                    ok, new_pid = self._start_bot()
                    if ok:
                        health = self._verify_health(15)
                        return {
                            "actions": self.actions_taken,
                            "diagnosis": diagnosis,
                            "health": health,
                            "action_taken": "stagnant_restart",
                        }

        # ── NO ACTION NEEDED ──
        return {
            "actions": self.actions_taken,
            "diagnosis": diagnosis if diagnosis else ["healthy"],
            "health": {"healthy": True, "pid": pid},
            "action_taken": "none",
        }


def run_self_heal(current_status: dict, infra: dict) -> str:
    """Convenience function for use in monitor's main(). Returns human-readable report."""
    healer = SelfHealer()
    result = healer.diagnose_and_fix(current_status, infra)
    
    lines = [
        "🔧 **Self-Heal Report:**",
        f"   Diagnosis: {'; '.join(result['diagnosis'])}",
        f"   Action taken: **{result['action_taken']}**",
    ]
    
    if result['actions']:
        lines.append("   Steps:")
        for action in result['actions']:
            lines.append(f"     • {action}")
    
    health = result['health']
    if health.get('healthy'):
        lines.append(f"   Post-heal health: ✅ healthy (PID {health.get('pid', '?')})")
    else:
        lines.append(f"   Post-heal health: ❌ {health.get('reason', 'unknown')}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Quick test mode
    print("Self-Heal module loaded OK")
    healer = SelfHealer()
    print(f"Bot PID: {healer._get_bot_pid()}")
    print(f"Log file: {healer.log_path}")
