#!/usr/bin/env python3
"""Health check calculation for poker bot monitor."""
from datetime import datetime, timezone

now = datetime.now(timezone.utc)

# Last heartbeat from uptime.jsonl
last_hb_str = "2026-06-17T02:53:12.626506+00:00"
last_hb = datetime.fromisoformat(last_hb_str)

# State file heartbeat  
state_hb_str = "2026-06-17T01:58:11.112010+00:00"
state_hb = datetime.fromisoformat(state_hb_str)

diff = (now - last_hb).total_seconds()
state_diff = (now - state_hb).total_seconds()

print(f"Current time: {now.strftime('%H:%M:%S')} UTC")
print(f"Last uptime heartbeat: {last_hb.strftime('%H:%M:%S')} UTC ({int(diff)}s ago = {diff/60:.1f} min)")
print(f"State file heartbeat: {state_hb.strftime('%H:%M:%S')} UTC ({int(state_diff)}s ago = {state_diff/60:.1f} min)")
print()
print("Heartbeat interval pattern:")
print("  02:46:21 -> 02:49:54 = 3.5 min")
print("  02:49:54 -> 02:53:12 = 3.3 min")  
print(f"  Expected next: ~02:56:30")
print(f"  Actual now: ~{now.strftime('%H:%M:%S')} ({diff/60:.1f} min since last)")
missed = max(0, int((diff / 60 - 3) / 3))
print(f"  Missed intervals: ~{missed}")
