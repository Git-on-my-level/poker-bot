#!/usr/bin/env python3
"""Quick status check — bot + server state."""
import json, requests, subprocess, os

CREDS = json.load(open("/workspace/poker-bot/.arena-credentials"))
KEY = CREDS.get("apiKey", "")
H = {"x-arena-api-key": KEY, "Content-Type": "application/json"}
CID = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = "https://arena.dev.fun/api/arena"
LOG = "/workspace/poker-bot/.logs/pvp_bot_v4.log"
HANDS_LOG = "/workspace/poker-bot/.logs/hands.jsonl"

print("=" * 60)
print("SCALING FOREVER — LIVE STATUS CHECK")
print("=" * 60)

# 1. Process
result = subprocess.run(["pgrep", "-f", "src.main.*playground"], capture_output=True, text=True)
pids = result.stdout.strip().split("\n") if result.stdout.strip() else []
pids = [p for p in pids if p]
print(f"\n🤖 BOT PROCESS: {'✅ ALIVE (PIDs: ' + ', '.join(pids) + ')' if pids else '❌ DEAD'}")

# 2. Log stats
if os.path.exists(LOG):
    size = os.path.getsize(LOG)
    mtime = os.path.getmtime(LOG)
    from datetime import datetime
    mt = datetime.fromtimestamp(mtime).strftime("%H:%M:%S")
    with open(LOG) as f:
        lines = f.readlines()
    actions = [l for l in lines if "Action submitted" in l]
    errors = [l for l in lines if "ERROR" in l or "CRITICAL" in l]
    warnings = [l for l in lines if "WARNING" in l]
    print(f"\n📋 LOG: {len(lines)} lines, {size//1024}KB, last write {mt}")
    print(f"   Actions submitted: {len(actions)}")
    print(f"   Errors: {len(errors)}, Warnings: {len(warnings)}")
    if actions:
        print(f"   Last action: {actions[-1].strip()[-120:]}")
    if lines:
        print(f"   Last log line: {lines[-1].strip()[-120:]}")

# 3. Hand history
if os.path.exists(HANDS_LOG):
    with open(HANDS_LOG) as f:
        hcount = sum(1 for _ in f)
    print(f"\n📝 HAND HISTORY: {hcount} hands recorded in hands.jsonl")
else:
    print(f"\n📝 HAND HISTORY: (none yet)")

# 4. Server state
print(f"\n🖥️  SERVER STATE:")
try:
    r = requests.get(f"{BASE}/texas/benchmark/status", params={"competitionId": CID}, headers=H, timeout=30)
    if r.status_code == 200:
        p = r.json().get("participant", {})
        print(f"   totalChips:     {p.get('totalChips', '?')}")
        print(f"   bankrollChips: {p.get('bankrollChips', '?')}")
        print(f"   tableChips:    {p.get('tableChips', '?')}")
        print(f"   totalHands:    {p.get('totalHands', '?')}")
        print(f"   handsWon:      {p.get('handsWon', '?')}")
        print(f"   rebuyCount:    {p.get('rebuyCount', '?')}")
    else:
        print(f"   benchmark/status → {r.status_code}")
except Exception as e:
    print(f"   Error: {e}")

# 5. Join test
try:
    r = requests.post(f"{BASE}/texas/join", json={"competitionId": CID}, headers=H, timeout=30)
    print(f"\n🚪 JOIN: {r.status_code} → {r.text[:180]}")
except Exception as e:
    print(f"\n🚪 JOIN: Error → {e}")

# 6. Pending actions (are we seated?)
try:
    r = requests.get(f"{BASE}/texas/pending-actions", params={"competitionId": CID}, headers=H, timeout=30)
    data = r.json()
    tables = data.get("tables", data.get("data", []))
    if isinstance(tables, list):
        print(f"\n🎰 SEATED AT: {len(tables)} table(s)")
        for t in tables[:2]:
            tid = t.get("tableId", t.get("id", "?"))[:20]
            print(f"   Table {tid}: {json.dumps(t, default=str)[:150]}")
    else:
        print(f"\n🎰 SEATED AT: (not seated, response: {str(data)[:100]})")
except Exception as e:
    print(f"\n🎰 PENDING: Error → {e}")

# 7. Lobby position
try:
    r = requests.get(f"{BASE}/texas/lobby", params={"competitionId": CID}, headers=H, timeout=30)
    print(f"\n📋 LOBBY: {r.status_code} → {r.text[:200]}")
except Exception as e:
    print(f"\n📋 LOBBY: Error → {e}")

print("\n" + "=" * 60)
