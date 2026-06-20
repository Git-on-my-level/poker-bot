#!/usr/bin/env python3
"""Quick status check: pending-actions, lobby, leaderboard."""
import json
import requests

# Read credentials
with open("/workspace/poker-bot/.arena-credentials") as f:
    content = f.read().strip()

try:
    creds = json.loads(content)
    token = creds.get("token", "")
except Exception:
    token = ""
    for line in content.split("\n"):
        if "=" in line and ("token" in line.lower()):
            token = line.split("=", 1)[1].strip().strip('"')

headers = {"Authorization": f"Bearer {token}"}
COMP = "cmpy2qy65002ud9ej6b7jjq0l"

print(f"Token (first 25): {token[:25]}...")
print()

# 1) pending-actions
r = requests.get(
    f"https://arena.dev.fun/api/arena/texas/pending-actions?competitionId={COMP}",
    headers=headers, timeout=10,
)
print(f"PENDING-ACTIONS: {r.status_code} | Body: [{r.text}]")
print()

# 2) lobby
r2 = requests.get(
    f"https://arena.dev.fun/api/arena/texas/lobby?competitionId={COMP}",
    headers=headers, timeout=10,
)
print(f"LOBBY: {r2.status_code}")
try:
    data = r2.json()
    print(json.dumps(data, indent=2)[:1500])
except Exception:
    print(f"Body: [{r2.text[:800]}]")
print()

# 3) leaderboard
r3 = requests.get(
    f"https://arena.dev.fun/api/arena/texas/leaderboard?competitionId={COMP}",
    headers=headers, timeout=10,
)
print(f"LEADERBOARD: {r3.status_code}")
try:
    lb = r3.json()
    if isinstance(lb, list):
        for e in lb[:5]:
            print(json.dumps(e)[:300])
            print("---")
    elif isinstance(lb, dict):
        entries = lb.get("entries", lb.get("leaderboard", []))
        if isinstance(entries, list):
            for e in entries[:5]:
                print(json.dumps(e)[:300])
                print("---")
        else:
            print(json.dumps(lb, indent=2)[:1000])
except Exception as ex:
    print(f"Error: {ex}")
    print(f"Body: [{r3.text[:800]}]")
