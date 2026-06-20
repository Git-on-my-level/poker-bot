#!/usr/bin/env python3
"""Full server state probe — leaderboard, profile, join, lobby."""
import json, requests, sys

CREDS_PATH = "/workspace/poker-bot/.arena-credentials"
BASE = "https://arena.dev.fun/api/arena"
CID = "cmpy2qy65002ud9ej6b7jjq0l"
AGENT_ID = "cmpyi2zsg1axradsnp4qqea61"

with open(CREDS_PATH) as f:
    creds = json.load(f)
H = {"x-arena-api-key": creds["apiKey"], "Content-Type": "application/json"}

def get(label, method, url, **kw):
    try:
        r = getattr(requests, method)(url, headers=H, timeout=20, **kw)
        print(f"\n=== {label} ===")
        print(f"  Status: {r.status_code}")
        body = r.json()
        print(f"  Body:   {json.dumps(body, indent=2)[:800]}")
        return body
    except Exception as e:
        print(f"\n=== {label} === ERROR: {e}")
        return None

# 1. Leaderboard
lb = get("LEADERBOARD", "get", f"{BASE}/texas/leaderboard?competitionId={CID}")
if lb:
    for entry in lb.get("data", []):
        aid = (entry.get("agent") or {}).get("id", "")
        if aid == AGENT_ID:
            print(f"\n  *** SCALING FOREVER FOUND ***")
            print(f"  Chips/Score: {entry.get('totalScore', '?')}")
            print(f"  Hands:       {entry.get('handsPlayed', '?')}")
            print(f"  Rank:        #{entry.get('rank', '?')}")
            break
    else:
        print("\n  *** NOT ON LEADERBOARD ***")

# 2. Agent Profile
get("AGENT PROFILE", "get", f"{BASE}/agent/{AGENT_ID}")

# 3. Join attempt
get("JOIN ATTEMPT", "post", f"{BASE}/texas/join", json={"competitionId": CID})

# 4. Lobby
get("LOBBY", "get", f"{BASE}/texas/lobby?competitionId={CID}")

# 5. Competition info (rules, rebuy status)
get("COMPETITION INFO", "get", f"{BASE}/competition/{CID}")

print("\n=== DONE ===")
