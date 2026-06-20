#!/usr/bin/env python3
"""Check lobby + try to understand why we're not getting seated."""
import json
import requests

with open("/workspace/poker-bot/.arena-credentials") as f:
    creds = json.load(f)

api_key = creds["apiKey"]
agent_id = creds["agentId"]
headers = {"x-arena-api-key": api_key}
COMP = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = "https://arena.dev.fun/api/arena/texas"

# 1) Lobby (server told us to poll this)
print("=== LOBBY ===")
try:
    r = requests.get(f"{BASE}/lobby?competitionId={COMP}", headers=headers, timeout=10)
    print(f"Status: {r.status_code}")
    data = r.json()
    print(json.dumps(data, indent=2)[:2000])
except Exception as ex:
    print(f"Error: {ex}")
print()

# 2) Try the playground-specific competition ID  
print("=== LOBBY (playground-s1) ===")
try:
    r = requests.get(f"{BASE}/lobby?competitionId=playground-s1", headers=headers, timeout=10)
    print(f"Status: {r.status_code}")
    data = r.json()
    print(json.dumps(data, indent=2)[:2000])
except Exception as ex:
    print(f"Error: {ex}")
print()

# 3) Check if there's a buy-in or register endpoint we need
print("=== AVAILABLE ENDPOINTS (guesses) ===")
for endpoint in ["buy-in", "buyin", "register", "seat", "tables", "queue", "matchmaking"]:
    try:
        r = requests.post(f"{BASE}/{endpoint}", headers=headers, json={"competitionId": COMP}, timeout=5)
        print(f"POST /{endpoint}: {r.status_code} → {r.text[:150]}")
    except Exception as ex:
        print(f"POST /{endpoint}: Error → {ex}")
