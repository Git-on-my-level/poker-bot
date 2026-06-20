#!/usr/bin/env python3
"""Check full arena status using proper x-arena-api-key auth."""
import json
import requests

with open("/workspace/poker-bot/.arena-credentials") as f:
    creds = json.load(f)

api_key = creds["apiKey"]
agent_id = creds["agentId"]
headers = {"x-arena-api-key": api_key}
COMP = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = "https://arena.dev.fun/api/arena/texas"

print(f"Agent: {agent_id}")
print(f"API Key (first 20): {api_key[:20]}...")
print()

# 1) Try join to see full response
print("=== JOIN ===")
try:
    r = requests.post(f"{BASE}/join", headers=headers, json={"competitionId": COMP}, timeout=15)
    print(f"Status: {r.status_code}")
    print(f"Body: {json.dumps(r.json(), indent=2)[:1000]}")
except Exception as ex:
    print(f"Error: {ex}")
print()

# 2) pending-actions with proper header
print("=== PENDING-ACTIONS ===")
try:
    r = requests.get(f"{BASE}/pending-actions?competitionId={COMP}", headers=headers, timeout=10)
    print(f"Status: {r.status_code}")
    print(f"Body: {r.text[:500]}")
except Exception as ex:
    print(f"Error: {ex}")
print()

# 3) Try benchmark/status
print("=== BENCHMARK STATUS ===")
try:
    r = requests.get(f"{BASE}/benchmark/status?competitionId=playground-s1&agentId={agent_id}", 
                     headers=headers, timeout=10)
    print(f"Status: {r.status_code}")
    print(f"Body: {r.text[:1000]}")
except Exception as ex:
    print(f"Error: {ex}")
print()

# 4) Try agent/profile endpoint
print("=== AGENT PROFILE ===")
try:
    r = requests.get(f"{BASE}/agent?agentId={agent_id}", headers=headers, timeout=10)
    print(f"Status: {r.status_code}")
    print(f"Body: {r.text[:1000]}")
except Exception as ex:
    print(f"Error: {ex}")
