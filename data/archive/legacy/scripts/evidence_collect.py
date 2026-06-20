#!/usr/bin/env python3
"""Evidence gathering: what API calls flush stuck chips?"""
import json, time, sys
sys.path.insert(0, "/workspace/poker-bot")
from src.arena_client import ArenaClient

c = ArenaClient(credentials_path="/workspace/poker-bot/.arena-credentials")
CID = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = c._base_url

def status():
    s = c.benchmark_status(CID)
    p = s.get("participant", {})
    return {
        "bankroll": p.get("bankrollChips", 0),
        "table": p.get("tableChips", 0),
        "total": p.get("totalChips", 0),
    }

def log(label, st):
    print(f"{label}: bankroll={st['bankroll']} table={st['table']} total={st['total']}")
    return st

# === BASELINE ===
print("=" * 60)
st0 = status()
log("BASELINE", st0)

# === List all chip-relevant methods ===
print("\n=== ARENA CLIENT METHODS (chip-relevant) ===")
for name in sorted(dir(c)):
    if any(w in name.lower() for w in ["collect", "chip", "bankroll", "table", "lobby",
                                         "leave", "status", "bench", "state", "balance",
                                         "join", "pending"]):
        # Skip private/dunders except actual methods
        if not name.startswith("__"):
            print(f"  {name}")

# === TEST 1: GET /texas/collect ===
print("\n--- TEST 1: GET /texas/collect ---")
try:
    r = c._session.get(f"{BASE}/texas/collect", params={"competitionId": CID}, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:200]}")
except Exception as e:
    print(f"  Error: {e}")
st1 = status()
log("After GET collect", st1)

# === TEST 2: POST /texas/collect ===
print("\n--- TEST 2: POST /texas/collect ---")
try:
    r = c._session.post(f"{BASE}/texas/collect", json={"competitionId": CID}, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:200]}")
except Exception as e:
    print(f"  Error: {e}")
st2 = status()
log("After POST collect", st2)

# === TEST 3: GET /texas/lobby ===
print("\n--- TEST 3: GET /texas/lobby ---")
try:
    r = c._session.get(f"{BASE}/texas/lobby", params={"competitionId": CID}, timeout=15)
    print(f"  Status: {r.status_code}  Body: {r.text[:300]}")
except Exception as e:
    print(f"  Error: {e}")
st3 = status()
log("After GET lobby", st3)

# === TEST 4: GET /texas/benchmark/status (the one that sometimes works) ===
print("\n--- TEST 4: Rapid benchmark/status polling (10x, 2s apart) ---")
for i in range(10):
    time.sleep(2)
    st = status()
    log(f"  poll {i+1}/10", st)
    if st["bankroll"] > 0:
        print(f"  *** FLUSH DETECTED at poll {i+1}! ***")
        break

# Final state
print("\n=== FINAL STATE ===")
sf = status()
log("FINAL", sf)
