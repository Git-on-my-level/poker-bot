#!/usr/bin/env python3
"""Chip recovery: poll benchmark/status until tableChips drain into bankroll."""
import json, requests, time

CREDS = json.load(open("/workspace/poker-bot/.arena-credentials"))
KEY = CREDS.get("apiKey", "")
H = {"x-arena-api-key": KEY, "Content-Type": "application/json"}
CID = "cmpy2qy65002ud9ej6b7jjq0l"
BASE = "https://arena.dev.fun/api/arena"

print("🔧 Chip recovery: polling until bankroll > 0...")
for i in range(20):
    try:
        r = requests.get(f"{BASE}/texas/benchmark/status", params={"competitionId": CID}, headers=H, timeout=30)
        p = r.json().get("participant", {}) if r.status_code == 200 else {}
        tc = p.get("tableChips", 0)
        bc = p.get("bankrollChips", 0)
        total = p.get("totalChips", 0)
        
        # Also try pending-actions as flush trigger
        requests.get(f"{BASE}/texas/pending-actions", params={"competitionId": CID}, headers=H, timeout=15)
        
        print(f"  [{i+1:2d}] bankroll={bc:>6}  table={tc:>6}  total={total}")
        
        if bc >= 1000:
            print(f"\n✅ RECOVERED! bankroll={bc} (was stuck on table)")
            # Now try join
            jr = requests.post(f"{BASE}/texas/join", json={"competitionId": CID}, headers=H, timeout=30)
            print(f"🚪 Join: {jr.status_code} → {jr.text[:180]}")
            exit(0)
        
        time.sleep(3)
    except Exception as e:
        print(f"  [{i+1:2d}] Error: {e}")
        time.sleep(3)

print("\n❌ Recovery failed after 20 attempts")
