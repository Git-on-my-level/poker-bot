#!/usr/bin/env python3
"""Check bust status: chips, balance, recent tables."""
import sys
sys.path.insert(0, '/workspace/poker-bot')
from src.arena_client import ArenaClient
import json

client = ArenaClient()
cid = 'cmpy2qy65002ud9ej6b7jjq0l'
aid = client.agent_id

print(f"=== Agent: {aid} ===\n")

# 1) Full agent stats with chips
print("--- AGENT STATS (full) ---")
try:
    data = client.agent_stats(cid, aid)
    print(json.dumps(data, indent=2))
except Exception as e:
    print(f"Error: {e}")

print()

# 2) Recent tables
print("\n--- RECENT TABLES ---")
try:
    data = client.recent_tables(cid, limit=5)
    print(json.dumps(data, indent=2)[:1000])
except Exception as e:
    print(f"Error: {e}")

print()

# 3) Leaderboard - find us specifically
print("\n--- FIND US ON LB ---")
try:
    data = client.get_leaderboard(cid)
    items = data.get('data', [])
    us = [a for a in items if a.get('agent', {}).get('id') == aid]
    if us:
        print("FOUND ON LEADERBOARD:")
        print(json.dumps(us[0], indent=2))
    else:
        # Maybe we're not on LB? Check total
        print(f"Not in top of LB (total {data.get('total', '?')} agents)")
        # Search deeper
        us2 = [a for a in items if 'scalingforever' in a.get('agent', {}).get('name', '').lower()]
        if us2:
            print("Found by name:", json.dumps(us2[0], indent=2))
        else:
            print("Not found by name either")
except Exception as e:
    print(f"Error: {e}")
