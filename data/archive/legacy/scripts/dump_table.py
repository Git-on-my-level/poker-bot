#!/usr/bin/env python3
"""Dump raw table data from pending-actions to see actual API structure."""
import json, sys, time
sys.path.insert(0, "/workspace/poker-bot")
from src.arena_client import ArenaClient

CREDS = json.load(open("/workspace/poker-bot/.arena-credentials"))
client = ArenaClient(credentials_path="/workspace/poker-bot/.arena-credentials")
CID = "cmpy2qy65002ud9ej6b7jjq0l"

# Poll until we get a table with real data (not empty {})
for attempt in range(15):
    try:
        resp = client.pending_actions(CID)
        tables = resp.get("tables", []) if isinstance(resp, dict) else []
        print(f"Attempt {attempt+1}: {len(tables)} tables")
        
        if tables:
            t = tables[0]
            print(f"\n=== RAW TABLE KEYS ===")
            print(json.dumps(list(t.keys()), indent=2))
            
            print(f"\n=== SEATS (raw) ===")
            seats = t.get("seats", [])
            print(f"seats count: {len(seats)}")
            for i, s in enumerate(seats):
                print(f"  Seat {i}: keys={list(s.keys())} status={s.get('status')} agentId={s.get('agentId','?')[:12]} holeCards={s.get('holeCards')}")
            
            # Check all player-related fields
            print(f"\n=== ALL PLAYER-RELATED FIELDS ===")
            for k in t:
                kl = k.lower()
                if any(w in kl for w in ['player', 'opponent', 'seat', 'participant', 'agent']):
                    v = t[k]
                    if isinstance(v, (list, dict)):
                        print(f"  {k}: {json.dumps(v, default=str)[:300]}")
                    else:
                        print(f"  {k}: {v}")
            
            print(f"\n=== FULL TABLE (truncated) ===")
            print(json.dumps(t, default=str, indent=2)[:2000])
            break
    except Exception as e:
        print(f"Error: {e}")
    
    time.sleep(5)
else:
    print("No tables after 75s — dumping last response anyway")
    try:
        resp = client.pending_actions(CID)
        print(json.dumps(resp, default=str, indent=2)[:2000])
    except Exception as e2:
        print(f"Final error: {e2}")
