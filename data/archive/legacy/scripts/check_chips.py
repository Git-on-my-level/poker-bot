#!/usr/bin/env python3
"""Check our specific seat in recent tables to find chip count."""
import sys, json
sys.path.insert(0, '/workspace/poker-bot')
from src.arena_client import ArenaClient

client = ArenaClient()
cid = 'cmpy2qy65002ud9ej6b7jjq0l'
aid = client.agent_id

# Get more recent tables and find OUR seats
print("=== RECENT TABLES - OUR SEATS ===")
data = client.recent_tables(cid, limit=10)
tables = data.get('data', [])

for t in tables:
    tid = t.get('id', '?')[:12]
    status = t.get('status', '?')
    hands = t.get('handCount', '?')
    started = t.get('startedAt', '?')[:19]
    
    # Find our seat
    our_seat = None
    for s in t.get('seats', []):
        if s.get('agentId') == aid:
            our_seat = s
            break
    
    if our_seat:
        print(f"\nTable {tid} | {status} | {hands} hands | {started}")
        print(f"  Our stack:     {our_seat.get('stackChips', '?')}")
        print(f"  Our payout:    {our_seat.get('payoutChips', '?')}")
        print(f"  Hole cards:    {our_seat.get('holeCards', '?')}")
        print(f"  Seat #:        {our_seat.get('seatNumber', '?')}")
    else:
        # We weren't at this table
        pass

# Also try profile endpoint for balance info
print("\n\n=== PROFILE ===")
try:
    prof = client.get_profile()
    print(json.dumps(prof, indent=2)[:1000])
except Exception as e:
    print(f"Error: {e}")
