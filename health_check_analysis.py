#!/usr/bin/env python3
"""V5 regression analysis for health check"""
import json, sys

hands = []
try:
    with open("/workspace/poker-bot/hand_logs/run_20260618.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    hands.append(json.loads(line))
                except:
                    pass
except FileNotFoundError:
    print("No hand log file for today")
    sys.exit(0)

print(f"Total hands today: {len(hands)}")

# Dangerous pattern: call >500 with confidence <0.60 (55-bust pattern)
danger_calls = [h for h in hands if h.get("action_taken") == "call" and h.get("amount", 0) > 500 and h.get("confidence", 1.0) < 0.60]
print(f"\nDANGEROUS CALLS (>500 chips, conf<0.60): {len(danger_calls)}")
for d in danger_calls[-5:]:
    print(f"  - {d.get('hand_id','?')[:25]} {d.get('street')}: call {d.get('amount')} conf={d.get('confidence')}")
    print(f"    reasoning: {d.get('reasoning','?')[:80]}")

# Check for low-confidence big calls more broadly
low_conf_calls = [h for h in hands if h.get("action_taken") == "call" and h.get("amount", 0) > 200 and h.get("confidence", 1.0) < 0.65]
print(f"\nLow-conf calls (>200, conf<0.65): {len(low_conf_calls)}")

# All-in with weak holdings
weak_jams = [h for h in hands if h.get("action_taken") in ("all_in", "call") and h.get("amount", 0) > 800 and h.get("confidence", 1.0) < 0.70]
print(f"\nWeak big bets/all-ins (>800, conf<0.70): {len(weak_jams)}")
for w in weak_jams[-3:]:
    print(f"  - {w.get('hand_id','?')[:25]} {w.get('street')}: {w.get('action_taken')} {w.get('amount')} conf={w.get('confidence')}")
    print(f"    cards: {w.get('hole_cards')} board: {w.get('board')}")
    print(f"    reasoning: {w.get('reasoning','?')[:90]}")

# Recent action timeline
print(f"\n=== LAST 10 HANDS TIMELINE ===")
for h in hands[-10:]:
    ts = h.get("timestamp","?")[11:19]
    print(f"  {ts} [{h.get('street')}] {h.get('action_taken'):8} {str(h.get('amount',0)):5}ch  conf={h.get('confidence','?')}  {str(h.get('hole_cards',[])):>6} | {h.get('reasoning','?')[:50]}")

# Stats summary
total_actions = len(hands)
folds = len([h for h in hands if h.get("action_taken") == "fold"])
calls = len([h for h in hands if h.get("action_taken") == "call"])
raises = len([h for h in hands if h.get("action_taken") in ("raise", "all_in")])
print(f"\n=== ACTION DISTRIBUTION ===")
print(f"Folds: {folds} ({100*folds/total_actions:.1f}%)")
print(f"Calls: {calls} ({100*calls/total_actions:.1f}%)")
print(f"Raises/All-in: {raises} ({100*raises/total_actions:.1f}%)")
