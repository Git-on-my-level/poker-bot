#!/usr/bin/env python3
"""V5-specific health checks for poker bot"""
import json, os
from collections import Counter
from datetime import date

today = date.today().strftime("%Y%m%d")
hand_log = f"/workspace/poker-bot/hand_logs/run_{today}.jsonl"

print("=== V5 REGRESSION CHECKS ===")
print(f"Date: {today}")
print(f"Hand log: {hand_log}")
print()

# 1. Dangerous call pattern: call >500 chips with confidence <0.60
print("--- DANGEROUS CALL PATTERN (call >500chips, conf <0.60) ---")
if os.path.exists(hand_log):
    dangers = []
    with open(hand_log) as f:
        for line in f:
            try:
                h = json.loads(line.strip())
                if h.get("action_taken") == "call" and h.get("amount", 0) > 500 and h.get("confidence", 1.0) < 0.60:
                    dangers.append({
                        "hand_id": h.get("hand_id"),
                        "amount": h.get("amount"),
                        "confidence": h.get("confidence"),
                        "reasoning": h.get("reasoning", "?")[:100],
                        "hole_cards": h.get("hole_cards"),
                    })
            except:
                pass
    if dangers:
        for d in dangers:
            print(f"  DANGER: {d['hand_id']} | call={d['amount']} conf={d['confidence']:.2f} | cards={d['hole_cards']} | {d['reasoning']}")
    else:
        print("  OK - No dangerous calls found")
else:
    print("  No hand log file")

# 2. Action distribution
print("\n--- ACTION DISTRIBUTION ---")
if os.path.exists(hand_log):
    actions = Counter()
    total = 0
    with open(hand_log) as f:
        for line in f:
            try:
                h = json.loads(line.strip())
                actions[h.get("action_taken", "unknown")] += 1
                total += 1
            except:
                pass
    print(f"  Total hands: {total}")
    for a, c in actions.most_common(10):
        pct = (c / max(total, 1)) * 100
        print(f"  {a}: {c} ({pct:.1f}%)")
    
    # Calculate approximate WTSD (we don't have showdown data directly, but can check)
    # Check for any high-confidence calls that might indicate loose play
    big_calls = sum(1 for _ in [])
    # Re-scan for call patterns
    calls_over_200 = 0
    total_calls = 0
    with open(hand_log) as f:
        for line in f:
            try:
                h = json.loads(line.strip())
                if h.get("action_taken") == "call":
                    total_calls += 1
                    if h.get("amount", 0) > 200:
                        calls_over_200 += 1
            except:
                pass
    print(f"\n  Total calls: {total_calls}, Calls >200 chips: {calls_over_200}")
else:
    print("  No hand log file")

# 3. Check strategy YAML for jam_width_modifier
print("\n--- JAM_WIDTH_MODIFIER CHECK ---")
import glob
yaml_files = glob.glob("/workspace/poker-bot/config/**/*.yaml", recursive=True) + glob.glob("/workspace/poker-bot/*.yaml")
jam_found = False
for yf in yaml_files:
    try:
        with open(yf) as f:
            content = f.read()
            if "jam_width" in content.lower():
                jam_found = True
                for line in content.split("\n"):
                    if "jam_width" in line.lower():
                        print(f"  [{yf}] {line.strip()}")
    except:
        pass
if not jam_found:
    print("  OK - No jam_width_modifier found (or using defaults)")

print("\n=== V5 CHECKS COMPLETE ===")
