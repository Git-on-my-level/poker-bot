"""Debug backtest with fixed hand notation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preflop import decide as preflop_decide
from src.preflop import Position, PotState, ActionType
from src.strategy_profile import StrategyProfile

profile = StrategyProfile("strategy_profile_pvp.yaml")

log_files = sorted(Path("hand_logs").glob("run_*.jsonl"), reverse=True)
decisions = []
with open(log_files[0]) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
            if entry.get("table_id", "").startswith("cmq"):
                decisions.append(entry)
                if len(decisions) >= 15:
                    break
        except:
            pass

print(f"Testing {len(decisions)} preflop decisions:\n")
for i, entry in enumerate(decisions):
    hole = entry.get("hole_cards", [])
    street = entry.get("street", "?")
    old_action = entry.get("action_taken", "?")

    if street != "preflop":
        continue

    pos_str = entry.get("position", "BTN")
    pot = float(entry.get("pot", 0))
    to_call = float(entry.get("to_call", 0))
    stack = float(entry.get("my_stack", 100))

    # Convert to canonical notation: AKs, 72o, TT
    if len(hole) >= 2:
        r1 = hole[0][0]
        s1 = hole[0][1] if len(hole[0]) > 1 else ""
        r2 = hole[1][0]
        s2 = hole[1][1] if len(hole[1]) > 1 else ""
        ranks = "23456789TJQKA"
        try:
            if ranks.index(r1) < ranks.index(r2):
                r1, r2 = r2, r1
                s1, s2 = s2, s1
        except ValueError:
            pass
        suited = (s1 == s2 and s1 != "")
        if r1 == r2:
            hand_notation = r1 + r2
        else:
            hand_notation = r1 + r2 + ("s" if suited else "o")
    else:
        hand_notation = ""

    print(f"[{i}] {hand_notation:6s} (cards={hole}) old={old_action:6s} pos={pos_str:4s} pot={pot:.1f} call={to_call:.1f}")

    try:
        position = Position[pos_str.upper()]
        if to_call > 0:
            pot_state = PotState.FACING_RAISE if to_call <= pot * 0.6 else PotState.FACING_3BET
        elif pot <= 1.5:
            pot_state = PotState.UNOPENED
        else:
            pot_state = PotState.UNOPENED

        result = preflop_decide(
            hand_notation=hand_notation,
            position=position,
            pot_state=pot_state,
            big_blinds=stack,
            profile=profile._data if hasattr(profile, '_data') else profile,
        )
        amap = {"RAISE": "raise", "CALL": "call", "CHECK": "check", "FOLD": "fold"}
        new_action = amap.get(result.action.name, str(result.action))
        match = "✅ SAME" if new_action == old_action else "❌ CHANGED"
        print(f"     → new={new_action:6s} {match} | {result.reasoning[:70]}")
    except Exception as e:
        print(f"     → ERROR: {type(e).__name__}: {e}")
