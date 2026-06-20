"""Debug backtest simulation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preflop import decide as preflop_decide
from src.preflop import Position, PotState, ActionType
from src.strategy_profile import StrategyProfile

# Load profile
profile = StrategyProfile("strategy_profile_pvp.yaml")

# Load a few decisions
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
                if len(decisions) >= 10:
                    break
        except:
            pass

print(f"Testing {len(decisions)} decisions:\n")
for i, entry in enumerate(decisions):
    hole = entry.get("hole_cards", [])
    street = entry.get("street", "?")
    old_action = entry.get("action_taken", "?")
    pos_str = entry.get("position", "BTN")
    pot = float(entry.get("pot", 0))
    to_call = float(entry.get("to_call", 0))
    stack = float(entry.get("my_stack", 100))

    print(f"[{i}] {''.join(hole):6s} {street:8s} old={old_action:6s} pos={pos_str:4s} pot={pot:.1f} call={to_call:.1f} stack={stack:.0f}")

    if street == "preflop":
        try:
            hand_notation = "".join(hole)
            position = Position[pos_str.upper()]

            if to_call > 0:
                if to_call > pot * 0.6:
                    pot_state = PotState.FACING_3BET
                else:
                    pot_state = PotState.FACING_RAISE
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
            action_map = {
                ActionType.RAISE: "raise",
                ActionType.CALL: "call",
                ActionType.CHECK: "check",
                ActionType.FOLD: "fold",
            }
            new_action = action_map.get(result.action, str(result.action))
            match = "✅" if new_action == old_action else "❌ CHANGED"
            print(f"     → new={new_action:6s} {match} | {result.reasoning[:60]}")
        except Exception as e:
            print(f"     → ERROR: {e}")
    else:
        print(f"     → (postflop - skipping for now)")
