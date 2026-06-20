"""Debug backtest simulate function directly."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")

be = __import__("scripts.backtest_engine", fromlist=["load_historical_decisions", "simulate_preflop_decision"])
from src.strategy_profile import StrategyProfile

profile = StrategyProfile("strategy_profile_pvp.yaml")

decisions = be.load_historical_decisions(10)
print(f"Loaded {len(decisions)} decisions")
for i, d in enumerate(decisions):
    street = d.get("street", "?")
    old_action = d.get("action_taken", "?")
    hole = d.get("hole_cards", [])
    hole_str = "".join(hole)
    new_action, reason = be.simulate_preflop_decision(d, profile)
    if new_action == old_action:
        icon = "SAME"
    elif new_action:
        icon = "CHG"
    else:
        icon = "ERR"
    print(f"  [{i}] {street:8s} {hole_str:6s} old={old_action:6s} new={str(new_action):6s} {icon} | {(reason or '')[:50]}")
