"""Get full traceback for one backtest decision."""
import json, sys, traceback
from pathlib import Path
sys.path.insert(0, ".")

from scripts.backtest_engine import simulate_preflop_decision, load_historical_decisions
from src.strategy_profile import StrategyProfile

profile = StrategyProfile("strategy_profile_pvp.yaml")
decisions = load_historical_decisions(3)

# Find a preflop decision
for d in decisions:
    if d.get("street") == "preflop":
        hole = d.get("hole_cards", [])
        old = d.get("action_taken", "?")
        print(f"Decision: {''.join(hole)} {d.get('street')} old={old}")
        try:
            new_action, reason = simulate_preflop_decision(d, profile)
            print(f"Result: {new_action} | {reason[:200]}")
        except Exception as e:
            print(f"Outer exception: {e}")
            traceback.print_exc()
        break
