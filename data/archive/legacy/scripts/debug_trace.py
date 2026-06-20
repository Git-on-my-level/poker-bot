"""Debug backtest with full traceback."""
import json, sys, traceback
from pathlib import Path
sys.path.insert(0, ".")

be = __import__("scripts.backtest_engine", fromlist=["load_historical_decisions", "simulate_preflop_decision"])
from src.strategy_profile import StrategyProfile
from src.preflop import decide as preflop_decide
from src.preflop import Position, PotState

profile = StrategyProfile("strategy_profile_pvp.yaml")

# Load 1 preflop decision and trace through manually
decisions = be.load_historical_decisions(5)
for i, d in enumerate(decisions):
    if d.get("street") != "preflop":
        continue
    hole = d.get("hole_cards", [])
    pos_str = d.get("position", "BTN")
    pot = float(d.get("pot", 0))
    to_call = float(d.get("to_call", 0))
    stack = float(d.get("my_stack", 100))

    # Build notation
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
    suited = s1 == s2 and s1 != ""
    hn = (r1 + r2) if r1 == r2 else (r1 + r2 + ("s" if suited else "o"))

    position = Position[pos_str.upper()]
    if to_call > 0:
        ps = PotState.FACING_3BET if to_call > pot * 0.6 else PotState.FACING_RAISE
    else:
        ps = PotState.UNOPENED

    print(f"Testing: {hn} {pos_str} {ps.name} stack={stack}")
    try:
        result = preflop_decide(hn, position, ps, stack, profile=profile)
        print(f"  Result: action={result.action} name={result.action.name} type={type(result.action)}")
        print(f"  Reason: {result.reasoning[:80]}")
    except Exception as e:
        print(f"  EXCEPTION: {type(e).__name__}: {e}")
        traceback.print_exc()
    break
