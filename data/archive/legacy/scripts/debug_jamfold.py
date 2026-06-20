#!/usr/bin/env python3
"""Debug: find what's causing jam_or_fold errors."""
import sys, random, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.decision_engine import DecisionEngine
from src.strategy_profile import StrategyProfile
from scripts.sim_backtest import generate_scenario

profile = StrategyProfile('strategy_profile_pvp.yaml')
engine = DecisionEngine(profile=profile)

count = 0
for i in range(500):
    random.seed(i * 31337 + 42)
    sc = generate_scenario(i, profile_version='v1-pvp-tight-aggressive')
    try:
        d = engine.decide(sc, sc.get('allowed_actions', []))
    except Exception:
        pass  # These are all caught internally

# Just grep the log output for jam-or-fold failures with real error details
# Let's run one specific scenario that we know fails
import logging
logging.basicConfig(level=logging.DEBUG)

# Try scenario 3 (tiny stack, should trigger jam-or-fold)
random.seed(3 * 31337 + 42)
sc = generate_scenario(3, profile_version='v1-pvp-tight-aggressive')
print(f"Scenario 3: street={sc['street']} stack={sc['my_stack']} pot={sc['pot']} "
      f"hole={sc['hole_cards']} board={sc['board']}")
try:
    d = engine.decide(sc, sc.get('allowed_actions', []))
    print(f"  → {d.action} amount={d.amount} conf={d.confidence} reason={d.reasoning[:80]}")
except Exception as e:
    print(f"  ERROR: {type(e).__name__}: {e}")
