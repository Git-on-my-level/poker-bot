#!/usr/bin/env python3
"""Debug: get full traceback on jam_or_fold error."""
import sys, random, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.decision_engine import DecisionEngine
from src.strategy_profile import StrategyProfile
from scripts.sim_backtest import generate_scenario

profile = StrategyProfile('strategy_profile_pvp.yaml')

# Patch the error handler to show full traceback
original_decide = DecisionEngine.decide

def debug_decide(self, table_state, allowed_actions):
    try:
        return original_decide(self, table_state, allowed_actions)
    except Exception:
        raise

DecisionEngine.decide = debug_decide
engine = DecisionEngine(profile=profile)

# Run scenario 3 which we know triggers it
random.seed(3 * 31337 + 42)
sc = generate_scenario(3, profile_version='v1-pvp-tight-aggressive')
print(f"Scenario 3: street={sc['street']} stack={sc['my_stack']} pot={sc['pot']} "
      f"hole={sc['hole_cards']} board={sc['board']}")

# Temporarily enable exc_info on the jam-or-fold error handler
import src.decision_engine as de
orig_log_error = de.logger.error

def verbose_error(msg, *args, **kwargs):
    if 'Jam-or-fold' in str(msg):
        kwargs['exc_info'] = True
    orig_log_error(msg, *args, **kwargs)

de.logger.error = verbose_error

d = engine.decide(sc, sc.get('allowed_actions', []))
print(f"  → {d.action} amount={d.amount} conf={d.confidence}")
