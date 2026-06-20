#!/usr/bin/env python3
import sys, random, traceback
sys.path.insert(0, ".")
from src.decision_engine import DecisionEngine
from src.strategy_profile import StrategyProfile
from scripts.sim_backtest import generate_scenario

profile = StrategyProfile("strategy_profile_pvp.yaml")
engine = DecisionEngine(profile=profile)

random.seed(3 * 31337 + 42)
sc = generate_scenario(3, profile_version="v1-pvp-tight-aggressive")

# Patch the jam-or-fold error to show full traceback
import src.decision_engine as de_module
_orig_err = de_module.logger.error
def _err(msg, *a, **kw):
    _orig_err(msg, *a, exc_info=True, **kw)
de_module.logger.error = _err

d = engine.decide(sc, sc.get("allowed_actions", []))
print(f"Result: {d.action} amount={d.amount} conf={d.confidence}")
