"""Adaptation pipeline — self-improvement loop for the poker bot.

Submodules:
- drift_detector: Score drift monitoring over rolling windows
- param_sweeper: A/B test variant config generation
"""

from src.adaptation.drift_detector import DriftDetector, DriftAlert
from src.adaptation.param_sweeper import ParamSweeper, SweepConfig
