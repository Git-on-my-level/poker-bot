#!/usr/bin/env python3
"""
Iteration Engine — Profile Picker
===================================
Reads the Bayesian bandit state and recommends which strategy profile
to use for the next iteration's agent.

This is called by iter_register.py before creating a new agent.
Output is machine-readable JSON for consumption by the registration pipeline.

Usage:
    python3 scripts/iter_profile_picker.py
    → {"profile": "station_buster", "weight": 0.4046, "reason": "highest bandit weight", ...}
    
    python3 scripts/iter_profile_picker.py --explore
    → {"profile": "lag_exploiter", "weight": 0.0544, "reason": "epsilon-greedy exploration"}
"""

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_ROOT / ".profile-selector-state.json"
TRACKING_FILE = PROJECT_ROOT / ".iteration-tracking.json"

PROFILES = [
    "station_buster",
    "gto_baseline",
    "lag_exploiter",
    "jam_or_fold",
    "small_ball",
    "counter_punch",
]

PROFILE_DESCRIPTIONS = {
    "station_buster": "Jam nuts, check-call vs stations (VPIP 97%, AF 0.7)",
    "gto_baseline": "Balanced GTO-style play (VPIP 75%, AF 1.5)",
    "lag_exploiter": "Aggressive barreling vs tight fields (VPIP 55%, AF 2.8)",
    "jam_or_fold": "Binary jam-or-fold style (VPIP 42%, AF 4.0)",
    "small_ball": "Small bets, wide ranges, pot control (VPIP 80%, AF 0.9)",
    "counter_punch": "Trap + induce vs maniacs/LAGs (VPIP 65%, AF 1.2)",
}


def load_bandit_state() -> dict:
    """Load current bandit state from JSON."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (json.JSONDecodeError, KeyError):
            pass
    # Return default uniform state
    return {p: {"alpha": 2.0, "beta": 8.0, "hands": 0} for p in PROFILES}


def pick_profile(explore: bool = False, seed: int | None = None) -> dict:
    """
    Pick a profile for the next iteration using Thompson Sampling.
    
    Args:
        explore: If True, force epsilon-greedy random pick regardless of weights
        seed: RNG seed for reproducibility
    
    Returns:
        Dict with keys: profile, weight, reason, all_weights, exploration
    """
    rng = random.Random(seed)
    state = load_bandit_state()
    
    # Thompson Sampling: draw from each Beta posterior
    samples = {}
    for p in PROFILES:
        s = state.get(p, {})
        alpha = s.get("alpha", 2.0)
        beta = s.get("beta", 8.0)
        samples[p] = rng.betavariate(alpha, beta)
    
    # Normalize to weights
    total = sum(samples.values())
    weights = {p: s / total for p, s in samples.items()}
    
    # Epsilon-greedy override
    EPSILON = 0.15
    if explore or rng.random() < EPSILON:
        chosen = rng.choice(PROFILES)
        reason = "epsilon-greedy exploration" if not explore else "forced exploration"
        is_exploration = True
    else:
        chosen = max(weights, key=weights.get)
        reason = f"highest bandit weight ({weights[chosen]:.4f})"
        is_exploration = False
    
    return {
        "profile": chosen,
        "weight": round(weights[chosen], 4),
        "reason": reason,
        "all_weights": {k: round(v, 4) for k, v in sorted(weights.items(), key=lambda x: -x[1])},
        "exploration": is_exploration,
        "description": PROFILE_DESCRIPTIONS.get(chosen, ""),
        "bandit_samples": {k: round(v, 4) for k, v in sorted(samples.items(), key=lambda x: -x[1])},
        "hands_per_profile": {p: state.get(p, {}).get("hands", 0) for p in PROFILES},
    }


def main():
    explore = "--explore" in sys.argv or "-e" in sys.argv
    result = pick_profile(explore=explore)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
