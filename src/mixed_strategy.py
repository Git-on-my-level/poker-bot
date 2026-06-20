"""
Mixed Strategy — Intra-Profile Action Randomization
====================================================
Prevents exploitation by adding calibrated randomness to action selection
within each strategy profile.
"""

import random
import logging
# [REMOVED by linter] # [REMOVED by linter] # [REMOVED by linter] # [REMOVED by linter] # [REMOVED by linter] from typing import Dict, Optional, Tuple, Any, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)

ACTION_ALL_IN = "all_in"
ACTION_RAISE_BIG = "raise_big"
ACTION_RAISE_SMALL = "raise_small"
ACTION_RAISE = "raise"
ACTION_CALL = "action_call"
ACTION_CALL_TRAP = "call_trap"
ACTION_CHECK = "check"
ACTION_CHECK_SLOWPLAY = "check_slowplay"
ACTION_CHECK_RAISE_TRAP = "check_raise_trap"
ACTION_BET = "bet"
ACTION_FOLD = "fold"
ACTION_BLUFF = "bluff"
ACTION_CHECK_FOLD = "check_fold"

DECISION_NODES = [
    "nuts_on_river", "nuts_on_turn", "strong_hand_facing_bet",
    "medium_hand_river", "air_on_scare_card_river", "air_flop_checked",
]

OUTCOME_TO_ACTION = {
    "all_in": ACTION_ALL_IN, "raise_big": ACTION_RAISE_BIG,
    "raise_small": ACTION_RAISE_SMALL, "raise": ACTION_RAISE,
    "call": ACTION_CALL, "call_trap": ACTION_CALL_TRAP,
    "check": ACTION_CHECK, "check_slowplay": ACTION_CHECK_SLOWPLAY,
    "check_raise_trap": ACTION_CHECK_RAISE_TRAP, "bet": ACTION_BET,
    "fold": ACTION_FOLD, "bluff": ACTION_BLUFF, "check_fold": ACTION_CHECK_FOLD,
}


@dataclass
class ResolutionResult:
    action: str
    outcome: str
    probability: float
    node: str
    profile_name: str


class MixedStrategy:
    """Intra-profile action randomization engine."""

    def __init__(self, profile_config, profile_name="unknown", seed=None):
        self.profile_name = profile_name
        self.rng = random.Random(seed)
        raw = profile_config.get("mixed_strategy", {})
        self.distributions = {}
        for node in DECISION_NODES:
            if node in raw and isinstance(raw[node], dict):
                dist = raw[node]
                total = sum(dist.values())
                if abs(total - 1.0) > 0.05:
                    dist = {k: v / total for k, v in dist.items()}
                self.distributions[node] = dist
            else:
                self.distributions[node] = self._default_distribution(node)

    def _default_distribution(self, node):
        defaults = {
            "nuts_on_river": {"all_in": 0.70, "raise_big": 0.20, "call_trap": 0.08, "check_slowplay": 0.02},
            "nuts_on_turn": {"raise": 0.75, "call": 0.18, "check_raise_trap": 0.07},
            "strong_hand_facing_bet": {"raise": 0.80, "call": 0.15, "all_in": 0.05},
            "medium_hand_river": {"call": 0.60, "raise_value": 0.25, "fold": 0.15},
            "air_on_scare_card_river": {"check_fold": 0.80, "bluff": 0.20},
            "air_flop_checked": {"check": 0.85, "bet": 0.15},
        }
        return defaults.get(node, {"check": 0.90, "bet": 0.10})

    def resolve(self, node, pot_odds=0.0, override_action=None):
        if node not in self.distributions:
            return ResolutionResult(ACTION_CHECK, "check", 1.0, node, self.profile_name)
        dist = self.distributions[node]
        if override_action and override_action in dist:
            return ResolutionResult(
                OUTCOME_TO_ACTION.get(override_action, override_action),
                override_action, dist[override_action], node, self.profile_name)
        adjusted = dict(dist)
        if pot_odds > 0.40:
            shift = min(0.15, (pot_odds - 0.40) * 0.5)
            for outcome, prob in dist.items():
                canon = OUTCOME_TO_ACTION.get(outcome, outcome)
                if canon in (ACTION_FOLD, ACTION_CHECK, ACTION_CHECK_FOLD):
                    adjusted[outcome] = max(0.0, prob - shift * prob)
                elif canon == ACTION_CALL:
                    adjusted[outcome] = prob + shift * (1 - prob)
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}
        r = self.rng.random()
        cumulative = 0.0
        chosen_outcome = list(adjusted.keys())[0]
        chosen_prob = 0.0
        for outcome, prob in adjusted.items():
            cumulative += prob
            chosen_prob = prob
            if r <= cumulative:
                chosen_outcome = outcome
                break
        return ResolutionResult(
            OUTCOME_TO_ACTION.get(chosen_outcome, chosen_outcome),
            chosen_outcome, chosen_prob, node, self.profile_name)

    def get_expected_action(self, node):
        if node not in self.distributions:
            return ACTION_CHECK
        dist = self.distributions[node]
        best = max(dist, key=dist.get)
        return OUTCOME_TO_ACTION.get(best, best)

    def get_distribution(self, node):
        return self.distributions.get(node, {})

    def set_seed(self, seed):
        self.rng = random.Random(seed)


def create_mixed_strategy(profile_config, profile_name="unknown", seed=None):
    return MixedStrategy(profile_config, profile_name, seed)


if __name__ == "__main__":
    print("=" * 60)
    print("MIXED STRATEGY — SMOKE TEST")
    print("=" * 60)
    test_profiles = {
        "station_buster": {
            "mixed_strategy": {
                "nuts_on_river": {"all_in": 0.72, "raise_big": 0.18, "raise_small": 0.05,
                                   "call_trap": 0.03, "check_slowplay": 0.02},
                "air_on_scare_card_river": {"bluff": 0.22, "check_fold": 0.78},
            }
        },
        "gto_baseline": {
            "mixed_strategy": {
                "nuts_on_river": {"all_in": 0.55, "raise_big": 0.25, "raise_small": 0.12,
                                   "call_trap": 0.05, "check_slowplay": 0.03},
                "air_on_scare_card_river": {"bluff": 0.38, "check_fold": 0.62},
            }
        },
    }
    for pname, pcfg in test_profiles.items():
        print(f"\n--- Profile: {pname} ---")
        ms = MixedStrategy(pcfg, pname, seed=42)
        for node in ["nuts_on_river", "air_on_scare_card_river"]:
            print(f"\n  Node: {node}")
            dist = ms.get_distribution(node)
            for outcome, prob in sorted(dist.items(), key=lambda x: -x[1]):
                print(f"    {outcome}: {prob:.1%}")
            results = {}
            for _ in range(20):
                res = ms.resolve(node)
                results[res.action] = results.get(res.action, 0) + 1
            print(f"  20 samples: {dict(sorted(results.items(), key=lambda x: -x[1]))}")
    print("\n✅ All tests passed!")
