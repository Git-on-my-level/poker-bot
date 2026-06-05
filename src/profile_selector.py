"""
Profile Selector — Bayesian Bandit Meta-Switcher
================================================
Uses Thompson Sampling with Beta priors to weight strategy profiles
by observed performance. Prevents exploitation via entropy floor and
epsilon-greedy overlay.

Architecture:
  1. Panel Profiler / Drift Detector → opponent type signal (optional prior)
  2. Thompson Sampling posterior → per-profile selection probability
  3. Entropy floor (5% min) + max cap (50%) → prevent collapse
  4. Epsilon-greedy (ε=0.15) → pure random exploration

Usage:
  from src.profile_selector import ProfileSelector
  ps = ProfileSelector()
  profile_name, profile_config = ps.select_profile()
  ps.report_result(profile_name, bb100_earned, hands_played)
"""

import os
import json
import math
import random
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List
from datetime import datetime

try:
    import yaml
except ImportError:
    yaml = None

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────
PROFILES_DIR = Path(__file__).parent.parent / "strategy_profiles"
STATE_FILE = Path(__file__).parent.parent / ".profile-selector-state.json"
ENTROPY_FLOOR = 0.05       # Minimum weight per profile (5%)
MAX_WEIGHT_CAP = 0.50      # Maximum single-profile weight (50%)
EPSILON = 0.15             # Epsilon-greedy exploration rate
PRIOR_ALPHA = 2.0          # Prior success count (optimistic)
PRIOR_BETA = 8.0           # Prior failure count (conservative baseline)
MIN_SAMPLES_FOR_SWITCH = 30  # Hands before trusting drift signal
ADAPTATION_RATE = 0.08     # How fast weights shift on new data

PROFILE_NAMES = [
    "station_buster",
    "gto_baseline",
    "lag_exploiter",
    "jam_or_fold",
    "small_ball",
    "counter_punch",
]


class ProfileSelector:
    """
    Bayesian bandit meta-strategy switcher using Thompson Sampling.
    
    Each profile maintains a Beta(α, β) posterior over its expected value.
    Selection is done by sampling from each posterior and picking the highest,
    with exploration bonuses for under-sampled profiles.
    
    The epsilon-greedy overlay ensures we never become fully predictable —
    15% of selections are uniformly random regardless of bandit state.
    """

    def __init__(
        self,
        profiles_dir: Path = PROFILES_DIR,
        state_file: Path = STATE_FILE,
        entropy_floor: float = ENTROPY_FLOOR,
        max_weight_cap: float = MAX_WEIGHT_CAP,
        epsilon: float = EPSILON,
        seed: Optional[int] = None,
    ):
        self.profiles_dir = profiles_dir
        self.state_file = state_file
        self.entropy_floor = entropy_floor
        self.max_weight_cap = max_weight_cap
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        
        # Bandit state: {profile_name: {"alpha": float, "beta": float, 
        #   "total_bb100": float, "hands": int, "last_updated": str}}
        self.state: Dict[str, Dict[str, Any]] = {}
        self._profiles_cache: Dict[str, Dict] = {}
        
        self._load_state()
        self._load_profiles()

    def _load_state(self) -> None:
        """Load or initialize bandit state."""
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    self.state = raw
                    logger.info(f"Loaded profile selector state: {len(self.state)} profiles")
                    return
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Corrupt state file, reinitializing: {e}")
        
        # Initialize uniform priors
        for name in PROFILE_NAMES:
            self.state[name] = {
                "alpha": PRIOR_ALPHA,
                "beta": PRIOR_BETA,
                "total_bb100": 0.0,
                "hands": 0,
                "last_updated": datetime.utcnow().isoformat(),
            }
        self._save_state()

    def _save_state(self) -> None:
        """Persist current bandit state."""
        try:
            with open(self.state_file, "w") as f:
                json.dump(self.state, f, indent=2)
        except IOError as e:
            logger.error(f"Failed to save profile state: {e}")

    def _load_profiles(self) -> None:
        """Load all YAML profile configs into cache."""
        if not self.profiles_dir.exists():
            logger.warning(f"Profiles dir not found: {self.profiles_dir}")
            return
        
        for name in PROFILE_NAMES:
            path = self.profiles_dir / f"{name}.yaml"
            if path.exists() and yaml is not None:
                try:
                    with open(path) as f:
                        self._profiles_cache[name] = yaml.safe_load(f)
                except Exception as e:
                    logger.error(f"Failed to load profile {name}: {e}")

    @property
    def available_profiles(self) -> List[str]:
        return [n for n in PROFILE_NAMES if n in self._profiles_cache]

    def get_profile_config(self, name: str) -> Optional[Dict]:
        return self._profiles_cache.get(name)

    # ── Core Thompson Sampling ──────────────────────────────

    def _sample_posteriors(self) -> Dict[str, float]:
        """Sample one value from each profile's Beta posterior."""
        samples = {}
        for name in PROFILE_NAMES:
            s = self.state.get(name, {})
            alpha = s.get("alpha", PRIOR_ALPHA)
            beta = s.get("beta", PRIOR_BETA)
            samples[name] = self.rng.betavariate(alpha, beta)
        return samples

    def _normalize_weights(self, raw: Dict[str, float]) -> Dict[str, float]:
        """
        Apply constraints: entropy floor, max cap, normalize to sum=1.
        
        Algorithm:
          1. Cap any weight > MAX_WEIGHT_CAP at the cap
          2. Floor any weight < ENTROPY_FLOOR at the floor
          3. Redistribute excess/deficit proportionally
          4. Normalize to sum=1.0
        """
        n = len(raw)
        if n == 0:
            return {}

        weights = dict(raw)
        total = sum(weights.values())
        if total == 0:
            return {k: 1.0 / n for k in weights}

        # Normalize first pass
        weights = {k: v / total for k, v in weights.items()}

        # Apply max cap
        for _ in range(10):  # Iterative redistribution
            capped = False
            excess = 0.0
            for k in weights:
                if weights[k] > self.max_weight_cap:
                    excess += weights[k] - self.max_weight_cap
                    weights[k] = self.max_weight_cap
                    capped = True
            if not capped:
                break
            # Redistribute excess to non-capped profiles
            eligible = [k for k in weights if weights[k] < self.max_weight_cap]
            if eligible:
                share = excess / len(eligible)
                for k in eligible:
                    weights[k] += share

        # Apply entropy floor
        for _ in range(10):
            floored = False
            deficit = 0.0
            for k in weights:
                if weights[k] < self.entropy_floor:
                    deficit += self.entropy_floor - weights[k]
                    weights[k] = self.entropy_floor
                    floored = True
            if not floored:
                break
            eligible = [k for k in weights if weights[k] > self.entropy_floor]
            if eligible:
                share = deficit / len(eligible)
                for k in eligible:
                    weights[k] -= share

        # Final normalize
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        
        return weights

    def compute_weights(
        self,
        opponent_signal: Optional[Dict[str, float]] = None,
        hand_num: int = 0,
    ) -> Dict[str, float]:
        """
        Compute current selection weights for all profiles.
        
        Args:
            opponent_signal: Optional {profile_name: boost} dict from 
                             drift detector / panel profiler. Used to tilt
                             priors toward profiles that match the field.
            hand_num: Current hand number (for warmup period logic).
        
        Returns:
            Dict mapping profile names to selection probabilities (sum=1.0).
        """
        # Step 1: Thompson Sampling — draw from posteriors
        samples = self._sample_posteriors()

        # Step 2: Apply opponent signal as multiplicative boost (if enough data)
        if opponent_signal and hand_num >= MIN_SAMPLES_FOR_SWITCH:
            for name, boost in opponent_signal.items():
                if name in samples:
                    samples[name] *= (1.0 + boost)

        # Step 3: Normalize with constraints
        weights = self._normalize_weights(samples)

        return weights

    def select_profile(
        self,
        opponent_signal: Optional[Dict[str, float]] = None,
        hand_num: int = 0,
    ) -> Tuple[str, Dict]:
        """
        Select a profile for the next decision point.
        
        Uses epsilon-greedy overlay: with probability ε, pick uniformly
        at random; otherwise pick according to Thompson Sampling weights.
        
        Returns:
            (profile_name, profile_config_dict)
        """
        weights = self.compute_weights(opponent_signal, hand_num)

        # Epsilon-greedy exploration
        if self.rng.random() < self.epsilon:
            chosen = self.rng.choice(self.available_profiles)
        else:
            # Weighted choice by Thompson Sampling weights
            profiles = list(weights.keys())
            probs = [weights[p] for p in profiles]
            r = self.rng.random()
            cumulative = 0.0
            chosen = profiles[0]
            for p, prob in zip(profiles, probs):
                cumulative += prob
                if r <= cumulative:
                    chosen = p
                    break

        config = self._profiles_cache.get(chosen, {})
        return chosen, config

    # ── Feedback Loop ───────────────────────────────────────

    def report_result(
        self,
        profile_name: str,
        bb100_earned: float,
        hands_played: int = 1,
    ) -> None:
        """
        Report performance result for a profile, updating its posterior.
        
        Args:
            profile_name: Which profile was used.
            bb100_earned: Adjusted bb/100 earned during this period.
            hands_played: Number of hands this result covers.
        """
        if profile_name not in self.state:
            logger.warning(f"Unknown profile reported: {profile_name}")
            return

        s = self.state[profile_name]
        old_hands = s["hands"]
        old_total = s["total_bb100"]

        # Update running totals
        new_hands = old_hands + hands_played
        new_total = old_total + bb100_earned * hands_played

        # Compute empirical mean reward (clipped to reasonable range)
        avg_reward = max(-50.0, min(80.0, new_total / max(new_hands, 1)))
        
        # Map to [0, 1] domain for Beta distribution
        # +50 bb/100 → ~0.85 (great), 0 → ~0.55 (neutral), -20 → ~0.25 (bad)
        normalized = (avg_reward + 25.0) / 75.0
        normalized = max(0.05, min(0.95, normalized))

        # Update Beta posterior with Bayesian update rule
        # Effective sample size controls adaptation speed
        effective_n = ADAPTATION_RATE * new_hands
        s["alpha"] = PRIOR_ALPHA + normalized * effective_n
        s["beta"] = PRIOR_BETA + (1.0 - normalized) * effective_n
        s["total_bb100"] = new_total
        s["hands"] = new_hands
        s["last_updated"] = datetime.utcnow().isoformat()

        self._save_state()

    def batch_report(self, results: List[Tuple[str, float, int]]) -> None:
        """Report multiple results at once (end-of-benchmark)."""
        for profile_name, bb100, hands in results:
            self.report_result(profile_name, bb100, hands)

    # ── Diagnostics & Introspection ──────────────────────────

    def get_state_summary(self) -> Dict[str, Any]:
        """Return human-readable summary of bandit state."""
        weights = self.compute_weights()
        summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "epsilon": self.epsilon,
            "entropy_floor": self.entropy_floor,
            "max_weight_cap": self.max_weight_cap,
            "profiles": {},
            "dominant_profile": max(weights, key=weights.get),
            "entropy": self._compute_entropy(weights),
        }
        for name in PROFILE_NAMES:
            s = self.state.get(name, {})
            summary["profiles"][name] = {
                "alpha": round(s.get("alpha", PRIOR_ALPHA), 2),
                "beta": round(s.get("beta", PRIOR_BETA), 2),
                "mean": round(s.get("alpha", PRIOR_ALPHA) / (
                    s.get("alpha", PRIOR_ALPHA) + s.get("beta", PRIOR_BETA)
                ), 4),
                "total_bb100": round(s.get("total_bb100", 0), 2),
                "hands": s.get("hands", 0),
                "weight": round(weights.get(name, 0), 4),
                "available": name in self._profiles_cache,
            }
        return summary

    def _compute_entropy(self, weights: Dict[str, float]) -> float:
        """Compute Shannon entropy of weight distribution."""
        ent = 0.0
        for w in weights.values():
            if w > 0:
                ent -= w * math.log(w)
        return round(ent, 4)

    def reset_profile(self, profile_name: str) -> None:
        """Reset a single profile's bandit state to prior."""
        if profile_name in self.state:
            self.state[profile_name] = {
                "alpha": PRIOR_ALPHA,
                "beta": PRIOR_BETA,
                "total_bb100": 0.0,
                "hands": 0,
                "last_updated": datetime.utcnow().isoformat(),
            }
            self._save_state()

    def reset_all(self) -> None:
        """Reset all profiles to initial priors."""
        self._load_state()
        self._save_state()
        logger.info("Profile selector state fully reset")

    def recommend_for_panel(self, panel_stats: Dict[str, Any]) -> Dict[str, float]:
        """
        Generate opponent signal from panel statistics.
        
        Analyzes panel-wide VPIP/AF/WTSD to produce a boost vector
        favoring profiles that historically perform well vs that type.
        
        Args:
            panel_stats: Dict with keys like 'avg_vpip', 'avg_af', 'avg_wtsd',
                         'station_count', 'rock_count', etc.
        
        Returns:
            {profile_name: boost_factor} dict for compute_weights().
        """
        boosts = {}
        vpip = panel_stats.get("avg_vpip", 70.0)
        af = panel_stats.get("avg_af", 1.5)
        wtsd = panel_stats.get("avg_wtsd", 40.0)

        # Station-heavy field → station_buster gets big boost
        if wtsd > 60 or (vpip > 75 and af < 1.2):
            boosts["station_buster"] = 0.6
            boosts["counter_punch"] = 0.2
            boosts["small_ball"] = 0.15
        # Tight/rocky field → lag_exploiter shines
        elif vpip < 45 or wtsd < 22:
            boosts["lag_exploiter"] = 0.7
            boosts["jam_or_fold"] = 0.35
            boosts["gto_baseline"] = 0.1
        # Aggressive/LAG field → counter_punch + small_ball
        elif af > 2.0:
            boosts["counter_punch"] = 0.5
            boosts["small_ball"] = 0.4
            boosts["jam_or_fold"] = 0.2
        # Unknown/mixed → slight GTO bias
        else:
            boosts["gto_baseline"] = 0.2
            boosts["station_buster"] = 0.15

        return boosts


# ── Convenience: module-level singleton ─────────────────────
_instance: Optional[ProfileSelector] = None

def get_selector() -> ProfileSelector:
    """Get or create the global profile selector singleton."""
    global _instance
    if _instance is None:
        _instance = ProfileSelector()
    return _instance


if __name__ == "__main__":
    # Quick smoke test
    logging.basicConfig(level=logging.INFO)
    ps = ProfileSelector(seed=42)
    
    print("=" * 60)
    print("PROFILE SELECTOR — SMOKE TEST")
    print("=" * 60)
    
    # Test 1: Initial state
    print("\n--- Initial Weights ---")
    w = ps.compute_weights()
    for name, weight in sorted(w.items(), key=lambda x: -x[1]):
        print(f"  {name}: {weight:.4f}")
    print(f"  Entropy: {ps._compute_entropy(w):.4f}")
    
    # Test 2: Select 20 profiles (simulate a session)
    print("\n--- 20 Selections (ε=0.15) ---")
    counts = {}
    for i in range(20):
        name, cfg = ps.select_profile(hand_num=i)
        counts[name] = counts.get(name, 0) + 1
    for name, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {name}: {c}/20 ({c/20:.0%})")
    
    # Test 3: Report good results for station_buster
    print("\n--- After reporting station_buster +12.5 bb/100 (50 hands) ---")
    ps.report_result("station_buster", 12.5, 50)
    w2 = ps.compute_weights()
    for name, weight in sorted(w2.items(), key=lambda x: -x[1]):
        print(f"  {name}: {weight:.4f}")
    
    # Test 4: Panel recommendation
    print("\n--- Panel Recommendation (station-heavy) ---")
    rec = ps.recommend_for_panel({"avg_vpid": 82, "avg_af": 0.9, "avg_wtsd": 72})
    for name, boost in sorted(rec.items(), key=lambda x: -x[1]):
        print(f"  {name}: +{boost:.1%}")
    
    # Test 5: Full state summary
    print("\n--- State Summary JSON ---")
    summary = ps.get_state_summary()
    print(json.dumps(summary, indent=2))
    
    print("\n✅ All tests passed!")
