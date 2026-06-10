"""
Profile Selector — The "DJ" that switches strategies mid-session.

System B (Live Player) component. Not used during profile farming (System A).

Responsibilities:
  - Pick which strategy profile to use at any given time
  - Switch profiles with randomized timing (target N hands ± variance)
  - Emergency re-evaluation when stack drops below threshold
  - Weight selection by historical performance
  - Optional opponent-reactive boosting

The DecisionEngine (deterministic) does the actual playing.
This class only decides WHICH profile it plays with.

Usage:
    selector = ProfileSelector(
        library_path="strategy_profiles/",
        target_switch_interval=10,    # target hands between switches
        switch_variance=5,            # ±5 hands randomness
        emergency_stack_frac=0.5,     # re-evaluate at 50% stack
    )

    # Call once per hand (after action submitted):
    should_switch, new_profile = selector.tick(
        hand_number=current_hand,
        stack_size=current_stack,
        starting_stack=starting_stack,
        opponent_model=opponent_type,   # optional: "STATION", "LAG", etc.
        results_with_current=bb_won_since_switch,  # optional
    )

    if should_switch:
        engine.load_profile(new_profile)  # hot-swap YAML
"""

from __future__ import annotations

import json
import logging
import random
import time
# [REMOVED by linter] from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Default profile library — scanned from strategy_profiles/ directory
DEFAULT_LIBRARY_DIR = Path("strategy_profiles")

# Profile performance tracking file (updated between sessions)
PERFORMANCE_DB_PATH = Path(".profile-performance.json")


@dataclass
class ProfileEntry:
    """A profile in the library with metadata."""
    name: str           # e.g., "station_buster"
    path: Path          # path to YAML file
    weight: float = 1.0 # selection weight (higher = picked more often)
    total_hands: int = 0
    total_bb_won: float = 0.0
    adj_bb_per_100: float = 0.0
    last_used: float = 0.0  # timestamp
    generation: int = 0     # 0 = original, 1+ = evolved variant

    @property
    def display_name(self) -> str:
        return self.name.replace("_", "-").title()

    @property
    def effective_weight(self) -> float:
        """Weight with recency decay — don't pick same profile twice in a row."""
        age = time.time() - self.last_used
        if age < 30:  # used in last 30 seconds → heavy penalty
            return self.weight * 0.01
        return self.weight


@dataclass
class SelectionDecision:
    """Result of a tick() call."""
    should_switch: bool
    profile: Optional[ProfileEntry] = None
    reason: str = ""
    hands_on_current: int = 0
    next_switch_at: int = 0


class ProfileSelector:
    """
    Manages profile switching strategy for live play.

    Switching logic:
      1. Target interval (default 10 hands) + random variance (±5)
      2. Emergency trigger: stack drops below threshold (default 50%)
      3. Weighted random selection from library
      4. Recency penalty: avoid picking same profile twice in a row

    Selection modes:
      - "uniform": equal weight to all profiles (unexploitable mixed)
      - "performance": weight by historical bb/100 (better = more play)
      - "opponent_reactive": boost profiles that counter detected type
    """

    def __init__(
        self,
        library_dir: Path | str = DEFAULT_LIBRARY_DIR,
        target_switch_interval: int = 10,
        switch_variance: int = 5,
        emergency_stack_frac: float = 0.5,
        selection_mode: str = "performance",
        performance_db_path: Path | str = PERFORMANCE_DB_PATH,
        seed: Optional[int] = None,
        approved_only: bool = False,  # System B: only use registry-approved profiles
    ):
        self.library_dir = Path(library_dir)
        self.target_interval = target_switch_interval
        self.variance = switch_variance
        self.emergency_frac = emergency_stack_frac
        self.selection_mode = selection_mode
        self.performance_db = Path(performance_db_path)

        # Performance history (loaded from disk) — must load BEFORE library
        # so that _load_library() can weight entries by historical performance
        self.performance: Dict[str, Dict[str, Any]] = {}
        self._load_performance()

        # Library of available profiles
        self.library: Dict[str, ProfileEntry] = {}
        self._load_library()

        # Registry filter (System B: only approved profiles for live play)
        self.approved_only = approved_only
        if approved_only:
            self._filter_to_approved()

        # RNG (needed by _pick_next_switch below)
        self._rng = random.Random(seed)

        # State machine
        self.current_profile: Optional[ProfileEntry] = None
        self.hands_on_current: int = 0
        self.next_switch_at: int = self._pick_next_switch()
        self.total_hands_played: int = 0
        self.session_start_time: float = time.time()
        self.switch_history: List[Dict[str, Any]] = []

        # Emergency flag
        self._emergency_mode: bool = False
        self._emergency_reason: str = ""

        # Pick initial profile
        if self.library:
            self.current_profile = self._select_profile()
            self.current_profile.last_used = time.time()
            logger.info(
                "ProfileSelector initialized: mode=%s initial=%s next_switch=%d",
                selection_mode,
                self.current_profile.name if self.current_profile else "none",
                self.next_switch_at,
            )

    def _load_library(self) -> None:
        """Scan strategy_profiles/ directory for .yaml files."""
        if not self.library_dir.exists():
            logger.warning("Library directory %s not found", self.library_dir)
            return

        for yaml_file in sorted(self.library_dir.glob("*.yaml")):
            name = yaml_file.stem  # e.g., "station_buster"
            entry = ProfileEntry(name=name, path=yaml_file)
            # Load performance data if available
            if name in self.performance:
                perf = self.performance[name]
                entry.adj_bb_per_100 = perf.get("adj_bb_per_100", 0.0)
                entry.total_hands = perf.get("total_hands", 0)
                entry.total_bb_won = perf.get("total_bb_won", 0.0)
                entry.generation = perf.get("generation", 0)
                # Convert performance to weight
                score = max(entry.adj_bb_per_100, -500)  # floor at -500
                entry.weight = max(0.1, (score + 500) / 1000)  # normalize 0.1–1.0+
            self.library[name] = entry

        logger.info("Loaded %d profiles from %s", len(self.library), self.library_dir)

    def _load_performance(self) -> None:
        """Load historical performance data from JSON."""
        if self.performance_db.exists():
            try:
                self.performance = json.loads(self.performance_db.read_text())
                logger.debug("Loaded performance data for %d profiles", len(self.performance))
            except Exception as e:
                logger.warning("Failed to load performance DB: %s", e)

    def _save_performance(self) -> None:
        """Persist performance data to JSON."""
        try:
            self.performance_db.write_text(json.dumps(self.performance, indent=2))
        except Exception as e:
            logger.warning("Failed to save performance DB: %s", e)

    def _filter_to_approved(self) -> None:
        """Filter self.library to only registry-approved profiles (System B live play)."""
        try:
            from src.profile_registry import ProfileRegistry
            reg = ProfileRegistry()
            approved_names = set(reg.get_approved_names())
            before = len(self.library)
            self.library = {
                k: v for k, v in self.library.items() if k in approved_names
            }
            removed = before - len(self.library)
            if removed > 0:
                logger.info(
                    "🔒 Registry filter: %d profiles available for live play (%d removed)",
                    len(self.library), removed,
                )
            elif len(self.library) == 0:
                logger.warning(
                    "⚠️ No approved profiles in registry! "
                    "All %d profiles are untested. Run benchmarks first.",
                    before,
                )
                # Emergency fallback: allow all but warn
                from src.profile_registry import ProfileRegistry as _PR
                _reg = _PR()
                self.library = {k: v for k, v in self.library.items()}  # reset via reload
        except ImportError:
            logger.warning("profile_registry not available, skipping approval filter")
        except Exception as e:
            logger.warning("Registry filter failed (%s), using all profiles", e)

    def _pick_next_switch(self) -> int:
        """Randomized next switch hand number."""
        base = self.target_interval
        var = self.variance
        low = max(1, base - var)
        high = base + var
        return self.hands_on_current + self._rng.randint(low, high)

    def _select_profile(
        self,
        opponent_type: Optional[str] = None,
    ) -> Optional[ProfileEntry]:
        """
        Weighted random selection from library.

        Args:
            opponent_type: If provided and mode is "opponent_reactive",
                           boost profiles that counter this opponent type.
        """
        if not self.library:
            return None

        candidates: List[Tuple[ProfileEntry, float]] = []
        for entry in self.library.values():
            # Skip current profile (recency penalty makes it near-impossible anyway)
            w = entry.effective_weight

            # Opponent-reactive boost
            if opponent_type and self.selection_mode == "opponent_reactive":
                w = self._apply_opponent_boost(entry, opponent_type, w)

            if w > 0:
                candidates.append((entry, w))

        if not candidates:
            # Fallback: uniform random
            return self._rng.choice(list(self.library.values()))

        # Weighted random choice
        total_weight = sum(w for _, w in candidates)
        r = self._rng.uniform(0, total_weight)
        cumulative = 0.0
        for entry, w in candidates:
            cumulative += w
            if r <= cumulative:
                return entry

        # Fallback (floating point edge case)
        return candidates[-1][0]

    def _apply_opponent_boost(
        self,
        entry: ProfileEntry,
        opponent_type: str,
        current_weight: float,
    ) -> float:
        """Boost/reduce weight based on opponent type matchup."""
        # Read panel_exploits from profile YAML to determine matchup quality
        try:
            import yaml
            data = yaml.safe_load(entry.path.read_text()) or {}
            exploits = data.get("panel_exploits", {})
            opp_section = exploits.get(opponent_type.upper(), {})

            if opp_section.get("call_down_lighter"):
                current_weight *= 1.5
            if opp_section.get("trap_with_nuts"):
                current_weight *= 1.3
            if opp_section.get("bluff_freq_modifier", 1.0) > 1.5:
                current_weight *= 1.4
            if opp_section.get("steal_wide"):
                current_weight *= 1.2

            # Check description for keywords matching opponent
            desc = data.get("description", "").upper()
            if opponent_type.upper() == "STATION" and "STATION" in desc:
                current_weight *= 2.0  # strong boost for specialized counters
            elif opponent_type.upper() == "ROCK" and ("LAG" in desc or "EXPLOITER" in desc):
                current_weight *= 1.8
            elif opponent_type.upper() == "LAG" and ("COUNTER" in desc or "PUNCH" in desc):
                current_weight *= 1.8
            elif opponent_type.upper() == "MANIAC" and ("JAM" in desc or "FOLD" in desc):
                current_weight *= 1.6

        except Exception as e:
            logger.debug("Silent error in _apply_description_boost: %s", e)  # non-critical: fall back to base weight

        return current_weight

    def tick(
        self,
        hand_number: int,
        stack_size: float,
        starting_stack: float,
        opponent_type: Optional[str] = None,
        bb_won_since_switch: float = 0.0,
    ) -> SelectionDecision:
        """
        Called once per hand after action is submitted.

        Returns SelectionDecision indicating whether to switch profiles now.

        Args:
            hand_number: Absolute hand number in session/match
            stack_size: Current chip count
            starting_stack: Starting chips (for emergency detection)
            opponent_type: Detected opponent category (optional)
            bb_won_since_switch: Net BB won while on current profile
        """
        self.hands_on_current += 1
        self.total_hands_played = hand_number

        # Track performance for current profile
        if self.current_profile:
            key = self.current_profile.name
            if key not in self.performance:
                self.performance[key] = {
                    "total_hands": 0,
                    "total_bb_won": 0.0,
                    "adj_bb_per_100": 0.0,
                    "generation": 0,
                    "switches_into": 0,
                }
            self.performance[key]["total_hands"] += 1
            self.performance[key]["total_bb_won"] += bb_won_since_switch

        # ── EMERGENCY CHECK ──
        if starting_stack > 0 and stack_size / starting_stack < self.emergency_frac:
            if not self._emergency_mode:
                self._emergency_mode = True
                self._emergency_reason = (
                    f"Stack dropped to {stack_size}/{starting_stack} "
                    f"({stack_size/starting_stack:.0%}) < {self.emergency_frac:.0%} threshold"
                )
                logger.warning("⚠️ EMERGENCY: %s", self._emergency_reason)

                # Force immediate switch to best-performing profile
                best = self._best_emergency_profile()
                if best and best != self.current_profile:
                    return self._do_switch(best, reason=f"EMERGENCY: {self._emergency_reason}")

        # Clear emergency if we've recovered
        if self._emergency_mode and starting_stack > 0 and stack_size / starting_stack >= self.emergency_frac * 1.2:
            logger.info("Emergency mode cleared — stack recovered to %.0%%", stack_size / starting_stack * 100)
            self._emergency_mode = False
            self._emergency_reason = ""

        # ── NORMAL SWITCH CHECK ──
        if self.hands_on_current >= self.next_switch_at:
            next_profile = self._select_profile(opponent_type=opponent_type)
            if next_profile and next_profile != self.current_profile:
                return self._do_switch(
                    next_profile,
                    reason=f"Scheduled switch after {self.hands_on_current} hands "
                           f"(target={self.target_interval}±{self.variance})",
                )
            else:
                # Same profile picked (or no alternative) — reschedule
                self.next_switch_at = self._pick_next_switch()
                return SelectionDecision(
                    should_switch=False,
                    reason=f"No better profile found, rescheduling to hand {self.next_switch_at}",
                    hands_on_current=self.hands_on_current,
                    next_switch_at=self.next_switch_at,
                )

        return SelectionDecision(
            should_switch=False,
            hands_on_current=self.hands_on_current,
            next_switch_at=self.next_switch_at,
        )

    def _best_emergency_profile(self) -> Optional[ProfileEntry]:
        """Pick best-performing profile for emergency recovery."""
        if not self.library:
            return None

        # Prefer profiles with positive adj_bb_per_100
        candidates = [e for e in self.library.values() if e.adj_bb_per_100 > 0]
        if not candidates:
            # Fall back to least-negative
            candidates = list(self.library.values())

        return max(candidates, key=lambda e: e.adj_bb_per_100)

    def _do_switch(
        self,
        new_profile: ProfileEntry,
        reason: str = "",
    ) -> SelectionDecision:
        """Execute a profile switch."""
        old_name = self.current_profile.name if self.current_profile else "(none)"

        # Log the switch
        switch_record = {
            "at_hand": self.total_hands_played,
            "hands_on_previous": self.hands_on_current,
            "from": old_name,
            "to": new_profile.name,
            "reason": reason,
            "emergency": self._emergency_mode,
            "timestamp": time.time(),
        }
        self.switch_history.append(switch_record)

        logger.info(
            "🔄 PROFILE SWITCH [%s→%s] at hand %d (%s)",
            old_name,
            new_profile.name,
            self.total_hands_played,
            reason,
        )

        # Update state
        if self.current_profile:
            self.current_profile.last_used = time.time()
        self.current_profile = new_profile
        self.current_profile.last_used = time.time()
        self.hands_on_current = 0
        self.next_switch_at = self._pick_next_switch()

        # Track switch-into count
        key = new_profile.name
        if key in self.performance:
            self.performance[key]["switches_into"] = self.performance[key].get("switches_into", 0) + 1

        return SelectionDecision(
            should_switch=True,
            profile=new_profile,
            reason=reason,
            hands_on_current=0,
            next_switch_at=self.next_switch_at,
        )

    def force_switch(self, profile_name: Optional[str] = None) -> Optional[ProfileEntry]:
        """Force an immediate switch (external trigger)."""
        if profile_name and profile_name in self.library:
            new_profile = self.library[profile_name]
        else:
            new_profile = self._select_profile()

        if new_profile is None:
            return None

        decision = self._do_switch(new_profile, reason="External force switch")
        self._save_performance()
        return decision.profile

    def update_profile_score(
        self,
        profile_name: str,
        adj_bb_per_100: float,
        hands: int = 0,
    ) -> None:
        """Update a profile's performance score (called after benchmark complete)."""
        if profile_name not in self.performance:
            self.performance[profile_name] = {
                "total_hands": 0,
                "total_bb_won": 0.0,
                "adj_bb_per_100": 0.0,
                "generation": 0,
                "switches_into": 0,
            }

        # Exponential moving average for smooth updates
        old_score = self.performance[profile_name].get("adj_bb_per_100", 0.0)
        alpha = 0.3  # weight for new observation
        new_score = alpha * adj_bb_per_100 + (1 - alpha) * old_score

        self.performance[profile_name]["adj_bb_per_100"] = new_score
        if hands > 0:
            self.performance[profile_name]["total_hands"] = hands

        # Update library entry weight
        if profile_name in self.library:
            score = max(new_score, -500)
            self.library[profile_name].weight = max(0.1, (score + 500) / 1000)
            self.library[profile_name].adj_bb_per_100 = new_score

        self._save_performance()
        logger.debug(
            "Updated %s score: %.1f → %.1f (hands=%d)",
            profile_name, old_score, new_score, hands,
        )

    def get_status(self) -> Dict[str, Any]:
        """Return current state for monitoring/logging."""
        return {
            "current_profile": self.current_profile.name if self.current_profile else None,
            "hands_on_current": self.hands_on_current,
            "next_switch_at": self.next_switch_at,
            "total_hands": self.total_hands_played,
            "library_size": len(self.library),
            "emergency_mode": self._emergency_mode,
            "emergency_reason": self._emergency_reason,
            "selection_mode": self.selection_mode,
            "total_switches": len(self.switch_history),
            "session_duration_sec": time.time() - self.session_start_time,
            "profile_weights": {
                name: round(e.effective_weight, 3)
                for name, e in sorted(self.library.items(), key=lambda x: -x[1].weight)
            },
        }

    def get_state_summary(self) -> Dict[str, Any]:
        """Bandit-state summary for iter_parallel.py profile selection.
        
        Returns profiles with weight/mean data so iter_parallel can
        pick top-weighted profiles for the next benchmark batch.
        """
        profiles_dict: Dict[str, Dict[str, Any]] = {}
        for name, entry in self.library.items():
            profiles_dict[name] = {
                "weight": entry.weight,
                "mean": entry.adj_bb_per_100 / 1000 if entry.adj_bb_per_100 else 0.2,
                "adj_bb_per_100": entry.adj_bb_per_100,
                "total_hands": entry.total_hands,
                "generation": entry.generation,
            }
        return {"profiles": profiles_dict}

    def get_session_summary(self) -> Dict[str, Any]:
        """End-of-session summary for analysis."""
        # Count how many hands each profile was active for
        profile_hand_counts: Dict[str, int] = {}
        for record in self.switch_history:
            name = record["to"]
            profile_hand_counts[name] = profile_hand_counts.get(name, 0) + record.get("hands_on_previous", 0)
        # Add current profile's hands
        if self.current_profile:
            name = self.current_profile.name
            profile_hand_counts[name] = profile_hand_counts.get(name, 0) + self.hands_on_current

        return {
            "total_hands": self.total_hands_played,
            "total_switches": len(self.switch_history),
            "profiles_used": profile_hand_counts,
            "switch_history": self.switch_history[-20:],  # last 20 switches
            "final_profile": self.current_profile.name if self.current_profile else None,
            "emergency_triggered": self._emergency_mode,
            "duration_sec": time.time() - self.session_start_time,
        }


def get_selector(
    library_dir: Path | str = DEFAULT_LIBRARY_DIR,
    target_switch_interval: int = 10,
    switch_variance: int = 5,
    emergency_stack_frac: float = 0.5,
    selection_mode: str = "performance",
    approved_only: bool = False,  # True for System B (live play), False for System A (farming)
) -> ProfileSelector:
    """Factory function for iter_parallel.py / LivePlayer integration.
    
    Creates a ProfileSelector with sensible defaults for profile farming
    or live play usage.
    """
    return ProfileSelector(
        library_dir=library_dir,
        target_switch_interval=target_switch_interval,
        switch_variance=switch_variance,
        emergency_stack_frac=emergency_stack_frac,
        selection_mode=selection_mode,
        approved_only=approved_only,
    )
