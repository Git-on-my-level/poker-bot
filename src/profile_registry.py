"""
Profile Registry — Canonical database of profiles approved for live play (System B).

Acts as the bridge between System A (farm) and System B (live player):
  - System A benchmarks a profile → calls registry.approve() → becomes available for live play
  - System B only selects from registry.get_approved_profiles()
  - Evolved profiles from meta_coach.py enter as "untested" → get benchmarked → if good → "approved"

Registry file: /workspace/poker-bot/profile_registry.json
"""

import json
import logging
# [REMOVED by linter] import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = PROJECT_ROOT / "profile_registry.json"

# Approval thresholds
DEFAULT_MIN_SCORE = -100.0   # adj bb/100 floor
DEFAULT_MIN_HANDS = 500      # full benchmark required
DEFAULT_MAX_AGE_DAYS = 7     # re-benchmark weekly


class ProfileRegistryEntry:
    """One entry in the registry."""
    
    STATUSES = ("untested", "testing", "approved", "deprecated")
    
    def __init__(self, name: str, data: dict[str, Any]):
        self.name = name
        self.status: str = data.get("status", "untested")
        self.generation: int = data.get("generation", 0)
        self.source_yaml: str = data.get("source_yaml", f"strategy_profiles/{name}.yaml")
        self.benchmark_score_adj_bb100: float = data.get("benchmark_score_adj_bb100", 0.0)
        self.benchmark_hands: int = data.get("benchmark_hands", 0)
        self.benchmarked_at: Optional[str] = data.get("benchmarked_at")
        self.agent_id: Optional[str] = data.get("agent_id")
        self.match_id: Optional[str] = data.get("match_id")
        self.notes: str = data.get("notes", "")
        self._raw = data

    @property
    def is_approved(self) -> bool:
        return self.status == "approved"
    
    @property
    def is_tested(self) -> bool:
        return self.status in ("testing", "approved")

    @property
    def yaml_path(self) -> Path:
        return PROJECT_ROOT / self.source_yaml
    
    @property
    def exists_on_disk(self) -> bool:
        return self.yaml_path.exists()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "generation": self.generation,
            "source_yaml": self.source_yaml,
            "benchmark_score_adj_bb100": self.benchmark_score_adj_bb100,
            "benchmark_hands": self.benchmark_hands,
            "benchmarked_at": self.benchmarked_at,
            "agent_id": self.agent_id,
            "match_id": self.match_id,
            "notes": self.notes,
        }


class ProfileRegistry:
    """
    Manages the profile approval pipeline.
    
    Lifecycle:
      untested → testing → approved → (stale) → deprecated
                  ↓
              failed (score too low)
    """

    def __init__(self, registry_path: Path | str | None = None):
        self.registry_path = Path(registry_path) if registry_path else REGISTRY_PATH
        self._data: dict[str, Any] = {}
        self._entries: dict[str, ProfileRegistryEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            logger.warning("Registry not found at %s, creating empty", self.registry_path)
            self._data = {"version": 1, "profiles": {}}
            return
        
        with open(self.registry_path) as f:
            self._data = json.load(f)
        
        self._entries = {
            name: ProfileRegistryEntry(name, data)
            for name, data in self._data.get("profiles", {}).items()
        }
        logger.info("Loaded %d profiles from registry (%d approved)",
                     len(self._entries), self.count_approved())

    def save(self) -> None:
        self._data["last_updated"] = datetime.now(timezone.utc).isoformat()
        with open(self.registry_path, "w") as f:
            json.dump(self._data, f, indent=2)

    # ── Query ──────────────────────────────────────────────

    def get_entry(self, name: str) -> Optional[ProfileRegistryEntry]:
        return self._entries.get(name)

    def get_all(self) -> list[ProfileRegistryEntry]:
        return sorted(self._entries.values(), key=lambda e: e.name)

    def get_approved(self) -> list[ProfileRegistryEntry]:
        """Profiles cleared for System B live play."""
        return [e for e in self._entries.values() if e.is_approved]

    def get_untested(self) -> list[ProfileRegistryEntry]:
        """Profiles that need benchmarking before they can go live."""
        return [e for e in self._entries.values() if e.status == "untested"]

    def get_approved_names(self) -> list[str]:
        return [e.name for e in self.get_approved()]

    def count_approved(self) -> int:
        return sum(1 for e in self._entries.values() if e.is_approved)

    def count_untested(self) -> int:
        return sum(1 for e in self._entries.values() if e.status == "untested")

    # ── Mutation ────────────────────────────────────────────

    def mark_testing(self, name: str) -> ProfileRegistryEntry:
        """Mark a profile as currently being benchmarked."""
        entry = self._get_or_create(name)
        entry.status = "testing"
        self._sync(entry)
        logger.info("🔬 %s marked as testing", name)
        return entry

    def approve(
        self,
        name: str,
        score_adj_bb100: float,
        hands: int,
        agent_id: str = "",
        match_id: str = "",
        notes: str = "",
    ) -> ProfileRegistryEntry:
        """
        Register benchmark results and approve for live play.
        
        Called by System A after a heuristic benchmark completes.
        If score passes threshold → status=approved.
        If score fails → status=failed (not added to live pool).
        """
        entry = self._get_or_create(name)
        entry.benchmark_score_adj_bb100 = score_adj_bb100
        entry.benchmark_hands = hands
        entry.benchmarked_at = datetime.now(timezone.utc).isoformat()
        entry.agent_id = agent_id or entry.agent_id
        entry.match_id = match_id or entry.match_id
        if notes:
            entry.notes = notes

        criteria = self._data.get("approval_criteria", {})
        min_score = criteria.get("min_score_bb100", DEFAULT_MIN_SCORE)
        min_hands = criteria.get("min_hands", DEFAULT_MIN_HANDS)

        if hands >= min_hands and score_adj_bb100 >= min_score:
            entry.status = "approved"
            logger.info("✅ %s APPROVED for live play (+%.1f adj bb/100, %d hands)",
                        name, score_adj_bb100, hands)
        else:
            entry.status = "failed"  # below threshold
            logger.warning("❌ %s NOT approved (+%.1f < %.1f or %d < %d hands)",
                           name, score_adj_bb100, min_score, hands, min_hands)

        self._sync(entry)
        return entry

    def deprecate(self, name: str, reason: str = "") -> ProfileRegistryEntry:
        """Remove from live pool (stale, broken, superseded)."""
        entry = self._get_or_create(name)
        entry.status = "deprecated"
        if reason:
            entry.notes = f"{entry.notes} [DEPRECATED: {reason}]"
        self._sync(entry)
        logger.info("🗑️ %s deprecated: %s", name, reason)
        return entry

    def register_evolved(
        self,
        name: str,
        yaml_path: str,
        generation: int,
        parent_name: str = "",
    ) -> ProfileRegistryEntry:
        """
        Add a newly evolved profile from System A's meta_coach.
        
        Starts as 'untested' — must be benchmarked before approval.
        """
        entry = self._get_or_create(name)
        entry.status = "untested"
        entry.generation = generation
        entry.source_yaml = yaml_path
        entry.notes = f"Evolved from {parent_name}" if parent_name else f"Gen-{generation}"
        self._sync(entry)
        logger.info("🧪 %s registered (gen %d, parent=%s), awaiting benchmark",
                    name, generation, parent_name or "none")
        return entry

    # ── Internal ────────────────────────────────────────────

    def _get_or_create(self, name: str) -> ProfileRegistryEntry:
        if name not in self._entries:
            self._entries[name] = ProfileRegistryEntry(name, {"status": "untested"})
            self._data.setdefault("profiles", {})[name] = {}
        return self._entries[name]

    def _sync(self, entry: ProfileRegistryEntry) -> None:
        self._data["profiles"][entry.name] = entry.to_dict()
        self.save()

    # ── Summary / Reporting ─────────────────────────────────

    def summary_text(self) -> str:
        lines = [
            f"Profile Registry ({self.count_approved()} approved, "
            f"{self.count_untested()} untested, {len(self._entries)} total)",
            "",
        ]
        
        # Approved section
        approved = self.get_approved()
        if approved:
            lines.append("✅ APPROVED FOR LIVE PLAY:")
            for e in sorted(approved, key=lambda x: -x.benchmark_score_adj_bb100):
                lines.append(
                    f"   {e.name:20s} gen={e.generation}  "
                    f"+{e.benchmark_score_adj_bb100:>7.1f} bb/100  "
                    f"({e.benchmark_hands} hands)"
                )
            lines.append("")
        
        # Untested section
        untested = self.get_untested()
        if untested:
            lines.append("⏳ NEEDS BENCHMARK:")
            for e in untested:
                lines.append(f"   {e.name:20s} gen={e.generation}")
            lines.append("")
        
        # Other statuses
        other = [e for e in self._entries.values()
                 if e.status not in ("approved", "untested")]
        if other:
            lines.append("OTHER:")
            for e in other:
                lines.append(f"   {e.name:20s} [{e.status}]")
        
        return "\n".join(lines)


if __name__ == "__main__":
    reg = ProfileRegistry()
    print(reg.summary_text())
