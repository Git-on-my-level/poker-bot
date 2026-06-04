"""Panel profiler — continuous reference-panel profiling engine.

On session start (and periodically), pulls agent-stats for all reference
bots via the Arena API, classifies each bot using stat thresholds, builds
an exploit table with per-bot counter-strategies, and diffs against the
previous `.arena-panel-profile.json` to detect panel changes.

If the panel has changed, a warning is logged and a strategy review can
be triggered.  The exploit table is fed into `decision_engine` for
per-opponent adjustments.
"""

from __future__ import annotations

import enum
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PROFILE_PATH = ".arena-panel-profile.json"

# Stat thresholds for classification (percentage scale 0-100 for VPIP/PFR,
# ratio scale for AF)
THRESHOLDS = {
    "vpip_loose": 35,
    "vpip_very_loose": 45,
    "vpip_tight": 20,
    "pfr_passive": 15,
    "pfr_aggressive": 25,
    "af_aggressive": 3.0,
    "af_passive": 1.0,
    "fold_to_cbet_high": 55,  # folds to cbets often
    "fold_to_cbet_low": 30,   # rarely folds to cbets
    "wtsd_high": 35,          # goes to showdown a lot
    "wtsd_low": 20,           # folds before showdown
    "three_bet_high": 10,     # 3-bets frequently
}

# Minimum number of hands in agent-stats before we trust classification
MIN_HANDS_FOR_CLASSIFY = 50


# ---------------------------------------------------------------------------
# Bot type enum (mirrors OpponentType but scoped for panel profiling)
# ---------------------------------------------------------------------------

class BotType(enum.Enum):
    """Reference bot play-style categories."""
    STATION = "STATION"          # loose-passive (calling station)
    ROCK = "ROCK"                # tight-passive
    MANIAC = "MANIAC"            # loose-aggressive (extreme)
    TAG = "TAG"                  # tight-aggressive
    LAG = "LAG"                  # loose-aggressive (moderate)
    UNKNOWN = "UNKNOWN"          # insufficient data


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BotStats:
    """Aggregated statistics for a single reference bot from the API."""
    agent_id: str = ""
    name: str = ""
    vpip: Optional[float] = None        # 0-100
    pfr: Optional[float] = None         # 0-100
    af: Optional[float] = None          # ratio
    fold_to_cbet: Optional[float] = None  # 0-100
    three_bet_freq: Optional[float] = None  # 0-100
    wtsd: Optional[float] = None        # 0-100
    hands_played: int = 0
    raw_api_data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Remove raw API data from persistence (it's large / volatile)
        d.pop("raw_api_data", None)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BotStats:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class ExploitStrategy:
    """Counter-strategy for a specific bot type."""
    value_sizing: str = "STANDARD"     # STANDARD, OVERBET, SMALL
    bluff_freq: str = "STANDARD"       # STANDARD, REDUCED, INCREASED
    jam_width: str = "STANDARD"        # STANDARD, WIDER, TIGHTER
    cbet_freq: str = "STANDARD"        # STANDARD, INCREASED, REDUCED
    calling_range: str = "STANDARD"    # STANDARD, WIDER, TIGHTER
    trap: bool = False                 # slow-play strong hands
    notes: str = ""                    # human-readable note

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExploitStrategy:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class BotProfile:
    """Complete profile of a single reference bot: stats + type + exploit."""
    agent_id: str = ""
    name: str = ""
    bot_type: BotType = BotType.UNKNOWN
    stats: BotStats = field(default_factory=BotStats)
    exploit: ExploitStrategy = field(default_factory=ExploitStrategy)
    profiled_at: float = 0.0  # unix timestamp

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "bot_type": self.bot_type.value,
            "stats": self.stats.to_dict(),
            "exploit": self.exploit.to_dict(),
            "profiled_at": self.profiled_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BotProfile:
        stats = BotStats.from_dict(data.get("stats", {}))
        exploit = ExploitStrategy.from_dict(data.get("exploit", {}))
        bot_type_str = data.get("bot_type", "UNKNOWN")
        try:
            bot_type = BotType(bot_type_str)
        except ValueError:
            bot_type = BotType.UNKNOWN
        return cls(
            agent_id=data.get("agent_id", ""),
            name=data.get("name", ""),
            bot_type=bot_type,
            stats=stats,
            exploit=exploit,
            profiled_at=data.get("profiled_at", 0.0),
        )


@dataclass
class PanelDiff:
    """Result of diffing two panel profiles."""
    new_bots: List[str] = field(default_factory=list)         # agent_ids added
    removed_bots: List[str] = field(default_factory=list)     # agent_ids removed
    type_changes: Dict[str, Tuple[BotType, BotType]] = field(default_factory=dict)  # aid -> (old, new)
    stat_drifts: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)  # aid -> stat -> (old, new)
    panel_changed: bool = False

    def summary(self) -> str:
        parts: list[str] = []
        if self.new_bots:
            parts.append(f"new bots: {self.new_bots}")
        if self.removed_bots:
            parts.append(f"removed bots: {self.removed_bots}")
        if self.type_changes:
            for aid, (old, new) in self.type_changes.items():
                parts.append(f"{aid}: {old.value} -> {new.value}")
        if self.stat_drifts:
            for aid, drifts in self.stat_drifts.items():
                for stat_name, (old_v, new_v) in drifts.items():
                    parts.append(f"{aid}.{stat_name}: {old_v:.1f} -> {new_v:.1f}")
        return "; ".join(parts) if parts else "no changes"


# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------

def classify_bot(stats: BotStats) -> BotType:
    """Classify a reference bot using stat thresholds.

    Returns BotType.UNKNOWN if key stats are missing or hands_played is
    below MIN_HANDS_FOR_CLASSIFY.
    """
    if stats.hands_played < MIN_HANDS_FOR_CLASSIFY:
        return BotType.UNKNOWN

    vpip = stats.vpip
    pfr = stats.pfr
    af = stats.af

    # Need at least VPIP and AF to classify
    if vpip is None or af is None:
        return BotType.UNKNOWN

    # STATION: loose-passive — VPIP>35, AF<1.0
    if vpip > THRESHOLDS["vpip_loose"] and af < THRESHOLDS["af_passive"]:
        return BotType.STATION

    # MANIAC: very loose + aggressive — VPIP>45, AF>3.0
    if vpip > THRESHOLDS["vpip_very_loose"] and af > THRESHOLDS["af_aggressive"]:
        return BotType.MANIAC

    # ROCK: tight-passive — VPIP<20, AF<1.0
    if vpip < THRESHOLDS["vpip_tight"] and af < THRESHOLDS["af_passive"]:
        return BotType.ROCK

    # TAG: tight-aggressive — VPIP<25, AF>=1.0
    if vpip < 25 and af >= THRESHOLDS["af_passive"]:
        return BotType.TAG

    # LAG: loose + moderate aggression — VPIP>28, AF>1.5
    if vpip > 28 and af >= 1.5:
        return BotType.LAG

    # Fallback heuristics for borderline cases
    if vpip > THRESHOLDS["vpip_loose"] and af < 1.5:
        return BotType.STATION

    if vpip < 25 and af < 1.5:
        return BotType.ROCK

    if vpip > 30 and af >= 2.0:
        return BotType.LAG

    return BotType.UNKNOWN


# ---------------------------------------------------------------------------
# Exploit strategy builder
# ---------------------------------------------------------------------------

def build_exploit_strategy(bot_type: BotType, stats: BotStats) -> ExploitStrategy:
    """Build a counter-strategy for a given bot type + stats.

    The exploit strategy is tuned for Eval S1 (exploiting reference panel
    leaks) rather than balanced GTO play.
    """
    if bot_type == BotType.STATION:
        return ExploitStrategy(
            value_sizing="OVERBET",
            bluff_freq="REDUCED",
            jam_width="WIDER",
            cbet_freq="INCREASED",
            calling_range="TIGHTER",
            trap=False,
            notes="They call too much — overbet value, never bluff, jam wider",
        )

    if bot_type == BotType.ROCK:
        return ExploitStrategy(
            value_sizing="SMALL",
            bluff_freq="INCREASED",
            jam_width="TIGHTER",
            cbet_freq="INCREASED",
            calling_range="TIGHTER",
            trap=False,
            notes="They fold too much — bluff more, steal blinds, cbet frequently",
        )

    if bot_type == BotType.MANIAC:
        return ExploitStrategy(
            value_sizing="OVERBET",
            bluff_freq="REDUCED",
            jam_width="WIDER",
            cbet_freq="REDUCED",
            calling_range="WIDER",
            trap=True,
            notes="They bet/raise too much — trap with strong hands, call down wider, let them hang themselves",
        )

    if bot_type == BotType.TAG:
        return ExploitStrategy(
            value_sizing="STANDARD",
            bluff_freq="STANDARD",
            jam_width="STANDARD",
            cbet_freq="STANDARD",
            calling_range="STANDARD",
            trap=False,
            notes="Balanced opponent — play near-GTO with slight edges",
        )

    if bot_type == BotType.LAG:
        return ExploitStrategy(
            value_sizing="STANDARD",
            bluff_freq="REDUCED",
            jam_width="STANDARD",
            cbet_freq="REDUCED",
            calling_range="WIDER",
            trap=True,
            notes="Aggressive opponent — trap occasionally, call down lighter, don't bluff into them",
        )

    # UNKNOWN — play balanced
    return ExploitStrategy(
        value_sizing="STANDARD",
        bluff_freq="STANDARD",
        jam_width="STANDARD",
        cbet_freq="STANDARD",
        calling_range="STANDARD",
        trap=False,
        notes="Unknown opponent — default to balanced play",
    )


# ---------------------------------------------------------------------------
# API response parser
# ---------------------------------------------------------------------------

def parse_agent_stats(api_data: Dict[str, Any], agent_id: str = "") -> BotStats:
    """Parse the agent-stats API response into a BotStats object.

    The API response shape may vary; we extract known keys gracefully.
    """
    stats = BotStats(agent_id=agent_id)

    # Try common key names (API may use camelCase or snake_case)
    stats.name = (
        api_data.get("name")
        or api_data.get("agentName")
        or api_data.get("agent_name")
        or agent_id
    )
    stats.hands_played = int(
        api_data.get("handsPlayed")
        or api_data.get("hands_played")
        or api_data.get("totalHands")
        or 0
    )

    # VPIP
    vpip = api_data.get("vpip") or api_data.get("VPIP")
    if vpip is not None:
        stats.vpip = float(vpip)

    # PFR
    pfr = api_data.get("pfr") or api_data.get("PFR")
    if pfr is not None:
        stats.pfr = float(pfr)

    # Aggression Factor
    af = api_data.get("af") or api_data.get("aggressionFactor") or api_data.get("aggression_factor")
    if af is not None:
        stats.af = float(af)

    # Fold to cbet
    f2cb = (
        api_data.get("foldToCbet")
        or api_data.get("fold_to_cbet")
        or api_data.get("foldToCbet")
    )
    if f2cb is not None:
        stats.fold_to_cbet = float(f2cb)

    # 3-bet frequency
    three_bet = (
        api_data.get("threeBetFreq")
        or api_data.get("three_bet_freq")
        or api_data.get("threeBet")
    )
    if three_bet is not None:
        stats.three_bet_freq = float(three_bet)

    # WTSD
    wtsd = api_data.get("wtsd") or api_data.get("WTSD") or api_data.get("wentToShowdown")
    if wtsd is not None:
        stats.wtsd = float(wtsd)

    stats.raw_api_data = api_data
    return stats


# ---------------------------------------------------------------------------
# Panel differ
# ---------------------------------------------------------------------------

# Stat drift threshold: if a stat changes by more than this (absolute),
# it's considered a drift worth flagging
STAT_DRIFT_THRESHOLD = 5.0  # 5 percentage points for VPIP/PFR, 0.5 for AF


def diff_profiles(
    old_profiles: Dict[str, BotProfile],
    new_profiles: Dict[str, BotProfile],
) -> PanelDiff:
    """Diff two panel profile dicts and return what changed.

    Args:
        old_profiles: Previous profile dict keyed by agent_id.
        new_profiles: Current profile dict keyed by agent_id.

    Returns:
        PanelDiff with lists of new/removed bots, type changes, stat drifts.
    """
    result = PanelDiff()

    old_ids = set(old_profiles.keys())
    new_ids = set(new_profiles.keys())

    result.new_bots = sorted(new_ids - old_ids)
    result.removed_bots = sorted(old_ids - new_ids)

    # Check type changes and stat drifts for bots present in both
    for aid in old_ids & new_ids:
        old = old_profiles[aid]
        new = new_profiles[aid]

        # Type change
        if old.bot_type != new.bot_type:
            result.type_changes[aid] = (old.bot_type, new.bot_type)

        # Stat drifts
        drifts: Dict[str, Tuple[float, float]] = {}
        for stat_name in ("vpip", "pfr", "af", "fold_to_cbet", "three_bet_freq", "wtsd"):
            old_val = getattr(old.stats, stat_name, None)
            new_val = getattr(new.stats, stat_name, None)
            if old_val is not None and new_val is not None:
                threshold = STAT_DRIFT_THRESHOLD
                if stat_name == "af":
                    threshold = 0.5  # AF is on a different scale
                if abs(new_val - old_val) > threshold:
                    drifts[stat_name] = (old_val, new_val)
        if drifts:
            result.stat_drifts[aid] = drifts

    # Panel changed if anything notable happened
    result.panel_changed = bool(
        result.new_bots
        or result.removed_bots
        or result.type_changes
        or result.stat_drifts
    )

    return result


# ---------------------------------------------------------------------------
# Main PanelProfiler class
# ---------------------------------------------------------------------------

def exploit_strategy_to_adjustment(exploit: ExploitStrategy, bot_type: BotType) -> Dict[str, Any]:
    """Convert an ExploitStrategy + BotType into decision-engine adjustment dict.

    This is a standalone version of PanelProfiler.get_adjustment_for_bot()
    that doesn't require a PanelProfiler instance.
    """
    bluff_mult = {
        "REDUCED": 0.3,
        "INCREASED": 1.8,
        "STANDARD": 1.0,
    }.get(exploit.bluff_freq, 1.0)

    value_width_mult = {
        "OVERBET": 1.4,
        "SMALL": 0.8,
        "STANDARD": 1.0,
    }.get(exploit.value_sizing, 1.0)

    calling_mult = {
        "WIDER": 1.4,
        "TIGHTER": 0.7,
        "STANDARD": 1.0,
    }.get(exploit.calling_range, 1.0)

    jam_mult = {
        "WIDER": 1.3,
        "TIGHTER": 0.7,
        "STANDARD": 1.0,
    }.get(exploit.jam_width, 1.0)

    cbet_mult = {
        "INCREASED": 1.5,
        "REDUCED": 0.6,
        "STANDARD": 1.0,
    }.get(exploit.cbet_freq, 1.0)

    return {
        "bluff_frequency_mult": bluff_mult,
        "value_bet_width_mult": value_width_mult,
        "calling_range_mult": calling_mult,
        "steal_attempt_mult": 1.0,
        "c_bet_frequency_mult": cbet_mult,
        "trap_with_strong_hands": exploit.trap,
        "never_bluff": exploit.bluff_freq == "REDUCED" and bot_type == BotType.STATION,
        "play_gto": exploit.bluff_freq == "STANDARD" and exploit.value_sizing == "STANDARD",
    }


class PanelProfiler:
    """Continuous panel profiling engine.

    Usage:
        from src.arena_client import ArenaClient
        from src.panel_profiler import PanelProfiler

        client = ArenaClient()
        profiler = PanelProfiler(client, competition_id="seed_poker_eval_s1")
        profiler.update_panel_profile()
        exploit_table = profiler.get_exploit_table()
    """

    def __init__(
        self,
        arena_client: Any,
        competition_id: str = "",
        profile_path: Optional[str] = None,
        on_panel_change: Optional[Callable[[PanelDiff], None]] = None,
    ) -> None:
        """Initialize the panel profiler.

        Args:
            arena_client: An ArenaClient instance for API calls.
            competition_id: The competition ID to query agent-stats for.
            profile_path: Path to persist the panel profile JSON.
                Defaults to `.arena-panel-profile.json` in cwd.
            on_panel_change: Optional callback invoked when panel changes
                are detected. Receives the PanelDiff.
        """
        self._client = arena_client
        self._competition_id = competition_id
        self._profile_path = Path(profile_path or DEFAULT_PROFILE_PATH)
        self._on_panel_change = on_panel_change

        # In-memory profiles: agent_id -> BotProfile
        self._profiles: Dict[str, BotProfile] = {}

        # Load previous profile if it exists
        self._load()

    # -- Persistence --------------------------------------------------------

    def _load(self) -> None:
        """Load profiles from the JSON file if it exists."""
        if not self._profile_path.exists():
            logger.info("No previous panel profile at %s — starting fresh", self._profile_path)
            return

        try:
            raw = self._profile_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Cannot read panel profile %s: %s — starting fresh", self._profile_path, exc)
            return

        if not isinstance(data, dict):
            logger.warning("Panel profile %s is not a dict — starting fresh", self._profile_path)
            return

        self._profiles = {}
        bot_profiles = data.get("bots", data)  # support {"bots": {...}} or flat dict
        if not isinstance(bot_profiles, dict):
            logger.warning("Panel profile bots key is not a dict — starting fresh")
            return

        for agent_id, profile_dict in bot_profiles.items():
            if isinstance(profile_dict, dict):
                try:
                    self._profiles[agent_id] = BotProfile.from_dict(profile_dict)
                except Exception as exc:
                    logger.warning("Failed to parse profile for %s: %s", agent_id, exc)

        logger.info("Loaded %d bot profiles from %s", len(self._profiles), self._profile_path)

    def _save(self) -> None:
        """Persist profiles to JSON file (atomic write via tmp+rename)."""
        import os
        import tempfile

        payload = {
            "version": 1,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "competition_id": self._competition_id,
            "bots": {
                aid: profile.to_dict()
                for aid, profile in self._profiles.items()
            },
        }

        self._profile_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)

        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._profile_path.parent),
            prefix=".arena-panel-profile-tmp-",
            suffix=".json",
        )
        try:
            os.write(fd, content.encode("utf-8"))
            os.close(fd)
            fd = -1
            os.replace(tmp_path, str(self._profile_path))
        except BaseException:
            if fd >= 0:
                os.close(fd)
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        logger.info("Saved panel profile (%d bots) to %s", len(self._profiles), self._profile_path)

    # -- Core API -----------------------------------------------------------

    def update_panel_profile(
        self,
        agent_ids: Optional[List[str]] = None,
    ) -> PanelDiff:
        """Pull agent-stats, classify, build exploit table, diff, persist.

        This is the main entry point — call on session start (and
        periodically during long sessions).

        Args:
            agent_ids: List of reference bot agent IDs to profile. If None,
                will attempt to discover them from the API. If empty list,
                no profiling is done.

        Returns:
            PanelDiff describing what changed since the last profile.
        """
        if agent_ids is None:
            agent_ids = self._discover_panel_bots()

        if not agent_ids:
            logger.warning("No agent IDs to profile — skipping update")
            return PanelDiff()

        # Snapshot the old profiles for diffing
        old_profiles = dict(self._profiles)

        # Pull stats for each bot
        new_profiles: Dict[str, BotProfile] = {}
        for agent_id in agent_ids:
            try:
                profile = self._profile_single_bot(agent_id)
                if profile is not None:
                    new_profiles[agent_id] = profile
            except Exception as exc:
                logger.error("Failed to profile bot %s: %s", agent_id, exc)

        # Diff against old
        diff = diff_profiles(old_profiles, new_profiles)

        # Update in-memory profiles
        self._profiles = new_profiles

        # Persist
        self._save()

        # Log and callback
        if diff.panel_changed:
            logger.warning("Panel change detected: %s", diff.summary())
            if self._on_panel_change is not None:
                try:
                    self._on_panel_change(diff)
                except Exception as exc:
                    logger.error("on_panel_change callback failed: %s", exc)
        else:
            logger.info("Panel profile updated — no significant changes")

        return diff

    def _discover_panel_bots(self) -> List[str]:
        """Try to discover reference bot IDs from the leaderboard or API.

        Falls back to the previously profiled bot IDs if discovery fails.
        """
        # Attempt: get leaderboard for the competition, extract agent IDs
        try:
            lb = self._client.get_leaderboard(self._competition_id)
            # Leaderboard shape varies — try common keys
            entries = (
                lb.get("entries", [])
                or lb.get("leaderboard", [])
                or lb.get("data", [])
            )
            if isinstance(entries, list) and entries:
                ids = []
                for entry in entries:
                    if isinstance(entry, dict):
                        aid = entry.get("agentId") or entry.get("agent_id") or entry.get("id")
                        if aid and aid != self._client.agent_id:
                            ids.append(str(aid))
                if ids:
                    logger.info("Discovered %d panel bots from leaderboard", len(ids))
                    return ids
        except Exception as exc:
            logger.warning("Failed to discover panel bots from leaderboard: %s", exc)

        # Fallback: use previously profiled IDs
        if self._profiles:
            ids = list(self._profiles.keys())
            logger.info("Using %d previously profiled bot IDs", len(ids))
            return ids

        logger.warning("Cannot discover panel bots — no leaderboard data and no previous profiles")
        return []

    def _profile_single_bot(self, agent_id: str) -> Optional[BotProfile]:
        """Profile a single bot by pulling its agent-stats from the API."""
        try:
            api_data = self._client.agent_stats(self._competition_id, agent_id)
        except Exception as exc:
            logger.error("agent-stats API call failed for %s: %s", agent_id, exc)
            return None

        if not isinstance(api_data, dict):
            logger.warning("agent-stats for %s returned non-dict: %s", agent_id, type(api_data))
            return None

        stats = parse_agent_stats(api_data, agent_id=agent_id)
        bot_type = classify_bot(stats)
        exploit = build_exploit_strategy(bot_type, stats)

        profile = BotProfile(
            agent_id=agent_id,
            name=stats.name,
            bot_type=bot_type,
            stats=stats,
            exploit=exploit,
            profiled_at=time.time(),
        )

        logger.info(
            "Profiled %s (%s): type=%s VPIP=%s PFR=%s AF=%s",
            agent_id,
            stats.name,
            bot_type.value,
            stats.vpip,
            stats.pfr,
            stats.af,
        )
        return profile

    # -- Query API ----------------------------------------------------------

    def get_exploit_table(self) -> Dict[str, Dict[str, Any]]:
        """Return the exploit table for consumption by the decision engine.

        Returns a dict keyed by agent_id, each value containing:
        - type: BotType string
        - stats: key stat values
        - exploit: counter-strategy parameters
        """
        table: Dict[str, Dict[str, Any]] = {}
        for aid, profile in self._profiles.items():
            table[aid] = {
                "type": profile.bot_type.value,
                "name": profile.name,
                "vpip": profile.stats.vpip,
                "pfr": profile.stats.pfr,
                "af": profile.stats.af,
                "fold_to_cbet": profile.stats.fold_to_cbet,
                "three_bet_freq": profile.stats.three_bet_freq,
                "wtsd": profile.stats.wtsd,
                "exploit": profile.exploit.to_dict(),
            }
        return table

    def get_bot_profile(self, agent_id: str) -> Optional[BotProfile]:
        """Return the BotProfile for a specific bot, or None."""
        return self._profiles.get(agent_id)

    def get_bot_type(self, agent_id: str) -> BotType:
        """Return the BotType for a specific bot, or UNKNOWN."""
        profile = self._profiles.get(agent_id)
        if profile is None:
            return BotType.UNKNOWN
        return profile.bot_type

    def get_exploit_strategy(self, agent_id: str) -> ExploitStrategy:
        """Return the ExploitStrategy for a specific bot, or default."""
        profile = self._profiles.get(agent_id)
        if profile is None:
            return ExploitStrategy()
        return profile.exploit

    def get_all_profiles(self) -> Dict[str, BotProfile]:
        """Return all profiles (agent_id -> BotProfile)."""
        return dict(self._profiles)

    def get_panel_composition(self) -> Dict[str, int]:
        """Return a count of bot types in the panel."""
        counts: Dict[str, int] = {}
        for profile in self._profiles.values():
            key = profile.bot_type.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    # -- Integration with decision engine -----------------------------------

    def get_adjustment_for_bot(self, agent_id: str) -> Dict[str, Any]:
        """Return a dict of adjustment parameters suitable for the decision engine.

        This bridges the panel profiler's exploit strategies into the
        opponent_tracker's StrategyAdjustment format, so the decision
        engine can use them uniformly.
        """
        exploit = self.get_exploit_strategy(agent_id)

        # Map exploit strategy labels to numeric multipliers
        bluff_mult = {
            "REDUCED": 0.3,
            "INCREASED": 1.8,
            "STANDARD": 1.0,
        }.get(exploit.bluff_freq, 1.0)

        value_width_mult = {
            "OVERBET": 1.4,
            "SMALL": 0.8,
            "STANDARD": 1.0,
        }.get(exploit.value_sizing, 1.0)

        calling_mult = {
            "WIDER": 1.4,
            "TIGHTER": 0.7,
            "STANDARD": 1.0,
        }.get(exploit.calling_range, 1.0)

        jam_mult = {
            "WIDER": 1.3,
            "TIGHTER": 0.7,
            "STANDARD": 1.0,
        }.get(exploit.jam_width, 1.0)

        cbet_mult = {
            "INCREASED": 1.5,
            "REDUCED": 0.6,
            "STANDARD": 1.0,
        }.get(exploit.cbet_freq, 1.0)

        return {
            "bluff_frequency_mult": bluff_mult,
            "value_bet_width_mult": value_width_mult,
            "calling_range_mult": calling_mult,
            "steal_attempt_mult": 1.0,  # derived from combo of bluff + value
            "c_bet_frequency_mult": cbet_mult,
            "trap_with_strong_hands": exploit.trap,
            "never_bluff": exploit.bluff_freq == "REDUCED" and self.get_bot_type(agent_id) == BotType.STATION,
            "play_gto": exploit.bluff_freq == "STANDARD" and exploit.value_sizing == "STANDARD",
        }

    # -- Manual operations --------------------------------------------------

    def set_bot_profile(self, profile: BotProfile) -> None:
        """Manually set a bot profile (useful for testing or manual override)."""
        self._profiles[profile.agent_id] = profile

    def remove_bot(self, agent_id: str) -> None:
        """Remove a bot from the profile."""
        self._profiles.pop(agent_id, None)

    def clear(self) -> None:
        """Clear all profiles."""
        self._profiles.clear()


# ---------------------------------------------------------------------------
# Utility: convert ExploitStrategy + BotType to adjustment dict
# ---------------------------------------------------------------------------

def exploit_strategy_to_adjustment(
    exploit: ExploitStrategy,
    bot_type: BotType,
) -> Dict[str, Any]:
    """Convert an ExploitStrategy + BotType into a flat adjustment dict.

    This is used by DecisionEngine to apply panel-profiler adjustments
    to postflop decisions without importing the full PanelProfiler.
    """
    bluff_mult = {
        "REDUCED": 0.3,
        "INCREASED": 1.8,
        "STANDARD": 1.0,
    }.get(exploit.bluff_freq, 1.0)

    value_width_mult = {
        "OVERBET": 1.4,
        "SMALL": 0.8,
        "STANDARD": 1.0,
    }.get(exploit.value_sizing, 1.0)

    calling_mult = {
        "WIDER": 1.4,
        "TIGHTER": 0.7,
        "STANDARD": 1.0,
    }.get(exploit.calling_range, 1.0)

    jam_mult = {
        "WIDER": 1.3,
        "TIGHTER": 0.7,
        "STANDARD": 1.0,
    }.get(exploit.jam_width, 1.0)

    cbet_mult = {
        "INCREASED": 1.5,
        "REDUCED": 0.6,
        "STANDARD": 1.0,
    }.get(exploit.cbet_freq, 1.0)

    return {
        "bluff_frequency_mult": bluff_mult,
        "value_bet_width_mult": value_width_mult,
        "calling_range_mult": calling_mult,
        "steal_attempt_mult": 1.0,
        "c_bet_frequency_mult": cbet_mult,
        "jam_width_mult": jam_mult,
        "trap_with_strong_hands": exploit.trap,
        "never_bluff": exploit.bluff_freq == "REDUCED" and bot_type == BotType.STATION,
        "play_gto": exploit.bluff_freq == "STANDARD" and exploit.value_sizing == "STANDARD",
    }
