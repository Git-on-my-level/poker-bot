"""Drift detector — monitors per-hand delta from recent_tables.

Tracks performance by computing per-hand profit/loss deltas from
the Arena API's recent_tables endpoint, rather than cumulative
bb/100. This avoids the "slow average" problem where a long history
of good results masks recent decline.

Key design choices:
- Per-hand delta tracking: each observation is a single hand result
  (profit/loss in bb), not a cumulative score
- Rolling windows over per-hand deltas (short=50, medium=200)
- Drift factor raised to 0.70 (from 0.85) — more sensitive
- Requires 2+ consecutive drift checks before alerting — reduces
  false positives from variance spikes
- Atomic writes (temp-file-then-rename) for crash safety

Usage:
    detector = DriftDetector()
    detector.record_delta(delta_bb=2.5)          # won 2.5bb in a hand
    detector.record_delta(delta_bb=-1.0)         # lost 1.0bb
    alert = detector.check_drift()
    if alert.drift_detected:
        print(alert.reason)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections import deque
# [REMOVED by linter] from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────

DEFAULT_DRIFT_FACTOR = 0.70        # recent-200 < all-time * factor => drift
DEFAULT_MARGIN_THRESHOLD = 50.0    # bb/100 margin above top-25 cutoff
DEFAULT_WINDOW_SHORT = 50
DEFAULT_WINDOW_MEDIUM = 200
DEFAULT_MIN_CONSECUTIVE_CHECKS = 2  # require 2+ consecutive drift checks
DEFAULT_HISTORY_PATH = ".arena-drift-history.json"


# ── Data classes ──────────────────────────────────────────────────────────

@dataclass
class DriftAlert:
    """Result of a drift check — describes whether drift was detected."""

    drift_detected: bool = False
    negative_drift: bool = False       # recent-200 significantly below all-time
    margin_warning: bool = False       # too close to top-25 cutoff
    recent_50: float = 0.0
    recent_200: float = 0.0
    all_time: float = 0.0
    top25_cutoff: Optional[float] = None
    margin: Optional[float] = None
    consecutive_drift_checks: int = 0  # how many consecutive checks flagged drift
    reason: str = ""

    def __str__(self) -> str:
        parts = []
        if self.negative_drift:
            parts.append(
                f"NEGATIVE DRIFT: recent_200={self.recent_200:.1f} < "
                f"all_time*0.70={self.all_time * 0.70:.1f} "
                f"(consecutive={self.consecutive_drift_checks})"
            )
        if self.margin_warning:
            margin_str = f"{self.margin:.1f}" if self.margin is not None else "N/A"
            parts.append(
                f"MARGIN WARNING: {margin_str} bb/100 above top-25 cutoff "
                f"({self.top25_cutoff:.1f})"
            )
        return " | ".join(parts) if parts else "No drift detected"


@dataclass
class DeltaSnapshot:
    """A single per-hand delta with metadata."""

    delta_bb: float        # profit/loss in big blinds for this hand
    timestamp: float       # unix epoch
    hands_played: int = 0  # cumulative hands at this point
    table_id: str = ""     # table this hand came from (optional)


# ── Drift Detector ───────────────────────────────────────────────────────

class DriftDetector:
    """Monitors per-hand deltas over rolling windows and detects drift.

    Instead of tracking cumulative bb/100 (which masks recent declines
    behind a long history of good results), this tracks per-hand deltas.
    Each call to record_delta() adds a single hand result.

    Drift is flagged when recent_200 avg < all_time * drift_factor AND
    this condition has held for min_consecutive_checks consecutive calls
    to check_drift().

    Args:
        drift_factor: If recent-200 < all_time * drift_factor, flag drift.
            Default 0.70 (was 0.85 — more sensitive now).
        margin_threshold: Minimum bb/100 above top-25 cutoff for safety.
        window_short: Size of the short rolling window (default 50).
        window_medium: Size of the medium rolling window (default 200).
        min_consecutive_checks: Number of consecutive drift detections
            required before alerting (default 2).
        history_path: Path to persist delta history across sessions.
    """

    def __init__(
        self,
        drift_factor: float = DEFAULT_DRIFT_FACTOR,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
        window_short: int = DEFAULT_WINDOW_SHORT,
        window_medium: int = DEFAULT_WINDOW_MEDIUM,
        min_consecutive_checks: int = DEFAULT_MIN_CONSECUTIVE_CHECKS,
        history_path: str | Path = DEFAULT_HISTORY_PATH,
    ) -> None:
        self._drift_factor = drift_factor
        self._margin_threshold = margin_threshold
        self._window_short = window_short
        self._window_medium = window_medium
        self._min_consecutive_checks = min_consecutive_checks
        self._history_path = Path(history_path)

        # Rolling windows of per-hand delta values
        self._short_window: deque[float] = deque(maxlen=window_short)
        self._medium_window: deque[float] = deque(maxlen=window_medium)

        # All-time stats
        self._all_time_sum: float = 0.0
        self._all_time_count: int = 0

        # Full history for persistence (snapshots)
        self._snapshots: list[DeltaSnapshot] = []

        # Consecutive drift check counter
        self._consecutive_drift_count: int = 0

        # Load persisted history if available
        self._load_history()

    # ── Public API ────────────────────────────────────────────────────

    def record_delta(
        self,
        delta_bb: float,
        hands_played: int = 0,
        table_id: str = "",
    ) -> None:
        """Record a per-hand delta (profit/loss in big blinds).

        This is the primary recording method. Each call represents
        one completed hand's result.

        Args:
            delta_bb: Profit/loss in big blinds for this hand.
                Positive = won, negative = lost.
            hands_played: Cumulative hands at this point (optional).
            table_id: Table this hand came from (optional).
        """
        self._short_window.append(delta_bb)
        self._medium_window.append(delta_bb)
        self._all_time_sum += delta_bb
        self._all_time_count += 1

        snapshot = DeltaSnapshot(
            delta_bb=delta_bb,
            timestamp=time.time(),
            hands_played=hands_played,
            table_id=table_id,
        )
        self._snapshots.append(snapshot)

        # Persist after each record
        self._save_history()

        logger.debug(
            "Recorded delta %.2f bb (n=%d, short=%d, medium=%d)",
            delta_bb, self._all_time_count,
            len(self._short_window), len(self._medium_window),
        )

    def record(self, score: float, hands_played: int = 0) -> None:
        """Record a cumulative score observation (backward compat).

        DEPRECATED: prefer record_delta() for per-hand tracking.
        This method still works but treats each score as a single
        observation rather than a cumulative average.

        Args:
            score: adjustedBbPer100 value to record.
            hands_played: Cumulative hands at this point (optional).
        """
        # For backward compat, treat score as a single delta
        self.record_delta(delta_bb=score, hands_played=hands_played)

    def record_hand_results(
        self,
        deltas: Sequence[float],
        hands_played: int = 0,
    ) -> None:
        """Bulk-record multiple per-hand deltas at once.

        Useful for loading results from recent_tables API.

        Args:
            deltas: Sequence of per-hand delta_bb values.
            hands_played: Cumulative hands at this point (optional).
        """
        for i, delta in enumerate(deltas):
            self.record_delta(
                delta_bb=delta,
                hands_played=hands_played - len(deltas) + i + 1 if hands_played else 0,
            )

    def check_drift(self, top25_cutoff: Optional[float] = None) -> DriftAlert:
        """Check for drift and margin warnings.

        Requires drift to be detected for min_consecutive_checks
        consecutive calls before alerting. This filters out single
        variance spikes.

        Args:
            top25_cutoff: Current top-25 leaderboard cutoff in bb/100.
                If None, margin check is skipped.

        Returns:
            DriftAlert describing any detected issues.
        """
        alert = DriftAlert()

        # Compute rolling averages of per-hand deltas
        alert.recent_50 = self._mean(self._short_window)
        alert.recent_200 = self._mean(self._medium_window)
        alert.all_time = self._all_time_mean()

        alert.top25_cutoff = top25_cutoff

        raw_drift_detected = False

        # ── Negative drift detection ──────────────────────────────
        # Need at least 10 observations in medium window for a
        # meaningful drift check (avoid variance in small samples)
        if len(self._medium_window) >= 10:
            drift_threshold = alert.all_time * self._drift_factor
            if alert.recent_200 < drift_threshold:
                raw_drift_detected = True
                alert.reason += (
                    f"Recent-200 avg ({alert.recent_200:.1f}) below "
                    f"drift threshold ({drift_threshold:.1f} = "
                    f"{alert.all_time:.1f} * {self._drift_factor}). "
                )

        # ── Margin check vs top-25 cutoff ─────────────────────────
        if top25_cutoff is not None:
            current_score = self._latest_delta()
            if current_score is not None:
                alert.margin = current_score - top25_cutoff
                if alert.margin < self._margin_threshold:
                    alert.margin_warning = True
                    raw_drift_detected = True
                    alert.reason += (
                        f"Margin above top-25 cutoff is "
                        f"{alert.margin:.1f} bb/100 "
                        f"(threshold: {self._margin_threshold:.1f}). "
                    )

        # ── Consecutive check gating ──────────────────────────────
        if raw_drift_detected:
            self._consecutive_drift_count += 1
        else:
            self._consecutive_drift_count = 0

        alert.consecutive_drift_checks = self._consecutive_drift_count

        # Only alert if we've hit the consecutive threshold
        if self._consecutive_drift_count >= self._min_consecutive_checks:
            alert.negative_drift = raw_drift_detected and (
                len(self._medium_window) >= 10
                and alert.recent_200 < alert.all_time * self._drift_factor
            )
            alert.drift_detected = True
        else:
            alert.reason = (
                f"Drift signal detected but consecutive checks "
                f"({self._consecutive_drift_count}/{self._min_consecutive_checks}) "
                f"not yet met. "
            ) if raw_drift_detected else "Performance within normal bounds."

        return alert

    def should_trigger_retuning(
        self, top25_cutoff: Optional[float] = None
    ) -> bool:
        """Quick check: should we trigger a parameter retuning cycle?

        Combines drift detection with margin check. Returns True if
        any alert condition is met (after consecutive check gating).

        Args:
            top25_cutoff: Current top-25 cutoff in bb/100.

        Returns:
            True if retuning should be triggered.
        """
        alert = self.check_drift(top25_cutoff=top25_cutoff)
        if alert.drift_detected:
            logger.warning("Retuning alert: %s", alert)
        return alert.drift_detected

    def reset_consecutive_count(self) -> None:
        """Reset the consecutive drift check counter.

        Call this after a successful retuning or when the bot
        has demonstrably recovered.
        """
        self._consecutive_drift_count = 0

    # ── Statistics ────────────────────────────────────────────────────

    @property
    def total_observations(self) -> int:
        """Total number of delta observations recorded (all-time)."""
        return self._all_time_count

    @property
    def short_window_size(self) -> int:
        """Current number of observations in the short window."""
        return len(self._short_window)

    @property
    def medium_window_size(self) -> int:
        """Current number of observations in the medium window."""
        return len(self._medium_window)

    @property
    def consecutive_drift_count(self) -> int:
        """Current consecutive drift detection count."""
        return self._consecutive_drift_count

    def get_stats(self) -> dict[str, Any]:
        """Return a summary dict of current drift detector stats."""
        return {
            "total_observations": self._all_time_count,
            "short_window": {
                "size": len(self._short_window),
                "mean": self._mean(self._short_window),
                "max": max(self._short_window) if self._short_window else None,
                "min": min(self._short_window) if self._short_window else None,
            },
            "medium_window": {
                "size": len(self._medium_window),
                "mean": self._mean(self._medium_window),
                "max": max(self._medium_window) if self._medium_window else None,
                "min": min(self._medium_window) if self._medium_window else None,
            },
            "all_time_mean": self._all_time_mean(),
            "drift_factor": self._drift_factor,
            "margin_threshold": self._margin_threshold,
            "consecutive_drift_count": self._consecutive_drift_count,
            "min_consecutive_checks": self._min_consecutive_checks,
        }

    # ── Persistence ──────────────────────────────────────────────────

    def _save_history(self) -> None:
        """Persist snapshot history to JSON file (atomic write)."""
        try:
            data = {
                "drift_factor": self._drift_factor,
                "margin_threshold": self._margin_threshold,
                "window_short": self._window_short,
                "window_medium": self._window_medium,
                "min_consecutive_checks": self._min_consecutive_checks,
                "consecutive_drift_count": self._consecutive_drift_count,
                "snapshots": [
                    {
                        "delta_bb": s.delta_bb,
                        "timestamp": s.timestamp,
                        "hands_played": s.hands_played,
                        "table_id": s.table_id,
                    }
                    for s in self._snapshots
                ],
            }
            self._history_path.parent.mkdir(parents=True, exist_ok=True)

            # Atomic write: temp file then rename
            payload = json.dumps(data, indent=2, sort_keys=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=str(self._history_path.parent),
                prefix=".arena-drift-history-tmp-",
                suffix=".json",
            )
            try:
                os.write(fd, payload.encode("utf-8"))
                os.close(fd)
                fd = -1  # prevent double-close
                os.replace(tmp_path, str(self._history_path))
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise
        except OSError as exc:
            logger.warning("Failed to save drift history: %s", exc)

    def _load_history(self) -> None:
        """Load snapshot history from JSON file (if it exists)."""
        if not self._history_path.exists():
            return

        try:
            raw = self._history_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to load drift history: %s", exc)
            return

        # Restore consecutive drift count
        self._consecutive_drift_count = data.get("consecutive_drift_count", 0)

        snapshots_data = data.get("snapshots", [])
        for entry in snapshots_data:
            try:
                snapshot = DeltaSnapshot(
                    delta_bb=float(entry.get("delta_bb", entry.get("score", 0.0))),
                    timestamp=float(entry["timestamp"]),
                    hands_played=int(entry.get("hands_played", 0)),
                    table_id=str(entry.get("table_id", "")),
                )
                self._snapshots.append(snapshot)
                self._short_window.append(snapshot.delta_bb)
                self._medium_window.append(snapshot.delta_bb)
                self._all_time_sum += snapshot.delta_bb
                self._all_time_count += 1
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping malformed snapshot entry: %s", exc)
                continue

    def clear_history(self) -> None:
        """Clear all recorded history and persisted data."""
        self._short_window.clear()
        self._medium_window.clear()
        self._all_time_sum = 0.0
        self._all_time_count = 0
        self._snapshots.clear()
        self._consecutive_drift_count = 0
        try:
            if self._history_path.exists():
                self._history_path.unlink()
        except OSError as e:
            logger.debug("Silent error in reset_history: %s", e)

    # ── Private helpers ───────────────────────────────────────────────

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        """Compute mean of a sequence, returning 0.0 for empty."""
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _all_time_mean(self) -> float:
        """All-time average delta per hand."""
        if self._all_time_count == 0:
            return 0.0
        return self._all_time_sum / self._all_time_count

    def _latest_delta(self) -> Optional[float]:
        """Most recently recorded delta, or None."""
        if not self._snapshots:
            return None
        return self._snapshots[-1].delta_bb

    # Backward compat alias
    def _latest_score(self) -> Optional[float]:
        """Most recently recorded score/delta, or None."""
        return self._latest_delta()
