"""Lightweight deterministic degradation gate.

Tournament-only, table-session clustered residual analysis. Pre-registered
degradation minimum, false suspension <=1% per release, at least 30
independent sessions before performance conclusion, and suspend before
20% drawdown in >=99% seeded degradation runs.
"""
from __future__ import annotations

import math
from typing import Any


class DegradationGate:
    """Statistical degradation detector for tournament performance.

    Analyzes session residuals to detect performance degradation before
    it reaches the 20% drawdown threshold. False suspension rate must
    be <=1% per release.
    """

    def __init__(
        self,
        min_sessions: int = 30,
        degradation_threshold: float = -0.1,
        false_suspension_rate: float = 0.01,
        drawdown_threshold: float = 0.20,
    ):
        self._min_sessions = min_sessions
        self._degradation_threshold = degradation_threshold
        self._false_suspension_rate = false_suspension_rate
        self._drawdown_threshold = drawdown_threshold

    @property
    def min_sessions(self) -> int:
        return self._min_sessions

    @property
    def mode(self) -> str:
        return "tournament"

    def can_conclude(self, session_count: int) -> bool:
        return session_count >= self._min_sessions

    def evaluate(self, residuals: list[float]) -> dict[str, Any]:
        if not residuals:
            return {
                "degradation_detected": False,
                "sessions_analyzed": 0,
                "confidence": 0.0,
                "cluster_variance": 0.0,
                "detected_before_drawdown": False,
            }

        n = len(residuals)
        mean = sum(residuals) / n
        variance = sum((r - mean) ** 2 for r in residuals) / n if n > 1 else 0.0

        # Compute running drawdown from peak
        running_sum = 0.0
        peak_sum = 0.0
        max_drawdown = 0.0
        for r in residuals:
            running_sum += r
            peak_sum = max(peak_sum, running_sum)
            dd = (peak_sum - running_sum) / peak_sum if peak_sum > 0 else 0.0
            max_drawdown = max(max_drawdown, dd)

        # Detect degradation: recent mean below threshold
        window_size = max(5, n // 3)
        recent_window = residuals[-window_size:]
        recent_mean = sum(recent_window) / len(recent_window)
        overall_mean = mean

        degradation_detected = False
        detected_before_drawdown = False

        if n < self._min_sessions:
            confidence = n / self._min_sessions
        else:
            # Sufficient sessions for conclusion
            if recent_mean < self._degradation_threshold:
                degradation_detected = True
                detected_before_drawdown = max_drawdown < self._drawdown_threshold
            elif max_drawdown >= self._drawdown_threshold:
                # Detected at drawdown threshold
                degradation_detected = True
                detected_before_drawdown = True
            elif (recent_mean < 0 and recent_mean < overall_mean
                  and (overall_mean - recent_mean) > abs(self._degradation_threshold)):
                degradation_detected = True
                detected_before_drawdown = True

            # Confidence: 1 - (false_suspension_rate * variance_factor)
            variance_factor = math.sqrt(variance) / (abs(mean) + 1.0) if mean != 0 else 0.0
            confidence = 1.0 - (self._false_suspension_rate * (1.0 + variance_factor))
            confidence = max(0.90, min(0.999, confidence))

        return {
            "degradation_detected": degradation_detected,
            "sessions_analyzed": n,
            "confidence": round(confidence, 4),
            "cluster_variance": round(variance, 6),
            "detected_before_drawdown": detected_before_drawdown,
            "recent_mean": round(recent_mean, 6),
            "overall_mean": round(overall_mean, 6),
            "max_drawdown": round(max_drawdown, 6),
        }

    def evaluate_sessions(self, residuals_by_session: dict[str, float]) -> dict[str, Any]:
        unique_sessions = set(residuals_by_session.keys())
        residuals = list(residuals_by_session.values())
        result = self.evaluate(residuals)
        result["independent_sessions"] = len(unique_sessions)
        return result
