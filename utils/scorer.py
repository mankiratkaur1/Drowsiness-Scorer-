"""
scorer.py — Weighted attention score engine with rolling window smoothing.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict


@dataclass
class Config:
    """Central configuration dataclass for the scoring system."""
    ear_base_threshold: float = 0.25
    mar_threshold: float = 0.60
    yaw_limit: float = 20.0
    pitch_limit: float = 15.0
    night_mode_multiplier: float = 0.85
    rolling_window: int = 90
    alert_cooldown: int = 8
    phone_confidence: float = 0.35


PENALTY_EYE_SOFT: float = 10.0
PENALTY_EYE_HARD: float = 30.0
PENALTY_HEAD: float = 20.0
PENALTY_YAWN: float = 20.0
PENALTY_PHONE: float = 40.0
PENALTY_MICROSLEEP: float = 35.0
PENALTY_PROLONGED: float = 50.0


@dataclass
class FrameSignals:
    """Holds all signals for a single frame."""
    ear: float = 0.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    eyes_closed: bool = False
    is_microsleeping: bool = False
    is_prolonged: bool = False
    is_yawning: bool = False
    phone_detected: bool = False
    threshold: float = 0.25


class AttentionScorer:
    """Computes a rolling attention score (0-100) from frame signals."""

    def __init__(self, config: Config) -> None:
        """Initialise scorer with config."""
        self.config = config
        self._window: Deque[float] = deque(maxlen=config.rolling_window)
        self.distraction_counts: Dict[str, int] = {
            "eye_closure": 0,
            "head_deviation": 0,
            "yawn": 0,
            "microsleep": 0,
            "phone": 0,
        }
        self.total_frames: int = 0
        self.danger_frames: int = 0

    def _compute_frame_penalty(self, signals: FrameSignals) -> float:
        """Calculate the penalty for a single frame.
        Args:
            signals: FrameSignals for the current frame.
        Returns:
            Total penalty points for this frame.
        """
        penalty = 0.0
        threshold = signals.threshold

        if signals.is_prolonged:
            penalty += PENALTY_PROLONGED
            self.distraction_counts["eye_closure"] += 1
        elif signals.is_microsleeping:
            penalty += PENALTY_MICROSLEEP
            self.distraction_counts["microsleep"] += 1
        elif signals.eyes_closed:
            penalty += PENALTY_EYE_HARD
            self.distraction_counts["eye_closure"] += 1
        elif signals.ear < threshold * 1.2:
            penalty += PENALTY_EYE_SOFT
            self.distraction_counts["eye_closure"] += 1

        if abs(signals.yaw) > self.config.yaw_limit or abs(signals.pitch) > self.config.pitch_limit:
            penalty += PENALTY_HEAD
            self.distraction_counts["head_deviation"] += 1

        if signals.is_yawning:
            penalty += PENALTY_YAWN
            self.distraction_counts["yawn"] += 1

        if signals.phone_detected:
            penalty += PENALTY_PHONE
            self.distraction_counts["phone"] += 1

        return penalty

    def update(self, signals: FrameSignals) -> float:
        """Update rolling window and return current attention score.
        Args:
            signals: FrameSignals for the current frame.
        Returns:
            Current attention score in range [0, 100].
        """
        self.total_frames += 1
        penalty = self._compute_frame_penalty(signals)
        self._window.append(penalty)
        avg_penalty = sum(self._window) / max(1, len(self._window))
        score = max(0.0, min(100.0, 100.0 - avg_penalty))
        if score < 40.0:
            self.danger_frames += 1
        return score

    def get_distraction_percentages(self) -> Dict[str, float]:
        """Return distraction type breakdown as percentages."""
        total = max(1, self.total_frames)
        return {k: round((v / total) * 100, 1) for k, v in self.distraction_counts.items()}

    def get_danger_minutes(self, fps: float = 30.0) -> float:
        """Return total time spent in danger zone (score < 40)."""
        return self.danger_frames / (fps * 60.0)

    def reset(self) -> None:
        """Clear window and counters for a fresh session."""
        self._window.clear()
        self.distraction_counts = {k: 0 for k in self.distraction_counts}
        self.total_frames = 0
        self.danger_frames = 0
