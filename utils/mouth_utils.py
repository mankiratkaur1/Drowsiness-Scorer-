"""
mouth_utils.py — Mouth Aspect Ratio (MAR) computation for yawn detection.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

MOUTH_TOP_IDX: int = 13
MOUTH_BOTTOM_IDX: int = 14
MOUTH_LEFT_IDX: int = 61
MOUTH_RIGHT_IDX: int = 291


def mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    """Compute the Mouth Aspect Ratio (MAR).
    MAR = ||top - bottom|| / ||left - right||
    Args:
        landmarks: Array of shape (N, 2) with (x, y) landmark coordinates.
    Returns:
        MAR value as a float.
    """
    top = landmarks[MOUTH_TOP_IDX]
    bottom = landmarks[MOUTH_BOTTOM_IDX]
    left = landmarks[MOUTH_LEFT_IDX]
    right = landmarks[MOUTH_RIGHT_IDX]
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right) + 1e-6
    return float(vertical / horizontal)


@dataclass
class MouthTracker:
    """Tracks yawning state using MAR."""
    threshold: float = 0.60
    yawn_count: int = 0
    is_yawning: bool = False
    yawn_frames: int = 0
    min_yawn_frames: int = 10

    def update(self, mar: float) -> bool:
        """Update yawn state based on current MAR.
        Args:
            mar: Current frame MAR value.
        Returns:
            True if a new yawn event was registered this frame.
        """
        yawn_event = False
        if mar > self.threshold:
            self.yawn_frames += 1
            if not self.is_yawning and self.yawn_frames >= self.min_yawn_frames:
                self.is_yawning = True
                self.yawn_count += 1
                yawn_event = True
        else:
            self.is_yawning = False
            self.yawn_frames = 0
        return yawn_event

    def reset(self) -> None:
        """Reset yawn counters for a new session."""
        self.yawn_count = 0
        self.is_yawning = False
        self.yawn_frames = 0
