"""
eye_utils.py — EAR calculation and blink/microsleep tracking.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

LEFT_EYE_IDX: List[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX: List[int] = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(landmarks: np.ndarray, eye_indices: List[int]) -> float:
    """Compute the Eye Aspect Ratio (EAR) for a given eye.
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Args:
        landmarks: Array of shape (N, 2) with (x, y) landmark coordinates.
        eye_indices: Six landmark indices that define the eye contour.
    Returns:
        EAR value as a float.
    """
    pts = landmarks[eye_indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    ear = (A + B) / (2.0 * C + 1e-6)
    return float(ear)


def average_ear(landmarks: np.ndarray) -> float:
    """Return the mean EAR across both eyes.
    Args:
        landmarks: Array of shape (N, 2) landmark coordinates.
    Returns:
        Average EAR for left and right eyes.
    """
    left = eye_aspect_ratio(landmarks, LEFT_EYE_IDX)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE_IDX)
    return (left + right) / 2.0


@dataclass
class EyeTracker:
    """Tracks blink state, microsleep events, and closure duration."""
    threshold: float = 0.25
    microsleep_min_frames: int = 15
    microsleep_max_frames: int = 60
    blink_count: int = 0
    microsleep_count: int = 0
    closure_frames: int = 0
    is_microsleeping: bool = False
    _was_closed: bool = field(default=False, repr=False)

    def update(self, ear: float) -> Tuple[bool, bool, bool]:
        """Update state based on current EAR.
        Args:
            ear: Current frame EAR value.
        Returns:
            Tuple of (eyes_closed, blink_event, microsleep_event).
        """
        eyes_closed = ear < self.threshold
        blink_event = False
        microsleep_event = False

        if eyes_closed:
            self.closure_frames += 1
            self._was_closed = True
            if self.closure_frames == self.microsleep_min_frames:
                self.is_microsleeping = True
                microsleep_event = True
                self.microsleep_count += 1
        else:
            if self._was_closed:
                if self.closure_frames < self.microsleep_min_frames:
                    blink_event = True
                    self.blink_count += 1
            self.closure_frames = 0
            self.is_microsleeping = False
            self._was_closed = False

        return eyes_closed, blink_event, microsleep_event

    def is_prolonged_closure(self) -> bool:
        """Return True if closure exceeds microsleep_max_frames."""
        return self.closure_frames > self.microsleep_max_frames

    def soft_closure(self, ear: float) -> bool:
        """Return True if EAR is between threshold and 1.2x threshold (soft closure)."""
        return self.threshold <= ear < self.threshold * 1.2

    def reset(self) -> None:
        """Reset blink/microsleep counters for a new session."""
        self.blink_count = 0
        self.microsleep_count = 0
        self.closure_frames = 0
        self.is_microsleeping = False
        self._was_closed = False

    def get_eye_contour_indices(self, eye: str) -> List[int]:
        """Return landmark indices for the requested eye contour.
        Args:
            eye: 'left' or 'right'.
        Returns:
            List of landmark indices.
        """
        if eye == "left":
            return LEFT_EYE_IDX
        return RIGHT_EYE_IDX
