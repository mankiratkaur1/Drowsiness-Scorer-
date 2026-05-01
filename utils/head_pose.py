"""
head_pose.py — Head pose estimation using solvePnP.
Returns pitch (nodding), yaw (left/right), roll (tilt) in degrees.
"""
from __future__ import annotations
import math
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, Tuple

MODEL_POINTS_3D: np.ndarray = np.array([
    (0.0,    0.0,    0.0),
    (0.0,  -330.0,  -65.0),
    (-225.0, 170.0, -135.0),
    (225.0,  170.0, -135.0),
    (-150.0,-150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)

LANDMARK_INDICES: list = [1, 152, 263, 33, 287, 57]


@dataclass
class HeadPose:
    """Container for head pose angles in degrees."""
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    rotation_vector: Optional[np.ndarray] = None
    translation_vector: Optional[np.ndarray] = None


def _extract_euler(
    rotation_vector: np.ndarray,
    translation_vector: np.ndarray,
) -> Tuple[float, float, float]:
    """Extract raw Euler angles from solvePnP output using decomposeProjectionMatrix.

    Args:
        rotation_vector: Rotation vector from solvePnP.
        translation_vector: Translation vector from solvePnP.
    Returns:
        Tuple of (pitch, yaw, roll) in degrees (raw, before baseline correction).
    """
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)
    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]
    return (float(pitch), float(yaw), float(roll))


def _normalize_angle(angle: float) -> float:
    """Normalize an angle to the range [-180, 180].

    Args:
        angle: Angle in degrees.
    Returns:
        Normalized angle in degrees.
    """
    while angle > 180.0:
        angle -= 360.0
    while angle < -180.0:
        angle += 360.0
    return angle


class HeadPoseEstimator:
    """Estimates head pose using facial landmarks and solvePnP.

    Applies a baseline correction so that a person looking straight
    at the camera produces approximately (0, 0, 0) for pitch/yaw/roll.
    """

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 480,
        yaw_limit: float = 20.0,
        pitch_limit: float = 15.0,
    ) -> None:
        """Initialize with camera intrinsic matrix."""
        self.yaw_limit = yaw_limit
        self.pitch_limit = pitch_limit
        focal_length = frame_width
        center = (frame_width / 2.0, frame_height / 2.0)
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Baseline correction — computed on first successful estimate
        self._baseline_pitch: Optional[float] = None
        self._baseline_yaw: Optional[float] = None
        self._baseline_roll: Optional[float] = None
        self._baseline_samples: list = []
        self._baseline_frames_needed: int = 30  # average over first 30 frames

    def estimate(self, landmarks: np.ndarray, frame_width: int, frame_height: int) -> Optional[HeadPose]:
        """Estimate pitch, yaw, roll from landmark array.

        On the first 30 successful frames, collects raw Euler angles
        to establish a baseline. After that, all returned angles
        are corrected so straight-ahead ≈ (0, 0, 0).

        Args:
            landmarks: Array of shape (N, 2) with normalised (x, y) values.
            frame_width: Frame pixel width.
            frame_height: Frame pixel height.
        Returns:
            HeadPose dataclass or None if estimation fails.
        """
        try:
            image_points = np.array(
                [(landmarks[i][0] * frame_width, landmarks[i][1] * frame_height)
                 for i in LANDMARK_INDICES],
                dtype=np.float64,
            )
            success, rotation_vector, translation_vector = cv2.solvePnP(
                MODEL_POINTS_3D, image_points, self.camera_matrix,
                self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                return None

            raw_pitch, raw_yaw, raw_roll = _extract_euler(
                rotation_vector, translation_vector,
            )

            # Collect baseline samples
            if self._baseline_pitch is None:
                self._baseline_samples.append((raw_pitch, raw_yaw, raw_roll))
                if len(self._baseline_samples) >= self._baseline_frames_needed:
                    pitches = [s[0] for s in self._baseline_samples]
                    yaws = [s[1] for s in self._baseline_samples]
                    rolls = [s[2] for s in self._baseline_samples]
                    self._baseline_pitch = float(np.median(pitches))
                    self._baseline_yaw = float(np.median(yaws))
                    self._baseline_roll = float(np.median(rolls))

            # Apply baseline correction
            if self._baseline_pitch is not None:
                pitch = _normalize_angle(raw_pitch - self._baseline_pitch)
                yaw = _normalize_angle(raw_yaw - self._baseline_yaw)
                roll = _normalize_angle(raw_roll - self._baseline_roll)
            else:
                # During baseline collection, return uncorrected small values
                pitch = 0.0
                yaw = 0.0
                roll = 0.0

            return HeadPose(
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                rotation_vector=rotation_vector,
                translation_vector=translation_vector,
            )
        except Exception:
            return None

    def is_distracted(self, pose: HeadPose) -> bool:
        """Return True if yaw or pitch exceeds configured limits."""
        return abs(pose.yaw) > self.yaw_limit or abs(pose.pitch) > self.pitch_limit

    def draw_axes(self, frame: np.ndarray, pose: HeadPose, axis_len: float = 50.0) -> np.ndarray:
        """Draw 3D coordinate axes on frame to visualise head orientation.
        Args:
            frame: BGR image to draw on.
            pose: HeadPose with rotation/translation vectors.
            axis_len: Length of each axis line in mm.
        Returns:
            Frame with axes drawn.
        """
        if pose.rotation_vector is None or pose.translation_vector is None:
            return frame
        try:
            axes_3d = np.float32([
                [axis_len, 0, 0],
                [0, axis_len, 0],
                [0, 0, axis_len],
                [0, 0, 0],
            ])
            axes_2d, _ = cv2.projectPoints(
                axes_3d, pose.rotation_vector, pose.translation_vector,
                self.camera_matrix, self.dist_coeffs,
            )
            axes_2d = axes_2d.astype(int)
            o = tuple(axes_2d[3].ravel())
            cv2.line(frame, o, tuple(axes_2d[0].ravel()), (0, 0, 255), 2)
            cv2.line(frame, o, tuple(axes_2d[1].ravel()), (0, 255, 0), 2)
            cv2.line(frame, o, tuple(axes_2d[2].ravel()), (255, 0, 0), 2)
        except Exception:
            pass
        return frame
