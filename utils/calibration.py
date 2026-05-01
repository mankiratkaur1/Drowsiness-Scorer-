"""
calibration.py — Per-user EAR baseline calibration with persistence.
"""
from __future__ import annotations
import json
import os
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

CALIBRATION_FILE: str = "calibration.json"
CALIBRATION_FRAMES: int = 300
CALIBRATION_RATIO: float = 0.75


@dataclass
class CalibrationResult:
    """Result of a calibration session."""
    mean_ear: float
    threshold: float
    frame_count: int
    driver_name: str = "Driver"


class Calibrator:
    """Manages per-user EAR baseline calibration."""

    def __init__(
        self,
        output_dir: str = ".",
        driver_name: str = "Driver",
        base_threshold: float = 0.25,
    ) -> None:
        """Initialise calibrator."""
        self.output_dir = output_dir
        self.driver_name = driver_name
        self.base_threshold = base_threshold
        self._calibration_path = os.path.join(output_dir, CALIBRATION_FILE)
        self._ear_buffer: List[float] = []
        self.is_complete: bool = False
        self.result: Optional[CalibrationResult] = None

    def has_saved_calibration(self) -> bool:
        """Return True if a calibration file exists on disk."""
        return os.path.exists(self._calibration_path)

    def load_saved(self) -> Optional[CalibrationResult]:
        """Load a previous calibration from disk."""
        if not self.has_saved_calibration():
            return None
        try:
            with open(self._calibration_path, "r") as f:
                data = json.load(f)
            result = CalibrationResult(
                mean_ear=data["mean_ear"],
                threshold=data["threshold"],
                frame_count=data["frame_count"],
                driver_name=data.get("driver_name", "Driver"),
            )
            self.result = result
            self.is_complete = True
            return result
        except (json.JSONDecodeError, KeyError):
            return None

    def collect_frame(self, ear: float) -> bool:
        """Add an EAR value to the calibration buffer.
        Args:
            ear: EAR value for the current frame.
        Returns:
            True if calibration collection is complete.
        """
        if self.is_complete:
            return True
        self._ear_buffer.append(ear)
        if len(self._ear_buffer) >= CALIBRATION_FRAMES:
            self._finalise()
            return True
        return False

    def _finalise(self) -> None:
        """Compute threshold from buffer and persist to disk."""
        arr = np.array(self._ear_buffer)
        lower = np.percentile(arr, 5)
        upper = np.percentile(arr, 95)
        clean = arr[(arr >= lower) & (arr <= upper)]
        mean_ear = float(np.mean(clean)) if len(clean) > 0 else float(np.mean(arr))
        threshold = mean_ear * CALIBRATION_RATIO
        self.result = CalibrationResult(
            mean_ear=mean_ear,
            threshold=threshold,
            frame_count=len(self._ear_buffer),
            driver_name=self.driver_name,
        )
        self.is_complete = True
        self._save()

    def _save(self) -> None:
        """Write calibration result to JSON file."""
        if self.result is None:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        data = {
            "mean_ear": self.result.mean_ear,
            "threshold": self.result.threshold,
            "frame_count": self.result.frame_count,
            "driver_name": self.result.driver_name,
        }
        with open(self._calibration_path, "w") as f:
            json.dump(data, f, indent=2)

    def get_threshold(self) -> float:
        """Return the personal EAR threshold (or base if not calibrated)."""
        if self.result is not None:
            return self.result.threshold
        return self.base_threshold

    def progress(self) -> float:
        """Return calibration progress as a fraction 0.0-1.0."""
        return min(1.0, len(self._ear_buffer) / CALIBRATION_FRAMES)

    def delete_saved(self) -> None:
        """Delete saved calibration file to force recalibration."""
        if os.path.exists(self._calibration_path):
            os.remove(self._calibration_path)
        self.result = None
        self.is_complete = False
        self._ear_buffer = []
