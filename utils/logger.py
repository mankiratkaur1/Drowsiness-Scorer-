"""
logger.py — CSV event logger for the driving session.
"""
from __future__ import annotations
import csv
import os
import time
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Any

CSV_COLUMNS: List[str] = [
    "timestamp", "elapsed_seconds", "score", "ear", "mar",
    "yaw", "pitch", "phone_detected", "microsleep", "alert_fired", "night_mode",
]
FLUSH_INTERVAL_SECONDS: int = 30


@dataclass
class SessionLogger:
    """Logs per-frame signals to a CSV file."""
    output_dir: str = "./outputs"
    session_start: float = 0.0
    flush_interval: int = FLUSH_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        """Open CSV file and write header row."""
        os.makedirs(self.output_dir, exist_ok=True)
        if self.session_start == 0.0:
            self.session_start = time.time()
        timestamp_str = datetime.fromtimestamp(self.session_start).strftime("%Y-%m-%d_%H-%M")
        self.filepath = os.path.join(self.output_dir, f"session_{timestamp_str}.csv")
        self._rows: List[Dict[str, Any]] = []
        self._last_flush: float = time.time()
        self._file = open(self.filepath, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self._file.flush()

    def log(self, score: float, ear: float, mar: float, yaw: float, pitch: float,
            phone_detected: bool, microsleep: bool, alert_fired: bool, night_mode: bool) -> None:
        """Log a single frame's data."""
        now = time.time()
        row = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "elapsed_seconds": round(now - self.session_start, 2),
            "score": round(score, 1),
            "ear": round(ear, 4),
            "mar": round(mar, 4),
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "phone_detected": int(phone_detected),
            "microsleep": int(microsleep),
            "alert_fired": int(alert_fired),
            "night_mode": int(night_mode),
        }
        self._writer.writerow(row)
        self._rows.append(row)
        if now - self._last_flush >= self.flush_interval:
            self._file.flush()
            self._last_flush = now

    def get_score_timeline(self) -> List[Dict[str, Any]]:
        """Return all logged rows for report generation."""
        return list(self._rows)

    def close(self) -> None:
        """Flush and close the CSV file."""
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass
