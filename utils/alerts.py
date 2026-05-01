"""
alerts.py — Voice alerts with severity levels using pyttsx3 (non-blocking).
"""
from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    import pyttsx3
    _TTS_AVAILABLE = True
except Exception:
    _TTS_AVAILABLE = False

ALERT_MESSAGES = {
    "score_low":      "Stay alert. Fatigue detected.",
    "score_medium":   "Warning. Please pull over and rest soon.",
    "score_critical": "DANGER. Stop the vehicle immediately.",
    "microsleep":     "Microsleep detected! Wake up!",
    "phone":          "Put down your phone.",
}


@dataclass
class AlertManager:
    """Manages rate-limited, non-blocking voice alerts."""
    cooldown_seconds: int = 8
    enabled: bool = True
    _last_alert_time: float = field(default=0.0, repr=False)
    _last_alert_type: str = field(default="", repr=False)
    _engine: Optional[object] = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    alerts_fired: int = 0

    def __post_init__(self) -> None:
        """Initialise the TTS engine if available."""
        if _TTS_AVAILABLE and self.enabled:
            try:
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", 160)
            except Exception:
                self._engine = None

    def _speak(self, message: str) -> None:
        """Speak a message synchronously (runs in background thread)."""
        if not _TTS_AVAILABLE or self._engine is None:
            return
        try:
            with self._lock:
                self._engine.say(message)
                self._engine.runAndWait()
        except Exception:
            pass

    def trigger(self, alert_type: str) -> bool:
        """Fire an alert if cooldown has elapsed.
        Args:
            alert_type: One of the keys in ALERT_MESSAGES.
        Returns:
            True if the alert was actually fired.
        """
        if not self.enabled:
            return False
        now = time.time()
        if now - self._last_alert_time < self.cooldown_seconds:
            return False
        message = ALERT_MESSAGES.get(alert_type)
        if message is None:
            return False
        self._last_alert_time = now
        self._last_alert_type = alert_type
        self.alerts_fired += 1
        thread = threading.Thread(target=self._speak, args=(message,), daemon=True)
        thread.start()
        return True

    def trigger_by_score(self, score: float) -> bool:
        """Choose and fire the appropriate alert based on attention score."""
        if score < 20:
            return self.trigger("score_critical")
        elif score < 40:
            return self.trigger("score_medium")
        elif score < 60:
            return self.trigger("score_low")
        return False

    def reset(self) -> None:
        """Reset alert counters."""
        self._last_alert_time = 0.0
        self._last_alert_type = ""
        self.alerts_fired = 0
