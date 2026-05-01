"""
inference.py — Main entry point for Driver Micro-Drowsiness & Distraction Scorer.

Usage:
    python inference.py
    python inference.py --source demo.mp4
    python inference.py --driver-name "Alice" --no-calibration
    python inference.py --no-alert --no-report --output-dir ./my_outputs
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Local utils
from utils.eye_utils import EyeTracker, average_ear
from utils.mouth_utils import MouthTracker, mouth_aspect_ratio
from utils.head_pose import HeadPoseEstimator, HeadPose
from utils.scorer import AttentionScorer, Config, FrameSignals
from utils.calibration import Calibrator
from utils.alerts import AlertManager
from utils.logger import SessionLogger
from utils.report import ReportGenerator

# ─── YOLO (optional – graceful fallback) ────────────────────────────────────
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

COCO_PHONE_CLASS: int = 67
YOLO_MODEL_NAME: str = "yolov8n.pt"

# ─── Night-mode hours ────────────────────────────────────────────────────────
NIGHT_START: int = 22
NIGHT_END: int = 5

# ─── Dashboard colours (BGR) ─────────────────────────────────────────────────
CLR_GREEN  = (0, 220, 80)
CLR_YELLOW = (0, 200, 255)
CLR_RED    = (0, 50, 230)
CLR_CYAN   = (255, 220, 0)
CLR_WHITE  = (255, 255, 255)
CLR_BLACK  = (0, 0, 0)
CLR_DARK   = (20, 20, 30)
CLR_PANEL  = (15, 15, 25)

SIDEBAR_W: int = 320
EVENT_LOG_SIZE: int = 5


# ─── Helpers ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments and return the namespace."""
    parser = argparse.ArgumentParser(
        description="Driver Micro-Drowsiness & Distraction Scorer"
    )
    parser.add_argument("--source", "--video", default="0",
                        help="Camera index (0) or path to video file")
    parser.add_argument("--driver-name", default="Driver",
                        help="Driver name for the PDF report")
    parser.add_argument("--no-calibration", action="store_true",
                        help="Skip calibration, use default thresholds")
    parser.add_argument("--no-alert", action="store_true",
                        help="Disable voice alerts")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip PDF generation on exit")
    parser.add_argument("--output-dir", default="./outputs",
                        help="Directory to save CSV and PDF outputs")
    return parser.parse_args()


def is_night_mode() -> bool:
    """Return True if the current hour falls within night-driving hours."""
    hour = datetime.datetime.now().hour
    return hour >= NIGHT_START or hour < NIGHT_END


def score_color(score: float) -> Tuple[int, int, int]:
    """Return BGR colour for a given attention score.
    Args:
        score: Attention score [0, 100].
    Returns:
        BGR colour tuple.
    """
    if score >= 70:
        return CLR_GREEN
    elif score >= 40:
        return CLR_YELLOW
    return CLR_RED


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS string.
    Args:
        seconds: Number of seconds elapsed.
    Returns:
        Formatted duration string.
    """
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def draw_eye_contours(frame: np.ndarray, landmarks_px: np.ndarray,
                      eye_indices: List[int], color: Tuple[int, int, int]) -> None:
    """Draw a polygon around an eye using landmark pixel coords.
    Args:
        frame: BGR image.
        landmarks_px: Array of (x, y) pixel coordinates for all landmarks.
        eye_indices: Indices of the six eye contour points.
        color: BGR colour for the contour.
    """
    pts = landmarks_px[eye_indices].astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1)


def draw_sidebar(
    sidebar: np.ndarray,
    score: float,
    ear: float,
    mar: float,
    yaw: float,
    pitch: float,
    microsleep_count: int,
    session_elapsed: float,
    night_mode: bool,
    event_log: Deque[str],
    distraction_pct: dict,
    fps: float,
    calibrated: bool,
    phone_detected: bool,
) -> None:
    """Render the right-panel stats sidebar onto a pre-allocated image.
    Args:
        sidebar: BGR image of shape (H, SIDEBAR_W, 3) to draw onto.
        score: Current attention score.
        ear: Current EAR value.
        mar: Current MAR value.
        yaw: Current yaw angle.
        pitch: Current pitch angle.
        microsleep_count: Number of microsleeps this session.
        session_elapsed: Seconds since session start.
        night_mode: Whether night mode is active.
        event_log: Deque of recent event strings.
        distraction_pct: Dict of distraction percentages.
        fps: Current processing FPS.
        calibrated: Whether calibration is complete.
        phone_detected: Whether a phone is visible this frame.
    """
    sidebar[:] = CLR_PANEL
    W = sidebar.shape[1]
    y = 20

    # Title
    cv2.putText(sidebar, "ATTENTION MONITOR", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, CLR_CYAN, 1, cv2.LINE_AA)
    y += 8
    cv2.line(sidebar, (10, y), (W - 10, y), (60, 60, 80), 1)
    y += 20

    # Large score number
    col = score_color(score)
    score_str = f"{int(score):3d}"
    cv2.putText(sidebar, score_str, (20, y + 55), cv2.FONT_HERSHEY_SIMPLEX,
                2.8, col, 4, cv2.LINE_AA)
    cv2.putText(sidebar, "/100", (150, y + 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, CLR_WHITE, 1, cv2.LINE_AA)
    y += 70

    # Animated score bar
    bar_x, bar_y, bar_w, bar_h = 10, y, W - 20, 14
    cv2.rectangle(sidebar, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 70), -1)
    fill_w = int(bar_w * (score / 100.0))
    cv2.rectangle(sidebar, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), col, -1)
    cv2.rectangle(sidebar, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 100), 1)
    y += 28

    # Stats block
    def stat_line(label: str, value: str, color=CLR_WHITE) -> None:
        nonlocal y
        cv2.putText(sidebar, f"{label}:", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (160, 160, 180), 1, cv2.LINE_AA)
        cv2.putText(sidebar, value, (140, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
        y += 18

    stat_line("EAR", f"{ear:.3f}")
    stat_line("MAR", f"{mar:.3f}", CLR_YELLOW if mar > 0.6 else CLR_WHITE)
    stat_line("Yaw", f"{yaw:.1f} deg", CLR_RED if abs(yaw) > 20 else CLR_WHITE)
    stat_line("Pitch", f"{pitch:.1f} deg", CLR_RED if abs(pitch) > 15 else CLR_WHITE)
    stat_line("Microsleeps", str(microsleep_count),
              CLR_RED if microsleep_count > 0 else CLR_GREEN)
    stat_line("Session", format_duration(session_elapsed))
    y += 4

    # Night / Day mode banner
    if night_mode:
        cv2.rectangle(sidebar, (10, y), (W - 10, y + 22), (0, 60, 120), -1)
        cv2.putText(sidebar, "  NIGHT MODE ACTIVE", (12, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(sidebar, (10, y), (W - 10, y + 22), (0, 80, 0), -1)
        cv2.putText(sidebar, "  DAY MODE", (12, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_GREEN, 1, cv2.LINE_AA)
    y += 30

    # Phone alert banner
    if phone_detected:
        cv2.rectangle(sidebar, (10, y), (W - 10, y + 22), (0, 0, 180), -1)
        cv2.putText(sidebar, "  PHONE DETECTED!", (12, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1, cv2.LINE_AA)
        y += 28

    y += 4
    cv2.line(sidebar, (10, y), (W - 10, y), (60, 60, 80), 1)
    y += 12

    # Event log
    cv2.putText(sidebar, "Recent Events", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, CLR_CYAN, 1, cv2.LINE_AA)
    y += 16
    for evt in list(event_log)[-EVENT_LOG_SIZE:]:
        cv2.putText(sidebar, evt[:36], (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 180), 1, cv2.LINE_AA)
        y += 14

    y += 6
    cv2.line(sidebar, (10, y), (W - 10, y), (60, 60, 80), 1)
    y += 12

    # Distraction breakdown
    cv2.putText(sidebar, "Distractions (%)", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, CLR_CYAN, 1, cv2.LINE_AA)
    y += 16
    for k, v in distraction_pct.items():
        label = k.replace("_", " ").title()
        cv2.putText(sidebar, f"{label}: {v:.1f}%", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 180), 1, cv2.LINE_AA)
        y += 14

    # Bottom bar: FPS + calibration
    bh = sidebar.shape[0]
    cv2.line(sidebar, (0, bh - 22), (W, bh - 22), (60, 60, 80), 1)
    cv2.putText(sidebar, f"FPS: {fps:.1f}  CAL: {'OK' if calibrated else 'DEFAULT'}",
                (10, bh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 140, 160), 1, cv2.LINE_AA)


def draw_score_warning(frame: np.ndarray, score: float) -> None:
    """Draw a full-frame red/yellow alert overlay for low scores.
    Args:
        frame: BGR image to draw on in-place.
        score: Current attention score.
    """
    if score < 40:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]),
                      (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
        label = "DANGER — STOP VEHICLE" if score < 20 else "WARNING — PULL OVER"
        cv2.putText(frame, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (80, 80, 255), 2, cv2.LINE_AA)
    elif score < 60:
        cv2.putText(frame, "STAY ALERT", (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 255), 2, cv2.LINE_AA)


def draw_calibration_overlay(frame: np.ndarray, progress: float) -> None:
    """Draw calibration progress overlay on the camera frame.
    Args:
        frame: BGR image.
        progress: Fraction 0.0-1.0 of calibration completion.
    """
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]),
                  (20, 20, 50), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    h, w = frame.shape[:2]
    cv2.putText(frame, "CALIBRATING...", (w // 2 - 120, h // 2 - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, CLR_CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, "Look straight ahead at the camera",
                (w // 2 - 175, h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, CLR_WHITE, 1, cv2.LINE_AA)
    # Progress bar
    bw = int(w * 0.7)
    bx = (w - bw) // 2
    by = h // 2 + 25
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 18), (50, 50, 80), -1)
    cv2.rectangle(frame, (bx, by), (bx + int(bw * progress), by + 18), CLR_CYAN, -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 18), (100, 100, 130), 1)
    pct = int(progress * 100)
    cv2.putText(frame, f"{pct}%", (bx + bw // 2 - 15, by + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_BLACK, 1, cv2.LINE_AA)


def check_low_brightness(frame: np.ndarray, threshold: int = 50) -> bool:
    """Return True if the frame is too dark for reliable detection.
    Args:
        frame: BGR image.
        threshold: Pixel brightness value below which we warn.
    Returns:
        True if frame brightness is below threshold.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < threshold


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    """Entry point — sets up all modules and runs the main inference loop."""
    args = parse_args()

    # ── Output directory ──────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Config ────────────────────────────────────────────────────────────
    config = Config()

    # ── Open video source ─────────────────────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        print("  For webcam try --source 0")
        print("  For a video file try --source path/to/file.mp4")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Source opened: {frame_w}x{frame_h}")

    # ── MediaPipe FaceMesh ────────────────────────────────────────────────
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ── YOLO phone detector ───────────────────────────────────────────────
    yolo_model = None
    if _YOLO_AVAILABLE:
        try:
            models_dir = os.path.join(os.path.dirname(__file__), "models")
            os.makedirs(models_dir, exist_ok=True)
            yolo_model = YOLO(YOLO_MODEL_NAME)
            print("[INFO] YOLOv8n loaded for phone detection.")
        except Exception as e:
            print(f"[WARN] YOLO unavailable: {e}. Phone detection disabled.")

    # ── Utility modules ───────────────────────────────────────────────────
    eye_tracker = EyeTracker(threshold=config.ear_base_threshold)
    mouth_tracker = MouthTracker(threshold=config.mar_threshold)
    pose_estimator = HeadPoseEstimator(frame_w, frame_h, config.yaw_limit, config.pitch_limit)
    scorer = AttentionScorer(config)
    alert_manager = AlertManager(cooldown_seconds=config.alert_cooldown, enabled=not args.no_alert)

    # ── Session logger ────────────────────────────────────────────────────
    session_start = time.time()
    session_logger = SessionLogger(output_dir=args.output_dir, session_start=session_start)

    # ── Calibration ───────────────────────────────────────────────────────
    calibrator = Calibrator(
        output_dir=args.output_dir,
        driver_name=args.driver_name,
        base_threshold=config.ear_base_threshold,
    )
    skip_calibration = args.no_calibration
    if not skip_calibration and calibrator.has_saved_calibration():
        answer = input("[CAL] Previous calibration found. Use it? [y/n]: ").strip().lower()
        if answer == "y":
            calibrator.load_saved()
            print(f"[CAL] Loaded: threshold={calibrator.get_threshold():.4f}")
        else:
            calibrator.delete_saved()

    if skip_calibration:
        calibrator.is_complete = True
        print("[CAL] Calibration skipped — using default threshold.")

    ear_threshold = calibrator.get_threshold()
    eye_tracker.threshold = ear_threshold

    # ── Night mode ────────────────────────────────────────────────────────
    night_mode = is_night_mode()
    if night_mode:
        ear_threshold *= config.night_mode_multiplier
        eye_tracker.threshold = ear_threshold
        config.yaw_limit *= config.night_mode_multiplier
        config.pitch_limit *= config.night_mode_multiplier
        print("[INFO] Night mode activated — thresholds tightened.")

    last_night_check = time.time()
    NIGHT_CHECK_INTERVAL = 1800  # 30 minutes

    # ── State ─────────────────────────────────────────────────────────────
    event_log: Deque[str] = deque(maxlen=EVENT_LOG_SIZE)
    score_history: List[float] = []
    current_score: float = 100.0
    peak_drowsy_time: Optional[str] = None
    peak_drowsy_score: float = 100.0

    # FPS tracking
    fps_counter = 0
    fps_display = 0.0
    fps_time = time.time()

    # YOLO runs every N frames to keep performance up
    YOLO_EVERY_N = 3
    frame_count = 0
    phone_detected = False
    phone_persist_frames = 0
    PHONE_PERSIST_DURATION = 15  # keep phone flag active for N frames after detection

    print(f"\n[INFO] Driver: {args.driver_name}")
    print("[INFO] Press  Q  or  ESC  to quit and generate report.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video source.")
                break

            frame_count += 1
            fps_counter += 1
            now = time.time()

            # FPS
            if now - fps_time >= 1.0:
                fps_display = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now

            # Night mode refresh
            if now - last_night_check >= NIGHT_CHECK_INTERVAL:
                night_mode = is_night_mode()
                last_night_check = now

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = face_mesh.process(frame_rgb)
            frame_rgb.flags.writeable = True

            # Low brightness check
            low_light = check_low_brightness(frame)
            if low_light:
                cv2.putText(frame, "Low light — accuracy reduced", (10, frame_h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLR_YELLOW, 1, cv2.LINE_AA)

            ear = config.ear_base_threshold + 0.05  # safe default above threshold
            mar = 0.0
            yaw = 0.0
            pitch = 0.0
            head_distracted = False
            pose: Optional[HeadPose] = None

            if results.multi_face_landmarks:
                face_lm = results.multi_face_landmarks[0]

                # Build normalised landmark array (N, 2)
                lm_norm = np.array(
                    [(lm.x, lm.y) for lm in face_lm.landmark], dtype=np.float32
                )
                # Pixel coords for drawing
                lm_px = np.column_stack([
                    lm_norm[:, 0] * frame_w,
                    lm_norm[:, 1] * frame_h,
                ]).astype(np.float32)

                # EAR & blink
                ear = average_ear(lm_norm)
                eyes_closed, blink_evt, microsleep_evt = eye_tracker.update(ear)
                if microsleep_evt:
                    event_log.append(f"{datetime.datetime.now().strftime('%H:%M:%S')} Microsleep!")
                    alert_manager.trigger("microsleep")

                # MAR & yawn
                mar = mouth_aspect_ratio(lm_norm)
                yawn_evt = mouth_tracker.update(mar)
                if yawn_evt:
                    event_log.append(f"{datetime.datetime.now().strftime('%H:%M:%S')} Yawn")

                # Head pose
                pose = pose_estimator.estimate(lm_norm, frame_w, frame_h)
                if pose:
                    yaw = pose.yaw
                    pitch = pose.pitch
                    head_distracted = pose_estimator.is_distracted(pose)
                    if head_distracted and frame_count % 30 == 0:
                        event_log.append(
                            f"{datetime.datetime.now().strftime('%H:%M:%S')} Head off"
                        )
                    pose_estimator.draw_axes(frame, pose)

                # Calibration collection
                if not calibrator.is_complete:
                    done = calibrator.collect_frame(ear)
                    if done:
                        ear_threshold = calibrator.get_threshold()
                        eye_tracker.threshold = ear_threshold
                        print(f"[CAL] Done! Personal threshold: {ear_threshold:.4f}")
                        event_log.append("Calibration complete")

                # Draw eye contours
                eye_col = CLR_RED if eyes_closed else (CLR_YELLOW if ear < ear_threshold * 1.2 else CLR_GREEN)
                draw_eye_contours(frame, lm_px, eye_tracker.get_eye_contour_indices("left"), eye_col)
                draw_eye_contours(frame, lm_px, eye_tracker.get_eye_contour_indices("right"), eye_col)

            else:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, CLR_YELLOW, 2, cv2.LINE_AA)

            # YOLO phone detection (every N frames)
            if yolo_model is not None and frame_count % YOLO_EVERY_N == 0:
                try:
                    yolo_results = yolo_model(frame, verbose=False, conf=config.phone_confidence)
                    found_phone_this_frame = False
                    for r in yolo_results:
                        if r.boxes is not None:
                            for box in r.boxes:
                                if int(box.cls[0]) == COCO_PHONE_CLASS:
                                    found_phone_this_frame = True
                                    phone_persist_frames = PHONE_PERSIST_DURATION
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_RED, 2)
                                    conf_val = float(box.conf[0])
                                    cv2.putText(frame, f"PHONE {conf_val:.0%}", (x1, y1 - 6),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, CLR_RED, 2)
                    if found_phone_this_frame:
                        phone_detected = True
                        alert_manager.trigger("phone")
                        event_log.append(f"{datetime.datetime.now().strftime('%H:%M:%S')} Phone!")
                except Exception:
                    pass

            # Phone detection persistence
            if phone_persist_frames > 0:
                phone_persist_frames -= 1
                phone_detected = True
            else:
                phone_detected = False

            # Build frame signals
            signals = FrameSignals(
                ear=ear,
                mar=mar,
                yaw=yaw,
                pitch=pitch,
                eyes_closed=eye_tracker.closure_frames > 0,
                is_microsleeping=eye_tracker.is_microsleeping,
                is_prolonged=eye_tracker.is_prolonged_closure(),
                is_yawning=mouth_tracker.is_yawning,
                phone_detected=phone_detected,
                threshold=ear_threshold,
            )

            # Score (only when calibrated)
            alert_fired = False
            if calibrator.is_complete:
                current_score = scorer.update(signals)
                score_history.append(current_score)
                alert_fired = alert_manager.trigger_by_score(current_score)
                if alert_fired and current_score < peak_drowsy_score:
                    peak_drowsy_score = current_score
                    peak_drowsy_time = datetime.datetime.now().strftime("%H:%M:%S")

            # Log frame
            session_logger.log(
                score=current_score,
                ear=ear,
                mar=mar,
                yaw=yaw,
                pitch=pitch,
                phone_detected=phone_detected,
                microsleep=eye_tracker.is_microsleeping,
                alert_fired=alert_fired,
                night_mode=night_mode,
            )

            # ── Build dashboard frame ───────────────────────────────────
            # Score warning overlay on camera feed
            if calibrator.is_complete:
                draw_score_warning(frame, current_score)

            # Calibration overlay (while collecting)
            if not calibrator.is_complete:
                draw_calibration_overlay(frame, calibrator.progress())

            # Resize camera feed to fixed height
            target_h = 480
            aspect = frame_w / frame_h
            cam_w = int(target_h * aspect)
            frame_resized = cv2.resize(frame, (cam_w, target_h))

            # Sidebar
            sidebar = np.zeros((target_h, SIDEBAR_W, 3), dtype=np.uint8)
            elapsed = now - session_start
            draw_sidebar(
                sidebar=sidebar,
                score=current_score,
                ear=ear,
                mar=mar,
                yaw=yaw,
                pitch=pitch,
                microsleep_count=eye_tracker.microsleep_count,
                session_elapsed=elapsed,
                night_mode=night_mode,
                event_log=event_log,
                distraction_pct=scorer.get_distraction_percentages(),
                fps=fps_display,
                calibrated=calibrator.is_complete,
                phone_detected=phone_detected,
            )

            # Combine
            dashboard = np.hstack([frame_resized, sidebar])
            cv2.imshow("Driver Micro-Drowsiness & Distraction Scorer", dashboard)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                print("\n[INFO] Quit requested.")
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()
        session_logger.close()

        print("[INFO] Session ended.")

        # ── Generate PDF report ───────────────────────────────────────
        if not args.no_report and score_history:
            print("[INFO] Generating PDF report...")
            avg_score = float(np.mean(score_history))
            danger_min = scorer.get_danger_minutes(fps=fps_display if fps_display > 0 else 30.0)
            rg = ReportGenerator(
                output_dir=args.output_dir,
                driver_name=args.driver_name,
                session_start=session_start,
            )
            try:
                pdf_path = rg.generate(
                    rows=session_logger.get_score_timeline(),
                    distraction_percentages=scorer.get_distraction_percentages(),
                    microsleep_count=eye_tracker.microsleep_count,
                    alerts_fired=alert_manager.alerts_fired,
                    avg_score=avg_score,
                    danger_minutes=danger_min,
                    peak_drowsy_time=peak_drowsy_time,
                )
                print(f"[INFO] PDF saved: {pdf_path}")
            except Exception as e:
                print(f"[WARN] PDF generation failed: {e}")
        print(f"[INFO] CSV log: {session_logger.filepath}")
        print("[INFO] Done. Drive safely!")


if __name__ == "__main__":
    main()
