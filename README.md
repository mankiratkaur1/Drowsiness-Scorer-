# Driver Micro-Drowsiness & Distraction Scorer

> Real-time driver attention monitoring that computes a live 0–100 attention score using multiple facial signals, with voice alerts, a professional dashboard, and auto-generated PDF session reports.

---

## Screenshot

```
┌──────────────────────────────┬───────────────────────────────┐
│   Camera feed with:          │  ATTENTION MONITOR            │
│   • Eye contours (green/red) │                               │
│   • Head pose axes (RGB)     │       87  /100                │
│   • Phone bounding box       │  ████████████░░░░░░░          │
│   • Score warning overlay    │                               │
│                              │  EAR:    0.312                │
│                              │  MAR:    0.180                │
│                              │  Yaw:    -3.1 deg             │
│                              │  Pitch:  2.4 deg              │
│                              │  Microsleeps: 0               │
│                              │  Session: 00:04:32            │
│                              │  [DAY MODE]                   │
│                              │                               │
│                              │  Recent Events                │
│                              │  12:31:05 Calibration OK      │
│                              │                               │
│                              │  Distractions (%)             │
│                              │  Eye Closure: 1.2%            │
│                              │  Head Deviation: 0.4%         │
│                              │                               │
│                              │  FPS: 28.3  CAL: OK           │
└──────────────────────────────┴───────────────────────────────┘
```

---

## Installation

```bash
git clone <repo-url>
cd car_project
pip install -r requirements.txt
```

> Python 3.9+ required. On Linux you may also need:  
> `sudo apt-get install espeak` (for pyttsx3 voice alerts)

---

## How to Run

**Webcam (default):**
```bash
python inference.py
```

**Video file:**
```bash
python inference.py --video demo.mp4
```

**With driver name and no calibration:**
```bash
python inference.py --driver-name "Alice" --no-calibration
```

**All options:**
```bash
python inference.py \
  --source 0 \
  --driver-name "Bob" \
  --output-dir ./outputs \
  --no-calibration \
  --no-alert \
  --no-report
```

---

## Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit and generate PDF report |

---

## Command-Line Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--source` / `--video` | `0` | Webcam index or path to video file |
| `--driver-name` | `"Driver"` | Name shown in the PDF report |
| `--no-calibration` | off | Skip 10-second EAR calibration |
| `--no-alert` | off | Disable voice alerts |
| `--no-report` | off | Skip PDF generation on exit |
| `--output-dir` | `./outputs` | Where to save CSV and PDF |

---

## How Scoring Works

The system computes a **rolling 3-second attention score** from 0–100 using a penalty system over a 90-frame sliding window:

| Signal | Penalty / frame | Trigger |
|--------|----------------|---------|
| Soft eye closure | −10 pts | EAR slightly below personal threshold (< threshold × 1.2) |
| Hard eye closure | −30 pts | EAR well below personal threshold |
| Microsleep | −35 pts | Eyes closed for 15–60 frames (0.5–2 seconds) |
| Prolonged closure | −50 pts | Eyes closed > 60 frames (> 2 seconds) |
| Head deviation | −20 pts | Yaw > 20° or Pitch > 15° |
| Yawning | −20 pts | MAR > 0.60 |
| Phone detected | −40 pts | YOLOv8 detects cell phone (COCO class 67, confidence > 50%) |

**Score bands:**
- 🟢 70–100 → Normal, no alert  
- 🟡 40–70 → "Stay alert" voice warning  
- 🔴 20–40 → "Pull over soon" voice warning  
- 💀 0–20 → "STOP THE VEHICLE" voice warning  

### Unique Features

- **Per-User Calibration:** On first run, the system records your natural EAR for ~10 seconds (300 frames) and sets a personalised threshold (`mean_EAR × 0.75`). This compensates for glasses, eye shape, and camera angle. Results are saved to `calibration.json` for reuse.

- **Adaptive Night Mode:** Between 22:00–05:00, all detection thresholds tighten by 15% automatically (multiplied by 0.85), making the system more sensitive to drowsiness during dangerous nighttime hours. The mode is displayed on the dashboard.

- **Severity-Based Voice Alerts:** Uses pyttsx3 for text-to-speech alerts with an 8-second cooldown to prevent repetition. Alert severity scales with the attention score, from gentle reminders to emergency warnings. Alerts run in a separate thread to avoid blocking video processing.

- **Auto PDF Session Report:** When quitting, a professional 3-page PDF report is generated automatically using ReportLab with:
  - Session summary (driver name, duration, safety grade A–F, microsleep count)
  - Score timeline graph with danger zones and event markers
  - Distraction analysis pie chart with personalised recommendations

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/session_YYYY-MM-DD_HH-MM.csv` | Per-frame log (score, EAR, MAR, yaw, pitch, events) |
| `outputs/report_YYYY-MM-DD_HH-MM.pdf` | 3-page PDF: summary, score graph, distraction pie chart |
| `outputs/calibration.json` | Saved personal EAR threshold (reused on next run) |

---

## Project Structure

```
car_project/
├── inference.py              ← Main entry point
├── utils/
│   ├── __init__.py
│   ├── eye_utils.py          ← EAR + blink/microsleep tracking
│   ├── head_pose.py          ← solvePnP pitch/yaw/roll estimation
│   ├── mouth_utils.py        ← MAR yawn detection
│   ├── scorer.py             ← Weighted attention score engine
│   ├── calibration.py        ← Per-user baseline EAR calibration
│   ├── alerts.py             ← Non-blocking voice alerts (pyttsx3)
│   ├── logger.py             ← CSV event logger
│   └── report.py             ← Auto PDF report generator
├── models/                   ← YOLOv8n weights (auto-downloaded)
├── sample_inputs/            ← Test images/videos
├── outputs/                  ← Generated CSVs and PDFs
├── requirements.txt
└── README.md
```

---

## Technical Details

### Detection Pipeline

1. **MediaPipe FaceMesh** (468 landmarks) extracts facial geometry every frame
2. **Eye Aspect Ratio (EAR)** computed from 6 landmarks per eye using the formula `(A + B) / (2 * C)`
3. **Mouth Aspect Ratio (MAR)** computed from lip landmarks (13, 14, 61, 291)
4. **Head Pose** estimated via `cv2.solvePnP` with 6 anchor points and a 3D face model
5. **YOLOv8n** runs every 5th frame for phone detection (COCO class 67)
6. All signals feed into a **weighted penalty system** with a 90-frame rolling average

### Configuration

All parameters are centralized in a `Config` dataclass:

```python
@dataclass
class Config:
    ear_base_threshold: float = 0.25
    mar_threshold: float = 0.60
    yaw_limit: float = 20.0
    pitch_limit: float = 15.0
    night_mode_multiplier: float = 0.85
    rolling_window: int = 90
    alert_cooldown: int = 8
    phone_confidence: float = 0.5
```

---

## Known Limitations

- **Glasses** may reduce EAR accuracy; use `--no-calibration` with the default threshold if results are inconsistent.
- **Low light** degrades MediaPipe face detection; the system shows a warning banner but accuracy is reduced.
- **Sunglasses** block eye detection entirely — face detection will fail.
- **Single face** only; multi-passenger scenarios are not supported.
- YOLO phone detection works best at camera distances of 0.5–2 m.
- Voice alerts require system audio output; headless servers won't produce sound.

---

## Credits

- **MediaPipe FaceMesh** (Google) — 468-point facial landmark detection  
- **YOLOv8** (Ultralytics) — Object detection for phone classification  
- **OpenCV** — Video capture and image rendering  
- **ReportLab** — PDF generation  
- **Matplotlib** — Score timeline and pie chart graphs  
- **pyttsx3** — Cross-platform text-to-speech  
