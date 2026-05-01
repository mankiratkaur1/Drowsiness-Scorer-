"""
Utility script to generate a synthetic test video for the drowsiness scorer.
Run: python sample_inputs/generate_test_video.py
"""
import cv2
import numpy as np

out = cv2.VideoWriter(
    "sample_inputs/demo_synthetic.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    30, (640, 480)
)
for i in range(150):  # 5 seconds at 30fps
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Gradient background
    frame[:] = (20, 30, 40)
    cv2.putText(frame, "SYNTHETIC TEST FRAME", (100, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
    cv2.putText(frame, f"Frame {i+1}/150", (200, 280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
    out.write(frame)
out.release()
print("Generated sample_inputs/demo_synthetic.mp4")
