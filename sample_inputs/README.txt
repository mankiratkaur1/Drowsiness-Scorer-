Sample Inputs
=============

Place your test images or short video clips in this folder.

Suggested test files:
- driver_alert.jpg    : A driver looking straight ahead (alert state)
- driver_tired.jpg    : A driver with partially closed eyes
- driver_phone.jpg    : A driver holding a phone
- demo.mp4            : A short driving clip (10-30 seconds)

To test with a video file:
    python inference.py --source sample_inputs/demo.mp4 --no-calibration

To test with webcam (default):
    python inference.py
