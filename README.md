# Driver Monitor

A real-time, multi-modal driver drowsiness and distraction detection system built on MediaPipe's current Tasks API. Fuses Eye Aspect Ratio (EAR), model-predicted blendshape scores, rolling PERCLOS (P80), microsleep detection, yawn detection, and head-pose estimation into an explainable rule-based risk engine.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![MediaPipe](https://img.shields.io/badge/MediaPipe-1.5.0-green) ![Tests](https://img.shields.io/badge/Tests-28%20passing-brightgreen) ![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Demo

```
┌─────────────────────────────────────────┐
│ DROWSY / DISTRACTED          24.3 FPS   │
├─────────────────────────────────────────┤
│ EAR ▁▂▃▄▃▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁  │
│ PERCLOS: 18.4% ████████████░░░░░░░░░░  │
│ yaw +0  pitch -3   yawns/60s 2          │
│                                         │
│ PERCLOS 18.40% >= drowsy threshold      │
└─────────────────────────────────────────┘
```

---

## Why this project

Most "driver drowsiness" tutorials on GitHub share the same three problems:

1. They use `mediapipe.solutions.face_mesh` — a legacy API that **no longer exists** in current MediaPipe releases (`AttributeError: module 'mediapipe' has no attribute 'solutions'` on `mediapipe>=0.10.18`).
2. They stop at a naive "EAR below threshold for N frames" rule, which is not how commercial or research-grade DMS products work.
3. They estimate head pose by fitting `cv2.solvePnP` to 6 hand-picked landmarks — fragile under real webcam conditions.

This project uses the current **Tasks API** (`mediapipe.tasks.python.vision.FaceLandmarker`) throughout, which also unlocks two signals the legacy API never exposed:

- `output_facial_transformation_matrixes=True` — a model-estimated 4×4 head-pose transform per frame, more stable than a 6-point `solvePnP` fit.
- `output_face_blendshapes=True` — 52 ARKit-compatible blendshape scores (`eyeBlinkLeft/Right`, `jawOpen`, …) used as a second, independent signal alongside geometric EAR/MAR.

---

## Features

| Signal | Method |
|---|---|
| Eye closure | Geometric EAR + blendshape OR-ensemble |
| Drowsiness | Rolling PERCLOS (P80) over a 60 s window |
| Microsleep | Single-closure duration timer (> 0.5 s) |
| Yawn | Geometric MAR + `jawOpen` blendshape, sustained ≥ 0.6 s |
| Head pose | Model-native 4×4 transform matrix → yaw / pitch / roll |
| Risk fusion | Explainable rule engine → NORMAL / WARNING / DANGER + human-readable reasons |
| Dashboard | EAR sparkline, PERCLOS gauge, alert banner, FPS counter |
| Logging | Per-frame CSV export |

---

## Architecture

```
Camera / video file
       │
       ▼
FacePipeline          (src/face_pipeline.py)
  MediaPipe FaceLandmarker — Tasks API, VIDEO mode
  → 478 landmarks · 52 blendshapes · 4×4 head-pose matrix
       │
       ▼
FrameProcessor        (src/processor.py)
  ├─ geometric EAR ──────────────────────┐
  ├─ blendshape eyeBlink score           ├─► eyes_closed (OR-ensemble)
  │                                      ┘
  ├─ PerclosTracker  → rolling 60 s PERCLOS (P80)
  ├─ BlinkCounter    → closure duration → microsleep (> 0.5 s)
  ├─ MAR + jawOpen blendshape → SustainedCondition → yawn events
  └─ head_pose_from_matrix → yaw/pitch → SustainedCondition → distraction
       │
       ▼
RiskEngine            (src/risk_engine.py)
  Explainable rule fusion → NORMAL / WARNING / DANGER + reasons
       │
       ▼
overlay.py  — dashboard rendering (EAR sparkline, PERCLOS gauge, alert banner, FPS)
run_demo.py — camera loop + CSV logging
```

Every component above `RiskEngine` is a **pure function or small stateful class with no MediaPipe/OpenCV dependency** (`src/metrics.py`), which is what makes the 28-test suite possible without a camera.

---

## Quickstart

**Requirements:** Python 3.9+, a webcam, internet access (to download the model once).

```bash
git clone https://github.com/<you>/driver-monitor.git
cd driver-monitor
pip install -r requirements.txt
python download_model.py          # ~3.8 MB, one-time download
python run_demo.py --source 0     # live webcam
```

**No webcam? Run the full synthetic self-test instead:**

```bash
pip install -r requirements.txt   # mediapipe/opencv not required for this mode
python run_demo.py --selftest
```

Expected output:
```
Self-test: simulated 40s of driver data (1200 frames) in 2.06s wall time (582 frames/sec).
Alert levels observed: ['DANGER - MICROSLEEP', 'DROWSY / DISTRACTED', 'NORMAL']
First DANGER at simulated t=5.57s (expected: shortly after the 5.0-6.2s synthetic microsleep)
WARNING observed across 626 frames, first at t=5.27s, last at t=39.97s

SELF-TEST PASSED
```

**Optional flags:**

```bash
python run_demo.py --source 0 --log drive_log.csv --seconds 120
python run_demo.py --source path/to/video.mp4
python run_demo.py --selftest --log selftest_log.csv
```

Press `q` to quit the live window.

---

## Running the tests

```bash
pip install pytest
pytest tests/ -v
```

28 tests, all passing. No camera or model file required.

---

## Project structure

```
driver-monitor/
├── src/
│   ├── constants.py       # All tunable thresholds with literature citations
│   ├── face_pipeline.py   # MediaPipe Tasks API wrapper (FaceLandmarker)
│   ├── metrics.py         # Pure signal-processing: EAR, PERCLOS, blink, head pose
│   ├── processor.py       # Per-frame fusion of all signals
│   ├── risk_engine.py     # Explainable rule-based alert engine
│   └── overlay.py         # OpenCV dashboard rendering
├── tests/
│   ├── test_metrics.py    # EAR/MAR, PERCLOS, blink, head-pose round-trip
│   ├── test_processor.py  # Full pipeline with synthetic FaceResult objects
│   └── test_risk_engine.py# Rule fusion and hysteresis
├── download_model.py      # Fetches face_landmarker.task from Hugging Face
├── run_demo.py            # Entry point: live webcam, video file, or --selftest
└── requirements.txt
```

---

## Thresholds and tuning

Every threshold lives in `src/constants.py` with its literature source and an explanation of why it is a tunable operating point rather than a universal constant. Key values:

| Parameter | Default | Source |
|---|---|---|
| `EAR_THRESHOLD` | 0.18 | Soukupová & Čech (2016); LearnOpenCV port |
| `PERCLOS_DROWSY_THRESHOLD` | 0.15 | NHTSA DOT HS 808 762; Wierwille (1999) |
| `MICROSLEEP_MIN_DURATION_S` | 0.5 s | Standard clinical definition |
| `HEAD_YAW_DISTRACTION_DEG` | 25° | Tunable operating point |
| `YAWN_MIN_DURATION_S` | 0.6 s | Tunable operating point |

---

## Testing approach

**Tier 1 — automated, no hardware required (28 tests, all passing):**

- `tests/test_metrics.py` — EAR/MAR formula correctness, head-pose rotation-matrix round-trip (caught a real yaw/pitch axis-mislabeling bug during development), PERCLOS integral correctness including eviction/decay, blink vs. microsleep timing.
- `tests/test_risk_engine.py` — rule fusion logic and hysteresis.
- `tests/test_processor.py` — full per-frame fusion pipeline fed synthetic `FaceResult` objects.
- `python run_demo.py --selftest` — end-to-end synthetic scenario (microsleep → recovery → head-turn → yawning) through the entire pipeline including dashboard rendering and CSV logging.

**Tier 2 — requires webcam + model file:**

- `python run_demo.py --source 0` — live inference via MediaPipe FaceLandmarker.

---

## References

- Soukupová & Čech, *Real-Time Eye Blink Detection Using Facial Landmarks* (2016) — EAR formula and 6-point eye landmark indices.
- Wierwille (1999); Dinges & Mallis (1998); NHTSA DOT HS 808 762 — [*PERCLOS: A Valid Psychophysiological Measure of Alertness*](https://rosap.ntl.bts.gov/view/dot/113).
- [*PERCLOS-based technologies for detecting drowsiness*](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/) (2023).
- [*A Real-Time Driver Drowsiness Detection System Using MediaPipe and Eye Aspect Ratio*](https://arxiv.org/pdf/2511.13618) (Nov 2025) — independent validation of the EAR-threshold approach (92% accuracy, < 1 s response, 20–25 FPS on CPU).
- [Google MediaPipe Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python) — Tasks API reference.

---

## License

MIT
