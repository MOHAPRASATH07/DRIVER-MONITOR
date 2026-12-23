# Real-Time Multi-Modal Driver Monitoring System (DMS)

A webcam-based driver monitoring system that fuses eye-closure, blink/
microsleep, yawn, and head-pose signals into a single explainable
drowsiness/distraction alert, using the same class of technique (PERCLOS,
EAR, head-pose-from-video) found in commercial driver-monitoring products
and FMCSA/NHTSA fatigue research — built on the current (not deprecated)
MediaPipe API.

## Why this project, and why it's not a copy of the usual tutorial

Searching "driver drowsiness detection mediapipe" turns up dozens of
near-identical tutorials, almost all of which:

1. Use `mediapipe.solutions.face_mesh` + manual geometric EAR only.
2. Estimate head pose (if at all) with `cv2.solvePnP` against 6 points.
3. Were never checked against the currently installed `mediapipe`
   package version.

Point 3 turned out to matter a lot. On `mediapipe==0.10.32` (verified
directly, Dec 2026):

```
>>> import mediapipe as mp
>>> mp.solutions
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

The legacy API most tutorials use **no longer exists**. The supported
surface is the Tasks API (`mediapipe.tasks.python.vision.FaceLandmarker`),
which this project uses throughout (`src/face_pipeline.py`). That API
also exposes two things the legacy one never did, which this project
uses as first-class signals rather than reimplementing by hand:

- `output_facial_transformation_matrixes=True` — a model-estimated 4x4
  head-pose transform per frame (used for yaw/pitch distraction
  detection, instead of a 6-point `solvePnP` fit).
- `output_face_blendshapes=True` — 52 ARKit-compatible blendshape scores
  (`eyeBlinkLeft/Right`, `jawOpen`, ...) computed by the model itself,
  used as a second, independent signal alongside the classic geometric
  EAR/MAR.

The project also implements **PERCLOS (P80)**, the actual metric used in
NHTSA/FMCSA-funded fatigue research and in commercial PERCLOS-based
products — not just a naive "EAR below X for Y frames" rule, which is
what most tutorials stop at.

## Architecture

```
 Camera / video file
        │
        ▼
 FacePipeline (src/face_pipeline.py)
   MediaPipe FaceLandmarker (Tasks API, VIDEO mode)
   → 478 landmarks, 52 blendshapes, 4x4 head-pose matrix
        │
        ▼
 FrameProcessor (src/processor.py)
   ├─ geometric EAR (metrics.eye_aspect_ratio)  ─┐
   ├─ blendshape eyeBlink score                   ├─► eyes_closed (OR-ensemble)
   │                                              ┘
   ├─ PerclosTracker  → rolling 60s PERCLOS (P80)
   ├─ BlinkCounter    → blink duration → microsleep (>0.5s closed)
   ├─ geometric MAR + jawOpen blendshape → SustainedCondition → yawn events
   └─ head_pose_from_matrix → yaw/pitch → SustainedCondition → distraction
        │
        ▼
 RiskEngine (src/risk_engine.py)
   explainable rule fusion → NORMAL / WARNING / DANGER + human-readable reasons
        │
        ▼
 overlay.py (dashboard: alert banner, EAR sparkline, PERCLOS gauge, FPS)
 + CSV event log (run_demo.py)
```

Every box above `RiskEngine` is a **pure function or small stateful
class with no MediaPipe/OpenCV dependency** (`src/metrics.py`), which is
what makes the test suite below possible without a camera.

## How this was actually tested (read this before trusting the numbers)

This was built in a sandboxed Linux dev environment with **no camera and
no outbound network access beyond package registries** (not even
`raw.githubusercontent.com` or `storage.googleapis.com` — both were
tried and blocked). That shaped the testing strategy honestly, in two
tiers:

**Tier 1 — fully verified here, 28 automated tests, all passing
(`pytest tests/`):**
- `tests/test_metrics.py` — EAR/MAR formula correctness, a from-scratch
  rotation-matrix round-trip test for `head_pose_from_matrix` (this
  caught a real yaw/pitch axis-mislabeling bug during development — see
  git-style commit notes in the code comments), PERCLOS integral
  correctness (including eviction/decay), blink vs. microsleep timing.
- `tests/test_risk_engine.py` — the rule fusion logic and hysteresis.
- `tests/test_processor.py` — the full per-frame fusion pipeline fed
  synthetic `FaceResult` objects (hand-built landmark/blendshape/
  transform-matrix data), which is everything in the architecture
  diagram **except** the actual MediaPipe inference call.
- `python run_demo.py --selftest` — an end-to-end synthetic scenario
  (alert → microsleep → recovery → head-turn distraction → yawning)
  run through the *entire* pipeline including dashboard rendering and
  CSV logging, asserting that DANGER and WARNING states are reached
  when and only when expected. Also reports raw pipeline throughput on
  whatever machine you run it on (>4000 synthetic frames/sec on the dev
  machine, since no actual model inference is happening in this mode —
  see Tier 2 for real-world FPS expectations).

**Tier 2 — verified against primary sources, but NOT run live here
(requires a webcam + the downloaded model file, i.e. requires you to run
it on your own machine):**
- `FacePipeline` (`src/face_pipeline.py`) was checked line-by-line
  against the installed `mediapipe` package's actual API surface
  (`FaceLandmarkerOptions.__init__` signature introspected directly —
  not assumed from memory) and against Google's current official docs.
  Calling it with a deliberately-missing model path produces exactly
  `FileNotFoundError: Unable to open file at /nonexistent/model.task` —
  i.e. it fails at the model-loading step, not from an API mismatch,
  confirming the integration code itself is correctly wired.
- The actual model file (`face_landmarker.task`, ~a few MB) could not be
  downloaded in this sandbox (network blocked), so real face detection
  accuracy on a real camera has **not** been measured by me — run
  `python download_model.py && python run_demo.py --source 0` on your
  own machine to see it live, and treat the EAR/PERCLOS/head-pose
  threshold defaults in `src/constants.py` as calibrated starting points
  (documented with their literature sources), not guaranteed-correct
  for your camera/lighting/face.

I'm telling you this directly instead of presenting simulated numbers as
if they were a live webcam demo. If you want to close this gap before
an interview, it's a 5-minute step on your own machine (see Quickstart).

## Sources / reverse-engineering notes

- EAR formula & the 6 eye-landmark indices: Soukupová & Čech, *Real-Time
  Eye Blink Detection Using Facial Landmarks* (2016); MediaPipe port
  verified against
  [LearnOpenCV's driver-drowsiness implementation](https://learnopencv.com/driver-drowsiness-detection-using-mediapipe-in-python/).
- Head-pose 6-point fallback indices: community reference
  ([gist](https://gist.github.com/khalidmeister/ea292150905d748457d8f6c19ec095c3));
  **not the primary signal used** — see above.
- PERCLOS / P80 definition (% time eyes >80% closed, conventionally
  measured per minute): Wierwille (1999); Dinges & Mallis (1998); NHTSA
  DOT HS 808 762,
  [*PERCLOS: A Valid Psychophysiological Measure of Alertness*](https://rosap.ntl.bts.gov/view/dot/113);
  summarized in [*PERCLOS-based technologies for detecting drowsiness*](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/)
  (2023), which also notes the literature does **not** converge on one
  universal numeric drowsy cutoff — hence `PERCLOS_DROWSY_THRESHOLD` in
  `src/constants.py` is documented as a tunable operating point, not a
  hard scientific constant.
- MediaPipe Tasks API usage (`FaceLandmarkerOptions`, `detect_for_video`,
  blendshape/transformation-matrix outputs): verified against
  [Google's official Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python)
  and the installed package's own introspected method signature — not
  from memory, since the API changed from the commonly-tutorialized
  legacy `solutions` namespace.
- Model file hosting: current official link is on Hugging Face
  (`https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task`),
  **not** the older `storage.googleapis.com` URLs you'll see in some
  blog posts — Google moved hosting for this bundle.
- Recent related academic work independently confirms the broad
  EAR-threshold-and-timer approach works in practice (92% detection
  accuracy, <1s response time, 20–25 FPS on a mid-range CPU, no GPU):
  [*A Real-Time Driver Drowsiness Detection System Using MediaPipe and Eye Aspect Ratio*](https://arxiv.org/pdf/2511.13618)
  (Nov 2025) — this project goes further by adding PERCLOS, microsleep
  duration, yawn detection, and head-pose distraction on top of that
  baseline.

## Quickstart (on a machine with a webcam + internet)

```bash
pip install -r requirements.txt
python download_model.py                 # fetches face_landmarker.task
python run_demo.py --source 0            # live webcam demo with dashboard
python run_demo.py --source 0 --log drive_log.csv --seconds 120
```

No camera handy, or just want to see the logic run end-to-end right now?

```bash
pip install -r requirements.txt   # mediapipe/opencv not required for this
python run_demo.py --selftest
```

Run the test suite:

```bash
pip install pytest
pytest tests/ -v
```

## What's tunable, and where

Every threshold used by the risk engine lives in `src/constants.py`
with its literature citation and an explanation of why it's tunable
rather than hard fact — look there before changing alert sensitivity.

## Resume bullet points (edit to match what you actually did)

- Built a real-time, multi-modal driver drowsiness/distraction system in
  Python using MediaPipe's Tasks-API FaceLandmarker and OpenCV, fusing
  geometric Eye Aspect Ratio, model-predicted blendshape scores, and a
  rolling PERCLOS (P80) metric (the same measure used in NHTSA/FMCSA
  fatigue research) into an explainable rule-based risk engine with
  microsleep, yawn, and head-pose-distraction detection.
- Identified and worked around a breaking API change in MediaPipe
  (removal of the widely-tutorialized `mp.solutions` legacy namespace),
  migrating to the current Tasks API and gaining access to
  model-native head-pose transforms and ARKit-style blendshapes in the
  process — more robust than the common hand-rolled `solvePnP`/EAR-only
  approach.
- Designed the system with a clean separation between pure
  signal-processing logic and I/O (camera/model), enabling a 28-test
  unit/integration suite and a synthetic end-to-end self-test that
  exercises the full alerting pipeline without camera hardware.
#   D R I V E R - M O N I T O R  
 