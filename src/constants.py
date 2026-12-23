"""
Landmark index constants and tunable thresholds.

Landmark indices are for the MediaPipe Face Landmarker (478-point mesh,
same indexing as the legacy 468-point Face Mesh for these points).

Sources (verified against live documentation / reference code, Dec 2026):
  - Eye six-point sets (P1..P6, used for the classic Eye Aspect Ratio):
    Soukupova & Cech, "Real-Time Eye Blink Detection using Facial
    Landmarks" (2016) for the EAR formula; landmark indices verified
    against LearnOpenCV's MediaPipe port of that method
    (https://learnopencv.com/driver-drowsiness-detection-using-mediapipe-in-python/).
  - Head-pose six-point set (right eye corner, left eye corner, nose tip,
    mouth corners, chin): community reference implementation for
    MediaPipe + solvePnP head pose
    (https://gist.github.com/khalidmeister/ea292150905d748457d8f6c19ec095c3).
    NOTE: in this project we do NOT use manual solvePnP for the primary
    head-pose signal -- we use the FaceLandmarker's built-in
    `facial_transformation_matrixes` output (output_facial_transformation_
    matrixes=True), which is the model's own head-pose estimate and is
    more stable than a 6-point solvePnP fit. The 6-point set is kept here
    only as a documented fallback for environments where the
    transformation matrix is unavailable.
  - PERCLOS / P80 definition (eyes >80% closed counted as "closed",
    measured as a percentage of time, conventionally per 60-second
    window): Wierwille (1999); Dinges & Mallis (1998); NHTSA DOT HS 808
    762 "PERCLOS: A Valid Psychophysiological Measure of Alertness As
    Assessed by Psychomotor Vigilance" (https://rosap.ntl.bts.gov/view/dot/113);
    summarized in "PERCLOS-based technologies for detecting drowsiness:
    current evidence and future directions"
    (https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/). The literature
    does not converge on one universal numeric drowsy cutoff (it varies
    by study/sensor), so PERCLOS_DROWSY_THRESHOLD below is a commonly
    used operating point, exposed as a CLI-tunable parameter rather than
    a hard-coded "fact".
  - ARKit-compatible blendshape names (eyeBlinkLeft/Right, jawOpen, etc.)
    come from the model's documented output categories:
    https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker

IMPORTANT MIRRORING NOTE: MediaPipe's "Left"/"Right" labels (in both
landmark naming conventions and blendshape category names) refer to the
SUBJECT's own left/right, not the viewer's left/right on a mirrored
webcam preview. We do not flip the frame before inference, so the
model's left/right already matches the subject -- only the *displayed*
preview is flipped for a natural "mirror" UX. See face_pipeline.py.
"""

from __future__ import annotations

# --- Eye landmark sets for geometric EAR (P1..P6 order matters: the
# formula assumes P1,P4 are the horizontal corners and P2,P3,P5,P6 are
# the two vertical pairs). Indices are in FaceLandmarker's own (un-mirrored)
# coordinate frame, i.e. anatomical left/right of the subject.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)   # subject's right eye
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)   # subject's left eye

# --- Mouth landmark set for Mouth Aspect Ratio (yawn detection).
# P1/P4 = mouth corners (horizontal), P2/P3/P5/P6 = upper/lower lip pairs.
MOUTH_MAR = (61, 291, 39, 181, 0, 17)

# --- 6-point set for the documented solvePnP fallback (subject's own
# left/right): right eye corner, left eye corner, nose tip, mouth corner,
# mouth corner, chin.
HEAD_POSE_FALLBACK_POINTS = (33, 263, 1, 61, 291, 199)

# --- ARKit-style blendshape category names we read from the model output.
BLENDSHAPE_EYE_BLINK_LEFT = "eyeBlinkLeft"
BLENDSHAPE_EYE_BLINK_RIGHT = "eyeBlinkRight"
BLENDSHAPE_JAW_OPEN = "jawOpen"

# ---------------------------------------------------------------------
# Tunable thresholds. Defaults are literature-informed starting points,
# not universal constants -- real deployments calibrate per-driver/per-
# camera. All are exposed on the CLI (see run_demo.py --help).
# ---------------------------------------------------------------------

# Geometric EAR below this = eye counted as "closing". LearnOpenCV's
# reference implementation suggests an ideal range of 0.15-0.20; we use
# the midpoint as a default.
EAR_THRESHOLD = 0.18

# Blendshape score above this = eye counted as "closing" (blendshape
# scores run 0.0 open -> 1.0 fully closed, opposite polarity from EAR).
BLINK_BLENDSHAPE_THRESHOLD = 0.55

# Jaw-open blendshape score above this, sustained, = yawn candidate.
YAWN_BLENDSHAPE_THRESHOLD = 0.55
# Geometric MAR fallback threshold.
MAR_THRESHOLD = 0.6
# Minimum sustained duration (seconds) before a jaw-open event counts as
# a yawn rather than speech/a brief mouth movement.
YAWN_MIN_DURATION_S = 0.6

# PERCLOS rolling window, matching the "% time eyes closed per minute"
# convention used in the fatigue-research literature cited above.
PERCLOS_WINDOW_S = 60.0
# Minimum elapsed time before PERCLOS is trusted for alerting. With only
# a second or two of data, a single ordinary blink can transiently push
# the ratio well above any sane threshold (e.g. one 0.1s blink in a 0.3s
# window is "33% closed"); this is a real, literature-acknowledged
# limitation of PERCLOS at short observation windows, not just a quirk
# of this implementation. The raw value is still fine to *display*
# during warm-up -- only the risk engine's use of it is gated.
PERCLOS_MIN_WARMUP_S = 5.0
# Commonly used operating threshold for "drowsy" (tunable; see docstring).
PERCLOS_DROWSY_THRESHOLD = 0.15
# A warning fires earlier, at roughly half the drowsy threshold.
PERCLOS_WARNING_THRESHOLD = 0.08

# A single eye-closure event longer than this is a "microsleep" --
# a much stronger, more acute signal than PERCLOS alone.
MICROSLEEP_MIN_DURATION_S = 0.5

# Head-pose deviation (degrees) beyond which the driver is considered
# to be looking away from the road, and how long that must be sustained
# before it counts as a distraction event.
HEAD_YAW_DISTRACTION_DEG = 25.0
HEAD_PITCH_DISTRACTION_DEG = 20.0
HEAD_POSE_DISTRACTION_MIN_S = 1.5

# Yawn frequency over the PERCLOS window that contributes to fatigue risk.
YAWNS_PER_WINDOW_FATIGUE_THRESHOLD = 2
