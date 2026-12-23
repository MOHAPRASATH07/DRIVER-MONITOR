"""
Per-frame fusion: turns a single FaceResult (whether produced by
FacePipeline+MediaPipe, or hand-built in a test/self-test) into the
metrics + risk assessment for that frame. This is the seam that lets
run_demo.py's --selftest mode exercise the *entire* rest of the system
(EAR/MAR, PERCLOS, blink/microsleep, head pose, yawn, risk fusion,
overlay, CSV logging) with synthetic landmark data, with no camera, no
model file, and no MediaPipe call at all -- isolating "does our logic
work" from "is a model file present", which in this sandboxed dev
environment could not both be verified the same way (no network access
to fetch the model, no webcam).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from . import constants as C
from .face_pipeline import FaceResult, points_for_indices
from .metrics import (
    BlinkCounter,
    PerclosTracker,
    SustainedCondition,
    eye_aspect_ratio,
    head_pose_from_matrix,
    mouth_aspect_ratio,
    rolling_rate_per_window,
)
from .risk_engine import RiskEngine, RiskInputs, RiskState


@dataclass
class FrameMetrics:
    t: float
    face_present: bool
    ear: float = 0.0
    blink_score: float = 0.0
    eyes_closed: bool = False
    mar: float = 0.0
    jaw_open_score: float = 0.0
    perclos: float = 0.0
    microsleep_active: bool = False
    microsleep_duration_s: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    head_distracted: bool = False
    head_distracted_duration_s: float = 0.0
    yawns_in_window: int = 0
    risk: Optional[RiskState] = None


class FrameProcessor:
    def __init__(self) -> None:
        self._perclos = PerclosTracker(window_s=C.PERCLOS_WINDOW_S)
        self._blink = BlinkCounter()
        self._yawn_sustain = SustainedCondition(min_duration_s=C.YAWN_MIN_DURATION_S)
        self._head_sustain = SustainedCondition(min_duration_s=C.HEAD_POSE_DISTRACTION_MIN_S)
        self._yawn_timestamps: List[float] = []
        self._risk = RiskEngine()

    def process(self, result: FaceResult, t: float) -> FrameMetrics:
        m = FrameMetrics(t=t, face_present=result.found)

        if not result.found:
            # Still advance PERCLOS with "unknown" treated as not-closed
            # (conservative: we don't want a camera occlusion to spuriously
            # read as drowsiness) and let the risk engine flag "no face"
            # explicitly instead.
            self._perclos.update(t, is_closed=False)
            m.perclos = self._perclos.update(t, is_closed=False)
            m.risk = self._risk.evaluate(RiskInputs(
                perclos=m.perclos,
                perclos_valid=self._perclos.elapsed(t) >= C.PERCLOS_MIN_WARMUP_S,
                microsleep_active=False,
                microsleep_duration_s=0.0,
                yawns_in_window=rolling_rate_per_window(
                    self._yawn_timestamps, t, C.PERCLOS_WINDOW_S),
                head_pose_distracted=False,
                head_pose_distracted_duration_s=0.0,
                face_present=False,
            ))
            return m

        lm = result.landmarks_px
        right_pts = points_for_indices(lm, C.RIGHT_EYE_EAR)
        left_pts = points_for_indices(lm, C.LEFT_EYE_EAR)
        ear_r = eye_aspect_ratio(right_pts)
        ear_l = eye_aspect_ratio(left_pts)
        m.ear = (ear_r + ear_l) / 2.0

        blink_l = result.blendshapes.get(C.BLENDSHAPE_EYE_BLINK_LEFT, 0.0)
        blink_r = result.blendshapes.get(C.BLENDSHAPE_EYE_BLINK_RIGHT, 0.0)
        m.blink_score = (blink_l + blink_r) / 2.0

        # Ensemble: either signal independently indicating "closed" counts
        # as closed. Rationale (documented, not just asserted): EAR is
        # geometry-only and can be fooled by landmark jitter on low-res
        # webcams; the blendshape score is model-learned and more robust
        # to that, but depends on the model having blendshapes enabled
        # and may lag by a frame or two during fast blinks. OR-ing the two
        # favors recall (catching real closures) over precision, which is
        # the right trade-off for a safety alert rather than, say, a
        # blink-counting toy.
        geometric_closed = m.ear < C.EAR_THRESHOLD
        blendshape_closed = m.blink_score > C.BLINK_BLENDSHAPE_THRESHOLD
        m.eyes_closed = geometric_closed or blendshape_closed

        m.perclos = self._perclos.update(t, m.eyes_closed)

        blink_event = self._blink.update(t, m.eyes_closed)
        m.microsleep_duration_s = self._blink.ongoing_closed_duration(t)
        m.microsleep_active = (
            m.eyes_closed and m.microsleep_duration_s >= C.MICROSLEEP_MIN_DURATION_S
        )

        mouth_pts = points_for_indices(lm, C.MOUTH_MAR)
        m.mar = mouth_aspect_ratio(mouth_pts)
        m.jaw_open_score = result.blendshapes.get(C.BLENDSHAPE_JAW_OPEN, 0.0)
        yawn_condition = (
            m.mar > C.MAR_THRESHOLD or m.jaw_open_score > C.YAWN_BLENDSHAPE_THRESHOLD
        )
        if self._yawn_sustain.update(t, yawn_condition):
            self._yawn_timestamps.append(t)
        m.yawns_in_window = rolling_rate_per_window(
            self._yawn_timestamps, t, C.PERCLOS_WINDOW_S)

        if result.transform_matrix is not None:
            pose = head_pose_from_matrix(result.transform_matrix)
            m.yaw_deg, m.pitch_deg, m.roll_deg = pose.yaw_deg, pose.pitch_deg, pose.roll_deg
            off_road = (
                abs(m.yaw_deg) > C.HEAD_YAW_DISTRACTION_DEG
                or abs(m.pitch_deg) > C.HEAD_PITCH_DISTRACTION_DEG
            )
            self._head_sustain.update(t, off_road)
            m.head_distracted_duration_s = self._head_sustain.current_duration(t)
            m.head_distracted = off_road

        m.risk = self._risk.evaluate(RiskInputs(
            perclos=m.perclos,
            perclos_valid=self._perclos.elapsed(t) >= C.PERCLOS_MIN_WARMUP_S,
            microsleep_active=m.microsleep_active,
            microsleep_duration_s=m.microsleep_duration_s,
            yawns_in_window=m.yawns_in_window,
            head_pose_distracted=m.head_distracted,
            head_pose_distracted_duration_s=m.head_distracted_duration_s,
            face_present=True,
        ))
        return m
