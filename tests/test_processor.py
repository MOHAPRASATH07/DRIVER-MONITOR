import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import constants as C
from src.face_pipeline import FaceResult
from src.processor import FrameProcessor
from src.risk_engine import AlertLevel


def _blank_landmarks(n: int = 478):
    return [(0.0, 0.0, 0.0) for _ in range(n)]


def _set_eye(landmarks, indices, closed: bool):
    """Overwrite the 6 EAR points for one eye to be either wide open or
    nearly closed, in pixel coordinates."""
    p1, p2, p3, p4, p5, p6 = indices
    landmarks[p1] = (0.0, 0.0, 0.0)
    landmarks[p4] = (10.0, 0.0, 0.0)
    if closed:
        landmarks[p2] = (3.0, -0.1, 0.0)
        landmarks[p3] = (7.0, -0.1, 0.0)
        landmarks[p5] = (7.0, 0.1, 0.0)
        landmarks[p6] = (3.0, 0.1, 0.0)
    else:
        # Vertical offset chosen (4.0, giving MAR/EAR = 0.8) to sit clearly
        # above both the EAR-closed and MAR-yawn thresholds -- not exactly
        # on a boundary, which a first draft of this helper accidentally did.
        landmarks[p2] = (3.0, -4.0, 0.0)
        landmarks[p3] = (7.0, -4.0, 0.0)
        landmarks[p5] = (7.0, 4.0, 0.0)
        landmarks[p6] = (3.0, 4.0, 0.0)


def _make_face_result(eyes_closed: bool, mouth_open: bool = False,
                       blink_score: float = None, jaw_score: float = 0.0,
                       transform=None) -> FaceResult:
    lm = _blank_landmarks()
    _set_eye(lm, C.RIGHT_EYE_EAR, eyes_closed)
    _set_eye(lm, C.LEFT_EYE_EAR, eyes_closed)
    # _set_eye's `closed` flag means "small vertical separation"; a yawn
    # (open mouth) is the opposite -- large separation -- so invert here.
    _set_eye(lm, C.MOUTH_MAR, not mouth_open)

    bs = {}
    if blink_score is not None:
        bs[C.BLENDSHAPE_EYE_BLINK_LEFT] = blink_score
        bs[C.BLENDSHAPE_EYE_BLINK_RIGHT] = blink_score
    bs[C.BLENDSHAPE_JAW_OPEN] = jaw_score

    return FaceResult(found=True, landmarks_px=lm, blendshapes=bs, transform_matrix=transform)


def test_open_eyes_report_not_closed_and_normal_risk():
    proc = FrameProcessor()
    result = _make_face_result(eyes_closed=False)
    m = proc.process(result, t=0.0)
    assert m.eyes_closed is False
    assert m.risk.level == AlertLevel.NORMAL


def test_sustained_eye_closure_escalates_to_danger_via_microsleep():
    proc = FrameProcessor()
    t = 0.0
    last = None
    # Simulate ~0.8s of continuously closed eyes at 30fps.
    for _ in range(24):
        last = proc.process(_make_face_result(eyes_closed=True), t)
        t += 1 / 30.0
    assert last.microsleep_active is True
    assert last.risk.level == AlertLevel.DANGER


def test_brief_blink_does_not_trigger_microsleep():
    proc = FrameProcessor()
    t = 0.0
    last = None
    # 3 frames closed (~0.1s at 30fps) then reopen -- a normal blink.
    for _ in range(3):
        last = proc.process(_make_face_result(eyes_closed=True), t)
        t += 1 / 30.0
    for _ in range(5):
        last = proc.process(_make_face_result(eyes_closed=False), t)
        t += 1 / 30.0
    assert last.microsleep_active is False
    assert last.risk.level == AlertLevel.NORMAL


def test_blendshape_signal_alone_can_trigger_closed_even_if_geometry_says_open():
    proc = FrameProcessor()
    # Eyes geometrically "open" per landmarks, but blendshape blink score
    # is high -- the OR-ensemble should still mark eyes_closed True.
    result = _make_face_result(eyes_closed=False, blink_score=0.9)
    m = proc.process(result, t=0.0)
    assert m.eyes_closed is True


def test_no_face_reports_face_not_present_and_warning():
    proc = FrameProcessor()
    result = FaceResult(found=False, landmarks_px=[], blendshapes={}, transform_matrix=None)
    m = proc.process(result, t=0.0)
    assert m.face_present is False
    assert m.risk.level == AlertLevel.WARNING


def test_head_pose_extracted_from_transform_feeds_distraction():
    import math

    def rot_y(deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]

    proc = FrameProcessor()
    t = 0.0
    last = None
    # Turn head 40 degrees (beyond HEAD_YAW_DISTRACTION_DEG) and hold.
    for _ in range(60):
        result = _make_face_result(eyes_closed=False, transform=rot_y(40.0))
        last = proc.process(result, t)
        t += 1 / 30.0
    assert last.head_distracted is True
    assert last.head_distracted_duration_s >= C.HEAD_POSE_DISTRACTION_MIN_S
    assert last.risk.level == AlertLevel.WARNING


def test_repeated_yawns_raise_risk_level():
    proc = FrameProcessor()
    t = 0.0
    last = None
    # Two separate yawn episodes, each sustained long enough to count,
    # separated by a clear non-yawning gap.
    for episode in range(2):
        for _ in range(25):  # ~0.8s open-mouth at 30fps > YAWN_MIN_DURATION_S
            last = proc.process(_make_face_result(eyes_closed=False, mouth_open=True), t)
            t += 1 / 30.0
        for _ in range(15):  # mouth closes between yawns
            last = proc.process(_make_face_result(eyes_closed=False, mouth_open=False), t)
            t += 1 / 30.0
    assert last.yawns_in_window >= 2
    assert last.risk.level == AlertLevel.WARNING


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
