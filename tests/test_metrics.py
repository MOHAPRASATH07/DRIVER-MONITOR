import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.metrics import (
    BlinkCounter,
    PerclosTracker,
    SustainedCondition,
    eye_aspect_ratio,
    head_pose_from_matrix,
    rolling_rate_per_window,
)


def test_ear_open_eye_is_larger_than_closed_eye():
    # A roughly square-ish open eye: horizontal corners wide apart,
    # vertical lid pairs reasonably separated.
    open_eye = [
        (0.0, 0.0),   # p1 left corner
        (0.3, -0.3),  # p2 upper, near-left
        (0.7, -0.3),  # p3 upper, near-right
        (1.0, 0.0),   # p4 right corner
        (0.7, 0.3),   # p5 lower, near-right
        (0.3, 0.3),   # p6 lower, near-left
    ]
    closed_eye = [
        (0.0, 0.0),
        (0.3, -0.02),
        (0.7, -0.02),
        (1.0, 0.0),
        (0.7, 0.02),
        (0.3, 0.02),
    ]
    ear_open = eye_aspect_ratio(open_eye)
    ear_closed = eye_aspect_ratio(closed_eye)
    assert ear_open > ear_closed
    # Sanity: open-eye EAR in a plausible real-world range.
    assert 0.2 < ear_open <= 0.6
    assert ear_closed < 0.05


def test_ear_rejects_wrong_point_count():
    try:
        eye_aspect_ratio([(0, 0)] * 5)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_ear_zero_width_is_handled_without_crash():
    degenerate = [(0.0, 0.0), (0.0, -0.3), (0.0, -0.3), (0.0, 0.0), (0.0, 0.3), (0.0, 0.3)]
    assert eye_aspect_ratio(degenerate) == 0.0


def _rot_matrix(yaw_deg, pitch_deg, roll_deg):
    """Build a rotation matrix using the SAME Y-X-Z convention that
    head_pose_from_matrix decomposes, so we can round-trip and check
    the decomposition is mathematically correct."""
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    Rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
    Rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]

    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    # R = Ry * Rx * Rz matches atan2(r10,r00) for yaw, atan2(-r20,sy) for
    # pitch, atan2(r21,r22) for roll as used in head_pose_from_matrix.
    R = matmul(matmul(Ry, Rx), Rz)
    return R


def test_head_pose_round_trip_various_angles():
    cases = [
        (0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (-20.0, 0.0, 0.0),
        (0.0, 15.0, 0.0),
        (0.0, -15.0, 0.0),
        (0.0, 0.0, 10.0),
        (25.0, 12.0, 5.0),
        (-30.0, -10.0, -8.0),
    ]
    for yaw, pitch, roll in cases:
        R = _rot_matrix(yaw, pitch, roll)
        pose = head_pose_from_matrix(R)
        assert math.isclose(pose.yaw_deg, yaw, abs_tol=1e-3), (yaw, pose.yaw_deg)
        assert math.isclose(pose.pitch_deg, pitch, abs_tol=1e-3), (pitch, pose.pitch_deg)
        assert math.isclose(pose.roll_deg, roll, abs_tol=1e-3), (roll, pose.roll_deg)


def test_perclos_tracker_half_closed_half_open():
    tracker = PerclosTracker(window_s=10.0)
    t = 0.0
    # 1 second open, 1 second closed, repeated 5 times, sampled at 10Hz.
    for cycle in range(5):
        for _ in range(10):
            tracker.update(t, is_closed=False)
            t += 0.1
        for _ in range(10):
            tracker.update(t, is_closed=True)
            t += 0.1
    value = tracker.update(t, is_closed=True)
    # Window is exactly 10s and we just did 5x(1s open+1s closed)=10s
    # with the pattern ending in "closed" -> roughly half closed.
    assert 0.4 < value < 0.6


def test_perclos_tracker_all_open_is_zero():
    tracker = PerclosTracker(window_s=5.0)
    t = 0.0
    val = 0.0
    for _ in range(50):
        val = tracker.update(t, is_closed=False)
        t += 0.1
    assert val == 0.0


def test_perclos_tracker_all_closed_is_one():
    tracker = PerclosTracker(window_s=5.0)
    t = 0.0
    val = 0.0
    for _ in range(50):
        val = tracker.update(t, is_closed=True)
        t += 0.1
    assert math.isclose(val, 1.0, abs_tol=1e-6)


def test_perclos_tracker_evicts_old_samples():
    tracker = PerclosTracker(window_s=2.0)
    t = 0.0
    # 2 seconds closed.
    for _ in range(20):
        tracker.update(t, is_closed=True)
        t += 0.1
    # Then 3 seconds open -- long enough to fully evict the closed period
    # from a 2-second window.
    val = 0.0
    for _ in range(30):
        val = tracker.update(t, is_closed=False)
        t += 0.1
    assert val == 0.0


def test_blink_counter_detects_microsleep_duration():
    bc = BlinkCounter()
    bc.update(0.0, is_closed=False)
    bc.update(0.2, is_closed=True)   # closes
    event = bc.update(0.9, is_closed=False)  # reopens after 0.7s
    assert event is not None
    assert math.isclose(event.duration_s, 0.7, abs_tol=1e-9)


def test_blink_counter_ongoing_duration_while_still_closed():
    bc = BlinkCounter()
    bc.update(0.0, is_closed=False)
    bc.update(1.0, is_closed=True)
    assert math.isclose(bc.ongoing_closed_duration(1.6), 0.6, abs_tol=1e-9)


def test_sustained_condition_fires_once_per_episode():
    sc = SustainedCondition(min_duration_s=1.0)
    assert sc.update(0.0, True) is False
    assert sc.update(0.5, True) is False
    fired = sc.update(1.1, True)
    assert fired is True
    # Should not re-fire while still sustained.
    assert sc.update(1.5, True) is False
    # Condition clears, then re-triggers -> fires again as a new episode.
    assert sc.update(2.0, False) is False
    assert sc.update(2.2, True) is False
    assert sc.update(3.3, True) is True


def test_rolling_rate_per_window():
    events = [0.0, 1.0, 5.0, 9.9, 10.0, 20.0]
    # window [0, 10]: 0.0, 1.0, 5.0, 9.9, 10.0 all included; 20.0 is after "now".
    assert rolling_rate_per_window(events, now=10.0, window_s=10.0) == 5
    # window [15, 20]: only 20.0.
    assert rolling_rate_per_window(events, now=20.0, window_s=5.0) == 1


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
