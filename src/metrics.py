"""
Pure, unit-testable signal-processing primitives for the driver monitor.

Nothing in this file touches a camera, MediaPipe, or OpenCV drawing --
that separation is deliberate so every formula here can be verified with
hand-constructed inputs (see tests/test_metrics.py) independently of
whether a webcam or model file is available.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Optional, Sequence, Tuple

Point = Tuple[float, float]


# ---------------------------------------------------------------------
# Geometric ratios (EAR / MAR), following Soukupova & Cech (2016).
# ---------------------------------------------------------------------

def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(points: Sequence[Point]) -> float:
    """Classic EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||).

    `points` must be the six (x, y) landmark coordinates in the order
    (p1, p2, p3, p4, p5, p6) where p1/p4 are the horizontal eye corners
    and (p2,p6), (p3,p5) are the two vertical lid pairs. Coordinates may
    be in any consistent unit (pixels or normalized) since EAR is a
    dimensionless ratio.
    """
    if len(points) != 6:
        raise ValueError(f"eye_aspect_ratio expects 6 points, got {len(points)}")
    p1, p2, p3, p4, p5, p6 = points
    horizontal = _dist(p1, p4)
    if horizontal == 0:
        return 0.0
    vertical = _dist(p2, p6) + _dist(p3, p5)
    return vertical / (2.0 * horizontal)


def mouth_aspect_ratio(points: Sequence[Point]) -> float:
    """Same formula as EAR, applied to the mouth's 6-point set."""
    return eye_aspect_ratio(points)


# ---------------------------------------------------------------------
# Head pose from a 4x4 facial transformation matrix.
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def head_pose_from_matrix(matrix: Sequence[Sequence[float]]) -> HeadPose:
    """Decompose a 4x4 (or 3x3) rotation/transform matrix into yaw/pitch/roll.

    `matrix` is the row-major rotation (upper-left 3x3 of the
    FaceLandmarker's `facial_transformation_matrixes[i]`).

    Axis convention assumed (matching MediaPipe's canonical face/camera
    space: +X right, +Y up, +Z toward the camera, right-handed, i.e. the
    rotation this matrix encodes is built as R = Ry(yaw) * Rx(pitch) *
    Rz(roll)):
      - yaw   = rotation about Y (turning the head left/right)
      - pitch = rotation about X (nodding up/down)
      - roll  = rotation about Z (tilting the head side to side)

    Closed-form extraction for this specific composition order (derived
    by expanding R = Ry*Rx*Rz symbolically):
        pitch = asin(-R[1][2])
        yaw   = atan2(R[0][2], R[2][2])
        roll  = atan2(R[1][0], R[1][1])
    This is intentionally NOT the generic aerospace "ZYX" Euler formula
    (atan2(-r20, sqrt(r00^2+r10^2)) etc.) -- that formula decomposes a
    *different* rotation order and silently swaps which angle ends up
    labeled yaw vs. pitch if applied to this matrix. The round-trip unit
    tests in tests/test_metrics.py exist specifically to catch that
    class of mistake.

    Gimbal lock (pitch -> +/-90 deg, cos(pitch) ~ 0) is handled by
    falling back to roll=0 and solving yaw from the remaining matrix
    entries; this only matters for near-vertical head tilts that don't
    occur in normal driving posture.
    """
    r = matrix
    r00, r02 = r[0][0], r[0][2]
    r10, r11, r12 = r[1][0], r[1][1], r[1][2]
    r20, r22 = r[2][0], r[2][2]

    sin_pitch = max(-1.0, min(1.0, -r12))
    pitch = math.asin(sin_pitch)
    cos_pitch = math.cos(pitch)

    if cos_pitch > 1e-6:
        yaw = math.atan2(r02, r22)
        roll = math.atan2(r10, r11)
    else:
        # Gimbal lock: yaw and roll become coupled. Pick roll=0 and
        # recover yaw from the remaining independent entries.
        roll = 0.0
        yaw = math.atan2(-r20, r00)

    return HeadPose(
        yaw_deg=math.degrees(yaw),
        pitch_deg=math.degrees(pitch),
        roll_deg=math.degrees(roll),
    )


# ---------------------------------------------------------------------
# PERCLOS (P80) tracker: rolling percentage of time eyes are counted
# "closed" over a sliding time window.
# ---------------------------------------------------------------------

@dataclass
class PerclosTracker:
    window_s: float

    _events: Deque[Tuple[float, bool]] = field(default_factory=deque, init=False)
    _closed_duration: float = field(default=0.0, init=False)
    _last_t: Optional[float] = field(default=None, init=False)
    _first_t: Optional[float] = field(default=None, init=False)

    def elapsed(self, now: float) -> float:
        """Seconds since the first sample was fed in (0.0 if none yet)."""
        if self._first_t is None:
            return 0.0
        return now - self._first_t

    def update(self, t: float, is_closed: bool) -> float:
        """Feed one sample (timestamp in seconds, whether eyes are
        counted as closed at this instant) and return the current
        PERCLOS value (0..1) over the trailing `window_s` seconds.

        Internally this integrates closed-time using the gap since the
        previous sample, so it is robust to variable frame rate (it is
        a time integral, not a frame count).
        """
        if self._first_t is None:
            self._first_t = t
        if self._last_t is not None:
            dt = max(0.0, t - self._last_t)
            if dt > 0:
                self._events.append((t, dt, is_closed))
                if is_closed:
                    self._closed_duration += dt
        else:
            # First sample: no interval yet to integrate.
            self._events.append((t, 0.0, is_closed))
        self._last_t = t

        self._evict(t)
        total = sum(dt for (_, dt, _) in self._events)
        if total <= 0:
            return 0.0
        return self._closed_duration / total

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0][0] < cutoff:
            _, dt, was_closed = self._events.popleft()
            if was_closed:
                self._closed_duration -= dt
        self._closed_duration = max(0.0, self._closed_duration)


# ---------------------------------------------------------------------
# Blink / microsleep state machine.
# ---------------------------------------------------------------------

@dataclass
class BlinkEvent:
    start_t: float
    end_t: float

    @property
    def duration_s(self) -> float:
        return self.end_t - self.start_t


@dataclass
class BlinkCounter:
    """Tracks discrete closed->open eye transitions as blink events,
    independent of the PERCLOS integral above (PERCLOS answers "what
    fraction of time are eyes closed"; this answers "how long was any
    single closure", which is what distinguishes a normal blink
    (~0.1-0.4s) from a microsleep (>0.5s, see MICROSLEEP_MIN_DURATION_S).
    """

    _is_closed: bool = field(default=False, init=False)
    _closed_since: Optional[float] = field(default=None, init=False)
    events: list = field(default_factory=list, init=False)

    def update(self, t: float, is_closed: bool) -> Optional[BlinkEvent]:
        """Returns a completed BlinkEvent the instant eyes reopen, else None."""
        completed = None
        if is_closed and not self._is_closed:
            self._closed_since = t
        elif not is_closed and self._is_closed and self._closed_since is not None:
            completed = BlinkEvent(start_t=self._closed_since, end_t=t)
            self.events.append(completed)
            self._closed_since = None
        self._is_closed = is_closed
        return completed

    def ongoing_closed_duration(self, t: float) -> float:
        if self._is_closed and self._closed_since is not None:
            return t - self._closed_since
        return 0.0

    def blinks_in_window(self, now: float, window_s: float) -> list:
        cutoff = now - window_s
        return [e for e in self.events if e.end_t >= cutoff]


# ---------------------------------------------------------------------
# Sustained-condition timer (used for yawns and head-pose distraction:
# "has condition X been continuously true for >= min_duration?").
# ---------------------------------------------------------------------

@dataclass
class SustainedCondition:
    min_duration_s: float
    _true_since: Optional[float] = field(default=None, init=False)
    _fired_this_episode: bool = field(default=False, init=False)

    def update(self, t: float, condition: bool) -> bool:
        """Returns True exactly once per contiguous True-episode, the
        instant the episode has lasted >= min_duration_s."""
        if not condition:
            self._true_since = None
            self._fired_this_episode = False
            return False
        if self._true_since is None:
            self._true_since = t
        sustained = (t - self._true_since) >= self.min_duration_s
        if sustained and not self._fired_this_episode:
            self._fired_this_episode = True
            return True
        return False

    def current_duration(self, t: float) -> float:
        if self._true_since is None:
            return 0.0
        return t - self._true_since


def rolling_rate_per_window(timestamps: Iterable[float], now: float, window_s: float) -> int:
    """Count how many events in `timestamps` fall within [now - window_s, now].

    Events strictly after `now` (which shouldn't occur in live operation,
    but can in hand-built test data) are excluded, since "now" is the
    instant we're evaluating the rate at.
    """
    cutoff = now - window_s
    return sum(1 for ts in timestamps if cutoff <= ts <= now)
