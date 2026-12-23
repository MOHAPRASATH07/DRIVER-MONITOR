"""
Drawing helpers for the on-screen dashboard. Pure OpenCV drawing on a
numpy array -- no MediaPipe dependency, so it can be unit/smoke-tested
with synthetic frames.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Sequence, Tuple

import cv2
import numpy as np

from .risk_engine import AlertLevel

COLOR_NORMAL = (60, 200, 60)
COLOR_WARNING = (0, 165, 255)
COLOR_DANGER = (0, 0, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_PANEL_BG = (30, 30, 30)

_LEVEL_COLOR = {
    AlertLevel.NORMAL: COLOR_NORMAL,
    AlertLevel.WARNING: COLOR_WARNING,
    AlertLevel.DANGER: COLOR_DANGER,
}


class Sparkline:
    """Small fixed-capacity ring buffer + renderer for a scalar trace
    (used for the live EAR trace)."""

    def __init__(self, capacity: int = 150) -> None:
        self._buf: Deque[float] = deque(maxlen=capacity)

    def push(self, value: float) -> None:
        self._buf.append(value)

    def draw(self, frame: np.ndarray, origin: Tuple[int, int], size: Tuple[int, int],
              y_range: Tuple[float, float] = (0.0, 0.5)) -> None:
        x0, y0 = origin
        w, h = size
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), COLOR_PANEL_BG, -1)
        if len(self._buf) < 2:
            return
        lo, hi = y_range
        span = max(1e-6, hi - lo)
        pts = []
        n = len(self._buf)
        for i, v in enumerate(self._buf):
            x = x0 + int(i / max(1, n - 1) * w)
            norm = (v - lo) / span
            norm = min(1.0, max(0.0, norm))
            y = y0 + h - int(norm * h)
            pts.append((x, y))
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i - 1], pts[i], (80, 220, 255), 2)


def draw_gauge(frame: np.ndarray, origin: Tuple[int, int], size: Tuple[int, int],
               value: float, max_value: float, label: str) -> None:
    x0, y0 = origin
    w, h = size
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), COLOR_PANEL_BG, -1)
    frac = min(1.0, max(0.0, value / max_value)) if max_value > 0 else 0.0
    fill_w = int(frac * w)
    color = COLOR_NORMAL if frac < 0.5 else (COLOR_WARNING if frac < 1.0 else COLOR_DANGER)
    cv2.rectangle(frame, (x0, y0), (x0 + fill_w, y0 + h), color, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (200, 200, 200), 1)
    cv2.putText(frame, f"{label}: {value:.1%}", (x0 + 4, y0 + h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)


def draw_alert_banner(frame: np.ndarray, level: AlertLevel, reasons: Sequence[str]) -> None:
    h, w = frame.shape[:2]
    color = _LEVEL_COLOR[level]
    cv2.rectangle(frame, (0, 0), (w, 36), color, -1)
    cv2.putText(frame, level.label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0) if level != AlertLevel.DANGER else (255, 255, 255), 2, cv2.LINE_AA)
    if reasons:
        text = "; ".join(reasons)[:120]
        cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLOR_TEXT, 1, cv2.LINE_AA)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    cv2.putText(frame, f"{fps:.1f} FPS", (frame.shape[1] - 110, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2, cv2.LINE_AA)


def draw_landmarks(frame: np.ndarray, points: Sequence[Tuple[float, float]],
                    color=(0, 255, 255), radius: int = 1) -> None:
    for (x, y) in points:
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)
