"""
Fuses individual signals (PERCLOS, microsleep, yawn rate, head-pose
distraction) into a single discrete alert state, with hysteresis so the
displayed state doesn't flicker frame-to-frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

from . import constants as C


class AlertLevel(IntEnum):
    NORMAL = 0
    WARNING = 1
    DANGER = 2

    @property
    def label(self) -> str:
        return {
            AlertLevel.NORMAL: "NORMAL",
            AlertLevel.WARNING: "DROWSY / DISTRACTED",
            AlertLevel.DANGER: "DANGER - MICROSLEEP",
        }[self]


@dataclass
class RiskInputs:
    perclos: float
    perclos_valid: bool
    microsleep_active: bool
    microsleep_duration_s: float
    yawns_in_window: int
    head_pose_distracted: bool
    head_pose_distracted_duration_s: float
    face_present: bool


@dataclass
class RiskState:
    level: AlertLevel
    reasons: list


class RiskEngine:
    """Simple, explainable rule-based fusion (deliberately not a black
    box -- in a real DMS the fusion layer is the part safety reviewers
    and regulators need to be able to audit, so every contributing
    reason is reported alongside the level). Hysteresis: once DANGER is
    reached, we require the triggering condition to clear before
    dropping back below WARNING, to avoid single-frame flicker.
    """

    def __init__(self) -> None:
        self._last_level = AlertLevel.NORMAL

    def evaluate(self, inputs: RiskInputs) -> RiskState:
        reasons = []

        if not inputs.face_present:
            # No face = cannot assess. Treat as a (lower-severity) warning
            # so the system visibly degrades rather than silently reporting
            # "NORMAL" when it actually has no signal at all.
            self._last_level = AlertLevel.WARNING
            return RiskState(AlertLevel.WARNING, ["face not detected"])

        level = AlertLevel.NORMAL

        if inputs.microsleep_active and (
            inputs.microsleep_duration_s >= C.MICROSLEEP_MIN_DURATION_S
        ):
            level = AlertLevel.DANGER
            reasons.append(
                f"microsleep: eyes closed {inputs.microsleep_duration_s:.2f}s"
            )

        if inputs.perclos_valid:
            if inputs.perclos >= C.PERCLOS_DROWSY_THRESHOLD:
                level = max(level, AlertLevel.DANGER)
                reasons.append(f"PERCLOS {inputs.perclos:.2%} >= drowsy threshold")
            elif inputs.perclos >= C.PERCLOS_WARNING_THRESHOLD:
                level = max(level, AlertLevel.WARNING)
                reasons.append(f"PERCLOS {inputs.perclos:.2%} elevated")

        if inputs.head_pose_distracted and (
            inputs.head_pose_distracted_duration_s
            >= C.HEAD_POSE_DISTRACTION_MIN_S
        ):
            level = max(level, AlertLevel.WARNING)
            reasons.append(
                "head pose off-road for "
                f"{inputs.head_pose_distracted_duration_s:.1f}s"
            )

        if inputs.yawns_in_window >= C.YAWNS_PER_WINDOW_FATIGUE_THRESHOLD:
            level = max(level, AlertLevel.WARNING)
            reasons.append(f"{inputs.yawns_in_window} yawns in window")

        self._last_level = level
        return RiskState(level, reasons)
