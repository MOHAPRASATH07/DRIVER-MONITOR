#!/usr/bin/env python3
"""
Real-time multi-modal driver monitoring system.

Two ways to run it:

1. Live / recorded video (needs a webcam or video file AND the model
   bundle from download_model.py):

       python run_demo.py --source 0                 # webcam
       python run_demo.py --source path/to/video.mp4  # file
       python run_demo.py --source 0 --headless --log out.csv --seconds 30

2. --selftest: exercises the ENTIRE downstream pipeline (EAR/MAR,
   PERCLOS, blink/microsleep detection, head-pose fusion, yawn
   detection, risk engine, overlay rendering, CSV logging) using
   synthetically generated face data, with no camera and no model file.
   This is the mode used during development of this project (see
   README.md "How this was actually tested") to verify every stage
   except raw MediaPipe inference itself, which requires a model file
   and a camera that this particular dev sandbox did not have network
   access or hardware for.

       python run_demo.py --selftest
       python run_demo.py --selftest --log selftest_log.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import constants as C
from src import overlay
from src.processor import FrameMetrics, FrameProcessor
from src.risk_engine import AlertLevel


CSV_FIELDS = [
    "t", "face_present", "ear", "blink_score", "eyes_closed", "mar",
    "jaw_open_score", "perclos", "microsleep_active", "microsleep_duration_s",
    "yaw_deg", "pitch_deg", "roll_deg", "head_distracted",
    "head_distracted_duration_s", "yawns_in_window", "risk_level", "risk_reasons",
]


def metrics_to_row(m: FrameMetrics) -> dict:
    return {
        "t": round(m.t, 3),
        "face_present": m.face_present,
        "ear": round(m.ear, 4),
        "blink_score": round(m.blink_score, 4),
        "eyes_closed": m.eyes_closed,
        "mar": round(m.mar, 4),
        "jaw_open_score": round(m.jaw_open_score, 4),
        "perclos": round(m.perclos, 4),
        "microsleep_active": m.microsleep_active,
        "microsleep_duration_s": round(m.microsleep_duration_s, 3),
        "yaw_deg": round(m.yaw_deg, 2),
        "pitch_deg": round(m.pitch_deg, 2),
        "roll_deg": round(m.roll_deg, 2),
        "head_distracted": m.head_distracted,
        "head_distracted_duration_s": round(m.head_distracted_duration_s, 3),
        "yawns_in_window": m.yawns_in_window,
        "risk_level": m.risk.level.label if m.risk else "",
        "risk_reasons": "; ".join(m.risk.reasons) if m.risk else "",
    }


def render_dashboard(frame, m: FrameMetrics, ear_spark: overlay.Sparkline, fps: float):
    ear_spark.push(m.ear)
    ear_spark.draw(frame, (10, 46), (220, 60), y_range=(0.0, 0.5))
    overlay.draw_gauge(frame, (10, 112), (220, 24), m.perclos, 0.3, "PERCLOS")
    overlay.draw_fps(frame, fps)
    reasons = m.risk.reasons if m.risk else []
    level = m.risk.level if m.risk else AlertLevel.NORMAL
    overlay.draw_alert_banner(frame, level, reasons)
    info = f"yaw {m.yaw_deg:+.0f} pitch {m.pitch_deg:+.0f}  yawns/60s {m.yawns_in_window}"
    import cv2
    cv2.putText(frame, info, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                overlay.COLOR_TEXT, 1, cv2.LINE_AA)


def run_live(args) -> int:
    import cv2
    from src.face_pipeline import FacePipeline

    if not os.path.exists(args.model):
        print(
            f"Model file not found at '{args.model}'.\n"
            "Run `python download_model.py` first (requires internet "
            "access on the machine you run this on -- see that script's "
            "docstring if the download URL has moved).",
            file=sys.stderr,
        )
        return 1

    source = args.source if isinstance(args.source, str) else int(args.source)
    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        _cap = cv2.VideoCapture(source, backend)
        time.sleep(1.0)
        if _cap.isOpened():
            ok, _ = _cap.read()
            if ok:
                cap = _cap
                print(f"Opened camera {source} with backend {backend}")
                break
        _cap.release()
    if cap is None:
        print(f"Could not open video source: {args.source}", file=sys.stderr)
        return 1

    processor = FrameProcessor()
    ear_spark = overlay.Sparkline(capacity=150)
    csv_writer = None
    csv_file = None
    if args.log:
        csv_file = open(args.log, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()

    start = time.monotonic()
    frame_count = 0
    fps = 0.0

    with FacePipeline(args.model) as pipeline:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                now = time.monotonic()
                elapsed = now - start
                if args.seconds and elapsed >= args.seconds:
                    break

                timestamp_ms = int(elapsed * 1000)
                result = pipeline.process(frame, timestamp_ms)
                m = processor.process(result, t=elapsed)

                if csv_writer:
                    csv_writer.writerow(metrics_to_row(m))

                frame_count += 1
                if frame_count % 10 == 0:
                    fps = 10.0 / max(1e-6, (now - getattr(run_live, "_last", now - 1e-6)))
                    run_live._last = now  # type: ignore[attr-defined]

                if not args.headless:
                    display = cv2.flip(frame, 1)  # mirror for natural display only
                    render_dashboard(display, m, ear_spark, fps)
                    cv2.imshow("Driver Monitor", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if not args.headless:
                cv2.destroyAllWindows()
            if csv_file:
                csv_file.close()

    print(f"Processed {frame_count} frames in {time.monotonic() - start:.1f}s.")
    return 0


# ---------------------------------------------------------------------
# Self-test: synthetic FaceResult generator exercising the full pipeline
# minus raw MediaPipe inference (see module docstring for why).
# ---------------------------------------------------------------------

def _synthetic_landmarks(eye_openness: float, mouth_openness: float):
    """eye_openness/mouth_openness in [0,1]; 0 = fully closed, 1 = wide open.

    For this symmetric 6-point layout (p1,p4 = horizontal corners at
    (0,0)/(2w,0); p2,p3 upper pair at y=-v; p5,p6 lower pair at y=+v),
    the EAR/MAR formula collapses to exactly v/w:
        EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|) = (2v + 2v) / (2*2w) = v/w
    so we can set v = ratio * w directly to hit a target EAR/MAR,
    rather than guessing a pixel offset and hoping it lands on the
    right side of a threshold (an earlier draft of this function did
    exactly that and silently produced MAR values that could never
    cross MAR_THRESHOLD -- caught by actually running the self-test and
    inspecting the CSV output, not by inspection).
    """
    lm = [(0.0, 0.0, 0.0)] * 478

    def set_six(indices, ratio, half_width):
        p1, p2, p3, p4, p5, p6 = indices
        v = ratio * half_width
        pts = {
            p1: (0.0, 0.0, 0.0),
            p4: (2 * half_width, 0.0, 0.0),
            p2: (half_width * 0.6, -v, 0.0),
            p3: (half_width * 1.4, -v, 0.0),
            p5: (half_width * 1.4, v, 0.0),
            p6: (half_width * 0.6, v, 0.0),
        }
        for idx, pt in pts.items():
            lm[idx] = pt

    eye_ratio = 0.05 + 0.75 * eye_openness   # 0.05 (closed) .. 0.80 (wide open)
    mouth_ratio = 0.02 + 0.90 * mouth_openness  # 0.02 (closed) .. 0.92 (yawn)
    set_six(C.RIGHT_EYE_EAR, eye_ratio, half_width=5.0)
    set_six(C.LEFT_EYE_EAR, eye_ratio, half_width=5.0)
    set_six(C.MOUTH_MAR, mouth_ratio, half_width=7.0)
    return lm


def _rot_y_matrix(deg: float):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _selftest_scenario(t: float):
    """Deterministic synthetic driver-state script, ~40s long:
      0-5s    : alert, eyes open, looking forward       -> expect NORMAL
      5-6.2s  : a single microsleep (eyes closed 1.2s)  -> expect DANGER
      6.2-~20s: alert again, normal blinking             -> PERCLOS (a
                60s *rolling* integral) stays elevated for a while after
                the microsleep purely because the window is still mostly
                young (little total elapsed time to dilute it), then
                decays back down as more alert time accumulates -- this
                is correct PERCLOS behavior, not a bug, and is itself a
                worthwhile thing to see in a self-test: a single
                microsleep has a lingering, non-instantaneous effect on
                the rolling metric.
      20-23s  : sustained head turn (40 deg yaw)         -> expect WARNING
      23-30s  : alert, forward                            -> expect NORMAL
      30-33s  : two yawns                                  -> expect WARNING,
                which (by the same rolling-window logic) persists for the
                rest of this short 40s test since the 60s yawn-count
                window never ages the yawns out within this test's
                duration.
    Returns (FaceResult, label) for one instant t.
    """
    from src.face_pipeline import FaceResult

    eye_open = 1.0
    mouth_open = 0.0
    transform = None
    label = "alert"

    if 5.0 <= t < 6.2:
        eye_open = 0.0
        label = "microsleep"
    elif 20.0 <= t < 23.0:
        transform = _rot_y_matrix(40.0)
        label = "head-turn"
    elif 30.0 <= t < 30.9 or 32.0 <= t < 32.9:
        mouth_open = 1.0
        label = "yawn"
    else:
        # Natural ~0.1s blink every ~3 seconds while otherwise alert.
        phase = t % 3.0
        if phase < 0.1:
            eye_open = 0.0
            label = "blink"

    lm = _synthetic_landmarks(eye_open, mouth_open)
    result = FaceResult(found=True, landmarks_px=lm, blendshapes={}, transform_matrix=transform)
    return result, label


def run_selftest(args) -> int:
    processor = FrameProcessor()
    duration_s = 40.0
    fps = 30.0
    dt = 1.0 / fps

    csv_writer = None
    csv_file = None
    if args.log:
        csv_file = open(args.log, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()

    # Exercise overlay rendering too, on a blank synthetic frame, to
    # prove the drawing code runs without a real camera image.
    ear_spark = overlay.Sparkline(capacity=150)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    seen_levels = set()
    danger_at = None
    warning_at = []
    t = 0.0
    n = int(duration_s * fps)
    wall_start = time.monotonic()
    for i in range(n):
        result, label = _selftest_scenario(t)
        m = processor.process(result, t)
        render_dashboard(frame.copy(), m, ear_spark, fps=fps)

        if csv_writer:
            csv_writer.writerow(metrics_to_row(m))

        seen_levels.add(m.risk.level)
        if m.risk.level == AlertLevel.DANGER and danger_at is None:
            danger_at = t
        if m.risk.level == AlertLevel.WARNING:
            warning_at.append(t)

        t += dt

    wall_elapsed = time.monotonic() - wall_start
    if csv_file:
        csv_file.close()

    print(f"Self-test: simulated {duration_s:.0f}s of driver data "
          f"({n} frames) in {wall_elapsed:.2f}s wall time "
          f"({n / wall_elapsed:.0f} frames/sec throughput on this machine).")
    print(f"Alert levels observed: {sorted(l.label for l in seen_levels)}")
    print(f"First DANGER at simulated t={danger_at:.2f}s "
          f"(expected: shortly after the 5.0-6.2s synthetic microsleep)"
          if danger_at is not None else "No DANGER level was reached -- UNEXPECTED.")
    if warning_at:
        print(f"WARNING observed across {len(warning_at):d} frames, "
              f"first at t={warning_at[0]:.2f}s, last at t={warning_at[-1]:.2f}s "
              "(expected: during the 20-23s head-turn and again during the "
              "two yawns after t=30s).")
    else:
        print("No WARNING level was reached -- UNEXPECTED.")

    ok = (
        danger_at is not None and 5.0 <= danger_at <= 7.0
        and AlertLevel.NORMAL in seen_levels
        and AlertLevel.WARNING in seen_levels
    )
    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=0, help="Webcam index (e.g. 0) or video file path")
    p.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task"))
    p.add_argument("--log", default=None, help="Path to write a per-frame CSV log")
    p.add_argument("--headless", action="store_true", help="Don't open a display window")
    p.add_argument("--seconds", type=float, default=None, help="Stop after N seconds")
    p.add_argument("--selftest", action="store_true",
                   help="Run the synthetic end-to-end self-test (no camera/model needed)")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.selftest:
        return run_selftest(args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
