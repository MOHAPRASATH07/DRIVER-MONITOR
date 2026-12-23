"""
Thin wrapper around MediaPipe's Tasks-API FaceLandmarker.

Why this file exists rather than calling mediapipe directly in
run_demo.py: almost every public tutorial (LearnOpenCV, countless
GitHub repos, YouTube walkthroughs) targets the legacy
`mediapipe.solutions.face_mesh` API. As of the mediapipe version
installed and verified in this project's development environment
(0.10.32, Dec 2026), `mediapipe.solutions` no longer exists at all --
those tutorials' code raises `AttributeError: module 'mediapipe' has no
attribute 'solutions'` before a single frame is processed. The current,
supported surface is the Tasks API (`mediapipe.tasks.python.vision.
FaceLandmarker`), which also happens to expose two things the legacy
API never did and that this project relies on:

  1. `output_facial_transformation_matrixes=True` -- a model-estimated
     4x4 head-pose transform per frame, which is a materially better
     signal than fitting solvePnP to 6 landmark points (what most
     tutorials do), especially under the webcam-grade lensing and
     varied focal lengths a real deployment would see.
  2. `output_face_blendshapes=True` -- 52 ARKit-compatible blendshape
     scores (eyeBlinkLeft/Right, jawOpen, ...) computed by the model
     itself, which this project uses as a second, independent signal
     alongside the classic geometric EAR/MAR, rather than relying on
     geometry alone.

Model file: this wrapper expects a local `face_landmarker.task` bundle
(see ../download_model.py or README.md for the current download URL --
verified against Google's official docs as of Dec 2026, Google has
moved hosting of this file to Hugging Face, which is worth knowing if
you've seen an older storage.googleapis.com URL in older tutorials).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import mediapipe as mp

from . import constants as C

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


@dataclass
class FaceResult:
    found: bool
    landmarks_px: List[tuple]          # [(x_px, y_px, z), ...] length 478, empty if not found
    blendshapes: dict                   # {category_name: score}
    transform_matrix: Optional[list]    # 4x4 row-major, or None


class FacePipeline:
    """Runs FaceLandmarker in VIDEO mode (we feed it a monotonically
    increasing timestamp per frame, which is what unlocks MediaPipe's
    internal temporal smoothing -- IMAGE mode treats every frame as
    independent and is noticeably jitterier for this use case)."""

    def __init__(self, model_path: str, num_faces: int = 1) -> None:
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def process(self, bgr_frame, timestamp_ms: int) -> FaceResult:
        import cv2

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return FaceResult(found=False, landmarks_px=[], blendshapes={}, transform_matrix=None)

        h, w = bgr_frame.shape[:2]
        lm = result.face_landmarks[0]
        landmarks_px = [(p.x * w, p.y * h, p.z * w) for p in lm]

        blendshapes = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                blendshapes[cat.category_name] = cat.score

        transform = None
        if result.facial_transformation_matrixes:
            m = result.facial_transformation_matrixes[0]
            # m is a 4x4 numpy array (row-major) per the Tasks API.
            transform = [[float(m[i][j]) for j in range(4)] for i in range(4)]

        return FaceResult(
            found=True,
            landmarks_px=landmarks_px,
            blendshapes=blendshapes,
            transform_matrix=transform,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FacePipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def points_for_indices(landmarks_px: Sequence[tuple], indices: Sequence[int]):
    return [(landmarks_px[i][0], landmarks_px[i][1]) for i in indices]
