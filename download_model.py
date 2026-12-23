#!/usr/bin/env python3
"""
Fetch the MediaPipe FaceLandmarker model bundle.

Why this is a separate script instead of hard-coding a URL fetch inside
run_demo.py: model files move. As of this writing (Dec 2026), Google's
official docs page for face_landmarker lists the download at:

    https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task

(Older tutorials/blog posts point at
`storage.googleapis.com/mediapipe-models/...` -- that used to work but
Google has since moved hosting for this particular bundle to Hugging
Face. If this script's URL 404s for you, check
https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker#models
for the current link and update MODEL_URL below.)

Usage:
    python download_model.py                  # saves to ./models/face_landmarker.task
    python download_model.py --out some/path.task
"""

import argparse
import hashlib
import os
import sys
import urllib.request

MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/"
    "resolve/main/face_landmarker.task"
)
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, help="Where to save the .task file")
    parser.add_argument("--url", default=MODEL_URL, help="Override the download URL")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"Downloading model from:\n  {args.url}\nto:\n  {args.out}\n")
    try:
        urllib.request.urlretrieve(args.url, args.out)
    except Exception as exc:  # noqa: BLE001 - want to surface any failure plainly
        print(f"Download failed: {exc}", file=sys.stderr)
        print(
            "\nIf this URL no longer works, check the current link at:\n"
            "https://developers.google.com/edge/mediapipe/solutions/vision/"
            "face_landmarker#models\nand re-run with --url <new-url>.",
            file=sys.stderr,
        )
        return 1

    size = os.path.getsize(args.out)
    sha256 = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"Saved {size / 1e6:.1f} MB.\nSHA-256: {sha256}")
    print(
        "\nNote this hash if you want to pin/verify the model in a CI "
        "pipeline later -- Google does not currently publish an official "
        "checksum for this file, so pinning your own first-download hash "
        "is the practical way to detect an unexpected model swap."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
