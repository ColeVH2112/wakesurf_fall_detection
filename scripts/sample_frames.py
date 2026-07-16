"""Sample training frames from clips: sparse uniform frames for background
diversity plus dense bursts around high-motion moments (where falls live).

    python scripts/sample_frames.py [data/clips] [data/frames]
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}
UNIFORM_EVERY_S = 2.0     # one background frame every N seconds
MOTION_PERCENTILE = 95    # frames above this motion percentile get dense sampling
DENSE_STRIDE = 3          # keep every Nth frame inside high-motion bursts


def frame_motion(prev_gray, gray) -> float:
    return float(np.mean(cv2.absdiff(prev_gray, gray)))


def sample_video(video: Path, out_dir: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  cannot open {video}, skipping")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Pass 1: motion profile (downscaled for speed).
    motions: list[float] = [0.0]
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            motions.append(frame_motion(prev, gray))
        prev = gray
    if len(motions) < 2:
        cap.release()
        return 0
    thresh = float(np.percentile(motions, MOTION_PERCENTILE))

    # Pass 2: write selected frames.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    uniform_every = max(int(fps * UNIFORM_EVERY_S), 1)
    saved = 0
    for idx in range(len(motions)):
        ok, frame = cap.read()
        if not ok:
            break
        dense = motions[idx] >= thresh and idx % DENSE_STRIDE == 0
        uniform = idx % uniform_every == 0
        if not (dense or uniform):
            continue
        tag = "m" if dense else "u"
        out = out_dir / f"{video.stem}_{idx:06d}{tag}.jpg"
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved += 1
    cap.release()
    return saved


def main(clips_dir: str = "data/clips", frames_dir: str = "data/frames") -> None:
    out_root = Path(frames_dir)
    videos = [p for p in sorted(Path(clips_dir).rglob("*")) if p.suffix.lower() in VIDEO_EXTS]
    print(f"{len(videos)} clips to sample")
    total = 0
    for video in videos:
        out_dir = out_root / video.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        n = sample_video(video, out_dir)
        total += n
        print(f"  {video.name}: {n} frames")
    print(f"done: {total} frames -> {frames_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
