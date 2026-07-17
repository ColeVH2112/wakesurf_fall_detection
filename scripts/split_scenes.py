"""Split downloaded videos into per-scene clips (compilations are many runs
stitched together; training/eval wants continuous single-scene clips).

Requires ffmpeg on PATH (brew install ffmpeg).

    python scripts/split_scenes.py [data/raw] [data/clips]
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from scenedetect import detect, ContentDetector, split_video_ffmpeg

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}


def main(raw_dir: str = "data/raw", clips_dir: str = "data/clips") -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH — install it first (brew install ffmpeg)")

    out_root = Path(clips_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    videos = [p for p in sorted(Path(raw_dir).iterdir()) if p.suffix.lower() in VIDEO_EXTS]
    print(f"{len(videos)} videos to split")

    failures: list[str] = []
    for video in videos:
        out_dir = out_root / video.stem
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"  {video.stem}: already split, skipping")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)

        scenes = detect(str(video), ContentDetector(threshold=27.0))
        if not scenes:
            # split_video_ffmpeg with an empty scene list writes nothing —
            # a single-shot video must be copied through as its own clip.
            print(f"  {video.stem}: no cuts found, copying whole video as one clip")
            shutil.copy2(video, out_dir / f"{video.stem}-Scene-001{video.suffix}")
            continue

        print(f"  {video.stem}: {len(scenes)} scene(s)")
        rc = split_video_ffmpeg(str(video), scenes, output_dir=str(out_dir), show_progress=False)
        if rc != 0 or not any(out_dir.iterdir()):
            failures.append(video.name)
            print(f"  {video.stem}: ffmpeg split FAILED (rc={rc})")

    if failures:
        sys.exit(f"{len(failures)} video(s) failed to split: {', '.join(failures)}")
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:])
