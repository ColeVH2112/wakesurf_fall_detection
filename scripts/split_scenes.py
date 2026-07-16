"""Split downloaded videos into per-scene clips (compilations are many runs
stitched together; training/eval wants continuous single-scene clips).

    python scripts/split_scenes.py [data/raw] [data/clips]
"""

from __future__ import annotations

import sys
from pathlib import Path

from scenedetect import detect, ContentDetector, split_video_ffmpeg

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}


def main(raw_dir: str = "data/raw", clips_dir: str = "data/clips") -> None:
    out_root = Path(clips_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    videos = [p for p in sorted(Path(raw_dir).iterdir()) if p.suffix.lower() in VIDEO_EXTS]
    print(f"{len(videos)} videos to split")

    for video in videos:
        out_dir = out_root / video.stem
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"  {video.stem}: already split, skipping")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        scenes = detect(str(video), ContentDetector(threshold=27.0))
        if not scenes:
            print(f"  {video.stem}: no cuts found, keeping whole video as one clip")
        print(f"  {video.stem}: {max(len(scenes), 1)} scene(s)")
        split_video_ffmpeg(
            str(video),
            scenes,
            output_dir=str(out_dir),
            show_progress=False,
        )
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:])
