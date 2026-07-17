"""Batch evaluation: run the pipeline over labeled videos and report the
product metrics (event recall, false alarms per riding-hour, latency).

    python -m wakesurf_fall_detection.evaluate data/clips \
        --timelines data/labels/timelines.csv [--config ...] [--stride 2]

Timeline video_ids must match video filenames (without extension); videos are
found anywhere under the given directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .metrics import EventMetrics, evaluate_events, load_timelines

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}


def find_video(videos_dir: str | Path, video_id: str) -> Path | None:
    for p in Path(videos_dir).rglob(f"{video_id}.*"):
        if p.suffix.lower() in VIDEO_EXTS:
            return p
    return None


def evaluate_directory(
    pipeline,
    videos_dir: str | Path,
    timelines_path: str | Path,
    frame_stride: int = 1,
) -> dict:
    timelines = load_timelines(str(timelines_path))
    per_video: dict[str, EventMetrics] = {}
    missing: list[str] = []
    all_latencies: list[float] = []
    totals = {"falls": 0, "detected": 0, "false_alarms": 0, "riding_seconds": 0.0}

    for video_id, tl in sorted(timelines.items()):
        video = find_video(videos_dir, video_id)
        if video is None:
            missing.append(video_id)
            continue
        events = pipeline.process_video(video, frame_stride=frame_stride, quiet=True)
        alerts = [ev.t for ev in events if ev.kind == "rider_down"]
        m = evaluate_events(alerts, tl.falls, tl.riding_seconds)
        per_video[video_id] = m
        totals["falls"] += m.n_falls
        totals["detected"] += m.n_detected
        totals["false_alarms"] += m.n_false_alarms
        totals["riding_seconds"] += m.riding_seconds
        all_latencies.extend(m.latencies)

    overall = EventMetrics(
        n_falls=totals["falls"],
        n_detected=totals["detected"],
        n_false_alarms=totals["false_alarms"],
        riding_seconds=totals["riding_seconds"],
        latencies=all_latencies,
    )
    return {"per_video": per_video, "overall": overall, "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate fall detection against labeled timelines")
    ap.add_argument("videos_dir", help="directory containing the labeled videos")
    ap.add_argument("--timelines", default="data/labels/timelines.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    from .pipeline import FallDetectionPipeline, load_config

    pipeline = FallDetectionPipeline(load_config(args.config))
    report = evaluate_directory(pipeline, args.videos_dir, args.timelines, args.stride)

    print(f"\n{'video':<28} {'metrics'}")
    for video_id, m in report["per_video"].items():
        print(f"{video_id:<28} {m.summary()}")
    print("-" * 72)
    print(f"{'OVERALL':<28} {report['overall'].summary()}")
    if report["missing"]:
        print(f"\nWARNING: no video found for {len(report['missing'])} timeline id(s): "
              f"{', '.join(report['missing'])}")


if __name__ == "__main__":
    main()
