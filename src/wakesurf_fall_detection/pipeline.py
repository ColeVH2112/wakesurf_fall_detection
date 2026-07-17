"""End-to-end video pipeline: capture -> detect -> track -> features -> state machine.

Usage:
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --save out.mp4
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --show
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from .clips import ClipBuffer
from .features import FeatureExtractor, compute_splash_score
from .state_machine import Event, EventStateMachine, StateMachineConfig
from .tracker import ByteTrackWrapper, SimpleIoUTracker

# Resolves in a source checkout / editable install; absent in a wheel install,
# where the in-code defaults (StateMachineConfig etc.) take over.
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

ALERT_SOUND = "/System/Library/Sounds/Sosumi.aiff"


def load_config(path: str | Path | None) -> dict:
    if path is None:
        if not DEFAULT_CONFIG.exists():
            return {}
        path = DEFAULT_CONFIG
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _play_alert_sound() -> None:
    if sys.platform == "darwin" and Path(ALERT_SOUND).exists():
        try:
            subprocess.Popen(
                ["afplay", ALERT_SOUND],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass


class FallDetectionPipeline:
    def __init__(self, config: dict, detector=None):
        self.config = config
        self._detector = detector  # injectable for tests; built lazily otherwise
        self.sm_config = StateMachineConfig.from_dict(config.get("state_machine", {}))
        self.tracker_kind = config.get("tracker", {}).get("kind", "bytetrack")

    @property
    def detector(self):
        if self._detector is None:
            from .detector import UltralyticsDetector

            det_cfg = self.config.get("detector", {})
            self._detector = UltralyticsDetector(
                weights=det_cfg.get("weights", "yolov8n.pt"),
                conf=det_cfg.get("conf", 0.25),
                imgsz=det_cfg.get("imgsz", 960),
                device=det_cfg.get("device"),
            )
        return self._detector

    def _make_tracker(self, fps: float):
        if self.tracker_kind == "simple":
            return SimpleIoUTracker()
        try:
            return ByteTrackWrapper(fps=fps)
        except ImportError:
            return SimpleIoUTracker()

    def _make_clip_buffer(self, video_path: Path, fps: float) -> ClipBuffer | None:
        clip_cfg = self.config.get("clips", {})
        if not clip_cfg.get("enabled", True):
            return None
        return ClipBuffer(
            out_dir=clip_cfg.get("dir", "alerts"),
            stem=video_path.stem,
            fps=fps,
            pre_s=clip_cfg.get("pre_s", 12.0),
            post_s=clip_cfg.get("post_s", 6.0),
        )

    def process_video(
        self,
        video_path: str | Path,
        show: bool = False,
        save_path: str | Path | None = None,
        frame_stride: int = 1,
        quiet: bool = False,
    ) -> list[Event]:
        import cv2

        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        effective_fps = fps / frame_stride

        tracker = self._make_tracker(effective_fps)
        extractor = FeatureExtractor(fps=effective_fps, frame_height=height)
        sm = EventStateMachine(self.sm_config)
        clip_buffer = self._make_clip_buffer(video_path, effective_fps)
        sound_on = self.config.get("alerts", {}).get("sound", True)

        writer = None
        if save_path:
            writer = cv2.VideoWriter(
                str(save_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                effective_fps,
                (width, height),
            )

        all_events: list[Event] = []
        last_box = None
        frame_idx = -1
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % frame_stride:
                    continue
                t = frame_idx / fps

                detections = self.detector(frame)
                tracks = tracker.update(detections)
                primary = tracker.primary_person_track()
                box = primary.xyxy if primary is not None else None
                splash = 0.0
                ref_box = box or last_box
                if ref_box is not None:
                    splash = compute_splash_score(frame, ref_box)
                if box is not None:
                    last_box = box

                feats = extractor.update(t, detections, primary, splash_score=splash)
                events = sm.update(feats)
                for ev in events:
                    all_events.append(ev)
                    if not quiet:
                        print(
                            f"[{ev.t:8.2f}s] {ev.kind:<18} "
                            f"{ev.state_from.value} -> {ev.state_to.value} {ev.meta or ''}"
                        )
                    if ev.kind == "rider_down":
                        if clip_buffer is not None:
                            clip_buffer.trigger(t)
                        if sound_on:
                            _play_alert_sound()

                if clip_buffer is not None:
                    saved = clip_buffer.add(t, frame)
                    if saved and not quiet:
                        print(f"          alert clip saved: {saved}")

                if show or writer is not None:
                    from .viz import draw_overlay

                    annotated = draw_overlay(frame, tracks, sm.state, feats)
                    if writer is not None:
                        writer.write(annotated)
                    if show:
                        cv2.imshow("wakesurf-fall-detection", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if clip_buffer is not None:
                saved = clip_buffer.close()
                if saved and not quiet:
                    print(f"          alert clip saved: {saved}")
            if show:
                cv2.destroyAllWindows()
        return all_events


def main() -> None:
    ap = argparse.ArgumentParser(description="Run fall detection over a video file")
    ap.add_argument("video", help="path to a video file")
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--show", action="store_true", help="display live overlay window")
    ap.add_argument("--save", default=None, help="write annotated video to this path")
    ap.add_argument("--events-out", default=None, help="write detected events as JSON")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--quiet", action="store_true", help="suppress per-event logging")
    args = ap.parse_args()

    pipeline = FallDetectionPipeline(load_config(args.config))
    events = pipeline.process_video(
        args.video,
        show=args.show,
        save_path=args.save,
        frame_stride=args.stride,
        quiet=args.quiet,
    )

    alerts = [ev for ev in events if ev.kind == "rider_down"]
    print(f"\n{len(events)} events, {len(alerts)} rider-down alerts")
    if args.events_out:
        payload = [
            {
                "kind": ev.kind,
                "t": ev.t,
                "from": ev.state_from.value,
                "to": ev.state_to.value,
                "meta": ev.meta,
            }
            for ev in events
        ]
        Path(args.events_out).write_text(json.dumps(payload, indent=2))
        print(f"events written to {args.events_out}")


if __name__ == "__main__":
    main()
