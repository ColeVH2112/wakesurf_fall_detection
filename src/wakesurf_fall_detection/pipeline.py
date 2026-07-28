"""End-to-end video pipeline: capture -> detect -> track -> features -> state machine.

Usage:
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --save out.mp4
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --show
    python -m wakesurf_fall_detection.pipeline rtsp://boat-cam/stream   # live source
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .alerts import make_alert_sink
from .clips import ClipBuffer
from .features import Detection, FeatureExtractor, compute_splash_score
from .state_machine import Event, EventStateMachine, RiderState, StateMachineConfig
from .tracker import PERSON_CLASSES, ByteTrackWrapper, RiderSelector, SimpleIoUTracker

# Resolves in a source checkout / editable install; absent in a wheel install,
# where the in-code defaults (StateMachineConfig etc.) take over.
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

# States in which the run is "hot": splash analysis matters and the clip
# ring must be recording. IDLE frames feed neither — on a fleet, most hours
# are IDLE, and per-frame JPEG + HSV work there is pure waste.
HOT_STATES = (RiderState.RIDING, RiderState.FALL_SUSPECTED, RiderState.RIDER_DOWN)
BUFFERING_STATES = (
    RiderState.STARTING,
    RiderState.RIDING,
    RiderState.FALL_SUSPECTED,
    RiderState.RIDER_DOWN,
    RiderState.RECOVERY,
)


def load_config(path: str | Path | None) -> dict:
    if path is None:
        if not DEFAULT_CONFIG.exists():
            return {}
        path = DEFAULT_CONFIG
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _is_live_source(source: str) -> bool:
    s = str(source)
    return s.isdigit() or s.startswith(("rtsp://", "rtmp://", "http://", "https://"))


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

    def _pixel_roi(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        """Tow-zone ROI from config (normalized x1,y1,x2,y2) -> pixel coords.

        On a fixed camera this is the main efficiency lever: the detector runs
        on the crop instead of the full frame, and rider election is confined
        to the tow zone so boat occupants can't compete for primary.
        """
        roi = self.config.get("detector", {}).get("roi")
        if not roi:
            return None
        x1, y1, x2, y2 = roi
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                f"detector.roi must be normalized [x1,y1,x2,y2] within [0,1], got {roi}"
            )
        px = (int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height))
        if px[2] - px[0] < 32 or px[3] - px[1] < 32:
            raise ValueError(f"detector.roi too small after scaling: {px}")
        return px

    def _detect(self, frame, roi: tuple[int, int, int, int] | None) -> list[Detection]:
        if roi is None:
            return self.detector(frame)
        x1, y1, x2, y2 = roi
        dets = self.detector(frame[y1:y2, x1:x2])
        return [
            Detection(
                xyxy=(d.xyxy[0] + x1, d.xyxy[1] + y1, d.xyxy[2] + x1, d.xyxy[3] + y1),
                conf=d.conf,
                cls=d.cls,
            )
            for d in dets
        ]

    def _warmup_and_check_budget(self, frame, roi, effective_fps: float, quiet: bool) -> None:
        """Load + warm the model before the loop and verify the frame budget.

        Without this, the first live frames pay the multi-second model load
        (a blind window at boot), and a too-slow device silently drops the
        effective detection rate until falls fit between inferences.
        """
        self._detect(frame, roi)  # builds + warms lazily-created model
        t0 = time.perf_counter()
        self._detect(frame, roi)
        latency = time.perf_counter() - t0
        budget = 1.0 / effective_fps
        if not quiet and latency > budget:
            print(
                f"WARNING: detector latency {latency*1000:.0f} ms exceeds the "
                f"{budget*1000:.0f} ms frame budget at {effective_fps:.1f} fps — "
                f"raise --stride, lower detector.imgsz, or set detector.roi"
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

        source = str(video_path)
        live = _is_live_source(source)
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video source: {source}")
        video_path = Path(source if not source.isdigit() else f"camera{source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or not (1.0 <= fps <= 240.0):
            fallback = float(self.config.get("capture", {}).get("fallback_fps", 30.0))
            if not quiet:
                print(f"WARNING: source reports fps={fps!r}; assuming {fallback}")
            fps = fallback
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        effective_fps = fps / frame_stride
        roi = self._pixel_roi(width, height)

        tracker = self._make_tracker(effective_fps)
        selector = RiderSelector(roi=tuple(float(v) for v in roi) if roi else None)
        extractor = FeatureExtractor(fps=effective_fps, frame_height=height)
        sm = EventStateMachine(self.sm_config)
        clip_buffer = self._make_clip_buffer(video_path, effective_fps)
        alert_sink = make_alert_sink(self.config.get("alerts", {}))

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
        first_frame = None
        # An injected detector (tests) needs no model load or budget check —
        # and extra warmup calls would desync scripted fakes. Warmup happens
        # BEFORE the clock starts: on a live source, a multi-second model load
        # inside the loop would appear as a giant t jump between the first two
        # frames and instantly satisfy every dwell timer.
        if self._detector is None:
            ok, first_frame = cap.read()
            if not ok:
                cap.release()
                return []
            self._warmup_and_check_budget(first_frame, roi, effective_fps, quiet)
        t_start = time.monotonic()
        try:
            while True:
                if first_frame is not None:
                    ok, frame = True, first_frame
                    first_frame = None
                else:
                    ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % frame_stride:
                    continue
                # Files use frame arithmetic (exact, replayable); live sources
                # use wall-clock, because dropped/late frames would silently
                # desync every seconds-based threshold from reality.
                t = (time.monotonic() - t_start) if live else frame_idx / fps

                detections = self._detect(frame, roi)
                # Track PEOPLE only: letting surfboard boxes into a
                # class-agnostic association can steal the rider's track.
                tracks = tracker.update([d for d in detections if d.cls in PERSON_CLASSES])
                primary = selector.select(
                    tracks, t, riding=sm.state in HOT_STATES
                )
                box = primary.xyxy if primary is not None else None
                # The lock can miss its moment (riding_started can fire on a
                # frame where EMA keeps the dwell alive but the track blinked)
                # — retry every hot frame until it takes.
                if sm.state in HOT_STATES and selector.locked_id is None and primary is not None:
                    selector.lock(primary)

                splash = 0.0
                if sm.state in HOT_STATES:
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
                    if ev.kind == "riding_started" and primary is not None:
                        selector.lock(primary)
                    elif ev.kind in ("recovery_complete", "start_abandoned"):
                        selector.unlock()
                    elif ev.kind == "rider_down":
                        if clip_buffer is not None:
                            clip_buffer.trigger(t)
                        alert_sink.fire(ev.meta)
                    elif ev.kind == "rider_down_suppressed":
                        # No chime (that's the point of the cooldown), but the
                        # clip still saves — suppressed events are exactly the
                        # ambiguous footage the data flywheel needs.
                        if clip_buffer is not None:
                            clip_buffer.trigger(t)

                if clip_buffer is not None and (
                    sm.state in BUFFERING_STATES or clip_buffer.is_active
                ):
                    saved = clip_buffer.add(t, frame)
                    if saved and not quiet:
                        print(f"          alert clip saved: {saved}")

                if show or writer is not None:
                    from .viz import draw_overlay

                    annotated = draw_overlay(frame, tracks, sm.state, feats)
                    if roi is not None:
                        cv2.rectangle(annotated, roi[:2], roi[2:], (90, 90, 90), 1)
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
    ap.add_argument("video", help="video file, rtsp/http URL, or webcam index")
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
