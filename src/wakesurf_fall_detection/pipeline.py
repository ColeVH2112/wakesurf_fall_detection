"""End-to-end video pipeline: capture -> detect -> rider check (or tracker) -> decision machine.

Usage:
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --save out.mp4
    python -m wakesurf_fall_detection.pipeline data/clips/run01.mp4 --show
    python -m wakesurf_fall_detection.pipeline rtsp://boat-cam/stream   # live, Ctrl-C ends it
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

import yaml

from .alerts import make_alert_sink, make_camera_lost_sink, make_early_warning_sink, say
from .capture import LOST_S, LiveCamera, Watchdog, stay_awake
from .clips import ClipBuffer
from .evidence import MAX_FRAME_S
from .features import Detection
from .session import (
    HOT_STATES,
    DetectionSession,
    SessionSettings,
    StepResult,
    make_tracker,
    split_detections,
)
from .state_machine import Event, RiderState

# Resolves in a source checkout / editable install; absent in a wheel install,
# where the in-code defaults (StateMachineConfig etc.) take over.
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

# HOT_STATES (from session) are the states in which splash analysis matters.
# The clip ring records in BUFFERING_STATES. IDLE frames feed neither: on a
# fleet, most hours are IDLE, and per-frame JPEG + HSV work there is pure waste.
__all__ = ["HOT_STATES", "FallDetectionPipeline", "StepResult", "load_config"]
BUFFERING_STATES = (
    RiderState.STARTING,
    RiderState.RIDING,
    RiderState.FALL_SUSPECTED,
    RiderState.RIDER_DOWN,
    RiderState.RECOVERY,
)
ALARM_TEXT_S = 2.0  # RIDER DOWN stays on the picture this long
CUT_OFF_S = 10.0  # the rider is cut off for this much longer than they are not: say so once
LOW_FPS = 5  # below this many watched frames a second, say so
# How long OpenCV may wait for a network camera, instead of its 30 s: to open it, and
# for data once it is open. A run is blind that long before it tries again.
OPEN_WAIT_S, READ_WAIT_S = 15, 5


def cut_off_hint(by_roi: bool) -> str:
    edge, advice = ("lower edge of detector.roi", "move that edge down") if by_roi else (
        "bottom of the picture", "aim the camera lower")
    return (f"HINT: somebody who is riding has been cut off by the {edge} for {CUT_OFF_S:.0f} s or more. "
            f"If it is the rider, {advice}: falls are missed this way.")


def load_config(path: str | Path | None) -> dict:
    if path is None:
        if not DEFAULT_CONFIG.exists():
            return {}
        path = DEFAULT_CONFIG
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def find_weights(path: str | None) -> str:
    """The rider check's weights file: as given, or relative to the repo root."""
    if not path:
        raise ValueError("decision.logic evidence needs rider_check.weights (scripts/rider/train.py)")
    for p in (Path(path), DEFAULT_CONFIG.parents[1] / path):
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"rider_check.weights not found: {path}. Train it with scripts/rider/train.py, or run the "
        "older design, which needs no rider check: --config configs/stages/dwell_v4.yaml"
    )


def _is_live_source(source: str) -> bool:
    """A camera number, a device (/dev/video0), or an address (rtsp://, http://, udp://...)."""
    s = source.lower()
    if s.startswith("/dev/"):
        return not Path(source).is_file()  # /dev/shm holds ordinary files
    return s.isdigit() or (_is_address(s) and not s.startswith("file:"))


def _is_address(source: str) -> bool:
    return re.match(r"[a-z][a-z0-9+.-]*://", source, re.IGNORECASE) is not None


class FallDetectionPipeline:
    def __init__(self, config: dict, detector=None, rider_check=None):
        self.config = config
        self._detector = detector  # injectable for tests; built lazily otherwise
        self._rider_check = rider_check  # likewise
        # Parsed (and validated) once, so a config typo fails before any video opens.
        self.settings = SessionSettings.from_config(config)
        self.sm_config = self.settings.sm_config
        self.tracker_kind = self.settings.tracker_kind

    @property
    def det_conf(self) -> float:
        """detector.conf: boxes at or above it go to the tracker."""
        return float((self.config.get("detector") or {}).get("conf", 0.25))

    @property
    def detect_floor(self) -> float:
        """The confidence the detector runs at: detector.conf, or the rider
        rescue or tracker low-box floor when one is lower (the boxes in
        between only ever reach those two, see split_detections)."""
        return min(self.det_conf, self.settings.weak_floor)

    @property
    def detector(self):
        if self._detector is None:
            from .detector import UltralyticsDetector

            det_cfg = self.config.get("detector", {})
            self._detector = UltralyticsDetector(
                weights=det_cfg.get("weights", "yolov8n.pt"),
                conf=self.detect_floor,
                imgsz=det_cfg.get("imgsz", 960),
                device=det_cfg.get("device"),
            )
        return self._detector

    @property
    def rider_check(self):
        """The rider check (decision.logic evidence), or None for the other logics."""
        if self.settings.logic != "evidence":
            return None
        if self._rider_check is None:
            from .rider import RiderCheck

            cfg = self.settings.rider_check
            self._rider_check = RiderCheck(
                find_weights(cfg.weights), device=(self.config.get("detector") or {}).get("device"),
                min_conf=cfg.min_conf,
            )
        return self._rider_check

    def _make_tracker(self, fps: float):
        if self.settings.logic == "evidence":
            return None
        return make_tracker(self.tracker_kind, fps, self.settings)

    def make_session(
        self, fps: float, width: int, height: int, warm: bool = False
    ) -> DetectionSession:
        """A fresh per-run session for frames of this size at this EFFECTIVE fps.

        Use it to replay cached detections without a video: call
        session.step(t, detections) per frame, with t in seconds.
        """
        roi = self._pixel_roi(width, height)
        return DetectionSession(
            self.settings,
            fps=fps,
            frame_height=height,
            roi=tuple(float(v) for v in roi) if roi else None,
            warm=warm,
            tracker=self._make_tracker(fps),
            frame_width=width,
        )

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
        """The frame's boxes in frame pixels, with the rider check's probability
        on the person boxes when the decision logic uses it."""
        if roi is None:
            dets = self.detector(frame)
        else:
            x1, y1, x2, y2 = roi
            dets = [
                dataclasses.replace(
                    d, xyxy=(d.xyxy[0] + x1, d.xyxy[1] + y1, d.xyxy[2] + x1, d.xyxy[3] + y1)
                )
                for d in self.detector(frame[y1:y2, x1:x2])
            ]
        # The rider check sees the whole frame: a crop near the ROI's edge
        # keeps the water around the person, as in its training data.
        check = self.rider_check
        return dets if check is None else check(frame, dets)

    def _watch(self, session: DetectionSession, t: float, frame, roi) -> StepResult:
        """Detect on one frame and move the session on."""
        detections = self._detect(frame, roi)
        if self.detect_floor < self.det_conf:
            strong, weak = split_detections(detections, self.det_conf)
            return session.step(t, strong, frame, weak=weak)
        return session.step(t, detections, frame)

    def _warm_up(self, frame, roi, effective_fps: float, live: bool, quiet: bool) -> None:
        """Load the models before the loop and time a frame.

        Without this, the first live frames pay the multi-second model load
        (a blind window at boot).
        """
        self._detect(frame, roi)  # builds + warms lazily-created models
        t0 = time.perf_counter()
        self._detect(frame, roi)
        latency = time.perf_counter() - t0
        if not live or quiet:
            return
        if latency > 1.0 / effective_fps:
            print(
                f"WARNING: {latency*1000:.0f} ms per frame, and the camera sends {effective_fps:.0f} "
                f"a second: about {1/latency:.0f} a second will be watched, always the newest. "
                f"A smaller detector.imgsz is faster and loses small riders."
            )
        if min(effective_fps, 1.0 / latency) < LOW_FPS:
            print(
                f"WARNING: fewer than {LOW_FPS} frames a second. There will be more false alarms, "
                f"and a fall right beside somebody else can be missed."
            )

    def process_video(
        self,
        video_path: str | Path,
        show: bool = False,
        save_path: str | Path | None = None,
        frame_stride: int = 1,
        quiet: bool = False,
        start_frame: int = 0,
        end_frame: int | None = None,
        warm: bool = False,
        on_step: Callable[[StepResult, object], None] | None = None,
    ) -> list[Event]:
        """Run the pipeline over a file or live source and return its events.

        start_frame/end_frame (files only) restrict processing to frames
        [start_frame, end_frame); event times are then seconds from start_frame,
        matching labels measured from a shot's first frame. `warm` starts the
        decision machine as if the rider was already riding. `on_step(result,
        frame)` is called after every processed frame with the raw, unannotated
        frame; the overlay for show/save is drawn on a copy.

        A live source has no end: it runs until q in the window or Ctrl-C. When the
        computer is slower than the camera it skips to the newest frame. When no frame
        has been watched for 2 s, because the camera stopped sending, its frames cannot be
        read or the computer hangs, it sounds its own alarm and keeps trying (capture.py).
        """
        import cv2

        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
        if start_frame < 0 or (end_frame is not None and end_frame <= start_frame):
            raise ValueError(f"bad frame range [{start_frame}, {end_frame})")

        source = str(video_path)
        live = _is_live_source(source)
        if live and (start_frame or end_frame is not None):
            raise ValueError("start_frame/end_frame apply to video files, not live sources")
        cap = _open(source)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video source: {source}")
        if source.lower().startswith("http") and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
            live = False  # a recording on a web server: it has a length, a camera has none
        video_path = Path(source if not source.isdigit() else f"camera{source}")
        if start_frame:
            cap = _seek(cap, source, start_frame)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or not (1.0 <= fps <= 240.0):
            fallback = float(self.config.get("capture", {}).get("fallback_fps", 30.0))
            if not quiet:
                print(f"WARNING: source reports fps={fps!r}; assuming {fallback}")
            fps = fallback
        ok, first_frame = cap.read()
        if not ok:
            cap.release()
            raise ValueError(f"no picture from {source}")
        height, width = first_frame.shape[:2]
        effective_fps = fps / frame_stride
        roi = self._pixel_roi(width, height)

        session = self.make_session(effective_fps, width, height, warm=warm)
        clip_buffer = self._make_clip_buffer(video_path, None if live else effective_fps)
        alerts_cfg = self.config.get("alerts", {})
        alert_sink = make_alert_sink(alerts_cfg)
        early_sink = make_early_warning_sink(alerts_cfg)
        lost_sink = make_camera_lost_sink(alerts_cfg) if live else None

        writer = None
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(save_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                effective_fps,
                (width, height),
            )
            if not writer.isOpened():
                cap.release()
                raise ValueError(f"cannot write a video to {save_path} (does the name end in .mp4?)")

        all_events: list[Event] = []
        # An injected detector (tests) needs no model load or timing, and extra
        # warmup calls would desync scripted fakes. It happens BEFORE the clock
        # starts: on a live source, a multi-second model load inside the loop
        # would appear as a giant t jump between the first two frames. A camera is
        # read meanwhile: a server that waits for its reader falls behind, and
        # ffmpeg's needs up to a minute to catch up.
        camera = LiveCamera(cap, lambda: _open(source), frame_stride) if live else None
        if self._detector is None:
            try:
                self._warm_up(first_frame, roi, effective_fps, live, quiet)
            except BaseException:
                if camera is not None:
                    camera.close()
                raise
        frames = (
            _live_frames(camera, (width, height)) if live
            else _file_frames(cap, start_frame, end_frame, frame_stride, fps, first_frame)
        )
        watched = written = failed = 0
        cut_off_s: float | None = 0.0  # how much longer the rider was cut off by the bottom edge than not
        last_t = 0.0
        trouble = error = None  # why no frame is being watched, and the last error
        alarm_until = 0.0

        def nobody_watches(seconds: float) -> None:
            lost_sink.fire({"lost_s": seconds})
            if not quiet:
                say(f"nobody has watched the rider for {seconds:.0f} s: {trouble or 'no new picture, or the computer hangs'}")

        awake = stay_awake() if live else None
        watchdog = Watchdog(nobody_watches) if live else None
        try:
            for frame_idx, t, frame in frames:
                step = None
                if frame is None:
                    trouble = "no picture from the camera"
                else:
                    try:
                        step = self._watch(session, t, frame, roi)
                    except Exception as e:
                        if not live:
                            raise
                        trouble = error = repr(e)
                        failed += 1
                if step is None:
                    if show and cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                watched += 1
                if watchdog is not None:
                    trouble, blind = None, watchdog.watched()
                    if blind is not None and not quiet:
                        say(f"watching again after {blind:.0f} s")

                step.frame_idx = frame_idx
                if step.cut_off is not None and cut_off_s is not None:
                    dt = min(t - last_t, MAX_FRAME_S)
                    cut_off_s = max(0.0, cut_off_s + (dt if step.cut_off else -dt))
                    if cut_off_s >= CUT_OFF_S:
                        cut_off_s = None  # once is enough
                        if not quiet:
                            say(cut_off_hint(by_roi=roi is not None and roi[3] < height))
                last_t = t
                for ev in step.events:
                    all_events.append(ev)
                    if ev.kind == "fall_suspected":
                        early_sink.fire(ev.meta)
                    elif ev.kind == "rider_down":
                        alert_sink.fire(ev.meta)  # before anything that could go wrong
                        alarm_until = t + ALARM_TEXT_S
                    # A suppressed alert has no chime (that's the point of the
                    # cooldown), but its clip still saves: suppressed events are
                    # exactly the ambiguous footage the data flywheel needs.
                    if ev.kind in ("rider_down", "rider_down_suppressed") and clip_buffer is not None:
                        clip_buffer.trigger(t)
                    if not quiet:
                        say(
                            f"[{ev.t:8.2f}s] {ev.kind:<18} "
                            f"{ev.state_from.value} -> {ev.state_to.value} {ev.meta or ''}"
                        )

                if clip_buffer is not None and (
                    step.state in BUFFERING_STATES or clip_buffer.is_active
                ):
                    saved = clip_buffer.add(t, frame)
                    if saved and not quiet:
                        say(f"          alert clip saved: {saved}")

                if on_step is not None:
                    on_step(step, frame)

                if show or writer is not None:
                    from .viz import draw_overlay

                    # draw_overlay draws in place; a caller that kept the frame
                    # from on_step (a review buffer) must keep the raw pixels.
                    annotated = draw_overlay(
                        frame.copy() if on_step is not None else frame,
                        step.tracks,
                        step.state,
                        step.features,
                        locked_id=step.locked_id,
                        mode=self.settings.logic,
                        alarm=t < alarm_until,
                    )
                    if roi is not None:
                        cv2.rectangle(annotated, roi[:2], roi[2:], (90, 90, 90), 1)
                    if writer is not None:
                        # A live camera's skipped frames are filled in, so that the
                        # video keeps its time (up to LOST_S after a dropout).
                        due = round(t * effective_fps) + 1 if live else written + 1
                        for _ in range(min(due - written, round(LOST_S * effective_fps))):
                            writer.write(annotated)
                        written = max(written, due)
                    if show:
                        cv2.imshow("wakesurf-fall-detection", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        except KeyboardInterrupt:
            if not live:
                raise
        except (Exception, SystemExit):
            if live:
                lost_sink.fire({"lost_s": 0.0})  # nobody is watching any more
            raise
        finally:
            if awake is not None:
                awake.terminate()
            if watchdog is not None:
                watchdog.close()
            if camera is not None:
                camera.close()
                if not quiet:
                    say(
                        f"watched {watched} of {camera.sent} camera frames"
                        + (f", {failed} failed, the last one with {error}" if failed else "")
                    )
            else:
                cap.release()
            if writer is not None:
                writer.release()
            if clip_buffer is not None:
                saved = clip_buffer.close()
                if saved and not quiet:
                    say(f"          alert clip saved: {saved}")
            if show:
                cv2.destroyAllWindows()
        return all_events


def _open(source: str):
    import cv2

    if source.isdigit():
        return cv2.VideoCapture(int(source))
    if _is_address(source) and cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(OPEN_WAIT_S * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(READ_WAIT_S * 1000),
        ])
    return cv2.VideoCapture(source)


def _file_frames(cap, start_frame, end_frame, stride, fps, first):
    """(index, seconds since start_frame, frame) for every stride-th frame of a
    file. The seconds are frame arithmetic: exact, and the same in a replay.
    `first` is the frame at start_frame, which has been read already."""
    i, ok, frame = start_frame, True, first
    while ok and (end_frame is None or i < end_frame):
        if (i - start_frame) % stride == 0:
            yield i, (i - start_frame) / fps, frame
        i += 1
        ok, frame = cap.read()


def _live_frames(camera: LiveCamera, size: tuple[int, int]):
    """(index, seconds since the first frame, frame) for the newest frame of a
    camera, over and over, and (index, None, None) while it is lost. The seconds
    are the wall clock when the frame came in: skipped or late frames would
    desync every threshold in seconds from reality. A camera that comes back with
    another picture size is scaled to `size` (width, height)."""
    import cv2

    start, i, now = None, -1, size
    while True:
        newest = camera.read()
        if newest is None:
            yield i, None, None
            continue
        came_in, frame = newest
        if frame.shape[1::-1] != now:
            now = frame.shape[1::-1]
            say(f"the camera sends {now[0]}x{now[1]} pictures now. Is it still the right one?")
        if now != size:
            frame = cv2.resize(frame, size)
        start = came_in if start is None else start
        i += 1
        yield i, came_in - start, frame


def _seek(cap, source: str, start_frame: int):
    """Position `cap` so the next read() returns frame `start_frame`.

    A container seek is fast but can land on a nearby keyframe; when the
    reported position disagrees, reopen and decode forward, which is slow but
    exact (label times are measured from that exact frame).
    """
    import cv2

    if cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
        if int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) == start_frame:
            return cap
    cap.release()
    cap = cv2.VideoCapture(source)
    for _ in range(start_frame):
        if not cap.grab():
            break
    return cap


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

    # A closed terminal or a stopped service ends a run like an error does, with the camera alarm.
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores one
            signal.signal(number, lambda n, frame: sys.exit(128 + n))

    pipeline = FallDetectionPipeline(load_config(args.config))
    if args.events_out:  # a bad path should fail now and not after the video
        Path(args.events_out).parent.mkdir(parents=True, exist_ok=True)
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
