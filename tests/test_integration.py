"""End-to-end pipeline integration tests: real video I/O, real tracker,
real state machine — only the ML detector is replaced by a scripted fake.

Requires cv2 (installed with the full deps); skipped otherwise.
"""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from wakesurf_fall_detection.features import Detection  # noqa: E402
from wakesurf_fall_detection.pipeline import FallDetectionPipeline  # noqa: E402
from wakesurf_fall_detection.evaluate import evaluate_directory  # noqa: E402

FPS = 15
W, H = 96, 72

SWIMMER_BOX = (30.0, 40.0, 50.0, 50.0)  # squat: aspect 0.5 -> person_in_water via shim
RIDER_BOX = (40.0, 20.0, 55.0, 60.0)  # tall: aspect 2.7 -> rider_up via shim


def write_synthetic_video(path, n_frames, fps=FPS, size=(W, H)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * 3 % 200 + 30), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class FakeDetector:
    """Scripted detections: phases of (n_frames, box_or_None)."""

    def __init__(self, phases):
        self.frames = []
        for n, box in phases:
            self.frames.extend([box] * n)
        self.calls = 0

    def __call__(self, frame):
        box = self.frames[self.calls] if self.calls < len(self.frames) else None
        self.calls += 1
        if box is None:
            return []
        return [Detection(xyxy=box, conf=0.9, cls="person")]


def fall_scenario():
    """2 s swimmer -> 4 s riding -> 2 s vanished (splash) -> 3 s swimmer."""
    return [
        (2 * FPS, SWIMMER_BOX),
        (4 * FPS, RIDER_BOX),
        (2 * FPS, None),
        (3 * FPS, SWIMMER_BOX),
    ]


def make_config(tmp_path, clips=False):
    cfg = {"tracker": {"kind": "simple"}, "alerts": {"sound": False}}
    if clips:
        cfg["clips"] = {"enabled": True, "dir": str(tmp_path / "alerts"), "pre_s": 3.0, "post_s": 1.0}
    else:
        cfg["clips"] = {"enabled": False}
    return cfg


def total_frames(phases):
    return sum(n for n, _ in phases)


def test_fall_scenario_emits_expected_event_sequence(tmp_path):
    video = write_synthetic_video(tmp_path / "fall.mp4", total_frames(fall_scenario()))
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(fall_scenario()))
    events = pipeline.process_video(video, quiet=True)

    kinds = [e.kind for e in events]
    for expected in ["run_started", "riding_started", "fall_suspected", "rider_down"]:
        assert expected in kinds, f"missing {expected} in {kinds}"

    alert = next(e for e in events if e.kind == "rider_down")
    # vanish begins at t=6.0; suspicion ~6.5 (track_lost_s) + 1.5 confirm -> ~8.0
    assert 7.5 <= alert.t <= 8.8, f"alert at {alert.t:.2f}s"
    assert alert.meta["reason"] == "track_lost"
    assert alert.meta["corroboration"]["swimmer"] is True


def test_no_fall_scenario_stays_quiet(tmp_path):
    phases = [(2 * FPS, SWIMMER_BOX), (5 * FPS, RIDER_BOX)]
    video = write_synthetic_video(tmp_path / "clean.mp4", total_frames(phases))
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(phases))
    events = pipeline.process_video(video, quiet=True)
    assert "rider_down" not in [e.kind for e in events]
    assert "riding_started" in [e.kind for e in events]


def test_annotated_video_is_written(tmp_path):
    video = write_synthetic_video(tmp_path / "fall.mp4", total_frames(fall_scenario()))
    out = tmp_path / "annotated.mp4"
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(fall_scenario()))
    pipeline.process_video(video, save_path=out, quiet=True)

    assert out.exists() and out.stat().st_size > 1000
    cap = cv2.VideoCapture(str(out))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == total_frames(fall_scenario())


def test_alert_clip_saved_with_pre_and_post_roll(tmp_path):
    video = write_synthetic_video(tmp_path / "fall.mp4", total_frames(fall_scenario()))
    pipeline = FallDetectionPipeline(
        make_config(tmp_path, clips=True), detector=FakeDetector(fall_scenario())
    )
    pipeline.process_video(video, quiet=True)

    clips = list((tmp_path / "alerts").glob("*.mp4"))
    assert len(clips) == 1, f"expected 1 alert clip, found {clips}"
    cap = cv2.VideoCapture(str(clips[0]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # pre_s=3 + post_s=1 at 15 fps = ~60 frames (± a couple for boundary frames)
    assert abs(n - 4 * FPS) <= 3, f"clip has {n} frames"


def test_frame_stride_halves_processing_and_still_alerts(tmp_path):
    video = write_synthetic_video(tmp_path / "fall.mp4", total_frames(fall_scenario()))
    # Detector sees every 2nd frame: script phases at half length.
    half = [(n // 2, box) for n, box in fall_scenario()]
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(half))
    events = pipeline.process_video(video, frame_stride=2, quiet=True)
    assert "rider_down" in [e.kind for e in events]


def test_clip_buffer_overlapping_alerts_extend_one_clip(tmp_path):
    from wakesurf_fall_detection.clips import ClipBuffer

    buf = ClipBuffer(tmp_path, "test", fps=FPS, pre_s=1.0, post_s=1.0)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    t = 0.0
    for i in range(2 * FPS):  # 2 s of pre-alert footage
        buf.add(t, frame)
        t += 1 / FPS
    buf.trigger(t)
    for i in range(FPS // 2):  # second alert fires mid-post-roll
        buf.add(t, frame)
        t += 1 / FPS
    buf.trigger(t)
    saved = None
    while saved is None:
        saved = buf.add(t, frame)
        t += 1 / FPS
    assert len(buf.saved) == 1  # extended, not split into two clips


def test_clip_buffer_close_flushes_partial_postroll(tmp_path):
    from wakesurf_fall_detection.clips import ClipBuffer

    buf = ClipBuffer(tmp_path, "test", fps=FPS, pre_s=1.0, post_s=5.0)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    t = 0.0
    for i in range(FPS):
        buf.add(t, frame)
        t += 1 / FPS
    buf.trigger(t)
    buf.add(t, frame)  # video ends long before post-roll completes
    path = buf.close()
    assert path is not None and path.exists() and path.stat().st_size > 0


CROP_SWIMMER_BOX = (6.0, 40.0, 26.0, 50.0)  # SWIMMER_BOX shifted into the crop
CROP_RIDER_BOX = (16.0, 20.0, 31.0, 60.0)  # RIDER_BOX shifted into the crop


class ShapeRecordingDetector(FakeDetector):
    def __init__(self, phases):
        super().__init__(phases)
        self.shapes = []

    def __call__(self, frame):
        self.shapes.append(frame.shape)
        return super().__call__(frame)


def test_roi_crops_inference_and_still_detects(tmp_path):
    """With a tow-zone ROI the detector sees only the crop (the efficiency
    lever) and detections are shifted back to full-frame coordinates."""
    phases = [(2 * FPS, CROP_SWIMMER_BOX), (3 * FPS, CROP_RIDER_BOX)]
    video = write_synthetic_video(tmp_path / "roi.mp4", total_frames(phases))
    cfg = make_config(tmp_path)
    cfg["detector"] = {"roi": [0.25, 0.0, 1.0, 1.0]}  # crop off the left 25%
    detector = ShapeRecordingDetector(phases)
    pipeline = FallDetectionPipeline(cfg, detector=detector)
    events = pipeline.process_video(video, quiet=True)

    assert all(s == (H, W - W // 4, 3) for s in detector.shapes)
    assert "riding_started" in [e.kind for e in events]


def test_out_of_range_roi_raises(tmp_path):
    video = write_synthetic_video(tmp_path / "v.mp4", 5)
    cfg = make_config(tmp_path)
    cfg["detector"] = {"roi": [0.5, 0.5, 1.5, 1.0]}
    pipeline = FallDetectionPipeline(cfg, detector=FakeDetector([(5, None)]))
    with pytest.raises(ValueError, match="normalized"):
        pipeline.process_video(video, quiet=True)


def test_idle_video_saves_no_clips_and_never_buffers(tmp_path):
    """Empty water: the clip ring must not JPEG-encode anything in IDLE."""
    phases = [(3 * FPS, None)]
    video = write_synthetic_video(tmp_path / "idle.mp4", total_frames(phases))
    pipeline = FallDetectionPipeline(
        make_config(tmp_path, clips=True), detector=FakeDetector(phases)
    )
    events = pipeline.process_video(video, quiet=True)
    assert events == []
    assert not list((tmp_path / "alerts").glob("*.mp4"))


def test_invalid_stride_raises_before_processing(tmp_path):
    video = write_synthetic_video(tmp_path / "fall.mp4", total_frames(fall_scenario()))
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(fall_scenario()))
    for bad in (0, -2):
        with pytest.raises(ValueError, match="frame_stride"):
            pipeline.process_video(video, frame_stride=bad, quiet=True)


def test_evaluate_directory_end_to_end(tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    write_synthetic_video(videos_dir / "vid1.mp4", total_frames(fall_scenario()))
    timelines = tmp_path / "timelines.csv"
    timelines.write_text(
        "video_id,t_seconds,label\n"
        "vid1,0.5,start\n"
        "vid1,2.8,riding\n"
        "vid1,6.0,fall\n"
        "vid1,8.0,swimming\n"
        "missingvid,1.0,riding\n"
        "missingvid,9.0,end\n"
    )
    pipeline = FallDetectionPipeline(make_config(tmp_path), detector=FakeDetector(fall_scenario()))
    report = evaluate_directory(pipeline, videos_dir, timelines)

    m = report["per_video"]["vid1"]
    assert m.n_falls == 1 and m.n_detected == 1
    assert m.n_false_alarms == 0
    assert report["overall"].recall == 1.0
    assert report["missing"] == ["missingvid"]
