"""Live cameras: the newest frame, a camera that drops out or freezes, and the pipeline on top of it.

The fake camera sends frames in real time. A frame is a small gray picture whose
top left value says what it shows: RIDING or DOWN. The right half changes from
frame to frame, as water does.
"""

import re
import threading
import time

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from wakesurf_fall_detection import Detection  # noqa: E402
from wakesurf_fall_detection import pipeline as pl  # noqa: E402
from wakesurf_fall_detection import capture  # noqa: E402
from wakesurf_fall_detection.capture import LiveCamera, Watchdog  # noqa: E402

RIDING, DOWN = 200, 50


class FakeCamera:
    """`fps` frames a second for `seconds`, then every grab fails."""

    def __init__(self, seconds=1e9, fps=30.0, value=lambda s: RIDING, opens=True, length=0,
                 frozen=(1e9, 1e9), size=(180, 320)):
        self.t0, self.fps, self.seconds, self.value = time.monotonic(), fps, seconds, value
        self.opens, self.length, self.n, self.released = opens, length, 0, False
        self.frozen, self.size = frozen, size  # between these seconds it sends the same picture

    def isOpened(self):
        return self.opens

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_WIDTH: 320, cv2.CAP_PROP_FRAME_HEIGHT: 180,
                cv2.CAP_PROP_FRAME_COUNT: self.length}.get(prop, 0)

    def grab(self):
        if self.n / self.fps >= self.seconds:
            return False
        time.sleep(max(0.0, self.t0 + self.n / self.fps - time.monotonic()))  # frames queue up if nobody reads
        self.n += 1
        return True

    def retrieve(self):
        s = (self.n - 1) / self.fps
        s = self.frozen[0] if self.frozen[0] <= s < self.frozen[1] else s
        frame = np.full((*self.size, 3), self.value(s), np.uint8)
        frame[:, self.size[1] // 2:] = round(s * self.fps) * 37 % 251
        return True, frame

    def read(self):
        return (False, None) if not self.grab() else self.retrieve()

    def release(self):
        self.released = True


def test_a_slow_reader_always_gets_the_newest_frame():
    fake = FakeCamera(fps=100.0, value=lambda s: round(s * 100) % 250)
    cam, lag = LiveCamera(fake, reopen=None), []
    for _ in range(12):
        came_in, frame = cam.read()
        lag.append(time.monotonic() - came_in)
        time.sleep(0.05)  # five frames come in
    cam.close()
    assert max(lag) < 0.04
    assert cam.sent >= 50 and fake.released


def test_stride_decodes_every_nth_frame():
    fake = FakeCamera(seconds=0.4, fps=100.0)
    cam = LiveCamera(fake, reopen=lambda: FakeCamera(opens=False), stride=4, lost_s=0.1)
    while cam.read() is not None:
        pass
    cam.close()
    assert cam.sent == 10


def test_a_camera_that_drops_out_is_opened_again_for_as_long_as_it_takes():
    tries = [FakeCamera(opens=False), FakeCamera(opens=False), FakeCamera(seconds=0.1)]
    cam = LiveCamera(FakeCamera(seconds=0.1), reopen=lambda: tries.pop(0) if tries else FakeCamera(),
                     lost_s=0.06, retry_s=0.05)
    seen = []
    while not (seen.count(None) >= 2 and seen[-3:].count(None) == 0):
        seen.append(None if (got := cam.read()) is None else got[0])
        assert len(seen) < 200
    cam.close()
    assert not tries  # two failed attempts, a short comeback, and back for good


def test_a_camera_that_repeats_its_last_picture_counts_as_lost():
    noise = np.random.default_rng(0)

    class Frozen(FakeCamera):
        def retrieve(self):  # compression changes a few pixels a little
            ok, frame = super().retrieve()
            return ok, np.clip(frame + noise.integers(-1, 2, frame.shape), 0, 255).astype(np.uint8)

    cam, seen = LiveCamera(Frozen(frozen=(0.2, 1e9)), reopen=None, lost_s=0.1), []
    while not seen or seen[-1] is not None:
        seen.append(cam.read())
    assert 4 <= len(seen) <= 9 and cam.read() is None
    cam.close()


def test_a_frozen_camera_is_opened_again(monkeypatch):
    monkeypatch.setattr(capture, "FROZEN_S", 0.3)
    tries = [ValueError("driver"), FakeCamera()]

    def reopen():
        if isinstance(tries[0], Exception):
            raise tries.pop(0)
        return tries.pop(0)

    cam = LiveCamera(FakeCamera(frozen=(0.1, 1e9)), reopen=reopen, lost_s=0.1, retry_s=0.05)
    seen = [cam.read() is not None for _ in range(20)]
    cam.close()
    assert not tries and False in seen and seen[-5:] == [True] * 5


def test_a_frame_that_cannot_be_decoded_does_not_end_the_reading():
    class Broken(FakeCamera):
        def retrieve(self):
            if self.n == 3:
                raise cv2.error("bad frame")
            return super().retrieve()

    cam = LiveCamera(Broken(), reopen=FakeCamera, lost_s=0.5, retry_s=0.05)
    assert all(cam.read() is not None for _ in range(10))
    cam.close()


def test_a_silent_camera_counts_as_lost():
    forever = threading.Event()

    class Silent(FakeCamera):
        def grab(self):
            return super().grab() if self.n < 3 else forever.wait() and False

    cam = LiveCamera(Silent(), reopen=None, lost_s=0.1)
    while cam.read() is not None:
        pass
    t = time.monotonic()
    assert cam.read() is None and time.monotonic() - t < 0.3
    cam.close()  # does not hang
    forever.set()


# ------------------------------------------------------------------ the pipeline on a live camera


class Detector:
    """One person in every frame, up or in the water, after `delay` seconds of work.
    Fails while `fails()` is true."""

    def __init__(self, delay=0.0, fails=lambda: False):
        self.delay, self.fails = delay, fails

    def __call__(self, frame):
        time.sleep(self.delay)
        if self.fails():
            raise RuntimeError("out of memory")
        up = frame[0, 0, 0] == RIDING
        return [Detection((140, 30, 180, 120) if up else (150, 80, 170, 100), 0.9, "person", 0.98 if up else 0.02)]


class Recorder:
    def __init__(self):
        self.fired = []

    def fire(self, meta):
        self.fired.append(time.monotonic())


class Awake:
    started = ended = 0

    def __init__(self):
        Awake.started += 1

    def terminate(self):
        Awake.ended += 1


def run_live(monkeypatch, cameras, seconds, delay=0.0, source="rtsp://boat/cam", lost_s=0.5, repeat_s=10.0,
             detector=None, clips=None, quiet=True, load=None, **kw):
    """process_video on a list of cameras (one per attempt to open it) for so many seconds.
    load(pipeline) stands for loading the networks."""
    alarm, lost, start = Recorder(), Recorder(), time.monotonic()
    monkeypatch.setattr(pl, "_open", lambda s: c() if callable(c := cameras.pop(0) if cameras else None) else FakeCamera(opens=False))
    monkeypatch.setattr(pl, "make_alert_sink", lambda cfg: alarm)
    monkeypatch.setattr(pl, "make_camera_lost_sink", lambda cfg: lost)
    monkeypatch.setattr(pl, "LiveCamera", lambda *a: LiveCamera(*a, lost_s=lost_s, retry_s=0.05))
    monkeypatch.setattr(pl, "Watchdog", lambda alarm: Watchdog(alarm, lost_s=lost_s, repeat_s=repeat_s))
    monkeypatch.setattr(pl, "stay_awake", Awake)

    def stop(step, frame):
        if time.monotonic() - start > seconds:
            raise KeyboardInterrupt

    cfg = {"decision": {"logic": "evidence"}, "clips": clips or {"enabled": False}}
    pipe = pl.FallDetectionPipeline(cfg, detector=detector or Detector(delay), rider_check=lambda frame, dets: dets)
    if load is not None:
        pipe._detector, pipe._warm_up = None, lambda *a: load(pipe)
    ev = pipe.process_video(source, quiet=quiet, **{"on_step": stop, **kw})
    return ev, [t - start for t in alarm.fired], [t - start for t in lost.fired]


def test_a_slow_computer_does_not_fall_behind_the_camera(monkeypatch):
    # 30 fps in, 12 fps processed. Read in order, the fall at 2 s would come up after 5 s and alarm after 7.
    cam = lambda: FakeCamera(value=lambda s: RIDING if s < 2.0 else DOWN)  # noqa: E731
    ev, alarm, lost = run_live(monkeypatch, [cam], 3.5, delay=0.08)
    assert len(alarm) == 1 and 2.6 < alarm[0] < 3.2 and not lost
    assert next(e.t for e in ev if e.kind == "rider_down") == pytest.approx(alarm[0], abs=0.25)


def test_a_dropout_alarms_and_the_run_goes_on(monkeypatch):
    # Up when the picture goes at 1.5 s, gone when it is back.
    first, later = lambda: FakeCamera(seconds=1.5), lambda: FakeCamera(value=lambda s: DOWN)
    dead = lambda: FakeCamera(opens=False)  # noqa: E731
    ev, alarm, lost = run_live(monkeypatch, [first, *[dead] * 12, later], 4.0)
    assert len(lost) == 1 and lost[0] == pytest.approx(2.0, abs=0.25)
    assert [e.kind for e in ev][:2] == ["run_started", "riding_started"]
    assert len(alarm) == 1 and alarm[0] - lost[0] < 1.6


def test_a_frozen_picture_alarms_although_it_shows_a_rider(monkeypatch):
    # Down at 2 s, but from 1.5 to 3 s the camera repeats a picture of the rider standing.
    cam = lambda: FakeCamera(frozen=(1.5, 3.0), value=lambda s: RIDING if s < 2.0 else DOWN)  # noqa: E731
    _, alarm, lost = run_live(monkeypatch, [cam], 4.2)
    assert len(lost) == 1 and lost[0] == pytest.approx(2.0, abs=0.25)
    assert len(alarm) == 1 and 3.0 < alarm[0] < 3.8


def test_a_camera_that_comes_back_with_another_picture_size_keeps_the_ride(monkeypatch):
    for size in ((360, 640), (90, 160)):
        later = lambda: FakeCamera(value=lambda s: RIDING if s < 1.0 else DOWN, size=size)  # noqa: B023, E731
        ev, alarm, lost = run_live(monkeypatch, [lambda: FakeCamera(seconds=1.2), later], 3.6)
        kinds = [e.kind for e in ev if e.kind in ("riding_started", "rider_down")]
        assert kinds == ["riding_started", "rider_down"] and len(alarm) == 1 and not lost


def test_a_detector_that_fails_alarms_and_the_run_goes_on(monkeypatch):
    start = time.monotonic()
    broken = Detector(fails=lambda: 1.0 < time.monotonic() - start < 1.05 or 1.5 < time.monotonic() - start < 2.2)
    cam = lambda: FakeCamera(value=lambda s: RIDING if s < 2.8 else DOWN)  # noqa: E731
    _, alarm, lost = run_live(monkeypatch, [cam], 4.0, detector=broken, lost_s=0.4)
    assert len(lost) == 1 and lost[0] == pytest.approx(1.9, abs=0.15)  # and not for one bad frame at 1.0 s
    assert len(alarm) == 1 and alarm[0] == pytest.approx(3.5, abs=0.2)


def test_a_computer_that_hangs_alarms_while_it_hangs(monkeypatch):
    class Hangs(Detector):
        hung = False

        def __call__(self, frame):
            if time.monotonic() - start > 1.0 and not self.hung:
                self.hung = True
                time.sleep(1.5)
            return super().__call__(frame)

    start = time.monotonic()
    cam = lambda: FakeCamera(value=lambda s: RIDING if s < 1.4 else DOWN)  # noqa: E731
    _, alarm, lost = run_live(monkeypatch, [cam], 3.5, detector=Hangs())
    assert len(lost) == 1 and lost[0] == pytest.approx(1.5, abs=0.2)
    assert len(alarm) == 1 and 2.5 < alarm[0] < 3.4


@pytest.mark.parametrize("error", [RuntimeError("no window"), SystemExit(143)])
def test_a_run_that_ends_with_an_error_says_so_to_the_driver(monkeypatch, error):
    def crash(step, frame):
        raise error

    ended, lost = Awake.ended, Recorder()
    monkeypatch.setattr(Recorder, "fire", lambda self, meta: lost.fired.append(meta))
    with pytest.raises(type(error)):
        run_live(monkeypatch, [lambda: FakeCamera()], 2.0, on_step=crash)
    assert len(lost.fired) == 1 and Awake.ended == ended + 1


def test_a_closed_terminal_or_a_stopped_service_ends_a_run_like_an_error(monkeypatch):
    handlers = {}

    class Pipe:
        def __init__(self, config):
            pass

        def process_video(self, *args, **kw):
            handlers[pl.signal.SIGTERM](15, None)

    monkeypatch.setattr(pl, "FallDetectionPipeline", Pipe)
    monkeypatch.setattr(pl.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr("sys.argv", ["pipeline", "0"])
    monkeypatch.setattr(pl.signal, "getsignal", lambda n: pl.signal.SIG_IGN if n == pl.signal.SIGHUP else None)
    with pytest.raises(SystemExit) as stop:
        pl.main()
    assert stop.value.code == 143 and set(handlers) == {pl.signal.SIGTERM}  # nohup stays in force


def test_nothing_around_the_alarm_can_stop_it(monkeypatch, tmp_path):
    # The clip folder cannot be made and nobody reads the output any more: two falls, two alarms.
    class Gone:
        def write(self, text):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    (tmp_path / "file").write_text("")
    clips = {"enabled": True, "dir": str(tmp_path / "file" / "alerts"), "pre_s": 0.5, "post_s": 0.3}
    cam = lambda: FakeCamera(value=lambda s: RIDING if s < 1.2 or 2.6 < s < 3.8 else DOWN)  # noqa: E731
    monkeypatch.setattr("sys.stdout", Gone())
    _, alarm, _ = run_live(monkeypatch, [cam], 5.0, clips=clips, quiet=False)
    assert len(alarm) == 2


@pytest.mark.parametrize("source, live", [
    ("0", True), ("rtsp://cam/1", True), ("RTSP://cam/1", True), ("rtsps://cam/1", True), ("udp://@:5600", True),
    ("srt://cam:9000", True), ("http://cam/video.mjpg", True), ("/dev/video0", True),
    ("/dev/v4l/by-id/usb-cam", True),
    ("run.mp4", False), ("/data/run.mp4", False), ("file:///data/run.mp4", False), ("C:\\runs\\run.mp4", False),
])
def test_what_counts_as_a_camera(source, live):
    assert pl._is_live_source(source) == live


def test_an_ordinary_file_under_dev_is_not_a_camera(monkeypatch):
    monkeypatch.setattr(pl.Path, "is_file", lambda self: str(self) == "/dev/shm/run.mp4")
    assert not pl._is_live_source("/dev/shm/run.mp4") and pl._is_live_source("/dev/video0")


def test_a_rider_who_is_always_cut_off_gets_one_hint(monkeypatch, capsys):
    class CutOff(Detector):
        def __call__(self, frame):
            return [Detection((140, 60, 180, 180), 0.9, "person", 0.98)]  # the picture is 180 high

    monkeypatch.setattr(pl, "CUT_OFF_S", 0.6)
    run_live(monkeypatch, [lambda: FakeCamera()], 2.0, detector=CutOff(), quiet=False)
    assert capsys.readouterr().out.count("aim the camera lower") == 1
    _, _, _ = run_live(monkeypatch, [lambda: FakeCamera()], 2.0, quiet=False)  # in full view
    assert "aim the camera lower" not in capsys.readouterr().out


def test_the_hint_names_the_edge_that_cuts_the_rider_off():
    assert "bottom of the picture" in pl.cut_off_hint(by_roi=False)
    assert "detector.roi" in (hint := pl.cut_off_hint(by_roi=True)) and "camera" not in hint


@pytest.mark.parametrize("slow_s, camera_fps, slower, few", [
    (0.0, 30, False, False), (0.1, 30, True, False), (0.3, 30, True, True), (0.0, 4, False, True)])
def test_too_few_frames_are_mentioned_at_the_start(slow_s, camera_fps, slower, few, capsys):
    pipe = pl.FallDetectionPipeline({"decision": {"logic": "dwell"}})
    pipe._detect = lambda frame, roi: time.sleep(slow_s)
    pipe._warm_up(None, None, camera_fps, live=True, quiet=False)
    out = capsys.readouterr().out
    assert ("ms per frame" in out) == slower and ("fewer than 5 frames a second" in out) == few
    pipe._warm_up(None, None, camera_fps, live=False, quiet=False)  # a file is watched frame by frame
    assert capsys.readouterr().out == ""


def test_an_alarm_that_fails_does_not_end_the_watchdog():
    calls = []

    def broken(blind):
        calls.append(blind)
        raise RuntimeError("no sound")

    dog = Watchdog(broken, lost_s=0.1, repeat_s=0.1)
    time.sleep(0.6)
    dog.close()
    assert len(calls) >= 2


def test_a_source_without_a_picture_fails_at_the_start(monkeypatch):
    with pytest.raises(ValueError, match="no picture from rtsp://boat/cam"):
        run_live(monkeypatch, [lambda: FakeCamera(seconds=0.0)], 1.0)


def test_a_camera_is_read_while_the_networks_load(monkeypatch):
    # A server that waits for its reader would fall behind, and the first alarms with it.
    camera, sent = FakeCamera(), []

    def load(pipe):
        time.sleep(0.5)
        sent.append(camera.n)
        pipe._detector = Detector()

    run_live(monkeypatch, [lambda: camera], 0.8, load=load)
    assert sent[0] > 10  # of 15


def test_frames_that_came_in_while_the_networks_loaded_do_not_count_as_missed(monkeypatch, capsys):
    def load(pipe):
        time.sleep(0.5)  # 15 frames
        pipe._detector = Detector()

    run_live(monkeypatch, [FakeCamera], 1.5, load=load, quiet=False)
    watched, sent = map(int, re.search(r"watched (\d+) of (\d+) camera frames", capsys.readouterr().out).groups())
    assert watched > 20 and sent - watched <= 5  # of 30


def test_networks_that_cannot_be_loaded_let_go_of_the_camera(monkeypatch):
    camera = FakeCamera()

    def load(pipe):
        raise FileNotFoundError("no weights")

    with pytest.raises(FileNotFoundError, match="no weights"):
        run_live(monkeypatch, [lambda: camera], 0.8, load=load)
    assert camera.released


def test_a_quiet_network_camera_is_given_up_after_a_few_seconds(monkeypatch):
    import socket

    monkeypatch.setattr(pl, "OPEN_WAIT_S", 0.5)
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes the call and says nothing
        t = time.monotonic()
        cap = pl._open(f"rtsp://127.0.0.1:{silent.getsockname()[1]}/cam")
        assert not cap.isOpened() and time.monotonic() - t < 5.0


def test_the_computer_is_kept_awake_for_a_camera_only(monkeypatch):
    started, ended = Awake.started, Awake.ended
    run_live(monkeypatch, [lambda: FakeCamera()], 0.2)
    assert (Awake.started, Awake.ended) == (started + 1, ended + 1)
    run_live(monkeypatch, [lambda: FakeCamera(seconds=0.2, length=6)], 9.0, source="http://host/clip.mp4")
    assert Awake.started == started + 1


def test_a_lost_camera_is_reported_again_and_again(monkeypatch):
    back = lambda: FakeCamera()  # noqa: E731
    dead = [lambda: FakeCamera(opens=False)] * 25
    _, _, lost = run_live(monkeypatch, [lambda: FakeCamera(seconds=0.2), *dead, back], 2.0, lost_s=0.15, repeat_s=0.3)
    assert len(lost) >= 3


def test_a_recording_on_a_web_server_is_read_like_a_file(monkeypatch):
    # It has a length. It ends, its times are frame times, and no frame is skipped.
    cam = lambda: FakeCamera(seconds=3.0, fps=200.0, length=600, value=lambda s: RIDING if s < 1.5 else DOWN)  # noqa: E731
    ev, alarm, lost = run_live(monkeypatch, [cam], 30.0, source="http://host/clip.mp4")
    down = [e.t for e in ev if e.kind == "rider_down"]
    assert down == [pytest.approx(1.5 + 0.7, abs=0.02)] and not lost


def test_a_saved_video_keeps_the_time_of_a_live_run(monkeypatch, tmp_path):
    out = tmp_path / "new folder" / "live.mp4"
    run_live(monkeypatch, [lambda: FakeCamera()], 2.0, delay=0.1, save_path=out)
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) == pytest.approx(2.0, abs=0.25)


def test_a_video_that_cannot_be_written_fails_at_the_start(tmp_path):
    src = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 15, (64, 48))
    for _ in range(5):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    pipe = pl.FallDetectionPipeline({"decision": {"logic": "evidence"}, "clips": {"enabled": False}},
                                    detector=Detector(), rider_check=lambda frame, dets: dets)
    with pytest.raises(ValueError, match="cannot write a video"):
        pipe.process_video(src, save_path=tmp_path / "no_extension", quiet=True)


def test_ctrl_c_still_stops_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "_open", lambda s: FakeCamera(seconds=1.0, fps=200.0))

    def stop(step, frame):
        raise KeyboardInterrupt

    pipe = pl.FallDetectionPipeline({"decision": {"logic": "evidence"}, "clips": {"enabled": False}},
                                    detector=Detector(), rider_check=lambda frame, dets: dets)
    with pytest.raises(KeyboardInterrupt):
        pipe.process_video("clip.mp4", quiet=True, on_step=stop)


def test_writing_a_clip_does_not_hold_up_the_loop(monkeypatch, tmp_path):
    from wakesurf_fall_detection import clips

    go, wrote = threading.Event(), []
    monkeypatch.setattr(clips, "_write_mp4", lambda path, jpegs, fps: (go.wait(5), wrote.append((path, len(jpegs), fps))))
    buf = clips.ClipBuffer(tmp_path, "cam", fps=None, pre_s=1.0, post_s=0.5)
    frame, saved = np.zeros((48, 64, 3), np.uint8), None
    for i in range(20):  # ten frames a second: a live camera's clip plays at that rate
        saved = saved or buf.add(i / 10, frame)
        if i == 10:
            buf.trigger(1.0)
    assert saved is not None and not wrote  # the loop went on while the writer was still busy
    go.set()
    buf.close()
    assert wrote == [(saved, 16, pytest.approx(10.0))]
