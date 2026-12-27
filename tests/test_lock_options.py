"""Optional rider-lock extras (all off by default): the center tie-break, the warm
first lock, the lock hand-off, the weak-detection rescue, and the arming credit
that rides on the age lock. Unit tests on RiderSelector, then one session-level
test each, then live-versus-replay agreement and config validation."""

import json

import pytest

from wakesurf_fall_detection import Detection, DetectionSession, RiderSelector, SessionSettings
from wakesurf_fall_detection.session import split_detections
from wakesurf_fall_detection.tracker import Track

FPS = 30.0
H = 480.0
W = 640.0
RIDER = (300.0, 100.0, 340.0, 220.0)  # 120 px tall, centered
PASSENGER = (20.0, 300.0, 120.0, 460.0)  # frame edge
SWIMMER = (300.0, 190.0, 330.0, 220.0)  # 30 px: head and shoulders


def track(tid, box, conf=0.9):
    return Track(track_id=tid, xyxy=box, cls="person", conf=conf, hits=1)


def det(box, conf=0.9):
    return Detection(xyxy=box, conf=conf, cls="person")


def shift(box, dx, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def feed(sel, frames, t0=0.0, riding=True):
    return [sel.select(trs, t0 + i / FPS, riding=riding) for i, trs in enumerate(frames)]


def settings(**lock):
    return SessionSettings.from_config({
        "tracker": {"kind": "simple"},
        "decision": {"logic": "dwell"},
        "rider_lock": {"policy": "age", **lock.pop("rider_lock", {})},
        **lock,
    })


def session_run(s, frames, warm=False, weak_frames=None):
    """frames: per-frame lists of strong Detections; weak_frames: matching weak lists."""
    sess = DetectionSession(s, fps=FPS, frame_height=H, warm=warm, frame_width=W)
    events, steps = [], []
    for i, dets in enumerate(frames):
        weak = weak_frames[i] if weak_frames is not None else None
        st = sess.step(i / FPS, dets, weak=weak)
        steps.append(st)
        events.extend(st.events)
    return events, steps


def kinds(events):
    return [e.kind for e in events]


# --- tie-break ------------------------------------------------------------------


@pytest.mark.parametrize("tie_break, expect", [("order", 7), ("center", 8)])
def test_tie_break_on_equally_old_tracks(tie_break, expect):
    sel = RiderSelector(policy="age", lock_after_s=0.5, tie_break=tie_break, frame_size=(W, H))
    frames = [[track(7, PASSENGER), track(8, RIDER)] for _ in range(20)]
    got = feed(sel, frames)
    assert next(g for g in got if g is not None).track_id == expect


def test_center_tie_break_never_overrides_a_clearly_older_track():
    sel = RiderSelector(policy="age", lock_after_s=0.5, tie_break="center", frame_size=(W, H))
    frames = [[track(7, PASSENGER)] for _ in range(6)] + [
        [track(7, PASSENGER), track(8, RIDER)] for _ in range(20)
    ]
    assert next(g for g in feed(sel, frames) if g is not None).track_id == 7


def test_center_tie_break_uses_the_roi_center():
    roi = (0.0, 200.0, 200.0, 480.0)  # the passenger corner is the tow zone here
    sel = RiderSelector(roi=roi, policy="age", lock_after_s=0.5, tie_break="center")
    near = (60.0, 300.0, 100.0, 420.0)
    frames = [[track(8, RIDER), track(7, PASSENGER), track(9, near)] for _ in range(20)]
    # RIDER is outside the ROI; of the two inside, track 9 is nearer the ROI center.
    assert next(g for g in feed(sel, frames) if g is not None).track_id == 9


def test_center_tie_break_session_picks_the_centered_person():
    # The passenger is detected with higher confidence, so the tracker lists it first.
    frames = [[det(PASSENGER, 0.95), det(RIDER, 0.6)] for _ in range(30)]
    for tie_break, box in (("order", PASSENGER), ("center", RIDER)):
        _, steps = session_run(settings(rider_lock={"tie_break": tie_break}), frames)
        assert steps[-1].primary.xyxy == box


# --- warm first lock --------------------------------------------------------------


def test_warm_lock_after_s_applies_to_the_first_warm_lock_only():
    sel = RiderSelector(policy="age", lock_after_s=0.5, warm=True, warm_lock_after_s=0.0)
    assert sel.select([track(1, RIDER)], 0.0, riding=False).track_id == 1
    sel.unlock()
    assert sel.select([track(2, PASSENGER)], 0.1, riding=False) is None  # 0.5 s again
    cold = RiderSelector(policy="age", lock_after_s=0.5, warm=False, warm_lock_after_s=0.0)
    assert cold.select([track(1, RIDER)], 0.0, riding=False) is None


def test_warm_session_catches_a_fall_inside_the_lock_delay():
    # Footage starts mid-ride, the rider falls 0.4 s in: the 0.5 s lock delay
    # never elects anyone unless the warm first lock is shorter.
    frames = [[det(RIDER)] if i < 12 else [] for i in range(60)]
    base, _ = session_run(settings(), frames, warm=True)
    assert "fall_suspected" not in kinds(base)
    events, _ = session_run(settings(rider_lock={"warm_lock_after_s": 0.0}), frames, warm=True)
    assert "fall_suspected" in kinds(events) and "rider_down" in kinds(events)


# --- hand-off ----------------------------------------------------------------------


def _locked(**kw):
    sel = RiderSelector(policy="age", lock_after_s=0.5, **kw)
    feed(sel, [[track(1, RIDER)] for _ in range(30)])  # 1 s: locked, height history
    assert sel.locked_id == 1
    return sel


JUMPED = shift(RIDER, -80.0, -30.0)  # 85 px = 0.71 rider heights: outside the re-acquire box


def tall(box, f, dy=0.0):
    """`box` scaled by f about its center, then moved dy px down."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2 + dy, (x2 - x1) * f, (y2 - y1) * f
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_handoff_moves_the_lock_to_a_new_rider_sized_track_on_the_same_frame():
    assert _locked().select([track(9, JUMPED)], 1.0, riding=True) is None
    sel = _locked(handoff=True)
    got = sel.select([track(9, JUMPED)], 1.0, riding=True)
    assert got is not None and got.track_id == 9 and sel.locked_id == 9


def test_handoff_is_off_when_the_caller_says_so():
    sel = _locked(handoff=True)
    assert sel.select([track(9, JUMPED)], 1.0, riding=True, handoff_ok=False) is None
    assert sel.locked_id == 1


@pytest.mark.parametrize(
    "candidate, why",
    [
        (shift(SWIMMER, -100.0), "swimmer height"),
        (shift(RIDER, -96.0), "0.8 rider heights: beyond the 0.75 default"),
        (shift(RIDER, -200.0), "beyond handoff_max_dist rider heights"),
        (tall(RIDER, 1.6, 80.0), "1.6 x rider height: beyond the 0.8 height match"),
    ],
)
def test_handoff_refuses_unlike_or_distant_tracks(candidate, why):
    sel = _locked(handoff=True)
    assert sel.select([track(9, candidate)], 1.0, riding=True) is None, why


def test_handoff_refuses_an_established_track():
    sel = RiderSelector(policy="age", lock_after_s=0.5, handoff=True)
    other = JUMPED  # within reach and of rider height, but seen for 2 s
    feed(sel, [[track(1, RIDER), track(5, other)] for _ in range(60)])  # both seen 2 s
    assert sel.locked_id == 1
    assert sel.select([track(5, other)], 2.0, riding=True) is None


def test_handoff_session_keeps_the_rider_through_an_id_switch():
    # The box jumps 85 px in one frame (fast pan); the simple tracker starts a new id.
    frames = [[det(RIDER)] for _ in range(60)] + [[det(JUMPED)] for _ in range(60)]
    base, _ = session_run(settings(), frames)
    assert "fall_suspected" in kinds(base)
    events, steps = session_run(settings(rider_lock={"handoff": True}), frames)
    assert "fall_suspected" not in kinds(events)
    assert all(st.primary is not None for st in steps[20:])


def _alarm_sig(events):
    return [(e.kind, round(e.t, 6)) for e in events
            if e.kind in ("fall_suspected", "rider_down", "suspicion_cleared")]


RIDE = [[det(RIDER)] for _ in range(60)]  # 2 s riding


@pytest.mark.parametrize(
    "after, why",
    [
        # The rider falls (box gone) and another rider-height person appears
        # 0.8 rider heights to the side 0.1 s later and stays.
        ([[] for _ in range(3)] + [[det(shift(RIDER, 96.0))] for _ in range(57)],
         "stranger 0.8 rider heights away"),
        # The same, but 0.5 rider heights away and 0.4 s after the vanish: the
        # suspicion is already open, so no hand-off may end it.
        ([[] for _ in range(12)] + [[det(shift(RIDER, 60.0))] for _ in range(48)],
         "stranger inside reach, during the suspicion"),
        # A fall toward the camera breaks the id: the box is 1.6x taller and
        # 0.67 rider heights lower, and stays (rider in the water near the boat).
        ([[det(tall(RIDER, 1.6, 80.0))] for _ in range(60)], "1.6x box after an id break"),
        # The same box for 0.4 s, then gone.
        ([[det(tall(RIDER, 1.6, 80.0))] for _ in range(12)] + [[] for _ in range(48)],
         "1.6x box held 0.4 s"),
    ],
)
def test_handoff_does_not_hide_or_delay_these_falls(after, why):
    frames = RIDE + after
    base, _ = session_run(settings(), frames)
    assert "rider_down" in kinds(base), why
    got, _ = session_run(settings(rider_lock={"handoff": True}), frames)
    assert _alarm_sig(got) == _alarm_sig(base), why


# --- rescue --------------------------------------------------------------------------


def test_rescue_accepts_a_near_rider_height_box_and_keeps_the_lock_state():
    sel = _locked()
    last = sel.last_box
    near = shift(RIDER, 10.0, 5.0)
    got = sel.rescue([det(near, 0.1)], [], 1.0)
    assert got is not None and got.track_id == 1 and got.xyxy == near
    assert sel.last_box == last  # re-acquisition stays anchored on the tracked box
    # The next rescue chains from the rescued box (54 px from it, 65 px from the
    # tracked one; the limit is 0.5 x 120 px).
    nxt = shift(near, 50.0, 20.0)
    assert sel.rescue([det(nxt, 0.1)], [], 1.04).xyxy == nxt


@pytest.mark.parametrize(
    "box, others, why",
    [
        (SWIMMER, [], "swimmer height"),
        (shift(RIDER, 100.0), [], "too far"),
        (shift(RIDER, 5.0), [track(4, shift(RIDER, 6.0))], "another tracked person's box"),
    ],
)
def test_rescue_refuses(box, others, why):
    assert _locked().rescue([det(box, 0.1)], others, 1.0) is None, why


def test_rescue_needs_a_lock_and_a_tracked_height():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    assert sel.rescue([det(RIDER, 0.1)], [], 0.0) is None


def test_rescue_session_bridges_weak_frames_but_not_a_fall():
    strong = [[det(RIDER)] for _ in range(60)]
    # 1 s of the same rider at confidence 0.15 (backlit), then the rider is back.
    weak_ride = strong + [[] for _ in range(30)] + [[det(RIDER)] for _ in range(30)]
    weak = [[] for _ in range(60)] + [[det(RIDER, 0.15)] for _ in range(30)] + [
        [] for _ in range(30)]
    base, _ = session_run(settings(), weak_ride, weak_frames=weak)
    assert "fall_suspected" in kinds(base)  # rescue off: the weak boxes are ignored
    on = settings(rider_lock={"rescue_conf": 0.1})
    events, steps = session_run(on, weak_ride, weak_frames=weak)
    assert "fall_suspected" not in kinds(events)
    assert steps[70].rescued and steps[70].primary.track_id == steps[50].locked_id
    # A fall: only a weak swimmer-sized box is left. The rescue must not hide it.
    fall = strong + [[] for _ in range(60)]
    swim = [[] for _ in range(60)] + [[det(SWIMMER, 0.15)] for _ in range(60)]
    sig = [(e.kind, round(e.t, 6)) for e in session_run(settings(), fall, weak_frames=swim)[0]]
    got = [(e.kind, round(e.t, 6)) for e in session_run(on, fall, weak_frames=swim)[0]]
    assert got == sig and "rider_down" in kinds(session_run(on, fall, weak_frames=swim)[0])


def test_split_detections_is_inclusive_at_the_threshold():
    boxes = [det(RIDER, 0.25), det(RIDER, 0.2499), det(RIDER, 0.9)]
    strong, weak = split_detections(boxes, 0.25)
    assert [d.conf for d in strong] == [0.25, 0.9] and [d.conf for d in weak] == [0.2499]


class ScriptedDetector:
    def __init__(self, frames):
        self.frames, self.calls = frames, 0

    def __call__(self, frame):
        out = self.frames[self.calls] if self.calls < len(self.frames) else []
        self.calls += 1
        return out


def test_rescue_live_pipeline_matches_session_replay(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    fps, size = 15, (96, 72)
    rider, swimmer = (40.0, 10.0, 52.0, 50.0), (40.0, 40.0, 50.0, 50.0)
    # The detector runs at the floor: one output list per frame, strong and weak mixed.
    script = (
        [[det(rider)] for _ in range(30)]
        + [[det(rider, 0.12), det(swimmer, 0.07)] for _ in range(15)]
        + [[det(rider)] for _ in range(15)]
        + [[det(swimmer, 0.12)] for _ in range(30)]
    )
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(len(script)):
        w.write(np.full((size[1], size[0], 3), 40 + i % 100, dtype=np.uint8))
    w.release()
    cfg = {"tracker": {"kind": "simple"}, "alerts": {"sound": False}, "clips": {"enabled": False},
           "decision": {"logic": "dwell"}, "detector": {"conf": 0.25},
           "rider_lock": {"policy": "age", "rescue_conf": 0.1}}
    pipe = FallDetectionPipeline(cfg, detector=ScriptedDetector(script))
    assert pipe.detect_floor == 0.1
    live = pipe.process_video(path, quiet=True)
    sess = FallDetectionPipeline(cfg).make_session(fps, *size)
    replayed = []
    for i, dets in enumerate(script):
        strong, weak = split_detections([d for d in dets if d.conf >= 0.1], 0.25)
        replayed.extend(sess.step(i / fps, strong, weak=weak).events)
    sig = lambda evs: [(e.kind, round(e.t, 6)) for e in evs]  # noqa: E731
    assert sig(live) == sig(replayed)
    assert "rider_down" in kinds(live) and kinds(live).count("fall_suspected") == 1


def test_detector_floor_is_detector_conf_without_rescue():
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    assert FallDetectionPipeline({"detector": {"conf": 0.3}}).detect_floor == 0.3
    pipe = FallDetectionPipeline({"detector": {"conf": 0.3}, "rider_lock": {"rescue_conf": 0.4}})
    assert pipe.detect_floor == 0.3  # a floor above the threshold changes nothing


def test_live_detector_is_built_at_the_rescue_floor(monkeypatch):
    from wakesurf_fall_detection import detector as detector_mod
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    built = []

    class FakeDetector:
        def __init__(self, **kw):
            built.append(kw)

    monkeypatch.setattr(detector_mod, "UltralyticsDetector", FakeDetector)
    for lock, want in (({}, 0.25), ({"rescue_conf": 0.1}, 0.1)):
        FallDetectionPipeline({"detector": {"conf": 0.25}, "rider_lock": lock}).detector  # noqa: B018
        assert built[-1]["conf"] == want


def test_evalkit_replay_reads_the_rescue_floor(tmp_path):
    from wakesurf_fall_detection.evalkit.cache import write_cache
    from wakesurf_fall_detection.evalkit.runner import run_eval

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "c.yaml").write_text(
        "decision: {logic: dwell}\nrider_lock: {policy: age}\ntracker: {kind: simple}\n"
        "detector: {conf: 0.25}\n")
    labels = tmp_path / "data" / "labels" / "eval"
    labels.mkdir(parents=True)
    seg = {"seg_id": "ride", "clip_id": "v", "source": "S", "path": "data/v.mp4", "f0": 0,
           "f1": 90, "fps": 10.0, "kind": "wakesurf", "slow_motion": False,
           "riding": [[0.0, 9.0]], "starts_riding": True, "falls": []}
    (labels / "synth.segments.json").write_text(json.dumps([seg]))
    rider = [80.0, 20.0, 100.0, 80.0]
    frames = [[rider + [0.9 if not 40 <= i < 50 else 0.12, "person"]] for i in range(90)]
    cache = tmp_path / "runs" / "cache"
    write_cache(cache / "t" / "v.json", "w.pt", 960, 0.05, frames)
    (cache / "_videos.json").write_text(
        json.dumps({"v": {"fps": 10.0, "width": 200, "height": 100, "frames": 90}}))

    def go(name, sets):
        run_eval(name, "t", tmp_path / "configs" / "c.yaml", sets, mode="warm", jobs=1,
                 root=tmp_path, log=lambda *_: None)
        out = tmp_path / "runs" / "eval" / name
        res = json.loads((out / "results.json").read_text())["results"][0]["events"]
        return [e["kind"] for e in res], json.loads((out / "traces" / "ride.json").read_text())

    off, _ = go("off", {})
    assert "fall_suspected" in off
    on, trace = go("on", {"rider_lock.rescue_conf": 0.1})
    assert "fall_suspected" not in on
    assert trace[45]["n_dets"] == 0 and trace[45]["primary"] == rider  # weak, rescued


# --- arming credit ---------------------------------------------------------------------


def test_arm_credit_counts_the_lock_delay_toward_arming():
    # Rider in view from t = 0 for 1.0 s, then gone. Without the credit the age
    # lock (0.5 s) plus arm_s (0.8 s) is longer than the ride.
    frames = [[det(RIDER)] if i < 30 else [] for i in range(90)]
    base, _ = session_run(settings(), frames)
    assert "riding_started" not in kinds(base)
    events, _ = session_run(settings(dwell={"arm_credit_lock_age": True}), frames)
    armed = next(e for e in events if e.kind == "riding_started")
    assert abs(armed.t - 0.8) <= 1 / FPS + 1e-9
    assert "rider_down" in kinds(events)


# --- config ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lock",
    [{"rescue_conf": 0.01}, {"tie_break": "left"}, {"match_height_ratio": 1.5},
     {"handoff_dist": 1.0}, {"handoff": "false"}],
)
def test_bad_lock_options_fail_loudly(lock):
    with pytest.raises(ValueError):
        SessionSettings.from_config({"rider_lock": lock})


def test_overrides_for_the_new_keys_are_checked():
    from wakesurf_fall_detection.evalkit.replay import check_override

    assert check_override("rider_lock.tie_break", "center", {}) == "center"
    assert check_override("rider_lock.warm_lock_after_s", None, {}) is None
    assert check_override("rider_lock.rescue_conf", 0, {}) == 0.0
    assert check_override("rider_lock.handoff", True, {}) is True
    with pytest.raises(ValueError):
        check_override("rider_lock.tie_break", "left", {})
    with pytest.raises(ValueError):
        check_override("rider_lock.handoff", "yes please", {})


def test_defaults_reproduce_the_original_selector():
    s = SessionSettings.from_config({"rider_lock": {"policy": "age"}})
    sess = DetectionSession(s, fps=FPS, frame_height=H)
    sel = sess.selector
    assert (sel.tie_break, sel.warm_lock_after_s, sel.handoff, s.rescue_conf) == (
        "order", None, False, 0.0)
