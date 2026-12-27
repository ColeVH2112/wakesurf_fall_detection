"""The lock rules (off in the code defaults and stages 1 to 3, on in
configs/stages/dwell_v4.yaml): the challenger
and the static-skip election in the rider selector, the relock after an alert in
the session, and the machine's re-arm.

Unit tests first, then adversarial sessions through DetectionSession with a
scripted tracker (each frame lists exactly the tracks the tracker reports), then
config files and overrides, then live-versus-replay agreement."""

import copy
from pathlib import Path

import pytest
import yaml

from wakesurf_fall_detection import Detection, DetectionSession, RiderSelector, SessionSettings
from wakesurf_fall_detection.dwell_machine import AbsenceDwellMachine, DwellConfig
from wakesurf_fall_detection.features import FrameFeatures
from wakesurf_fall_detection.state_machine import RiderState
from wakesurf_fall_detection.tracker import Track

ROOT = Path(__file__).resolve().parents[1]
FPS = 15.0
W, H = 1280.0, 720.0
RH = 150.0  # rider height, px
RIDER = (500.0, 250.0, 560.0, 400.0)  # 60 x 150: upright, mid-frame
INSET = (1100.0, 30.0, 1180.0, 130.0)  # 80 x 100: a commentator in a corner inset
NEW_KEYS = {
    "rider_lock.challenge": True, "rider_lock.relock": True,
}


def load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def with_sets(cfg, sets):
    out = copy.deepcopy(cfg)
    for key, value in sets.items():
        sec, k = key.split(".")
        out.setdefault(sec, {})[k] = value
    return out


DEFAULT = load("stages/dwell_v3.yaml")  # the design before the lock rules
NEXT = load("stages/dwell_v4.yaml")  # with the lock rules on


def shift(box, dx, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def scale_h(box, h):
    """The box with its bottom kept and its height set to h."""
    return (box[0], box[3] - h, box[2], box[3])


def track(tid, box, conf=0.8):
    return Track(track_id=tid, xyxy=box, cls="person", conf=conf, hits=1)


def det(box, conf=0.8):
    return Detection(xyxy=box, conf=conf, cls="person")


class ScriptedTracker:
    """Returns exactly the tracks a frame script names: each frame is a list of
    (box, track id)."""

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def update(self, detections):
        boxes = self.frames[self.i] if self.i < len(self.frames) else []
        self.i += 1
        return [track(tid, box) for box, tid in boxes]


def run(cfg, frames):
    s = SessionSettings.from_config(cfg)
    sess = DetectionSession(s, fps=FPS, frame_height=H, frame_width=W,
                            tracker=ScriptedTracker(frames))
    events, steps = [], []
    for i, boxes in enumerate(frames):
        st = sess.step(i / FPS, [det(b) for b, _ in boxes])
        steps.append(st)
        events.extend(st.events)
    return events, steps


def alarms(events):
    return [round(e.t, 3) for e in events if e.kind == "rider_down"]


def carve(i, amp=120.0, period_s=6.0):
    """A rider's lateral position (px) at frame i: back and forth across the wake."""
    import math

    return amp * math.sin(2 * math.pi * i / FPS / period_s)


def script(n, *people):
    """n frames. Each person is (tid, start frame, end frame, box_at(i) or box)."""
    frames = [[] for _ in range(n)]
    for tid, a, b, box in people:
        for i in range(a, min(b, n)):
            frames[i].append((box(i) if callable(box) else box, tid))
    return frames


def rider_at(i):
    return shift(RIDER, carve(i))


def shrink(b, i, start):
    """Box b shrinking over 4 frames from frame `start` (a fall: the box gets
    short before it goes)."""
    k = i - start
    return scale_h(b, RH * (1.0 - 0.15 * (k + 1))) if k >= 0 else b


def falling(i, start):
    """The carving rider, falling at frame `start`."""
    return shrink(rider_at(i), i, start)


# ----------------------------------------------------------------- selector units


def selector(**kw):
    opts = dict(policy="age", frame_size=(W, H), challenge=True)
    opts.update(kw)
    return RiderSelector(**opts)


def feed(sel, frames, t0=0.0, ok=True):
    out = None
    for i, boxes in enumerate(frames):
        out = sel.select([track(tid, b) for b, tid in boxes], t0 + i / FPS, riding=True,
                         challenge_ok=ok)
    return out


def test_travel_is_zero_for_a_static_box_and_counts_heights_for_a_moving_one():
    sel = selector()
    frames = script(91, (1, 0, 91, INSET), (2, 0, 91, lambda i: shift(RIDER, 2.0 * i)))
    feed(sel, frames)
    t = 90 / FPS
    tv_static, span = sel.travel(1, t)
    assert tv_static == pytest.approx(0.0) and span == pytest.approx(6.0)
    tv_moving, _ = sel.travel(2, t)
    # 2 px per frame over 6 s is 180 px. Bin means of 0.5 s take 0.5 s off
    # each end: about (6 - 0.5) x 30 px / 150 px = 1.1 rider heights.
    assert 1.0 < tv_moving < 1.2
    assert sel.is_static(1, t) and not sel.is_static(2, t)


def test_static_needs_a_full_window():
    sel = selector()
    feed(sel, script(60, (1, 0, 60, INSET)))  # 4 s: less than the 6 s window
    assert not sel.is_static(1, 59 / FPS)


def test_challenger_takes_the_lock_from_a_static_holder():
    sel = selector()
    frames = script(120, (1, 0, 120, INSET), (2, 15, 120, rider_at))
    out = feed(sel, frames)
    assert sel.locked_id == 2 and out.track_id == 2


def test_no_challenge_unless_the_session_allows_it():
    sel = selector()
    feed(sel, script(120, (1, 0, 120, INSET), (2, 15, 120, rider_at)), ok=False)
    assert sel.locked_id == 1


def test_a_moving_holder_keeps_the_lock():
    sel = selector()
    feed(sel, script(120, (1, 0, 120, rider_at), (2, 15, 120, lambda i: shift(RIDER, 300 + carve(i)))))
    assert sel.locked_id == 1


@pytest.mark.parametrize("box_at", [
    lambda i: (300.0 + carve(i), 200.0, 315.0, 230.0),  # 30 px: far away (shore, another boat)
    lambda i: (300.0 + carve(i), 200.0, 420.0, 300.0),  # wider than tall: not upright
    lambda i: (300.0 + carve(i), 560.0, 360.0, 720.0),  # cut by the frame bottom: crew
])
def test_no_challenge_from_tiny_wide_or_cut_boxes(box_at):
    sel = selector()
    feed(sel, script(120, (1, 0, 120, INSET), (2, 15, 120, box_at)))
    assert sel.locked_id == 1


def test_elect_skip_static_never_elects_a_static_track():
    sel = selector(challenge=False, elect_skip_static=True)
    feed(sel, script(100, (1, 0, 100, INSET)))
    # Locked at 0.5 s, before its window was full. Released, it is not re-elected.
    assert sel.locked_id == 1
    sel.unlock()
    assert sel.select([track(1, INSET)], 100 / FPS, riding=False) is None
    assert sel.locked_id is None


def relock_selector(**kw):
    opts = dict(policy="age", frame_size=(W, H), relock=True, proxy_height_ratio=0.75,
                proxy_min_aspect=1.0)
    opts.update(kw)
    return RiderSelector(**opts)


def lock_rider(sel, n=30):
    for i in range(n):
        sel.select([track(1, RIDER)], i / FPS, riding=True)
    return (n - 1) / FPS  # last tracked frame


def test_relock_needs_the_box_to_persist():
    sel = relock_selector()
    t_last = lock_rider(sel)
    near = shift(RIDER, 0.9 * RH)  # inside the gate once 0.4 s have passed
    got = [sel.try_relock([track(7, near)], t_last + k / FPS) for k in range(6, 14)]
    first = next(k for k, g in zip(range(6, 14), got) if g is not None)
    # Qualifies from frame 6 (gate 0.5 + 0.4 = 0.9 rider heights) and must be
    # held 0.3 s: 5 frames at 15 fps (4 frames are 0.267 s).
    assert first == 6 + 5
    assert sel.locked_id == 7


@pytest.mark.parametrize("box", [
    scale_h(shift(RIDER, 30), 0.6 * RH),  # short: a swimmer's head, or a box falling behind
    (480.0, 330.0, 600.0, 400.0),  # wide: a body in the water
    shift(RIDER, 4 * RH),  # outside the gate
    shift(RIDER, 0, 320),  # cut by the frame bottom
])
def test_relock_refuses_boxes_that_are_not_the_rider_still_up(box):
    sel = relock_selector()
    t_last = lock_rider(sel)
    assert all(sel.try_relock([track(7, box)], t_last + k / FPS) is None for k in range(1, 20))
    assert sel.locked_id == 1


def test_relock_refuses_a_person_seen_beside_the_rider():
    sel = relock_selector()
    other = shift(RIDER, 0.8 * RH)
    for i in range(30):
        sel.select([track(1, RIDER), track(5, other)], i / FPS, riding=True)
    t_last = 29 / FPS
    assert all(sel.try_relock([track(5, other)], t_last + k / FPS) is None for k in range(1, 20))


def test_relock_ends_at_relock_max_gap_s():
    sel = relock_selector(relock_max_gap_s=1.0)
    t_last = lock_rider(sel)
    near = shift(RIDER, 0.2 * RH)
    assert all(sel.try_relock([track(7, near)], t_last + 1.05 + k / FPS) is None
               for k in range(10))


# ----------------------------------------------------------------- machine re-arm


def test_rearm_only_from_recovery_and_it_ends_the_cooldown():
    m = AbsenceDwellMachine(DwellConfig(alert_cooldown_s=5.0))
    assert m.rearm(0.0) == []  # IDLE: nothing
    t = 0.0
    for i in range(30):
        t = i / FPS
        m.update(FrameFeatures(t=t, track_present=True, box_height_frac=0.2, box_aspect=2.5))
    for i in range(30, 45):
        t = i / FPS
        m.update(FrameFeatures(t=t, track_present=False))
    assert m.state == RiderState.RECOVERY
    ev = m.rearm(t, reason="relock")
    assert [e.kind for e in ev] == ["riding_started"] and ev[0].meta == {"reason": "relock"}
    assert m.state == RiderState.RIDING
    events = []
    for i in range(45, 75):  # present, then gone again 1 s after the re-arm
        t = i / FPS
        p = i < 60
        events += m.update(FrameFeatures(t=t, track_present=p, box_height_frac=0.2 if p else None,
                                         box_aspect=2.5 if p else None))
    assert "rider_down" in [e.kind for e in events]  # not suppressed by the cooldown


# ----------------------------------------------------------------- adversarial sessions


def test_rider_falls_while_a_static_person_is_in_view_the_whole_time():
    # The rider is listed first, so the age lock is on the rider from the start.
    n, fall = 240, 180
    frames = script(n, (2, 0, fall + 4, lambda i: falling(i, fall)), (1, 0, n, INSET))
    for cfg in (DEFAULT, NEXT):
        ev, steps = run(cfg, frames)
        assert alarms(ev) == [pytest.approx((fall + 4) / FPS + 0.2 + 0.533, abs=0.07)]
        assert all(s.locked_id == 2 for s in steps[10:fall])


def test_a_person_in_view_longer_than_the_rider_loses_the_lock_to_the_rider():
    # The inset person is on screen 3 s before the rider and takes the age lock.
    # Stage 3 watches them while the rider falls. Stage 4 moves the lock
    # once they have been static for the window and the rider travels.
    n, start, fall = 300, 45, 240
    frames = script(n, (1, 0, n, INSET), (2, start, fall + 4, lambda i: falling(i, fall)))
    ev, steps = run(DEFAULT, frames)
    assert alarms(ev) == [] and steps[fall].locked_id == 1
    ev, steps = run(NEXT, frames)
    assert steps[fall].locked_id == 2
    assert alarms(ev) == [pytest.approx((fall + 4) / FPS + 0.733, abs=0.07)]
    switch = next(i for i, s in enumerate(steps) if s.locked_id == 2)
    # Static once its 6 s window is full (minus one 0.5 s bin), armed on it by then.
    assert 5.4 <= switch / FPS <= 6.2


def test_a_second_rider_sized_person_who_also_moves_keeps_the_lock():
    # Two people both moving like riders (two riders): the challenger has no
    # reason to switch and the first one elected keeps the lock. A fall of the
    # other one is not watched (one locked rider per session).
    n, fall = 240, 180
    other = lambda i: shift(RIDER, 400 + carve(i + 20))  # noqa: E731
    frames = script(n, (1, 0, n, other), (2, 15, fall + 4, lambda i: falling(i, fall)))
    ev, steps = run(NEXT, frames)
    assert steps[fall].locked_id == 1 and alarms(ev) == []


def test_crew_walking_through_the_frame_never_takes_the_lock():
    # A crew member close to the camera walks across the bottom of the frame
    # (cut by the bottom edge) while the rider rides, then the rider falls.
    n, fall = 240, 200
    crew = lambda i: (100.0 + 8 * (i - 60), 380.0, 260.0 + 8 * (i - 60), 720.0)  # noqa: E731
    frames = script(n, (2, 0, fall + 4, lambda i: falling(i, fall)), (5, 60, 150, crew))
    for cfg in (DEFAULT, NEXT):
        ev, steps = run(cfg, frames)
        assert all(s.locked_id == 2 for s in steps[10:fall])
        assert alarms(ev) == [pytest.approx((fall + 4) / FPS + 0.733, abs=0.07)]


def test_a_rider_height_box_where_the_rider_fell_does_not_hide_the_alarm():
    # The rider's box shrinks and goes (a fall). 1 s later, once the rider has
    # surfaced, a new track of rider height, upright, appears where they fell
    # and stays 4 s (a board held up in the water, a swimmer). The alarm has
    # fired by then. Both configs re-arm on the box and alarm a second time
    # when it goes: the existing re-acquisition takes the box first (a new
    # track at the rider's last place) and RECOVERY re-arms after arm_s, so
    # the relock never acts here and the events are the same.
    # A real board or swimmer falls behind the boat and leaves the height
    # band within a fraction of a second, a box frozen in place does not.
    n, fall = 300, 180
    board_box = shift(RIDER, carve(fall + 3), 10)
    frames = script(n, (2, 0, fall + 4, lambda i: falling(i, fall)),
                    (9, fall + 4 + 15, fall + 4 + 75, board_box))
    t_alarm = (fall + 4) / FPS + 0.733
    ev_d, _ = run(DEFAULT, frames)
    ev_n, _ = run(NEXT, frames)
    t_gone = (fall + 4 + 75) / FPS + 0.733
    assert alarms(ev_d) == [pytest.approx(t_alarm, abs=0.07), pytest.approx(t_gone, abs=0.07)]
    assert [(e.kind, round(e.t, 3)) for e in ev_n] == [(e.kind, round(e.t, 3)) for e in ev_d]


def test_a_rider_height_box_at_once_where_the_rider_fell_is_unchanged_by_the_new_rules():
    # The same box 2 frames after the rider's box goes. The existing gap-scaled
    # re-acquisition (RiderSelector._reacquire_candidate) takes it as the
    # rider and its return clears the suspicion: the fall is not alarmed
    # until the box goes, in both configs. A gap of the current design, not
    # of the relock rules, which change nothing here.
    n, fall = 300, 180
    board_box = shift(RIDER, carve(fall + 3), 10)
    frames = script(n, (2, 0, fall + 4, lambda i: falling(i, fall)),
                    (9, fall + 6, fall + 66, board_box))
    ev_d, _ = run(DEFAULT, frames)
    ev_n, _ = run(NEXT, frames)
    assert [(e.kind, round(e.t, 3)) for e in ev_n] == [(e.kind, round(e.t, 3)) for e in ev_d]
    assert alarms(ev_d)[0] > (fall + 66) / FPS  # alarmed only when the box goes


def test_rider_falls_one_second_after_a_false_alarm():
    # The tracker loses the rider while they are up. The detector boxes them
    # again under a new id 1.4 rider heights away, outside the proxy gate
    # until the alarm, so a false alarm fires. The relock takes the new track
    # once it has held the rider's height near their last box for 0.3 s and
    # re-arms. The rider falls 1 s after the false alarm and that fall alarms.
    n, lost = 330, 180
    t_false = lost / FPS + 0.733
    fall = round((t_false + 1.0) * FPS)
    back = lambda i: shift(RIDER, carve(lost) + 1.4 * RH + 0.5 * (i - lost))  # noqa: E731
    frames = script(n, (2, 0, lost, rider_at),
                    (3, lost + 2, fall + 4, lambda i: shrink(back(i), i, fall)))
    ev_d, _ = run(DEFAULT, frames)
    assert alarms(ev_d) == [pytest.approx(t_false, abs=0.07)]  # the real fall is missed
    ev_n, steps = run(NEXT, frames)
    got = alarms(ev_n)
    assert got[0] == pytest.approx(t_false, abs=0.07)
    assert len(got) == 2 and got[1] == pytest.approx((fall + 4) / FPS + 0.733, abs=0.07)
    rearm = [e for e in ev_n if e.kind == "riding_started" and e.meta.get("reason") == "relock"]
    assert len(rearm) == 1 and t_false < rearm[0].t < fall / FPS


def test_pickup_after_a_fall_adds_no_alarm():
    # After a real fall a jet ski (or the boat's own approach) brings a person
    # from far away toward the fall spot 3 s later. The relock window is over
    # and the challenger never acts outside RIDING, so the new rules add nothing.
    n, fall = 330, 180
    t0 = fall + 4 + 45

    def ski(i):
        k = (i - t0) / 60.0
        h = 60 + 70 * min(k, 1.0)
        x = 1000 - 450 * min(k, 1.0)
        return (x, 380 - h, x + h / 1.1, 380)

    frames = script(n, (2, 0, fall + 4, lambda i: falling(i, fall)), (11, t0, n, ski))
    ev_d, _ = run(DEFAULT, frames)
    ev_n, _ = run(NEXT, frames)
    assert alarms(ev_n) == alarms(ev_d) == [pytest.approx((fall + 4) / FPS + 0.733, abs=0.07)]
    assert [(e.kind, round(e.t, 3)) for e in ev_n] == [(e.kind, round(e.t, 3)) for e in ev_d]


# ----------------------------------------------------------------- config


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_stage_4_is_stage_3_with_the_lock_rules_on():
    d, n = flat(DEFAULT), flat(NEXT)
    assert set(d) == set(n)
    assert {k: n[k] for k in d if n[k] != d[k]} == NEW_KEYS


@pytest.mark.parametrize("name", ["stages/dwell_v3.yaml", "stages/dwell_v1.yaml", "stages/dwell_v2.yaml"])
def test_relock_keys_are_off_in_the_stage_configs(name):
    d = flat(load(name))
    assert d["rider_lock.challenge"] is False and d["rider_lock.relock"] is False
    assert d["rider_lock.elect_skip_static"] is False


def test_in_code_defaults_keep_the_relock_rules_off():
    s = SessionSettings.from_config({})
    assert not s.challenge and not s.relock and not s.elect_skip_static
    sel = RiderSelector()
    assert not sel.challenge and not sel.relock and not sel.elect_skip_static


@pytest.mark.parametrize("sets", [
    {"rider_lock.challenge": "yes"}, {"rider_lock.challenge_window_s": 0.0},
    {"rider_lock.challenge_travel": -0.1}, {"rider_lock.relock_persist_s": -1.0},
    {"rider_lock.challenge": True, "rider_lock.policy": "state"},
    {"rider_lock.relock": True, "decision.logic": "rule"},
])
def test_bad_relock_options_fail_loudly(sets):
    with pytest.raises(ValueError):
        SessionSettings.from_config(with_sets(DEFAULT, sets))


def test_overrides_for_the_relock_keys_are_checked():
    from wakesurf_fall_detection.evalkit.replay import check_override

    for key, value in (("rider_lock.challenge", True), ("rider_lock.challenge_static", 0.1),
                       ("rider_lock.challenge_travel", 0.3),
                       ("rider_lock.challenge_window_s", 6.0),
                       ("rider_lock.challenge_min_height", 0.06),
                       ("rider_lock.relock", True), ("rider_lock.relock_persist_s", 0.3),
                       ("rider_lock.relock_max_gap_s", 2.0),
                       ("rider_lock.elect_skip_static", False)):
        assert check_override(key, value, DEFAULT) == value
    with pytest.raises(ValueError):
        check_override("rider_lock.relock", "on", DEFAULT)


# ----------------------------------------------------------------- live path


class FakeDetector:
    def __init__(self, frames):
        self.frames, self.calls = frames, 0

    def __call__(self, frame):
        boxes = self.frames[self.calls] if self.calls < len(self.frames) else []
        self.calls += 1
        return [det(b) for b, _ in boxes]


def test_process_video_matches_replay_with_the_relock_rules(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    # The inset person takes the age lock, the challenger hands it to the
    # rider, the rider blinks out to a new place (a false alarm), the relock
    # re-arms on them and their fall alarms. The simple tracker gives the
    # same ids as the script here (one box each, far apart).
    n, start, lost = 330, 45, 150
    t_false = lost / FPS + 0.733
    fall = round((t_false + 1.0) * FPS)
    back = lambda i: shift(RIDER, carve(lost) + 1.4 * RH + 0.5 * (i - lost))  # noqa: E731
    frames = script(n, (1, 0, n, INSET), (2, start, lost, rider_at),
                    (3, lost + 2, fall + 4, lambda i: shrink(back(i), i, fall)))
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (int(W), int(H)))
    for i in range(n):
        w.write(np.full((int(H), int(W), 3), i % 200 + 30, dtype=np.uint8))
    w.release()

    def sig(events):
        return [(e.kind, round(e.t, 6)) for e in events]

    out = {}
    for name, cfg in (("default", DEFAULT), ("next", NEXT)):
        cfg = with_sets(cfg, {"tracker.kind": "simple", "alerts.sound": False,
                              "clips.enabled": False})
        live = FallDetectionPipeline(cfg, detector=FakeDetector(frames)).process_video(
            path, quiet=True)
        sess = FallDetectionPipeline(cfg).make_session(FPS, int(W), int(H))
        replayed = []
        for i, boxes in enumerate(frames):
            replayed.extend(sess.step(i / FPS, [det(b) for b, _ in boxes]).events)
        assert sig(live) == sig(replayed)
        out[name] = alarms(live)
    assert out["default"] == []  # locked on the inset the whole time
    assert len(out["next"]) == 2 and out["next"][0] == pytest.approx(t_false, abs=0.07)
