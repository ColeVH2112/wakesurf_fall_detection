"""The blink rules (all off by default): the return gap in the dwell machine, the
proxy return in the session and rider selector, and the tracker's low-score boxes.

Unit tests first, then sessions through DetectionSession with a scripted tracker
(the rider blinks out and comes back under another id, the return dwell restarts
on single missing frames), then the adversarial falls the proxy must not hide,
then config files, overrides and live-versus-replay agreement."""

from pathlib import Path

import pytest
import yaml

from wakesurf_fall_detection import Detection, DetectionSession, RiderSelector, SessionSettings
from wakesurf_fall_detection.dwell_machine import AbsenceDwellMachine, DwellConfig
from wakesurf_fall_detection.features import FrameFeatures
from wakesurf_fall_detection.session import make_tracker
from wakesurf_fall_detection.tracker import ByteTrackWrapper, SimpleIoUTracker, Track

ROOT = Path(__file__).resolve().parents[1]
FPS = 15.0
W, H = 1280.0, 720.0
RIDER = (600.0, 200.0, 660.0, 350.0)  # 150 px tall, upright
RH = 150.0  # rider height, px
CAND2 = {"rider_lock.proxy_conf": 0.35, "dwell.return_gap_s": 0.1,
         "rider_lock.proxy_min_aspect": 1.0, "rider_lock.proxy_alone_dist": 2.0,
         "rider_lock.proxy_height_ratio": 0.75, "rider_lock.proxy_tracked_after_follow": True}


def load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def with_sets(cfg, sets):
    import copy

    out = copy.deepcopy(cfg)
    for key, value in sets.items():
        sec, k = key.split(".")
        out.setdefault(sec, {})[k] = value
    return out


def shift(box, dx, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def track(tid, box, conf=0.9):
    return Track(track_id=tid, xyxy=box, cls="person", conf=conf, hits=1)


def det(box, conf=0.9):
    return Detection(xyxy=box, conf=conf, cls="person")


class ScriptedTracker:
    """Returns exactly the tracks a frame script names: each frame is a list of
    (box, conf, track id or None); a None id is a box the tracker drops."""

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def update(self, detections):
        boxes = self.frames[self.i] if self.i < len(self.frames) else []
        self.i += 1
        return [track(tid, box, conf) for box, conf, tid in boxes if tid is not None]


def run(cfg, frames):
    """Replay a frame script through a DetectionSession built from `cfg`."""
    s = SessionSettings.from_config(cfg)
    sess = DetectionSession(s, fps=FPS, frame_height=H, frame_width=W,
                            tracker=ScriptedTracker(frames))
    events, steps = [], []
    for i, boxes in enumerate(frames):
        st = sess.step(i / FPS, [det(b, c) for b, c, _ in boxes])
        steps.append(st)
        events.extend(st.events)
    return events, steps


def alarms(events):
    return [round(e.t, 3) for e in events if e.kind == "rider_down"]


def riding(n, box=RIDER, tid=1, dx_per_frame=0.0):
    return [[(shift(box, dx_per_frame * i), 0.8, tid)] for i in range(n)]


def gone(n):
    return [[] for _ in range(n)]


CAND = load("stages/dwell_v2.yaml")
CAND_2 = with_sets(CAND, CAND2)
RIDE = 45  # 3 s of riding: locked (0.5 s) and armed (0.8 s) well before the event
T_EVENT = RIDE / FPS  # time of the first missing frame


# ----------------------------------------------------------------- dwell: return gap


def machine_run(cfg, phases, fps=FPS):
    """phases: (frames, height or None); returns events."""
    m = AbsenceDwellMachine(cfg)
    events, i = [], 0
    for n, h in phases:
        for _ in range(n):
            events += m.update(FrameFeatures(t=i / fps, track_present=h is not None,
                                             box_height_frac=h, box_aspect=2.5))
            i += 1
    return events


def blinky_return(n_cycles, short=None):
    """Vanish 4 frames (a suspicion opens), then present, present, missing ...
    (or present, present, short with `short`)."""
    phases = [(30, 0.2), (4, None)]
    for _ in range(n_cycles):
        phases += [(2, 0.2), (1, short)]
    return phases + [(20, 0.2)]


def test_return_gap_off_restarts_the_return_on_every_missing_frame():
    ev = machine_run(DwellConfig(), blinky_return(4))
    assert [e.kind for e in ev].count("rider_down") == 1


def test_return_gap_lets_a_return_run_through_single_missing_frames():
    ev = machine_run(DwellConfig(return_gap_s=0.1), blinky_return(4))
    kinds = [e.kind for e in ev]
    assert "rider_down" not in kinds and "suspicion_cleared" in kinds
    cleared = next(e for e in ev if e.kind == "suspicion_cleared")
    # Timed from the first returning frame (34/15 s): 0.3 s later is frame 38.5,
    # frame 39 is missing, so the first boxed frame past 0.3 s (40) clears.
    assert cleared.t == pytest.approx(40 / FPS)


def test_return_gap_never_bridges_a_short_box():
    ev = machine_run(DwellConfig(return_gap_s=0.1), blinky_return(4, short=0.05))
    assert [e.kind for e in ev].count("rider_down") == 1


def test_return_gap_never_bridges_a_long_gap():
    # Three missing frames at 15 fps span 0.133 s >= 0.1: the run restarts.
    phases = [(30, 0.2), (4, None)] + [(2, 0.2), (3, None)] * 3 + [(20, 0.2)]
    ev = machine_run(DwellConfig(return_gap_s=0.1), phases)
    assert [e.kind for e in ev].count("rider_down") == 1


def test_return_gap_needs_a_rider_height_box_on_the_clearing_frame():
    # 0.3 s after the first return frame lands on a missing frame: no clear there.
    phases = [(30, 0.2), (4, None), (4, 0.2), (1, None), (1, 0.2), (20, 0.2)]
    ev = machine_run(DwellConfig(return_gap_s=0.1), phases)
    cleared = next(e for e in ev if e.kind == "suspicion_cleared")
    assert cleared.t == pytest.approx(39 / FPS)  # the next boxed frame


def test_suspect_reason_is_exposed_only_while_suspected():
    m = AbsenceDwellMachine(DwellConfig())
    reasons = []
    for i, h in enumerate([0.2] * 30 + [None] * 6):
        m.update(FrameFeatures(t=i / FPS, track_present=h is not None, box_height_frac=h))
        reasons.append(m.suspect_reason)
    assert reasons[29] is None and reasons[-1] == "vanish"


# ----------------------------------------------------------------- selector: proxy


def locked_selector(box=RIDER, n=15, **kw):
    sel = RiderSelector(policy="age", lock_after_s=0.0, **kw)
    for i in range(n):
        sel.select([track(1, box)], i / FPS, riding=True)
    return sel, (n - 1) / FPS


def test_proxy_takes_a_rider_height_box_near_the_last_box_whatever_its_id():
    sel, t_last = locked_selector()
    sel.select([], t_last + 0.2, riding=True)  # the locked track is gone
    got = sel.proxy([det(shift(RIDER, 0.6 * RH))], [], t_last + 0.2)
    assert got is not None and got.track_id == 1 and got.xyxy == shift(RIDER, 0.6 * RH)
    assert sel.last_box == RIDER  # the anchor stays on the last tracked box


@pytest.mark.parametrize("box, dt, why", [
    (shift(RIDER, 1.0 * RH), 0.2, "outside 0.5 + 1 x 0.2 = 0.7 rider heights"),
    ((600.0, 275.0, 660.0, 350.0), 0.2, "half the rider's height"),
    ((570.0, 50.0, 690.0, 350.0), 0.2, "twice the rider's height"),
])
def test_proxy_refuses(box, dt, why):
    sel, t_last = locked_selector()
    assert sel.proxy([det(box)], [], t_last + dt) is None, why


def test_proxy_gate_widens_with_the_time_since_the_last_tracked_box():
    sel, t_last = locked_selector()
    far = det(shift(RIDER, 1.0 * RH))
    assert sel.proxy([far], [], t_last + 0.4) is None  # 0.5 + 1 x 0.4 = 0.9
    assert sel.proxy([far], [], t_last + 0.5) is not None  # 0.5 + 1 x 0.5 = 1.0


def test_proxy_needs_the_rider_standing_when_the_box_went():
    sel = RiderSelector(policy="age", lock_after_s=0.0)
    for i in range(15):
        sel.select([track(1, RIDER)], i / FPS, riding=True)
    low = (600.0, 280.0, 660.0, 350.0)  # the last box at 0.47 of the rider's height
    sel.select([track(1, low)], 15 / FPS, riding=True)
    assert sel.proxy([det(RIDER)], [], 16 / FPS + 0.2) is None


def test_proxy_never_takes_a_person_who_was_already_beside_the_rider():
    other = shift(RIDER, 0.6 * RH)
    sel = RiderSelector(policy="age", lock_after_s=0.0)
    for i in range(15):
        sel.select([track(1, RIDER), track(2, other)], i / FPS, riding=True)
    t = 15 / FPS + 0.2
    assert sel.proxy([det(other)], [track(2, other)], t) is None
    # The same box held by a track never seen beside the rider is a stand-in.
    assert sel.proxy([det(other)], [track(7, other)], t) is not None


def test_follow_moves_the_anchor_but_not_the_reference_height():
    sel, t_last = locked_selector()
    ref = sel.rider_height()
    new = shift(RIDER, 2 * RH)
    sel.follow(new, t_last + 1.0)
    assert sel.last_box == new and sel.rider_height() == ref
    assert sel.proxy([det(shift(new, 0.3 * RH))], [], t_last + 1.1) is not None
    # A stand-in box of another height, followed after the 1 s reference
    # window has emptied, still leaves the tracked reference alone.
    short = (600.0 + 2 * RH, 230.0, 660.0 + 2 * RH, 350.0)  # 0.8 of the height
    sel.follow(short, t_last + 1.5)
    assert sel.rider_height() == ref == RH


WIDE = (560.0, 222.0, 740.0, 350.0)  # 0.85 of the rider's height, 180 px wide: a body in the water


def test_proxy_min_aspect_refuses_a_wide_box():
    sel, t_last = locked_selector(proxy_min_aspect=1.0)
    t = t_last + 0.2
    assert sel.proxy([det(WIDE)], [], t) is None
    assert sel.proxy([det(shift(RIDER, 0.3 * RH))], [], t) is not None  # upright: taken
    off, _ = locked_selector()
    assert off.proxy([det(WIDE)], [], t) is not None  # 0 = off: the old behavior


def alone_selector(dist=2.0, keep=10.0):
    return locked_selector(proxy_alone_dist=dist, proxy_alone_s=keep)


def test_a_person_box_near_the_tracked_rider_stops_the_proxy_for_proxy_alone_s():
    sel, t_last = alone_selector()
    other = det(shift(RIDER, 1.5 * RH))  # untracked: no track id is needed
    sel.note_others([det(RIDER), other], t_last)
    back = det(shift(RIDER, 0.4 * RH))
    assert sel.proxy([back], [], t_last + 0.3) is None
    assert sel.proxy([back], [], t_last + 10.0) is None  # still inside the window
    # The window ends; proxy_dist_rate is 0 here so only the window decides.
    sel.proxy_dist_rate = 0.0
    assert sel.proxy([back], [], t_last + 10.1) is not None


def test_note_others_ignores_the_riders_own_odd_and_distant_boxes():
    sel, t_last = alone_selector()
    upper = det((605.0, 200.0, 655.0, 290.0))  # a part box, center inside the rider's box
    head = det(shift((620.0, 300.0, 640.0, 320.0), RH))  # 20 px: a head in the water
    wide = det(shift(WIDE, 1.2 * RH))  # fails proxy_min_aspect: could never stand in
    far = det(shift(RIDER, 2.1 * RH))  # beyond proxy_alone_dist (2 rider heights)
    sel.proxy_min_aspect = 1.0
    sel.note_others([det(RIDER), upper, head, wide, far], t_last)
    assert sel.proxy([det(shift(RIDER, 0.4 * RH))], [], t_last + 0.3) is not None


def test_note_others_counts_only_frames_where_the_rider_was_tracked():
    sel, t_last = alone_selector()
    sel.select([], t_last + 0.1, riding=True)  # the rider's track is missing
    sel.note_others([det(shift(RIDER, 0.4 * RH))], t_last + 0.1)  # the rider, back untracked
    assert sel.proxy([det(shift(RIDER, 0.4 * RH))], [], t_last + 0.3) is not None


def test_unlock_forgets_the_people_near_the_last_rider():
    sel, t_last = alone_selector()
    sel.note_others([det(shift(RIDER, RH))], t_last)
    sel.unlock()
    sel2_box = shift(RIDER, 3 * RH)
    for i in range(15):  # a new rider is locked a little later
        sel.select([track(5, sel2_box)], t_last + (i + 1) / FPS, riding=True)
    t5 = t_last + 15 / FPS
    assert sel.proxy([det(shift(sel2_box, 0.3 * RH))], [], t5 + 0.2) is not None


# ----------------------------------------------------------------- sessions


def run_session(cfg, frames):
    """Like run(), but also returns the session."""
    s = SessionSettings.from_config(cfg)
    sess = DetectionSession(s, fps=FPS, frame_height=H, frame_width=W,
                            tracker=ScriptedTracker(frames))
    steps = [sess.step(i / FPS, [det(b, c) for b, c, _ in boxes]) for i, boxes in enumerate(frames)]
    return sess, steps


def blink_new_id(dx=0.5 * RH, n_gap=4, tracked=True, after=30, untracked_for=8):
    """The rider rides, the box is missing n_gap frames, then the rider is boxed
    dx to the side under a new id, or (tracked False) by boxes the tracker
    drops for `untracked_for` frames before it starts a track (id 2) on them."""
    back = shift(RIDER, dx)
    if tracked:
        return riding(RIDE) + gone(n_gap) + [[(back, 0.7, 2)]] * after
    return (riding(RIDE) + gone(n_gap) + [[(back, 0.7, None)]] * untracked_for
            + [[(back, 0.7, 2)]] * (after - untracked_for))


def test_blink_under_a_new_id_alarms_without_the_blink_rules():
    ev, _ = run(CAND, blink_new_id())
    assert alarms(ev) == [round(T_EVENT + 0.2 + 0.533, 3)]


@pytest.mark.parametrize("tracked", [True, False])
def test_proxy_return_clears_a_blink_under_a_new_id(tracked):
    ev, steps = run(CAND_2, blink_new_id(tracked=tracked))
    kinds = [e.kind for e in ev]
    assert "rider_down" not in kinds and "suspicion_cleared" in kinds
    assert any(s.proxied for s in steps)
    if tracked:
        assert steps[-1].locked_id == 2  # the lock followed the rider's new id


def test_proxy_return_never_runs_outside_a_vanish_suspicion():
    _, steps = run(CAND_2, blink_new_id())
    for st in steps:
        if st.proxied:
            assert st.state.value in ("fall_suspected", "riding")  # riding: the clearing frame


def test_return_gap_clears_a_return_that_blinks_on_the_stage_2_session():
    back = [[(RIDER, 0.7, 1)], [(RIDER, 0.7, 1)], []] * 5
    frames = riding(RIDE) + gone(4) + back + riding(20)
    assert alarms(run(CAND, frames)[0]) != []
    assert alarms(run(with_sets(CAND, {"dwell.return_gap_s": 0.1}), frames)[0]) == []


# ----------------------------------------------------------------- adversarial falls
# Each is a real fall: the alarm must still fire with the proxy on, and the
# test states how late it may be.


def test_fall_followed_by_a_rider_height_splash_box_for_0_3_s():
    # The splash is boxed as a person of rider height at the rider's spot from
    # the frame the suspicion opens, for 6 frames (0.33 s), by boxes no track holds.
    splash = [[(RIDER, 0.6, None)]] * 6
    frames = riding(RIDE) + gone(3) + splash + gone(60)
    base = alarms(run(CAND, frames)[0])
    got = alarms(run(CAND_2, frames)[0])
    assert base and got, "the alarm must fire"
    # The splash spans 0.33 s from the frame after the suspicion opened, one
    # frame short of a 0.3 s proxy return inside the 0.5 s confirm window.
    assert got == base


def test_fall_followed_by_a_longer_splash_box_still_alarms_after_it():
    # Worst case: the splash lasts 0.6 s, long enough to clear the suspicion.
    # The alarm then fires once the splash is gone, vanish_s + confirm_s later.
    splash = [[(RIDER, 0.6, 9)]] * 9
    frames = riding(RIDE) + gone(3) + splash + gone(60)
    got = alarms(run(CAND_2, frames)[0])
    assert len(got) == 1
    splash_end = T_EVENT + (3 + 9) / FPS
    assert got[0] == pytest.approx(splash_end + 0.2 + 0.533, abs=1e-3)


@pytest.mark.parametrize("case", ["beside, tracked", "beside, dropped", "new at the fall"])
def test_fall_with_a_second_person_one_rider_height_away(case):
    other = shift(RIDER, RH)
    if case == "new at the fall":
        before = riding(RIDE)  # the person appears the moment the rider goes
    else:
        before = [[(RIDER, 0.8, 1), (other, 0.8, 2)] for _ in range(RIDE)]
    after = [[(other, 0.8, None if case == "beside, dropped" else 2)]] * 60
    frames = before + after
    on_time = [round(T_EVENT + 0.2 + 0.533, 3)]
    # Tracked beside the rider: never a stand-in. Dropped by the tracker or
    # new: one rider height is outside the gate (0.5 + 1 x 0.4 = 0.9 rider
    # heights) at the last moment a 0.3 s return could still beat the alarm.
    assert alarms(run(CAND, frames)[0]) == alarms(run(CAND_2, frames)[0]) == on_time


def test_a_new_person_inside_the_gate_is_the_documented_residual_risk():
    # A person who was never beside the rider, appears 0.6 rider heights away
    # the moment the rider goes and stays: the proxy takes them for the rider.
    frames = riding(RIDE) + [[(shift(RIDER, 0.6 * RH), 0.8, 5)]] * 60
    assert alarms(run(CAND, frames)[0]) != []
    assert alarms(run(CAND_2, frames)[0]) == []


def test_fall_where_the_fallen_riders_box_stays_at_half_height():
    low = (600.0, 275.0, 660.0, 350.0)  # 0.5 of the rider's height, same spot
    for frames in (
        riding(RIDE) + [[(low, 0.8, 1)]] * 60,  # the same track, shrunk at once
        riding(RIDE) + gone(4) + [[(low, 0.8, 2)]] * 60,  # gone, then a new id
        riding(RIDE) + gone(4) + [[(low, 0.8, None)]] * 60,  # gone, then untracked
    ):
        base = alarms(run(CAND, frames)[0])
        got = alarms(run(CAND_2, frames)[0])
        assert got == base, "a half-height box is never the rider back"
    # The vanish cases alarm on time (the same-track shrink is the collapse
    # cue's job and does not change with the proxy).
    assert alarms(run(CAND_2, riding(RIDE) + gone(4) + [[(low, 0.8, 2)]] * 60)[0]) == [
        round(T_EVENT + 0.2 + 0.533, 3)]


@pytest.mark.parametrize("tracked", [True, False])
def test_fall_right_after_a_blink(tracked):
    # A blink under a new id, cleared by the proxy, then 0.5 s of riding,
    # then the fall: the box is gone for good.
    back = shift(RIDER, 0.4 * RH)
    tid = 2 if tracked else None
    frames = riding(RIDE) + gone(4) + [[(back, 0.7, tid)]] * 14 + gone(60)
    t_fall = T_EVENT + (4 + 14) / FPS
    got = alarms(run(CAND_2, frames)[0])
    assert len(got) == 1
    assert t_fall < got[0] <= t_fall + 0.2 + 0.533 + 1e-6


ON_TIME = round(T_EVENT + 0.2 + 0.533, 3)  # vanish_s + confirm_s after the first missing frame
NO_ALONE = {"rider_lock.proxy_alone_dist": 0.0}
NO_UPRIGHT = {"rider_lock.proxy_min_aspect": 0.0}


@pytest.mark.parametrize("start, n", [(3, 6), (3, 9), (4, 7), (4, 9)])
def test_a_fallen_riders_wide_box_never_clears_the_suspicion(start, n):
    # The fallen rider's body in the water is boxed at 0.85 of the riding
    # height but 1.4 times wider than tall, by boxes no track holds.
    frames = riding(RIDE) + gone(start) + [[(WIDE, 0.5, None)]] * n + gone(60)
    assert alarms(run(CAND, frames)[0]) == alarms(run(CAND_2, frames)[0]) == [ON_TIME]
    if n == 9:  # the upright test is what keeps it on time
        assert alarms(run(with_sets(CAND_2, NO_UPRIGHT), frames)[0]) != [ON_TIME]


@pytest.mark.parametrize("d", [0.6, 0.9, 0.95])
@pytest.mark.parametrize("after", ["new id", "dropped"])
def test_a_person_beside_the_rider_never_stands_in_whatever_their_id_does(d, after):
    # Someone rides along d rider heights from the rider (tracked as id 2).
    # At the fall their box switches to a new id or the tracker drops it.
    other = shift(RIDER, d * RH)
    before = [[(RIDER, 0.8, 1), (other, 0.8, 2)] for _ in range(RIDE)]
    frames = before + [[(other, 0.8, 7 if after == "new id" else None)]] * 60
    assert alarms(run(CAND, frames)[0]) == alarms(run(CAND_2, frames)[0]) == [ON_TIME]
    # Without proxy_alone_dist the proxy took them for the rider: no alarm,
    # or (dropped) one only after a second suspicion (proxy_tracked_after_follow).
    late = alarms(run(with_sets(CAND_2, NO_ALONE), frames)[0])
    assert late == [] if after == "new id" else late[0] > ON_TIME + 0.5


@pytest.mark.parametrize("dx, dy", [(0.6, 0.0), (0.42, 0.42), (0.0, -0.8)])
def test_a_person_seen_once_near_the_rider_seconds_before_still_counts(dx, dy):
    # Boxed beside the rider for 3 frames 5 s before the fall, untracked,
    # then hidden, then at the same place when the rider goes.
    other = shift(RIDER, dx * RH, dy * RH)
    frames = riding(RIDE)
    for k in (10, 11, 12):
        frames[k] = frames[k] + [(other, 0.6, None)]
    frames = frames + [[(other, 0.6, None)]] * 60
    assert alarms(run(CAND_2, frames)[0]) == [ON_TIME]


def test_a_head_sized_box_beside_the_rider_does_not_stop_the_proxy():
    head = shift((620.0, 300.0, 640.0, 320.0), RH)
    frames = [f + [(head, 0.6, None)] for f in riding(RIDE)] + blink_new_id()[RIDE:]
    ev, steps = run(CAND_2, frames)
    assert "rider_down" not in [e.kind for e in ev] and any(s.proxied for s in steps)


def test_a_box_below_the_proxy_floor_never_stands_in():
    # The rider comes back as an untracked box at confidence 0.3: a strong
    # box for the detector (0.25) but below proxy_conf (0.35).
    frames = riding(RIDE) + gone(4) + [[(shift(RIDER, 0.5 * RH), 0.3, None)]] * 30
    assert alarms(run(CAND_2, frames)[0]) == alarms(run(CAND, frames)[0]) == [ON_TIME]
    lower = run(with_sets(CAND_2, {"rider_lock.proxy_conf": 0.25}), frames)[0]
    assert "suspicion_cleared" in [e.kind for e in lower]  # at 0.25 it stands in


def test_a_proxy_clear_moves_the_lock_on_the_clearing_frame():
    sess, steps = run_session(CAND_2, blink_new_id(dx=0.5 * RH))
    k = next(i for i, s in enumerate(steps) if any(e.kind == "suspicion_cleared" for e in s.events))
    assert steps[k].proxied and steps[k].locked_id == 2
    assert all(s.locked_id == 2 and not s.proxied for s in steps[k + 1:])


CHAIN = {"rider_lock.proxy_tracked_after_follow": False}  # untracked clears may chain


def test_a_proxy_clear_on_an_untracked_box_moves_the_anchor_there():
    frames = blink_new_id(dx=0.5 * RH, tracked=False, untracked_for=30)
    sess, steps = run_session(with_sets(CAND_2, CHAIN), frames)
    clears = [s for s in steps if any(e.kind == "suspicion_cleared" for e in s.events)]
    back = shift(RIDER, 0.5 * RH)
    # follow(): the lock stays on id 1 but searches from the box it cleared on.
    assert clears and all(s.locked_id == 1 for s in clears)
    assert sess.selector.last_box == back
    assert sess.selector._last_tracked_t == pytest.approx(clears[-1].t)
    # With a fixed 0.5 rider-height gate (proxy_dist_rate 0): the untracked
    # rider steps 0.45 rider heights twice. Each step is inside the gate of
    # the box the last clear followed, the second is outside the first place.
    fixed = with_sets(CAND_2, {"rider_lock.proxy_dist_rate": 0.0, **CHAIN})
    step1, step2 = shift(RIDER, 0.45 * RH), shift(RIDER, 0.9 * RH)
    frames2 = riding(RIDE) + gone(4) + [[(step1, 0.7, None)]] * 12 + [[(step2, 0.7, None)]] * 60
    ev = run(fixed, frames2)[0]
    assert alarms(ev) == [] and [e.kind for e in ev].count("suspicion_cleared") >= 4


@pytest.mark.parametrize("frac", [0.75, 0.8, 1.0])
def test_a_box_the_tracker_never_follows_cannot_clear_suspicions_forever(frac):
    # After the fall a rider-shaped box stays at the rider's spot and no
    # track ever holds it. The first suspicion clears on it, the second
    # needs a tracked box, so the alarm fires one suspicion late.
    box = (RIDER[0], RIDER[3] - frac * RH, RIDER[2], RIDER[3])
    frames = riding(RIDE) + gone(3) + [[(box, 0.6, None)]] * 90
    got = alarms(run(CAND_2, frames)[0])
    assert len(got) == 1 and got[0] <= ON_TIME + 1.0
    assert alarms(run(with_sets(CAND_2, CHAIN), frames)[0]) == []  # the rule is what catches it


def test_an_untracked_return_that_the_tracker_picks_up_still_clears():
    # The rider comes back untracked for 8 frames, then under id 2.
    ev, steps = run(CAND_2, blink_new_id(tracked=False, untracked_for=8))
    assert "rider_down" not in [e.kind for e in ev] and steps[-1].locked_id == 2


def test_the_riders_own_track_ends_an_untracked_chain():
    # A blink cleared on untracked boxes, then the rider's own track (id 1)
    # is back and rides on. A second blink later starts a new chain, so its
    # untracked return may stand in again (and is tracked as id 2 later).
    back = shift(RIDER, 0.3 * RH)
    frames = (riding(RIDE) + gone(4) + [[(back, 0.7, None)]] * 6 + riding(30)
              + blink_new_id(dx=0.3 * RH, tracked=False, untracked_for=8)[RIDE:])
    ev, steps = run(CAND_2, frames)
    assert [e.kind for e in ev].count("suspicion_cleared") >= 2
    assert "rider_down" not in [e.kind for e in ev]


def test_a_collapse_suspicion_is_never_cleared_by_a_proxy():
    # The tracked box collapses (0.4 of the height, wider than tall) long
    # enough for the collapse cue, stands up for one frame, then vanishes,
    # and an upright rider-sized box appears 0.4 rider heights away. The
    # suspicion is the collapse cue's, so the proxy stays out of it.
    coll = (590.0, 290.0, 680.0, 350.0)
    frames = (riding(RIDE) + [[(coll, 0.8, 1)]] * 7 + [[(RIDER, 0.8, 1)]] + gone(2)
              + [[(shift(RIDER, 0.4 * RH), 0.8, None)]] * 20 + gone(30))
    ev, steps = run(CAND_2, frames)
    sus = [e for e in ev if e.kind == "fall_suspected"]
    assert sus and sus[0].meta["reason"] == "collapse"
    assert alarms(ev) == alarms(run(CAND, frames)[0]) == [round(sus[0].t + 0.533, 3)]
    assert not any(s.proxied for s in steps)


# ----------------------------------------------------------------- tracker low boxes


class RecordingTracker:
    takes_low_boxes = True

    def __init__(self):
        self.seen = []

    def update(self, detections):
        self.seen.append(sorted(d.conf for d in detections))
        return []


def test_low_boxes_reach_the_tracker_only_when_on():
    strong, weak = [det(RIDER, 0.6)], [det(RIDER, 0.2), det(RIDER, 0.08)]
    for low, want in ((0.0, [0.6]), (0.1, [0.2, 0.6])):
        cfg = with_sets(CAND, {"tracker.low_conf": low}) if low else CAND
        rec = RecordingTracker()
        sess = DetectionSession(SessionSettings.from_config(cfg), fps=FPS, frame_height=H,
                                frame_width=W, tracker=rec)
        sess.step(0.0, strong, weak=weak)
        assert rec.seen == [want]


def test_simple_tracker_never_gets_low_boxes():
    assert SimpleIoUTracker.takes_low_boxes is False
    assert ByteTrackWrapper.takes_low_boxes is True


def test_make_tracker_passes_the_bytetrack_options():
    pytest.importorskip("supervision")
    base = make_tracker("bytetrack", FPS, SessionSettings.from_config(CAND))._tracker
    assert base.track_activation_threshold == 0.25 and base.minimum_matching_threshold == 0.8
    s = SessionSettings.from_config(with_sets(CAND, {"tracker.low_conf": 0.1,
                                                     "tracker.match_thresh": 0.85}))
    trk = make_tracker("bytetrack", FPS, s)._tracker
    assert trk.track_activation_threshold == pytest.approx(0.25, abs=1e-5)
    assert trk.track_activation_threshold < 0.25  # a box at exactly detector.conf is strong
    assert trk.minimum_matching_threshold == 0.85
    assert trk.max_time_lost == 15  # 1 s of lost track at 15 fps


def test_bytetrack_low_boxes_continue_a_track_but_never_start_one():
    pytest.importorskip("supervision")
    s = SessionSettings.from_config(with_sets(CAND, {"tracker.low_conf": 0.1}))
    trk = make_tracker("bytetrack", FPS, s)
    for i in range(5):
        out = trk.update([det(shift(RIDER, 2 * i), 0.8)])
    assert [t.track_id for t in out] == [1]
    assert [t.track_id for t in trk.update([det(shift(RIDER, 10), 0.15)])] == [1]
    assert trk.update([det((100.0, 100.0, 160.0, 250.0), 0.15)]) == []


# ----------------------------------------------------------------- config and floors


def test_detect_floor_includes_the_low_box_and_proxy_floors():
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    assert FallDetectionPipeline(CAND).detect_floor == 0.25
    assert FallDetectionPipeline(with_sets(CAND, {"tracker.low_conf": 0.15})).detect_floor == 0.15
    assert FallDetectionPipeline(with_sets(CAND, {"rider_lock.proxy_conf": 0.1})).detect_floor == 0.1
    assert FallDetectionPipeline(CAND_2).detect_floor == 0.25  # proxy at 0.35 needs nothing lower


@pytest.mark.parametrize("sets", [
    {"tracker.low_conf": 0.05}, {"tracker.low_conf": 0.3}, {"tracker.match_thresh": 1.0},
    {"tracker.kind": "sort"}, {"tracker.typo": 1}, {"rider_lock.proxy_conf": 0.01},
    {"rider_lock.proxy_height_ratio": 0.0}, {"rider_lock.proxy_dist": -1.0},
])
def test_bad_blink_options_fail_loudly(sets):
    with pytest.raises(ValueError):
        SessionSettings.from_config(with_sets(CAND, sets))


def test_overrides_for_the_blink_keys_are_checked():
    from wakesurf_fall_detection.evalkit.replay import check_override

    for key, value in (("tracker.low_conf", 0.1), ("tracker.match_thresh", 0.8),
                       ("rider_lock.proxy_conf", 0.35), ("rider_lock.proxy_dist", 0.5),
                       ("rider_lock.proxy_dist_rate", 1.0),
                       ("rider_lock.proxy_height_ratio", 0.7), ("dwell.return_gap_s", 0.1)):
        assert check_override(key, value, CAND) == value
    with pytest.raises(ValueError):
        check_override("rider_lock.proxy_conf", "high", CAND)


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_blink_keys_are_off_in_both_stage_configs():
    for name in ("stages/dwell_v1.yaml", "stages/dwell_v2.yaml"):
        d = flat(load(name))
        assert d["tracker.low_conf"] == 0.0 and d["tracker.match_thresh"] == 0.8
        assert d["rider_lock.proxy_conf"] == 0.0 and d["dwell.return_gap_s"] == 0.0


def test_stage_3_is_stage_2_plus_the_blink_settings_and_the_detector():
    c, c2 = flat(load("stages/dwell_v2.yaml")), flat(load("stages/dwell_v3.yaml"))
    assert set(c) == set(c2)
    assert {k: c2[k] for k in c if c2[k] != c[k]} == {**CAND2, "detector.weights": "yolo11s.pt"}


def test_in_code_defaults_keep_the_blink_rules_off():
    s = SessionSettings.from_config({})
    assert s.tracker_low_conf == 0.0 and s.proxy_conf == 0.0
    assert s.tracker_match_thresh == 0.8 and DwellConfig().return_gap_s == 0.0


# ----------------------------------------------------------------- live path


class FakeDetector:
    def __init__(self, frames):
        self.frames, self.calls = frames, 0

    def __call__(self, frame):
        boxes = self.frames[self.calls] if self.calls < len(self.frames) else []
        self.calls += 1
        return [det(b, c) for b, c, _ in boxes]


def test_process_video_matches_replay_with_the_blink_rules(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    frames = blink_new_id(dx=0.5 * RH, after=40)
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (int(W), int(H)))
    for i in range(len(frames)):
        w.write(np.full((int(H), int(W), 3), i % 200 + 30, dtype=np.uint8))
    w.release()

    def sig(events):
        return [(e.kind, round(e.t, 6)) for e in events]

    out = {}
    for name, cfg in (("cand", CAND), ("cand2", CAND_2)):
        cfg = with_sets(cfg, {"tracker.kind": "simple", "alerts.sound": False,
                              "clips.enabled": False})
        live = FallDetectionPipeline(cfg, detector=FakeDetector(frames)).process_video(
            path, quiet=True)
        sess = FallDetectionPipeline(cfg).make_session(FPS, int(W), int(H))
        replayed = []
        for i, boxes in enumerate(frames):
            replayed.extend(sess.step(i / FPS, [det(b, c) for b, c, _ in boxes]).events)
        assert sig(live) == sig(replayed)
        out[name] = [e.kind for e in live]
    # The simple tracker restarts the displaced rider under a new id: the
    # stage 2 alarms, the proxy return clears the suspicion.
    assert out["cand"].count("rider_down") == 1
    assert out["cand2"].count("rider_down") == 0
