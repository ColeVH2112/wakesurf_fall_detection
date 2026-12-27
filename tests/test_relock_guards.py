"""Guards of the relock rules (review round): the challenger spares a holder that
has moved like a rider, refuses near-camera people and needs a history span,
the machine drops the previous holder's boxes at a switch, and the relock
refuses tiny and edge-cut boxes and keeps no stale candidate.

Unit tests on the selector first, then wiring through DetectionSession, then
adversarial sessions in which the rider holds still in the image (held in the
pocket, or followed by a panning camera) while someone else moves."""

import math

import pytest
from test_relock import (
    DEFAULT,
    FPS,
    INSET,
    NEXT,
    RH,
    RIDER,
    H,
    W,
    alarms,
    carve,
    feed,
    lock_rider,
    relock_selector,
    rider_at,
    run,
    script,
    selector,
    shift,
    shrink,
    track,
)

from wakesurf_fall_detection.state_machine import RiderState

# ----------------------------------------------------------------- challenger units


def first_lock(sel, frames, tid, t0=0.0):
    """Feed frames and return the first time `tid` holds the lock, or None."""
    for i, boxes in enumerate(frames):
        t = t0 + i / FPS
        sel.select([track(k, b) for b, k in boxes], t, riding=True, challenge_ok=True)
        if sel.locked_id == tid:
            return t
    return None


def test_a_static_rival_never_takes_the_lock_from_a_static_holder():
    # Both still: the inset holds the lock, a rider-sized person stands still
    # elsewhere. Only travel makes a challenger.
    sel = selector()
    feed(sel, script(240, (1, 0, 240, INSET), (2, 15, 240, shift(RIDER, 200))))
    assert sel.locked_id == 1


def test_a_rival_needs_challenge_min_span_s_of_history():
    # The rival appears at 6 s and moves fast from its first frame: it may
    # take the lock only once its history spans challenge_min_span_s (2 s).
    sel = selector(challenge_min_span_s=2.0)
    frames = script(180, (1, 0, 180, INSET), (2, 90, 180, lambda i: shift(RIDER, 6.0 * (i - 90))))
    t = first_lock(sel, frames, 2)
    assert t == pytest.approx(6.0 + 2.0, abs=1.5 / FPS)


def test_a_rival_needs_lock_after_s_of_detection():
    # With a short span requirement, the rival still needs lock_after_s of
    # detected time, like any track the age lock elects.
    sel = selector(lock_after_s=3.0, challenge_min_span_s=0.5)
    frames = script(240, (1, 0, 240, INSET), (2, 105, 240, lambda i: shift(RIDER, 6.0 * (i - 105))))
    t = first_lock(sel, frames, 2)
    assert t == pytest.approx(7.0 + 3.0, abs=1.5 / FPS)


def test_the_longest_seen_challenger_wins():
    sel = selector()
    frames = script(
        150, (1, 0, 150, INSET),
        (2, 30, 150, lambda i: shift(RIDER, carve(i))),  # seen since 2 s
        (3, 45, 150, lambda i: shift(RIDER, 400 + carve(i))),  # seen since 3 s
    )
    feed(sel, frames)
    assert sel.locked_id == 2


@pytest.mark.parametrize("frac", [0.55, 0.8])
def test_no_challenge_from_a_box_taller_than_challenge_max_height(frac):
    # A person this tall stands on the swim platform or in the boat, near the
    # camera (a crew member standing up), not a rider behind the boat.
    h = frac * H
    sel = selector()
    feed(sel, script(150, (1, 0, 150, INSET),
                     (2, 15, 150, lambda i: (300.0 + carve(i), 100.0, 300.0 + carve(i) + h / 2.5,
                                             100.0 + h))))
    assert sel.locked_id == 1
    sel = selector(challenge_max_height=0.0)  # without the bound the same box wins
    feed(sel, script(150, (1, 0, 150, INSET),
                     (2, 15, 150, lambda i: (300.0 + carve(i), 100.0, 300.0 + carve(i) + h / 2.5,
                                             100.0 + h))))
    assert sel.locked_id == 2


def got_up_then_still(i, x0=-100.0):
    """A rider who gets up out of the water (frames 0-30), carves 100 px into
    the pocket (30-60), then holds still there with 2 px of jitter."""
    still = shift(RIDER, 2 * math.sin(i * 1.7), 1.5 * math.cos(i * 1.3))
    if i >= 60:
        return still
    x = x0 if i < 30 else x0 * (60 - i) / 30
    if i < 15:
        h = 0.4 * RH  # in the water: a squat box
    elif i < 30:
        h = (0.4 + 0.6 * (i - 15) / 15) * RH
    else:
        h = RH
    b = shift(RIDER, x)
    return (b[0], b[3] - h, b[2], b[3])


def test_a_holder_that_moved_while_holding_the_lock_is_never_challenged():
    sel = selector()
    frames = script(300, (1, 0, 300, got_up_then_still),
                    (2, 15, 300, lambda i: shift(RIDER, 400 + carve(i))))
    feed(sel, frames)
    assert sel.locked_id == 1 and sel.is_static(1, 299 / FPS)
    # Without the spare, the still rider loses the lock to the moving person.
    sel = selector(challenge_spare_moved=False)
    feed(sel, frames)
    assert sel.locked_id == 2


def test_the_spare_is_per_track_and_ends_with_the_lock():
    # Track 1 moved while it held the lock. The lock then passes by
    # re-acquisition to track 3 at the same place, which never moves: track 3
    # earns no spare from track 1 and loses the lock to the moving rival.
    sel = selector()
    frames = script(330, (1, 0, 90, got_up_then_still), (3, 92, 330, got_up_then_still(89)),
                    (2, 15, 330, lambda i: shift(RIDER, 400 + carve(i))))
    feed(sel, frames[:120])
    assert sel.locked_id == 3 and 1 in sel._moved_ids and 3 not in sel._moved_ids
    feed(sel, frames[120:], t0=120 / FPS)
    assert sel.locked_id == 2
    sel.unlock()
    assert not sel._moved_ids


# ----------------------------------------------------------------- relock units


def test_relock_refuses_a_rider_height_box_cut_by_a_side_edge_inside_the_gate():
    edge_rider = (1180.0, 250.0, 1240.0, 400.0)
    cut = (1220.0, 250.0, 1278.0, 400.0)  # right edge within 2% of the frame side
    for margin, want in ((0.02, None), (0.0, 7)):
        sel = relock_selector(relock_edge_margin=margin)
        for i in range(30):
            sel.select([track(1, edge_rider)], i / FPS, riding=True)
        got = [sel.try_relock([track(7, cut)], 29 / FPS + k / FPS) for k in range(1, 12)]
        last = next((g for g in got if g is not None), None)
        assert (None if last is None else last.track_id) == want


def test_relock_refuses_a_box_below_relock_min_height():
    far = (600.0, 200.0, 615.0, 240.0)  # 40 px: under 0.06 x 720
    for floor, want in ((0.06, None), (0.0, 7)):
        sel = relock_selector(relock_min_height=floor)
        for i in range(30):
            sel.select([track(1, far)], i / FPS, riding=True)
        got = [sel.try_relock([track(7, shift(far, 5))], 29 / FPS + k / FPS) for k in range(1, 12)]
        last = next((g for g in got if g is not None), None)
        assert (None if last is None else last.track_id) == want


def test_two_candidates_that_alternate_never_relock():
    sel = relock_selector()
    t_last = lock_rider(sel)
    a, b = shift(RIDER, 0.2 * RH), shift(RIDER, -0.2 * RH)
    got = [sel.try_relock([track(7 if k % 2 else 8, a if k % 2 else b)], t_last + k / FPS)
           for k in range(1, 25)]
    assert all(g is None for g in got) and sel.locked_id == 1


def test_a_pending_candidate_is_dropped_when_the_rider_returns():
    sel = relock_selector()
    t = lock_rider(sel)
    near = shift(RIDER, 0.3 * RH)
    for k in (1, 2):  # pending, not yet relock_persist_s
        assert sel.try_relock([track(7, near)], t + k / FPS) is None
    t2 = t + 3 / FPS
    for k in range(45):  # the rider's own track is back for 3 s
        sel.select([track(1, RIDER)], t2 + k / FPS, riding=True)
    t3 = t2 + 44 / FPS
    # Lost again: the same candidate must hold relock_persist_s from scratch.
    got = [sel.try_relock([track(7, near)], t3 + k / FPS) for k in range(1, 8)]
    first = next(k for k, g in zip(range(1, 8), got) if g is not None)
    assert first == 1 + 5


# ----------------------------------------------------------------- session wiring


def spy(sess, name, log):
    real = getattr(sess.selector, name)

    def wrapped(*args, **kw):
        log.append((sess.machine.state, kw.get("challenge_ok")))
        return real(*args, **kw)

    setattr(sess.selector, name, wrapped)


def run_spied(cfg, frames, name):
    from test_relock import ScriptedTracker, det

    from wakesurf_fall_detection import DetectionSession, SessionSettings

    sess = DetectionSession(SessionSettings.from_config(cfg), fps=FPS, frame_height=H,
                            frame_width=W, tracker=ScriptedTracker(frames))
    log, events = [], []
    spy(sess, name, log)
    for i, boxes in enumerate(frames):
        events += sess.step(i / FPS, [det(b) for b, _ in boxes]).events
    return log, events


def false_alarm_then_fall_frames():
    n, lost = 330, 180
    t_false = lost / FPS + 0.733
    fall = round((t_false + 1.0) * FPS)
    back = lambda i: shift(RIDER, carve(lost) + 1.4 * RH + 0.5 * (i - lost))  # noqa: E731
    return script(n, (1, 0, n, INSET), (2, 45, lost, rider_at),
                  (3, lost + 2, fall + 4, lambda i: shrink(back(i), i, fall)))


def test_the_challenger_is_allowed_only_while_the_machine_is_armed():
    log, events = run_spied(NEXT, false_alarm_then_fall_frames(), "select")
    states = {s for s, _ in log}
    assert {RiderState.RIDING, RiderState.RECOVERY} <= states  # the scenario covers both
    assert all(ok == (s == RiderState.RIDING) for s, ok in log)


def test_the_relock_is_tried_only_in_recovery():
    log, events = run_spied(NEXT, false_alarm_then_fall_frames(), "try_relock")
    assert log and all(s == RiderState.RECOVERY for s, _ in log)
    assert len(alarms(events)) == 2  # the false alarm and the fall after it


def test_a_relock_rebases_the_machine_before_it_re_arms():
    # Defensive with stage 4 (dwell.ref_window_s 1.0 never reaches back
    # past the alarm to the fallen holder's boxes), so checked as wiring.
    from test_relock import ScriptedTracker, det

    from wakesurf_fall_detection import DetectionSession, SessionSettings

    frames = false_alarm_then_fall_frames()
    sess = DetectionSession(SessionSettings.from_config(NEXT), fps=FPS, frame_height=H,
                            frame_width=W, tracker=ScriptedTracker(frames))
    calls, real = [], sess.machine.rebase

    def rebase(t):
        calls.append((t, sess.machine.state))
        return real(t)

    sess.machine.rebase = rebase
    relocks = []
    for i, boxes in enumerate(frames):
        for e in sess.step(i / FPS, [det(b) for b, _ in boxes]).events:
            if e.kind == "riding_started" and e.meta.get("reason") == "relock":
                relocks.append(e.t)
    assert len(relocks) == 1
    assert (relocks[0], RiderState.RECOVERY) in calls


def test_a_switch_from_a_tall_holder_to_a_shorter_rider_raises_no_alarm():
    # A standing passenger (100 x 400 px, still) is in view first and takes
    # the lock, then a 90 x 150 px rider carves and never falls. The
    # challenger hands the lock to the rider. The machine must not compare
    # the rider's box with the passenger's and read a collapse.
    stand = (900.0, 150.0, 1000.0, 550.0)
    frames = script(300, (1, 0, 300, stand),
                    (2, 45, 300, lambda i: (470.0 + carve(i), 250.0, 560.0 + carve(i), 400.0)))
    ev, steps = run(NEXT, frames)
    assert steps[-1].locked_id == 2
    assert [e for e in ev if e.kind in ("fall_suspected", "rider_down")] == []


def present(t, h=0.5, a=3.0):
    from wakesurf_fall_detection.features import FrameFeatures

    return FrameFeatures(t=t, track_present=True, box_height_frac=h, box_aspect=a)


def test_rebase_drops_the_box_history_and_arms_again_on_the_new_holder():
    from wakesurf_fall_detection.dwell_machine import AbsenceDwellMachine, DwellConfig

    m = AbsenceDwellMachine(DwellConfig(collapse_cue="full"))
    for i in range(30):
        m.update(present(i / FPS))
    assert m.state == RiderState.RIDING and m._hist
    ev = m.rebase(30 / FPS)
    assert [(e.kind, e.state_to) for e in ev] == [("lock_changed", RiderState.STARTING)]
    assert not m._hist and not m._ahist
    assert all(r == [None, None, None, False] for r in m._runs.values())
    armed = None
    for i in range(30, 60):  # the new holder: shorter and squatter, never gone
        for e in m.update(present(i / FPS, h=0.2, a=1.5)):
            assert e.kind == "riding_started"
            armed = i / FPS
    # arm_s (0.8 s) of presence, the first frame credited with one interval.
    assert armed == pytest.approx(29 / FPS + 0.8, abs=0.5 / FPS)
    assert m.state == RiderState.RIDING


def test_rebase_in_recovery_only_drops_the_history():
    from wakesurf_fall_detection.dwell_machine import AbsenceDwellMachine, DwellConfig
    from wakesurf_fall_detection.features import FrameFeatures

    m = AbsenceDwellMachine(DwellConfig())
    for i in range(30):
        m.update(present(i / FPS))
    for i in range(30, 45):
        m.update(FrameFeatures(t=i / FPS, track_present=False))
    assert m.state == RiderState.RECOVERY
    assert m.rebase(3.0) == [] and m.state == RiderState.RECOVERY and not m._hist


# ----------------------------------------------------------------- still rider, moving bystander


N, FALL = 330, 240
T_ALARM = (FALL + 4) / FPS + 0.733


def still_rider_falls(i):
    return shrink(got_up_then_still(i), i, FALL)


def passenger_shifting(i):  # a 90 x 140 passenger who shifts 60 px every 3 s
    return shift((900.0, 330.0, 990.0, 470.0), 60 * ((i // 45) % 2))


def crew_standing_up(i):  # seated (squat) until 12 s, then stands
    return (800.0, 450.0, 940.0, 600.0) if i < 180 else (820.0, 250.0, 920.0, 600.0)


def crew_walking_by(i):  # feet in view, walks across 8-11 s and leaves
    return (100.0 + 6 * (i - 120), 150.0, 250.0 + 6 * (i - 120), 650.0)


def stepping_in(i):  # steps into view at 10 s and stays
    return (900.0 + 12 * (i - 150), 300.0, 960.0 + 12 * (i - 150), 450.0) if i < 160 else (
        1020.0, 300.0, 1080.0, 450.0)


def jet_ski(i):  # cruises by in view 8-13 s
    return (1100.0 - 8 * (i - 120), 280.0, 1150.0 - 8 * (i - 120), 345.0)


@pytest.mark.parametrize("other", [
    (1, 5, N, passenger_shifting),
    (6, 0, N, crew_standing_up),
    (5, 120, 165, crew_walking_by),
    (7, 150, N, stepping_in),
    (8, 120, 195, jet_ski),
])
def test_a_rider_who_got_up_then_holds_still_keeps_the_lock(other):
    # The rider is static in the image for 12 s before the fall (held in the
    # pocket, or followed by a panning camera) while someone else moves. The
    # rider moved getting up, so the challenger spares them and the fall
    # alarms on time with stage 4 as with stage 3.
    frames = script(N, (2, 0, FALL + 4, still_rider_falls), other)
    for cfg in (DEFAULT, NEXT):
        ev, steps = run(cfg, frames)
        assert all(s.locked_id == 2 for s in steps[10:FALL])
        assert alarms(ev)[:1] == [pytest.approx(T_ALARM, abs=0.07)]


def test_known_gap_a_rider_still_since_the_lock_loses_it_to_a_moving_person():
    # A rider who has not moved at all since the lock (footage that starts
    # with the rider already still in the image) looks like an inset or a
    # seated passenger. A moving rider-sized person takes the lock and the
    # fall is missed. Pinned so a change here is seen.
    frames = script(N, (2, 0, FALL + 4, lambda i: shrink(got_up_then_still(60 + i), i, FALL)),
                    (1, 5, N, passenger_shifting))
    ev, _ = run(DEFAULT, frames)
    assert alarms(ev)[:1] == [pytest.approx(T_ALARM, abs=0.07)]
    ev, steps = run(NEXT, frames)
    assert steps[FALL].locked_id == 1 and alarms(ev) == []
