"""EvidenceMachine and decision.logic "evidence": alert when somebody has stopped riding for a moment.
Who is who in the picture is tested in test_watch.py.

A phase is (duration_s, riding probability). Timing assertions allow one frame either way.
"""

import random

import pytest

from wakesurf_fall_detection import Detection, DetectionSession, FrameFeatures, RiderState, SessionSettings
from wakesurf_fall_detection.evidence import MAX_FRAME_S, Clock, EvidenceConfig, EvidenceMachine


def run(machine, phases, fps=30.0, t0=0.0):
    events, i = [], 0
    for duration, p in phases:
        for _ in range(round(duration * fps)):
            events.extend(machine.update(FrameFeatures(t=t0 + i / fps, riding=p)))
            i += 1
    return events


def kinds(events):
    return [e.kind for e in events]


def times(events, kind):
    return [e.t for e in events if e.kind == kind]


@pytest.mark.parametrize("fps", [10, 15, 30, 60])
def test_fall_alerts_on_schedule_at_any_frame_rate(fps):
    m = EvidenceMachine()
    ev = run(m, [(3.0, 1.0), (3.0, 0.0)], fps=fps)
    assert kinds(ev) == ["run_started", "riding_started", "fall_suspected", "rider_down", "recovery_started"]
    # The first frame without a rider counts for the time since the last one with one.
    assert times(ev, "fall_suspected")[0] == pytest.approx(3.0 + 0.2, abs=1 / fps + 1e-6)
    assert times(ev, "rider_down")[0] == pytest.approx(3.0 + 0.7, abs=1 / fps + 1e-6)
    down = next(e for e in ev if e.kind == "rider_down")
    assert down.meta["since"] == pytest.approx(3.0, abs=1e-6)


def test_one_fall_alarms_once_and_a_swimmer_never_does():
    m = EvidenceMachine()
    ev = run(m, [(3.0, 0.97), (20.0, 0.1)])
    assert kinds(ev).count("rider_down") == 1
    assert m.state == RiderState.IDLE
    assert run(EvidenceMachine(), [(60.0, 0.3)]) == []
    # One frame that takes the swimmer for a rider does not arm the clock with the ride before the fall.
    ev = run(EvidenceMachine(), [(3.0, 0.97), (0.8, 0.0), (0.1, 0.97), (5.0, 0.0)])
    assert kinds(ev).count("rider_down") == 1


def test_next_ride_arms_again():
    m = EvidenceMachine()
    ev = run(m, [(3.0, 1.0), (4.0, 0.0), (3.0, 1.0), (4.0, 0.0)])
    assert len(times(ev, "rider_down")) == 2 and len(times(ev, "riding_started")) == 2


def test_arming_needs_enough_clear_riding():
    assert "riding_started" not in kinds(run(EvidenceMachine(), [(0.6, 1.0), (5.0, 0.0)]))
    # Seen on and off: 0.8 s in total within 2 s is enough.
    ev = run(EvidenceMachine(), [(0.3, 1.0), (0.2, 0.0)] * 4)
    assert "riding_started" in kinds(ev)
    # ... but not spread over a longer time.
    assert "riding_started" not in kinds(run(EvidenceMachine(), [(0.3, 1.0), (1.5, 0.0)] * 6))
    # Doubtful probabilities never arm.
    assert "riding_started" not in kinds(run(EvidenceMachine(), [(10.0, 0.55)]))


def test_warm_start_arms_sooner():
    ev = run(EvidenceMachine(warm=True), [(0.4, 1.0), (1.0, 0.0)])
    assert "rider_down" in kinds(ev)
    assert "rider_down" not in kinds(run(EvidenceMachine(), [(0.4, 1.0), (1.0, 0.0)]))
    # With nobody riding for 4 s it was no start mid-ride after all.
    m = EvidenceMachine(warm=True)
    ev = run(m, [(4.2, 0.0), (0.5, 1.0), (5.0, 0.0)])
    assert kinds(ev) == ["start_abandoned", "run_started", "start_abandoned"]
    assert times(ev, "start_abandoned")[0] == pytest.approx(4.0, abs=0.07)


def test_short_gaps_heal():
    m = EvidenceMachine()
    ev = run(m, [(2.0, 1.0)] + [(0.5, 0.0), (0.5, 1.0)] * 20)
    assert "rider_down" not in kinds(ev)
    assert kinds(ev).count("fall_suspected") == kinds(ev).count("suspicion_cleared") == 20


def test_gaps_that_do_not_heal_alert():
    # 0.4 s without a rider for every 0.1 s with one: nobody is riding most of the time.
    ev = run(EvidenceMachine(), [(2.0, 1.0)] + [(0.4, 0.0), (0.1, 1.0)] * 10)
    assert "rider_down" in kinds(ev)


def test_probability_scales_the_evidence():
    ev = run(EvidenceMachine(), [(2.0, 1.0), (5.0, 0.5)])  # at accept: no evidence either way
    assert "fall_suspected" not in kinds(ev)
    ev = run(EvidenceMachine(), [(2.0, 1.0), (5.0, 0.25)])  # half speed
    assert times(ev, "rider_down")[0] == pytest.approx(2.0 + 1.4, abs=0.07)


def test_the_doubt_that_raised_the_alarm_can_be_read_on_that_frame():
    m = EvidenceMachine()
    run(m, [(3.0, 1.0)])
    i = 0
    while m.state != RiderState.RIDER_DOWN:
        i += 1
        m.update(FrameFeatures(t=3.0 + i / 30, riding=0.0))
    assert m.doubt == pytest.approx(0.7, abs=1 / 30 + 1e-6) and m.alert_at == 0.7
    m.update(FrameFeatures(t=3.0 + (i + 1) / 30, riding=0.0))
    assert m.doubt == 0.0


def test_no_alert_on_a_frame_that_shows_a_rider():
    cfg = EvidenceConfig(heal_rate=0.01)
    ev = run(EvidenceMachine(cfg), [(2.0, 1.0), (0.65, 0.0), (3.0, 0.9)])
    assert "rider_down" not in kinds(ev)


def test_a_broken_probability_counts_as_nobody():
    m = EvidenceMachine(EvidenceConfig())
    events = [e for i in range(6 * FPS) for e in m.update(FrameFeatures(t=i / FPS, riding=0.98 if i < 3 * FPS else float("nan")))]
    assert [round(e.t, 1) for e in events if e.kind == "rider_down"] == [pytest.approx(3.7, abs=0.1)]


def test_stalled_camera_cannot_raise_the_alarm_by_itself():
    m = EvidenceMachine()
    run(m, [(3.0, 1.0)])
    ev = m.update(FrameFeatures(t=9.0, riding=0.0))  # 6 s without a frame
    assert "rider_down" not in kinds(ev) and m.doubt == pytest.approx(MAX_FRAME_S)
    assert m.update(FrameFeatures(t=9.0, riding=0.0)) == []  # the same time twice counts for nothing
    m.update(FrameFeatures(t=8.0, riding=0.0))  # nor does a clock that steps back
    assert m.doubt == pytest.approx(MAX_FRAME_S)
    assert MAX_FRAME_S < EvidenceConfig().alert_s


@pytest.mark.parametrize("fps", [1.5, 2, 3, 5, 15])
def test_one_empty_frame_after_a_stall_is_not_a_fall(fps):
    m = EvidenceMachine()
    ev = run(m, [(12.0, 1.0)], fps=fps)
    ev += run(m, [(1 / fps, 0.0), (6.0, 1.0)], fps=fps, t0=60.0)
    assert "riding_started" in kinds(ev) and "rider_down" not in kinds(ev)


def test_frames_that_arrive_in_bursts_count_in_full():
    # A network camera that hands over 15 fps in one packet every 0.5 s, processed at 15 ms a frame.
    def burst(t0, seconds, p):
        return [(t0 + k * 0.5 + i * 0.015, p) for k in range(round(seconds / 0.5)) for i in range(7)]

    m = EvidenceMachine()
    ev = [e for t, p in burst(0.0, 4.0, 1.0) + burst(4.0, 4.0, 0.0)
          for e in m.update(FrameFeatures(t=t, riding=p))]
    assert times(ev, "riding_started") and times(ev, "riding_started")[0] < 2.0
    assert times(ev, "rider_down") and times(ev, "rider_down")[0] < 4.0 + 1.6


@pytest.mark.parametrize("fps", [2, 3, 5])
def test_fall_alerts_in_time_when_the_frame_rate_collapses_with_it(fps):
    m = EvidenceMachine()
    run(m, [(5.0, 1.0)], fps=30)
    ev = run(m, [(6.0, 0.0)], fps=fps, t0=5.0 + 1 / fps)
    assert times(ev, "rider_down")[0] - 5.0 <= 1.5 + 1e-6


def test_one_frame_a_second_is_enough_for_a_late_alarm():
    ev = run(EvidenceMachine(), [(6, 1.0), (4, 0.0)], fps=1.0)
    assert times(ev, "rider_down") == [6.0]  # the first frame without a rider, up to 1 s after the fall


def test_states_clear_with_nobody_riding():
    m = EvidenceMachine()
    ev = run(m, [(0.2, 1.0), (5.0, 0.0)])
    assert kinds(ev) == ["run_started", "start_abandoned"]
    assert times(ev, "start_abandoned")[0] == pytest.approx(0.2 + 4.0, abs=0.07)
    ev = run(EvidenceMachine(), [(3.0, 1.0), (8.0, 0.0)])
    assert times(ev, "recovery_complete")[0] == pytest.approx(3.0 + 6.0, abs=0.07)


def test_doubt_matches_a_direct_sum():
    rng = random.Random(4)
    for _ in range(20):
        cfg = EvidenceConfig(accept=rng.choice([0.3, 0.5, 0.7]), arm_p=0.7, heal_rate=rng.uniform(0.5, 4),
                             alert_s=50.0, edge_alert_s=50.0)
        m = EvidenceMachine(cfg)
        run(m, [(3.0, 1.0)])
        want = 0.0
        for i in range(300):
            p = rng.random()
            m.update(FrameFeatures(t=3.0 + i / 30, riding=p))
            up = (cfg.accept - p) / cfg.accept
            want = max(0.0, want + (up if up > 0 else -cfg.heal_rate * (p - cfg.accept) / (1 - cfg.accept)) / 30)
            assert m.doubt == pytest.approx(want, abs=1e-6)


def edge_run(gap, away_s, **cfg):
    """Riding with the last box `gap` from the edge, then nobody for away_s, then riding again."""
    m, events, i = EvidenceMachine(EvidenceConfig(**cfg)), [], 0
    for seconds, p, g in ((3.0, 1.0, 0.2), (0.2, 1.0, gap), (away_s, 0.0, None), (2.0, 1.0, 0.0)):
        for _ in range(round(seconds * 30)):
            events += m.update(FrameFeatures(t=i / 30, riding=p, edge_gap=g))
            i += 1
    return events


def test_rider_who_swings_out_of_the_picture_gets_more_time():
    assert "rider_down" not in kinds(edge_run(0.0, 1.5))  # back in time
    ev = edge_run(0.0, 4.0)  # not back: still an alert
    down = next(e for e in ev if e.kind == "rider_down")
    assert down.t == pytest.approx(3.2 + 2.0, abs=0.07) and down.meta["reason"] == "last seen riding at the edge of the picture"
    ev = edge_run(0.05, 1.5)  # last seen well inside: the usual alert
    down = next(e for e in ev if e.kind == "rider_down")
    assert down.t == pytest.approx(3.2 + 0.7, abs=0.07) and down.meta["reason"] == "stopped riding"
    assert "rider_down" in kinds(edge_run(0.0, 1.5, edge_margin=0.0))  # the rule off


def test_whoever_has_used_up_most_of_their_time_is_the_most_urgent():
    out, down, idle = Clock(), Clock(), Clock()
    out.armed = down.armed = out.at_edge = True
    out.doubt, down.doubt, idle.doubt = 1.0, 0.5, 5.0  # of 2.0 s and of 0.7 s, and nobody watches the third
    m = EvidenceMachine()
    assert m.urgent([out, down, idle]) is down and m.urgent([idle]) is None


@pytest.mark.parametrize("bad", [
    {"edge_alert_s": 0.5}, {"edge_margin": 0.5}, {"edge_margin": -0.1},
    {"accept": 0.0}, {"accept": 1.0}, {"arm_p": 1.0}, {"alert_s": 0.0}, {"heal_rate": -1.0},
    {"suspect_s": 0.8}, {"arm_s": 3.0}, {"nope": 1}, {"follow_dist": 0.0}, {"follow_rate": -1.0},
    {"second_p": 1.0}, {"second_p": 0.5}, {"steady_s": 0.0},
    {"accept": 0.7}, {"warm_arm_s": 2.5},  # these two would switch the alarm off
])
def test_bad_config_fails(bad):
    with pytest.raises(ValueError):
        EvidenceConfig.from_dict(bad)


# ------------------------------------------------------------------ in a session

H, W, FPS = 720, 1280, 15
RIDER, CREW, SWIMMER = (600.0, 200.0, 700.0, 400.0), (100.0, 400.0, 260.0, 720.0), (620.0, 300.0, 660.0, 330.0)


def person(box, rider, conf=0.8):
    return Detection(xyxy=box, conf=conf, cls="person", rider=rider)


def session(roi=None, fps=None, **cfg):
    s = SessionSettings.from_config({"decision": {"logic": "evidence"}, **cfg})
    return DetectionSession(s, fps=fps or FPS, frame_height=H, frame_width=W, roi=roi)


def play(sess, phases, fps=None):
    out, i, fps = [], 0, fps or FPS
    for duration, dets in phases:
        for _ in range(round(duration * fps)):
            out.append(sess.step(i / fps, dets))
            i += 1
    return out


def test_session_alerts_although_the_crew_and_the_swimmer_are_boxed():
    crew = person(CREW, 0.03, conf=0.95)
    steps = play(session(), [(3, [crew, person(RIDER, 0.98)]), (3, [crew, person(SWIMMER, 0.02)])])
    down = [e.t for s in steps for e in s.events if e.kind == "rider_down"]
    assert down == [pytest.approx(3.0 + 0.7, abs=0.08)]
    assert steps[20].primary.xyxy == RIDER and steps[20].primary.rider == 0.98
    assert steps[20].locked_id == steps[20].primary.track_id
    assert [t.xyxy for t in steps[20].tracks] == [RIDER, CREW]
    assert steps[60].primary is None and steps[60].features.riding == 0.02
    assert len({t.track_id for t in steps[20].tracks}) == 2


def test_session_uses_weak_boxes_down_to_min_conf():
    sess = session()
    assert sess.settings.weak_floor == 0.1
    ride = person(RIDER, 0.98)
    for i in range(45):
        sess.step(i / FPS, [ride])
    weak = [person(RIDER, 0.98, conf=0.12)]
    for i in range(45, 90):
        st = sess.step(i / FPS, [], weak=weak)
    assert st.state == RiderState.RIDING and st.primary.conf == 0.12
    too_weak = [person(RIDER, 0.98, conf=0.08)]
    kinds_ = [e.kind for i in range(90, 120) for e in sess.step(i / FPS, [], weak=too_weak).events]
    assert "rider_down" in kinds_


def test_session_needs_the_probabilities():
    with pytest.raises(ValueError, match="rider check's probability"):
        session().step(0.0, [Detection(xyxy=RIDER, conf=0.9, cls="person")])
    session().step(0.0, [Detection(xyxy=RIDER, conf=0.9, cls="surfboard")])  # boards have none


def test_session_ignores_people_outside_the_roi():
    steps = play(session(roi=(500.0, 100.0, 900.0, 700.0)), [(3, [person((0.0, 0.0, 90.0, 200.0), 0.99)])])
    assert steps[-1].state == RiderState.IDLE and steps[-1].features.riding == 0.0


@pytest.mark.parametrize("box, roi, gap", [
    ((0.0, 200.0, 60.0, 400.0), None, 0.0),  # cut off by the left edge
    ((1220.0, 200.0, 1280.0, 400.0), None, 0.0),  # right edge
    ((600.0, 0.0, 660.0, 100.0), None, 0.0),  # top edge
    ((128.0, 360.0, 200.0, 500.0), None, 0.1),
    ((500.0, 200.0, 560.0, 400.0), (500.0, 100.0, 900.0, 700.0), 0.0),  # the ROI's own edge
])
def test_session_measures_the_gap_to_the_edge(box, roi, gap):
    st = session(roi=roi).step(0.0, [person(box, 0.9)])
    assert st.features.edge_gap == pytest.approx(gap)


def test_somebody_with_two_boxes_is_as_near_to_the_edge_as_the_nearer_one():
    st = session().step(0.0, [person((128.0, 200.0, 328.0, 600.0), 0.9), person((0.0, 200.0, 328.0, 600.0), 0.8)])
    assert st.features.edge_gap == 0.0


def test_a_rider_cut_off_by_the_roi_is_watched_like_one_cut_off_by_the_picture():
    rider, armed = person((600.0, 300.0, 700.0, 500.0), 0.97), {}
    for roi in ((0.0, 0.0, 1280.0, 500.0), (0.0, 0.0, 1280.0, 700.0)):
        steps = play(session(roi=roi), [(5, [rider])])
        armed[roi[3]] = next(i / FPS for i, s in enumerate(steps) if s.state == RiderState.RIDING)
    assert armed[700.0] == pytest.approx(0.8, abs=0.1) and armed[500.0] == pytest.approx(3.8, abs=0.2)


def test_gap_is_unknown_without_a_rider_or_a_frame_width():
    assert session().step(0.0, [person(RIDER, 0.2)]).features.edge_gap is None
    s = SessionSettings.from_config({"decision": {"logic": "evidence"}})
    st = DetectionSession(s, fps=FPS, frame_height=H).step(0.0, [person(RIDER, 0.9)])
    assert st.features.edge_gap is None


def test_lock_options_of_the_default_config_are_ignored():
    lock = {"policy": "age", "challenge": True, "relock": True}
    s = SessionSettings.from_config({"decision": {"logic": "evidence"}, "rider_lock": lock})
    assert s.logic == "evidence"
