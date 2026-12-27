"""Session lifecycle options of the dwell machine, the rider lock and the
session: riding evidence for arming and its scopes, the frame-edge gate and
its scope, the post-fall height reference, and the RECOVERY re-arm rule. All
are off by default.

A phase is (duration_s, box), where box is a dict of the primary box's
height fraction `h`, aspect `a` (height / width) and optional edge positions,
or None for "no rider box".
"""

import pytest

from wakesurf_fall_detection import (
    AbsenceDwellMachine,
    Detection,
    DetectionSession,
    DwellConfig,
    FrameFeatures,
    RiderState,
    SessionSettings,
)
from wakesurf_fall_detection.features import FeatureExtractor, edge_cut, upright
from wakesurf_fall_detection.tracker import RiderSelector, Track

UP = dict(h=0.30, a=2.0)  # a rider standing on the board, seen along the wake
SQUAT = dict(h=0.30, a=0.7)  # head and shoulders, or a box seen side-on
GONE = None

LIFE = dict(ride_evidence_s=0.5, ride_evidence_scope="after_fall", edge_margin=0.02,
            rearm_on_clear=True)
# The lifecycle settings of configs/stages/dwell_v2.yaml and later stages.
CAL = dict(ride_evidence_s=0.5, ride_evidence_scope="after_fall_calibrated", edge_margin=0.02,
           edge_arm_scope="evidence", recovery_height_gate=False, post_fall_arm_gate=False,
           rearm_on_clear=True)
SIDE = dict(h=0.25, a=0.8)  # a rider filmed side-on: never taller than wide


def feats(t, box):
    if box is None:
        return FrameFeatures(t=t, track_present=False)
    h = box["h"]
    bottom = box.get("bottom", 0.6)
    return FrameFeatures(
        t=t,
        track_present=True,
        box_height_frac=h,
        box_aspect=box["a"],
        box_bottom_frac=bottom,
        box_top_frac=bottom - h,
        box_left_frac=box.get("left", 0.4),
        box_right_frac=box.get("right", 0.5),
    )


def run(machine, phases, fps=15.0, stride=1):
    events, frame = [], 0
    for duration, box in phases:
        for _ in range(round(duration * fps)):
            if frame % stride == 0:
                events.extend(machine.update(feats(frame / fps, box)))
            frame += 1
    return events


def kinds(events):
    return [e.kind for e in events]


def after(events, kind):
    """Event kinds after the first event of `kind`."""
    t = next(e.t for e in events if e.kind == kind)
    return [e.kind for e in events if e.t > t]


def machine(warm=False, **kw):
    return AbsenceDwellMachine(DwellConfig(**kw), warm=warm)


# --- defaults ---


def test_lifecycle_options_are_off_by_default():
    c = DwellConfig()
    assert c.ride_evidence_s == 0.0 and c.edge_margin == 0.0
    assert c.recovery_height_gate is True and c.ride_evidence_scope == "always"
    s = SessionSettings.from_config({})
    assert s.elect_min_aspect == 0.0 and s.elect_edge_margin == 0.0


def test_box_shape_and_edges_change_nothing_while_off():
    phases = [(2.0, SQUAT), (1.0, GONE), (3.0, dict(h=0.3, a=0.5, bottom=0.999, right=1.0)),
              (1.0, GONE)]
    ref = run(machine(), [(2.0, dict(h=0.3, a=2.0)), (1.0, GONE), (3.0, UP), (1.0, GONE)])
    got = run(machine(), phases)
    assert [(e.kind, round(e.t, 6)) for e in got] == [(e.kind, round(e.t, 6)) for e in ref]


def test_bad_evidence_scope_raises():
    with pytest.raises(ValueError, match="ride_evidence_scope"):
        DwellConfig(ride_evidence_scope="sometimes")


# --- riding evidence ---


def test_scope_always_a_squat_box_never_arms():
    events = run(machine(ride_evidence_s=0.5), [(5.0, SQUAT), (5.0, GONE)])
    assert kinds(events) == ["run_started", "start_abandoned"]


@pytest.mark.parametrize("need,expect", [(0.5, 0.8), (1.2, 1.2)])
def test_scope_always_an_upright_box_arms_after_arm_s_and_the_evidence(need, expect):
    events = run(machine(ride_evidence_s=need), [(3.0, UP)])
    armed = next(e for e in events if e.kind == "riding_started")
    assert abs(armed.t - expect) <= 1 / 15 + 1e-9


def test_scope_always_warm_first_arming_needs_no_evidence():
    ref = run(machine(warm=True), [(1.0, SQUAT)])
    got = run(machine(warm=True, ride_evidence_s=0.5), [(1.0, SQUAT)])
    armed = next(e for e in got if e.kind == "riding_started")
    assert armed.t == next(e for e in ref if e.kind == "riding_started").t
    assert armed.t < 0.5  # warm_arm_s, not the evidence


def test_scope_after_fall_cold_start_arms_as_before():
    ref = run(machine(), [(2.0, SQUAT), (1.0, GONE)])
    got = run(machine(**LIFE), [(2.0, SQUAT), (1.0, GONE)])
    assert kinds(got) == kinds(ref) and "rider_down" in kinds(got)


@pytest.mark.parametrize("scope", ["after_fall", "after_rider_fall", "after_fall_calibrated"])
@pytest.mark.parametrize("fps,stride", [(15, 1), (30, 1), (30, 2), (60, 3)])
def test_after_a_fall_a_swimmer_cannot_rearm_but_a_new_rider_can(fps, stride, scope):
    m = machine(**{**LIFE, "ride_evidence_scope": scope}, recovery_height_gate=False,
                post_fall_arm_gate=False)
    events = run(
        m,
        [
            (3.0, UP),
            (1.0, GONE),  # fall: alert
            (5.0, SQUAT),  # swimmer at rider height: no riding evidence
            (2.0, UP),  # back up on the board: a new ride
            (1.0, GONE),  # second fall
        ],
        fps=fps,
        stride=stride,
    )
    assert kinds(events).count("rider_down") == 2
    rest = after(events, "rider_down")
    assert rest[0] == "recovery_started" and rest[1] == "riding_started"
    rearm = [e for e in events if e.kind == "riding_started"][1]
    # only once the upright box gave 0.5 s of evidence (its first frame is
    # credited with the interval before it, as arming runs are)
    assert rearm.t >= 9.0 + 0.5 - stride / fps - 1e-9


def test_evidence_from_before_the_fall_does_not_rearm():
    """A rider who sits back and is dragged stays boxed through the fall: the
    upright frames before it must not re-arm the machine after the alert."""
    m = machine(**LIFE, recovery_height_gate=False, collapse_cue="full")
    events = run(m, [(3.0, UP), (6.0, dict(h=0.10, a=0.6))])
    assert kinds(events).count("rider_down") == 1
    assert "riding_started" not in after(events, "rider_down")
    assert m.state == RiderState.RECOVERY


# --- frame edges ---


def test_a_box_cut_by_the_bottom_edge_cannot_arm():
    on_platform = dict(h=0.5, a=2.0, bottom=0.995)
    assert "riding_started" not in kinds(run(machine(edge_margin=0.02), [(3.0, on_platform)]))
    assert "riding_started" in kinds(run(machine(), [(3.0, on_platform)]))


@pytest.mark.parametrize("cut", [dict(right=0.995), dict(left=0.005)])
def test_a_box_cut_by_a_side_edge_is_not_riding_evidence(cut):
    """A side cut narrows the box, so a cut squat swimmer could look upright."""
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False)
    events = run(m, [(3.0, UP), (1.0, GONE), (3.0, {**UP, **cut})])
    assert "riding_started" not in after(events, "rider_down")
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False)
    events = run(m, [(3.0, UP), (1.0, GONE), (3.0, UP)])
    assert "riding_started" in after(events, "rider_down")


def test_an_upright_box_cut_at_the_top_is_riding_evidence():
    """bottom=0.31 with h=0.30 puts the top edge at 0.01. A top cut only
    shortens the box, so a box that still looks upright is upright."""
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False)
    events = run(m, [(3.0, UP), (1.0, GONE), (3.0, {**UP, "bottom": 0.31})])
    assert "riding_started" in after(events, "rider_down")


def test_edge_arm_scope_evidence_lets_a_close_up_rider_arm_on_a_cold_start():
    close_up = dict(h=0.8, a=2.0, bottom=0.995)  # feet and board cut by the frame bottom
    phases = [(3.0, close_up), (1.0, GONE)]
    assert "riding_started" not in kinds(run(machine(**{**CAL, "edge_arm_scope": "always"}),
                                             phases))
    got = run(machine(**CAL), phases)
    assert kinds(got) == kinds(run(machine(), phases)) and "rider_down" in kinds(got)


def test_after_a_calibrating_fall_a_bottom_cut_box_cannot_arm():
    on_platform = dict(h=0.5, a=2.0, bottom=0.995)
    events = run(machine(**CAL), [(3.0, UP), (1.0, GONE), (5.0, on_platform)])
    assert "riding_started" not in after(events, "rider_down")
    # 0.6 s uncut is enough evidence, but the box that arms must not be cut
    # either: a person stepping onto the swim platform does not arm.
    steps_down = [(3.0, UP), (1.0, GONE), (0.6, UP), (1.0, on_platform)]
    assert "riding_started" not in after(run(machine(**CAL), steps_down), "rider_down")
    assert "riding_started" in after(run(machine(**CAL), [*steps_down[:3], (1.0, UP)]),
                                     "rider_down")


def test_edge_helpers():
    assert edge_cut(0.02, bottom=0.99) and edge_cut(0.02, left=0.01) and edge_cut(0.02, top=0.0)
    assert edge_cut(0.02, right=0.985)
    assert not edge_cut(0.02, bottom=0.97, top=0.5, left=0.3, right=0.6)
    assert not edge_cut(0.0, bottom=1.0)
    assert upright(1.5, 1.2) and not upright(1.0, 1.2) and not upright(None, 1.2)
    assert upright(None, 0.0)


# --- evidence bookkeeping ---


def _run_with_gap(m, before, gap_s, after_phases, fps=15.0):
    """`before` phases, then no processed frame for gap_s, then `after_phases`."""
    events = run(m, before, fps=fps)
    t0 = sum(d for d, _ in before) + gap_s
    frame = 0
    for duration, box in after_phases:
        for _ in range(round(duration * fps)):
            events.extend(m.update(feats(t0 + frame / fps, box)))
            frame += 1
    return events


def test_one_frame_after_a_processing_gap_is_not_evidence():
    """Each evidence frame is credited at most twice the usual interval, so the
    first frame after a 1 s gap in processing cannot stand in for the gap."""
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False)
    events = _run_with_gap(m, [(3.0, UP), (1.0, GONE), (2.0, SQUAT)], 1.0,
                           [(1 / 15, UP), (1.0, SQUAT)])
    assert "riding_started" not in after(events, "rider_down")


def test_evidence_from_an_earlier_presence_run_does_not_count():
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False)
    # 0.6 s upright (below arm_s), a 0.5 s gap that restarts the arming run,
    # then a squat box: the upright frames are inside ride_window_s but belong
    # to the earlier run.
    events = run(m, [(3.0, UP), (1.0, GONE), (0.6, UP), (0.5, GONE), (1.5, SQUAT)])
    assert "riding_started" not in after(events, "rider_down")


def test_evidence_older_than_the_ride_window_does_not_count():
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False,
                arm_s=1.5, ride_window_s=1.0)
    # One presence run: 0.6 s upright, then squat. When the run reaches arm_s
    # the upright frames are more than ride_window_s old.
    events = run(m, [(3.0, UP), (1.0, GONE), (0.6, UP), (2.0, SQUAT)])
    assert "riding_started" not in after(events, "rider_down")
    m = machine(**LIFE, recovery_height_gate=False, post_fall_arm_gate=False,
                arm_s=1.5, ride_window_s=2.0)
    events = run(m, [(3.0, UP), (1.0, GONE), (0.6, UP), (2.0, SQUAT)])
    assert "riding_started" in after(events, "rider_down")


# --- evidence scopes over a session ---


def test_calibrated_scope_never_locks_out_a_camera_that_shows_no_upright_rider():
    """Side-on riders never give riding evidence. after_fall then locks out
    every ride after the first alert. after_fall_calibrated never turns on."""
    phases = [(10.0, SIDE), (8.0, GONE), (10.0, SIDE), (5.0, GONE), (10.0, SIDE), (5.0, GONE)]
    assert kinds(run(machine(**{**CAL, "ride_evidence_scope": "after_fall"}),
                     phases)).count("rider_down") == 1
    assert kinds(run(machine(**CAL), phases)).count("rider_down") == 3
    assert kinds(run(machine(**{**CAL, "ride_evidence_scope": "after_rider_fall"}),
                     phases)).count("rider_down") == 3


def test_a_side_on_false_alarm_does_not_lock_out_the_rest_of_the_ride():
    phases = [(10.0, SIDE), (0.9, GONE), (10.0, SIDE), (5.0, GONE)]
    events = run(machine(**CAL), phases)
    assert [round(e.t, 1) for e in events if e.kind == "rider_down"][-1] >= 21.0


def test_once_calibrated_an_alert_on_a_squat_box_still_needs_evidence():
    """An upright rider's fall calibrates the session. A later alert on a box
    with no riding evidence (a crouched rider, or someone in the water) keeps
    the requirement on in after_fall_calibrated, so a swimmer cannot re-arm
    and alarm again. after_rider_fall lets it through."""
    phases = [(3.0, UP), (1.0, GONE), (2.0, UP), (3.0, SQUAT), (1.0, GONE), (5.0, SQUAT),
              (1.0, GONE)]
    assert kinds(run(machine(**CAL), phases)).count("rider_down") == 2
    assert kinds(run(machine(**{**CAL, "ride_evidence_scope": "after_rider_fall"}),
                     phases)).count("rider_down") == 3


def test_a_fall_of_a_bottom_cut_box_does_not_calibrate():
    """A close-up rider (or a person on the swim platform) cut by the frame
    bottom gives no riding evidence, so their alert does not turn on the
    requirement, and the next arming needs none."""
    close_up = dict(h=0.8, a=2.0, bottom=0.995)
    events = run(machine(**CAL), [(3.0, close_up), (1.0, GONE), (3.0, close_up), (1.0, GONE)])
    assert kinds(events).count("rider_down") == 2


def test_bad_edge_arm_scope_raises():
    with pytest.raises(ValueError, match="edge_arm_scope"):
        DwellConfig(edge_arm_scope="never")


# --- the post-fall height reference ---


def test_an_alert_on_someone_who_never_looked_like_a_rider_sets_no_height_bar():
    """A big squat box (a person close to the camera) arms on a cold start and
    alarms when it leaves. Its height must not lock out the next, smaller
    rider, as it did with the original gate."""
    near_camera = dict(h=0.8, a=0.9)
    small_rider = dict(h=0.3, a=2.0)  # below 0.6 x 0.8
    phases = [(3.0, near_camera), (1.0, GONE), (3.0, small_rider), (1.0, GONE)]
    old = run(machine(), phases)
    assert kinds(old).count("rider_down") == 1  # the original gate: the rider never arms
    new = run(machine(**LIFE), phases)
    assert kinds(new).count("rider_down") == 2
    assert "riding_started" in after(new, "rider_down")


def test_a_real_riders_height_still_gates_the_rearm():
    tall = dict(h=0.5, a=2.0)
    small_upright = dict(h=0.2, a=2.0)  # below 0.6 x 0.5: a distant person
    events = run(machine(**LIFE), [(3.0, tall), (1.0, GONE), (3.0, small_upright)])
    assert "riding_started" not in after(events, "rider_down")


def test_recovery_height_gate_off_rearms_a_smaller_upright_rider():
    tall, small = dict(h=0.5, a=2.0), dict(h=0.2, a=2.0)
    on = run(machine(**LIFE), [(3.0, tall), (1.0, GONE), (2.0, small)])
    assert "riding_started" not in after(on, "rider_down")
    off = run(machine(**LIFE, recovery_height_gate=False), [(3.0, tall), (1.0, GONE), (2.0, small)])
    rest = [e for e in off if e.t > 3.0 and e.kind == "riding_started"]
    assert rest and rest[0].state_from == RiderState.RECOVERY


# --- rider-like election (age lock) ---


def _track(tid, box):
    return Track(track_id=tid, xyxy=box, cls="person", conf=0.9)


SQUAT_BOX = (10.0, 50.0, 30.0, 64.0)  # 20 wide, 14 tall
UP_BOX = (60.0, 30.0, 70.0, 60.0)  # 10 wide, 30 tall
PLATFORM_BOX = (40.0, 50.0, 55.0, 100.0)  # upright, bottom at the frame edge


def _elect(sel, frames, fps=15):
    locked = []
    for i in range(frames):
        t = i / fps
        tracks = [_track(1, SQUAT_BOX), _track(3, PLATFORM_BOX)]
        if t >= 0.3:
            tracks.append(_track(2, UP_BOX))
        sel.select(tracks, t, riding=False)
        locked.append(sel.locked_id)
    return locked


def test_age_lock_elects_the_oldest_track_by_default():
    sel = RiderSelector(policy="age", lock_after_s=0.5, frame_size=(100.0, 100.0))
    assert next(x for x in _elect(sel, 30) if x is not None) in (1, 3)


def test_rider_like_election_skips_squat_and_edge_cut_tracks():
    sel = RiderSelector(policy="age", lock_after_s=0.5, frame_size=(100.0, 100.0),
                        elect_min_aspect=1.2, elect_edge_margin=0.02)
    locked = _elect(sel, 30)
    first = next(i for i, x in enumerate(locked) if x is not None)
    assert locked[first] == 2
    assert abs(first / 15 - 0.8) <= 1 / 15 + 1e-9  # 0.5 s of upright time after t = 0.3


# --- features and session wiring ---


def test_feature_edges():
    fx = FeatureExtractor(fps=15, frame_height=100.0, frame_width=200.0)
    f = fx.update(0.0, [], (20.0, 10.0, 60.0, 90.0))
    assert (f.box_left_frac, f.box_top_frac, f.box_right_frac, f.box_bottom_frac) == (
        0.1, 0.1, 0.3, 0.9)
    f = FeatureExtractor(fps=15, frame_height=100.0).update(0.0, [], (20.0, 10.0, 60.0, 90.0))
    assert f.box_left_frac is None and f.box_bottom_frac == 0.9
    assert FeatureExtractor(fps=15, frame_height=100.0).update(0.0, [], None).box_bottom_frac is None


def test_session_passes_the_lifecycle_settings_through():
    s = SessionSettings.from_config({
        "tracker": {"kind": "simple"},
        "decision": {"logic": "dwell"},
        "rider_lock": {"policy": "age", "elect_min_aspect": 1.2, "elect_edge_margin": 0.03},
        "dwell": {"ride_evidence_s": 0.5, "ride_evidence_scope": "after_fall"},
    })
    sess = DetectionSession(s, fps=15, frame_height=72, frame_width=96)
    assert sess.selector.elect_min_aspect == 1.2 and sess.selector.elect_edge_margin == 0.03
    assert sess.machine.cfg.ride_evidence_scope == "after_fall"
    st = sess.step(0.0, [Detection(xyxy=(10.0, 10.0, 20.0, 40.0), conf=0.9, cls="person")])
    assert st.features.box_bottom_frac is None  # nobody elected yet
    with pytest.raises(ValueError):
        SessionSettings.from_config({"rider_lock": {"elect_min_aspect": "tall"}})


def test_session_gives_the_side_edges_with_a_frame_width():
    s = SessionSettings.from_config({"tracker": {"kind": "simple"}, "decision": {"logic": "dwell"},
                                     "rider_lock": {"policy": "age"}})
    sess = DetectionSession(s, fps=15, frame_height=72, frame_width=96)
    for i in range(30):
        st = sess.step(i / 15, [Detection(xyxy=(12.0, 18.0, 36.0, 54.0), conf=0.9, cls="person")])
    f = st.features
    assert f.track_present
    assert f.box_left_frac == pytest.approx(0.125) and f.box_right_frac == pytest.approx(0.375)
    assert f.box_top_frac == pytest.approx(0.25) and f.box_bottom_frac == pytest.approx(0.75)


def test_replay_accepts_the_new_keys():
    from wakesurf_fall_detection.evalkit.replay import check_override

    assert check_override("rider_lock.elect_edge_margin", 0, {}) == 0.0
    assert check_override("dwell.ride_evidence_scope", "after_fall", {}) == "after_fall"
    assert check_override("dwell.recovery_height_gate", False, {}) is False
    assert check_override("dwell.edge_arm_scope", "evidence", {}) == "evidence"
    with pytest.raises(ValueError):
        check_override("dwell.edge_margin", "wide", {})
