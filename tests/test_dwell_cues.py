"""Shape cues for a fallen rider who stays boxed (drop, aspect, collapse, and the
shrink cue's early route) and the arming credit, in AbsenceDwellMachine. All are
off by default. Phases are (duration_s, height fraction or None, aspect)."""

import pytest

from wakesurf_fall_detection import (
    AbsenceDwellMachine,
    Detection,
    DetectionSession,
    DwellConfig,
    FrameFeatures,
    SessionSettings,
)

FPS = 30.0
UP, UP_A = 0.30, 2.0  # riding box: height fraction, height/width
LOW = 0.15  # half the riding height
FLAT = 0.6  # 0.3 x the riding aspect


def run(m, phases, t0=0.0):
    events, frame = [], 0
    for duration, h, a in phases:
        for _ in range(round(duration * FPS)):
            events.extend(m.update(FrameFeatures(
                t=t0 + frame / FPS, track_present=h is not None, box_height_frac=h,
                box_aspect=a if h is not None else None)))
            frame += 1
    return events


def kinds(events):
    return [e.kind for e in events]


def first(events, kind):
    return next(e for e in events if e.kind == kind)


def near(actual, expected):
    return abs(actual - expected) <= 1 / FPS + 1e-9


RIDE = (2.0, UP, UP_A)


def test_defaults_have_no_cue():
    m = AbsenceDwellMachine(DwellConfig())
    assert m._cues == [] and DwellConfig().drop_cue == "none"
    assert kinds(run(m, [RIDE, (2.0, LOW, UP_A)])) == ["run_started", "riding_started"]


@pytest.mark.parametrize("bad", [{"drop_cue": "off"}, {"aspect_cue": "on"},
                                 {"shrink_route": "none"}])
def test_bad_routes_fail_loudly(bad):
    with pytest.raises(ValueError):
        DwellConfig.from_dict(bad)


def test_early_drop_chirps_but_never_alerts_while_boxed():
    m = AbsenceDwellMachine(DwellConfig(drop_cue="early", drop_ratio=0.7, drop_hold_s=0.3))
    events = run(m, [RIDE, (3.0, LOW, UP_A)])
    sus = first(events, "fall_suspected")
    assert sus.meta["reason"] == "drop" and sus.meta["early"] is True
    assert near(sus.t, 2.3) and sus.meta["vanished_at"] == pytest.approx(2.0)
    assert "rider_down" not in kinds(events)


def test_early_suspicion_escalates_on_the_vanish_rules_own_schedule():
    phases = [RIDE, (1.0, LOW, UP_A), (2.0, None, None)]
    plain = run(AbsenceDwellMachine(DwellConfig()), phases)
    cued = run(AbsenceDwellMachine(DwellConfig(drop_cue="early", drop_ratio=0.7)), phases)
    sus = [e for e in cued if e.kind == "fall_suspected"]
    assert sus[0].meta["early"] is True and sus[1].meta["from_early"] is True
    # The second suspicion and the alert land exactly where the cue-less machine puts them.
    assert sus[1].t == first(plain, "fall_suspected").t
    assert first(cued, "rider_down").t == first(plain, "rider_down").t
    assert first(cued, "rider_down").meta["reason"] == "vanish"


def test_full_drop_confirms_into_an_alert():
    m = AbsenceDwellMachine(DwellConfig(drop_cue="full", drop_ratio=0.7, drop_hold_s=0.3))
    events = run(m, [RIDE, (2.0, LOW, UP_A)])
    sus, down = first(events, "fall_suspected"), first(events, "rider_down")
    assert "early" not in sus.meta and near(sus.t, 2.3) and near(down.t - sus.t, 0.5)
    assert down.meta["reason"] == "drop"


@pytest.mark.parametrize("route", ["early", "full"])
def test_a_drop_that_comes_back_up_clears(route):
    m = AbsenceDwellMachine(DwellConfig(drop_cue=route, drop_ratio=0.7, rearm_on_clear=True))
    events = run(m, [RIDE, (0.4, LOW, UP_A), (1.0, UP, UP_A)])
    assert "fall_suspected" in kinds(events) and "suspicion_cleared" in kinds(events)
    assert "rider_down" not in kinds(events)


@pytest.mark.parametrize("cue", ["drop", "aspect", "collapse"])
@pytest.mark.parametrize("route", ["early", "full"])
def test_a_plain_vanish_never_opens_a_cue_suspicion(cue, route):
    # A hold shorter than vanish_s: if a cue could fire on a run of missing
    # frames alone, it would open its suspicion before the vanish rule does.
    cfg = DwellConfig(**{f"{cue}_cue": route, f"{cue}_hold_s": 0.1})
    events = run(AbsenceDwellMachine(cfg), [RIDE, (2.0, None, None)])
    plain = run(AbsenceDwellMachine(DwellConfig()), [RIDE, (2.0, None, None)])
    sus = first(events, "fall_suspected")
    assert sus.meta["reason"] == "vanish" and "early" not in sus.meta
    assert [(e.kind, e.t) for e in events] == [(e.kind, e.t) for e in plain]


def test_a_dip_shorter_than_the_hold_does_not_fire():
    m = AbsenceDwellMachine(DwellConfig(drop_cue="full", drop_ratio=0.7, drop_hold_s=0.3))
    assert "fall_suspected" not in kinds(run(m, [RIDE, (0.2, LOW, UP_A), (1.0, UP, UP_A)]))


def test_full_aspect_cue_clears_only_when_the_shape_comes_back():
    cfg = DwellConfig(aspect_cue="full", aspect_ratio=0.5, aspect_hold_s=0.3)
    # Same height, flat box: the rider-height return alone must not clear it.
    events = run(AbsenceDwellMachine(cfg), [RIDE, (2.0, UP, FLAT)])
    assert first(events, "fall_suspected").meta["reason"] == "aspect"
    assert "rider_down" in kinds(events)
    events = run(AbsenceDwellMachine(cfg), [RIDE, (0.4, UP, FLAT), (1.0, UP, UP_A)])
    assert "suspicion_cleared" in kinds(events) and "rider_down" not in kinds(events)


def test_collapse_needs_both_conditions():
    cfg = DwellConfig(collapse_cue="full", drop_ratio=0.7, aspect_ratio=0.5)
    assert "fall_suspected" not in kinds(run(AbsenceDwellMachine(cfg), [RIDE, (2.0, LOW, UP_A)]))
    assert "fall_suspected" not in kinds(run(AbsenceDwellMachine(cfg), [RIDE, (2.0, UP, FLAT)]))
    events = run(AbsenceDwellMachine(cfg), [RIDE, (2.0, LOW, FLAT)])
    assert first(events, "fall_suspected").meta["reason"] == "collapse"
    assert near(first(events, "fall_suspected").t, 2.2)  # collapse_hold_s 0.2


def test_a_cue_that_starts_then_vanishes_fires_on_its_own_clock():
    # Shape change at 2.0, box gone at 2.1: the cue's 0.3 s run spans both.
    m = AbsenceDwellMachine(DwellConfig(drop_cue="full", drop_ratio=0.7, drop_hold_s=0.3,
                                        vanish_s=0.4))
    events = run(m, [RIDE, (0.1, LOW, UP_A), (2.0, None, None)])
    sus = first(events, "fall_suspected")
    assert sus.meta["reason"] == "drop" and near(sus.t, 2.3)


def test_shrink_early_route_chirps_and_full_route_alerts():
    phases = [RIDE, (3.0, 0.1, UP_A)]
    early = run(AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6, shrink_route="early")), phases)
    sus = first(early, "fall_suspected")
    assert sus.meta["reason"] == "shrink" and sus.meta["early"] is True
    assert near(sus.t, 2.2) and "rider_down" not in kinds(early)
    full = run(AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6)), phases)
    assert first(full, "rider_down").meta["reason"] == "shrink"


def test_a_cue_cannot_fire_on_a_run_that_began_before_arming():
    m = AbsenceDwellMachine(DwellConfig(drop_cue="full", drop_ratio=0.7))
    # Armed at 0.8 s on a short box: its reference is the short box itself.
    assert "fall_suspected" not in kinds(run(m, [(3.0, LOW, UP_A)]))


def test_credit_arming_counts_presence_from_the_credited_time():
    m = AbsenceDwellMachine(DwellConfig())
    m.update(FrameFeatures(t=0.5, track_present=True, box_height_frac=UP, box_aspect=UP_A))
    m2 = AbsenceDwellMachine(DwellConfig())
    m2.credit_arming(0.0)
    m2.update(FrameFeatures(t=0.5, track_present=True, box_height_frac=UP, box_aspect=UP_A))
    arm = lambda mm: next(  # noqa: E731
        e.t for i in range(1, 40) for e in mm.update(FrameFeatures(
            t=0.5 + i / FPS, track_present=True, box_height_frac=UP, box_aspect=UP_A))
        if e.kind == "riding_started")
    assert near(arm(m), 0.5 + 0.8) and near(arm(m2), 0.8)


def test_arm_gap_tolerates_short_blinks_only():
    blinky = [(0.4, UP, UP_A), (1 / FPS, None, None), (0.5, UP, UP_A), (2.0, None, None)]
    assert "riding_started" not in kinds(run(AbsenceDwellMachine(DwellConfig()), blinky))
    events = run(AbsenceDwellMachine(DwellConfig(arm_gap_s=0.2)), blinky)
    assert near(first(events, "riding_started").t, 0.8) and "rider_down" in kinds(events)
    # A gap that reaches arm_gap_s on a missing frame restarts the run (measured
    # like the vanish rule measures absence: 6 missing frames at 30 fps = 0.167 s
    # are shorter than 0.2 s, 8 frames reach 0.233 s).
    long_gap = [(0.4, UP, UP_A), (8 / FPS, None, None), (0.5, UP, UP_A), (2.0, None, None)]
    assert "riding_started" not in kinds(run(AbsenceDwellMachine(DwellConfig(arm_gap_s=0.2)),
                                             long_gap))


def test_arm_gap_session_arms_through_a_one_frame_dropout():
    def go(dwell):
        s = SessionSettings.from_config({"tracker": {"kind": "simple"},
                                         "decision": {"logic": "dwell"},
                                         "rider_lock": {"policy": "age"}, "dwell": dwell})
        sess = DetectionSession(s, fps=FPS, frame_height=H)
        events = []
        for i in range(int(3 * FPS)):
            # The rider for 1.6 s with a one-frame dropout at 1.0 s, then gone.
            box = [Detection(RIDER, 0.9, "person")] if i < 48 and i != 30 else []
            events.extend(sess.step(i / FPS, box).events)
        return kinds(events)

    assert "riding_started" not in go({})
    assert "rider_down" in go({"arm_gap_s": 0.2})


# --- one session-level test per cue ----------------------------------------------

H = 480.0
RIDER = (300.0, 100.0, 340.0, 220.0)  # 120 px, aspect 3
SHORT = (300.0, 160.0, 340.0, 220.0)  # half height, same width (IoU 0.5 with RIDER)
WIDE = (270.0, 160.0, 370.0, 220.0)  # half height, aspect 0.6 (IoU 0.29)
SQUAT = (260.0, 100.0, 380.0, 220.0)  # same height, aspect 1.0 (IoU 0.33)


@pytest.mark.parametrize(
    "dwell, boxed",
    [
        ({"drop_ratio": 0.7, "drop_cue": "{r}"}, SHORT),
        ({"aspect_ratio": 0.5, "aspect_cue": "{r}"}, SQUAT),
        ({"drop_ratio": 0.7, "aspect_ratio": 0.5, "collapse_cue": "{r}"}, WIDE),
        ({"shrink_ratio": 0.6, "shrink_route": "{r}"}, SHORT),
    ],
)
def test_session_cue_routes(dwell, boxed):
    def go(route):
        d = {k: (v.format(r=route) if isinstance(v, str) else v) for k, v in dwell.items()}
        s = SessionSettings.from_config({"tracker": {"kind": "simple"},
                                         "decision": {"logic": "dwell"},
                                         "rider_lock": {"policy": "age"}, "dwell": d})
        sess = DetectionSession(s, fps=FPS, frame_height=H)
        events = []
        for i in range(int(5 * FPS)):
            box = RIDER if i < 3 * FPS else boxed
            events.extend(sess.step(i / FPS, [Detection(box, 0.9, "person")]).events)
        return events

    early, full = go("early"), go("full")
    assert first(early, "fall_suspected").meta.get("early") is True
    assert "rider_down" not in kinds(early)
    assert "rider_down" in kinds(full)
