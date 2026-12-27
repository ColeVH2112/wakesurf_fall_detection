"""AbsenceDwellMachine tests: the absence-dwell rule over synthetic box sequences.

A phase is (duration_s, box height as a fraction of frame height, or None for
"no rider box"). Timing assertions allow one frame interval either way: a
dwell is noticed on the first frame at or after its deadline; arming runs (as
in the prototype) credit their first frame with the interval since the
previous frame, while the return dwell that clears a suspicion starts at 0 on
its first frame.
"""

import random
import statistics

import pytest

from wakesurf_fall_detection import AbsenceDwellMachine, DwellConfig, FrameFeatures, RiderState

RIDER_H = 0.30  # upright rider box height (fraction of frame)
SHORT_H = 0.10  # below 0.6 x RIDER_H: a swimmer's head and shoulders
GONE = None


def run(machine, phases, fps=30.0, stride=1, t0=0.0, aspect=2.0):
    """Feed phases at `fps`, processing every `stride`-th frame; return events."""
    events = []
    frame = 0
    for duration, h in phases:
        n = round(duration * fps)
        for _ in range(n):
            if frame % stride == 0:
                f = FrameFeatures(
                    t=t0 + frame / fps,
                    track_present=h is not None,
                    box_height_frac=h,
                    box_aspect=aspect if h is not None else None,
                )
                events.extend(machine.update(f))
            frame += 1
    return events


def near(actual, expected, fps=30.0):
    return abs(actual - expected) <= 1 / fps + 1e-9


def kinds(events):
    return [e.kind for e in events]


def first(events, kind):
    return next(e for e in events if e.kind == kind)


def test_vanish_triggers_then_confirms_on_schedule():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (2.0, GONE)])
    assert kinds(events)[:2] == ["run_started", "riding_started"]
    sus = first(events, "fall_suspected")
    down = first(events, "rider_down")
    assert sus.meta["vanished_at"] == pytest.approx(2.0)
    assert near(sus.t - 2.0, 0.2)
    assert near(down.t - sus.t, 0.5)
    assert sus.meta["ref_height"] == pytest.approx(RIDER_H)
    assert down.meta["reason"] == "vanish"
    assert down.meta["escalated"] is False


def test_arming_needs_arm_s_of_continuous_presence():
    # 0.7 s of presence is not enough: a vanish then is ignored.
    m = AbsenceDwellMachine()
    events = run(m, [(0.7, RIDER_H), (3.0, GONE)])
    assert "riding_started" not in kinds(events)
    assert "fall_suspected" not in kinds(events)
    # A gap restarts the arming clock.
    m = AbsenceDwellMachine()
    events = run(m, [(0.5, RIDER_H), (0.1, GONE), (0.5, RIDER_H), (3.0, GONE)])
    assert "fall_suspected" not in kinds(events)
    # 0.9 s is enough.
    m = AbsenceDwellMachine()
    events = run(m, [(0.9, RIDER_H), (3.0, GONE)])
    assert "rider_down" in kinds(events)


def test_returning_rider_height_box_clears_without_alert():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (0.3, GONE), (0.4, RIDER_H)])
    assert "fall_suspected" in kinds(events)
    cleared = first(events, "suspicion_cleared")
    assert "rider_down" not in kinds(events)
    # Back at 2.3 s; must hold 0.3 s.
    assert near(cleared.t - 2.3, 0.3)
    # Only ~0.3 s of presence: not yet re-armed.
    assert cleared.state_to == RiderState.STARTING


def test_cleared_suspicion_rearms_after_arm_s():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (0.3, GONE), (1.5, RIDER_H), (2.0, GONE)])
    cleared = first(events, "suspicion_cleared")
    rearm = [e for e in events if e.kind == "riding_started" and e.t > cleared.t]
    assert rearm, kinds(events)
    assert near(rearm[0].t - 2.3, 0.8)
    assert kinds(events).count("rider_down") == 1  # second vanish alerts


def test_prototype_mode_ignores_vanish_in_unarmed_window_after_clear():
    """rearm_on_clear off (the prototype, and the in-code default): after a
    cleared suspicion the machine re-arms only once presence reaches arm_s."""
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (0.3, GONE), (0.4, RIDER_H), (2.0, GONE)])
    assert kinds(events).count("fall_suspected") == 1
    assert "rider_down" not in kinds(events)


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_rearm_on_clear_catches_fall_right_after_a_cleared_dip(fps):
    """Regression: blink out 0.3 s, back at rider height 0.4 s, then down. With
    rearm_on_clear the clear returns to RIDING and the fall alarms."""
    m = AbsenceDwellMachine(DwellConfig(rearm_on_clear=True))
    events = run(m, [(3.0, RIDER_H), (0.3, GONE), (0.4, RIDER_H), (3.0, GONE)], fps=fps)
    cleared = first(events, "suspicion_cleared")
    assert cleared.state_to == RiderState.RIDING
    assert kinds(events).count("fall_suspected") == 2
    down = first(events, "rider_down")
    assert near(down.t - 3.7, 0.7, fps=fps / 2)


def test_dwell_v4_yaml_turns_rearm_on_clear_on():
    from wakesurf_fall_detection.pipeline import DEFAULT_CONFIG, load_config

    if not DEFAULT_CONFIG.exists():
        pytest.skip("no source checkout")
    cfg = DwellConfig.from_dict(load_config(DEFAULT_CONFIG.parent / "stages/dwell_v4.yaml")["dwell"])
    # The post-fall height bar is off since the session lifecycle settings
    # (riding evidence replaces it, see tests/test_lifecycle.py).
    assert cfg.rearm_on_clear is True and cfg.post_fall_arm_gate is False
    assert DwellConfig().rearm_on_clear is False  # in-code default = prototype


def test_short_returning_box_does_not_clear():
    """A box well below the rider's pre-vanish height (a swimmer) is not a
    return: the suspicion confirms on schedule."""
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (0.25, GONE), (2.0, SHORT_H)])
    assert "suspicion_cleared" not in kinds(events)
    down = first(events, "rider_down")
    assert down.t - 2.0 <= 0.2 + 0.5 + 2 / 30


def test_squat_wide_returning_box_does_not_clear():
    """Squat = short and wide; the height gate alone rejects it."""
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (0.25, GONE)])
    events += run(m, [(2.0, 0.12)], t0=2.25, aspect=0.4)
    assert "suspicion_cleared" not in kinds(events)
    assert "rider_down" in kinds(events)


def test_return_dwell_must_be_continuous():
    m = AbsenceDwellMachine()
    # Flickers back for 0.2 s twice: never 0.3 s continuous.
    events = run(m, [(2.0, RIDER_H), (0.3, GONE), (0.2, RIDER_H), (0.1, GONE), (0.2, RIDER_H)])
    assert "suspicion_cleared" not in kinds(events)
    assert "rider_down" in kinds(events)


@pytest.mark.parametrize("fps", [30.0, 15.0, 7.5])
def test_second_fall_after_verified_recovery_is_not_silenced(fps):
    """Regression: a false alarm (rider lost while still up), the rider seen back
    at rider height, then a real fall inside 5 s must still alarm. The cooldown
    ends when the machine re-arms on a rider-height box."""
    m = AbsenceDwellMachine()
    events = run(m, [(3.0, RIDER_H), (1.0, GONE), (1.5, RIDER_H), (2.0, GONE)], fps=fps)
    downs = [e for e in events if e.kind == "rider_down"]
    assert len(downs) == 2, kinds(events)
    assert "rider_down_suppressed" not in kinds(events)
    assert downs[1].t - downs[0].t < DwellConfig().alert_cooldown_s


def test_alert_after_cooldown_fires_again():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (1.0, GONE), (5.0, RIDER_H), (2.0, GONE)])
    assert kinds(events).count("rider_down") == 2


def test_recovery_needs_rider_height_box_and_clears_to_idle():
    m = AbsenceDwellMachine()
    events = run(
        m,
        [
            (2.0, RIDER_H),
            (1.0, GONE),  # alert
            (3.0, SHORT_H),  # rider swimming: short box must NOT re-arm
            (6.5, GONE),  # picked up; water empty for recovery_clear_s
        ],
    )
    down = first(events, "rider_down")
    after = [e.kind for e in events if e.t > down.t]
    assert after[0] == "recovery_started"
    assert "riding_started" not in after
    assert "rider_down_suppressed" not in after
    assert after[-1] == "recovery_complete"
    assert m.state == RiderState.IDLE
    done = first(events, "recovery_complete")
    assert near(done.t - 6.0, 6.0)  # gone since t=6.0


def test_recovery_returns_to_riding_after_arm_s_of_rider_height():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (1.0, GONE), (2.0, RIDER_H)])
    rearm = [e for e in events if e.kind == "riding_started" and e.state_from == RiderState.RECOVERY]
    assert rearm
    assert near(rearm[0].t - 3.0, 0.8)
    assert m.state == RiderState.RIDING


def test_start_abandoned_after_starting_clear_s():
    m = AbsenceDwellMachine()
    events = run(m, [(0.3, RIDER_H), (4.5, GONE)])
    assert kinds(events) == ["run_started", "start_abandoned"]
    assert m.state == RiderState.IDLE


SCENARIO = [
    (2.0, RIDER_H),
    (0.3, GONE),  # cleared dip
    (2.0, RIDER_H),
    (1.0, GONE),  # fall
    (2.0, SHORT_H),  # swimming
    (7.0, GONE),  # pickup -> idle
]


@pytest.mark.parametrize("fps,stride", [(15, 1), (30, 1), (60, 1), (30, 2), (60, 3)])
def test_fps_and_stride_independence(fps, stride):
    """Same physical timeline at any frame rate or stride: same events, at
    the same times to within one processed-frame interval."""
    ref = run(AbsenceDwellMachine(), SCENARIO, fps=30)
    got = run(AbsenceDwellMachine(), SCENARIO, fps=fps, stride=stride)
    assert kinds(got) == kinds(ref)
    tol = stride / fps + 1 / 30 + 1e-9
    for a, b in zip(got, ref):
        assert abs(a.t - b.t) <= tol, (a.kind, a.t, b.t)


def test_warm_start_arms_after_warm_arm_s():
    m = AbsenceDwellMachine(warm=True)
    assert m.state == RiderState.STARTING
    events = run(m, [(0.4, RIDER_H), (1.0, GONE)])
    armed = first(events, "riding_started")
    assert near(armed.t, 0.3)
    assert "rider_down" in kinds(events)
    # A cold machine on the same footage never arms.
    cold = AbsenceDwellMachine()
    assert "rider_down" not in kinds(run(cold, [(0.4, RIDER_H), (1.0, GONE)]))


def test_warm_arm_applies_only_to_the_first_arming():
    m = AbsenceDwellMachine(warm=True)
    events = run(m, [(0.4, RIDER_H), (0.3, GONE), (0.5, RIDER_H), (1.0, GONE)])
    # First vanish cleared at ~0.3 s of return; 0.5 s total is < arm_s, so the
    # second vanish is not suspected.
    assert kinds(events).count("fall_suspected") == 1
    assert "rider_down" not in kinds(events)


def test_shrink_cue_is_off_by_default():
    m = AbsenceDwellMachine()
    events = run(m, [(2.0, RIDER_H), (2.0, SHORT_H)])
    assert "fall_suspected" not in kinds(events)


def test_shrink_cue_when_enabled_treats_shrunken_box_as_missing():
    m = AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6))
    events = run(m, [(2.0, RIDER_H), (2.0, SHORT_H)])
    sus = first(events, "fall_suspected")
    assert sus.meta["reason"] == "shrink"
    assert sus.meta["ref_height"] == pytest.approx(RIDER_H)  # true heights, not vetoed ones
    assert "rider_down" in kinds(events)


def test_shrink_cue_needs_lag_history():
    """With under shrink_min_cover_s of lagged history the cue cannot fire."""
    m = AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6, arm_s=0.5))
    events = run(m, [(0.7, RIDER_H), (2.0, SHORT_H)])
    # At t=0.7.. the lag window [t-1.5, t-0.5) covers 0..0.2 s: too short.
    early = [e for e in events if e.kind == "fall_suspected" and e.t < 0.75]
    assert not early


def test_min_arm_height_gate():
    m = AbsenceDwellMachine(DwellConfig(min_arm_height_frac=0.2))
    events = run(m, [(3.0, SHORT_H), (2.0, GONE)])
    assert "riding_started" not in kinds(events)
    m = AbsenceDwellMachine(DwellConfig(min_arm_height_frac=0.2))
    assert "rider_down" in kinds(run(m, [(3.0, RIDER_H), (2.0, GONE)]))


def test_min_arm_aspect_gate():
    m = AbsenceDwellMachine(DwellConfig(min_arm_aspect=1.2))
    events = run(m, [(3.0, RIDER_H), (2.0, GONE)], aspect=0.8)
    assert "riding_started" not in kinds(events)
    m = AbsenceDwellMachine(DwellConfig(min_arm_aspect=1.2))
    assert "riding_started" in kinds(run(m, [(3.0, RIDER_H)], aspect=2.0))


def test_irregular_timestamps_use_seconds_not_frames():
    """Live sources deliver uneven frame times: dwells must follow t."""
    m = AbsenceDwellMachine()
    t, events = 0.0, []
    steps = [(0.05, RIDER_H)] * 20 + [(0.11, GONE)] * 10  # 20 Hz riding, then ~9 Hz
    for dt, h in steps:
        events += m.update(FrameFeatures(t=t, track_present=h is not None, box_height_frac=h))
        t += dt
    sus = first(events, "fall_suspected")
    assert 0.2 - 1e-9 <= sus.t - sus.meta["vanished_at"] <= 0.2 + 0.11 + 1e-9


def test_unknown_config_key_raises():
    with pytest.raises(ValueError, match="vanish_seconds"):
        DwellConfig.from_dict({"vanish_seconds": 0.2})


def test_never_reads_shape_or_splash_cues():
    """Swimmer confidence, splash and loose boards do not move this machine."""
    m = AbsenceDwellMachine()
    events = []
    for i in range(90):
        events += m.update(
            FrameFeatures(
                t=i / 30,
                track_present=True,
                box_height_frac=RIDER_H,
                person_in_water_conf=0.9,
                board_loose_conf=0.9,
                splash_score=0.9,
            )
        )
    assert "fall_suspected" not in kinds(events)
    assert AbsenceDwellMachine.uses_splash is False


# --- low processed rates: a single blip must not clear a suspicion ---


def feed_until(m, fps, stride, h_of_t, t_end, frame0=0):
    """Feed frames at `fps`, every `stride`-th one, while t < t_end; h_of_t(t)
    gives the box height (None = gone). Returns (events, next frame index)."""
    events, frame = [], frame0
    while frame / fps < t_end - 1e-9:
        if frame % stride == 0:
            t = frame / fps
            h = h_of_t(t)
            events += m.update(
                FrameFeatures(t=t, track_present=h is not None, box_height_frac=h, box_aspect=2.0)
            )
        frame += 1
    return events, frame


LOW_RATES = [(10 / 3, 1), (4.0, 1), (5.0, 1), (30.0, 6), (30.0, 8), (30.0, 10)]


@pytest.mark.parametrize("fps,stride", LOW_RATES)
def test_blip_shorter_than_return_s_does_not_clear_at_low_rates(fps, stride):
    """Regression: ride 3 s, gone until suspected, a blip of present frames that
    spans less than return_s, then gone 6 s. Each blip frame used to earn the
    gap before it, so one frame at 3.3 fps or two at 5 fps cleared the fall."""
    m = AbsenceDwellMachine()
    events, frame = feed_until(m, fps, stride, lambda t: RIDER_H if t < 3.0 else None, 3.0)
    # Gone until the suspicion opens.
    while "fall_suspected" not in kinds(events):
        assert frame / fps < 5.0, kinds(events)
        if frame % stride == 0:
            events += m.update(FrameFeatures(t=frame / fps, track_present=False))
        frame += 1
    # As many present processed frames as span less than return_s.
    dt = stride / fps
    n_blip = 1
    while n_blip * dt < DwellConfig().return_s - 1e-6:
        n_blip += 1
    while frame % stride:
        frame += 1
    for _ in range(n_blip):
        events += m.update(
            FrameFeatures(t=frame / fps, track_present=True, box_height_frac=RIDER_H)
        )
        frame += stride
    more, _ = feed_until(m, fps, stride, lambda t: None, frame / fps + 6.0, frame0=frame)
    events += more
    assert "suspicion_cleared" not in kinds(events)
    assert "rider_down" in kinds(events)


def _prompt_return(fps, stride):
    """Ride 3 s, gone until suspected, then back at full height for 3 s."""
    m = AbsenceDwellMachine()
    events, frame = feed_until(m, fps, stride, lambda t: RIDER_H if t < 3.0 else None, 3.0)
    while "fall_suspected" not in kinds(events):
        if frame % stride == 0:
            events += m.update(FrameFeatures(t=frame / fps, track_present=False))
        frame += 1
    t_back = frame / fps
    more, _ = feed_until(m, fps, stride, lambda t: RIDER_H, t_back + 3.0, frame0=frame)
    return events + more


@pytest.mark.parametrize("fps,stride", [(10 / 3, 1), (5.0, 1), (30.0, 6), (30.0, 10)])
def test_prompt_return_still_clears_at_low_rates(fps, stride):
    """Two present samples spanning return_s fit inside confirm_s at these rates."""
    events = _prompt_return(fps, stride)
    assert "suspicion_cleared" in kinds(events)
    assert "rider_down" not in kinds(events)


@pytest.mark.parametrize("fps,stride", [(4.0, 1), (30.0, 8)])
def test_coarse_sampling_errs_toward_alarm(fps, stride):
    """At ~4 fps, return_s of presence cannot be seen inside confirm_s, so even a
    prompt return is alarmed: a false alarm, never a missed fall."""
    events = _prompt_return(fps, stride)
    assert "suspicion_cleared" not in kinds(events)
    assert "rider_down" in kinds(events)


@pytest.mark.parametrize("fps,stride", LOW_RATES)
def test_fall_alerts_on_schedule_at_low_rates(fps, stride):
    m = AbsenceDwellMachine()
    events, _ = feed_until(m, fps, stride, lambda t: RIDER_H if t < 3.0 else None, 6.0)
    down = first(events, "rider_down")
    dt = stride / fps
    assert 3.0 + 0.7 - 1e-9 <= down.t <= 3.0 + 0.7 + 2 * dt + 1e-9


# --- after an alert: a re-boxed swimmer must not re-arm, even via IDLE ---


def test_swimmer_cannot_rearm_after_lock_release():
    m = AbsenceDwellMachine()
    events = run(
        m,
        [
            (3.0, RIDER_H),
            (7.0, GONE),  # fall, then recovery_clear_s of absence -> IDLE
            (6.0, SHORT_H),  # swimmer elected as a new track: run_started, never armed
            (6.0, GONE),
        ],
    )
    assert kinds(events).count("rider_down") == 1
    done = first(events, "recovery_complete")
    after = [e.kind for e in events if e.t > done.t]
    assert after[0] == "run_started"
    assert "riding_started" not in after and "fall_suspected" not in after
    assert after[-1] == "start_abandoned"


def test_rider_height_box_rearms_after_lock_release_and_alarms_again():
    m = AbsenceDwellMachine()
    events = run(m, [(3.0, RIDER_H), (7.0, GONE), (2.0, 0.9 * RIDER_H), (2.0, GONE)])
    assert kinds(events).count("rider_down") == 2
    assert "rider_down_suppressed" not in kinds(events)


def test_post_fall_gate_lasts_only_until_armed():
    """Once a rider-height box has re-armed the machine, later armings take any box."""
    m = AbsenceDwellMachine()
    events = run(
        m,
        [
            (3.0, RIDER_H),
            (1.0, GONE),  # alert
            (2.0, RIDER_H),  # re-armed in RECOVERY: the gate is spent
            (0.3, GONE),  # cleared dip -> STARTING (prototype mode)
            (0.4, RIDER_H),
            (2.0, SHORT_H),  # crouched low: still arms, no gate any more
        ],
    )
    cleared = first(events, "suspicion_cleared")
    assert cleared.state_to == RiderState.STARTING
    assert any(e.kind == "riding_started" and e.t > cleared.t for e in events)


def test_post_fall_gate_can_be_turned_off():
    m = AbsenceDwellMachine(DwellConfig(post_fall_arm_gate=False))
    events = run(m, [(3.0, RIDER_H), (7.0, GONE), (2.0, SHORT_H)])
    done = first(events, "recovery_complete")
    assert any(e.kind == "riding_started" and e.t > done.t for e in events)


# --- shrink cue: minimum history matches the prototype's 10 samples at 30 fps ---


def _proto_shrunk(hist, t, h, ratio=0.6):
    lag = [hh for tt, hh in hist if t - 1.5 <= tt < t - 0.5]
    return len(lag) >= 10 and h < ratio * statistics.median(lag)


def test_shrink_veto_matches_prototype_on_gapped_histories():
    """Differential check of the veto itself at 30 fps on random traces with
    gaps (the full machines differ by design in the return-dwell timing)."""
    rng = random.Random(7)
    for _ in range(300):
        m = AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6))
        seen, mine, ref = [], [], []
        orig = m._shrunk

        def spy(t, h, _orig=orig, _seen=seen, _ref=ref, _mine=mine):
            _ref.append(_proto_shrunk(_seen, t, h))
            _mine.append(_orig(t, h))
            return _mine[-1]

        m._shrunk = spy
        h, p_gone = rng.uniform(0.2, 0.4), rng.uniform(0.0, 0.6)
        for i in range(240):
            t = i / 30
            if rng.random() < 0.08:
                h = rng.uniform(0.05, 0.4)
            present = rng.random() >= p_gone
            m.update(
                FrameFeatures(t=t, track_present=present, box_height_frac=h if present else None)
            )
            if present:
                seen.append((t, h))
        assert mine == ref


def test_two_far_apart_lag_samples_cannot_veto():
    """Regression: two lagged samples 0.3 s apart span shrink_min_cover_s but
    are far fewer than a gap-free 0.3 s; they must not veto a present box."""
    m = AbsenceDwellMachine(DwellConfig(shrink_ratio=0.6))
    for i in range(60):  # 30 fps timing reference, mostly absent
        t = i / 30
        present = i in (12, 21)  # 0.4 s and 0.7 s
        m.update(
            FrameFeatures(t=t, track_present=present, box_height_frac=RIDER_H if present else None)
        )
    assert m._shrunk(1.9, SHORT_H) is False
