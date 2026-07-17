"""State-machine behavior tests over synthetic feature sequences.

These encode the brief's core scenarios: deep-water starts must not alert,
falls must alert within the latency budget, trick dips must roll back, and a
rider who vanishes from frame must alert.
"""

from wakesurf_fall_detection import EventStateMachine, FrameFeatures, RiderState

FPS = 15
DT = 1.0 / FPS


def run_frames(sm: EventStateMachine, phases: list[tuple[float, dict]]):
    """Feed sequential phases of (duration_s, feature overrides); return events."""
    events = []
    t = 0.0
    frames_since_track = 0
    for duration, overrides in phases:
        for _ in range(round(duration / DT)):
            present = overrides.get("track_present", True)
            frames_since_track = 0 if present else frames_since_track + 1
            kwargs = {k: v for k, v in overrides.items() if k != "track_present"}
            f = FrameFeatures(
                t=t,
                track_present=present,
                frames_since_track=frames_since_track,
                time_since_track=frames_since_track * DT,
                **kwargs,
            )
            events.extend(sm.update(f))
            t += DT
    return events


SWIMMER = {"person_in_water_conf": 0.8}
RIDER = {"rider_up_conf": 0.8}
GONE = {"track_present": False}


def kinds(events):
    return [e.kind for e in events]


def test_normal_run_never_alerts():
    sm = EventStateMachine()
    events = run_frames(sm, [(2.0, SWIMMER), (6.0, RIDER)])
    assert "rider_down" not in kinds(events)
    assert "run_started" in kinds(events)
    assert "riding_started" in kinds(events)
    assert sm.state == RiderState.RIDING


def test_deep_water_start_alone_never_alerts():
    sm = EventStateMachine()
    events = run_frames(sm, [(30.0, SWIMMER)])
    assert "rider_down" not in kinds(events)
    assert sm.state == RiderState.STARTING


def test_fall_via_class_flip_alerts_within_budget():
    sm = EventStateMachine()
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (4.0, SWIMMER)])
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    fall_t = 5.0  # riding ends / swimmer begins
    latency = alerts[0].t - fall_t
    assert 0 <= latency <= 2.0, f"latency {latency:.2f}s exceeds budget"
    assert alerts[0].meta["reason"] == "class_flip"


def test_fall_via_leaving_frame_alerts():
    sm = EventStateMachine()
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (4.0, GONE)])
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    assert alerts[0].meta["reason"] == "track_lost"
    # suspicion needs track_lost_frames to accumulate, then the confirm window
    assert alerts[0].t - 5.0 <= 2.5


def test_trick_dip_rolls_back_without_alert():
    sm = EventStateMachine()
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (0.8, GONE),  # spray hides the rider ~0.8 s
            (4.0, RIDER),  # reacquired upright well inside the confirm window
        ],
    )
    assert "fall_suspected" in kinds(events)
    assert "suspicion_cleared" in kinds(events)
    assert "rider_down" not in kinds(events)
    assert sm.state == RiderState.RIDING


def test_recovery_returns_to_idle_after_pickup():
    sm = EventStateMachine()
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (3.0, SWIMMER),  # fall + confirmation
            (8.0, GONE | {"person_in_water_conf": 0.0}),  # rider picked up, water empty
        ],
    )
    assert "rider_down" in kinds(events)
    assert "recovery_complete" in kinds(events)
    assert sm.state == RiderState.IDLE


def test_late_reacquisition_near_window_end_defers_and_clears():
    """Rider pops back upright just before the confirm window closes: the
    alert must hold while the reacquisition dwell runs, then clear."""
    sm = EventStateMachine()
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (1.4, SWIMMER),  # suspicion at 5.0; window closes at 6.5
            (4.0, RIDER),    # back upright at 6.4 — inside the window, dwell incomplete
        ],
    )
    assert "rider_down" not in kinds(events)
    assert "suspicion_cleared" in kinds(events)
    assert sm.state == RiderState.RIDING


def test_flicker_without_corroboration_rolls_back_no_alert():
    """The real-world false positive: a distant/backlit rider's box flickers
    squat (opening a class_flip suspicion), then returns to an ambiguous weak
    signal — present, not a swimmer, track not lost. With no corroborating
    evidence at window end, this must roll back, not alert."""
    sm = EventStateMachine()
    weak = {"rider_up_conf": 0.36, "person_in_water_conf": 0.0}  # above conf, below reacquire
    blip = {"person_in_water_conf": 0.8}  # momentary squat box -> class_flip
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (0.2, blip),   # class_flip suspicion opens
            (3.0, weak),   # ambiguous, no corroboration, track present
        ],
    )
    assert "fall_suspected" in kinds(events)
    assert "rider_down" not in kinds(events)
    cleared = [e for e in events if e.kind == "suspicion_cleared"]
    assert any(e.meta.get("reason") == "no_corroboration" for e in cleared)
    assert sm.state == RiderState.RIDING


def test_height_collapse_triggers_suspicion_for_small_riders():
    """Relative shrink rate fires even on a small (distant) rider box."""
    sm = EventStateMachine()
    collapse = RIDER | {"box_height_frac": 0.06, "box_height_vel": -0.15}  # -250%/s
    events = run_frames(
        sm,
        [(2.0, SWIMMER), (3.0, RIDER), (0.5, collapse), (3.0, SWIMMER)],
    )
    suspicions = [e for e in events if e.kind == "fall_suspected"]
    assert suspicions and suspicions[0].meta["reason"] == "height_collapse"
    assert "rider_down" in kinds(events)


def test_track_blip_while_rider_visible_is_not_suspicion():
    """Tracker hiccup with the rider still confidently detected must not
    churn into FALL_SUSPECTED."""
    sm = EventStateMachine()
    blip = {"rider_up_conf": 0.8, "track_present": False}
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (1.5, blip), (2.0, RIDER)])
    assert "fall_suspected" not in kinds(events)
    assert sm.state == RiderState.RIDING


def test_unknown_config_key_raises():
    import pytest

    from wakesurf_fall_detection import StateMachineConfig

    with pytest.raises(ValueError, match="track_lost_framez"):
        StateMachineConfig.from_dict({"track_lost_framez": 8})


def test_second_run_after_recovery_can_alert_again():
    sm = EventStateMachine()
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (3.0, SWIMMER),  # fall 1
            (3.0, RIDER),    # gets back up (RECOVERY -> RIDING)
            (3.0, SWIMMER),  # fall 2
        ],
    )
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 2
