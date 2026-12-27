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


def test_pure_vanish_escalates_to_alert():
    """Rider disappears with zero corroborating evidence (no splash, no
    swimmer, no board — e.g. drifted out of frame). The suspicion holds
    instead of alerting at the normal window, then escalates: a missing
    rider during an active run cannot go unreported."""
    sm = EventStateMachine()
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (6.0, GONE)])
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    assert alerts[0].meta["reason"] == "track_lost"
    assert alerts[0].meta["escalated"] is True
    # suspicion ~0.5s after vanish, escalation at vanish_alert_s after that
    assert 4.0 <= alerts[0].t - 5.0 <= 5.5


def test_vanish_with_splash_alerts_at_normal_window():
    """A splash burst during the suspicion is independent corroboration —
    the vanish path alerts at the normal confirm window, not the slow
    escalation timeout."""
    sm = EventStateMachine()
    splash_gone = {"track_present": False, "splash_score": 0.4}
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (3.0, splash_gone)])
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    assert alerts[0].meta["escalated"] is False
    assert alerts[0].meta["corroboration"]["splash_peak"] >= 0.4
    assert alerts[0].t - 5.0 <= 2.5


def test_phantom_track_cannot_livelock_the_escalation():
    """Review-verified defect: after a vanish, a transient sub-threshold
    'person' track (whitecap/spray phantom) kept `lost` false and rolled the
    suspicion back, resetting the escalation clock forever. A phantom is not
    a rider — the missing-rider guarantee must still fire."""
    sm = EventStateMachine()
    phantom = {"track_present": True}  # a track exists; zero rider evidence
    events = run_frames(
        sm, [(2.0, SWIMMER), (3.0, RIDER), (1.0, GONE), (5.0, phantom)]
    )
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    assert alerts[0].meta["escalated"] is True
    assert "suspicion_cleared" not in kinds(events)  # phantom never rolled it back


def test_benign_occlusion_does_not_self_confirm():
    """A track loss with no evidence that ends with the rider reappearing
    upright (camera pan, glare) must never alert — the loss alone cannot
    confirm the suspicion it opened."""
    sm = EventStateMachine()
    events = run_frames(
        sm, [(2.0, SWIMMER), (3.0, RIDER), (2.5, GONE), (3.0, RIDER)]
    )
    assert "fall_suspected" in kinds(events)
    assert "rider_down" not in kinds(events)
    assert sm.state == RiderState.RIDING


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


def test_rapid_refire_within_cooldown_is_suppressed():
    """Churn guard: a second alert-worthy event inside alert_cooldown_s is
    emitted as rider_down_suppressed instead of spamming the driver."""
    sm = EventStateMachine()
    events = run_frames(
        sm,
        [
            (2.0, SWIMMER),
            (3.0, RIDER),
            (2.0, SWIMMER),  # fall 1 -> alert at ~6.5
            (1.0, RIDER),    # brief re-ride
            (3.0, SWIMMER),  # fall 2 at ~9.5 — only ~3s after alert 1
        ],
    )
    alerts = [e for e in events if e.kind == "rider_down"]
    suppressed = [e for e in events if e.kind == "rider_down_suppressed"]
    assert len(alerts) == 1
    assert len(suppressed) == 1
    assert sm.state == RiderState.RECOVERY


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


def test_class_flip_switch_off_stops_aspect_rule_opening_a_suspicion():
    """Control variant: with class_flip_opens False, a rider box read as a
    swimmer (track still present) opens nothing."""
    from wakesurf_fall_detection import StateMachineConfig

    sm = EventStateMachine(StateMachineConfig(class_flip_opens=False))
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (4.0, SWIMMER)])
    assert "fall_suspected" not in kinds(events)
    assert "rider_down" not in kinds(events)


def test_class_flip_switch_off_keeps_swimmer_as_corroboration():
    """The swimmer reading still confirms a track-loss suspicion."""
    from wakesurf_fall_detection import StateMachineConfig

    sm = EventStateMachine(StateMachineConfig(class_flip_opens=False))
    events = run_frames(sm, [(2.0, SWIMMER), (3.0, RIDER), (0.8, GONE), (3.0, SWIMMER)])
    alerts = [e for e in events if e.kind == "rider_down"]
    assert len(alerts) == 1
    assert alerts[0].meta["reason"] == "track_lost"
    assert alerts[0].meta["corroboration"]["swimmer"] is True
    assert alerts[0].meta["escalated"] is False


def test_class_flip_default_unchanged():
    from wakesurf_fall_detection import StateMachineConfig

    assert StateMachineConfig().class_flip_opens is True
    assert StateMachineConfig.from_dict({"class_flip_opens": False}).class_flip_opens is False


def test_warm_start_begins_in_riding():
    sm = EventStateMachine(warm=True)
    assert sm.state == RiderState.RIDING
    events = run_frames(sm, [(1.0, RIDER), (4.0, SWIMMER)])
    assert "run_started" not in kinds(events)
    assert "rider_down" in kinds(events)
