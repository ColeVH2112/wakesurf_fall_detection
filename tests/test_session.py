"""DetectionSession: the per-frame logic without a video, and its agreement
with process_video, plus the config switches that select each mode."""

import dataclasses

import pytest

from wakesurf_fall_detection import (
    AbsenceDwellMachine,
    Detection,
    DetectionSession,
    EventStateMachine,
    RiderState,
    SessionSettings,
)
import wakesurf_fall_detection.session as session_mod

FPS = 15
H = 72
SWIMMER_BOX = (30.0, 40.0, 50.0, 50.0)
RIDER_BOX = (40.0, 20.0, 55.0, 60.0)


def script(phases):
    out = []
    for n, box in phases:
        out.extend([box] * n)
    return out


def dets(box):
    return [] if box is None else [Detection(xyxy=box, conf=0.9, cls="person")]


def fall_scenario():
    return [(2 * FPS, SWIMMER_BOX), (4 * FPS, RIDER_BOX), (2 * FPS, None), (3 * FPS, SWIMMER_BOX)]


def replay(settings, boxes, fps=FPS, warm=False):
    sess = DetectionSession(settings, fps=fps, frame_height=H, warm=warm)
    events, steps = [], []
    for i, box in enumerate(boxes):
        st = sess.step(i / fps, dets(box))
        steps.append(st)
        events.extend(st.events)
    return sess, events, steps


def simple(**kw):
    return SessionSettings.from_config({"tracker": {"kind": "simple"}, **kw})


def test_default_settings_keep_the_original_design():
    s = SessionSettings.from_config({})
    assert s.logic == "rule" and s.lock_policy == "state" and s.assume_upright is False
    sess = DetectionSession(s, fps=FPS, frame_height=H)
    assert isinstance(sess.machine, EventStateMachine)
    assert sess.selector.policy == "state"


def test_config_selects_dwell_and_age():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age", "lock_after_s": 0.4})
    sess = DetectionSession(s, fps=FPS, frame_height=H)
    assert isinstance(sess.machine, AbsenceDwellMachine)
    assert sess.selector.policy == "age" and sess.selector.lock_after_s == 0.4


@pytest.mark.parametrize(
    "cfg",
    [
        {"decision": {"logic": "magic"}},
        {"rider_lock": {"policy": "sticky"}},
        {"rider_lock": {"lock_after": 0.5}},
        {"features": {"upright": True}},
        {"dwell": {"vanish": 0.2}},
    ],
)
def test_bad_config_fails_loudly(cfg):
    with pytest.raises(ValueError):
        SessionSettings.from_config(cfg)


def test_rule_session_detects_scripted_fall():
    _, events, _ = replay(simple(), script(fall_scenario()))
    kinds = [e.kind for e in events]
    assert kinds[:3] == ["run_started", "riding_started", "fall_suspected"]
    assert "rider_down" in kinds


def test_dwell_age_session_detects_scripted_fall_fast():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age"})
    _, events, _ = replay(s, script(fall_scenario()))
    down = next(e for e in events if e.kind == "rider_down")
    # Vanish at 6.0 s: suspect at 6.2, confirm 0.5 s later (one frame of slack each).
    assert 6.7 - 1e-9 <= down.t <= 6.7 + 2 / FPS + 1e-9


def test_step_result_carries_everything():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age"})
    _, _, steps = replay(s, script(fall_scenario()))
    st = steps[3 * FPS]
    assert st.primary is not None and st.locked_id == st.primary.track_id
    assert st.features.track_present and st.state == RiderState.RIDING
    assert st.tracks and st.frame_idx is None


def test_age_lock_released_at_end_of_run_and_next_rider_elected():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age"})
    rider2 = (10.0, 10.0, 22.0, 50.0)
    boxes = script(
        [(3 * FPS, RIDER_BOX), (8 * FPS, None), (2 * FPS, rider2)]  # ride, fall+pickup, next rider
    )
    sess, events, steps = replay(s, boxes)
    kinds = [e.kind for e in events]
    assert "rider_down" in kinds and "recovery_complete" in kinds
    done = next(e for e in events if e.kind == "recovery_complete")
    after = [st for st in steps if st.t > done.t]
    assert after[0].locked_id is None  # released
    assert sess.selector.locked_id is not None
    assert steps[-1].primary is not None and steps[-1].primary.xyxy == rider2


@pytest.mark.parametrize("gate", [True, False])
def test_reboxed_swimmer_cannot_rearm_after_lock_release(gate):
    """Regression: after a fall the age lock is released and elects the fallen
    rider's small swimmer box (too far to be re-acquired) as a new track. With
    the post-fall gate that track cannot arm, so there is no duplicate alarm."""
    fps, fh = 30, 720
    rider = (600.0, 300.0, 650.0, 400.0)  # 100 px tall
    swimmer = (100.0, 600.0, 120.0, 620.0)  # 20 px, far from the rider's last box
    s = simple(
        decision={"logic": "dwell"},
        rider_lock={"policy": "age"},
        dwell={"post_fall_arm_gate": gate},
    )
    sess = DetectionSession(s, fps=fps, frame_height=fh)
    events, steps = [], []
    for i in range(20 * fps):
        t = i / fps
        boxes = ([rider] if t < 3.0 else []) + ([swimmer] if 5.0 <= t < 14.0 else [])
        st = sess.step(t, [Detection(xyxy=b, conf=0.9, cls="person") for b in boxes])
        steps.append(st)
        events.extend(st.events)
    kinds = [e.kind for e in events]
    done = next(e for e in events if e.kind == "recovery_complete")
    swimmer_locked = [st for st in steps if st.t > done.t and st.locked_id is not None]
    assert swimmer_locked and swimmer_locked[0].primary.xyxy == swimmer
    if gate:
        assert kinds.count("rider_down") == 1, kinds
        assert not any(e.kind == "riding_started" and e.t > done.t for e in events)
        assert kinds[-1] == "start_abandoned" and steps[-1].locked_id is None
    else:
        assert kinds.count("rider_down") == 2  # the failure the gate exists for


def test_start_abandoned_releases_age_lock():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age"})
    boxes = script([(FPS * 6 // 10, RIDER_BOX), (5 * FPS, None)])  # 0.6 s: locks but never arms
    _, events, steps = replay(s, boxes)
    assert [e.kind for e in events] == ["run_started", "start_abandoned"]
    assert any(st.locked_id is not None for st in steps)
    assert steps[-1].locked_id is None


def test_warm_session_rule_machine_starts_riding():
    _, events, steps = replay(simple(), script([(FPS, RIDER_BOX), (3 * FPS, None)]), warm=True)
    assert steps[0].state in (RiderState.RIDING, RiderState.FALL_SUSPECTED)
    assert "run_started" not in [e.kind for e in events]
    assert "fall_suspected" in [e.kind for e in events]


def test_warm_session_dwell_arms_quickly():
    s = simple(decision={"logic": "dwell"}, rider_lock={"policy": "age", "lock_after_s": 0.0})
    _, events, _ = replay(s, script([(FPS // 2, RIDER_BOX), (2 * FPS, None)]), warm=True)
    assert "rider_down" in [e.kind for e in events]
    _, cold, _ = replay(s, script([(FPS // 2, RIDER_BOX), (2 * FPS, None)]))
    assert "rider_down" not in [e.kind for e in cold]


def test_splash_skipped_without_frame_or_for_dwell(monkeypatch):
    calls = []
    monkeypatch.setattr(session_mod, "compute_splash_score", lambda f, b: calls.append(1) or 0.0)
    boxes = script(fall_scenario())
    # Rule machine, no frame: never computed.
    replay(simple(), boxes)
    assert calls == []
    # Dwell machine, frames given: never computed.
    s = simple(decision={"logic": "dwell"})
    sess = DetectionSession(s, fps=FPS, frame_height=H)
    for i, box in enumerate(boxes):
        sess.step(i / FPS, dets(box), frame=object())
    assert calls == []
    # Rule machine with frames: computed while hot.
    sess = DetectionSession(simple(), fps=FPS, frame_height=H)
    for i, box in enumerate(boxes):
        sess.step(i / FPS, dets(box), frame=object())
    assert calls


def test_assume_upright_reaches_the_extractor():
    s = simple(features={"assume_upright": True})
    _, _, steps = replay(s, script([(FPS, SWIMMER_BOX)]))
    assert steps[-1].features.person_in_water_conf == 0.0
    assert steps[-1].features.rider_up_conf > 0.5


# --- agreement with process_video (needs cv2 for real video I/O) ---


def _video(tmp_path, n, size=(96, 72)):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), (i * 3 % 200 + 30), dtype=np.uint8))
    w.release()
    return path


class FakeDetector:
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, 0

    def __call__(self, frame):
        box = self.boxes[self.calls] if self.calls < len(self.boxes) else None
        self.calls += 1
        return dets(box)


def _sig(events):
    return [(e.kind, round(e.t, 6), e.state_from, e.state_to) for e in events]


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"decision": {"logic": "dwell"}, "rider_lock": {"policy": "age"}},
        {"decision": {"logic": "dwell"}, "rider_lock": {"policy": "state"}},
        {"decision": {"logic": "rule"}, "rider_lock": {"policy": "age"}},
    ],
)
def test_session_replay_matches_process_video(tmp_path, extra):
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    cfg = {"tracker": {"kind": "simple"}, "alerts": {"sound": False}, "clips": {"enabled": False}}
    cfg.update(extra)
    pipe = FallDetectionPipeline(cfg, detector=FakeDetector(boxes))
    seen = []
    via_video = pipe.process_video(video, quiet=True, on_step=lambda st, fr: seen.append(st))
    assert len(seen) == len(boxes)
    assert [st.frame_idx for st in seen] == list(range(len(boxes)))

    sess = FallDetectionPipeline(cfg).make_session(FPS, 96, 72)
    replayed = []
    for i, box in enumerate(boxes):
        replayed.extend(sess.step(i / FPS, dets(box)).events)
    assert _sig(replayed) == _sig(via_video)
    assert "rider_down" in [e.kind for e in via_video]


def test_on_step_frame_stays_raw_when_saving_overlay(tmp_path):
    """Regression: the overlay for --save used to be drawn in place on the
    frame already handed to on_step, so a caller's buffer got annotated frames."""
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    cfg = {"tracker": {"kind": "simple"}, "alerts": {"sound": False}, "clips": {"enabled": False}}
    kept = []
    FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(
        video,
        quiet=True,
        save_path=tmp_path / "out.mp4",
        on_step=lambda st, fr: kept.append((fr, fr.copy())),
    )
    assert len(kept) == len(boxes)
    assert all(np.array_equal(fr, snap) for fr, snap in kept)
    assert (tmp_path / "out.mp4").exists()


def test_process_video_frame_range_times_from_start_frame(tmp_path):
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    lead = [None] * 20
    boxes = script(fall_scenario())
    video = _video(tmp_path, len(lead) + len(boxes) + 10)
    cfg = {"tracker": {"kind": "simple"}, "alerts": {"sound": False}, "clips": {"enabled": False}}
    # The fake detector ignores pixels, so frames [0, n) and [lead, lead + n)
    # see identical detections; only the time origin and frame indices differ.
    full = FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(
        video, quiet=True, end_frame=len(boxes)
    )
    steps = []
    ranged = FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(
        video,
        quiet=True,
        start_frame=len(lead),
        end_frame=len(lead) + len(boxes),
        on_step=lambda st, fr: steps.append(st),
    )
    assert len(steps) == len(boxes)
    assert steps[0].frame_idx == len(lead) and steps[0].t == 0.0
    assert _sig(ranged) == _sig(full)


def test_process_video_rejects_bad_range(tmp_path):
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    video = _video(tmp_path, 5)
    pipe = FallDetectionPipeline({"tracker": {"kind": "simple"}}, detector=FakeDetector([]))
    with pytest.raises(ValueError, match="frame range"):
        pipe.process_video(video, quiet=True, start_frame=4, end_frame=2)


def test_dwell_v4_yaml_runs_dwell_age_end_to_end(tmp_path):
    """configs/stages/dwell_v4.yaml selects the dwell rule + age lock; it must alert."""
    from wakesurf_fall_detection.pipeline import DEFAULT_CONFIG, FallDetectionPipeline, load_config

    if not DEFAULT_CONFIG.exists():
        pytest.skip("no source checkout")
    cfg = load_config(DEFAULT_CONFIG.parent / "stages/dwell_v4.yaml")
    assert cfg["decision"]["logic"] == "dwell" and cfg["rider_lock"]["policy"] == "age"
    cfg["tracker"] = {"kind": "simple"}
    cfg["alerts"] = {"sound": False}
    cfg["clips"] = {"enabled": False}
    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    events = FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(video, quiet=True)
    assert "rider_down" in [e.kind for e in events]


class FakeRiderCheck:
    """Calls every person box a rider."""

    def __call__(self, frame, dets):
        return [dataclasses.replace(d, rider=1.0) for d in dets]


def test_default_yaml_runs_the_rider_check_end_to_end(tmp_path):
    """configs/default.yaml selects the rider check + evidence machine; it must alert once."""
    from wakesurf_fall_detection.pipeline import DEFAULT_CONFIG, FallDetectionPipeline, load_config

    if not DEFAULT_CONFIG.exists():
        pytest.skip("no source checkout")
    cfg = load_config(None)
    assert cfg["decision"]["logic"] == "evidence" and cfg["rider_check"]["weights"]
    cfg["alerts"] = {"sound": False}
    cfg["clips"] = {"enabled": False}
    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    pipe = FallDetectionPipeline(cfg, detector=FakeDetector(boxes), rider_check=FakeRiderCheck())
    events = pipe.process_video(video, quiet=True)
    assert [e.kind for e in events].count("rider_down") == 1


def test_early_warning_fires_on_suspicion(tmp_path, capsys):
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    cfg = {
        "tracker": {"kind": "simple"},
        "clips": {"enabled": False},
        "alerts": {"sink": "console", "early_warning": True},
        "decision": {"logic": "dwell"},
        "rider_lock": {"policy": "age"},
    }
    FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(video, quiet=True)
    out = capsys.readouterr().out
    assert "fall suspected" in out and "RIDER DOWN" in out
    assert out.index("fall suspected") < out.index("RIDER DOWN")


def test_early_warning_off_by_default(tmp_path, capsys):
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    boxes = script(fall_scenario())
    video = _video(tmp_path, len(boxes))
    cfg = {"tracker": {"kind": "simple"}, "clips": {"enabled": False}, "alerts": {"sink": "console"}}
    FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(video, quiet=True)
    out = capsys.readouterr().out
    assert "fall suspected" not in out and "RIDER DOWN" in out
