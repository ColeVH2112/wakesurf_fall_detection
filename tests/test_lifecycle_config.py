"""configs/stages/dwell_v1.yaml keeps every lifecycle option off,
configs/stages/dwell_v2.yaml is a full copy of it with the lifecycle settings on,
and the live path (process_video) gives the same events as a replay under stage 2.
Stages 3 and 4 build on stage 2 (see tests/test_blink.py and tests/test_relock.py)."""

from pathlib import Path

import pytest
import yaml

from wakesurf_fall_detection import Detection

ROOT = Path(__file__).resolve().parents[1]
STAGE1, STAGE2 = "stages/dwell_v1.yaml", "stages/dwell_v2.yaml"
CANDIDATE_CHANGES = {
    "dwell.ride_evidence_s": 0.5,
    "dwell.ride_evidence_scope": "after_fall_calibrated",
    "dwell.edge_margin": 0.02,
    "dwell.edge_arm_scope": "evidence",
    "dwell.collapse_cue": "full",
    "dwell.collapse_hold_s": 0.4,
    "dwell.arm_gap_s": 0.2,
    "dwell.post_fall_arm_gate": False,
    "dwell.recovery_height_gate": False,
}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def test_stage_1_keeps_the_lifecycle_options_off():
    d = flat(load(STAGE1))
    assert d["dwell.ride_evidence_s"] == 0.0
    assert d["dwell.edge_margin"] == 0.0
    assert d["dwell.edge_arm_scope"] == "always"
    assert d["dwell.recovery_height_gate"] is True
    assert d["rider_lock.elect_min_aspect"] == 0.0
    assert d["rider_lock.elect_edge_margin"] == 0.0


def test_stage_2_is_stage_1_plus_the_lifecycle_settings():
    d, c = flat(load(STAGE1)), flat(load(STAGE2))
    assert set(d) == set(c)
    changed = {k: c[k] for k in d if c[k] != d[k]}
    assert changed == CANDIDATE_CHANGES


def test_every_config_parses():
    from wakesurf_fall_detection.evalkit.replay import finalize_config

    for name in (STAGE1, STAGE2, "stages/dwell_v3.yaml", "stages/dwell_v4.yaml", "default.yaml"):
        finalize_config(load(name))


FPS = 15
RIDER = (40.0, 20.0, 55.0, 60.0)  # upright, mid-frame
IN_WATER = (30.0, 25.0, 75.0, 60.0)  # the fallen rider re-boxed: squat, rider height


def scenario():
    phases = [(2 * FPS, RIDER), (1 * FPS, None), (3 * FPS, IN_WATER), (7 * FPS, None),
              (3 * FPS, RIDER), (2 * FPS, None)]
    out = []
    for n, box in phases:
        out.extend([box] * n)
    return out


class FakeDetector:
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, 0

    def __call__(self, frame):
        box = self.boxes[self.calls] if self.calls < len(self.boxes) else None
        self.calls += 1
        return [] if box is None else [Detection(xyxy=box, conf=0.9, cls="person")]


def test_process_video_matches_replay_under_stage_2(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.pipeline import FallDetectionPipeline

    boxes = scenario()
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (96, 72))
    for i in range(len(boxes)):
        w.write(np.full((72, 96, 3), i % 200 + 30, dtype=np.uint8))
    w.release()
    cfg = load(STAGE2)
    cfg.update(tracker={"kind": "simple"}, alerts={"sound": False}, clips={"enabled": False})
    live = FallDetectionPipeline(cfg, detector=FakeDetector(boxes)).process_video(path, quiet=True)
    sess = FallDetectionPipeline(cfg).make_session(FPS, 96, 72)
    replayed = []
    for i, box in enumerate(boxes):
        dets = [] if box is None else [Detection(xyxy=box, conf=0.9, cls="person")]
        replayed.extend(sess.step(i / FPS, dets).events)

    def sig(events):
        return [(e.kind, round(e.t, 6)) for e in events]

    assert sig(live) == sig(replayed)
    # One alert for the first fall: the fallen rider re-boxed in the water at
    # rider height cannot re-arm the machine. Stage 1 re-arms and alarms a
    # second time when that box goes. The rider back on the board re-arms, and alarms.
    assert [e.kind for e in live].count("rider_down") == 2
    cfg = load(STAGE1)
    cfg.update(tracker={"kind": "simple"})
    sess = FallDetectionPipeline(cfg).make_session(FPS, 96, 72)
    default = []
    for i, box in enumerate(boxes):
        dets = [] if box is None else [Detection(xyxy=box, conf=0.9, cls="person")]
        default.extend(sess.step(i / FPS, dets).events)
    assert [e.kind for e in default].count("rider_down") == 3
