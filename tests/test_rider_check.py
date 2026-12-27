"""The rider check: its crop, its checkpoint, the caches a replay reads, and the live pipeline built on it."""

import json
from dataclasses import replace

import numpy as np
import pytest

from wakesurf_fall_detection import Detection
from wakesurf_fall_detection.evalkit.cache import detections_at, load_cached_frames, split_tag
from wakesurf_fall_detection.pipeline import FallDetectionPipeline
from wakesurf_fall_detection.rider import CROP_SIZE, PAD_VALUE, RiderCheck, RiderCheckConfig, crop_square, view
from wakesurf_fall_detection.session import split_detections

cv2 = pytest.importorskip("cv2")
FPS, W, H = 15, 320, 180
FRAME = np.zeros((H, W, 3), np.uint8)


def person(box, conf=0.9, rider=None):
    return Detection(xyxy=box, conf=conf, cls="person", rider=rider)


# ---------------------------------------------------------------------- the crop


def test_crop_is_centered_and_twice_the_longer_side():
    img = np.zeros((400, 600, 3), np.uint8)
    img[150:250, 280:320] = 255  # the person: 40 x 100
    c = crop_square(img, (280, 150, 320, 250))
    assert c.shape == (CROP_SIZE, CROP_SIZE, 3)
    white = np.argwhere(c[..., 0] > 200)
    # 100 px of a 200 px square, in the middle: rows 32 to 96 of 128
    assert abs(white[:, 0].min() - 32) <= 1 and abs(white[:, 0].max() - 95) <= 1
    assert abs(white[:, 1].min() - 51) <= 1 and abs(white[:, 1].max() - 76) <= 1


def test_crop_outside_the_frame_is_gray():
    img = np.full((100, 100, 3), 200, np.uint8)
    c = crop_square(img, (60, 60, 100, 100))  # an 80 px square from (40, 40): a quarter of its sides hang over
    assert (c[:60, :60] == 200).all() and (c[100:] == PAD_VALUE).all() and (c[:, 100:] == PAD_VALUE).all()
    assert (crop_square(img, (500, 500, 540, 560)) == PAD_VALUE).all()


def test_view_takes_the_middle():
    c = np.zeros((128, 128, 3), np.uint8)
    c[32:96, 32:96] = 255
    v = view(c, 64, 1.0)
    assert v.shape == (64, 64, 3) and (v == 255).all()
    assert view(c, 128, 2.0) is c


# ---------------------------------------------------------------------- the checkpoint


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from wakesurf_fall_detection.rider import build_model

    torch.manual_seed(0)
    m = build_model("mobilenet_v3_small")
    p = tmp_path_factory.mktemp("w") / "tiny.pt"
    half = {k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}
    torch.save(dict(arch="mobilenet_v3_small", size=64, context=1.6, state=half), p)
    return str(p)


def test_several_networks_in_one_file_are_averaged(weights, tmp_path):
    import torch
    from wakesurf_fall_detection.rider import build_model

    one = torch.load(weights, weights_only=False)
    torch.manual_seed(1)
    other = {**one, "state": build_model("mobilenet_v3_small").state_dict()}
    both = {k: v for k, v in one.items() if k != "state"} | {"states": [one["state"], other["state"]]}
    crops = np.random.default_rng(0).integers(0, 255, (3, 64, 64, 3), np.uint8)
    got = []
    for name, ck in (("a", one), ("b", other), ("ab", both)):
        torch.save(ck, tmp_path / f"{name}.pt")
        got.append(np.array(RiderCheck(str(tmp_path / f"{name}.pt"), device="cpu").probabilities(crops)))
    assert not np.allclose(got[0], got[1], atol=1e-3)
    assert np.allclose(got[2], (got[0] + got[1]) / 2, atol=1e-5)


def test_rider_check_fills_in_people_only(weights):
    check = RiderCheck(weights, device="cpu", min_conf=0.2)
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)
    dets = [person((10, 10, 40, 90)), Detection((5, 5, 20, 20), 0.9, "surfboard"),
            person((100, 20, 140, 120), conf=0.1), person((200, 20, 240, 120), conf=0.2)]
    out = check(img, dets)
    assert [d.rider is not None for d in out] == [True, False, False, True]
    assert [replace(d, rider=None) for d in out] == dets
    assert all(0.0 <= d.rider <= 1.0 for d in out if d.rider is not None)
    # one box at a time gives the same answer as the batch
    assert check(img, [dets[3]])[0].rider == pytest.approx(out[3].rider, abs=1e-5)
    assert check(img, []) == []


def test_rider_check_config():
    assert RiderCheckConfig.from_dict({"weights": "x.pt"}).min_conf == 0.1
    for bad in ({"min_conf": 0.0}, {"min_conf": 1.5}, {"accept": 0.5}):
        with pytest.raises(ValueError):
            RiderCheckConfig.from_dict(bad)


# ---------------------------------------------------------------------- cached probabilities


@pytest.fixture()
def cache(tmp_path):
    d = tmp_path / "runs/cache/det/rider/m1"
    d.mkdir(parents=True)
    frames = [[[0, 0, 10, 20, 0.9, "person"], [5, 5, 9, 9, 0.8, "surfboard"]], [], [[1, 1, 5, 9, 0.15, "person"]]]
    (tmp_path / "runs/cache/det/v.json").write_text(json.dumps({"frames": frames}))
    np.save(d / "v.npy", np.array([0.75, 0.25], np.float32))
    return tmp_path


def test_combined_tag_attaches_the_probabilities(cache):
    assert split_tag("det+m1") == ("det", "m1") and split_tag("det") == ("det", None)
    fr = load_cached_frames("det+m1", "v", cache)
    assert detections_at(fr, 0, 0.1) == [person((0, 0, 10, 20), 0.9, 0.75), Detection((5, 5, 9, 9), 0.8, "surfboard")]
    assert detections_at(fr, 1, 0.1) == []
    assert detections_at(fr, 2, 0.1) == [person((1, 1, 5, 9), 0.15, 0.25)]
    assert detections_at(load_cached_frames("det", "v", cache), 0, 0.1)[0].rider is None


def test_combined_tag_fails_when_it_does_not_fit(cache):
    with pytest.raises(FileNotFoundError):
        load_cached_frames("det+other", "v", cache)
    np.save(cache / "runs/cache/det/rider/m1/v.npy", np.zeros(5, np.float32))
    from wakesurf_fall_detection.evalkit import cache as mod

    mod._load_frames_with_rider.cache_clear()
    with pytest.raises(ValueError, match="5 values for 2"):
        load_cached_frames("det+m1", "v", cache)


# ---------------------------------------------------------------------- the live pipeline


class ScriptedDetector:
    def __init__(self, frames):
        self.frames, self.i, self.shapes = frames, 0, []

    def __call__(self, frame):
        self.shapes.append(frame.shape[:2])
        out = self.frames[self.i] if self.i < len(self.frames) else []
        self.i += 1
        return out


class ByHeight:
    """Stands in for the model: a box taller than 60 px is a rider."""

    def __init__(self):
        self.seen = []

    def __call__(self, frame, dets):
        self.seen.append((frame.shape[:2], [d.xyxy for d in dets]))
        return [replace(d, rider=0.98 if d.xyxy[3] - d.xyxy[1] > 60 else 0.02) for d in dets]


def video(path, n):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        vw.write(np.full((H, W, 3), i % 255, np.uint8))
    vw.release()
    return path


def config(tmp_path, **kw):
    return {"decision": {"logic": "evidence"}, "clips": {"enabled": False}, "alerts": {"sound": False},
            "detector": {"conf": 0.25}, **kw}


def test_live_run_alerts_and_matches_a_replay(tmp_path):
    rider, weak, swimmer = person((140, 30, 180, 120)), person((140, 30, 180, 120), 0.15), person((150, 80, 170, 100), 0.7)
    # riding, a stretch seen only weakly, riding, then a fall with the swimmer boxed
    script = [[rider]] * 45 + [[weak]] * 30 + [[rider]] * 15 + [[swimmer]] * 45
    path = video(tmp_path / "v.mp4", len(script))
    seen = []
    live = FallDetectionPipeline(config(tmp_path), detector=ScriptedDetector(script), rider_check=ByHeight())
    ev = live.process_video(path, quiet=True, on_step=lambda st, fr: seen.append(st.features.doubt))
    assert [e.kind for e in ev] == ["run_started", "riding_started", "fall_suspected", "rider_down", "recovery_started"]
    down = next(e for e in ev if e.kind == "rider_down")
    assert down.t == pytest.approx(90 / FPS + 0.7, abs=1 / FPS + 1e-6)
    assert max(seen[:90]) == 0.0

    pipe = FallDetectionPipeline(config(tmp_path), detector=object(), rider_check=ByHeight())
    sess, check, replayed = pipe.make_session(FPS, W, H), ByHeight(), []
    for i, dets in enumerate(script):
        strong, low = split_detections(check(FRAME, dets), pipe.det_conf)
        replayed += sess.step(i / FPS, strong, weak=low).events
    assert [(e.kind, e.t) for e in replayed] == [(e.kind, e.t) for e in ev]


def test_roi_crops_the_detector_and_not_the_rider_check(tmp_path):
    path = video(tmp_path / "v.mp4", 3)
    det, check = ScriptedDetector([[person((10, 10, 40, 90))]] * 3), ByHeight()
    cfg = config(tmp_path, detector={"conf": 0.25, "roi": [0.25, 0.0, 1.0, 1.0]})
    FallDetectionPipeline(cfg, detector=det, rider_check=check).process_video(path, quiet=True)
    assert det.shapes == [(180, 240)] * 3
    assert check.seen == [((180, 320), [(90, 10, 120, 90)])] * 3


def test_missing_weights_stop_the_run(tmp_path):
    path = video(tmp_path / "v.mp4", 3)
    det = ScriptedDetector([[]] * 3)
    with pytest.raises(ValueError, match="needs rider_check.weights"):
        FallDetectionPipeline(config(tmp_path), detector=det).process_video(path, quiet=True)
    cfg = config(tmp_path, rider_check={"weights": "no/such/file.pt"})
    with pytest.raises(FileNotFoundError, match="not found"):
        FallDetectionPipeline(cfg, detector=det).process_video(path, quiet=True)


def test_real_checkpoint_runs_in_the_pipeline(tmp_path, weights):
    path = video(tmp_path / "v.mp4", 5)
    cfg = config(tmp_path, rider_check={"weights": weights}, detector={"conf": 0.25, "device": "cpu"})
    steps = []
    FallDetectionPipeline(cfg, detector=ScriptedDetector([[person((140, 30, 180, 120))]] * 5)).process_video(
        path, quiet=True, on_step=lambda st, fr: steps.append(st))
    assert len(steps) == 5 and all(0.0 < st.features.riding < 1.0 for st in steps)


def test_overlay_shows_the_probability(tmp_path):
    path = video(tmp_path / "v.mp4", 30)
    out = tmp_path / "o.mp4"
    det = ScriptedDetector([[person((140, 60, 180, 160)), person((10, 100, 40, 130))]] * 30)
    FallDetectionPipeline(config(tmp_path), detector=det, rider_check=ByHeight()).process_video(
        path, save_path=out, quiet=True)
    assert out.exists() and out.stat().st_size > 1000
