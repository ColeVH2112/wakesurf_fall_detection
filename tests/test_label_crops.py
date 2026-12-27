"""Training labels from ride times: which box is the rider when the camera cuts the rider off by the bottom edge."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/rider"))
import label_crops  # noqa: E402

W, H, FPS = 1280, 720, 15
JET_SKI = (900, 60, 950, 95)


def one_ride(other=JET_SKI, seconds=6, rider_top=300, rider_conf=0.8):
    """A rider whose feet are below the picture, and somebody else who is in the picture all the time. Returns the crops
    of the video as extract_crops.py stores them, and which of the boxes are the rider's."""
    rows = []
    for i in range(int(seconds * FPS)):
        x = 640 + 60 * np.sin(i / 20)
        rows.append((i, x - 90, rider_top, x + 90, H, rider_conf))
        rows.append((i, *other, 0.8))
    return crops(rows), np.arange(len(rows)) % 2 == 0


def crops(rows):
    r = np.array(rows, np.float64)
    return dict(frame=r[:, 0].astype(np.int32), box=r[:, 1:5].astype(np.float32), conf=r[:, 5].astype(np.float32),
                size=np.array((W, H)))


def window(*rides):
    return dict(id="mycam", group="stream", fps=FPS, rides=[(a, b, [], 0.0, 0.0) for a, b in rides or [(0.0, 6.0)]], skip=[])


def scores(rider):
    return np.where(rider, 0.7, 0.05).astype(np.float32)


def right(lab, rider):
    return (lab[rider] == 1).all() and (lab[~rider] == 0).all()


def test_scores_of_a_trained_check_keep_the_label_on_a_rider_who_is_cut_off():
    z, rider = one_ride()
    times_only = label_crops.label_video(window(), z)[0]
    assert (times_only[~rider] == 1).all(), "the ride times alone follow the jet ski here, which the scores are for"
    assert right(label_crops.label_video(window(), z, scores(rider))[0], rider)


def test_the_scores_are_only_a_hint():
    """The check does not know the rider for a second in the middle of the ride. Those boxes are what it has to learn,
    so they keep their label."""
    z, rider = one_ride()
    score = scores(rider)
    score[rider & (z["frame"] >= 40) & (z["frame"] < 55)] = 0.05
    assert right(label_crops.label_video(window(), z, score)[0], rider)


@pytest.mark.parametrize("other, rider_top, rider_conf", [
    ((20, 20, 320, H), 400, 0.8),  # somebody big at the stern does not set the rider's size
    ((1160, 480, 1240, 700), 400, 0.8),  # somebody who is all in the picture does not win because the rider is cut off
    ((1160, 290, 1240, 710), 300, 0.6),  # somebody of the rider's size whom the detector sees better
])
def test_somebody_else_near_the_boat_is_not_taken_for_the_rider(other, rider_top, rider_conf):
    z, rider = one_ride(other, rider_top=rider_top, rider_conf=rider_conf)
    assert right(label_crops.label_video(window(), z, scores(rider))[0], rider)


def several_rides(*rides):
    """Rides of 6 s that start every 10 s. swap: the jet ski comes first in every frame. small: a rider far behind the
    boat, all in the picture. known False: the check knows nobody. Returns the window, the crops, the scores and
    which of the boxes are the rider's."""
    parts, sc, who = [], [], []
    for k, r in enumerate(rides):
        z, rider = one_ride()
        if r.get("small"):
            z["box"][rider, 1], z["box"][rider, 3] = 300, 410
        order = np.arange(len(rider)).reshape(-1, 2)[:, ::-1 if r.get("swap") else 1].ravel()
        parts.append({"frame": z["frame"] + 150 * k, "box": z["box"][order], "conf": z["conf"][order]})
        who.append(rider[order])
        sc.append(scores(who[-1]) if r.get("known", True) else np.full(len(rider), 0.05, np.float32))
    z = {k: np.concatenate([p[k] for p in parts]) for k in ("frame", "box", "conf")} | {"size": np.array((W, H))}
    w = window(*[(10.0 * k, 10.0 * k + 6.0) for k in range(len(rides))])
    return w, z, np.concatenate(sc), np.concatenate(who)


def test_every_ride_is_labeled_with_the_scores_of_its_own_boxes():
    w, z, score, rider = several_rides({}, {"swap": True})
    assert right(label_crops.label_video(w, z, score)[0], rider)


def test_a_ride_the_check_does_not_know_goes_by_the_size_in_the_other_rides():
    """Those are the rides there is most to learn from."""
    w, z, score, rider = several_rides({}, {"swap": True}, {"swap": True}, {"swap": True, "known": False})
    assert right(label_crops.label_video(w, z, score)[0], rider)


def test_a_ride_that_shows_the_size_of_its_rider_goes_by_that():
    w, z, score, rider = several_rides({}, {}, {"small": True})
    assert right(label_crops.label_video(w, z, score)[0], rider)


def run_main(monkeypatch, tmp_path, z, score, rides=()):
    np.savez(tmp_path / "mycam.npz", **z)
    np.save(tmp_path / "mycam.npy", score)
    monkeypatch.setattr(label_crops, "load_windows", lambda: [window(*rides)])
    monkeypatch.setattr(sys, "argv", ["label_crops.py", "mycam", "--crops", str(tmp_path), "--scores", str(tmp_path)])
    label_crops.main()


def test_scores_of_other_detections_are_refused(monkeypatch, tmp_path):
    z, rider = one_ride()
    with pytest.raises(SystemExit, match="179 scores for 180 crops"):
        run_main(monkeypatch, tmp_path, z, scores(rider)[:-1])
    assert not (tmp_path / "mycam.labels.npz").exists()


def test_rides_without_a_rider_are_named(monkeypatch, tmp_path, capsys):
    """The check knows nobody in the whole video, so nothing says how big the rider is."""
    w, z, score, _ = several_rides({"known": False}, {"known": False})
    run_main(monkeypatch, tmp_path, z, score, [(0.0, 6.0), (10.0, 16.0)])
    assert "no rider found in ride 1, 2, so" in capsys.readouterr().out
    assert not (np.load(tmp_path / "mycam.labels.npz")["label"] == 1).any()
