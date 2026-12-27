"""evalkit end to end on a tiny synthetic dataset: scripted cached detections are
replayed through the real DetectionSession, scored, swept and compared, with no
video file anywhere (frame sizes come from the probe store)."""

import csv
import json

import pytest

from wakesurf_fall_detection.evalkit.cache import write_cache
from wakesurf_fall_detection.evalkit.compare import compare_runs
from wakesurf_fall_detection.evalkit.datasets import load_segments
from wakesurf_fall_detection.evalkit.replay import replay_segment, resolve_config, segment_warm
from wakesurf_fall_detection.evalkit.runner import run_eval, score_run
from wakesurf_fall_detection.evalkit.sweep import ReplayTracker, compute_tracks, run_sweep
from wakesurf_fall_detection.pipeline import FallDetectionPipeline

TAG = "synthetic"
FPS = 10.0
RIDER = [80.0, 20.0, 100.0, 80.0, 0.9, "person"]  # 0.6 of the 100 px frame height
BOARD = [70.0, 75.0, 110.0, 82.0, 0.8, "surfboard"]
FAINT = [10.0, 10.0, 14.0, 20.0, 0.1, "person"]  # below the 0.25 threshold
PROTOTYPE_TRACE_KEYS = {
    "t", "rider_up_conf", "person_in_water_conf", "board_loose_conf", "track_present",
    "time_since_track", "box_height_frac", "box_height_rel_vel", "splash_score",
    "primary", "primary_id", "n_dets", "state",
}
NULL_LOG = lambda *_: None  # noqa: E731


@pytest.fixture()
def root(tmp_path):
    """A repo-shaped folder: labels, a config, cached boxes and probed video sizes."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "c.yaml").write_text(
        "decision: {logic: dwell}\n"
        "rider_lock: {policy: age, lock_after_s: 0.5}\n"
        "tracker: {kind: simple}\n"
        "detector: {conf: 0.25}\n"
    )
    labels = tmp_path / "data" / "labels" / "eval"
    labels.mkdir(parents=True)
    segs = [
        {   # rider up for 4 s of the shot, then gone: one wipeout at t = 4.0
            "seg_id": "fall", "clip_id": "vidA", "source": "A", "path": "data/vidA.mp4",
            "f0": 5, "f1": 75, "fps": FPS, "kind": "wakesurf", "slow_motion": False,
            "riding": [[0.0, 4.0]], "starts_riding": True,
            "falls": [{"t": 4.0, "type": "wipeout", "post_s": 3.0, "pre_ride_s": 4.0,
                       "starts_riding": True}],
        },
        {   # 6 s of riding with a one-frame detector blip: must not alarm
            "seg_id": "ride", "clip_id": "vidB", "source": "B", "path": "data/vidB.mp4",
            "f0": 0, "f1": 60, "fps": FPS, "kind": "wakesurf", "slow_motion": False,
            "riding": [[0.0, 6.0]], "starts_riding": True, "falls": [],
        },
    ]
    (labels / "synth.segments.json").write_text(json.dumps(segs))
    vid_a = [[RIDER, BOARD, FAINT] if i < 45 else [BOARD, FAINT] for i in range(80)]
    vid_b = [[] if i == 30 else [RIDER] for i in range(60)]
    cache = tmp_path / "runs" / "cache"
    write_cache(cache / TAG / "vidA.json", "w.pt", 960, 0.05, vid_a)
    write_cache(cache / TAG / "vidB.json", "w.pt", 960, 0.05, vid_b)
    (cache / "_videos.json").write_text(json.dumps({
        "vidA": {"fps": FPS, "width": 200, "height": 100, "frames": 80},
        "vidB": {"fps": FPS, "width": 200, "height": 100, "frames": 60},
    }))
    return tmp_path


def _run(root, name, sets=None, mode="cold", **kw):
    return run_eval(name, TAG, root / "configs" / "c.yaml", sets or {}, mode=mode, jobs=1,
                    root=root, log=NULL_LOG, **kw)


def test_run_writes_every_output_and_detects_the_fall(root):
    summary = _run(root, "base", description="synthetic")
    out = root / "runs" / "eval" / "base"
    results = json.loads((out / "results.json").read_text())
    assert set(results) == {"results"}
    by = {r["seg_id"]: r for r in results["results"]}
    kinds = [(e["kind"], e["t"]) for e in by["fall"]["events"]]
    sus = next(t for k, t in kinds if k == "fall_suspected")
    down = next(t for k, t in kinds if k == "rider_down")
    # Box gone from t = 4.0 (frame 45 of the video, shot starts at frame 5).
    assert sus == pytest.approx(4.2, abs=1e-6)
    assert down == pytest.approx(4.7, abs=1e-6)
    assert not any(e["kind"] == "rider_down" for e in by["ride"]["events"])
    assert summary["TRIGGER_recall"] == "1/1" and summary["ALERT_recall"] == "1/1"
    assert summary["false_alarms"] == 0 and summary["ANY_WARNING_recall"] == "1/1"
    assert summary["ALERT_recall_enough_footage"] == "1/1"

    meta = json.loads((out / "run.json").read_text())
    assert meta["name"] == "base" and meta["description"] == "synthetic"
    assert meta["datasets"] == ["data/labels/eval/synth.segments.json"]
    assert meta["detector"] == TAG and meta["mode"] == "cold"
    assert meta["frames_decoded"] is False  # the dwell machine never needs pixels
    assert meta["config"]["decision"]["logic"] == "dwell"
    assert meta["config"]["detector"]["conf"] == 0.25
    assert meta["min_alert_delay_s"] == pytest.approx(0.7)
    assert {"rev", "dirty", "untracked_src", "src_sha256"} <= set(meta["git"])
    assert meta["class_map"] is None and meta["videos_without_person_class"] == []

    trace = json.loads((out / "traces" / "fall.json").read_text())
    assert len(trace) == 70 and trace[0]["t"] == 0.0
    assert PROTOTYPE_TRACE_KEYS <= set(trace[0])
    assert trace[0]["n_dets"] == 2  # the faint box is under the threshold
    assert trace[20]["primary"] == [80.0, 20.0, 100.0, 80.0]
    assert trace[20]["box_height_frac"] == pytest.approx(0.6)
    assert trace[45]["primary"] is None and trace[45]["state"] == "fall_suspected"

    scored = json.loads((out / "scored.json").read_text())
    assert set(scored) == {"summary", "rows"}
    assert score_run("base", root=root)[0] == summary


def test_lower_threshold_and_overrides_change_the_replay(root):
    # With the faint box admitted the age lock may pick it, but the rider is
    # still the longest-detected track, so the fall is still found.
    assert _run(root, "low", conf=0.05)["TRIGGER_recall"] == "1/1"
    meta = json.loads((root / "runs" / "eval" / "low" / "run.json").read_text())
    assert meta["config"]["detector"]["conf"] == 0.05
    # A confirm delay longer than the footage left after the fall: no alert.
    slow = _run(root, "slow", {"dwell.confirm_s": 3.5})
    assert slow["ALERT_recall"] == "0/1" and slow["TRIGGER_recall"] == "1/1"
    assert slow["ALERT_recall_enough_footage"] == "0/0"  # 3.7 s path, 3.0 s of footage


def test_warm_mode_only_where_labels_say_riding(root):
    segs, _ = load_segments(None, root)
    assert segment_warm(segs[0], "warm") and not segment_warm(segs[0], "cold")
    assert not segment_warm(dict(segs[0], starts_riding=False), "warm")
    with pytest.raises(ValueError):
        segment_warm(segs[0], "hot")
    _run(root, "warm", mode="warm")
    res = json.loads((root / "runs" / "eval" / "warm" / "results.json").read_text())
    assert all(r["warm"] for r in res["results"])


def test_rule_machine_needs_frames_unless_told_not_to(root):
    cfg = resolve_config(root / "configs" / "c.yaml", {"decision.logic": "rule"})
    pipe = FallDetectionPipeline(cfg)
    seg = load_segments(None, root)[0][0]
    with pytest.raises(FileNotFoundError, match="splash"):
        replay_segment(pipe, seg, TAG, 0.25, False, decode="auto", root=root)
    events, trace, decoded = replay_segment(pipe, seg, TAG, 0.25, False, decode="never",
                                            root=root)
    assert decoded is False and len(trace) == 70
    assert all(r["splash_score"] == 0.0 for r in trace)


@pytest.mark.parametrize("kind", ["simple", "bytetrack"])
def test_precomputed_tracks_replay_identically(root, kind):
    pytest.importorskip("supervision") if kind == "bytetrack" else None
    cfg = resolve_config(root / "configs" / "c.yaml", {"tracker.kind": kind})
    pipe = FallDetectionPipeline(cfg)
    for seg in load_segments(None, root)[0]:
        live = replay_segment(pipe, seg, TAG, 0.05, False, root=root)
        tracks = compute_tracks(seg, TAG, 0.05, kind, root)
        cached = replay_segment(pipe, seg, TAG, 0.05, False, root=root,
                                tracker=ReplayTracker(tracks))
        assert cached[0] == live[0] and cached[1] == live[1]


def test_sweep_rows_match_full_runs(root):
    spec = root / "spec.yaml"
    spec.write_text(
        f"tag: {TAG}\n"
        f"config: {root / 'configs' / 'c.yaml'}\n"
        "evaluations:\n"
        "  - {name: synth_cold, datasets: [synth], mode: cold}\n"
        "grid:\n"
        "  dwell.confirm_s: [0.5, 3.5]\n"
        "settings:\n"
        "  - {detector.conf: 0.05}\n"
    )
    out = run_sweep(spec, out=root / "s.csv", jobs=1, root=root, log=NULL_LOG)
    rows = list(csv.DictReader(open(out)))
    assert [r["dwell.confirm_s"] for r in rows] == ["0.5", "3.5", ""]
    assert rows[2]["detector.conf"] == "0.05"
    base = _run(root, "b05")
    assert rows[0]["synth_cold.ALERT_recall"] == base["ALERT_recall"] == "1/1"
    assert rows[1]["synth_cold.ALERT_recall"] == "0/1"
    assert rows[0]["synth_cold.TRIGGER_recall_frac"] == "1.0"
    assert rows[0]["total.any_warning_hits"] == "1"
    with pytest.raises(ValueError):
        spec.write_text(f"tag: {TAG}\nconfig: {root / 'configs' / 'c.yaml'}\n"
                        "settings:\n  - {dwell.not_a_key: 1}\n")
        run_sweep(spec, out=root / "bad.csv", jobs=1, root=root, log=NULL_LOG)


def test_compare_reports_the_lost_alert(root):
    _run(root, "fast")
    _run(root, "slow", {"dwell.confirm_s": 3.5})
    text = compare_runs("fast", "slow", root=root)
    assert "alert lost" in text
    assert "alert    A 1/1  B 0/1  B gained 0, lost 1  exact McNemar p = 1" in text
    assert "warned   A 1/1  B 1/1" in text
    same = compare_runs("fast", "fast", root=root)
    assert "lost" not in same.split("\n\n")[0] and "B gained 0, lost 0" in same


def test_custom_class_names_need_a_class_map(root):
    # Regression: a fine-tuned model's own class names replayed with no tracked
    # person and no warning. Now the run warns, and --class-map fixes it.
    renamed = [[[*b[:5], "rider" if b[5] == "person" else b[5]] for b in fr]
               for fr in json.loads((root / "runs" / "cache" / TAG / "vidA.json").read_text())
               ["frames"]]
    write_cache(root / "runs" / "cache" / "ft" / "vidA.json", "ft.pt", 960, 0.05, renamed)
    logs = []
    plain = run_eval("ft-plain", "ft", root / "configs" / "c.yaml", {}, only=["fall"], jobs=1,
                     root=root, log=logs.append)
    assert plain["TRIGGER_recall"] == "0/1"
    assert any("WARNING" in m and "vidA" in m for m in logs)
    mapped = run_eval("ft-mapped", "ft", root / "configs" / "c.yaml", {}, only=["fall"], jobs=1,
                      root=root, log=NULL_LOG, class_map={"rider": "person"},
                      keep=frozenset({"person", "surfboard"}))
    assert mapped["TRIGGER_recall"] == "1/1" and mapped["ALERT_recall"] == "1/1"
    meta = json.loads((root / "runs" / "eval" / "ft-mapped" / "run.json").read_text())
    assert meta["class_map"] == {"rider": "person"} and meta["keep"] == ["person", "surfboard"]
    assert meta["videos_without_person_class"] == []


def _holdout_root(root):
    """The synthetic labels split into a training set and a sealed "cwsa2test" set."""
    labels = root / "data" / "labels" / "eval"
    segs = json.loads((labels / "synth.segments.json").read_text())
    (labels / "synth.segments.json").write_text(json.dumps([segs[1]]))
    (labels / "cwsa2test.segments.json").write_text(json.dumps([segs[0]]))
    spec = root / "spec.yaml"
    spec.write_text(
        f"tag: {TAG}\n"
        f"config: {root / 'configs' / 'c.yaml'}\n"
        "evaluations:\n"
        "  - {name: train, datasets: [synth], mode: cold}\n"
        "  - {name: test, datasets: [cwsa2test], mode: cold}\n"
        "grid:\n"
        "  dwell.confirm_s: [0.5, 3.5]\n"
    )
    return spec


def test_sweep_never_ranks_on_held_out_data(root):
    # Regression: the example sweep scored and ranked every setting on CWSA.
    spec = _holdout_root(root)
    logs = []
    out = run_sweep(spec, out=root / "h.csv", jobs=1, root=root, log=logs.append)
    rows = list(csv.DictReader(open(out)))
    assert not any(k.startswith(("test.", "holdout.")) for k in rows[0])
    assert any("skipping held-out evaluation 'test'" in m for m in logs)
    assert rows[0]["total.any_warning_n"] == "0"  # the only fall is in the held-out set

    logs.clear()
    out = run_sweep(spec, out=root / "h2.csv", jobs=1, root=root, log=logs.append,
                    include_holdout=True)
    rows = list(csv.DictReader(open(out)))
    assert rows[0]["holdout.test.ALERT_recall"] == "1/1"
    assert rows[1]["holdout.test.ALERT_recall"] == "0/1"
    assert all(r["total.any_warning_n"] == "0" for r in rows)  # still not in the totals
    assert any("ranked on train)" in m for m in logs)

    spec.write_text(spec.read_text().replace("mode: cold}\ngrid", "mode: cold, holdout: false}"
                                             "\ngrid"))
    logs.clear()
    out = run_sweep(spec, out=root / "h3.csv", jobs=1, root=root, log=logs.append)
    rows = list(csv.DictReader(open(out)))
    assert any("tuned on the test set" in m for m in logs)
    assert rows[0]["total.any_warning_n"] == "1"


def test_sweep_rejects_a_misspelled_override_before_running(root):
    spec = root / "bad.yaml"
    for bad in ("dwel.vanish_s: [0.1]", "decision.logc: [rule]", "dwell.vanish_s: [abc]"):
        spec.write_text(f"tag: {TAG}\nconfig: {root / 'configs' / 'c.yaml'}\n"
                        f"grid:\n  {bad}\n")
        with pytest.raises(ValueError):
            run_sweep(spec, out=root / "bad.csv", jobs=1, root=root, log=NULL_LOG)
        assert not (root / "bad.csv").exists()
