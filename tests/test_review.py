"""Results viewer: build a site and cards from a tiny synthetic run and check what they contain."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wakesurf_fall_detection.review import build, score_segment, summarize
from wakesurf_fall_detection.review.__main__ import main
from wakesurf_fall_detection.review.clips import _boxes, write_clips
from wakesurf_fall_detection.review.media import FFMPEG, is_playable, probe
from wakesurf_fall_detection.review.outcomes import (
    GROUP_ORDER,
    TraceView,
    event_class,
    explain_missed,
    failure_items,
    group_items,
)
from wakesurf_fall_detection.review.runs import load_run

cv2 = pytest.importorskip("cv2")
FPS = 10.0
W, H = 160, 120
HAS_FFMPEG = bool(shutil.which("ffmpeg") or Path(FFMPEG).exists())
FFMPEG_EXE = FFMPEG if Path(FFMPEG).exists() else shutil.which("ffmpeg")
REVIEW = Path(__file__).resolve().parents[1] / "src/wakesurf_fall_detection/review"


def _write_video(path: Path, n: int) -> None:
    """MPEG-4 Part 2 in mp4: not browser-playable, so the build must make an H.264 proxy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        img = np.full((H, W, 3), 40, np.uint8)
        cv2.rectangle(img, (60, 20 + i % 5), (90, 100), (255, 255, 255), -1)
        vw.write(img)
    vw.release()


def _seg(seg_id, clip, f0, f1, riding, falls, dataset="synth"):
    return {
        "seg_id": seg_id,
        "clip_id": clip,
        "dataset": dataset,
        "path": f"data/clips/{clip}.mp4",
        "f0": f0,
        "f1": f1,
        "fps": FPS,
        "kind": "wakesurf",
        "slow_motion": False,
        "riding": riding,
        "falls": falls,
        "starts": [],
        "swimming": [],
        "starts_riding": True,
    }


def _fall(t, post, pre=5.0):
    return {"t": t, "type": "wipeout", "post_s": post, "pre_ride_s": pre, "starts_riding": True}


def _trace(n, state_at, box_until):
    return [
        {
            "t": round(i / FPS, 3),
            "state": state_at(i / FPS),
            "primary": [60, 20, 90, 100] if i / FPS < box_until else None,
            "primary_id": 1 if i / FPS < box_until else None,
            "track_present": i / FPS < box_until,
            "time_since_track": 0.0 if i / FPS < box_until else round(i / FPS - box_until, 2),
            "box_height_frac": 0.66 if i / FPS < box_until else None,
        }
        for i in range(n)
    ]


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """Two segments cut from one 100-frame video (frames 0-50 and 50-100), plus a run."""
    root = tmp_path / "repo"
    _write_video(root / "data/clips/vidA.mp4", 100)
    segs = [
        _seg("vidA_s1", "vidA", 0, 50, [[0.0, 3.0]], [_fall(3.0, 2.0)]),  # missed fall
        _seg("vidA_s2", "vidA", 50, 100, [[0.0, 5.0]], []),  # false alarm at 2.5
    ]
    (root / "data/labels/eval").mkdir(parents=True)
    (root / "data/labels/eval/synth.segments.json").write_text(json.dumps(segs))
    frames = [
        [[60, 20, 90, 100, 0.9, "person"], [10, 10, 20, 20, 0.1, "surfboard"]] for _ in range(100)
    ]
    frames[70] = [[1, 2, 3, 4, 0.5, "person"]]  # marker to check the f0 offset
    (root / "runs/cache/synth-det").mkdir(parents=True)
    (root / "runs/cache/synth-det/vidA.json").write_text(json.dumps({"frames": frames}))

    run = root / "runs/eval/A"
    (run / "traces").mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps(
            {
                "name": "A",
                "description": "synthetic",
                "detector": "synth-det",
                "mode": "warm",
                "config": {"detector": {"conf": 0.3}},
            }
        )
    )
    results = [
        {"seg_id": "vidA_s1", "warm": True, "events": [{"kind": "riding_started", "t": 0.2}]},
        {
            "seg_id": "vidA_s2",
            "warm": True,
            "events": [
                {"kind": "fall_suspected", "t": 1.5, "meta": {"reason": "track_lost"}},
                {"kind": "rider_down", "t": 2.5, "meta": {}},
            ],
        },
    ]
    (run / "results.json").write_text(json.dumps({"results": results}))
    (run / "scored.json").write_text(
        json.dumps({"summary": {"note": "from another scorer"}, "rows": []})
    )
    (run / "traces/vidA_s1.json").write_text(json.dumps(_trace(50, lambda t: "riding", 9.0)))
    (run / "traces/vidA_s2.json").write_text(
        json.dumps(
            _trace(
                50,
                lambda t: "riding" if t < 1.5 else "fall_suspected" if t < 2.5 else "rider_down",
                1.5,
            )
        )
    )
    return root


def _load_js(p: Path) -> dict:
    text = p.read_text()
    m = re.match(r'window\.reviewLoad\("(\w+)",(.*)\);\s*$', text, re.S)
    assert m, text[:80]
    return json.loads(m.group(2))


def test_build_writes_a_self_contained_site(repo: Path, tmp_path: Path):
    out = tmp_path / "site"
    index = build([repo / "runs/eval/A"], out, root=repo)
    assert index == out / "index.html"
    for f in (
        "index.html",
        "player.html",
        "assets/style.css",
        "assets/common.js",
        "assets/overview.js",
        "assets/player.js",
        "data/index.js",
        "data/seg/vidA_s1.js",
        "data/seg/vidA_s2.js",
    ):
        assert (out / f).exists(), f
    # No network resources anywhere: the site must work from file:// offline.
    for f in out.rglob("*"):
        if f.suffix in (".html", ".js", ".css"):
            assert not re.search(
                r"(src|href)=\"https?://|url\(https?://|https?://cdn", f.read_text()
            )

    idx = _load_js(out / "data/index.js")
    s = idx["runs"][0]["summary"]
    assert s["falls_missed"] == 1 and s["false_alarms"] == 1
    assert s["riding_minutes"] == pytest.approx(8.0 / 60, abs=0.01)
    assert idx["runs"][0]["det_conf"] == 0.3
    assert idx["runs"][0]["scorer_summary"] == {"note": "from another scorer"}
    rows = {r["id"]: r for r in idx["segments"]}
    assert rows["vidA_s1"]["runs"][0]["oc"] == ["missed"]
    assert rows["vidA_s2"]["runs"][0]["oc"] == ["false_alarm", "spurious"]
    assert rows["vidA_s2"]["runs"][0]["al"] == [2.5]
    states = idx["states"]
    assert [states[b[2]] for b in rows["vidA_s2"]["runs"][0]["bands"]] == [
        "riding",
        "fall_suspected",
        "rider_down",
    ]


def test_segment_data_is_sliced_to_its_frame_range(repo: Path, tmp_path: Path):
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    seg = _load_js(out / "data/seg/vidA_s2.js")
    assert (seg["f0"], seg["f1"], seg["fps"]) == (50, 100, FPS)
    frames = seg["dets"]["synth-det"]["frames"]
    assert len(frames) == 50
    assert frames[20] == [[1, 2, 3, 4, 50, seg["classes"].index("person")]]  # absolute frame 70
    run = seg["runs"][0]
    assert len(run["trace"]["t"]) == 50 and run["trace"]["b"][0] == [60, 20, 90, 100]
    assert run["trace"]["b"][-1] is None and run["trace"]["p"][-1] == 0
    codes = [i["code"] for i in run["items"]]
    assert codes == ["false_alarm", "spurious"]
    assert "missing for 1.00 s" in run["items"][0]["text"]
    # The video URL is relative to the site and points at a real file.
    assert seg["video"] and not seg["video"].startswith(("/", "http"))
    assert (out / seg["video"]).resolve().exists()


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_unplayable_codec_gets_an_h264_proxy(repo: Path, tmp_path: Path):
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    seg = _load_js(out / "data/seg/vidA_s1.js")
    assert seg["video"].startswith("media/") and "proxy" in seg["video_note"]
    cap = cv2.VideoCapture(str(out / seg["video"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 100  # whole video, frame numbers kept
    cap.release()


def test_two_runs_and_missing_optional_files(repo: Path, tmp_path: Path):
    bare = repo / "runs/eval/B"
    bare.mkdir()
    (bare / "results.json").write_text(
        json.dumps({"results": [{"seg_id": "vidA_s2", "events": [{"kind": "alert", "t": 0.4}]}]})
    )
    out = tmp_path / "site2"
    build([repo / "runs/eval/A", bare], out, root=repo)
    idx = _load_js(out / "data/index.js")
    assert [r["short"] for r in idx["runs"]] == ["A", "B"]
    rows = {r["id"]: r for r in idx["segments"]}
    assert rows["vidA_s1"]["runs"][1] == {"missing": True}
    assert rows["vidA_s2"]["runs"][1]["oc"] == ["false_alarm"]
    seg = _load_js(out / "data/seg/vidA_s2.js")
    assert seg["runs"][1]["trace"] is None
    assert seg["runs"][1]["det"] == "synth-det"  # falls back to a cached tag


def test_cli_build_and_cards(repo: Path, tmp_path: Path):
    site = tmp_path / "cli-site"
    assert main(["build", str(repo / "runs/eval/A"), "--out", str(site), "--root", str(repo)]) == 0
    assert (site / "index.html").exists()
    cards = tmp_path / "cards"
    assert (
        main(
            [
                "cards",
                str(repo / "runs/eval/A"),
                "--out",
                str(cards),
                "--root",
                str(repo),
                "--only",
                "failures",
            ]
        )
        == 0
    )
    names = sorted(p.name for p in cards.glob("*.png"))
    assert [n.split("_vidA")[0] for n in names] == ["A__false_alarm", "A__missed", "A__spurious"]
    img = cv2.imread(str(cards / names[0]))
    assert img is not None and img.shape[1] > 6 * 300


def test_scoring_rules():
    seg = _seg("s", "c", 0, 100, [[0.0, 10.0]], [_fall(5.0, 4.0)])
    caught = score_segment(
        seg, [{"kind": "fall_suspected", "t": 5.2}, {"kind": "rider_down", "t": 6.0}], warm=False
    )
    assert caught["falls"][0]["status"] == "caught" and caught["outcomes"] == ["caught"]
    late = score_segment(seg, [{"kind": "rider_down", "t": 9.0}], warm=False)
    assert late["falls"][0]["status"] == "late"
    missed = score_segment(seg, [], warm=False)
    assert missed["outcomes"] == ["missed"]
    short = _seg("s", "c", 0, 100, [[0.0, 10.0]], [_fall(5.0, 0.5)])
    assert score_segment(short, [], warm=False)["falls"][0]["status"] == "unjudged"
    no_pre = _seg("s", "c", 0, 100, [[4.5, 10.0]], [_fall(5.0, 4.0, pre=0.5)])
    assert score_segment(no_pre, [], warm=False)["falls"][0]["status"] == "unjudged"
    off = dict(seg, slow_motion=True)
    assert score_segment(off, [{"kind": "rider_down", "t": 1.0}], warm=False)["outcomes"] == [
        "offdomain"
    ]
    s = summarize([caught, late, missed])
    assert (s["falls_alerted"], s["falls_missed"], s["falls_late"]) == (2, 1, 1)


def test_event_names_are_classified_tolerantly():
    assert event_class("rider_down") == "alert"
    assert event_class("rider_down_suppressed") is None
    assert event_class("fall_suspected") == "suspicion"
    assert event_class("trigger") == "suspicion"
    assert event_class("suspicion_cleared") is None
    assert event_class("recovery_started") is None


def test_playable_check():
    h264 = {"codec": "h264", "pix_fmt": "yuv420p", "container": "mov,mp4,m4a,3gp,3g2,mj2"}
    assert is_playable(h264, ".mp4")
    assert not is_playable(dict(h264, pix_fmt="yuv444p"), ".mp4")
    assert not is_playable(dict(h264, codec="hevc"), ".mp4")
    assert not is_playable(dict(h264, container="matroska,webm"), ".mkv")
    assert is_playable(
        {"codec": "vp9", "pix_fmt": "yuv420p", "container": "matroska,webm"}, ".webm"
    )


# ---------------------------------------------------------------- regressions from review


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG_EXE, "-y", "-v", "error", *args], check=True, capture_output=True)


def _relabel(root: Path, clip: str, path: str, **extra) -> None:
    """Point both labeled segments at another video file (and optionally change fields)."""
    lab = root / "data/labels/eval/synth.segments.json"
    segs = json.loads(lab.read_text())
    for s in segs:
        s["path"] = path
        s["clip_id"] = clip
        s.update(extra)
    lab.write_text(json.dumps(segs))
    det = root / "runs/cache/synth-det"
    shutil.copy(det / "vidA.json", det / f"{clip}.json")


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_proxy_reports_its_own_start_time(repo: Path, tmp_path: Path):
    """A non-H.264 source with a 1 s start offset: the page must get the proxy's start (0)."""
    _ffmpeg(
        "-i",
        str(repo / "data/clips/vidA.mp4"),
        "-c:v",
        "mpeg4",
        "-output_ts_offset",
        "1.0",
        str(repo / "data/clips/vidOff.mkv"),
    )
    assert probe(repo / "data/clips/vidOff.mkv")["start_time"] == pytest.approx(1.0)
    _relabel(repo, "vidOff", "data/clips/vidOff.mkv")
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    seg = _load_js(out / "data/seg/vidA_s2.js")
    assert seg["video"].startswith("media/")
    proxy = probe(out / seg["video"])
    assert seg["video_start"] == pytest.approx(proxy["start_time"]) == pytest.approx(0.0)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_variable_frame_rate_gets_a_constant_rate_proxy(repo: Path, tmp_path: Path):
    """An H.264 mp4 whose frame spacing changes mid-video is proxied to one frame per index."""
    vfr = repo / "data/clips/vidVfr.mp4"
    _ffmpeg(
        "-i",
        str(repo / "data/clips/vidA.mp4"),
        "-vf",
        "setpts='if(lt(N,50),N/10,5+(N-50)/20)/TB'",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(vfr),
    )
    info = probe(vfr)
    assert info["codec"] == "h264" and info["vfr"] and not is_playable(info, ".mp4")
    _relabel(repo, "vidVfr", "data/clips/vidVfr.mp4")
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    seg = _load_js(out / "data/seg/vidA_s1.js")
    assert seg["video"].startswith("media/") and "variable frame rate" in seg["video_note"]
    proxy = out / seg["video"]
    pinfo = probe(proxy)
    assert not pinfo["vfr"] and pinfo["frames"] == 100
    assert seg["video_fps"] == pytest.approx(pinfo["fps"])
    # Frame i of the proxy is frame i of the source (decode order, as the cache indexes it).
    a, b = cv2.VideoCapture(str(vfr)), cv2.VideoCapture(str(proxy))
    for _ in range(100):
        (ok1, f1), (ok2, f2) = a.read(), b.read()
        assert ok1 and ok2
        assert np.abs(f1.astype(float) - f2).mean() < 6
    a.release()
    b.release()


def test_constant_rate_sources_are_not_flagged_variable():
    h264 = {"codec": "h264", "pix_fmt": "yuv420p", "container": "mov,mp4,m4a,3gp,3g2,mj2"}
    assert is_playable(dict(h264, vfr=False), ".mp4")
    assert not is_playable(dict(h264, vfr=True), ".mp4")


def test_missing_f1_means_the_whole_video(repo: Path, tmp_path: Path):
    """A whole-video label without f1 must not pin the player to its first frame."""
    lab = repo / "data/labels/eval/synth.segments.json"
    segs = json.loads(lab.read_text())
    del segs[0]["f1"]
    segs[1]["f1"] = 0
    lab.write_text(json.dumps(segs))
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    s1 = _load_js(out / "data/seg/vidA_s1.js")
    assert (s1["f0"], s1["f1"]) == (0, 100) and s1["duration"] == pytest.approx(10.0)
    assert len(s1["dets"]["synth-det"]["frames"]) == 100
    s2 = _load_js(out / "data/seg/vidA_s2.js")
    assert (s2["f0"], s2["f1"]) == (50, 100)
    cards = write_cards_for(repo, tmp_path / "cards")
    assert cards  # renders without a KeyError on f1


def write_cards_for(repo: Path, out: Path) -> list[Path]:
    from wakesurf_fall_detection.review.cards import write_cards

    return write_cards(repo / "runs/eval/A", out, root=repo, only_failures=True)


def test_latency_medians_use_judged_falls_only():
    seg = _seg("s", "c", 0, 300, [[0.0, 30.0]], [_fall(5.0, 4.0), _fall(20.0, 0.5)])
    rec = score_segment(
        seg,
        [
            {"kind": "fall_suspected", "t": 5.1},
            {"kind": "rider_down", "t": 6.0},
            {"kind": "fall_suspected", "t": 20.9},
            {"kind": "rider_down", "t": 20.4},
        ],
        warm=False,
    )
    assert [f["judged_alert"] for f in rec["falls"]] == [True, False]
    s = summarize([rec])
    assert s["alert_latency_median_s"] == pytest.approx(1.0)  # not median(1.0, 0.4) = 0.7
    assert s["warn_latency_median_s"] == pytest.approx(0.1)


def test_falls_are_listed_before_spurious_suspicions():
    seg = _seg("s", "c", 0, 300, [[0.0, 30.0]], [_fall(25.0, 0.4)])
    events = [{"kind": "fall_suspected", "t": t} for t in (2.0, 6.0, 10.0)]
    events.append({"kind": "rider_down", "t": 15.0})
    rec = score_segment(seg, events, warm=False)
    items = failure_items(rec, TraceView(None), events, include_falls=True)
    # Group order of the player's list: a false alarm while riding comes first, and a fall
    # that could not be judged still comes before the spurious suspicions.
    assert [i["code"] for i in items] == [
        "false_alarm",
        "unjudged",
        "spurious",
        "spurious",
        "spurious",
    ]
    # The player lists the groups the build wrote, so it keeps the same order.
    assert "S.groups" in (REVIEW / "static/player.js").read_text()


def test_cards_from_two_runs_share_a_folder(repo: Path, tmp_path: Path):
    from wakesurf_fall_detection.review.cards import write_cards

    other = repo / "runs/eval/B"
    shutil.copytree(repo / "runs/eval/A", other)
    meta = json.loads((other / "run.json").read_text())
    (other / "run.json").write_text(json.dumps(dict(meta, name="B")))
    out = tmp_path / "cards"
    a = write_cards(repo / "runs/eval/A", out, root=repo, only_failures=True)
    b = write_cards(other, out, root=repo, only_failures=True)
    assert len(a) == len(b) == 3
    assert len(list(out.glob("*.png"))) == 6


def test_american_spelling_in_viewer_sources():
    british = re.compile(r"labelled|neighbour|colour|behaviour|analys(e|ing)|organis|centre")
    for f in REVIEW.rglob("*"):
        if f.suffix in (".py", ".js", ".html", ".css"):
            assert not british.search(f.read_text()), f


# ---------------------------------------------------------------- long sessions


def _session(riding, falls, dur=600.0):
    seg = _seg("sess", "sess", 0, int(dur * FPS), riding, falls)
    seg["starts_riding"] = False
    return seg


def test_unmatched_alerts_split_by_riding():
    """Same split as the evalkit scorer: inside labeled riding or not, by the alert's start."""
    falls = [_fall(100.0, 400.0), dict(_fall(300.0, 200.0), type="drop")]
    seg = _session([[50.0, 100.0], [250.0, 300.0]], falls)
    events = [
        {"kind": "rider_down", "t": 70.0},  # riding, no fall near: false alarm while riding
        {"kind": "rider_down", "t": 100.8},  # matches the wipeout
        {"kind": "rider_down", "t": 150.0},  # between rides: nobody riding
        {"kind": "rider_down", "t": 250.0},  # on the ride start: inside riding
        {"kind": "rider_down", "t": 301.0},  # matches the drop (any fall type can match)
        {"kind": "rider_down", "t": 500.0},  # after the last ride: nobody riding
    ]
    rec = score_segment(seg, events, warm=False)
    assert [f["status"] for f in rec["falls"]] == ["caught", "caught"]
    assert [x["t"] for x in rec["false_alarms"]] == [70.0, 250.0]
    assert [x["t"] for x in rec["nobody_riding"]] == [150.0, 500.0]
    assert [x["when"] for x in rec["nobody_riding"]] == ["between_rides", "after_ride_ended"]
    assert rec["nobody_riding"][0]["prev_fall"] == 100.0
    assert rec["nobody_riding"][0]["next_ride_start"] == 250.0
    assert rec["outcomes"] == ["false_alarm", "nobody_riding", "caught"]
    s = summarize([rec])
    assert (s["false_alarms"], s["alerts_nobody_riding"], s["unmatched_alerts"]) == (2, 2, 4)
    assert s["false_alarms_per_riding_hour"] == pytest.approx(2 / (100 / 3600), abs=0.1)
    assert s["alerts_nobody_riding_per_session_hour"] == pytest.approx(2 / (600 / 3600), abs=0.1)
    assert s["session_minutes"] == pytest.approx(10.0)


def test_alerts_with_no_riding_labeled_are_nobody_riding():
    seg = _session([], [])
    rec = score_segment(seg, [{"kind": "rider_down", "t": 12.0}], warm=False)
    assert rec["false_alarms"] == [] and rec["nobody_riding"][0]["when"] == "no_riding_labeled"
    assert rec["outcomes"] == ["nobody_riding"]
    items = failure_items(rec, TraceView(None), [], include_falls=True, riding=[])
    assert items[0]["code"] == "nobody_riding"
    assert "no riding is labeled" in items[0]["text"]


def test_items_are_grouped_by_kind_in_order():
    a = [
        {"code": c, "t": t, "t_event": t, "text": ""}
        for c, t in [
            ("caught", 5.0),
            ("spurious", 1.0),
            ("nobody_riding", 9.0),
            ("late", 4.0),
            ("nobody_riding", 2.0),
            ("missed", 8.0),
            ("false_alarm", 7.0),
        ]
    ]
    b = [{"code": "missed", "t": 3.0, "t_event": 3.0, "text": ""}]
    groups = group_items([a, None, b])
    assert [g["code"] for g in groups] == [
        "missed",
        "false_alarm",
        "late",
        "nobody_riding",
        "spurious",
        "caught",
    ]
    assert [g["n"] for g in groups] == [2, 1, 1, 2, 1, 1]
    # Items within a group are in time order across runs, as [run index, item index].
    assert groups[0]["items"] == [[2, 0], [0, 5]]
    assert groups[3]["items"] == [[0, 4], [0, 2]]
    # Short lists open every group, the failure flag drives "next failure".
    assert all(g["open"] for g in groups)
    assert [g["failure"] for g in groups] == [True, True, True, True, True, False]
    walk = [ref for g in groups if g["failure"] for ref in g["items"]]
    nobody = [ref for g in groups if g["code"] == "nobody_riding" for ref in g["items"]]
    assert walk.index(nobody[0]) > walk.index([0, 6])  # riding false alarm first
    assert GROUP_ORDER.index("unjudged") < GROUP_ORDER.index("spurious")


def test_long_lists_open_only_the_first_failure_groups():
    items = [
        {"code": "nobody_riding", "t": float(t), "t_event": float(t), "text": ""} for t in range(40)
    ]
    items += [{"code": "caught", "t": 50.0 + t, "t_event": 50.0 + t, "text": ""} for t in range(10)]
    items.append({"code": "missed", "t": 99.0, "t_event": 99.0, "text": ""})
    groups = group_items([items])
    assert {g["code"]: g["open"] for g in groups} == {
        "missed": True,
        "nobody_riding": False,
        "caught": False,
    }
    # Nothing open by rule: the first group opens so the list is never all closed.
    groups = group_items([items[:-1]])
    assert [g["open"] for g in groups] == [True, False]


def _rows(spec, fps=FPS):
    """Trace rows from [(t0, t1, state, present)] spans."""
    rows = []
    for t0, t1, st, present in spec:
        for i in range(int(round(t0 * fps)), int(round(t1 * fps))):
            rows.append(
                {
                    "t": i / fps,
                    "state": st,
                    "track_present": present,
                    "primary": [0, 0, 1, 1] if present else None,
                }
            )
    return rows


def test_missed_fall_says_which_state_and_since_when():
    riding = [[20.0, 40.0]]
    fall = {"t": 40.0, "type": "wipeout", "post_s": 5.0, "warn": None, "alert": None}
    whole = TraceView(_rows([(0, 15, "idle", False), (15, 45, "starting", True)]))
    events = [{"kind": "run_started", "t": 15.0}]
    text = explain_missed(fall, whole, events, riding)
    assert "In STARTING for the whole ride (entered at 15.0 s on run_started" in text
    assert "the ride began at 20.0 s" in text and "not armed" in text
    part = TraceView(
        _rows([(0, 20, "idle", False), (20, 30, "riding", True), (30, 45, "recovery", True)])
    )
    events = [{"kind": "rider_down", "t": 29.9}, {"kind": "recovery_started", "t": 30.0}]
    text = explain_missed(fall, part, events, riding)
    assert (
        "In RECOVERY since 30.0 s (10.0 s before the fall, entered after the alert at 29.9 s)"
        in text
    )
    assert "armed for 10.0 s of the 20.0 s ride" in text
    for t in (explain_missed(fall, whole, [], riding), text):
        assert ";" not in t and "\u2014" not in t


def test_session_site_has_groups_and_alert_outcomes(repo: Path, tmp_path: Path):
    """An alert after the ride ends is split out, marked on its event and grouped."""
    lab = repo / "data/labels/eval/synth.segments.json"
    segs = json.loads(lab.read_text())
    segs[1]["riding"] = [[0.0, 2.0]]  # the alert at 2.5 s now comes with nobody riding
    lab.write_text(json.dumps(segs))
    out = tmp_path / "site"
    build([repo / "runs/eval/A"], out, root=repo)
    idx = _load_js(out / "data/index.js")
    assert idx["failures"] == ["missed", "false_alarm", "late", "nobody_riding", "spurious"]
    s = idx["runs"][0]["summary"]
    assert (s["false_alarms"], s["alerts_nobody_riding"]) == (0, 1)
    row = {r["id"]: r for r in idx["segments"]}["vidA_s2"]["runs"][0]
    assert row["oc"] == ["nobody_riding", "spurious"] and row["nr"] == [2.5] and row["fa"] == []
    seg = _load_js(out / "data/seg/vidA_s2.js")
    alert = next(e for e in seg["runs"][0]["events"] if e["cls"] == "alert")
    assert alert["oc"] == "nobody_riding"
    assert [(g["code"], g["n"], g["items"]) for g in seg["groups"]] == [
        ("nobody_riding", 1, [[0, 0]]),
        ("spurious", 1, [[0, 1]]),
    ]
    text = seg["runs"][0]["items"][0]["text"]
    assert text.startswith("Alert at 2.5 s with nobody riding: 0.5 s after the ride that ended")
    assert "armed (entered RIDING) at 0.0 s" in text


def test_pages_show_the_split():
    overview = (REVIEW / "static/overview.js").read_text()
    assert "alerts_nobody_riding_per_session_hour" in overview
    assert "false alarms while riding" in overview
    player = (REVIEW / "static/player.js").read_text()
    for needle in ("NOBODY RIDING", "nobody_riding", "stepFailure", "ZOOMS"):
        assert needle in player


def test_late_alert_says_the_evalkit_scorer_does_not_count_it():
    """The viewer matches up to 10 s, the evalkit only up to 3 s. Both pages must say so."""
    seg = _seg("s", "c", 0, 100, [[0.0, 10.0]], [_fall(5.0, 8.0)])
    rec = score_segment(seg, [{"kind": "rider_down", "t": 8.04}], warm=False)
    assert rec["falls"][0]["status"] == "late"
    tv = TraceView(None)
    item = failure_items(rec, tv, [], include_falls=False)[0]
    assert item["code"] == "late"
    assert item["text"].startswith("Late alert on wipeout at 5.0 s: alert 3.04 s after the fall")
    assert "evalkit scorer (scored.json) matches alerts only up to 3 s" in item["text"]
    caught = score_segment(seg, [{"kind": "rider_down", "t": 7.9}], warm=False)
    text = failure_items(caught, tv, [], include_falls=True)[0]["text"]
    assert "evalkit" not in text
    overview = (REVIEW / "static/overview.js").read_text()
    assert "matches an alert only up to 3 s after a fall" in overview
    assert "late alerts (3 to 10 s after the fall" in overview


def test_sealed_test_labels_load_only_when_named(tmp_path):
    from wakesurf_fall_detection.review.runs import load_segments

    d = tmp_path / "data" / "labels" / "eval"
    d.mkdir(parents=True)
    seg = {"seg_id": "a", "clip_id": "a", "path": "a.mp4", "f0": 0, "f1": 10, "fps": 10.0,
           "riding": [], "falls": []}
    (d / "one.segments.json").write_text(json.dumps([seg]))
    (d / "cwsa2test.segments.json").write_text(json.dumps([dict(seg, seg_id="t")]))
    (d / "streamstest6.segments.json").write_text(json.dumps([dict(seg, seg_id="u")]))
    assert sorted(load_segments(tmp_path)) == ["a"]
    named = load_segments(tmp_path, [d / "cwsa2test.segments.json"])
    assert sorted(named) == ["t"] and named["t"]["dataset"] == "cwsa2test"


# ---------------------------------------------------------------------- clips


def _streams(p: Path) -> dict:
    ffprobe = str(Path(FFMPEG_EXE).with_name("ffprobe"))
    d = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(p)]))["streams"]
    return {s["codec_type"]: s for s in d}


def _loud(p: Path) -> tuple[float, float]:
    """First and last second at which the clip's sound track is loud (the beep)."""
    raw = subprocess.check_output([FFMPEG_EXE, "-v", "error", "-i", str(p), "-f", "s16le", "-ac", "1",
                                   "-ar", "8000", "-"])
    on = np.where(np.abs(np.frombuffer(raw, "<i2")) > 3000)[0]
    return (on[0] / 8000, on[-1] / 8000) if len(on) else (-1.0, -1.0)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_clips_have_the_overlay_and_a_beep_at_the_alert(repo: Path, tmp_path: Path):
    out = tmp_path / "clips"
    index = write_clips([repo / "runs/eval/A"], out, root=repo, jobs=1, log=lambda *_: None)
    files = sorted(p.name for p in out.glob("*.mp4"))
    assert files == ["false_alarm_vidA_s2_0002.50.mp4", "missed_vidA_s1_0003.00.mp4"]
    page = index.read_text()
    assert all(f in page for f in files)
    for f in files:
        s = _streams(out / f)
        assert s["video"]["codec_name"] == "h264" and s["audio"]["codec_name"] == "aac"
    # 5 s before the alert would start before the segment does: the clip begins at its first frame.
    a, b = _loud(out / files[0])
    assert a == pytest.approx(2.5, abs=0.08) and b == pytest.approx(2.5 + 0.62, abs=0.1)
    assert _loud(out / files[1]) == (-1.0, -1.0)  # a missed fall is silent


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_clips_of_two_runs_are_side_by_side_and_can_be_named(repo: Path, tmp_path: Path):
    shutil.copytree(repo / "runs/eval/A", repo / "runs/eval/B")
    out = tmp_path / "clips"
    write_clips([repo / "runs/eval/A", repo / "runs/eval/B"], out, root=repo, jobs=1, only=[("vidA_s2", 2.5)],
                titles=["before", "after"], log=lambda *_: None)
    (clip,) = out.glob("*.mp4")
    v = _streams(clip)["video"]
    assert (v["width"], v["height"]) == (1920, 720)
    assert "Left: before. Right: after." in (out / "index.html").read_text()


def test_clip_boxes_carry_the_rider_probability(repo: Path):
    d = repo / "runs/cache/synth-det/rider/m"
    d.mkdir(parents=True)
    np.save(d / "vidA.npy", np.linspace(0, 1, 100, dtype=np.float32))
    run = load_run(repo / "runs/eval/A")
    run.detector_tag = "synth-det+m"
    boxes = _boxes(run, "vidA", repo, repo / "runs/cache")
    assert boxes["frames"][99][0][6] == pytest.approx(1.0) and len(boxes["frames"][0][1]) == 6
    run.detector_tag = "synth-det+gone"  # probabilities missing: the plain boxes
    assert len(_boxes(run, "vidA", repo, repo / "runs/cache")["frames"][0][0]) == 6
