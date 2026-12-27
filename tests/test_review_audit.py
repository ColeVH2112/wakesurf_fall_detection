"""Label audit page: item list, time mapping, report and the label-changed check."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from wakesurf_fall_detection.review.__main__ import main
from wakesurf_fall_detection.review.audit import (
    FORMAT,
    build_audit,
    collect,
    file_time,
    item_key,
    label_changes,
    label_files,
    label_frame,
    load_export,
    report_lines,
    resolve_root,
    segment_items,
    sha256_file,
    verdict_text,
)

REVIEW = Path(__file__).resolve().parents[1] / "src/wakesurf_fall_detection/review"


def _seg(seg_id, dataset, f0, f1, fps=15.0, **kw):
    s = {
        "seg_id": seg_id,
        "clip_id": seg_id.split("_b")[0],
        "dataset": dataset,
        "path": f"data/raw/{seg_id}.mp4",
        "f0": f0,
        "f1": f1,
        "fps": fps,
        "kind": "wakesurf",
        "riding": [],
        "falls": [],
        "starts": [],
        "starts_riding": False,
    }
    s.update(kw)
    return s


def _fall(t, type_="wipeout", conf="high", note=""):
    return {"t": t, "type": type_, "confidence": conf, "note": note, "post_s": 5.0}


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """Label files for a stream session, a boat-camera stretch, clips shots and a sealed set."""
    root = tmp_path / "repo"
    d = root / "data/labels/eval"
    d.mkdir(parents=True)
    streams = [
        _seg(
            "sess_0",
            "streamsdev",
            0,
            36000,
            riding=[[10.0, 40.0], [100.0, 130.0]],
            falls=[_fall(40.0, note="board kicks out"), _fall(130.1, "drop", "medium")],
            rides=[{"ride": 1, "start": 10.0, "start_kind": "deep_water_start_seen"}],
        ),
        _seg(
            "vid_9000_b03",
            "streamsdev4",
            3508,
            3801,
            riding=[[0.0, 19.53]],
            left_frame=[{"t": 19.53, "ride": 2, "confidence": "none"}],
            starts_riding=True,
        ),
    ]
    (d / "streamsdev.segments.json").write_text(json.dumps(streams[:1]))
    (d / "streamsdev4.segments.json").write_text(json.dumps(streams[1:]))
    clips = [
        _seg("shot_s1", "clips", 0, 64, 29.97, riding=[[0.0, 1.0]], falls=[_fall(1.0)]),
        _seg("shot_s2", "clips", 64, 185, 29.97, riding=[[0.0, 1.27]], falls=[_fall(1.27)]),
    ]
    (d / "clips.segments.json").write_text(json.dumps(clips))
    passes = [
        _seg(
            "pass1",
            "cwsa2dev",
            2,
            1013,
            29.97003,
            riding=[[0.0, 33.73]],
            falls=[_fall(33.73)],
            falls_in_fade=[_fall(34.0, "drop")],
            starts_riding=True,
        )
    ]
    (d / "cwsa2dev.segments.json").write_text(json.dumps(passes))
    (d / "cwsa2test.segments.json").write_text(
        json.dumps([_seg("sealed1", "cwsa2test", 0, 900, 30.0, falls=[_fall(5.0)])])
    )
    return root


# ---------------------------------------------------------------- time mapping


def test_label_time_names_frame_f0_plus_round_t_fps():
    # A clips shot that starts at frame 12: 1.3 s at 30 fps is frame 12 + 39.
    assert label_frame(1.3, 12, 81, 30.0) == {"named": 51, "shown": 51, "tie": False}
    # 0.4 s at 15 fps on a boat-camera stretch from frame 6371.
    assert label_frame(0.4, 6371, 7718, 15.0)["shown"] == 6377
    # A whole session late in the file.
    assert label_frame(2021.2, 0, 36000, 15.0)["shown"] == 30318
    assert file_time(0.4, 6371, 15.0) == pytest.approx(6371 / 15 + 0.4, abs=1e-3)
    assert file_time(1.3, 12, 30.0) == pytest.approx(1.7)


def test_halfway_times_go_to_the_later_frame():
    # 354.1 s at 15 fps is frame 5311.5. Float noise must not flip it either way.
    for t, want in ((354.1, 5312), (1945.9, 29189), (0.1, 2), (109.1, 1637)):
        fr = label_frame(t, 0, 36000, 15.0)
        assert fr["tie"] and fr["named"] == want, (t, fr)
    assert not label_frame(109.2, 0, 36000, 15.0)["tie"]


def test_label_at_the_segment_end_is_shown_on_the_last_frame():
    # A ride the program cuts away from ends on the cut, the first frame after the stretch.
    fr = label_frame(19.53, 3508, 3801, 15.0)
    assert fr["named"] == 3801 and fr["shown"] == 3800
    fr = label_frame(33.73, 2, 1013, 29.97003)
    assert fr["named"] == 1013 and fr["shown"] == 1012
    assert label_frame(-0.2, 10, 50, 10.0)["shown"] == 10


# ---------------------------------------------------------------- items


def test_items_per_segment(repo: Path):
    segs = json.loads((repo / "data/labels/eval/streamsdev.segments.json").read_text())
    items = segment_items(dict(segs[0]), 0)
    assert [(it["kind"], it["t"]) for it in items] == [
        ("ride_start", 10.0),
        ("fall", 40.0),
        ("ride_start", 100.0),
        ("fall", 130.1),
    ]
    fall = items[1]
    assert (
        fall["type"] == "wipeout" and fall["conf"] == "high" and fall["note"] == "board kicks out"
    )
    assert (
        fall["key"]
        == "streamsdev|sess_0|fall|40.000"
        == item_key("streamsdev", "sess_0", "fall", 40.0)
    )
    assert fall["frame"] == 600 and fall["file_t"] == 40.0
    assert any("deep water start seen" in x for x in items[0]["info"])
    assert items[3]["tie"] and any("exactly between" in x for x in items[3]["info"])


def test_ride_end_and_clamp_notes(repo: Path):
    seg = json.loads((repo / "data/labels/eval/streamsdev4.segments.json").read_text())[0]
    items = segment_items(seg, 0)
    end = next(it for it in items if it["kind"] == "ride_end")
    assert end["frame"] == 3800 and end["named"] == 3801
    assert end["file_t"] == pytest.approx(3508 / 15 + 19.53, abs=1e-3)
    assert any("program cuts away" in x for x in end["info"])
    assert any("first frame after this segment" in x for x in end["info"])
    start = next(it for it in items if it["kind"] == "ride_start")
    assert any("already up at the first frame" in x for x in start["info"])


def test_item_list_order_counts_and_fade(repo: Path):
    files = label_files(repo)
    assert [f.name for f in files] == [
        "clips.segments.json",
        "cwsa2dev.segments.json",
        "streamsdev.segments.json",
        "streamsdev4.segments.json",
    ]
    got = collect(repo, files)
    # Stream sessions first, then clips, then competition passes. Inside a file: by start frame.
    assert [s["seg_id"] for s in got["segments"]] == [
        "sess_0",
        "vid_9000_b03",
        "shot_s1",
        "shot_s2",
        "pass1",
    ]
    keys = [it["key"] for it in got["items"]]
    assert len(keys) == len(set(keys)) == 4 + 2 + 4 + 2
    kinds = {}
    for it in got["items"]:
        kinds[(it["ds"], it["kind"])] = kinds.get((it["ds"], it["kind"]), 0) + 1
    assert kinds == {
        ("streamsdev", "ride_start"): 2,
        ("streamsdev", "fall"): 2,
        ("streamsdev4", "ride_start"): 1,
        ("streamsdev4", "ride_end"): 1,
        ("clips", "ride_start"): 2,
        ("clips", "fall"): 2,
        ("cwsa2dev", "ride_start"): 1,
        ("cwsa2dev", "fall"): 1,
    }
    # falls_in_fade lie after the scored footage: never items.
    assert not any(it["t"] == 34.0 for it in got["items"])
    # A clips shot that starts at frame 64: label 1.27 s is frame 64 + 38.
    s2 = next(it for it in got["items"] if it["seg_id"] == "shot_s2" and it["kind"] == "fall")
    assert s2["frame"] == 102 and s2["file_t"] == pytest.approx(64 / 29.97 + 1.27, abs=1e-3)


def test_sealed_set_only_when_named(repo: Path):
    assert "cwsa2test.segments.json" not in [f.name for f in label_files(repo)]
    named = label_files(repo, datasets=["cwsa2test"])
    assert [f.name for f in named] == ["cwsa2test.segments.json"]
    with pytest.raises(FileNotFoundError):
        label_files(repo, datasets=["nope"])


# ---------------------------------------------------------------- site


def _load_js(p: Path) -> dict:
    m = re.match(r'window\.reviewLoad\("(\w+)",(.*)\);\s*$', p.read_text(), re.S)
    assert m
    return json.loads(m.group(2))


def test_build_writes_a_label_only_site(repo: Path, tmp_path: Path):
    index, per_ds = build_audit(tmp_path / "site", root=repo)
    out = tmp_path / "site"
    assert index == out / "index.html"
    for f in (
        "index.html",
        "assets/audit.js",
        "assets/common.js",
        "assets/style.css",
        "data/audit.js",
    ):
        assert (out / f).exists(), f
    data = _load_js(out / "data/audit.js")
    assert data["format"] == FORMAT
    assert per_ds["streamsdev"] == {
        "segments": 1,
        "skim": 1,
        "fade_left_out": 0,
        "fall": 2,
        "ride_end": 0,
        "ride_start": 2,
    }
    assert per_ds["cwsa2dev"]["fade_left_out"] == 1 and per_ds["cwsa2dev"]["skim"] == 0
    files = {f["file"]: f for f in data["build"]["labels"]}
    assert files["data/labels/eval/clips.segments.json"]["sha256"] == sha256_file(
        repo / "data/labels/eval/clips.segments.json"
    )
    assert data["build"]["sealed"] == []
    # Labels only: nothing from an evaluation run reaches the page.
    text = (out / "data/audit.js").read_text()
    for word in ('"dets"', '"runs"', '"events"', '"alerts"', '"trace"', "rider_down"):
        assert word not in text
    seg = data["segments"][0]
    assert seg["video"] is None and "not found" in seg["video_note"]  # the fixture has no videos
    # No network resources: the page must work from file:// offline.
    for f in out.rglob("*"):
        if f.suffix in (".html", ".js", ".css"):
            assert not re.search(r"(src|href)=\"https?://|url\(https?://", f.read_text())


def test_cli_audit_prints_counts_and_warns_on_sealed(repo: Path, tmp_path: Path, capsys):
    assert main(["audit", "--out", str(tmp_path / "a"), "--root", str(repo)]) == 0
    text = capsys.readouterr().out
    assert re.search(r"streamsdev\s+1\s+2\s+0\s+2\s+1\s+0", text)
    assert "items: 5 falls, 1 ride ends with no fall, 6 ride starts" in text
    assert "cwsa2test" not in text
    main(
        [
            "audit",
            "--out",
            str(tmp_path / "b"),
            "--root",
            str(repo),
            "--dataset",
            "cwsa2test",
            "clips",
        ]
    )
    text = capsys.readouterr().out
    assert "WARNING: sealed test set(s) included because they were named: cwsa2test" in text
    assert "streamsdev" not in text


def test_review_build_does_not_ship_audit_files():
    from wakesurf_fall_detection.review.site import SITE_ASSETS

    assert "audit.js" not in SITE_ASSETS and "audit.html" not in SITE_ASSETS
    assert set(SITE_ASSETS) == {"common.js", "overview.js", "player.js", "style.css"}


# ---------------------------------------------------------------- report


def _export(root: Path, site: Path, verdicts: dict, missing=(), skimmed=()) -> dict:
    """An export shaped like the one the page writes."""
    data = _load_js(site / "data/audit.js")
    segs = data["segments"]
    items = []
    for it in data["items"]:
        s = segs[it["seg"]]
        v = verdicts.get(it["key"], {})
        frame = v.get("corrected_frame")
        ct = None if frame is None else round((frame - s["f0"]) / s["fps"], 3)
        items.append(
            {
                "dataset": it["ds"],
                "seg_id": it["seg_id"],
                "video": s["path"],
                "kind": it["kind"],
                "label_t": it["t"],
                "file_t": it["file_t"],
                "frame": it["frame"],
                "frame_named": it["named"],
                "fps": s["fps"],
                "f0": s["f0"],
                "f1": s["f1"],
                "type": it["type"],
                "confidence": it["conf"],
                "annotator_note": it["note"],
                "verdict": v.get("verdict"),
                "corrected_t": ct,
                "corrected_file_t": None if frame is None else round(frame / s["fps"], 3),
                "corrected_frame": frame,
                "corrected_minus_label_s": None if ct is None else round(ct - it["t"], 3),
                "corrected_type": v.get("corrected_type"),
                "note": v.get("note", ""),
                "set_at": "2026-11-22T10:00:00Z" if v.get("verdict") else None,
            }
        )
    return {
        "format": FORMAT,
        "exported_at": "2026-11-22T11:00:00Z",
        "site": {
            "build_id": data["build"]["id"],
            "built_at": data["build"]["built_at"],
            "labels": data["build"]["labels"],
        },
        "items": items,
        "missing_falls": list(missing),
        "skimmed_segments": list(skimmed),
        "unmatched_imports": [],
    }


def test_report_lists_every_item_not_marked_correct(repo: Path, tmp_path: Path):
    build_audit(tmp_path / "site", root=repo)
    exp = _export(
        repo,
        tmp_path / "site",
        {
            "streamsdev|sess_0|fall|40.000": {"verdict": "correct"},
            "streamsdev|sess_0|fall|130.100": {"verdict": "time_off", "corrected_frame": 1954},
            "clips|shot_s2|fall|1.270": {
                "verdict": "wrong_type",
                "corrected_type": "drop",
                "note": "sits",
            },
            "streamsdev4|vid_9000_b03|ride_end|19.530": {"verdict": "not_as_labeled"},
            "cwsa2dev|pass1|fall|33.730": {"verdict": "not_sure"},
        },
        missing=[
            {
                "dataset": "streamsdev",
                "seg_id": "sess_0",
                "t": 70.0,
                "file_t": 70.0,
                "frame": 1050,
                "note": "fell behind the boat",
            }
        ],
        skimmed=[
            {
                "dataset": "streamsdev",
                "seg_id": "sess_0",
                "duration_s": 2400.0,
                "at": "2026-11-22T10:30:00Z",
            }
        ],
    )
    p = tmp_path / "export.json"
    p.write_text(json.dumps(exp))
    lines = report_lines(load_export(p), repo)
    text = "\n".join(lines)
    # Same scope as the page: falls and ride ends. Ride starts are counted on their own.
    assert "Checked 5 of 6 falls and ride ends (falls 4 of 5, ride ends with no fall 1 of 1)." in text
    assert "Ride starts (on the page only when switched on): 0 of 6 checked." in text
    assert re.search(r"streamsdev\s+2\s+2\s+1\s+0\s+1\s+0\s+0", text)
    assert "Checked or noted items whose label changed since the verdict: 0" in text
    assert "Items not marked correct: 4" in text
    assert (
        "streamsdev | sess_0 | label 130.100 s | file 130.100 s | drop (medium) | time is off | "
        "corrected 130.267 s (file 130.267 s, frame 1954, +0.167 s) | note: (none)"
    ) in lines[lines.index("Items not marked correct: 4") + 1 :][0]
    assert (
        "clips | shot_s2 | label 1.270 s | file 3.405 s | wipeout (high) | wrong type | corrected type drop | note: sits"
        in text
    )
    assert (
        "streamsdev4 | vid_9000_b03 | label 19.530 s | file 253.397 s | ride end with no fall (none) | not what the label says"
        in text
    )
    assert "label 40.000 s" not in text  # marked correct, no note
    assert "Missing falls added by the owner: 1" in text
    assert (
        "streamsdev | sess_0 | at 70.000 s in the segment | file 70.000 s | frame 1050 | note: fell behind the boat"
        in text
    )
    assert "Segments marked skimmed to the end: 1" in text
    assert "unchanged" in text and "CHANGED" not in text and "WARNING" not in text
    # the CLI prints the same report
    assert main(["audit-report", str(p), "--root", str(repo)]) == 0


def test_report_says_when_a_label_file_changed(repo: Path, tmp_path: Path, capsys):
    build_audit(tmp_path / "site", root=repo)
    exp = _export(
        repo, tmp_path / "site", {"streamsdev|sess_0|fall|130.100": {"verdict": "not_sure"}}
    )
    p = tmp_path / "export.json"
    p.write_text(json.dumps(exp))
    f = repo / "data/labels/eval/streamsdev.segments.json"
    before = f.read_bytes()
    segs = json.loads(before)
    segs[0]["falls"][1]["t"] = 130.3
    f.write_text(json.dumps(segs))
    (repo / "data/labels/eval/clips.segments.json").unlink()
    st = {c["file"]: c["status"] for c in label_changes(load_export(p), repo)}
    assert st == {
        "data/labels/eval/clips.segments.json": "missing",
        "data/labels/eval/cwsa2dev.segments.json": "unchanged",
        "data/labels/eval/streamsdev.segments.json": "changed",
        "data/labels/eval/streamsdev4.segments.json": "unchanged",
    }
    main(["audit-report", str(p), "--root", str(repo)])
    text = capsys.readouterr().out
    assert "WARNING: label files changed since this page was built" in text
    assert "data/labels/eval/streamsdev.segments.json: CHANGED since the page was built" in text
    assert "data/labels/eval/clips.segments.json: MISSING now" in text
    assert "LABEL CHANGED: this label is not in the current file" in text
    # the report never writes a label file
    assert json.loads(f.read_text())[0]["falls"][1]["t"] == 130.3


def test_report_rejects_other_json(tmp_path: Path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"format": "something else"}))
    with pytest.raises(ValueError):
        load_export(p)


def test_verdict_words_follow_the_item_kind():
    assert verdict_text("not_as_labeled", "fall") == "not a fall"
    assert verdict_text("not_as_labeled", "ride_end") == "not what the label says"
    assert verdict_text("wrong_type", "ride_end") == "it is a fall"
    assert verdict_text(None, "fall") == "unchecked"


def test_page_text_has_no_em_dashes():
    for name in ("static/audit.html", "static/audit.js", "audit.py"):
        assert "—" not in (REVIEW / name).read_text(), name


def test_report_flags_every_judged_label_that_changed(repo: Path, tmp_path: Path):
    """A verdict on a label whose type, start frame or time changed is named, even when correct."""
    build_audit(tmp_path / "site", root=repo)
    exp = _export(
        repo,
        tmp_path / "site",
        {
            "streamsdev|sess_0|fall|40.000": {"verdict": "correct"},
            "clips|shot_s2|fall|1.270": {"verdict": "wrong_type", "corrected_type": "drop"},
            "cwsa2dev|pass1|fall|33.730": {
                "verdict": "not_sure",
                "note": "first line\nsecond line",
            },
            "streamsdev|sess_0|fall|130.100": {"verdict": "correct"},
        },
    )
    p = tmp_path / "export.json"
    p.write_text(json.dumps(exp))
    eval_dir = repo / "data/labels/eval"
    sd = json.loads((eval_dir / "streamsdev.segments.json").read_text())
    sd[0]["falls"][0]["type"] = "drop"  # 40.0: wipeout -> drop, marked correct
    (eval_dir / "streamsdev.segments.json").write_text(json.dumps(sd))
    cw = json.loads((eval_dir / "cwsa2dev.segments.json").read_text())
    cw[0]["f0"] = 40  # same label time, a different frame of the file
    (eval_dir / "cwsa2dev.segments.json").write_text(json.dumps(cw))
    lines = report_lines(load_export(p), repo)
    text = "\n".join(lines)
    head = "Checked or noted items whose label changed since the verdict: 2"
    assert head in text
    block = lines[lines.index(head) + 1 : lines.index(head) + 3]
    assert any(
        "streamsdev | sess_0 | label 40.000 s" in x
        and "| correct |" in x
        and "LABEL CHANGED: type was wipeout, now drop" in x
        for x in block
    ), block
    assert any(
        "cwsa2dev | pass1 | label 33.730 s" in x
        and "segment start was frame 2, now 40" in x
        and "labeled frame was 1013, now 1051" in x
        for x in block
    ), block
    # unchanged labels are not flagged, and a note with a line break stays on one line
    assert "label 130.100 s" not in "\n".join(block)
    assert "note: first line / second line" in text
    assert not any(x.strip() == "second line" for x in lines)


def test_report_prefers_the_label_recorded_with_the_verdict(repo: Path, tmp_path: Path):
    """judged_label (written by the page with each verdict) is what the current label is compared with."""
    build_audit(tmp_path / "site", root=repo)
    exp = _export(repo, tmp_path / "site", {"clips|shot_s2|fall|1.270": {"verdict": "correct"}})
    it = next(x for x in exp["items"] if x["seg_id"] == "shot_s2" and x["kind"] == "fall")
    it["judged_label"] = {
        "path": it["video"],
        "f0": 64,
        "fps": 29.97,
        "frame": 102,
        "named": 102,
        "type": "drop",
    }
    p = tmp_path / "export.json"
    p.write_text(json.dumps(exp))
    text = "\n".join(report_lines(load_export(p), repo))
    assert "LABEL CHANGED: type was drop, now wipeout" in text


def test_report_root_defaults_to_the_build_root(repo: Path, tmp_path: Path, monkeypatch, capsys):
    build_audit(tmp_path / "site", root=repo)
    exp = _export(repo, tmp_path / "site", {})
    exp["site"]["root"] = str(repo)
    p = tmp_path / "export.json"
    p.write_text(json.dumps(exp))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert resolve_root(exp) == repo.resolve()
    assert resolve_root(exp, elsewhere) == elsewhere.resolve()
    exp_gone = dict(exp, site=dict(exp["site"], root=str(tmp_path / "gone")))
    assert resolve_root(exp_gone) == elsewhere.resolve()
    main(["audit-report", str(p)])
    text = capsys.readouterr().out
    assert "MISSING" not in text and "WARNING" not in text
    assert f"Label files now, under {repo.resolve()}:" in text


def test_items_say_when_the_scorer_leaves_a_shot_out(repo: Path):
    shot = _seg(
        "slow_s1",
        "clips",
        0,
        90,
        30.0,
        slow_motion=True,
        riding=[[0.0, 2.0]],
        falls=[_fall(2.0)],
    )
    tow = _seg("ski_s1", "clips", 0, 90, 30.0, kind="other_towsport", falls=[_fall(1.0)])
    slow = next(it for it in segment_items(shot) if it["kind"] == "fall")
    assert any("slow motion" in x and "not real time" in x for x in slow["info"])
    other = segment_items(tow)[0]
    assert any("other towsport, not wakesurf" in x for x in other["info"])
    plain = segment_items(_seg("plain", "clips", 0, 90, 30.0, falls=[_fall(1.0)]))[0]
    assert not any("scorer leaves it out" in x for x in plain["info"])
