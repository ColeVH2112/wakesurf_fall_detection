"""Build the static review site: an overview of runs and a player page per segment.

The site must open from disk (file://), where fetch() is blocked, so all data is
written as small .js files that call window.reviewLoad(kind, data) and are loaded
by <script> tags. The player pulls one segment's file on demand.
"""

from __future__ import annotations

import json
import re
import shutil
import string
import time
from pathlib import Path
from urllib.parse import quote

from .media import site_video
from .outcomes import (
    FAILURES,
    OUTCOME_LABELS,
    SEVERITY,
    TraceView,
    event_class,
    failure_items,
    group_items,
    score_segment,
    summarize,
)
from .runs import (
    EvalRun,
    find_detector_tag,
    load_detections,
    load_run,
    load_segments,
    resolve_frame_range,
)

STATIC = Path(__file__).parent / "static"
# The results site's own scripts and styles. The label audit page (audit.html, audit.js)
# shares the folder but is not part of this site.
SITE_ASSETS = ("common.js", "overview.js", "player.js", "style.css")
KNOWN_STATES = ["idle", "starting", "riding", "fall_suspected", "rider_down", "recovery"]


def safe_name(seg_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", seg_id)


def _js(kind: str, data: dict) -> str:
    # </script> can't appear in a JSON payload loaded by a script tag, but escape it anyway.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return f"window.reviewLoad({json.dumps(kind)},{payload});\n"


def _r(v, nd: int):
    return None if v is None else round(float(v), nd)


class StateIndex:
    """Stable small integers for state names, known lifecycle states first."""

    def __init__(self):
        self.names: list[str] = list(KNOWN_STATES)

    def __call__(self, name) -> int:
        name = str(name or "unknown").lower()
        if name not in self.names:
            self.names.append(name)
        return self.names.index(name)


def compact_trace(trace: list[dict], states: StateIndex) -> dict:
    """Columnar per-frame trace. Every field is optional."""
    cols = {k: [] for k in ("t", "s", "b", "id", "tst", "h", "p", "up", "sw")}
    for r in trace:
        cols["t"].append(_r(r.get("t", 0.0), 3))
        cols["s"].append(states(r.get("state")))
        box = r.get("primary")
        cols["b"].append([round(float(v)) for v in box] if box else None)
        cols["id"].append(r.get("primary_id"))
        cols["tst"].append(_r(r.get("time_since_track"), 2))
        cols["h"].append(_r(r.get("box_height_frac"), 4))
        present = r.get("track_present")
        cols["p"].append(int(bool(present if present is not None else box)))
        cols["up"].append(_r(r.get("rider_up_conf"), 2))
        cols["sw"].append(_r(r.get("person_in_water_conf"), 2))
    return cols


def state_bands(cols: dict) -> list[list]:
    """Run-length encode the state column into [t0, t1, state] bands."""
    bands: list[list] = []
    ts, ss = cols["t"], cols["s"]
    for i, (t, s) in enumerate(zip(ts, ss)):
        if bands and bands[-1][2] == s:
            continue
        if bands:
            bands[-1][1] = t
        bands.append([t, t, s])
    if bands:
        dt = (ts[-1] - ts[0]) / max(len(ts) - 1, 1)
        bands[-1][1] = round(ts[-1] + dt, 3)
    return bands


def compact_dets(frames: list, f0: int, f1: int, classes: list[str]) -> list[list]:
    out = []
    for i in range(f0, f1):
        row = []
        for d in frames[i] if i < len(frames) else []:
            cls = str(d[5]) if len(d) > 5 else "person"
            if cls not in classes:
                classes.append(cls)
            row.append(
                [
                    round(d[0]),
                    round(d[1]),
                    round(d[2]),
                    round(d[3]),
                    round(float(d[4]) * 100),
                    classes.index(cls),
                ]
            )
        out.append(row)
    return out


def alert_outcomes(rec: dict) -> dict[float, str]:
    """Alert time -> what the scorer made of it (caught, late, false_alarm, nobody_riding)."""
    out = {f["alert"]: f["status"] for f in rec["falls"] if f["alert"] is not None}
    out.update({x["t"]: "false_alarm" for x in rec["false_alarms"]})
    out.update({x["t"]: "nobody_riding" for x in rec["nobody_riding"]})
    return out


def _event(e: dict, alert_oc: dict[float, str]) -> dict:
    cls = event_class(e.get("kind", ""))
    out = {
        "kind": e.get("kind"),
        "t": round(float(e["t"]), 3),
        "cls": cls,
        "meta": e.get("meta") or {},
    }
    if cls == "alert" and e["t"] in alert_oc:
        out["oc"] = alert_oc[e["t"]]
    return out


def _fallback_seg(sid: str) -> dict:
    return {
        "seg_id": sid,
        "clip_id": sid,
        "dataset": "unlabeled",
        "kind": "unknown",
        "path": None,
        "f0": 0,
        "f1": 0,
        "fps": 30.0,
        "riding": [],
        "falls": [],
    }


def build(
    run_dirs: list[str | Path],
    out: str | Path,
    root: str | Path = ".",
    labels: list[Path] | None = None,
    cache_dir: str | Path | None = None,
    title: str | None = None,
    include_falls_in_items: bool = True,
) -> Path:
    """Write the site to `out` and return the path of its index.html."""
    root = Path(root).resolve()
    out = Path(out).resolve()
    cache = Path(cache_dir).resolve() if cache_dir else root / "runs" / "cache"
    runs: list[EvalRun] = [load_run(Path(d)) for d in run_dirs]
    segs = load_segments(root, labels)
    (out / "data" / "seg").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    for name in SITE_ASSETS:
        shutil.copy(STATIC / name, out / "assets" / name)
    shutil.copy(STATIC / "index.html", out / "index.html")
    shutil.copy(STATIC / "player.html", out / "player.html")

    order: list[str] = []
    for run in runs:
        order += [s for s in run.order if s not in order]
    letters = string.ascii_uppercase
    states = StateIndex()
    recs: dict[str, list[dict]] = {r.name: [] for r in runs}
    rows = []
    for sid in order:
        seg = segs.get(sid) or _fallback_seg(sid)
        fname = safe_name(sid)
        video_url, info, vnote = (None, None, "no video path in labels")
        src = None
        if seg.get("path"):
            src = (root / seg["path"]).resolve()
            video_url, info, vnote = site_video(src, out, safe_name(seg.get("clip_id") or sid))
        seg = resolve_frame_range(seg, src if src and src.exists() else None, info)
        fps = float(seg.get("fps") or (info or {}).get("fps") or 30.0)
        f0, f1 = int(seg.get("f0") or 0), int(seg.get("f1") or 0)
        seg_runs, row_runs, dets = [], [], {}
        classes: list[str] = []
        det_notes = []
        for k, run in enumerate(runs):
            res = run.results.get(sid)
            short = letters[k % 26]
            if res is None:
                seg_runs.append({"name": run.name, "short": short, "missing": True})
                row_runs.append({"missing": True})
                continue
            events = res["events"]
            rec = score_segment(seg, events, res["warm"])
            recs[run.name].append(rec)
            trace = run.trace(sid)
            cols = compact_trace(trace, states) if trace else None
            tv = TraceView(trace)
            items = (
                failure_items(rec, tv, events, include_falls_in_items, seg.get("riding") or [])
                if sid in segs
                else []
            )
            alert_oc = alert_outcomes(rec)
            tag = find_detector_tag(cache, seg.get("clip_id") or sid, run.detector_tag)
            if tag and tag not in dets and f1 > f0:
                cached = load_detections(str(cache), tag, seg.get("clip_id") or sid)
                if cached:
                    dets[tag] = {
                        "conf": run.det_conf,
                        "frames": compact_dets(cached["frames"], f0, f1, classes),
                    }
                    if run.detector_tag and tag != run.detector_tag:
                        det_notes.append(
                            f"run {short}: detector '{run.detector_tag}' not cached, "
                            f"showing '{tag}' detections"
                        )
            seg_runs.append(
                {
                    "name": run.name,
                    "short": short,
                    "warm": res["warm"],
                    "det": tag,
                    "conf": run.det_conf,
                    "events": [_event(e, alert_oc) for e in events if "t" in e],
                    "trace": cols,
                    "rec": rec,
                    "items": items,
                }
            )
            row_runs.append(
                {
                    "oc": rec["outcomes"],
                    "n": {c: sum(1 for i in items if i["code"] == c) for c in FAILURES},
                    "bands": state_bands(cols) if cols else [],
                    "sus": [e["t"] for e in seg_runs[-1]["events"] if e["cls"] == "suspicion"],
                    "al": [e["t"] for e in seg_runs[-1]["events"] if e["cls"] == "alert"],
                    "fa": [round(float(x["t"]), 3) for x in rec["false_alarms"]],
                    "nr": [round(float(x["t"]), 3) for x in rec["nobody_riding"]],
                    "mf": [f["t"] for f in rec["falls"] if f["status"] == "missed"],
                }
            )
        dur = (f1 - f0) / fps if f1 > f0 else float(seg.get("duration_s") or 0)
        seg_data = {
            "seg_id": sid,
            "clip_id": seg.get("clip_id"),
            "dataset": seg.get("dataset"),
            "kind": seg.get("kind"),
            "camera": seg.get("camera"),
            "note": seg.get("note", ""),
            "labeled": sid in segs,
            "fps": fps,
            "f0": f0,
            "f1": f1,
            "duration": round(dur, 3),
            "video": quote(video_url.replace("\\", "/")) if video_url else None,
            "video_note": vnote,
            "det_notes": det_notes,
            "video_fps": (info or {}).get("fps") or fps,
            "video_start": (info or {}).get("start_time", 0.0),
            "width": (info or {}).get("width"),
            "height": (info or {}).get("height"),
            "truth": {k: seg.get(k) or [] for k in ("riding", "falls", "starts", "swimming")},
            "classes": classes,
            "dets": dets,
            "runs": seg_runs,
            "groups": group_items([r.get("items") for r in seg_runs]),
        }
        (out / "data" / "seg" / f"{fname}.js").write_text(_js("seg", seg_data))
        notes = " ".join(str(f.get("note", "")) for f in seg.get("falls") or [])
        rows.append(
            {
                "id": sid,
                "file": fname,
                "ds": seg.get("dataset"),
                "kind": seg.get("kind"),
                "dur": round(dur, 2),
                "falls": [{"t": f["t"], "type": f.get("type")} for f in seg.get("falls") or []],
                "riding": seg.get("riding") or [],
                "runs": row_runs,
                "q": f"{sid} {seg.get('clip_id', '')} {seg.get('dataset', '')} "
                f"{seg.get('camera', '')} {seg.get('note', '')} {notes}".lower(),
            }
        )

    run_info = []
    for k, run in enumerate(runs):
        scorer = (run.scored or {}).get("summary")
        run_info.append(
            {
                "name": run.name,
                "short": letters[k % 26],
                "description": run.description,
                "detector": run.detector_tag,
                "mode": run.mode,
                "det_conf": run.det_conf,
                "path": str(run.path),
                "summary": summarize(recs[run.name]),
                "by_dataset": {
                    ds: summarize(
                        [r for r, row in zip(recs[run.name], _rows_for(rows, k)) if row["ds"] == ds]
                    )
                    for ds in sorted({row["ds"] for row in _rows_for(rows, k)})
                },
                "scorer_summary": scorer if isinstance(scorer, dict) else None,
            }
        )
    index = {
        "title": title or " vs ".join(r.name for r in runs),
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "states": states.names,
        "severity": SEVERITY,
        "failures": [c for c in SEVERITY if c in FAILURES],
        "labels": OUTCOME_LABELS,
        "runs": run_info,
        "segments": rows,
    }
    (out / "data" / "index.js").write_text(_js("index", index))
    return out / "index.html"


def _rows_for(rows: list[dict], k: int) -> list[dict]:
    """Rows that run k actually scored, in the same order as its outcome records."""
    return [r for r in rows if not r["runs"][k].get("missing")]
