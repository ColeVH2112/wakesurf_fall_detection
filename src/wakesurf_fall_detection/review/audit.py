"""Label audit: a static page to check every ground-truth label by eye, and a report of the verdicts.

python -m wakesurf_fall_detection.review audit --out runs/review/label-audit
python -m wakesurf_fall_detection.review audit-report label-audit-export.json

The page is built from the label files alone. It shows no detector boxes, alerts or
scores, so each label is judged against the picture and nothing else. Verdicts stay
in the browser (localStorage) until they are exported to a JSON file, which
audit-report reads. Nothing here ever writes a label file.

Time mapping. A label time t is in seconds from the segment's first frame f0, so it
names file frame f0 + round(t * fps) and file time f0 / fps + t. A time exactly
halfway between two frames goes to the later frame. A label that names a frame at or
past the segment end (a ride the program cuts away from ends on the cut) is shown on
the segment's last frame, and the page says so.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote

from .media import site_video
from .site import STATIC, _js, safe_name

FORMAT = "wakesurf-label-audit/1"
SKIM_MIN_S = 60.0
PRE_S = POST_S = 4.0
KINDS = ("fall", "ride_end", "ride_start")
KIND_TEXT = {"fall": "fall", "ride_end": "ride end with no fall", "ride_start": "ride start"}
KIND_PLURAL = {"fall": "falls", "ride_end": "ride ends with no fall", "ride_start": "ride starts"}
# Stream sessions carry the main evidence, so they come first.
DATASET_ORDER = (
    "streamsdev",
    "streamsdev2",
    "streamsdev3",
    "streamsdev4",
    "streamsdev5",
    "clips",
    "cwsa",
    "cwsa2dev",
    "cwsa2test",
)
VERDICTS = ("correct", "not_as_labeled", "time_off", "wrong_type", "not_sure")
VERDICT_TEXT = {
    "correct": "correct",
    "not_as_labeled": "not as labeled",
    "time_off": "time is off",
    "wrong_type": "wrong type",
    "not_sure": "not sure",
}
ASSETS = ("style.css", "common.js", "audit.js")
TIE_EPS = 1e-6


def verdict_text(code: str | None, kind: str) -> str:
    """The words on the verdict button for this kind of item."""
    if code == "not_as_labeled":
        return {"fall": "not a fall", "ride_start": "not a ride start"}.get(
            kind, "not what the label says"
        )
    if code == "wrong_type" and kind == "ride_end":
        return "it is a fall"
    return VERDICT_TEXT.get(code or "", "unchecked")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_rank(name: str) -> tuple:
    stream = 0 if str(name).startswith("streams") else 1
    pos = DATASET_ORDER.index(name) if name in DATASET_ORDER else len(DATASET_ORDER)
    return (stream, pos, str(name))


def label_files(
    root: Path, labels: list[Path] | None = None, datasets: list[str] | None = None
) -> list[Path]:
    """The segment files to audit. Default: every tuning set (the sealed sets only when named)."""
    from ..evalkit.datasets import HOLDOUT_DATASETS

    eval_dir = root / "data" / "labels" / "eval"
    files = [Path(f).resolve() for f in labels or []]
    for name in datasets or []:
        f = eval_dir / f"{name}.segments.json"
        if not f.exists():
            raise FileNotFoundError(f"no label file for dataset {name!r}: {f}")
        files.append(f.resolve())
    if not files:
        files = sorted(
            f.resolve()
            for f in eval_dir.glob("*.segments.json")
            if f.name.split(".")[0] not in HOLDOUT_DATASETS
        )
    seen: list[Path] = []
    for f in files:
        if f not in seen:
            seen.append(f)
    return seen


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path.resolve())


def read_segments(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("segments", [])
    out = []
    for s in data or []:
        s = dict(s)
        s.setdefault("dataset", Path(path).name.split(".")[0])
        out.append(s)
    return out


def label_frame(t: float, f0: int, f1: int, fps: float) -> dict:
    """The file frame a label time names, and the frame the page shows for it."""
    x = float(t) * float(fps)
    named = int(f0) + math.floor(x + 0.5 + TIE_EPS)
    tie = abs((x - math.floor(x)) - 0.5) < TIE_EPS
    shown = min(max(named, int(f0)), int(f1) - 1)
    return {"named": named, "shown": shown, "tie": tie}


def file_time(t: float, f0: int, fps: float) -> float:
    return round(int(f0) / float(fps) + float(t), 3)


def item_key(dataset: str, seg_id: str, kind: str, t: float) -> str:
    return f"{dataset}|{seg_id}|{kind}|{float(t):.3f}"


def _ride_for(seg: dict, *, start: float | None = None, end: float | None = None) -> dict | None:
    for r in seg.get("rides") or []:
        if start is not None and abs(float(r.get("start", -1e9)) - start) < 0.011:
            return r
        if end is not None and abs(float(r.get("end", -1e9)) - end) < 0.011:
            return r
    return None


def segment_items(seg: dict, seg_index: int = 0) -> list[dict]:
    """Every checkable label in one segment: falls, ride ends with no fall, ride starts.

    falls_in_fade entries are not items: they lie after the scored footage ends.
    """
    ds, sid = seg["dataset"], seg["seg_id"]
    f0, f1, fps = int(seg.get("f0") or 0), int(seg["f1"]), float(seg["fps"])
    dur = (f1 - f0) / fps
    out: list[dict] = []
    # The scorer leaves out shots that are not wakesurfing and slow-motion shots.
    seg_info = []
    kind_label = seg.get("kind") or "wakesurf"
    if kind_label != "wakesurf":
        seg_info.append(
            f"This shot is labeled {kind_label.replace('_', ' ')}, not wakesurf, "
            "so the scorer leaves it out."
        )
    if seg.get("slow_motion"):
        seg_info.append(
            "This shot is slow motion. The scorer leaves it out, and its times are not real time."
        )

    def add(kind: str, t: float, **extra) -> None:
        fr = label_frame(t, f0, f1, fps)
        info = seg_info + list(extra.pop("info", []))
        if fr["named"] >= f1:
            info.append(
                f"The label time names frame {fr['named']}, the first frame after this segment. "
                f"The segment's last frame, {fr['shown']}, is shown instead."
            )
        elif fr["named"] < f0:
            info.append(f"The label time is before the segment start. Frame {f0} is shown.")
        if fr["tie"]:
            info.append(
                f"The label time is exactly between frames {fr['named'] - 1} and {fr['named']}. "
                "The later one is shown."
            )
        out.append(
            {
                "key": item_key(ds, sid, kind, t),
                "ds": ds,
                "seg": seg_index,
                "seg_id": sid,
                "kind": kind,
                "t": round(float(t), 3),
                "frame": fr["shown"],
                "named": fr["named"],
                "tie": fr["tie"],
                "file_t": file_time(t, f0, fps),
                "type": extra.get("type"),
                "conf": extra.get("conf"),
                "note": extra.get("note") or "",
                "ride": extra.get("ride"),
                "info": info,
            }
        )

    for f in seg.get("falls") or []:
        info = []
        if f.get("end_type") and f.get("end_type") != f.get("type"):
            info.append(f"Ride end type in the raw labels: {str(f['end_type']).replace('_', ' ')}.")
        if f.get("rider_visible_after_s") is not None:
            info.append(f"Rider in view for {f['rider_visible_after_s']} s after the fall.")
        elif f.get("post_s") is not None and float(f["post_s"]) < 30:
            info.append(f"Footage after the fall: {f['post_s']} s.")
        add(
            "fall",
            float(f["t"]),
            type=f.get("type"),
            conf=f.get("confidence"),
            note=f.get("note"),
            ride=f.get("ride"),
            info=info,
        )
    for e in seg.get("left_frame") or []:
        t = float(e["t"])
        at_cut = label_frame(t, f0, f1, fps)["named"] >= f1 - 1
        why = (
            "The boat-camera stretch ends here: the program cuts away while the rider is still up."
            if at_cut and str(sid).rsplit("_", 1)[-1].startswith("b")
            else "Labeled as the rider leaving the picture still riding, so no fall event."
        )
        add(
            "ride_end",
            t,
            conf=e.get("confidence"),
            note=e.get("note") or "rider left the picture or the program cut away",
            ride=e.get("ride"),
            info=[why],
        )
    for a, b in seg.get("riding") or []:
        a, b = float(a), float(b)
        info = [f"Labeled riding from {a:.2f} s to {b:.2f} s ({b - a:.1f} s)."]
        ride = _ride_for(seg, start=a)
        if ride and ride.get("start_kind"):
            info.append(
                f"Start kind in the raw labels: {str(ride['start_kind']).replace('_', ' ')}."
            )
        if a <= 0.0 and seg.get("starts_riding"):
            info.append("The rider is already up at the first frame of this footage.")
        add("ride_start", a, ride=(ride or {}).get("ride"), info=info)
    order = {"ride_start": 0, "fall": 1, "ride_end": 2}
    out.sort(key=lambda it: (it["t"], order[it["kind"]]))
    return out if dur > 0 else []


def collect(root: Path, files: list[Path]) -> dict:
    """Segments in audit order (streams first, then by video file and start frame) and their items."""
    segs: list[dict] = []
    file_info = []
    for f in files:
        s = read_segments(f)
        file_info.append(
            {
                "file": _rel(f, root),
                "sha256": sha256_file(f),
                "datasets": sorted({x["dataset"] for x in s}, key=dataset_rank),
                "segments": len(s),
            }
        )
        segs += s
    segs.sort(
        key=lambda s: (
            dataset_rank(s["dataset"]),
            s.get("path") or "",
            int(s.get("f0") or 0),
            s["seg_id"],
        )
    )
    seen = set()
    for s in segs:
        k = (s["dataset"], s["seg_id"])
        if k in seen:
            raise ValueError(f"segment {k} appears twice in the label files")
        seen.add(k)
    items: list[dict] = []
    for i, s in enumerate(segs):
        items += segment_items(s, i)
    return {"segments": segs, "items": items, "files": file_info}


def counts(segs: list[dict], items: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for s in segs:
        c = out.setdefault(
            s["dataset"],
            {"segments": 0, "skim": 0, "fade_left_out": 0, **{k: 0 for k in KINDS}},
        )
        c["segments"] += 1
        c["fade_left_out"] += len(s.get("falls_in_fade") or [])
        if (int(s["f1"]) - int(s.get("f0") or 0)) / float(s["fps"]) > SKIM_MIN_S:
            c["skim"] += 1
    for it in items:
        out[it["ds"]][it["kind"]] += 1
    return out


def build_audit(
    out: str | Path,
    root: str | Path = ".",
    labels: list[Path] | None = None,
    datasets: list[str] | None = None,
) -> tuple[Path, dict]:
    """Write the audit site to `out`. Returns its index.html and the per-dataset counts."""
    from ..evalkit.datasets import HOLDOUT_DATASETS

    root = Path(root).resolve()
    out = Path(out).resolve()
    files = label_files(root, labels, datasets)
    got = collect(root, files)
    segs, items = got["segments"], got["items"]
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        shutil.copy(STATIC / name, out / "assets" / name)
    shutil.copy(STATIC / "audit.html", out / "index.html")

    videos: dict[str, tuple] = {}
    seg_rows = []
    for s in segs:
        path = s.get("path")
        if path not in videos:
            src = (root / path).resolve() if path else None
            videos[path] = (
                site_video(src, out, safe_name(s.get("clip_id") or s["seg_id"]))
                if src
                else (None, None, "no video path in labels")
            )
        url, info, vnote = videos[path]
        f0, f1, fps = int(s.get("f0") or 0), int(s["f1"]), float(s["fps"])
        dur = (f1 - f0) / fps
        seg_rows.append(
            {
                "ds": s["dataset"],
                "seg_id": s["seg_id"],
                "key": f"{s['dataset']}|{s['seg_id']}",
                "path": path,
                "video": quote(url.replace("\\", "/")) if url else None,
                "video_note": vnote,
                "fps": fps,
                "vfps": (info or {}).get("fps") or fps,
                "vstart": (info or {}).get("start_time", 0.0),
                "w": (info or {}).get("width"),
                "h": (info or {}).get("height"),
                "f0": f0,
                "f1": f1,
                "dur": round(dur, 3),
                "kind": s.get("kind"),
                "camera": s.get("camera"),
                "note": s.get("note") or "",
                "riding": s.get("riding") or [],
                "falls": [[f["t"], f.get("type")] for f in s.get("falls") or []],
                "ends": [e["t"] for e in s.get("left_frame") or []],
                "fade": len(s.get("falls_in_fade") or []),
                "skim": dur > SKIM_MIN_S,
            }
        )
    built_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    build_id = hashlib.sha256(
        (built_at + "".join(f["sha256"] for f in got["files"])).encode()
    ).hexdigest()[:12]
    per_ds = counts(segs, items)
    sealed = sorted(d for d in per_ds if d in HOLDOUT_DATASETS)
    data = {
        "format": FORMAT,
        "build": {
            "id": build_id,
            "built_at": built_at,
            "root": str(root),
            "labels": got["files"],
            "sealed": sealed,
            "pre_s": PRE_S,
            "post_s": POST_S,
            "skim_min_s": SKIM_MIN_S,
        },
        "datasets": [{"name": d, **per_ds[d]} for d in sorted(per_ds, key=dataset_rank)],
        "segments": seg_rows,
        "items": items,
    }
    (out / "data" / "audit.js").write_text(_js("audit", data))
    return out / "index.html", per_ds


# ---------------------------------------------------------------- report


def load_export(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a label audit export ({FORMAT})")
    return data


def resolve_root(export: dict, root: str | Path | None = None) -> Path:
    """The repository root to check the label files against.

    A root given on the command line wins. Otherwise the root the page was built from is
    used if it still exists, and the current folder if it does not.
    """
    if root is not None:
        return Path(root).resolve()
    built = (export.get("site") or {}).get("root")
    if built and Path(built).is_dir():
        return Path(built).resolve()
    return Path(".").resolve()


def label_changes(export: dict, root: str | Path) -> list[dict]:
    """Each label file named in the export, with the checksum then and now."""
    root = Path(root).resolve()
    out = []
    for f in (export.get("site") or {}).get("labels") or []:
        p = Path(f["file"])
        p = p if p.is_absolute() else root / p
        now = sha256_file(p) if p.exists() else None
        out.append(
            {
                "file": f["file"],
                "path": p,
                "datasets": list(f.get("datasets") or []),
                "then": f.get("sha256"),
                "now": now,
                "status": "missing"
                if now is None
                else "unchanged"
                if now == f.get("sha256")
                else "changed",
            }
        )
    return out


def judged_label(it: dict) -> dict:
    """The label an exported verdict or note was made against."""
    if it.get("judged_label"):
        return it["judged_label"]
    return {
        "path": it.get("video"),
        "f0": it.get("f0"),
        "fps": it.get("fps"),
        "frame": it.get("frame"),
        "named": it.get("frame_named"),
        "type": it.get("type"),
    }


def label_diff(a: dict, b: dict) -> list[str]:
    """What differs between the label a verdict judged (a) and the label now (b)."""
    out = []
    if a.get("path") != b.get("path"):
        out.append(f"video was {a.get('path')}, now {b.get('path')}")
    if a.get("f0") is not None and int(a["f0"]) != int(b["f0"]):
        out.append(f"segment start was frame {a['f0']}, now {b['f0']}")
    if a.get("fps") is not None and abs(float(a["fps"]) - float(b["fps"])) > 1e-6:
        out.append(f"fps was {a['fps']}, now {b['fps']}")
    frame_moved = a.get("frame") is not None and int(a["frame"]) != int(b["frame"])
    named_moved = a.get("named") is not None and int(a["named"]) != int(b["named"])
    if frame_moved or named_moved:
        was = a.get("named") if a.get("named") is not None else a.get("frame")
        out.append(f"labeled frame was {was}, now {b['named']}")
    if (a.get("type") or None) != (b.get("type") or None):
        out.append(f"type was {a.get('type') or 'none'}, now {b.get('type') or 'none'}")
    return out


def current_labels(changes: list[dict]) -> dict[str, dict | None]:
    """The current label of every item key, by dataset (None when the dataset's file is gone)."""
    out: dict[str, dict | None] = {}
    for c in changes:
        if c["status"] == "missing":
            for d in c["datasets"]:
                out[d] = None
            continue
        for s in read_segments(c["path"]):
            labs = out.setdefault(s["dataset"], {})
            for it in segment_items(s):
                labs[it["key"]] = {
                    "path": s.get("path"),
                    "f0": int(s.get("f0") or 0),
                    "fps": float(s["fps"]),
                    "frame": it["frame"],
                    "named": it["named"],
                    "type": it.get("type"),
                }
    return out


def label_status(it: dict, current: dict[str, dict | None]) -> str | None:
    """None when the item's label is still the one that was judged, else what changed."""
    ds = it.get("dataset")
    if ds not in current:
        return "LABEL NOT CHECKED: no label file for this dataset in the export"
    labs = current[ds]
    if labs is None:
        return "LABEL FILE MISSING now"
    now = labs.get(item_key(ds, it["seg_id"], it["kind"], it["label_t"]))
    if now is None:
        return "LABEL CHANGED: this label is not in the current file"
    diff = label_diff(judged_label(it), now)
    return "LABEL CHANGED: " + ", ".join(diff) if diff else None


def one_line(text: str | None) -> str:
    """Notes may hold line breaks. The report keeps one line per item."""
    return re.sub(r"\s*[\r\n]+\s*", " / ", str(text or "")).strip()


def _s(v, nd: int = 3) -> str:
    return "n/a" if v is None else f"{float(v):.{nd}f}"


def _verdict_table(items: list[dict]) -> list[str]:
    head = ["dataset", "items", "checked", *[VERDICT_TEXT[v] for v in VERDICTS]]
    rows = []
    for d in sorted({it["dataset"] for it in items}, key=dataset_rank):
        its = [it for it in items if it["dataset"] == d]
        rows.append(
            [
                d,
                str(len(its)),
                str(sum(1 for it in its if it.get("verdict"))),
                *[str(sum(1 for it in its if it.get("verdict") == v)) for v in VERDICTS],
            ]
        )
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    return [
        "  "
        + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
        for r in [head, *rows]
    ]


def report_lines(export: dict, root: str | Path = ".") -> list[str]:
    site = export.get("site") or {}
    items = export.get("items") or []
    root = Path(root).resolve()
    lines = [
        f"Label audit export of the page built {site.get('built_at', '?')} (build {site.get('build_id', '?')}), "
        f"exported {export.get('exported_at', '?')}.",
        "",
        f"Label files now, under {root}:",
    ]
    changes = label_changes(export, root)
    changed = [c for c in changes if c["status"] != "unchanged"]
    for c in changes:
        if c["status"] == "unchanged":
            lines.append(f"  {c['file']}: unchanged (sha256 {c['now'][:12]})")
        elif c["status"] == "missing":
            lines.append(f"  {c['file']}: MISSING now (sha256 then {str(c['then'])[:12]})")
        else:
            lines.append(
                f"  {c['file']}: CHANGED since the page was built "
                f"(sha256 then {str(c['then'])[:12]}, now {c['now'][:12]})"
            )
    if changed:
        lines.append(
            "WARNING: label files changed since this page was built. Times and types below are "
            "from the labels the page was built from, not the current files."
        )
    current = current_labels(changes)

    # The page lists falls and ride ends. Ride starts appear only when switched on.
    scope = [it for it in items if it["kind"] != "ride_start"]
    starts = [it for it in items if it["kind"] == "ride_start"]
    done = lambda its: sum(1 for it in its if it.get("verdict"))  # noqa: E731
    by_kind = ", ".join(
        f"{KIND_PLURAL[k]} {done([it for it in scope if it['kind'] == k])} of "
        f"{sum(1 for it in scope if it['kind'] == k)}"
        for k in ("fall", "ride_end")
    )
    lines += [
        "",
        f"Checked {done(scope)} of {len(scope)} falls and ride ends ({by_kind}).",
        f"Ride starts (on the page only when switched on): {done(starts)} of {len(starts)} checked.",
        "",
        "Verdicts per dataset, falls and ride ends:",
        *_verdict_table(scope),
    ]
    if done(starts):
        lines += ["", "Verdicts per dataset, ride starts:", *_verdict_table(starts)]

    judged = [it for it in items if it.get("verdict") or it.get("note")]
    moved = [(it, st) for it in judged if (st := label_status(it, current))]
    lines += ["", f"Checked or noted items whose label changed since the verdict: {len(moved)}"]
    for it, st in moved:
        lines.append("  " + item_line(it, st))

    status = dict((id(it), st) for it, st in moved)
    flagged = [it for it in items if it.get("verdict") and it.get("verdict") != "correct"]
    lines += ["", f"Items not marked correct: {len(flagged)}"]
    for it in flagged:
        lines.append("  " + item_line(it, status.get(id(it))))
    noted = [it for it in items if it.get("note") and it.get("verdict") in (None, "correct")]
    if noted:
        lines += ["", f"Notes on items marked correct or not checked: {len(noted)}"]
        for it in noted:
            lines.append("  " + item_line(it, status.get(id(it))))

    missing = export.get("missing_falls") or []
    lines += ["", f"Missing falls added by the owner: {len(missing)}"]
    for m in missing:
        lines.append(
            f"  {m.get('dataset')} | {m.get('seg_id')} | at {_s(m.get('t'))} s in the segment | "
            f"file {_s(m.get('file_t'))} s | frame {m.get('frame')} | note: {one_line(m.get('note')) or '(none)'}"
        )
    skimmed = export.get("skimmed_segments") or []
    lines += ["", f"Segments marked skimmed to the end: {len(skimmed)}"]
    for s in skimmed:
        lines.append(f"  {s.get('dataset')} | {s.get('seg_id')} | {_s(s.get('duration_s'), 1)} s")
    unmatched = export.get("unmatched_imports") or []
    if unmatched:
        lines += ["", f"Imported entries that were not applied on the page: {len(unmatched)}"]
        for u in unmatched:
            lines.append("  " + json.dumps(u, sort_keys=True, ensure_ascii=False))
    return lines


def item_line(it: dict, status: str | None = None) -> str:
    kind = it.get("kind")
    what = f"{it.get('type')}" if kind == "fall" else KIND_TEXT.get(kind, str(kind))
    parts = [
        str(it.get("dataset")),
        str(it.get("seg_id")),
        f"label {_s(it.get('label_t'))} s",
        f"file {_s(it.get('file_t'))} s",
        f"{what}" + (f" ({it['confidence']})" if it.get("confidence") else ""),
        verdict_text(it.get("verdict"), kind),
    ]
    if it.get("verdict") == "time_off" and it.get("corrected_t") is not None:
        parts.append(
            f"corrected {_s(it['corrected_t'])} s (file {_s(it.get('corrected_file_t'))} s, "
            f"frame {it.get('corrected_frame')}, {float(it.get('corrected_minus_label_s') or 0):+.3f} s)"
        )
    if it.get("verdict") == "wrong_type" and it.get("corrected_type"):
        parts.append(f"corrected type {it['corrected_type']}")
    parts.append(f"note: {one_line(it.get('note')) or '(none)'}")
    if status:
        parts.append(status)
    return " | ".join(parts)
