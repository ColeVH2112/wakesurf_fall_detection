"""Detector-level statistics from a detection cache, independent of the decision machine.

Usage (repo root, project venv):
    .venv/bin/python scripts/eval/detector_stats.py --tag yolov8n-960 [--tag yolo11n-960 ...]
        [--dataset clips cwsa] [--json out.json] [--class-map '{"rider": "person"}']

Reads runs/cache/<tag>/<video_id>.json and data/labels/eval/<dataset>.segments.json
(only wakesurf, non-slow-motion shots count). Times in labels are seconds from the
shot's first frame f0, so absolute frame = f0 + round(t * fps). Per dataset it prints:

  riding_boxed      share of labeled riding frames with a person box at conf >= 0.25
  dropouts_per_min  runs of >= 0.2 s inside labeled riding with no such box, per riding minute
                    (a run is cut at the end of a riding interval)
  weak_frac         share of riding frames whose best person box has conf in [0.05, 0.25)
  post_fall_boxed   over frames fall+0.4 s .. min(fall+2.0 s, end of shot): share with a person
                    box at conf >= 0.25 whose height >= 0.6 x the median best-box height over
                    the 1 s before the fall (falls are skipped and counted separately when there is no
                    reference box, or when the shot ends before fall+0.4 s)
  ms_per_frame      from runs/cache/<tag>/_meta.json, if present (measured while caching)

The cache needs only person boxes; other classes are ignored.

Caution: weak_frac and any low-confidence setting (rescue_conf, confidence sweeps) are not
comparable between NMS-free detectors (RF-DETR, YOLO26) and YOLOv8/YOLO11. RF-DETR keeps about
8 person boxes per frame at conf >= 0.05 (most below 0.2) against 1.3 to 1.9 for the YOLO models,
and the NMS-free models emit some overlapping duplicate boxes at conf >= 0.25.
Re-check rescue_conf on those caches before using it. The conf >= 0.25 numbers are comparable.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wakesurf_fall_detection.evalkit.cache import load_cached_frames  # noqa: E402
from wakesurf_fall_detection.evalkit.datasets import load_segments  # noqa: E402

CONF = 0.25
FLOOR = 0.05
MIN_RUN_S = 0.2
POST_START_S, POST_END_S, PRE_S, HEIGHT_FRAC = 0.4, 2.0, 1.0, 0.6


def best_person(frame, class_map, floor=FLOOR):
    """(conf, height) of the highest-confidence person box at conf >= floor, or None."""
    best = None
    for x1, y1, x2, y2, c, cls in frame:
        if class_map:
            cls = class_map.get(cls, cls)
        if cls != "person" or c < floor:
            continue
        if best is None or c > best[0]:
            best = (c, y2 - y1)
    return best


def has_person(frame, class_map, conf=CONF, min_h=0.0):
    for x1, y1, x2, y2, c, cls in frame:
        if class_map:
            cls = class_map.get(cls, cls)
        if cls == "person" and c >= conf and (y2 - y1) >= min_h:
            return True
    return False


def stats(tag: str, dataset: str, class_map=None) -> dict:
    segs, _ = load_segments([dataset])
    riding = boxed = weak = 0
    runs = 0
    post_n = post_ok = falls_used = skipped_noref = skipped_nofootage = 0
    for s in segs:
        if s["kind"] != "wakesurf" or s["slow_motion"]:
            continue
        frames = load_cached_frames(tag, s["clip_id"])
        fps, f0, f1 = s["fps"], s["f0"], s["f1"]
        for t0, t1 in s["riding"]:
            a, b = f0 + round(t0 * fps), min(f0 + round(t1 * fps), f1)
            run = 0
            for i in range(a, b):
                fr = frames[i] if i < len(frames) else []
                riding += 1
                if has_person(fr, class_map):
                    boxed += 1
                    if run / fps >= MIN_RUN_S - 1e-9:
                        runs += 1
                    run = 0
                else:
                    run += 1
                bp = best_person(fr, class_map)
                if bp and FLOOR <= bp[0] < CONF:
                    weak += 1
            if run / fps >= MIN_RUN_S - 1e-9:
                runs += 1
        for fall in s["falls"]:
            tf = fall["t"]
            pre = [best_person(frames[i], class_map) for i in
                   range(max(f0, f0 + round((tf - PRE_S) * fps)), f0 + round(tf * fps))
                   if i < len(frames)]
            hs = [p[1] for p in pre if p and p[0] >= CONF]
            if not hs:
                skipped_noref += 1
                continue
            ref = statistics.median(hs)
            a = f0 + round((tf + POST_START_S) * fps)
            b = min(f0 + round((tf + POST_END_S) * fps), f1)
            if b <= a:
                skipped_nofootage += 1
                continue
            falls_used += 1
            for i in range(a, b):
                post_n += 1
                if i < len(frames) and has_person(frames[i], class_map, CONF, HEIGHT_FRAC * ref):
                    post_ok += 1
    # riding minutes from labeled seconds, so fps differences do not matter
    sec = sum((t1 - t0) for s in segs if s["kind"] == "wakesurf" and not s["slow_motion"]
              for t0, t1 in s["riding"])
    return {
        "tag": tag, "dataset": dataset, "riding_frames": riding, "riding_min": round(sec / 60, 3),
        "riding_boxed": round(boxed / riding, 4) if riding else None,
        "dropout_runs": runs,
        "dropouts_per_min": round(runs / (sec / 60), 2) if sec else None,
        "weak_frac": round(weak / riding, 4) if riding else None,
        "post_fall_boxed": round(post_ok / post_n, 4) if post_n else None,
        "post_fall_frames": post_n, "post_fall_falls": falls_used, "post_fall_skipped_no_reference_box": skipped_noref,
        "post_fall_skipped_no_footage": skipped_nofootage,
    }


def ms_per_frame(tag: str):
    p = ROOT / "runs" / "cache" / tag / "_meta.json"
    try:
        return json.loads(p.read_text()).get("ms_per_frame")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", nargs="+", required=True)
    ap.add_argument("--dataset", nargs="+", default=["clips", "cwsa"])
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cm = json.loads(a.class_map) if a.class_map else None
    out = []
    for tag in a.tag:
        for ds in a.dataset:
            r = stats(tag, ds, cm)
            r["ms_per_frame"] = ms_per_frame(tag)
            out.append(r)
    hdr = f"{'tag':16s} {'data':6s} {'riding_boxed':>12s} {'drop/min':>9s} {'weak_frac':>9s} {'post_boxed':>10s} {'(frames,falls)':>15s} {'ms/fr':>6s}"
    print(hdr)
    for r in out:
        print(f"{r['tag']:16s} {r['dataset']:6s} {r['riding_boxed']:12.4f} {r['dropouts_per_min']:9.2f} "
              f"{r['weak_frac']:9.4f} {r['post_fall_boxed'] if r['post_fall_boxed'] is not None else float('nan'):10.4f} "
              f"{str((r['post_fall_frames'], r['post_fall_falls'])):>15s} {str(r['ms_per_frame']):>6s}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
