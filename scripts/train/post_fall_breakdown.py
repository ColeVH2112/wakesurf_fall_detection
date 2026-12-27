"""Per-fall breakdown of post_fall_boxed, with the definitions of scripts/eval/detector_stats.py (imported from it).

usage: .venv/bin/python scripts/train/post_fall_breakdown.py --tag yolov8n-960 ft2-960 ft3-960 [--dataset clips cwsa]
                                                             [--json OUT.json]

For each fall that detector_stats.py counts (reference box in the 1 s before the fall, footage after fall + 0.4 s),
prints the number of frames in [fall + 0.4 s, min(fall + 2.0 s, end of shot)] with a person box at conf >= 0.25 whose
height is >= 0.6 x the pre-fall median height, per tag. The totals equal detector_stats.py's post_fall_boxed x frames.
Also per tag: on_board = how many of those frames have that person box overlapping one of the same model's surfboard
boxes at conf >= 0.25 by IoU >= 0.3 or with the person box center inside the board box (a loose or airborne board
taken for a person; a model with no surfboard output, such as ft1, always gives 0 here).
Falls where a tag boxes more frames than the first tag are listed, so the frames can be looked at.
"""
import argparse, json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import detector_stats as DS  # noqa: E402
from wakesurf_fall_detection.evalkit.cache import load_cached_frames  # noqa: E402
from wakesurf_fall_detection.evalkit.datasets import load_segments  # noqa: E402


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def on_board(p, boards):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return any(iou(p, b) >= 0.3 or (b[0] <= cx <= b[2] and b[1] <= cy <= b[3]) for b in boards)


def per_fall(tag, dataset):
    segs, _ = load_segments([dataset])
    out = {}
    for s in segs:
        if s["kind"] != "wakesurf" or s["slow_motion"]:
            continue
        frames = load_cached_frames(tag, s["clip_id"])
        fps, f0, f1 = s["fps"], s["f0"], s["f1"]
        for fall in s["falls"]:
            tf = fall["t"]
            pre = [DS.best_person(frames[i], None) for i in
                   range(max(f0, f0 + round((tf - DS.PRE_S) * fps)), f0 + round(tf * fps)) if i < len(frames)]
            hs = [p[1] for p in pre if p and p[0] >= DS.CONF]
            if not hs:
                continue
            ref = statistics.median(hs)
            a = f0 + round((tf + DS.POST_START_S) * fps)
            b = min(f0 + round((tf + DS.POST_END_S) * fps), f1)
            if b <= a:
                continue
            n = ok = board = 0
            times = []
            for i in range(a, b):
                n += 1
                fr = frames[i] if i < len(frames) else []
                big = [x for x in fr if x[5] == "person" and x[4] >= DS.CONF and (x[3] - x[1]) >= DS.HEIGHT_FRAC * ref]
                if big:
                    ok += 1
                    times.append(round((i - f0) / fps, 2))
                    boards = [x for x in fr if x[5] == "surfboard" and x[4] >= DS.CONF]
                    if any(on_board(p, boards) for p in big):
                        board += 1
            out[f"{s['seg_id']}@{tf}"] = {"frames": n, "boxed": ok, "on_board": board, "times": times}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", required=True)
    ap.add_argument("--dataset", nargs="+", default=["clips", "cwsa"])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = {}
    for ds in a.dataset:
        res[ds] = {t: per_fall(t, ds) for t in a.tag}
        print(f"== {ds}")
        for t in a.tag:
            r = res[ds][t]
            tot_n = sum(v["frames"] for v in r.values())
            tot = sum(v["boxed"] for v in r.values())
            print(f"  {t:14s} boxed {tot}/{tot_n} frames over {len(r)} falls; on a board box: "
                  f"{sum(v['on_board'] for v in r.values())}; falls with any boxed frame: "
                  f"{sum(v['boxed'] > 0 for v in r.values())}")
        base = res[ds][a.tag[0]]
        for t in a.tag[1:]:
            more = [(k, base.get(k, {}).get("boxed", 0), v["boxed"], v["on_board"]) for k, v in res[ds][t].items()
                    if v["boxed"] > base.get(k, {}).get("boxed", 0)]
            print(f"  falls where {t} boxes more frames than {a.tag[0]} (fall, {a.tag[0]}, {t}, {t} on board): {more}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
