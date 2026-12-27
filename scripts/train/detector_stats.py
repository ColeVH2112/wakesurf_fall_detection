"""Detector-level numbers on the labeled eval sets, from cached detections (no pipeline involved).

Superseded: use scripts/eval/detector_stats.py, the shared script the other experiments quote (the train report's
numbers come from it since round 2). This one was written before that script existed and counts the post-fall window
slightly differently (clips stock: 47/1185 frames here, 50/1201 there); riding numbers match on cwsa. Kept for its
--per-seg output.

usage: .venv/bin/python scripts/train/detector_stats.py --tag yolov8n-960 [--tag ft1-960 ...] [--dataset clips cwsa]
                                                        [--conf 0.25] [--json OUT.json] [--per-seg]

Time base (data/labels/eval/README.md): segment times are seconds from frame f0, t = (frame - f0) / fps with the
video's own fps (evalkit replay.video_info). Only scored segments count: kind == wakesurf and not slow_motion.
Person boxes are the classes the tracker follows (person, rider_up, person_in_water).

  riding_boxed      fraction of labeled riding frames with at least one person box at conf >= 0.25
  dropouts_per_min  runs of >= 0.2 s inside labeled riding with no person box at conf >= 0.25, per riding minute
                    (a run ends at a boxed frame or at the end of the riding interval)
  weak_frac         fraction of labeled riding frames whose best person box has conf in [0.05, 0.25)
  post_fall_boxed   over frames from fall + 0.4 s to min(fall + 2.0 s, end of segment), the fraction with a person
                    box at conf >= 0.25 whose height is >= 0.6 x the median best-person-box height over the 1 s
                    before the fall (best box = highest-confidence person box at conf >= 0.25; a fall with no such box
                    in that second, or no frame in the window, is left out and counted in n_falls_skipped).
                    Every fall type counts (wipeout and drop); per-fall rows are in the JSON.
"""
import argparse, json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from wakesurf_fall_detection.evalkit.cache import load_cached_frames  # noqa: E402
from wakesurf_fall_detection.evalkit.datasets import load_segments  # noqa: E402
from wakesurf_fall_detection.evalkit.replay import video_info  # noqa: E402

PERSON = {"person", "rider_up", "person_in_water"}


def persons(frame, floor=0.05):
    return [b for b in frame if b[5] in PERSON and b[4] >= floor]


def seg_stats(seg, frames, conf):
    fps = float(video_info(seg)["fps"])
    f0, f1 = seg["f0"], seg["f1"]
    best = []  # per frame of the segment: (best conf, height of best box at >= conf or None)
    hit_heights = []
    for i in range(f0, f1):
        ps = persons(frames[i]) if i < len(frames) else []
        bc = max((b[4] for b in ps), default=0.0)
        strong = [b for b in ps if b[4] >= conf]
        bb = max(strong, key=lambda b: b[4]) if strong else None
        best.append((bc, (bb[3] - bb[1]) if bb else None))
        hit_heights.append([b[3] - b[1] for b in strong])
    n = len(best)
    t_of = lambda k: k / fps
    riding = [False] * n
    for t0, t1 in seg.get("riding", []):
        for k in range(max(0, int(t0 * fps) - 1), min(n, int(t1 * fps) + 2)):
            if t0 <= t_of(k) <= t1:
                riding[k] = True
    r = {"seg": seg["seg_id"], "riding_frames": 0, "boxed": 0, "weak": 0, "dropouts": [], "riding_s": 0.0}
    run = 0
    for k in range(n + 1):
        on = k < n and riding[k]
        if on:
            r["riding_frames"] += 1
            bc = best[k][0]
            if bc >= conf:
                r["boxed"] += 1
            elif bc >= 0.05:
                r["weak"] += 1
        if on and best[k][0] < conf:
            run += 1
        else:
            if run and run / fps >= 0.2 - 1e-9:
                r["dropouts"].append([round(t_of(k - run), 3), round(run / fps, 3)])
            run = 0
    r["riding_s"] = r["riding_frames"] / fps
    falls = []
    for f in seg.get("falls", []):
        t = f["t"]
        pre = [best[k][1] for k in range(n) if t - 1.0 <= t_of(k) < t and best[k][1] is not None]
        win = [k for k in range(n) if t + 0.4 <= t_of(k) <= min(t + 2.0, n / fps)]
        row = {"seg": seg["seg_id"], "t": t, "type": f.get("type"), "window_frames": len(win)}
        if not pre or not win:
            row["skipped"] = "no pre-fall box" if not pre else "no frames after fall + 0.4 s"
        else:
            ref = statistics.median(pre)
            row["ref_height"] = round(ref, 1)
            row["boxed_frames"] = sum(any(h >= 0.6 * ref for h in hit_heights[k]) for k in win)
        falls.append(row)
    r["falls"] = falls
    return r


def summarize(rows):
    rf = sum(r["riding_frames"] for r in rows)
    rs = sum(r["riding_s"] for r in rows)
    drops = sum(len(r["dropouts"]) for r in rows)
    falls = [f for r in rows for f in r["falls"]]
    ok = [f for f in falls if "skipped" not in f]
    wf = sum(f["window_frames"] for f in ok)
    bf = sum(f["boxed_frames"] for f in ok)
    return {"riding_minutes": round(rs / 60, 2), "riding_frames": rf,
            "riding_boxed": round(sum(r["boxed"] for r in rows) / max(rf, 1), 4),
            "dropouts": drops, "dropouts_per_min": round(drops / max(rs / 60, 1e-9), 3),
            "dropout_s_total": round(sum(d[1] for r in rows for d in r["dropouts"]), 2),
            "weak_frac": round(sum(r["weak"] for r in rows) / max(rf, 1), 4),
            "post_fall_boxed": round(bf / max(wf, 1), 4), "post_fall_frames": f"{bf}/{wf}",
            "n_falls_used": len(ok), "n_falls_skipped": len(falls) - len(ok),
            "falls_with_any_boxed_frame": sum(f["boxed_frames"] > 0 for f in ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--dataset", nargs="+", default=["clips", "cwsa"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--json", default=None)
    ap.add_argument("--per-seg", action="store_true")
    a = ap.parse_args()
    segs, _ = load_segments(a.dataset)
    segs = [s for s in segs if s.get("kind", "wakesurf") == "wakesurf" and not s.get("slow_motion")]
    out = {}
    for tag in a.tag:
        out[tag] = {}
        for ds in a.dataset:
            rows = [seg_stats(s, load_cached_frames(tag, s["clip_id"]), a.conf) for s in segs if s["dataset"] == ds]
            out[tag][ds] = {"summary": summarize(rows), "rows": rows}
            print(tag, ds, json.dumps(out[tag][ds]["summary"]))
            if a.per_seg:
                for r in rows:
                    if r["dropouts"]:
                        print("   ", r["seg"], "dropouts", r["dropouts"])
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
