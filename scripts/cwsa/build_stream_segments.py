"""CWSA live-stream window labels -> evaluation segments (schema: data/labels/eval/README.md).

usage: .venv/bin/python scripts/cwsa/build_stream_segments.py [--labels data/labels/eval/streams.labels.json]
           [--outdir data/labels/eval] [--cache runs/cache/yolov8n-960] [--check]

One segment per window: frames [0, frames) of data/raw/cwsa_streams/<id>.mp4 (one continuous boat camera, no
hard cuts). Every time is in seconds from frame f0 (here f0 = 0, so it equals the label time).

- riding: one [start_t, end_t] interval per ride (a ride ends at its fall, or when the rider left the frame).
- falls: rides that end in a visible fall. end_type wipeout -> "wipeout"; deliberate_drop and unclear_fall ->
  "drop" with their confidence. post_s = same-shot footage after the fall (to the window end), pre_ride_s =
  riding before the fall inside its ride, starts_riding = the fall's ride was already under way at t = 0.
- left_frame: rides whose end is not visible (the rider left the frame while riding). They get no fall event.
- starts: deep-water start times (rides with start_kind deep_water_start_seen; the time the rider is up).
- starts_riding: the window opens mid-ride.
- camera, not_visible (rider out of view inside a ride), non_boat (footage that is not the boat camera:
  single black frames), rope ([start, release] per ride), rides (per-ride context).

Dataset names come from each window's role: "streams" + role. Roles so far: dev (streamsdev, two windows from
one lake), dev2 (streamsdev2, the window from another venue that was the sealed test until it was scored once on
2026-11-17), dev3 (streamsdev3, two windows from two more venues that were the second sealed test, scored once on
2026-11-17), dev4 (streamsdev4, the third sealed test, scored once on 2026-11-17: a later part of the river
stream and a produced broadcast that is split into boat-camera segments), dev5 (streamsdev5, the fourth sealed
test, scored once on 2026-11-24: two produced broadcasts from two more venues, split into boat-camera segments),
dev6 (streamsdev6, a tower camera at Lake Pleasant, Arizona), dev7 (streamsdev7, the fifth sealed test, scored once on
2026-12-26: tower cameras at two more lakes) and test6 (streamstest6, the name reserved for the next sealed set: listed
in evalkit.datasets.HOLDOUT_DATASETS, loaded only when named).
A window with "split_at_non_boat": true is a produced broadcast that cuts between the boat camera and other
shots. It gives one segment per boat-camera stretch (the gaps between its non_boat intervals) of at least
MIN_SPAN_S, named <id>_b<NN>, each replayed from a cold start like a compilation shot. One frame is dropped
after a cut back and two before a cut away. Rides are clipped to the stretch: a ride the program cuts away from
has no fall event, a ride already under way at a cut back starts at 0, and post_s runs to the cut.
The script checks that each video has a complete detection cache (one entry per frame) and that both files load
with wakesurf_fall_detection.evalkit.datasets.load_segments. --check runs the checks and writes nothing.
It reads only the label file and the cache frame count; it never runs the detector or the decision pipeline.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FALL_TYPE = {"wipeout": "wipeout", "deliberate_drop": "drop", "unclear_fall": "drop"}
MIN_SPAN_S = 5.0  # shorter boat-camera stretches of a split window are not replayed or scored


def boat_spans(W):
    """[(index, start_s, end_s), ...]: the stretches of a window that no non_boat interval covers."""
    out, t = [], 0.0
    for a, b in sorted(W.get("non_boat") or []):
        if a > t:
            out.append((t, a))
        t = max(t, b)
    if t < W["duration_s"]:
        out.append((t, float(W["duration_s"])))
    return [(k, a, b) for k, (a, b) in enumerate(out)]


def build_span(W, k, a, b, problems):
    """One segment for the boat-camera stretch [a, b) of a split window."""
    vid, fps = W["id"], float(W["fps"])
    f0, f1 = int(round(a * fps)) + 1, int(round(b * fps)) - 1
    t0, dur = f0 / fps, (f1 - f0) / fps
    t1 = t0 + dur
    rel = lambda t: r2(min(max(t - t0, 0.0), dur))
    riding, falls, left, starts, rope, nv, rides = [], [], [], [], [], [], []
    for r in W["rides"]:
        if r["end_t"] <= t0 or r["start_t"] >= t1:
            continue
        x, y = rel(r["start_t"]), rel(r["end_t"])
        if y <= x:
            continue
        riding.append([x, y])
        if r["start_kind"] == "deep_water_start_seen" and r["start_t"] >= t0:
            starts.append(x)
        rope.append([x, None if r.get("rope_until_t") is None else rel(r["rope_until_t"])])
        nv += [[rel(p), rel(q)] for p, q in r.get("not_visible") or [] if q > t0 and p < t1]
        et, ends_here = r["end_type"], r["end_t"] < t1
        if et in FALL_TYPE and ends_here:
            post = r2(dur - y)
            if r.get("same_shot_after_s") is not None and abs(r["same_shot_after_s"] - post) > 0.25:
                problems.append(f"{vid} ride {r['ride']}: same_shot_after_s {r['same_shot_after_s']} vs post_s {post}")
            vis = r.get("rider_visible_after_s")
            falls.append({"t": y, "type": FALL_TYPE[et], "confidence": r["fall_confidence"], "post_s": post,
                          "pre_ride_s": r2(y - x), "starts_riding": bool(x <= 0.2),
                          "rider_visible_after": bool(vis and vis > 0), "rider_visible_after_s": vis,
                          "end_type": et, "ride": r["ride"], "note": r.get("qa", {}).get("end", "")})
        elif et == "left_frame":
            left.append({"t": y, "ride": r["ride"], "confidence": r["fall_confidence"]})
        elif et not in FALL_TYPE:
            problems.append(f"{vid} ride {r['ride']}: end_type {et} is not a ride end")
        rides.append({"ride": r["ride"], "start": x, "start_kind": r["start_kind"], "end": y, "end_type": et})
    ride_s = sum(y - x for x, y in riding)
    return {
        "seg_id": f"{vid}_b{k:02d}", "clip_id": vid, "source": f"cwsa-stream-{W['video_id']}", "path": W["path"],
        "f0": f0, "f1": f1, "fps": fps, "duration_s": r2(dur), "kind": "wakesurf", "slow_motion": False,
        "camera": "boat_aft", "camera_note": W["camera"], "rider_size": "medium", "rider_size_source": "by eye",
        "rider_height_frac_median": None, "other_people": True, "holding_rope": True,
        "riding": riding, "falls": falls, "starts": starts, "swimming": [], "starts_riding": bool(riding and riding[0][0] <= 0.2),
        "not_visible": nv, "non_boat": [], "left_frame": left, "rope": rope, "rides": rides,
        "agreement": ("one model annotator per 1210 s chunk (chunks overlap 20 s), merged and checked by a QA agent, "
                      f"then reviewed; {len(W.get('changes') or [])} edit(s) in the window"),
        "note": (f"{W['title']}, stream time {W['start_s_in_stream']}-{W['start_s_in_stream'] + W['duration_s']} s. "
                 f"Boat-camera stretch {k} of the window, file time {r2(t0)}-{r2(t1)} s (the program cuts to other "
                 f"cameras before and after). {len(rides)} ride(s), {ride_s / 60:.2f} riding minutes."),
        "dataset": "streams" + W["role"], "role": W["role"],
    }


def r2(x):
    return None if x is None else round(x + 0.0, 2)


def build(W, problems):
    vid, fps = W["id"], float(W["fps"])
    f0, f1 = 0, int(W["frames"])
    dur = (f1 - f0) / fps
    rel = lambda t: r2(min(max(t - f0 / fps, 0.0), dur))
    riding, falls, left, starts, rope, nv, rides = [], [], [], [], [], [], []
    for r in W["rides"]:
        a, b = rel(r["start_t"]), rel(r["end_t"])
        if b <= a:
            problems.append(f"{vid} ride {r['ride']}: empty riding interval {a}-{b}")
        if riding and a < riding[-1][1]:
            problems.append(f"{vid} ride {r['ride']}: overlaps the previous ride")
        riding.append([a, b])
        if r["start_kind"] == "deep_water_start_seen":
            starts.append(a)
        rope.append([a, None if r.get("rope_until_t") is None else rel(r["rope_until_t"])])
        nv += [[rel(x), rel(y)] for x, y in r.get("not_visible") or []]
        et = r["end_type"]
        if et in FALL_TYPE:
            post = r2(dur - b)
            if r.get("same_shot_after_s") is not None and abs(r["same_shot_after_s"] - post) > 0.05:
                problems.append(f"{vid} ride {r['ride']}: same_shot_after_s {r['same_shot_after_s']} vs post_s {post}")
            vis = r.get("rider_visible_after_s")
            falls.append({"t": b, "type": FALL_TYPE[et], "confidence": r["fall_confidence"], "post_s": post,
                          "pre_ride_s": r2(b - a), "starts_riding": bool(a <= 0.2),
                          "rider_visible_after": bool(vis and vis > 0), "rider_visible_after_s": vis,
                          "end_type": et, "ride": r["ride"], "note": r.get("qa", {}).get("end", "")})
        elif et == "left_frame":
            left.append({"t": b, "ride": r["ride"], "confidence": r["fall_confidence"]})
        else:
            problems.append(f"{vid} ride {r['ride']}: end_type {et} is not a ride end")
        rides.append({"ride": r["ride"], "start": a, "start_kind": r["start_kind"], "end": b, "end_type": et})
    ride_s = sum(b - a for a, b in riding)
    n_edits = len(W.get("changes") or [])
    return {
        "seg_id": vid, "clip_id": vid, "source": f"cwsa-stream-{W['video_id']}", "path": W["path"],
        "f0": f0, "f1": f1, "fps": fps, "duration_s": r2(dur), "kind": "wakesurf", "slow_motion": False,
        "camera": "boat_aft", "camera_note": W["camera"], "rider_size": "medium", "rider_size_source": "by eye",
        "rider_height_frac_median": None, "other_people": True, "holding_rope": True,
        "riding": riding, "falls": falls, "starts": starts, "swimming": [], "starts_riding": bool(riding and riding[0][0] <= 0.2),
        "not_visible": nv, "non_boat": [[rel(x), rel(y)] for x, y in W.get("non_boat") or []],
        "left_frame": left, "rope": rope, "rides": rides,
        "agreement": ("one model annotator per 1210 s chunk (chunks overlap 20 s), merged and checked by a QA agent: "
                      f"every ride end on 0.1 s sheets, every visible deep-water start on 0.2 s sheets, cache cross-check; {n_edits} edit(s)"),
        "note": (f"{W['title']}, stream time {W['start_s_in_stream']}-{W['start_s_in_stream'] + W['duration_s']} s. "
                 f"{len(rides)} rides, {ride_s / 60:.2f} riding minutes; {len(left)} ride end(s) out of view (left_frame)."),
        "dataset": "streams" + W["role"], "role": W["role"],
    }


def check_cache(W, cache, problems):
    p = os.path.join(cache, W["id"] + ".json")
    if not os.path.exists(p):
        problems.append(f"{W['id']}: no cache file {p}")
        return None
    n = len(json.load(open(p))["frames"])
    if n != int(W["frames"]):
        problems.append(f"{W['id']}: cache has {n} frames, labels say {W['frames']}")
    vp = os.path.join(REPO, W["path"])
    if os.path.exists(vp):
        try:
            import cv2
            cap = cv2.VideoCapture(vp)
            nv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            if nv != n:
                problems.append(f"{W['id']}: video reports {nv} frames, cache has {n}")
        except ImportError:
            pass
    else:
        problems.append(f"{W['id']}: video {vp} is missing")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels/eval/streams.labels.json")
    ap.add_argument("--outdir", default="data/labels/eval")
    ap.add_argument("--cache", default="runs/cache/yolov8n-960")
    ap.add_argument("--check", action="store_true", help="validate labels and caches, write nothing")
    a = ap.parse_args()
    os.chdir(REPO)
    doc = json.load(open(a.labels))
    problems, outs = [], {}
    for W in doc["windows"]:
        if W.get("split_at_non_boat"):
            spans = boat_spans(W)
            segs = [build_span(W, k, x, y, problems) for k, x, y in spans if y - x >= MIN_SPAN_S]
            print(f"{W['id']}: {len(segs)} boat-camera segment(s) from {len(spans)} stretch(es), "
                  f"{sum(s['duration_s'] for s in segs):.1f} s of {W['duration_s']} s")
        else:
            segs = [build(W, problems)]
        n = check_cache(W, a.cache, problems)
        print(f"{W['id']}: cache frames {n}")
        outs.setdefault(os.path.join(a.outdir, f"streams{W['role']}.segments.json"), []).extend(segs)
    for p in problems:
        print("PROBLEM", p)
    if a.check:
        sys.exit(1 if problems else 0)
    os.makedirs(a.outdir, exist_ok=True)
    for out, segs in outs.items():
        with open(out, "w") as fh:
            json.dump(segs, fh, indent=1, ensure_ascii=False); fh.write("\n")
        for s in segs:
            ride = sum(b - x for x, b in s["riding"])
            w = sum(f["type"] == "wipeout" for f in s["falls"]); d = sum(f["type"] == "drop" for f in s["falls"])
            print(f"{out}: {s['seg_id']} {s['duration_s'] / 60:.1f} min, riding {ride / 60:.2f} min, {len(s['rides'])} rides, "
                  f"{w} wipeouts, {d} drops, post>=2 s {sum(f['post_s'] >= 2 for f in s['falls'])}, "
                  f"post>=5 s {sum(f['post_s'] >= 5 for f in s['falls'])}, starts {len(s['starts'])}, left_frame {len(s['left_frame'])}")
    sys.path.insert(0, os.path.join(REPO, "src"))
    from wakesurf_fall_detection.evalkit.datasets import load_segments
    for out in outs:
        segs, files = load_segments([out])
        print(f"load_segments({out}): {len(segs)} segment(s), datasets {sorted({s['dataset'] for s in segs})}")
    print(f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
