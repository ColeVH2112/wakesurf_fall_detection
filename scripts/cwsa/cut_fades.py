"""End each competition-pass segment before the editor's fade to black.

usage: .venv/bin/python scripts/cwsa/cut_fades.py data/labels/eval/cwsa.segments.json [more files]
           [--check] [--jobs 6]

CWSA passes end with a fade to black about 0.4 s long, often right after a fall. During the
fade the detector loses the rider, which looks exactly like a fall to a rule that watches for
a missing rider box. A boat camera never fades, so those frames must not be scored: on the
first labeled passes 7 of the "warned" falls were warned only inside the fade.

For each segment this measures mean frame brightness over the last 4 s and finds the fade:

  ref   median brightness over [end - 3.0, end - 1.5] s
  fade  the run of frames at the end that all differ from ref by more than 10%, extended
        back over frames already more than 4% away in the same direction
  cut   fade start minus 0.1 s

The segment then ends at the cut: f1 and duration_s shrink, riding and the other intervals
are clipped, each fall's post_s is recomputed (never raised), and a fall labeled after the
cut moves to `falls_in_fade` (it cannot be scored). `fade_cut` records the old f1 and the
times, so running the script again starts from the original end and changes nothing.
Only brightness and the labels are read, never a system output, so it is safe on the sealed
test passes. Streams have no cuts and clips rarely fade, so run it on the CWSA passes only.
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context
from statistics import median

import cv2  # imported before the workers fork: numpy cannot be first imported in a forked child

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAIL_S, DROP, EARLY, MARGIN_S = 4.0, 0.10, 0.04, 0.1
INTERVAL_KEYS = ("riding", "swimming", "not_visible", "non_boat", "rope")


def brightness_tail(job):
    """[[t, mean gray level], ...] for the last TAIL_S seconds of frames [f0, f1)."""
    path, f0, f1, fps = job
    cap = cv2.VideoCapture(os.path.join(REPO, path))
    start = max(f0, f1 - int(round(TAIL_S * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for f in range(start, f1):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        out.append([(f - f0) / fps, float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())])
    cap.release()
    return out


def fade_start(tail, end):
    """Time the end transition starts, or `end` when the segment does not fade."""
    if not tail:
        return end
    early = [b for t, b in tail if end - 3.0 <= t < end - 1.5]
    ref = median(early) if len(early) >= 5 else median(b for _, b in tail[: max(1, len(tail) // 2)])
    rel = [(b - ref) / max(ref, 1.0) for _, b in tail]
    if abs(rel[-1]) <= DROP:
        return end
    sign = 1.0 if rel[-1] > 0 else -1.0
    k = len(rel) - 1
    while k > 0 and sign * rel[k - 1] > DROP:
        k -= 1
    while k > 0 and sign * rel[k - 1] > EARLY:
        k -= 1
    return tail[k][0]


def apply_cut(seg, tail):
    """A copy of `seg` that ends before its fade. `tail` covers the ORIGINAL end."""
    s = dict(seg)
    f1_old = (seg.get("fade_cut") or {}).get("f1_before", seg["f1"])
    fps = float(seg["fps"])
    end_old = (f1_old - seg["f0"]) / fps
    fade_t = fade_start(tail, end_old)
    if fade_t >= end_old - 1e-9:
        s["f1"] = f1_old
        s["fade_cut"] = {"f1_before": f1_old, "fade_t": None, "cut_t": None}
        end = end_old
    else:
        cut_t = max(0.0, fade_t - MARGIN_S)
        s["f1"] = seg["f0"] + max(1, int(cut_t * fps))
        end = (s["f1"] - seg["f0"]) / fps
        s["fade_cut"] = {"f1_before": f1_old, "fade_t": round(fade_t, 3), "cut_t": round(end, 3)}
    s["duration_s"] = round(end, 3)
    falls_all = list(seg.get("falls", [])) + list(seg.get("falls_in_fade", []))
    keep, lost = [], []
    for f in sorted(falls_all, key=lambda x: x["t"]):
        f = dict(f)
        post_label = f.pop("post_s_before_fade_cut", f.get("post_s"))
        if f["t"] >= end:
            f["post_s"] = post_label
            lost.append(f)
            continue
        room = round(end - f["t"], 3)
        if post_label is None or room < post_label:
            f["post_s_before_fade_cut"] = post_label
            f["post_s"] = room
        else:
            f["post_s"] = post_label
        keep.append(f)
    s["falls"] = keep
    s["falls_in_fade"] = lost
    for key in INTERVAL_KEYS:
        if isinstance(seg.get(key), list):
            s[key] = [[a, min(b, round(end, 3))] for a, b in seg[key] if a < end]
    if isinstance(seg.get("starts"), list):
        s["starts"] = [t for t in seg["starts"] if t < end]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true", help="print what would change, write nothing")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    for path in a.files:
        segs = json.load(open(path))
        jobs = [
            (s["path"], s["f0"], (s.get("fade_cut") or {}).get("f1_before", s["f1"]), float(s["fps"]))
            for s in segs
        ]
        with get_context("fork").Pool(a.jobs) as pool:
            tails = pool.map(brightness_tail, jobs)
        out = [apply_cut(s, t) for s, t in zip(segs, tails)]
        cut = [s for s in out if s["fade_cut"]["cut_t"] is not None]
        secs = [(s["fade_cut"]["f1_before"] - s["f1"]) / float(s["fps"]) for s in cut]
        lost = sum(len(s["falls_in_fade"]) for s in out)
        short = sum(1 for s in out for f in s["falls"] if "post_s_before_fade_cut" in f)
        unread = [s["seg_id"] for s, t in zip(out, tails) if not t]
        print(f"{path}: {len(cut)} of {len(out)} segments end in a fade, "
              f"median {median(secs) if secs else 0:.2f} s cut (max {max(secs, default=0):.2f}), "
              f"{lost} fall(s) inside the fade, {short} fall(s) with less footage after")
        if unread:
            sys.exit(f"could not read frames for {unread}")
        if not a.check:
            with open(path, "w") as fh:
                json.dump(out, fh, indent=1)
                fh.write("\n")


if __name__ == "__main__":
    main()
