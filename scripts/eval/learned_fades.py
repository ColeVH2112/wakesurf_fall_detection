"""Find where an editor's fade (or other end-of-shot transition) starts at the end of a segment.

Competition passes (cwsa, cwsa2dev) end with a fade to black, often less than a second after a
fall. A boat camera never fades, so fade frames must not be used to train, to pick thresholds
or to score a trigger. This module measures mean frame brightness over the last TAIL_S seconds
of every segment of clips, cwsa and cwsa2dev (streams have no cuts) and finds the fade start:

  ref     median brightness over [end - 3.0, end - 1.5] s (whole segment if it is shorter)
  fade    the longest run at the end of the segment whose frames all differ from ref by more
          than DROP (relative), extended back over frames that already move toward the fade
          (more than EARLY away from ref, same direction)
  cut     fade start minus MARGIN_S; the segment is scored as if it ended there

Which fades are cut (cut_for): every detected end transition on cwsa and cwsa2dev (76 of 78
passes; the label notes confirm a fade to black on the passes that mention one), and on clips
only a fade to black (last frame under DARK of ref). On handheld clips a brightness change at
the end is usually camera motion or the fall's own splash, which is real footage.

Output: runs/learned/fades.json  {"<set>/<seg_id>": {end, fade_t, cut_t, ref, tail: [[t, b], ...]}}
with times in seconds from the segment's first frame (frame f0), like trace t and label times.
"""

from __future__ import annotations

import json
from multiprocessing import get_context

import numpy as np

import learned_data as D

TAIL_S = 4.0
DROP, EARLY, MARGIN_S, DARK = 0.10, 0.04, 0.1, 0.5
FADE_SETS = {"clips": ("clipsw",), "cwsa": ("cwsa",), "cwsa2dev": ("cwsa2dev",)}


def _brightness(job: tuple) -> tuple:
    import cv2
    key, path, f0, f1, fps = job
    cap = cv2.VideoCapture(str(D.ROOT / path))
    start = max(f0, f1 - int(round(TAIL_S * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    out = []
    for f in range(start, f1):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        out.append([round((f - f0) / fps, 4), round(float(g.mean()), 2)])
    cap.release()
    return key, pos == start, out


def fade_start(tail: list, end: float) -> tuple[float, float]:
    """(fade start time or end if none, reference brightness)."""
    t = np.array([x[0] for x in tail])
    b = np.array([x[1] for x in tail])
    m = (t >= end - 3.0) & (t < end - 1.5)
    ref = float(np.median(b[m])) if m.sum() >= 5 else float(np.median(b[: max(1, len(b) // 2)]))
    rel = (b - ref) / max(ref, 1.0)
    if len(rel) == 0 or abs(rel[-1]) <= DROP:
        return end, ref
    sign = np.sign(rel[-1])
    k = len(rel) - 1
    while k > 0 and sign * rel[k - 1] > DROP:
        k -= 1
    while k > 0 and sign * rel[k - 1] > EARLY:
        k -= 1
    return float(t[k]), ref


def cut_for(key: str, entry: dict) -> float:
    """The time a segment is scored up to, under the policy in the module docstring."""
    if entry["fade_t"] >= entry["end"] - 1e-9:
        return entry["end"]
    if key.startswith(("clipsw/", "clipsc/")):
        last = entry["tail"][-1][1] if entry["tail"] else entry["ref"]
        if last >= DARK * entry["ref"]:
            return entry["end"]
    return entry["cut_t"]


def compute(jobs_n: int = 6) -> dict:
    jobs = []
    for ds, sets in FADE_SETS.items():
        for seg in D.load_segments(ds):
            if not D.scorable(seg):
                continue
            for s in sets:
                jobs.append((f"{s}/{seg['seg_id']}", seg["path"], seg["f0"], seg["f1"], float(seg["fps"])))
    out = {}
    with get_context("fork").Pool(jobs_n) as pool:
        for key, seek_ok, tail in pool.imap_unordered(_brightness, jobs):
            j = next(x for x in jobs if x[0] == key)
            end = (j[3] - j[2]) / j[4]
            ft, ref = fade_start(tail, end) if tail else (end, 0.0)
            out[key] = dict(end=round(end, 4), fade_t=round(ft, 4),
                            cut_t=round(min(end, ft - MARGIN_S) if ft < end else end, 4),
                            ref=round(ref, 2), seek_ok=seek_ok, n_tail=len(tail), tail=tail)
    # clips cold uses the same footage as clips warm
    for k in [k for k in out if k.startswith("clipsw/")]:
        out["clipsc/" + k.split("/", 1)[1]] = out[k]
    return out
