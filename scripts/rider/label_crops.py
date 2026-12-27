"""Label every person crop as rider (1), not a rider (0) or ignore (-1), from the ride and fall times.

usage: .venv/bin/python scripts/rider/label_crops.py [VIDEO ...] [--crops runs/rider/crops] [--sheets DIR] [--scores DIR]

The hand labels hold times only, so the rider's box is found here, one ride at a time: the smoothest path of person
boxes of about the rider's size through the ride (dynamic programming over all boxes at confidence >= 0.1). No tracker
and no fall-detector output is involved. If the camera cuts the rider off in the whole ride, the rider's size cannot be read from
the boxes, and the path can follow somebody small in the distance, such as a jet ski. --scores takes what a trained rider
check says about the same boxes (written by score.py) as a hint against that.

  1   on the rider's path (IoU >= 0.5 with it) from start + 0.5 s to the end of the ride - 0.3 s
  0   any other person during a ride (more than a rider height from the path), and everybody from 0.7 s after a ride ends until
      1.5 s before the next one starts (so the fallen rider in the water is "not a rider")
  -1  everything in between, spans marked not_visible, shots that are not from the boat camera, PRONE rides and
      WRONG_PERSON clips

Writes <crops>/<id>.labels.npz (label, ride, after, and group: stream, pass or clip) in the order of <id>.npz. `after` is the time since the ride ended
for boxes that are probably the fallen rider (near where the rider was last seen, for 3.5 s) and infinite for all others. --sheets also writes contact sheets of the
rider path (12 crops per ride plus the ride's most doubtful ones) and of random non-riders for checking by eye.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from wakesurf_fall_detection.evalkit.datasets import HOLDOUT_DATASETS

REPO = Path(__file__).resolve().parents[2]
START_IGNORE, START_OK, END_OK, AFTER_FALL, BEFORE_START = 1.5, 0.5, 0.3, 0.7, 1.5
# fixed screen areas that show a commentator, not the lake (fractions of the frame): never the rider
INSET = {"ELolgpfpTAw_180": (0.80, 0.0, 1.0, 0.24), "vIOAf5-dbwQ_9000": (0.72, 0.0, 1.0, 0.24)}
# clips where the largest person is somebody on the boat, so the path below follows the wrong person (found by looking
# at the sheets of all 179 videos): every box is ignored
WRONG_PERSON = {"BD6oq1EC-mA-Scene-003", "BD6oq1EC-mA-Scene-006", "BD6oq1EC-mA-Scene-021", "BD6oq1EC-mA-Scene-028",
                "Y2U67q9yqdg-Scene-012"}
# rides lying on the belly on the board, on purpose. The same pose is also the first second of many falls, so it is taught
# as neither: every box is ignored (video time)
PRONE = {"UIMMxRUW9Os_3600": [(238.6, 251.9)]}
SHOTS = ("clips", "cwsa", "cwsa2dev")  # single-shot tuning sets (never the sealed ones)


def load_windows():
    """[{id, group, fps, rides: [(start, end, not_visible, start margin, end margin)], skip: [(t0, t1)]}], times in seconds
    of the video file: the stream windows, then every video of the single-shot sets."""
    out = []
    for w in json.loads((REPO / "data/labels/eval/streams.labels.json").read_text())["windows"]:
        if "streams" + w["role"] in HOLDOUT_DATASETS:
            continue  # a sealed test window is never used for training
        nb = [(x["t0"], x["t1"]) if isinstance(x, dict) else (x[0], x[1]) for x in w.get("non_boat") or []]
        rides = [(r["start_t"], r["end_t"], [tuple(v) for v in r.get("not_visible") or []], START_OK, END_OK)
                 for r in w["rides"]]
        out.append(dict(id=w["id"], group="stream", fps=w["fps"], rides=rides, skip=nb))
    for name in SHOTS:
        d = json.loads((REPO / f"data/labels/eval/{name}.segments.json").read_text())
        vids = {}
        for s in d if isinstance(d, list) else d["segments"]:
            vids.setdefault(s["clip_id"], []).append(s)
        for v, segs in vids.items():
            segs.sort(key=lambda s: s["f0"])
            rides, skip, end = [], [], 0.0
            for s in segs:
                t0, t1 = s["f0"] / s["fps"], s["f1"] / s["fps"]
                skip.append((end, t0 - 0.5 / s["fps"]))
                end = t1
                if s["kind"] not in ("wakesurf", "no_rider"):
                    skip.append((t0, t1))
                    continue
                falls = [f["t"] for f in s.get("falls") or []]
                for a, b in s.get("riding") or []:
                    # A ride already under way at the first frame, or still going at the last one, needs no margin.
                    m0 = 0.0 if a <= 0.05 and s.get("starts_riding") else START_OK
                    m1 = END_OK if t0 + b < t1 - 0.1 or any(abs(f - b) < 0.5 for f in falls) else 0.0
                    nv = [(t0 + x, t0 + y) for x, y in s.get("not_visible") or []]
                    rides.append((t0 + a, t0 + b, nv, m0, m1))
            skip.append((end, 1e9))
            group = "clip" if name == "clips" else "pass"
            out.append(dict(id=v, group=group, fps=segs[0]["fps"], rides=rides, skip=skip))
    return out


def iou(a, b):
    x1, y1 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x2, y2 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    A = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    B = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return i / np.maximum(A + B - i, 1e-9)


def rider_size(frames, box, conf, W, H, inset, score=None):
    """The rider's usual height in one ride (fraction of the frame), or None: the median over the frames of the biggest
    box. Boxes cut off by the bottom edge do not count, or with scores those that do not score as riding."""
    h = (box[:, 3] - box[:, 1]) / H
    sure = usable(box, conf, W, H, inset) & (conf >= 0.25)
    sure &= box[:, 3] < H - 3 if score is None else score >= 0.5
    big = [h[(frames == f) & sure].max() for f in np.unique(frames[sure])]
    return float(np.median(big)) if big else None


def usable(box, conf, W, H, inset):
    ok = conf >= 0.1
    if inset:
        cx, cy = (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H
        ok &= ~((cx > inset[0]) & (cy > inset[1]) & (cx < inset[2]) & (cy < inset[3]))
    return ok


def rider_path(frames, box, conf, W, H, inset, score=None, size=None):
    """Index of the rider's box per frame of one ride (dict frame -> row), and the ride's median rider height. score:
    P(riding) per box from a trained rider check. A low score then counts against a box where being cut off by the
    bottom edge does without scores. size: the height to go by if this ride does not show it."""
    m = rider_size(frames, box, conf, W, H, inset, score) or size
    if not m:
        return {}, None
    h = (box[:, 3] - box[:, 1]) / H
    cx, cy = (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H
    ok, cut = usable(box, conf, W, H, inset), box[:, 3] >= H - 3
    uniq = np.unique(frames)
    # Dynamic programming over all boxes of the ride. Unary cost: low confidence, a height far from the rider's, being
    # cut by the bottom edge (or a low score). Pairwise: movement beyond 0.06 rider heights per frame. A frame may be
    # skipped (no rider box there) at a fixed cost, so the path does not have to hop to a buoy or a chain while the
    # rider is out of view.
    SKIP, JUMP, JUMP_MAX, LOOKBACK = 2.0, 10.0, 60.0, 90
    un = -np.log(np.clip(conf, 0.05, 1)) + 1.5 * np.abs(np.log(np.clip(h, 1e-3, None) / m)) ** 1.5
    un = un + (1.0 * cut if score is None else -0.3 * np.log(np.clip(score, 0.02, 1)))
    keep = np.where(ok & (h > 0.3 * m) & (h < 2.2 * m))[0]
    if not len(keep):
        return {}, m
    keep = keep[np.argsort(frames[keep], kind="stable")]
    F, X, Y, U = frames[keep], cx[keep] * W, cy[keep] * H, un[keep]
    first, last = uniq[0], uniq[-1]
    cost = np.full(len(keep), np.inf)
    back = np.full(len(keep), -1)
    lo = 0
    for i in range(len(keep)):
        while F[i] - F[lo] > LOOKBACK:
            lo += 1
        cost[i] = U[i] + SKIP * (F[i] - first)
        j = np.arange(lo, np.searchsorted(F, F[i]))
        if len(j):
            dt = F[i] - F[j]
            d = np.hypot(X[i] - X[j], Y[i] - Y[j]) / (m * H)
            c = cost[j] + SKIP * (dt - 1) + np.minimum(
                JUMP * np.clip(d - 0.06 * dt, 0, None), JUMP_MAX)
            k = int(c.argmin())
            if c[k] + U[i] < cost[i]:
                cost[i], back[i] = c[k] + U[i], j[k]
    path = {}
    i = int(np.argmin(cost + SKIP * (last - F)))
    while i >= 0:
        path[int(F[i])] = int(keep[i])
        i = back[i]
    # A last guard against single hops: drop boxes far from the running median of the path (0.5 s either side).
    fs = np.array(sorted(path))
    rows = np.array([path[f] for f in fs])
    px, py = cx[rows] * W, cy[rows] * H
    for k, f in enumerate(fs):
        near = np.abs(fs - f) <= 8
        far = np.hypot(px[k] - np.median(px[near]), py[k] - np.median(py[near])) / (m * H)
        if far > 0.6:
            del path[int(f)]
    return path, m


def ride_rows(t, ride):
    """The boxes in the part of a ride that is certain to be riding, and which of them fall into a not_visible span."""
    a, b, nv, m0, m1 = ride
    s = np.where((t >= a + m0) & (t <= b - m1))[0]
    hidden = np.zeros(len(s), bool)
    for x, y in nv:
        hidden |= (t[s] >= x) & (t[s] <= y)
    return s, hidden


def label_video(w, z, score=None):
    fr, box, conf = z["frame"], z["box"], z["conf"]
    W, H = z["size"]
    fps = w["fps"]
    t = fr / fps
    lab = np.zeros(len(fr), np.int8)
    ride = np.full(len(fr), -1, np.int16)
    after = np.full(len(fr), np.inf, np.float32)
    paths = []
    rows = [ride_rows(t, r) for r in w["rides"]]
    size = None
    if score is not None:  # in a ride where the check knows nobody, the rider is taken to be as big as in the others
        sizes = [rider_size(fr[v], box[v], conf[v], W, H, INSET.get(w["id"]), score[v]) for v in (s[~hid] for s, hid in rows)]
        sizes = [m for m in sizes if m]
        size = float(np.median(sizes)) if sizes else None
    for k, (a, b, nv, m0, m1) in enumerate(w["rides"]):
        lab[(t > a - BEFORE_START) & (t < b + AFTER_FALL)] = -1
        s, hidden = rows[k]
        v = s[~hidden]
        if not len(v):
            continue
        path, m = rider_path(fr[v], box[v], conf[v], W, H, INSET.get(w["id"]), None if score is None else score[v], size)
        path = {f: int(v[i]) for f, i in path.items()}
        ref = np.array([path.get(int(f), -1) for f in fr[s]])
        has = ref >= 0
        ov, dist = np.zeros(len(s)), np.zeros(len(s))
        A, B = box[s][has], box[ref[has]]
        ov[has] = iou(A, B)
        dist[has] = np.hypot(A[:, 0] + A[:, 2] - B[:, 0] - B[:, 2], A[:, 1] + A[:, 3] - B[:, 1] - B[:, 3]) / 2
        L = np.full(len(s), -1, np.int8)
        L[has & (ov >= 0.5)] = 1
        # The detector can split a rider into an upper and a lower box: only a box well away is somebody else.
        L[has & (ov < 0.05) & (dist > 1.0 * (m or 0.3) * H)] = 0
        L[hidden] = -1
        lab[s] = L
        ride[s] = k
        paths.append((k, a, b, m, path))
        if path:
            f = max(path)
            x, y = box[path[f], [0, 2]].mean(), box[path[f], [1, 3]].mean()
            dt = t - b
            far = np.hypot((box[:, 0] + box[:, 2]) / 2 - x, (box[:, 1] + box[:, 3]) / 2 - y) / (m * H)
            h = (box[:, 3] - box[:, 1]) / (m * H)
            next_start = w["rides"][k + 1][0] if k + 1 < len(w["rides"]) else np.inf
            s = (dt >= AFTER_FALL) & (dt < 3.5) & (t < next_start) & (far < 0.8 + 0.5 * dt) & (h > 0.12) & (h < 1.4)
            s &= box[:, 3] < H - 3  # crew at the bottom edge
            if INSET.get(w["id"]):
                x0, y0, x1, y1 = INSET[w["id"]]
                s &= ~((box[:, 2] > x0 * W) & (box[:, 1] < y1 * H))
            after[s] = dt[s]
    for x, y in w["skip"]:
        if y > x:
            lab[(t >= x - 0.1) & (t <= y + 0.1)] = -1
    for x, y in PRONE.get(w["id"], ()):
        lab[(t >= x) & (t <= y)] = -1
    if w["id"] in WRONG_PERSON:
        lab[:], after[:] = -1, np.inf
    return lab, ride, after, paths


def crop(fh, z, i):
    fh.seek(int(z["offset"][i]))
    return cv2.imdecode(np.frombuffer(fh.read(int(z["length"][i])), np.uint8), cv2.IMREAD_COLOR)


def sheet(fh, z, rows, labels, out, cols=16, px=112):
    cells = []
    for i, s in zip(rows, labels):
        c = cv2.resize(crop(fh, z, i), (px, px)) if i is not None else np.zeros((px, px, 3), np.uint8)
        cv2.putText(c, s, (2, 11), 0, 0.36, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(c, s, (2, 11), 0, 0.36, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(c)
    while len(cells) % cols:
        cells.append(np.zeros((px, px, 3), np.uint8))
    cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--crops", default=str(REPO / "runs/rider/crops"))
    ap.add_argument("--sheets")
    ap.add_argument("--scores", help="folder with P(riding) per box from trained networks (score.py), one VIDEO.npy each")
    a = ap.parse_args()
    d = Path(a.crops)
    total = np.zeros(3, int)
    for w in load_windows():
        if (a.videos and w["id"] not in a.videos) or not (d / f"{w['id']}.npz").exists():
            continue
        z = np.load(d / f"{w['id']}.npz")
        z = {k: z[k] for k in z.files}
        score = np.load(Path(a.scores) / f"{w['id']}.npy") if a.scores else None
        if score is not None and len(score) != len(z["frame"]):
            raise SystemExit(f"{w['id']}: {len(score)} scores for {len(z['frame'])} crops, are they from the same detection cache?")
        lab, ride, after, paths = label_video(w, z, score)
        np.savez(d / f"{w['id']}.labels.npz", label=lab, ride=ride, after=after, group=w["group"])
        n = [int((lab == y).sum()) for y in (1, 0, -1)]
        total += n
        print(f"{w['id']}: rider {n[0]}  other {n[1]}  ignored {n[2]}")
        none = sorted(set(range(len(w["rides"]))) - {p[0] for p in paths if p[4]})
        if none:
            print(f"  no rider found in ride {', '.join(str(k + 1) for k in none)}, so nothing is learned from there")
        if a.sheets:
            sh = Path(a.sheets)
            sh.mkdir(parents=True, exist_ok=True)
            W, H = z["size"]
            with open(d / f"{w['id']}.jpgs", "rb") as fh:
                rows, tx = [], []
                for k, t0, t1, m, path in paths:
                    fs = sorted(path)
                    if not fs:
                        continue
                    pick = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, 12)]
                    b = z["box"][[path[f] for f in fs]]
                    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
                    jump = np.r_[0, np.hypot(*np.diff(c, axis=0).T) / (m * H)]
                    small = m * H / (b[:, 3] - b[:, 1])
                    pick += [fs[i] for i in np.argsort(-jump)[:2]] + [fs[i] for i in np.argsort(-small)[:2]]
                    for f in pick:
                        rows.append(path[f])
                        tx.append(f"r{k + 1} {f / w['fps']:.1f}")
                if rows:
                    sheet(fh, z, rows, tx, sh / f"{w['id']}_rider.jpg")
                rng = np.random.default_rng(0)
                for nm, sel in (("other_ride", (lab == 0) & (ride >= 0)), ("other_idle", (lab == 0) & (ride < 0))):
                    s = np.where(sel & (z["conf"] >= 0.2))[0]
                    s = np.sort(rng.choice(s, min(len(s), 128), replace=False)) if len(s) else s
                    if len(s):
                        sheet(fh, z, list(s), [f"{z['frame'][i] / w['fps']:.1f} {z['conf'][i]:.2f}" for i in s],
                              sh / f"{w['id']}_{nm}.jpg")
    print(f"total: rider {total[0]}  other {total[1]}  ignored {total[2]}")


if __name__ == "__main__":
    main()
