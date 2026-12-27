"""Stage 2 of pseudo-labeling: turn the teacher's per-frame boxes into rider labels, using time.

usage: .venv/bin/python scripts/train/pseudo_label.py [--teacher-dir runs/train/teacher/yolo26x-1280]
                                                      [--out runs/train/labels/v2] [--only ID,ID] [--guard v2]
(labels/v1, used by ft1 and ft2, was made with --guard v1; labels/v2, used by ft3, with the default --guard v2.)

Input: teacher_detect.py output (sampled frames of each pool pass, last 2 s left out). Output: <out>/<id>.json with
one record per sampled frame:
  {"f": frame, "use": bool, "why": reason when not used, "rider": [x1,y1,x2,y2] or null, "src": teacher | linked |
   filled, "tconf": teacher conf of the rider box (0 for filled), "masks": [[x1,y1,x2,y2], ...],
   "stock_rider": best stock yolov8n conf on the rider (IoU >= 0.3), "stock_any": best stock person conf anywhere}
and <out>/_summary.json with counts. Only the rider is a positive; the rules, in order:

 1. Static boxes: a teacher box that sits in the same place (IoU >= 0.8) in >= 50% of the pass's frames is an overlay
    or a fixed object (the CWSA logo has a red figure that the teacher boxes at 0.05-0.2). Such boxes are never
    candidates.
 2. Link: the rider path is the best-scoring sequence over the sampled frames (Viterbi). States per frame: each teacher
    box with conf >= 0.10, or MISSING. Score = sum of box confidences (MISSING scores 0.15), plus a link term between
    consecutive boxes, +0.5 for overlapping boxes down to -0.5 for a jump (overlap = max(IoU, 1 - center distance /
    (0.75 x summed heights))), -0.5 more when the height changes by more than 1.6x, and -0.05 to enter or leave
    MISSING. A size prior favors the larger person when two persistent tracks compete (+0.2 x height / frame height).
 3. Low-confidence links: a path box below 0.25 is kept (src=linked) only when a path neighbor (previous or next
    sample) is >= 0.25 and overlaps it (overlap >= 0.5); otherwise the frame is not used.
 4. Isolated boxes: a path box with MISSING on both sides is dropped.
 5. Gaps: a run of MISSING samples lasting <= 0.5 s (counted as samples x period) between two path boxes that agree
    (IoU >= 0.3 and height ratio within 0.7-1.43) is filled by linear interpolation (src=filled). When a teacher box at
    any confidence overlaps the interpolated box with IoU >= 0.5, that box is used instead.
 6. Riding state (--guard v2, the default). A rider in the water (after a fall, or sitting in the water before a
    deep-water start) must never become a positive. In-person passes are 130 s of multi-attempt footage with falls
    and restarts in the middle, so this cannot be left to the end trim. M = the pass median rider height.
      - Each pass starts DOWN. The rider is UP again only after 3 samples in a row (0.9 s) with a box >= 0.8 x M.
        Those 3 samples and the next 1.5 s are not used (why=recovering: in a deep-water start the rider is still
        crouched in the spray), nor is any box below 0.8 x M while DOWN (small_while_down).
      - While UP, a box shorter than 0.6 x the median ACCEPTED height over the previous 1 s (or the last accepted
        height when none is that recent) is rejected (shrunk) and the rider is DOWN. Rejected heights never enter
        the reference, so a swimmer cannot become the reference.
      - Any frame with no usable rider box (rules 2-5) also ends UP.
      - Pre-down trim: the 2 s before each end of an UP stretch are not used (the rider may be going down).
    --guard v1 (labels/v1, ft1, ft2): a box shorter than 0.6 x the median height over the previous 1 s is not used.
    Its window kept the heights it had rejected, so after about 1 s of small swimmer boxes the swimmer passed, and
    it never applied after a gap. That put a rider in the water into the ft1/ft2 training sets.
 7. End trim: frames after the last rider box at least 0.6 x the pass median rider height are not used.
 8. Frames with no rider after 1-7 are not used (the teacher missed the rider or the rider is out of frame; using
    them as empty frames would teach the student to drop the rider). (v2) A filled frame (rule 5) is not used when a
    mask box (rule 9) touches it (fill_conflict): the teacher saw a confident person there that the path did not take.
 9. Masks: other teacher boxes at conf >= 0.30 that overlap the rider box by IoU < 0.3 are probable other people
    (boat passengers, people on shore) or confident false positives. They are painted out of the training image
    (build_dataset.py blurs them), so they are neither positives nor taught as background. Static boxes (rule 1, e.g.
    the CWSA logo) are not masked: they stay in the image as background.
"""
import argparse, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import TRAIN_RUNS  # noqa: E402

C_CAND, C_KEEP, C_MASK = 0.10, 0.25, 0.30
MISSING_SCORE, ENTER_EXIT = 0.15, 0.05
GAP_S = 0.5
SHRINK_FRAC, UP_FRAC, UP_SAMPLES, PRE_DOWN_S, RECOVER_S = 0.6, 0.8, 3, 2.0, 1.5


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def overlap(a, b):
    ha, hb = a[3] - a[1], b[3] - b[1]
    ca, cb = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    d = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
    return max(iou(a, b), 1 - d / max(0.75 * (ha + hb), 1e-6))


def link_score(a, b):
    s = 0.5 * (2 * max(0.0, min(1.0, overlap(a, b))) - 1)
    ha, hb = a[3] - a[1], b[3] - b[1]
    if max(ha, hb) > 1.6 * max(min(ha, hb), 1e-6):
        s -= 0.5
    return s


def static_boxes(teacher, n_frames):
    """Boxes that recur at the same place in >= half of the frames."""
    flat = [b for fr in teacher for b in fr if b[4] >= 0.05]
    out = []
    for b in flat:
        if any(iou(b, s) >= 0.8 for s in out):
            continue
        hits = sum(any(iou(b, x) >= 0.8 for x in fr) for fr in teacher)
        if hits >= 0.5 * n_frames:
            out.append(b[:4])
    return out


def viterbi(cands, H):
    """cands[k] = list of boxes [x1,y1,x2,y2,c]; returns per frame the chosen index or -1 (MISSING)."""
    n = len(cands)
    emit = lambda b: b[4] + 0.2 * (b[3] - b[1]) / H
    prev = [MISSING_SCORE] + [emit(b) - ENTER_EXIT for b in cands[0]]
    back = []
    for k in range(1, n):
        cur, bk = [], []
        # to MISSING
        opts = [prev[0]] + [prev[j + 1] - ENTER_EXIT for j in range(len(cands[k - 1]))]
        j = max(range(len(opts)), key=lambda x: opts[x])
        cur.append(opts[j] + MISSING_SCORE); bk.append(j - 1)
        for b in cands[k]:
            opts = [prev[0] - ENTER_EXIT] + [prev[j + 1] + link_score(a, b) for j, a in enumerate(cands[k - 1])]
            j = max(range(len(opts)), key=lambda x: opts[x])
            cur.append(opts[j] + emit(b)); bk.append(j - 1)
        prev = cur
        back.append(bk)
    j = max(range(len(prev)), key=lambda x: prev[x]) - 1
    path = [j]
    for k in range(n - 1, 0, -1):
        j = back[k - 1][j + 1]
        path.append(j)
    return path[::-1]


def _riding_state(heights, why, dt):
    """Rule 6 (v2): a riding state machine over the candidate rider heights; marks rejected frames in why[]."""
    n = len(heights)
    cand = [h for h in heights if h is not None]
    if not cand:
        return
    M = statistics.median(cand)
    up, run = False, []          # run: candidate frames >= UP_FRAC x M seen in a row while down
    acc = []                     # (k, h) of frames that passed the guard (the reference; never a rejected height)
    downs = []                   # frame index where each riding stretch ended
    hold = -1                    # frames up to this index are still 'recovering' (rider may still be crouched)
    for k in range(n):
        h = heights[k]
        if h is None:            # not usable (no rider, low conf, isolated): riding ends here
            if up:
                downs.append(k)
            up, run = False, []
            continue
        if up:
            recent = [hh for kk, hh in acc if (k - kk) * dt <= 1.0 + 1e-6]
            ref = statistics.median(recent) if recent else acc[-1][1]
            if h < SHRINK_FRAC * ref:
                why[k] = "shrunk"
                downs.append(k)
                up, run = False, []
            else:
                acc.append((k, h))
                if k <= hold:
                    why[k] = "recovering"
            continue
        if h >= UP_FRAC * M:
            run.append(k)
        else:
            run = []
        why[k] = "recovering" if h >= UP_FRAC * M else "small_while_down"
        if len(run) >= UP_SAMPLES:
            up = True
            acc.append((k, h))
            hold = k + int(round(RECOVER_S / dt))
            run = []
    # pre-down trim: the 2 s before the end of a riding stretch may show the rider going down (a fall)
    for d in downs:
        for k in range(max(0, d - int(round(PRE_DOWN_S / dt))), d):
            if why[k] is None:
                why[k] = "pre_down"


def label_video(rec, guard="v2"):
    fps, H = rec["fps"], rec["height"]
    frames, teacher, stock = rec["frames"], rec["teacher"], rec["stock"]
    n = len(frames)
    dt = rec["step"] / fps
    statics = static_boxes(teacher, n)
    cands = [[b for b in fr if b[4] >= C_CAND and not any(iou(b, s) >= 0.8 for s in statics)][:10] for fr in teacher]
    path = viterbi(cands, H) if n else []
    rider = [cands[k][j] if j >= 0 else None for k, j in enumerate(path)]
    src = ["teacher" if r is not None else None for r in rider]
    why = [None] * n
    # 3. low-confidence links
    for k in range(n):
        r = rider[k]
        if r is None or r[4] >= C_KEEP:
            continue
        nb = [rider[x] for x in (k - 1, k + 1) if 0 <= x < n and rider[x] is not None]
        if any(x[4] >= C_KEEP and overlap(x, r) >= 0.5 for x in nb):
            src[k] = "linked"
        else:
            why[k] = "low_conf_unlinked"
    # 4. isolated boxes
    for k in range(n):
        if rider[k] is not None and (k == 0 or rider[k - 1] is None) and (k == n - 1 or rider[k + 1] is None):
            rider[k], src[k], why[k] = None, None, "isolated"
    # 5. gaps
    max_gap = int(GAP_S / dt + 1e-6)
    k = 0
    while k < n:
        if rider[k] is not None or why[k] == "low_conf_unlinked":
            k += 1
            continue
        j = k
        while j < n and rider[j] is None:
            j += 1
        a, b = (rider[k - 1] if k > 0 else None), (rider[j] if j < n else None)
        ok = a is not None and b is not None and j - k <= max_gap and iou(a, b) >= 0.3 and \
            0.7 <= (b[3] - b[1]) / max(a[3] - a[1], 1e-6) <= 1 / 0.7
        if ok:
            for m in range(k, j):
                w = (m - k + 1) / (j - k + 1)
                box = [a[i] * (1 - w) + b[i] * w for i in range(4)] + [0.0]
                snap = max((t for t in teacher[m] if iou(t, box) >= 0.5), key=lambda t: t[4], default=None)
                rider[m], src[m], why[m] = (snap if snap else box), "filled", None
        k = j
    heights = [(r[3] - r[1]) if r is not None and why[k] is None else None for k, r in enumerate(rider)]
    if guard == "v1":
        # 6 (v1, kept for reproducing ft1/ft2). Known hole: the 1 s window keeps the heights it rejected, so after
        # about 1 s of small swimmer boxes the swimmer passes the guard.
        for k in range(n):
            if heights[k] is None:
                continue
            prev = [heights[x] for x in range(n) if x < k and (k - x) * dt <= 1.0 + 1e-6 and heights[x] is not None]
            if prev and heights[k] < 0.6 * statistics.median(prev):
                why[k] = "shrunk"
    else:
        _riding_state(heights, why, dt)
        heights = [h if why[k] is None else None for k, h in enumerate(heights)]
    # 7. end trim
    hs = [h for h in heights if h is not None]
    if hs:
        med = statistics.median(hs)
        last = max((k for k in range(n) if heights[k] is not None and heights[k] >= 0.6 * med), default=-1)
        for k in range(last + 1, n):
            if why[k] is None:
                why[k] = "end_trim"
    out = []
    for k in range(n):
        r = rider[k]
        use = r is not None and why[k] is None
        if r is None and why[k] is None:
            why[k] = "no_rider"
        masks = []
        if use:
            masks = [t[:4] for t in teacher[k] if t[4] >= C_MASK and iou(t, r) < 0.3 and t is not r
                     and not any(iou(t, s) >= 0.8 for s in statics)]
            if guard != "v1" and src[k] == "filled" and any(iou(m, r) > 0 for m in masks):
                # a confident teacher box touches the interpolated box but was not picked: the fill may sit on the
                # board while the rider (in the air) would be painted out. Seen on 5Hx5s84B1cU f1532.
                use, why[k], masks = False, "fill_conflict", []
        st = [s for s in stock[k]]
        out.append({"f": frames[k], "use": use, "why": why[k], "rider": [round(v, 1) for v in r[:4]] if r else None,
                    "src": src[k] if use else None, "tconf": round(r[4], 4) if r is not None else None,
                    "masks": masks,
                    "stock_rider": round(max((s[4] for s in st if r is not None and iou(s, r) >= 0.3), default=0.0), 4),
                    "stock_any": round(max((s[4] for s in st), default=0.0), 4)})
    return {"id": rec["id"], "fps": fps, "step": rec["step"], "width": rec["width"], "height": H,
            "statics": statics, "frames": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", default=str(TRAIN_RUNS / "teacher" / "yolo26x-1280"))
    ap.add_argument("--out", default=str(TRAIN_RUNS / "labels" / "v2"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--guard", choices=("v1", "v2"), default="v2",
                    help="rule 6 version: v2 (default) is the riding state machine; v1 reproduces labels/v1 (ft1, ft2)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    tot = {}
    for p in sorted(Path(a.teacher_dir).glob("*.json")):
        if only and p.stem not in only:
            continue
        L = label_video(json.load(open(p)), guard=a.guard)
        L["guard"] = a.guard
        json.dump(L, open(out / p.name, "w"))
        c = {}
        for fr in L["frames"]:
            key = "use_" + fr["src"] if fr["use"] else "skip_" + fr["why"]
            c[key] = c.get(key, 0) + 1
            if fr["use"] and fr["stock_rider"] < 0.25:
                c["use_stock_below_025"] = c.get("use_stock_below_025", 0) + 1
            if fr["use"] and fr["masks"]:
                c["use_with_mask"] = c.get("use_with_mask", 0) + 1
        for k2, v in c.items():
            tot[k2] = tot.get(k2, 0) + v
        print(p.stem, len(L["frames"]), json.dumps(dict(sorted(c.items()))), "statics", len(L["statics"]), flush=True)
    tot["videos"] = len(list(out.glob("*.json"))) - (1 if (out / "_summary.json").exists() else 0)
    json.dump(dict(sorted(tot.items())), open(out / "_summary.json", "w"), indent=1)
    print("TOTAL", json.dumps(dict(sorted(tot.items()))))


if __name__ == "__main__":
    main()
