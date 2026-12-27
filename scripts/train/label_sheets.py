"""Contact sheets for checking pseudo-labels by eye.

usage: .venv/bin/python scripts/train/label_sheets.py [--labels runs/train/labels/v1] [--out runs/train/sheets/v1]
                                                      [--n-random 40] [--n-hard 40] [--n-masked 0] [--n-small 0]
                                                      [--n-after 0] [--first-after 0] [--frames 'ID:f,f;ID:f']
                                                      [--seed 0]

Draws, per tile: the rider label (green = teacher box, cyan = low-confidence box kept by linking, yellow = filled by
interpolation), mask boxes (red, painted out of the training image) and frames that are NOT used (title says why,
with the teacher's path box in gray if any). Sets:
  random   --n-random frames drawn from all USED frames
  hard     --n-hard frames where stock yolov8n at 960 has no person box at conf >= 0.25 (used or not; title says)
  masked   --n-masked used frames that have at least one mask box
  small    --n-small used frames whose rider box is shorter than 0.75 x the pass median (where swimmers would hide)
  after    --n-after used frames within 3 s after a run of not-used frames (restarts after a fall)
  restart  (--first-after K) the first K used frames after every run of >= 3 not-used samples (pass start,
           restart after a fall), where a rider still in the water would show up
  picked   --frames: explicit frames, e.g. to re-check frames a reviewer flagged
Writes <out>/<set>_<k>.jpg (8 tiles of 480x270 per sheet, 2 columns) and <out>/<set>.json (tile list) so counts of
wrong labels can be tied back to frames.
"""
import argparse, json, random, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import POOL_VIDEOS, TRAIN_RUNS  # noqa: E402
from teacher_detect import iter_frames  # noqa: E402

COL = {"teacher": (0, 220, 0), "linked": (255, 255, 0), "filled": (0, 220, 255)}
TW, TH = 480, 270


def tile(img, fr, title):
    im = img.copy()
    sx = TW / im.shape[1]
    for m in fr["masks"]:
        cv2.rectangle(im, (int(m[0]), int(m[1])), (int(m[2]), int(m[3])), (0, 0, 255), 4)
    r = fr["rider"]
    if r is not None:
        col = COL.get(fr["src"], (160, 160, 160)) if fr["use"] else (160, 160, 160)
        cv2.rectangle(im, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), col, 5)
    im = cv2.resize(im, (TW, TH))
    cv2.rectangle(im, (0, 0), (TW, 22), (0, 0, 0), -1)
    cv2.putText(im, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(TRAIN_RUNS / "labels" / "v1"))
    ap.add_argument("--out", default=str(TRAIN_RUNS / "sheets" / "v1"))
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--n-hard", type=int, default=40)
    ap.add_argument("--n-masked", type=int, default=0)
    ap.add_argument("--n-small", type=int, default=0,
                    help="used frames whose rider box is < 0.75 x the pass median used height (swimmer check)")
    ap.add_argument("--n-after", type=int, default=0,
                    help="used frames within 3 s after a run of not-used frames (restart / swimmer check)")
    ap.add_argument("--first-after", type=int, default=0,
                    help="the first K used frames after every run of >= 3 not-used samples, all passes (set: restart)")
    ap.add_argument("--frames", default=None, help="explicit frames, 'ID:f,f;ID:f' (set name: picked)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    allf, small, after, restart = [], [], [], []
    for p in sorted(Path(a.labels).glob("*.json")):
        if p.name.startswith("_"):
            continue
        L = json.load(open(p))
        hs = [fr["rider"][3] - fr["rider"][1] for fr in L["frames"] if fr["use"]]
        med = sorted(hs)[len(hs) // 2] if hs else 0
        last_gap_t, gap_len, since = None, 0, None
        for fr in L["frames"]:
            allf.append((L["id"], fr))
            t = fr["f"] / L["fps"]
            if not fr["use"]:
                last_gap_t = t
                gap_len += fr["why"] != "recovering"   # a pass start that is only 'recovering' is not a restart
                if gap_len >= 3:
                    since = 0
                continue
            gap_len = 0
            if since is not None:
                since += 1
                if since <= a.first_after:
                    restart.append((L["id"], fr))
            if fr["rider"][3] - fr["rider"][1] < 0.75 * med:
                small.append((L["id"], fr))
            if last_gap_t is not None and t - last_gap_t <= 3.0:
                after.append((L["id"], fr))
    rng = random.Random(a.seed)
    used = [x for x in allf if x[1]["use"]]
    sets = {"random": rng.sample(used, min(a.n_random, len(used))),
            "hard": rng.sample([x for x in allf if x[1]["stock_any"] < 0.25],
                               min(a.n_hard, sum(x[1]["stock_any"] < 0.25 for x in allf))),
            "masked": rng.sample([x for x in used if x[1]["masks"]], min(a.n_masked, sum(bool(x[1]["masks"]) for x in used))),
            "small": rng.sample(small, min(a.n_small, len(small))),
            "after": rng.sample(after, min(a.n_after, len(after)))}
    print(f"pool of small frames: {len(small)}, after-gap frames: {len(after)}")
    sets["restart"] = restart
    if a.frames:
        want = {}
        for part in a.frames.split(";"):
            vid, fs = part.split(":")
            want[vid] = {int(f) for f in fs.split(",")}
        sets["picked"] = [x for x in allf if x[1]["f"] in want.get(x[0], ())]
    for name, items in sets.items():
        if not items:
            continue
        need = {}
        for vid, fr in items:
            need.setdefault(vid, []).append(fr["f"])
        imgs = {}
        for vid, fs in need.items():
            for i, f in iter_frames(POOL_VIDEOS / f"{vid}.mp4", sorted(set(fs))):
                imgs[(vid, i)] = f
        tiles, meta = [], []
        for n, (vid, fr) in enumerate(items):
            state = (fr["src"] if fr["use"] else f"SKIP {fr['why']}")
            title = f"#{n} {vid} f{fr['f']} {state} t{fr['tconf']} stock{fr['stock_any']:.2f}"
            tiles.append(tile(imgs[(vid, fr["f"])], fr, title))
            meta.append({"n": n, "id": vid, "f": fr["f"], "use": fr["use"], "why": fr["why"], "src": fr["src"],
                         "masks": len(fr["masks"])})
        for s in range(0, len(tiles), 8):
            chunk = tiles[s:s + 8]
            while len(chunk) % 2:
                chunk.append(np.zeros_like(chunk[0]))
            rows = [np.hstack(chunk[i:i + 2]) for i in range(0, len(chunk), 2)]
            cv2.imwrite(str(out / f"{name}_{s // 8}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        json.dump(meta, open(out / f"{name}.json", "w"), indent=0)
        print(name, len(items), "tiles ->", out)


if __name__ == "__main__":
    main()
