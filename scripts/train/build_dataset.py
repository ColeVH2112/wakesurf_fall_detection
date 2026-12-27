"""Stage 3: write the YOLO dataset from the pseudo-labels.

usage: .venv/bin/python scripts/train/build_dataset.py [--labels runs/train/labels/v1] [--out runs/train/datasets/ft1]
                                                       [--hard-mult 3] [--every 1] [--max-side 1280] [--only ID,ID]
                                                       [--split-col split] [--every-on sample]
ft1 was built with --labels runs/train/labels/v1 --every 2 --every-on used --split-col split_v1.

Every USED frame of pseudo_label.py becomes one image (frames are 0.3 s apart; --every k keeps the used frames among
every k-th sampled frame of each pass (--every-on used: every k-th used frame), plus every hard frame). Split by the pool's --split-col column (data/cwsa/train_pool.csv; split = whole families held out for val, split_v1 =
the rider-only split of ft1 and ft2).
Images: the decoded frame, mask boxes (other people, confident non-rider boxes) blurred out with a 10% margin, resized
so the long side is --max-side (training runs at 960, so 1280 keeps headroom for scale augmentation), JPEG quality 92.
Labels: one class, 0 = person (the name the pipeline already uses), the rider box in YOLO format.
Oversampling: train frames where stock yolov8n at 960 scores the rider below 0.25 (stock_rider < 0.25) get
--hard-mult - 1 extra hard-linked copies (no extra disk); val is never oversampled.
Writes <out>/data.yaml and <out>/manifest.json (counts per split, hard frames, per-video counts).
"""
import argparse, json, os, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import POOL_VIDEOS, TRAIN_RUNS, read_pool  # noqa: E402
from teacher_detect import iter_frames  # noqa: E402


def blur_masks(img, masks):
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in masks:
        mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        a, b = max(0, int(x1 - mx)), max(0, int(y1 - my))
        c, d = min(w, int(x2 + mx) + 1), min(h, int(y2 + my) + 1)
        if c - a < 2 or d - b < 2:
            continue
        k = max(3, (min(c - a, d - b) // 2) | 1)
        img[b:d, a:c] = cv2.GaussianBlur(img[b:d, a:c], (k, k), 0)
    return img


def yolo_line(box, w, h):
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(TRAIN_RUNS / "labels" / "v1"))
    ap.add_argument("--out", default=str(TRAIN_RUNS / "datasets" / "ft1"))
    ap.add_argument("--hard-mult", type=int, default=3)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force-split", default=None, help="put every video in this split (throughput tests only)")
    ap.add_argument("--every-on", choices=("sample", "used"), default="sample",
                    help="--every counts all sampled frames (default, ft3) or only used frames (ft1/ft2)")
    ap.add_argument("--split-col", default="split",
                    help="pool column with the split: split (by family, ft3) or split_v1 (by rider, ft1/ft2)")
    a = ap.parse_args()
    out = Path(a.out)
    split = {r["id"]: r[a.split_col] for r in read_pool() if r.get(a.split_col)}
    only = set(a.only.split(",")) if a.only else None
    man = {"videos": {}, "train": 0, "val": 0, "train_hard": 0, "train_with_copies": 0, "val_hard": 0, "skipped": []}
    for p in sorted(Path(a.labels).glob("*.json")):
        if p.name.startswith("_") or (only and p.stem not in only):
            continue
        sp = a.force_split or split.get(p.stem)
        if sp not in ("train", "val"):
            man["skipped"].append(p.stem)
            continue
        L = json.load(open(p))
        if a.every_on == "used":   # ft1/ft2: k counts used frames, so a skipped frame shifts the rest of the pass
            use = [fr for k, fr in enumerate(fr for fr in L["frames"] if fr["use"])
                   if k % a.every == 0 or fr["stock_rider"] < 0.25]   # hard frames are always kept
        else:                      # k counts all sampled frames: the same frames are picked whatever the label rules
            use = [fr for k, fr in enumerate(L["frames"]) if fr["use"] and (k % a.every == 0 or fr["stock_rider"] < 0.25)]
        by_f = {fr["f"]: fr for fr in use}
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        n_v, n_h = 0, 0
        for f, img in iter_frames(POOL_VIDEOS / f"{p.stem}.mp4", sorted(by_f)):
            fr = by_f[f]
            img = blur_masks(img, fr["masks"])
            h, w = img.shape[:2]
            s = min(1.0, a.max_side / max(h, w))
            if s < 1.0:
                img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            stem = f"{p.stem}_{f:06d}"
            ip, lp = out / "images" / sp / f"{stem}.jpg", out / "labels" / sp / f"{stem}.txt"
            cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            lp.write_text(yolo_line(fr["rider"], w, h))
            n_v += 1
            hard = fr["stock_rider"] < 0.25
            if hard:
                n_h += 1
                man[f"{sp}_hard"] += 1
            if hard and sp == "train":
                for k in range(1, a.hard_mult):
                    for src, dst in ((ip, ip.with_name(f"{stem}_dup{k}.jpg")), (lp, lp.with_name(f"{stem}_dup{k}.txt"))):
                        if dst.exists():
                            dst.unlink()
                        os.link(src, dst)
                    man["train_with_copies"] += 1
        man[sp] += n_v
        man["videos"][p.stem] = {"split": sp, "images": n_v, "hard": n_h}
        print(p.stem, sp, n_v, "images,", n_h, "hard", flush=True)
    man["train_with_copies"] += man["train"]
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print({k: v for k, v in man.items() if k != "videos"})


if __name__ == "__main__":
    main()
