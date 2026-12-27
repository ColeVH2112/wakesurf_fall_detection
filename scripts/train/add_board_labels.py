"""Variation ft2: copy a built dataset and add teacher SURFBOARD boxes as COCO class 37 next to the rider labels.

usage: .venv/bin/python scripts/train/add_board_labels.py [--src runs/train/datasets/ft1] [--dst runs/train/datasets/ft2]
                                                          [--teacher models/teachers/yolo26x.pt] [--imgsz 1280]
                                                          [--conf 0.3] [--device mps] [--reuse runs/train/datasets/ft2]

Why: ft1 (person labels only, COCO head kept) boxed the airborne board and rope after falls as a person on one clip
source (Y2U67q9yqdg), which keeps the rider box alive and hides the fall from the dwell rule. With person labels only,
anchors centered on the board inside a rider box are assigned to the person box and learn person = 1. Labeling the
board as its own class makes the assigner give those anchors surfboard = 1, person = 0.
Images are hard-linked from --src (no copy); label files are rewritten with the rider line(s) from --src plus one
"37 cx cy w h" line per teacher surfboard box at conf >= --conf (class-agnostic NMS off; boxes are kept as the teacher
gives them). Oversampled copies (_dupK) get the same labels as their original. Writes <dst>/data.yaml (COCO names
are applied by train.py) and <dst>/boards.json (count of board boxes per split).
"""
import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "runs/train/datasets/ft1"))
    ap.add_argument("--dst", default=str(ROOT / "runs/train/datasets/ft2"))
    ap.add_argument("--teacher", default=str(ROOT / "models/teachers/yolo26x.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--reuse", default=None,
                    help="an earlier board-labeled dataset: an image with the same name (same frame, same masks, so "
                         "the same pixels) takes its board lines from there instead of running the teacher again")
    a = ap.parse_args()
    reuse = {}
    if a.reuse:
        for lp in Path(a.reuse).glob("labels/*/*.txt"):
            if "_dup" not in lp.stem:
                reuse[lp.stem] = lp
    from ultralytics import YOLO
    m = YOLO(a.teacher)
    src, dst = Path(a.src), Path(a.dst)
    stats = {}
    for sp in ("train", "val"):
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)
        imgs = sorted((src / "images" / sp).glob("*.jpg"))
        originals = [p for p in imgs if "_dup" not in p.stem]
        n_img, n_board, n_reused = 0, 0, 0
        board_lines = {}
        for p in originals:
            out_lp = dst / "labels" / sp / f"{p.stem}.txt"
            if out_lp.exists():   # resume
                board_lines[p.stem] = [l for l in out_lp.read_text().splitlines() if l.startswith("37 ")]
                n_img += 1; n_board += len(board_lines[p.stem])
                continue
            rider = (src / "labels" / sp / f"{p.stem}.txt").read_text().rstrip("\n")
            old = reuse.get(p.stem)
            if old is not None and old.read_text().splitlines()[0] == rider.splitlines()[0]:
                lines = [l for l in old.read_text().splitlines() if l.startswith("37 ")]
                n_reused += 1
            else:
                r = m.predict(str(p), imgsz=a.imgsz, conf=a.conf, classes=[37], device=a.device, verbose=False)[0]
                lines = []
                for b in r.boxes:
                    cx, cy, w, h = (float(v) for v in b.xywhn[0])
                    lines.append(f"37 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            out_lp.write_text(rider + "\n" + "".join(l + "\n" for l in lines))
            board_lines[p.stem] = lines
            n_img += 1; n_board += len(lines)
            if n_img % 500 == 0:
                print(sp, n_img, "images,", n_board, "boards", flush=True)
        for p in imgs:
            di = dst / "images" / sp / p.name
            if not di.exists():
                os.link(p, di)
            if "_dup" in p.stem:
                orig = p.stem.split("_dup")[0]
                (dst / "labels" / sp / f"{p.stem}.txt").write_text(
                    (dst / "labels" / sp / f"{orig}.txt").read_text())
        stats[sp] = {"images": n_img, "board_boxes": n_board, "reused": n_reused,
                     "images_with_board": sum(bool(v) for v in board_lines.values())}
        print(sp, stats[sp], flush=True)
    (dst / "data.yaml").write_text(f"path: {dst.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    json.dump(stats, open(dst / "boards.json", "w"), indent=1)


if __name__ == "__main__":
    main()
