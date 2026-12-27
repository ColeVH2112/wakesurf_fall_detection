"""Stage 1 of pseudo-labeling: run the teacher (and stock yolov8n for reference) on sampled frames of every pool pass.

usage: .venv/bin/python scripts/train/teacher_detect.py [--teacher models/teachers/yolo26x.pt] [--teacher-imgsz 1280]
                                                        [--period 0.3] [--tail-s 2.0] [--device mps] [--follow]
                                                        [--out runs/train/teacher/yolo26x-1280]

For each pool video in data/raw/cwsa_pool/ whose row in data/cwsa/train_pool.csv is downloaded/bounded (status
unusable is skipped): pass bounds come from runs/train/pool_info/<id>/info.json, computed with pool_bounds.bound_one
(the pass_bounds.py logic) when missing. Frames f_start, f_start + step, ... are sampled up to f_end - tail_s * fps
(exclusive), with step = round(period * fps) (9 frames at 29.97 fps). The last tail_s seconds are left out because a
fall, if the pass has one, is there, and swimmer boxes must not become positives.
Each sampled frame gets the teacher's person boxes (conf >= 0.05, at --teacher-imgsz) and stock yolov8n's person
boxes (conf >= 0.05, at 960). Output per video: <out>/<id>.json {fps, step, width, height, f_start, f_end, f_last,
frames: [frame index], teacher: [[[x1,y1,x2,y2,conf], ...] per frame], stock: [...]}. Finished videos are skipped,
so the script resumes. --follow keeps polling for new downloads until the download log reports it is done
(no new video for --idle-min minutes).
Throughput measured on the shared M-series GPU: yolo26x at 1280 about 120-135 ms per frame, yolov8n at 960 about 23 ms
(about 160 ms per sampled frame together). At period 0.233 s the 80-pass pool would need about 53 min, so the default
is 0.3 s (about 15-16 thousand frames, about 40 min). Teacher choice: on 3 frames of the first 6 pool passes where
stock yolov8n had no person box >= 0.25, yolo26x boxed the rider at >= 0.25 on 2 and yolo11x on 1; both boxed 24/24
random frames, and yolo26x was about 10% faster.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import ROOT, POOL_VIDEOS, TRAIN_RUNS, read_pool  # noqa: E402
from pool_bounds import bound_one  # noqa: E402


def pool_info(vid, group, info_dir):
    ip = Path(info_dir) / vid / "info.json"
    if ip.exists():
        return json.load(open(ip))
    I = bound_one(POOL_VIDEOS / f"{vid}.mp4", group == "inperson")
    ip.parent.mkdir(parents=True, exist_ok=True)
    json.dump(I, open(ip, "w"), indent=1)
    return I


def sample_plan(I, period, tail_s):
    fps = I["fps"]
    step = max(1, int(round(period * fps)))
    f_last = I["f_end"] - int(round(tail_s * fps))
    return step, list(range(I["f_start"], max(I["f_start"], f_last), step)), f_last


def iter_frames(path, idxs):
    """Yield (index, BGR frame) for the sorted indices, decoding sequentially (grab skips, retrieve decodes)."""
    cap = cv2.VideoCapture(str(path))
    want, i, k = idxs, 0, 0
    try:
        while k < len(want):
            if not cap.grab():
                break
            if i == want[k]:
                ok, f = cap.retrieve()
                if ok:
                    yield i, f
                k += 1
            i += 1
    finally:
        cap.release()


def boxes(model, frame, imgsz, device):
    r = model.predict(frame, imgsz=imgsz, conf=0.05, classes=[0], device=device, verbose=False)[0]
    return [[round(float(v), 1) for v in b.xyxy[0]] + [round(float(b.conf), 4)] for b in r.boxes]


def run_video(vid, I, teacher, stock, a):
    out = Path(a.out) / f"{vid}.json"
    if out.exists():
        return 0
    step, idxs, f_last = sample_plan(I, a.period, a.tail_s)
    rec = {"id": vid, "fps": I["fps"], "step": step, "width": I["width"], "height": I["height"],
           "f_start": I["f_start"], "f_end": I["f_end"], "f_last": f_last, "teacher_weights": a.teacher,
           "teacher_imgsz": a.teacher_imgsz, "frames": [], "teacher": [], "stock": []}
    for i, f in iter_frames(POOL_VIDEOS / f"{vid}.mp4", idxs):
        rec["frames"].append(i)
        rec["teacher"].append(boxes(teacher, f, a.teacher_imgsz, a.device))
        rec["stock"].append(boxes(stock, f, 960, a.device))
    tmp = out.with_suffix(".part")
    json.dump(rec, open(tmp, "w"))
    tmp.replace(out)
    return len(rec["frames"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(ROOT / "models/teachers/yolo26x.pt"))
    ap.add_argument("--teacher-imgsz", type=int, default=1280)
    ap.add_argument("--stock", default=str(ROOT / "yolov8n.pt"))
    ap.add_argument("--period", type=float, default=0.3)
    ap.add_argument("--tail-s", type=float, default=2.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--info", default=str(TRAIN_RUNS / "pool_info"))
    ap.add_argument("--out", default=str(TRAIN_RUNS / "teacher" / "yolo26x-1280"))
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--idle-min", type=float, default=6.0)
    a = ap.parse_args()
    from ultralytics import YOLO
    teacher, stock = YOLO(a.teacher), YOLO(a.stock)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t_idle, n_tot, t0 = time.time(), 0, time.time()
    while True:
        did = False
        for r in read_pool():
            if r["status"] not in ("downloaded", "bounded"):
                continue
            vid = r["id"]
            if (Path(a.out) / f"{vid}.json").exists() or not (POOL_VIDEOS / f"{vid}.mp4").exists():
                continue
            I = pool_info(vid, r["group"], a.info)
            flags = I["bounds_flag"].split()
            if "multi_shot" in flags or "short_shot" in flags:
                continue
            t1 = time.time()
            n = run_video(vid, I, teacher, stock, a)
            n_tot += n
            did = True
            print(f"{vid}: {n} frames in {time.time() - t1:.0f} s ({1000 * (time.time() - t1) / max(n, 1):.0f} ms/frame); "
                  f"total {n_tot} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
        if did:
            t_idle = time.time()
        if not a.follow or time.time() - t_idle > a.idle_min * 60:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
