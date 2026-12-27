"""Cut a square crop around every cached person box, for training and scoring the rider check.

usage: .venv/bin/python scripts/rider/extract_crops.py VIDEO [VIDEO ...] [--tag yolo11s-960] [--min-conf 0.05]
                                                       [--out runs/rider/crops] [--max-frames N]

VIDEO is a video id with a detection cache in runs/cache/<tag>/ (e.g. burVD1p97p4_3600). For each video this writes
<out>/<id>.jpgs (all crops as JPEGs, one after another) and <out>/<id>.npz (frame, box, conf, offset, length, frame
size). Frames are decoded once, in order. An existing pair is kept.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from wakesurf_fall_detection.rider import crop_square  # noqa: E402

cv2.setNumThreads(2)


def video_paths():
    paths = {}
    for f in sorted((REPO / "data/labels/eval").glob("*.segments.json")):
        d = json.loads(f.read_text())
        for s in d if isinstance(d, list) else d["segments"]:
            paths[s["clip_id"]] = REPO / s["path"]
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--tag", default="yolo11s-960")
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--out", default=str(REPO / "runs/rider/crops"))
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = video_paths()
    for v in a.videos:
        idx = out / f"{v}.npz"
        if idx.exists():
            print(v, "kept")
            continue
        t0 = time.time()
        frames = json.loads((REPO / f"runs/cache/{a.tag}/{v}.json").read_text())["frames"]
        path = paths.get(v) or REPO / f"data/raw/cwsa_streams/{v}.mp4"
        cap = cv2.VideoCapture(str(path))
        n = min(len(frames), a.max_frames or len(frames))
        rows, off = [], 0
        tmp = out / f"{v}.jpgs.part"
        with open(tmp, "wb") as fh:
            for i in range(n):
                boxes = [b for b in frames[i] if b[5] == "person" and b[4] >= a.min_conf]
                if not boxes:
                    if not cap.grab():
                        break
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                for b in boxes:
                    ok, enc = cv2.imencode(".jpg", crop_square(img, b[:4]), [cv2.IMWRITE_JPEG_QUALITY, 88])
                    buf = enc.tobytes()
                    fh.write(buf)
                    rows.append((i, *b[:5], off, len(buf)))
                    off += len(buf)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        r = np.array(rows, dtype=np.float64).reshape(-1, 8)
        tmp.rename(out / f"{v}.jpgs")
        np.savez(idx, frame=r[:, 0].astype(np.int32), box=r[:, 1:5].astype(np.float32), conf=r[:, 5].astype(np.float32),
                 offset=r[:, 6].astype(np.int64), length=r[:, 7].astype(np.int32), size=np.array(size), frames=len(frames))
        print(f"{v}: {len(r)} crops, {off / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
