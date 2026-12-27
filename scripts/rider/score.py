"""Score every cached person box of a video with a trained rider check, reading the video itself.

usage: .venv/bin/python scripts/rider/score.py WEIGHTS --name NAME [VIDEO ...] [--dataset DATASET ...]
                                               [--tag yolo11s-960] [--max-frames N]

Writes P(riding) per cached person box to runs/cache/<tag>/rider/<name>/<video>.npy, where the evaluation harness reads
it (evalkit --tag <tag>+<name>). The crops are cut from the decoded frames exactly as in the live pipeline. A video of a
sealed test set is scored only when its set is named with --dataset.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from wakesurf_fall_detection.evalkit.datasets import HOLDOUT_DATASETS, load_segments  # noqa: E402
from wakesurf_fall_detection.rider import RiderCheck, crop_square, view  # noqa: E402

cv2.setNumThreads(1)


def score_video(check, path, frames, bs=512, max_frames=None):
    """P(riding) of every person box of `frames`, in order."""
    cap = cv2.VideoCapture(str(path))
    out, batch, waiting = [], [], []

    def cut(img, boxes):
        return [view(crop_square(img, b[:4]), check.size, check.context) for b in boxes]

    with ThreadPoolExecutor(4) as pool:
        def flush(all_of_it=False):
            while waiting and (all_of_it or len(waiting) > 64):
                batch.extend(waiting.pop(0).result())
                while len(batch) >= bs:
                    out.extend(check.probabilities(np.stack(batch[:bs])))
                    del batch[:bs]

        for boxes in frames[:max_frames]:
            boxes = [b for b in boxes if b[5] == "person"]
            if not boxes:
                if not cap.grab():
                    raise SystemExit(f"{path} ends before its detection cache")
                continue
            ok, img = cap.read()
            if not ok:
                raise SystemExit(f"{path} ends before its detection cache")
            waiting.append(pool.submit(cut, img, boxes))
            flush()
        flush(True)
    if batch:
        out.extend(check.probabilities(np.stack(batch)))
    cap.release()
    return np.array(out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--dataset", nargs="*", default=[])
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", default="yolo11s-960")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    def videos(names=None):
        return {s["clip_id"]: REPO / s["path"] for s in load_segments(names)[0]}

    paths = videos(a.dataset) if a.dataset else {}
    known = videos() if a.videos else {}  # the tuning sets
    windows = json.loads((REPO / "data/labels/eval/streams.labels.json").read_text())["windows"]
    sealed = {w["id"] for w in windows if "streams" + w["role"] in HOLDOUT_DATASETS}
    for v in a.videos:
        if v in sealed:
            raise SystemExit(f"{v} belongs to a sealed test set: name the set with --dataset")
        paths[v] = known.get(v) or REPO / f"data/raw/cwsa_streams/{v}.mp4"
    check = RiderCheck(a.weights)
    out = REPO / f"runs/cache/{a.tag}/rider/{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    for v, path in paths.items():
        t0 = time.time()
        frames = json.loads((REPO / f"runs/cache/{a.tag}/{v}.json").read_text())["frames"]
        p = score_video(check, path, frames, max_frames=a.max_frames)
        np.save(out / f"{v}.npy", p)
        print(f"{v}: {len(p)} boxes, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
