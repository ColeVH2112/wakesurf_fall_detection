"""Stage 4: fine-tune stock yolov8n on the pseudo-labeled pool.

usage: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/train/train.py --data runs/train/datasets/ft3/data.yaml
           --name ft3 [--epochs 10] [--batch 16] [--imgsz 960] [--device mps] [--workers 4] [--fraction 1.0]
           [--hsv-v 0.6] [--photometric 0.5] [--lr0 0.001] [--freeze 0] [--time HOURS]

Starts from yolov8n.pt (repo root) and keeps its 80 COCO class names, so class 0 stays "person": the pipeline and the
detector wrapper need no class map, and the person classifier starts from its COCO weights (a 1-class head would be
re-initialized). The labels only contain class 0, so the other 79 classes (surfboard included) are pushed toward zero;
the dwell design does not read them.
Augmentation: Ultralytics defaults (mosaic, scale 0.5, translate, fliplr) with brightness (hsv_v) raised from 0.4 to
--hsv-v, plus a photometric step added to Ultralytics' RandomHSV (module-level patch, so dataloader workers spawned
on macOS get it too): with probability --photometric each of contrast x[0.5, 1.5] about the mean, gamma [0.5, 2.0]
and a glare/haze blend toward white (0-40%), aimed at the backlit-rider failure.
--time caps wall-clock: Ultralytics measures the first epoch and refits the number of epochs (and the cosine schedule)
to the budget, so the epoch count then depends on how busy the GPU is (ft1 got 9 and ft2 got 10 with --epochs 15
--time 1.4). To repeat a run, pass --epochs <epochs_trained from its train_meta.json> and no --time: ft1 --epochs 9,
ft2 --epochs 10, ft3 --epochs 10 (ft3 was trained that way). Training is not bit-exact (deterministic=False on MPS). Runs land in runs/train/ultra/<name>/; best.pt (by Ultralytics fitness on the held-out-rider val split) is copied to
models/<name>/best.pt with a train_meta.json next to it.
"""
import argparse, json, os, random, shutil, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = Path(__file__).resolve().parents[2]
P_PHOTO = float(os.environ.get("FT_PHOTOMETRIC", "0.5"))


def _photometric(img):
    out = img.astype(np.float32)
    if random.random() < P_PHOTO:
        c = random.uniform(0.5, 1.5)
        m = out.mean()
        out = (out - m) * c + m
    if random.random() < P_PHOTO:
        g = random.uniform(0.5, 2.0)
        out = 255.0 * (np.clip(out, 0, 255) / 255.0) ** g
    if random.random() < P_PHOTO * 0.6:
        a = random.uniform(0.0, 0.4)
        out = out * (1 - a) + 255.0 * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _patch():
    from ultralytics.data import augment
    if getattr(augment.RandomHSV, "_ft_patched", False):
        return
    orig = augment.RandomHSV.__call__

    def call(self, labels):
        labels = orig(self, labels)
        labels["img"] = _photometric(labels["img"])
        return labels

    augment.RandomHSV.__call__ = call
    augment.RandomHSV._ft_patched = True


_patch()  # module level: spawned dataloader workers re-import this module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default=str(ROOT / "yolov8n.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--hsv-v", type=float, default=0.6)
    ap.add_argument("--photometric", type=float, default=0.5)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--close-mosaic", type=int, default=2)
    ap.add_argument("--val", type=int, default=1)
    ap.add_argument("--time", type=float, default=None, help="wall-clock hours; Ultralytics refits epochs to it")
    a = ap.parse_args()
    os.environ["FT_PHOTOMETRIC"] = str(a.photometric)  # inherited by spawned workers
    global P_PHOTO
    P_PHOTO = a.photometric
    from ultralytics import YOLO
    import yaml
    model = YOLO(a.weights)
    data = yaml.safe_load(open(a.data))
    names = {int(k): v for k, v in model.names.items()}
    if data.get("names") != names:  # keep the COCO head: class 0 = person
        data["names"] = names
        data_path = Path(a.data).with_name("data_coco_names.yaml")
        yaml.safe_dump(data, open(data_path, "w"), sort_keys=False)
    else:
        data_path = Path(a.data)
    t0 = time.time()
    model.train(data=str(data_path), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, project=str(ROOT / "runs/train/ultra"), name=a.name, exist_ok=True,
                optimizer="AdamW", lr0=a.lr0, cos_lr=True, warmup_epochs=1, hsv_v=a.hsv_v, close_mosaic=a.close_mosaic,
                fraction=a.fraction, freeze=a.freeze or None, plots=False, deterministic=False, seed=0, val=bool(a.val),
                amp=True, cache=False, verbose=True, **({"time": a.time} if a.time else {}))
    wall = time.time() - t0
    run = ROOT / "runs/train/ultra" / a.name
    best = run / "weights" / "best.pt"
    if not best.exists():
        best = run / "weights" / "last.pt"
    dst = ROOT / "models" / a.name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst / "best.pt")
    res = run / "results.csv"
    epochs_trained = max(0, len(res.read_text().strip().splitlines()) - 1) if res.exists() else None
    json.dump({"args": vars(a), "data": str(data_path), "wall_s": round(wall, 1), "source": str(best),
               "epochs_trained": epochs_trained},
              open(dst / "train_meta.json", "w"), indent=1)
    print(f"done in {wall / 60:.1f} min, {epochs_trained} epochs -> {dst / 'best.pt'}")


if __name__ == "__main__":
    main()
