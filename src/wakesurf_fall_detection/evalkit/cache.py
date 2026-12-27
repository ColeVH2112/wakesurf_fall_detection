"""Per-frame detection caches: runs/cache/<tag>/<video_id>.json.

Running the detector is the only slow step of an evaluation, so each model runs
once over each whole video and every later replay reads its boxes from here.
Format (unchanged from the prototype harness, so old caches keep working):

    {"weights": str, "imgsz": int, "conf_floor": float,
     "frames": [[[x1, y1, x2, y2, conf, "cls"], ...] for every frame of the video]}

Boxes are kept down to conf_floor so a replay can sweep the confidence threshold.

The rider check's probabilities (rider.py) sit beside the boxes, one file per
model: runs/cache/<tag>/rider/<model>/<video_id>.npy, one value per cached person
box in cache order. A combined tag "<tag>+<model>" loads both.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

from ..features import Detection
from .datasets import repo_root, video_path

CACHE_SUBDIR = Path("runs") / "cache"


def cache_root(root: Path | None = None) -> Path:
    return (root or repo_root()) / CACHE_SUBDIR


def cache_file(tag: str, video_id: str, root: Path | None = None) -> Path:
    return cache_root(root) / tag / f"{video_id}.json"


@lru_cache(maxsize=256)
def _load_frames(path: str) -> tuple:
    data = json.loads(Path(path).read_text())
    return tuple(tuple(tuple(b) for b in fr) for fr in data["frames"])


def split_tag(tag: str) -> tuple[str, str | None]:
    """"yolo11s-960+rider1" -> ("yolo11s-960", "rider1"); no "+" -> (tag, None)."""
    base, _, rider = tag.partition("+")
    return base, rider or None


def rider_file(tag: str, model: str, video_id: str, root: Path | None = None) -> Path:
    return cache_root(root) / tag / "rider" / model / f"{video_id}.npy"


@lru_cache(maxsize=256)
def _load_frames_with_rider(path: str, rider_path: str) -> tuple:
    """Cached boxes with the rider probability appended to every person box."""
    import numpy as np

    frames = _load_frames(path)
    p = np.load(rider_path)
    n = sum(1 for fr in frames for b in fr if b[5] == "person")
    if len(p) != n:
        raise ValueError(f"{rider_path} has {len(p)} values for {n} cached person boxes")
    it = iter(p.astype(float).tolist())
    return tuple(tuple((*b, next(it)) if b[5] == "person" else b for b in fr) for fr in frames)


def load_cached_frames(tag: str, video_id: str, root: Path | None = None) -> tuple:
    """All cached boxes of one video, indexed by absolute frame number. With a
    combined tag, person boxes carry the rider check's probability as a 7th value."""
    tag, model = split_tag(tag)
    p = cache_file(tag, video_id, root)
    if not p.exists():
        raise FileNotFoundError(
            f"no cached detections {p}; run: python -m wakesurf_fall_detection.evalkit cache "
            f"--tag {tag} --weights W --imgsz N --only {video_id}"
        )
    if model is not None:
        r = rider_file(tag, model, video_id, root)
        if not r.exists():
            raise FileNotFoundError(f"no rider probabilities {r}; run scripts/rider/score.py")
        return _load_frames_with_rider(str(p), str(r))
    return _load_frames(str(p))


def detections_at(
    frames: tuple,
    i: int,
    conf: float,
    class_map: dict[str, str] | None = None,
    keep: set[str] | frozenset[str] | None = None,
) -> list[Detection]:
    """Frame i's boxes at or above `conf` (an index past the end has no boxes).

    `class_map` renames cached classes (a fine-tuned model's "rider" -> the
    pipeline's "person"); `keep`, applied after renaming, drops every other class.
    """
    if i >= len(frames):
        return []
    out = []
    for x1, y1, x2, y2, c, cls, *rider in frames[i]:
        if c < conf:
            continue
        if class_map:
            cls = class_map.get(cls, cls)
        if keep is not None and cls not in keep:
            continue
        out.append(Detection(xyxy=(x1, y1, x2, y2), conf=c, cls=cls,
                             rider=rider[0] if rider else None))
    return out


def cached_classes(frames: tuple, class_map: dict[str, str] | None = None) -> set[str]:
    """Every class name in a cache, after renaming."""
    names = {b[5] for fr in frames for b in fr}
    return {(class_map or {}).get(n, n) for n in names}


def parse_class_map(text: str | dict | None) -> dict[str, str] | None:
    """A --class-map argument: a JSON object {"cached name": "pipeline name"}."""
    if text is None or text == "":
        return None
    m = json.loads(text) if isinstance(text, str) else text
    if not isinstance(m, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in m.items()
    ):
        raise ValueError(f"class map must be a JSON object of names, got {text!r}")
    return m


def parse_keep(text: str | list | None) -> frozenset[str] | None:
    """A --keep argument: comma-separated class names (after the class map)."""
    if text is None or text == "":
        return None
    names = text.split(",") if isinstance(text, str) else list(text)
    out = frozenset(n.strip() for n in names if n.strip())
    if not out:
        raise ValueError(f"--keep names no class: {text!r}")
    return out


def frame_record(dets: list[Detection]) -> list[list]:
    """One frame's boxes in cache form (rounding as in every existing cache)."""
    return [
        [round(d.xyxy[0], 1), round(d.xyxy[1], 1), round(d.xyxy[2], 1), round(d.xyxy[3], 1),
         round(d.conf, 4), d.cls]
        for d in dets
    ]


def write_cache(
    path: Path, weights: str, imgsz: int, conf_floor: float, frames: list[list[list]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    with open(tmp, "w") as fh:
        json.dump({"weights": weights, "imgsz": imgsz, "conf_floor": conf_floor, "frames": frames}, fh)
    tmp.replace(path)  # never leave a truncated cache behind an interrupted run


def cache_videos(
    segs: list[dict],
    tag: str,
    weights: str,
    imgsz: int,
    conf_floor: float = 0.05,
    device: str = "mps",
    root: Path | None = None,
    detector=None,
    log=print,
) -> dict:
    """Run the detector over every distinct video of `segs` that has no cache yet.

    Whole videos are cached (not just the labeled frame range) so a relabeled
    or re-cut segment never needs the model again. `detector` is injectable for tests.
    """
    import cv2

    if detector is None:
        from ..detector import UltralyticsDetector

        detector = UltralyticsDetector(weights=weights, conf=conf_floor, imgsz=imgsz, device=device)
    videos: dict[str, Path] = {}
    for s in segs:
        videos.setdefault(s["clip_id"], video_path(s, root))
    done, skipped, n_frames, t_inf = [], [], 0, 0.0
    for vid, vpath in videos.items():
        out = cache_file(tag, vid, root)
        if out.exists():
            skipped.append(vid)
            continue
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {vpath}")
        frames: list[list[list]] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                dets = detector(frame)
                t_inf += time.perf_counter() - t0
                frames.append(frame_record(dets))
        finally:
            cap.release()
        n_frames += len(frames)
        write_cache(out, weights, imgsz, conf_floor, frames)
        done.append(vid)
        log(f"cached {vid}: {len(frames)} frames -> {out}")
    meta = {
        "tag": tag,
        "weights": weights,
        "imgsz": imgsz,
        "conf_floor": conf_floor,
        "frames": n_frames,
        "ms_per_frame": round(1000 * t_inf / max(n_frames, 1), 2),
    }
    if done:  # keep an existing _meta.json when nothing new was measured
        (cache_root(root) / tag / "_meta.json").write_text(json.dumps(meta))
    return {"cached": done, "skipped": skipped, **meta}
