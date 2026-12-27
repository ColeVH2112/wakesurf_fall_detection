"""Load evaluation run directories, ground-truth segments and cached detections.

Run directories come from more than one writer (the eval package and older
prototype scripts), so every optional field is read defensively: a missing
trace, scored.json or detector tag degrades the viewer instead of failing it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_DET_CONF = 0.25


@dataclass
class EvalRun:
    name: str
    path: Path
    meta: dict
    results: dict[str, dict]  # seg_id -> {"seg_id","warm","events"}
    scored: dict | None
    detector_tag: str | None
    det_conf: float
    description: str = ""
    mode: str | None = None
    order: list[str] = field(default_factory=list)  # seg_ids in results order

    def trace(self, seg_id: str) -> list[dict] | None:
        p = self.path / "traces" / f"{seg_id}.json"
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(data, dict):  # tolerate {"frames": [...]} or {"trace": [...]}
            data = data.get("frames") or data.get("trace") or []
        return data if isinstance(data, list) else None


def _read_json(p: Path) -> dict | list | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _find_number(d: dict, keys: tuple[str, ...]) -> float | None:
    """Depth-first search for the first numeric value under any of `keys`."""
    stack = [d]
    while stack:
        cur = stack.pop(0)
        if not isinstance(cur, dict):
            continue
        for k in keys:
            v = cur.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        stack.extend(v for v in cur.values() if isinstance(v, dict))
    return None


def _detector_tag(meta: dict) -> str | None:
    for key in ("detector", "detector_tag", "tag", "cache_tag"):
        v = meta.get(key)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, dict):
            for k2 in ("tag", "cache_tag", "name"):
                if isinstance(v.get(k2), str):
                    return v[k2]
    cfg = meta.get("config")
    if isinstance(cfg, dict):
        return _detector_tag({k: v for k, v in cfg.items() if k != "config"})
    return None


def load_run(path: str | Path) -> EvalRun:
    """Read runs/eval/NAME/. Only results.json is required."""
    path = Path(path)
    res = _read_json(path / "results.json")
    if res is None:
        raise FileNotFoundError(f"{path}/results.json is missing or unreadable")
    items = res.get("results", []) if isinstance(res, dict) else res
    meta = _read_json(path / "run.json") or {}
    if not isinstance(meta, dict):
        meta = {}
    scored = _read_json(path / "scored.json")
    results: dict[str, dict] = {}
    order: list[str] = []
    for r in items:
        sid = r.get("seg_id") or r.get("seg")
        if not sid:
            continue
        results[sid] = {"seg_id": sid, "warm": bool(r.get("warm")), "events": r.get("events") or []}
        order.append(sid)
    det_cfg = (
        (meta.get("config") or {}).get("detector") if isinstance(meta.get("config"), dict) else None
    )
    conf = _find_number(det_cfg, ("conf",)) if isinstance(det_cfg, dict) else None
    if conf is None:
        conf = _find_number(meta, ("det_conf", "detector_conf", "conf"))
    return EvalRun(
        name=str(meta.get("name") or path.name),
        path=path,
        meta=meta,
        results=results,
        scored=scored if isinstance(scored, dict) else None,
        detector_tag=_detector_tag(meta),
        det_conf=conf if conf is not None and 0 < conf < 1 else DEFAULT_DET_CONF,
        description=str(meta.get("description") or ""),
        mode=meta.get("mode") if isinstance(meta.get("mode"), str) else None,
        order=order,
    )


def load_segments(root: Path, labels: list[Path] | None = None) -> dict[str, dict]:
    """Ground-truth segments keyed by seg_id. Default: every data/labels/eval/*.segments.json
    except the sealed test sets, which load only when their file is named in `labels`."""
    from ..evalkit.datasets import HOLDOUT_DATASETS

    files = labels or sorted(
        f for f in (root / "data" / "labels" / "eval").glob("*.segments.json")
        if f.name.split(".")[0] not in HOLDOUT_DATASETS
    )
    out: dict[str, dict] = {}
    for f in files:
        data = _read_json(Path(f))
        if isinstance(data, dict):
            data = data.get("segments", [])
        for s in data or []:
            s = dict(s)
            s.setdefault("dataset", Path(f).name.split(".")[0])
            out[s["seg_id"]] = s
    return out


@lru_cache(maxsize=8)
def load_detections(cache_dir: str, tag: str, clip_id: str) -> dict | None:
    """Cached per-frame detections for a whole video, or None when not cached."""
    p = Path(cache_dir) / tag / f"{clip_id}.json"
    data = _read_json(p)
    return data if isinstance(data, dict) and "frames" in data else None


def find_detector_tag(cache_dir: Path, clip_id: str, preferred: str | None) -> str | None:
    """Use the run's tag when cached, else any tag that has this video (stock first).
    A combined tag ("yolo11s-960+rider1") has its boxes under the part before the "+"."""
    preferred = preferred.partition("+")[0] if preferred else preferred
    if preferred and (cache_dir / preferred / f"{clip_id}.json").exists():
        return preferred
    if not cache_dir.exists():
        return None
    tags = sorted(p.name for p in cache_dir.iterdir() if (p / f"{clip_id}.json").exists())
    if "yolov8n-960" in tags:
        return "yolov8n-960"
    return tags[0] if tags else None


def resolve_frame_range(seg: dict, video: Path | None, info: dict | None = None) -> dict:
    """The segment with a usable [f0, f1) range: a missing or empty f1 means the whole video.

    Without this a whole-video label (no f1) would pin the player to its first frame.
    """
    f0 = int(seg.get("f0") or 0)
    f1 = int(seg.get("f1") or 0)
    if f1 > f0:
        return seg if "f0" in seg else dict(seg, f0=f0)
    fps = float(seg.get("fps") or (info or {}).get("fps") or 30.0)
    n = (info or {}).get("frames")
    if not n and video is not None:
        from .media import count_frames

        n = count_frames(video)
    if not n and seg.get("duration_s"):
        n = f0 + round(float(seg["duration_s"]) * fps)
    if not n or n <= f0:
        return seg
    out = dict(seg, f0=f0, f1=int(n))
    out.setdefault("duration_s", round((n - f0) / fps, 3))
    return out
