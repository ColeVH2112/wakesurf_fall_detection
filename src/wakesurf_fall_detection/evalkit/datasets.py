"""Labelled evaluation segments: data/labels/eval/<dataset>.segments.json.

A segment is one continuous shot inside one video: frames [f0, f1) of the file
at `path` (repo-relative), with every label time in seconds from frame f0. The
video id, which also names the detection cache file, is `clip_id`. The schema
is documented in data/labels/eval/README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

LABELS_SUBDIR = Path("data") / "labels" / "eval"
SUFFIX = ".segments.json"
REQUIRED_KEYS = ("seg_id", "clip_id", "path", "f0", "f1", "fps", "riding", "falls")
# Sealed test sets: scored once, with settings that were frozen beforehand, and
# never tuned on. They are left out when no dataset is named, a run that names
# one prints a warning, and a sweep leaves them out of its ranking (sweep.py).
HOLDOUT_DATASETS = frozenset({"cwsa2test", "streamstest6"})


def repo_root() -> Path:
    """The checkout this package lives in (src/wakesurf_fall_detection/evalkit -> root)."""
    return Path(__file__).resolve().parents[3]


def labels_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / LABELS_SUBDIR


def available_datasets(root: Path | None = None, include_holdout: bool = False) -> list[str]:
    """Dataset names under the labels folder, without the sealed test sets by default."""
    names = sorted(p.name[: -len(SUFFIX)] for p in labels_dir(root).glob(f"*{SUFFIX}"))
    return names if include_holdout else [n for n in names if n not in HOLDOUT_DATASETS]


def holdouts_in(segs: list[dict]) -> list[str]:
    """The sealed test sets a list of segments touches."""
    return sorted({s.get("dataset") for s in segs} & HOLDOUT_DATASETS)


def dataset_file(name: str, root: Path | None = None) -> Path:
    """A dataset name ("clips") or a path to a *.segments.json file."""
    p = Path(name)
    if p.suffix == ".json" and (p.exists() or p.is_absolute()):
        return p if p.is_absolute() else (root or repo_root()) / p
    return labels_dir(root) / f"{name}{SUFFIX}"


def dataset_name(path: Path) -> str:
    name = path.name
    return name[: -len(SUFFIX)] if name.endswith(SUFFIX) else path.stem


def load_segments(
    datasets: list[str] | None = None, root: Path | None = None
) -> tuple[list[dict], list[Path]]:
    """Segments from the named datasets, in file order. None loads every dataset
    except the sealed test sets, which have to be named.

    Each segment gets a `dataset` field if it lacks one, and `source` defaults to
    the video id, so the scorer can always break results down by both.
    """
    names = datasets or available_datasets(root)
    if not names:
        raise FileNotFoundError(f"no *{SUFFIX} files under {labels_dir(root)}")
    files = [dataset_file(n, root) for n in names]
    segs: list[dict] = []
    seen: set[str] = set()
    for f in files:
        data = json.loads(f.read_text())
        if isinstance(data, dict):
            data = data.get("segments", [])
        for s in data:
            missing = [k for k in REQUIRED_KEYS if k not in s]
            if missing:
                raise ValueError(f"{f.name}: segment {s.get('seg_id')!r} lacks {missing}")
            if s["seg_id"] in seen:
                raise ValueError(f"duplicate seg_id {s['seg_id']!r} (in {f.name})")
            seen.add(s["seg_id"])
            s = dict(s)
            s.setdefault("dataset", dataset_name(f))
            s.setdefault("source", s["clip_id"])
            s.setdefault("kind", "wakesurf")
            s.setdefault("slow_motion", False)
            s.setdefault("starts_riding", False)
            segs.append(s)
    return segs, files


def filter_segments(segs: list[dict], only: list[str] | None) -> list[dict]:
    """Keep segments whose seg_id or video id is in `only` (None keeps all)."""
    if not only:
        return segs
    want = set(only)
    return [s for s in segs if s["seg_id"] in want or s["clip_id"] in want]


def video_path(seg: dict, root: Path | None = None) -> Path:
    p = Path(seg["path"])
    return p if p.is_absolute() else (root or repo_root()) / p
