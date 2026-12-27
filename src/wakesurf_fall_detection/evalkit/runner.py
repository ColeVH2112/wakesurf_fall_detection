"""`evalkit run` and `evalkit score`: replay a dataset, write runs/eval/NAME/.

Outputs, all JSON:
    run.json       name, description, dataset files, detector tag, mode, the full
                   resolved config, overrides, decoding, git revision
    results.json   {"results": [{"seg_id", "warm", "events": [{"kind", "t", "meta"}]}]}
    traces/<seg_id>.json  one record per processed frame (see replay.trace_record)
    scored.json    {"summary": {...}, "rows": [...]} from scoring.score
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .datasets import filter_segments, holdouts_in, load_segments, repo_root
from .replay import (
    classless_videos,
    git_revision,
    min_alert_delay_s,
    replay_segment,
    resolve_config,
    segment_warm,
    video_info,
)
from .scoring import score

EVAL_SUBDIR = Path("runs") / "eval"


def run_dir(name: str, root: Path | None = None) -> Path:
    p = Path(name)
    if p.is_absolute() or len(p.parts) > 1:
        return p
    return (root or repo_root()) / EVAL_SUBDIR / name


def default_jobs() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


# Per-worker state so each process builds its pipeline once.
_W: dict = {}


def _init_worker(cfg: dict, root: str | None) -> None:
    from ..pipeline import FallDetectionPipeline

    _W["pipe"] = FallDetectionPipeline(cfg)
    _W["root"] = Path(root) if root else None


def _replay_task(task: tuple) -> tuple:
    seg, tag, conf, warm, decode, trace_path, class_map, keep = task
    events, trace, decoded = replay_segment(
        _W["pipe"], seg, tag, conf, warm, decode=decode, trace=trace_path is not None,
        root=_W["root"], class_map=class_map, keep=keep,
    )
    if trace_path is not None:
        Path(trace_path).write_text(json.dumps(trace))
    return seg["seg_id"], events, decoded


def replay_all(
    cfg: dict,
    segs: list[dict],
    tag: str,
    mode: str,
    decode: str = "auto",
    trace_dir: Path | None = None,
    jobs: int = 1,
    root: Path | None = None,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
) -> tuple[list[dict], bool]:
    """Replay every segment; returns ({"seg_id","warm","events"} rows in segment order,
    whether any frame was decoded)."""
    conf = float(cfg["detector"]["conf"])
    for s in segs:  # probe in the parent so workers never race on the probe store
        video_info(s, root)
    tasks = []
    for s in segs:
        tp = str(trace_dir / f"{s['seg_id']}.json") if trace_dir is not None else None
        tasks.append((s, tag, conf, segment_warm(s, mode), decode, tp, class_map, keep))
    root_s = str(root) if root else None
    if jobs <= 1 or len(tasks) <= 1:
        _init_worker(cfg, root_s)
        outs = [_replay_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=_init_worker, initargs=(cfg, root_s)
        ) as ex:
            outs = list(ex.map(_replay_task, tasks, chunksize=1))
    warm = {s["seg_id"]: segment_warm(s, mode) for s in segs}
    results = [{"seg_id": sid, "warm": warm[sid], "events": evs} for sid, evs, _ in outs]
    return results, any(d for _, _, d in outs)


def run_eval(
    name: str,
    tag: str,
    config: str | Path | None,
    overrides: dict | None = None,
    mode: str = "cold",
    datasets: list[str] | None = None,
    conf: float | None = None,
    only: list[str] | None = None,
    decode: str = "auto",
    description: str = "",
    jobs: int | None = None,
    trace: bool = True,
    root: Path | None = None,
    log=print,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
) -> dict:
    """Replay, score and write runs/eval/NAME/. Returns the scored summary.

    `class_map` renames cached classes and `keep` drops all others, for a
    detector whose class names differ from the pipeline's (person, rider_up,
    person_in_water for people; surfboard for the board).
    """
    t0 = time.perf_counter()
    cfg = resolve_config(config, overrides, conf)
    segs, files = load_segments(datasets, root)
    segs = filter_segments(segs, only)
    if not segs:
        raise ValueError("no segments selected")
    sealed = holdouts_in(segs)
    if sealed:
        log(f"WARNING: {sealed} is a sealed test set. Score it once, with settings frozen "
            "beforehand. Anything chosen after looking at this run is tuned on the test set.")
    classless = classless_videos(segs, tag, class_map, keep, root)
    if classless:
        log(f"WARNING: {len(classless)} of {len({s['clip_id'] for s in segs})} videos in cache "
            f"{tag!r} have no person class (person, rider_up, person_in_water) after the class "
            f"map, so nothing is tracked in them: {classless[:5]}. Use --class-map to rename "
            "a fine-tuned model's classes.")
    out = run_dir(name, root)
    out.mkdir(parents=True, exist_ok=True)
    trace_dir = out / "traces"
    if trace_dir.exists():
        shutil.rmtree(trace_dir)  # stale traces from an earlier run of this name
    if trace:
        trace_dir.mkdir()
    results, decoded = replay_all(
        cfg, segs, tag, mode, decode=decode, trace_dir=trace_dir if trace else None,
        jobs=default_jobs() if jobs is None else jobs, root=root, class_map=class_map, keep=keep,
    )
    delay = min_alert_delay_s(cfg)
    root_p = root or repo_root()
    meta = {
        "name": out.name,
        "description": description,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "datasets": [_rel(f, root_p) for f in files],
        "segments": len(segs),
        "sealed_test_sets": sealed,
        "only": only,
        "detector": tag,
        "det_conf": cfg["detector"]["conf"],
        "class_map": class_map,
        "keep": sorted(keep) if keep is not None else None,
        "videos_without_person_class": classless,
        "mode": mode,
        "decision_logic": (cfg.get("decision") or {}).get("logic", "rule"),
        "frames_decoded": decoded,
        "decode": decode,
        "config_file": None if config is None else str(config),
        "overrides": overrides or {},
        "config": cfg,
        "min_alert_delay_s": delay,
        "git": git_revision(root),
        "seconds": None,
    }
    run = {"results": results}
    summary, rows = score(run, segs, min_alert_delay_s=delay)
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "results.json").write_text(json.dumps(run, default=str))
    (out / "scored.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"wrote {out} ({len(segs)} segments, {meta['seconds']} s, frames decoded: {decoded})")
    return summary


def score_run(
    name: str,
    datasets: list[str] | None = None,
    slack: float = 0.3,
    include_slow: bool = False,
    write: bool = True,
    root: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Rescore an existing run directory (e.g. after a label fix) without replaying it."""
    out = run_dir(name, root)
    run = json.loads((out / "results.json").read_text())
    meta = {}
    if (out / "run.json").exists():
        meta = json.loads((out / "run.json").read_text())
    if datasets is None and meta.get("datasets"):
        datasets = [str((root or repo_root()) / d) for d in meta["datasets"]]
    segs, _ = load_segments(datasets, root)
    delay = run_min_alert_delay_s(meta)
    summary, rows = score(run, segs, slack=slack, include_slow=include_slow,
                          min_alert_delay_s=delay)
    if write:
        (out / "scored.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return summary, rows


def run_min_alert_delay_s(meta: dict) -> float | None:
    """The fastest fall-to-alert path of the machine a run used, from its run.json
    (recomputed from the stored config, so runs written before it was recorded work)."""
    if isinstance(meta.get("config"), dict):
        return min_alert_delay_s(meta["config"])
    return meta.get("min_alert_delay_s")


def _rel(p: Path, root: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(p)
