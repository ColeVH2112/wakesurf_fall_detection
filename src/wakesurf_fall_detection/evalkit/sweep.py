"""`evalkit sweep`: replay a grid of config overrides and write one CSV row per setting.

Spec file (YAML or JSON):

    tag: yolov8n-960                 # detection cache
    config: configs/default.yaml     # base config file
    base: {decision.logic: dwell}    # overrides applied to every setting (optional)
    evaluations:                     # every setting is scored on each of these
      - {name: clips_warm, datasets: [clips], mode: warm}
      - {name: cwsa2dev_cold, datasets: [cwsa2dev], mode: cold}
    grid:                            # cartesian product of these values
      dwell.vanish_s: [0.1, 0.2, 0.3]
      dwell.confirm_s: [0.3, 0.5]
    settings:                        # and/or an explicit list of override dicts
      - {dwell.shrink_ratio: 0.6}
    decode: auto                     # auto | always | never (see replay.py)
    class_map: {rider: person}       # optional: rename a fine-tuned model's classes
    keep: [person, surfboard]        # optional: drop every other class (after renaming)
    include_holdout: false           # see below

Held-out data: an evaluation that touches a dataset in datasets.HOLDOUT_DATASETS
(the sealed test sets) is held out unless it says `holdout: false`. Held-out evaluations are
skipped unless include_holdout (or --include-holdout) is set; even then their
columns are written with a "holdout." prefix and they never enter the totals
or the printed ranking, so a sweep cannot pick settings on the test set.

Speed: ByteTrack is about 90% of a replay's cost and depends only on the
detections (confidence threshold and tracker kind), never on the decision
settings, so its per-frame tracks are computed once per (segment, conf,
tracker) and fed back to every setting through the session's tracker slot.
The rider lock, features and decision machine still run in full for every
setting. A dwell sweep needs no video frames; a rule-machine setting decodes
its videos for the splash score and is much slower.
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from ..session import make_tracker
from .cache import detections_at, load_cached_frames, parse_class_map, parse_keep
from .datasets import HOLDOUT_DATASETS, load_segments, repo_root
from .replay import (
    apply_overrides,
    classless_videos,
    finalize_config,
    min_alert_delay_s,
    replay_segment,
    segment_warm,
    video_info,
)
from .scoring import flat_summary, score

SWEEP_SUBDIR = Path("runs") / "sweeps"


class ReplayTracker:
    """Hands a session precomputed tracks, one frame per update() call."""

    def __init__(self, frames: list[list]):
        self._frames = frames
        self._i = 0

    def update(self, detections) -> list:
        tracks = self._frames[self._i] if self._i < len(self._frames) else []
        self._i += 1
        return list(tracks)


def compute_tracks(
    seg: dict,
    tag: str,
    conf: float,
    kind: str,
    root: Path | None = None,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
) -> list:
    """Per-frame tracker output for one segment, copied so later frames cannot mutate it."""
    from ..tracker import PERSON_CLASSES

    info = video_info(seg, root)
    frames = load_cached_frames(tag, seg["clip_id"], root)
    tracker = make_tracker(kind, float(info["fps"]))
    out = []
    for i in range(seg["f0"], min(seg["f1"], len(frames))):
        dets = detections_at(frames, i, conf, class_map, keep)
        tracks = tracker.update([d for d in dets if d.cls in PERSON_CLASSES])
        out.append([dataclasses.replace(t) for t in tracks])
    return out


def load_spec(path: str | Path) -> dict:
    text = Path(path).read_text()
    spec = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
    if not isinstance(spec, dict) or "tag" not in spec:
        raise ValueError(f"{path}: a sweep spec needs at least 'tag' (see evalkit/sweep.py)")
    spec.setdefault("config", "configs/default.yaml")
    spec.setdefault("base", {})
    spec.setdefault("evaluations", [{"name": "all", "datasets": None, "mode": "cold"}])
    spec.setdefault("decode", "auto")
    spec.setdefault("include_holdout", False)
    spec["class_map"] = parse_class_map(spec.get("class_map"))
    spec["keep"] = parse_keep(spec.get("keep"))
    return spec


def expand_settings(spec: dict) -> list[dict]:
    """Every setting's overrides (base merged in), grid first, then explicit settings."""
    grid = spec.get("grid") or {}
    out: list[dict] = []
    if grid:
        keys = list(grid)
        for combo in itertools.product(*(grid[k] if isinstance(grid[k], list) else [grid[k]]
                                         for k in keys)):
            out.append({**spec["base"], **dict(zip(keys, combo))})
    for s in spec.get("settings") or []:
        out.append({**spec["base"], **s})
    if not out:
        out.append(dict(spec["base"]))
    return out


# Worker state: segments per evaluation and precomputed tracks.
_S: dict = {}


def _init(spec: dict, evals: list[dict], tracks: dict, root: str | None) -> None:
    _S.update(spec=spec, evals=evals, tracks=tracks, root=Path(root) if root else None)


def _run_setting(task: tuple) -> dict:
    from ..pipeline import FallDetectionPipeline, load_config

    idx, overrides = task
    spec, root = _S["spec"], _S["root"]
    row: dict = {"setting": idx, **{k: json.dumps(v) if isinstance(v, (list, dict)) else v
                                    for k, v in overrides.items()}}
    totals = {"false_alarms": 0, "spurious_suspicions": 0, "trigger_hits": 0, "trigger_n": 0,
              "any_warning_hits": 0, "any_warning_n": 0, "alert_any_type_hits": 0,
              "alert_any_type_n": 0, "false_alarms_while_riding": 0, "alerts_outside_riding": 0}
    t0 = time.perf_counter()
    base = load_config(spec["config"])
    for ev in _S["evals"]:
        prefix = f"holdout.{ev['name']}" if ev["holdout"] else ev["name"]
        cfg = finalize_config(apply_overrides(base, overrides))
        pipe = FallDetectionPipeline(cfg)
        conf = float(cfg["detector"]["conf"])
        kind = pipe.settings.tracker_kind
        results = []
        for seg in ev["segs"]:
            frames = _S["tracks"][(seg["seg_id"], conf, kind)]
            events, _, _ = replay_segment(
                pipe, seg, spec["tag"], conf, segment_warm(seg, ev["mode"]),
                decode=spec["decode"], trace=False, root=root, tracker=ReplayTracker(frames),
                class_map=spec["class_map"], keep=spec["keep"],
            )
            results.append({"seg_id": seg["seg_id"], "warm": segment_warm(seg, ev["mode"]),
                            "events": events})
        summary, _ = score(
            {"results": results}, ev["segs"], min_alert_delay_s=min_alert_delay_s(cfg)
        )
        for k, v in flat_summary(summary).items():
            row[f"{prefix}.{k}"] = v
        if ev["holdout"]:
            continue  # never in the totals the ranking reads
        totals["false_alarms"] += summary["false_alarms"]
        totals["spurious_suspicions"] += summary["spurious_suspicions"]
        totals["false_alarms_while_riding"] += summary["false_alarms_while_riding"]
        totals["alerts_outside_riding"] += summary["alerts_outside_riding"]
        for key, field in (("trigger", "TRIGGER_recall"), ("any_warning", "ANY_WARNING_recall"),
                           ("alert_any_type", "ALERT_recall_any_type")):
            k, n = (int(x) for x in summary[field].split("/"))
            totals[f"{key}_hits"] += k
            totals[f"{key}_n"] += n
    row.update({f"total.{k}": v for k, v in totals.items()})
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def _tracks_task(task: tuple) -> tuple:
    seg, tag, conf, kind, root, class_map, keep = task
    return (seg["seg_id"], conf, kind), compute_tracks(seg, tag, conf, kind, root, class_map, keep)


def run_sweep(
    spec_path: str | Path,
    out: str | Path | None = None,
    jobs: int | None = None,
    root: Path | None = None,
    log=print,
    include_holdout: bool | None = None,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
) -> Path:
    """Run a sweep spec and write its CSV. `include_holdout` (default: the spec's
    include_holdout) scores held-out evaluations too, outside totals and ranking.
    `class_map` and `keep`, when given, replace the spec's."""
    from ..pipeline import load_config

    root_p = root or repo_root()
    spec = load_spec(spec_path)
    if include_holdout is not None:
        spec["include_holdout"] = include_holdout
    if class_map is not None:
        spec["class_map"] = class_map
    if keep is not None:
        spec["keep"] = keep
    if not Path(spec["config"]).is_absolute():
        spec["config"] = str(root_p / spec["config"])
    settings = expand_settings(spec)
    evals = []
    for ev in spec["evaluations"]:
        segs, _ = load_segments(ev.get("datasets"), root)
        name = ev.get("name") or "+".join(ev.get("datasets") or ["all"])
        touches = sorted({s.get("dataset") for s in segs} & HOLDOUT_DATASETS)
        holdout = bool(ev.get("holdout", bool(touches)))
        if touches and not holdout:
            log(f"WARNING: evaluation {name!r} uses held-out data {touches} with holdout: false. "
                "Its numbers enter the ranking, so the settings are being tuned on the test set.")
        if holdout and not spec["include_holdout"]:
            log(f"skipping held-out evaluation {name!r} ({touches or 'holdout: true'}); pass "
                "--include-holdout to score it (it is never ranked)")
            continue
        if holdout:
            log(f"WARNING: scoring held-out evaluation {name!r}. Its columns are prefixed "
                "'holdout.' and are left out of the totals and the ranking. Look at them once, "
                "for the setting chosen on the other data.")
        evals.append({"name": name, "mode": ev.get("mode", "cold"), "segs": segs,
                      "holdout": holdout})
    if not evals:
        raise ValueError("the spec has no evaluation left to run (all are held out)")
    # Validate every setting up front: a typo fails before minutes of compute.
    base = load_config(spec["config"])
    resolved = [finalize_config(apply_overrides(base, s)) for s in settings]
    needed = {(float(c["detector"]["conf"]), (c.get("tracker") or {}).get("kind", "bytetrack"))
              for c in resolved}
    all_segs = {s["seg_id"]: s for ev in evals for s in ev["segs"]}
    for s in all_segs.values():
        video_info(s, root)
    classless = classless_videos(list(all_segs.values()), spec["tag"], spec["class_map"],
                                 spec["keep"], root)
    if classless:
        log(f"WARNING: {len(classless)} videos in cache {spec['tag']!r} have no person class "
            f"after the class map, so nothing is tracked in them: {classless[:5]}")
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    tasks = [(s, spec["tag"], conf, kind, root, spec["class_map"], spec["keep"])
             for s in all_segs.values() for conf, kind in needed]
    if jobs <= 1:
        tracks = dict(map(_tracks_task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            tracks = dict(ex.map(_tracks_task, tasks, chunksize=4))
    log(f"tracks for {len(all_segs)} segments x {len(needed)} detector settings "
        f"in {time.perf_counter() - t0:.1f} s; replaying {len(settings)} settings "
        f"x {len(evals)} evaluations on {jobs} workers")
    t1 = time.perf_counter()
    root_s = str(root) if root else None
    if jobs <= 1:
        _init(spec, evals, tracks, root_s)
        rows = [_run_setting(t) for t in enumerate(settings)]
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=_init, initargs=(spec, evals, tracks, root_s)
        ) as ex:
            rows = list(ex.map(_run_setting, list(enumerate(settings)), chunksize=1))
    log(f"{len(settings)} settings in {time.perf_counter() - t1:.1f} s")

    out_path = Path(out) if out else root_p / SWEEP_SUBDIR / f"{Path(spec_path).stem}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        cols.extend(k for k in r if k not in cols)
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # Recall first: most warned falls, then most alerted falls (any type), then most
    # triggers, then fewest false alarms while riding, alerts with nobody riding, chirps.
    best = sorted(rows, key=lambda r: (
        -r["total.any_warning_hits"], -r["total.alert_any_type_hits"], -r["total.trigger_hits"],
        r["total.false_alarms_while_riding"], r["total.alerts_outside_riding"],
        r["total.spurious_suspicions"],
    ))
    varied = [k for k in (spec.get("grid") or {})] or sorted(
        {k for s in settings for k in s} - set(spec["base"])
    )
    ranked_on = ", ".join(ev["name"] for ev in evals if not ev["holdout"]) or "nothing"
    log(f"wrote {out_path}. Top settings (recall first, ranked on {ranked_on}):")
    for r in best[:10]:
        knobs = ", ".join(f"{k}={r.get(k)}" for k in varied)
        log(f"  #{r['setting']:<4} warned {r['total.any_warning_hits']}/{r['total.any_warning_n']}"
            f"  alerted {r['total.alert_any_type_hits']}/{r['total.alert_any_type_n']}"
            f"  trigger {r['total.trigger_hits']}/{r['total.trigger_n']}"
            f"  false alarms riding {r['total.false_alarms_while_riding']}"
            f"  outside {r['total.alerts_outside_riding']}"
            f"  spurious {r['total.spurious_suspicions']}  | {knobs}")
    return out_path
