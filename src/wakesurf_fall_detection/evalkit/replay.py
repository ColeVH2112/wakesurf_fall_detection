"""Replay labeled segments through the real DetectionSession from cached detections.

Each segment gets a fresh session from FallDetectionPipeline.make_session, so
the tracker, rider lock, features and decision machine are exactly the ones a
live run uses. Video frames are decoded only when the selected decision machine
reads the splash score (the rule machine does; the dwell machine does not);
otherwise a replay touches nothing but the cache and is fast enough for sweeps.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import yaml

from ..session import DetectionSession, StepResult, split_detections
from .cache import cache_root, cached_classes, detections_at, load_cached_frames
from .datasets import repo_root, video_path

DECODE_CHOICES = ("auto", "always", "never")


# ----------------------------------------------------------------------------- config


def parse_set(item: str) -> tuple[list[str], object]:
    """"dwell.vanish_s=0.3" -> (["dwell", "vanish_s"], 0.3). Values are parsed as YAML."""
    if "=" not in item:
        raise ValueError(f"override {item!r} is not KEY=VALUE (e.g. dwell.vanish_s=0.3)")
    key, raw = item.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ValueError(f"override {item!r} has an empty key")
    return parts, yaml.safe_load(raw) if raw.strip() else None


# What a value under each section must look like: a type name, Choice(...) of
# literal values, or Nullable(kind). The decision machines' own sections (dwell,
# state_machine) are read from their config dataclasses, so a new field there is
# accepted without touching this table.
_NUM, _INT, _BOOL, _STR, _ANY, _ROI = "number", "integer", "boolean", "string", "any", "roi"


@dataclasses.dataclass(frozen=True)
class Choice:
    values: tuple


@dataclasses.dataclass(frozen=True)
class Nullable:
    kind: object


_STATIC_SCHEMA: dict[str, dict[str, object]] = {
    "detector": {"weights": _STR, "conf": _NUM, "imgsz": _INT, "device": Nullable(_STR),
                 "roi": Nullable(_ROI)},
    "capture": {"fallback_fps": _NUM},
    "tracker": {"kind": Choice(("bytetrack", "simple")), "low_conf": _NUM, "match_thresh": _NUM},
    "clips": {"enabled": _BOOL, "dir": _STR, "pre_s": _NUM, "post_s": _NUM},
    "alerts": {"sound": _BOOL, "sink": _STR, "command": Nullable(_STR), "early_warning": _BOOL},
    "decision": {"logic": None},  # filled from session.DECISION_LOGICS
    "rider_lock": {"policy": None, "lock_after_s": _NUM, "reacquire_max_gap_s": _NUM,
                   "tie_break": None, "warm_lock_after_s": Nullable(_NUM), "handoff": _BOOL,
                   "handoff_max_dist": _NUM, "handoff_max_age_s": _NUM, "rescue_conf": _NUM,
                   "rescue_max_dist": _NUM, "match_height_ratio": _NUM,
                   "elect_min_aspect": _NUM, "elect_edge_margin": _NUM, "proxy_conf": _NUM,
                   "proxy_dist": _NUM, "proxy_dist_rate": _NUM, "proxy_height_ratio": _NUM,
                   "proxy_min_aspect": _NUM, "proxy_alone_dist": _NUM, "proxy_alone_s": _NUM,
                   "proxy_tracked_after_follow": _BOOL, "challenge": _BOOL,
                   "challenge_window_s": _NUM, "challenge_static": _NUM,
                   "challenge_travel": _NUM, "challenge_min_span_s": _NUM,
                   "challenge_min_aspect": _NUM, "challenge_edge_margin": _NUM,
                   "challenge_min_height": _NUM, "challenge_max_height": _NUM,
                   "challenge_spare_moved": _BOOL,
                   "elect_skip_static": _BOOL, "relock": _BOOL, "relock_persist_s": _NUM,
                   "relock_max_gap_s": _NUM, "relock_min_height": _NUM,
                   "relock_edge_margin": _NUM},
    "features": {"assume_upright": _BOOL},
}


def config_schema() -> dict[str, dict[str, object]]:
    """Known config sections and keys, each mapped to the kind of value it takes."""
    from ..dwell_machine import DwellConfig
    from ..evidence import EvidenceConfig
    from ..rider import RiderCheckConfig
    from ..session import DECISION_LOGICS, LOCK_POLICIES, TIE_BREAKS
    from ..state_machine import StateMachineConfig

    def from_dataclass(cls) -> dict[str, object]:
        out: dict[str, object] = {}
        for f in dataclasses.fields(cls):
            d = f.default
            out[f.name] = (
                _BOOL if isinstance(d, bool) else _INT if isinstance(d, int)
                else _NUM if isinstance(d, float) else _STR if isinstance(d, str) else _ANY
            )
        return out

    schema = {k: dict(v) for k, v in _STATIC_SCHEMA.items()}
    schema["decision"]["logic"] = Choice(tuple(DECISION_LOGICS))
    schema["rider_lock"]["policy"] = Choice(tuple(LOCK_POLICIES))
    schema["rider_lock"]["tie_break"] = Choice(tuple(TIE_BREAKS))
    schema["dwell"] = from_dataclass(DwellConfig)
    schema["state_machine"] = from_dataclass(StateMachineConfig)
    schema["evidence"] = from_dataclass(EvidenceConfig)
    schema["rider_check"] = {**from_dataclass(RiderCheckConfig), "weights": Nullable(_STR)}
    return schema


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_value(key: str, kind: object, value: object) -> object:
    """`value` if it fits `kind` (an int becomes a float where a number is expected),
    else raise ValueError naming the key."""
    if isinstance(kind, Nullable):
        return None if value is None else check_value(key, kind.kind, value)
    if isinstance(kind, Choice):
        if value in kind.values and isinstance(value, str):
            return value
        raise ValueError(f"{key} must be one of {list(kind.values)}, got {value!r}")
    ok = (
        kind == _ANY
        or (kind == _NUM and _is_num(value))
        or (kind == _INT and _is_num(value) and float(value).is_integer())
        or (kind == _BOOL and isinstance(value, bool))
        or (kind == _STR and isinstance(value, str))
        or (kind == _ROI and isinstance(value, list) and len(value) == 4
            and all(_is_num(v) for v in value))
    )
    if not ok:
        want = "[x1, y1, x2, y2] (normalized)" if kind == _ROI else f"a {kind}"
        raise ValueError(f"{key} must be {want}, got {value!r} ({type(value).__name__})")
    if kind == _NUM:
        return float(value)
    if kind == _INT:
        return int(value)
    return value


_MISSING = object()


def check_override(key: str, value: object, base: dict) -> object:
    """Validate one dotted override and return the value to set.

    The key must be in the known schema, or (for a key the schema does not
    cover) already exist in the base config. Without this a misspelled section
    or key silently created an entry nothing reads, the run used the default,
    and run.json recorded the override as if it had applied.
    """
    schema = config_schema()
    parts = key.split(".")
    if len(parts) == 2 and parts[1] in schema.get(parts[0], {}):
        return check_value(key, schema[parts[0]][parts[1]], value)
    node: object = base
    for p in parts:
        node = node.get(p, _MISSING) if isinstance(node, dict) else _MISSING
    if node is not _MISSING and not isinstance(node, dict):
        return value
    section = parts[0]
    if section not in schema and not isinstance(base.get(section), dict):
        raise ValueError(
            f"override {key!r}: unknown config section {section!r} (known: {sorted(schema)})"
        )
    known = sorted(set(schema.get(section, {})) | set(base.get(section) or {}))
    raise ValueError(f"override {key!r}: unknown key under {section!r} (valid: {known})")


def check_config(cfg: dict) -> None:
    """Type-check every known key the merged config sets (unknown keys are left
    to the core, which rejects them in the sections it owns)."""
    for section, keys in config_schema().items():
        sec = cfg.get(section)
        if sec is None:
            continue
        if not isinstance(sec, dict):
            raise ValueError(f"config section {section!r} must be a mapping, got {sec!r}")
        for k, kind in keys.items():
            if k in sec:
                check_value(f"{section}.{k}", kind, sec[k])


def apply_overrides(cfg: dict, overrides: dict[str, object], check: bool = True) -> dict:
    """Set dotted keys in a deep copy of `cfg`, validating each one first
    (see check_override); `check=False` is for keys evalkit sets itself."""
    out = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if check:
            value = check_override(key, value, cfg)
        parts = key.split(".")
        node = out
        for p in parts[:-1]:
            nxt = node.get(p)
            if not isinstance(nxt, dict):
                nxt = {}
                node[p] = nxt
            node = nxt
        node[parts[-1]] = value
    return out


def overrides_from_sets(sets: list[str] | None) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in sets or []:
        parts, value = parse_set(item)
        out[".".join(parts)] = value
    return out


def resolve_config(
    config_path: str | Path | None,
    overrides: dict[str, object] | None = None,
    conf: float | None = None,
) -> dict:
    """The full config a replay runs with: file + overrides, side effects off.

    `conf` (the detector threshold applied to cached boxes) is written into
    detector.conf so run.json records it where a live run would read it.
    """
    from ..pipeline import load_config

    cfg = apply_overrides(load_config(config_path), overrides or {})
    if conf is not None:
        cfg = apply_overrides(cfg, {"detector.conf": float(conf)}, check=False)
    return finalize_config(cfg)


def finalize_config(cfg: dict) -> dict:
    """A copy of a merged config made safe and explicit for replay, validated."""
    from ..session import SessionSettings

    out = copy.deepcopy(cfg)
    det = dict(out.get("detector") or {})
    det["conf"] = float(det.get("conf", 0.25))
    out["detector"] = det
    # A replay never plays sounds or writes alert clips.
    out["clips"] = {**(out.get("clips") or {}), "enabled": False}
    out["alerts"] = {**(out.get("alerts") or {}), "sound": False, "early_warning": False}
    check_config(out)
    SessionSettings.from_config(out)  # fail on a typo before any segment runs
    return out


def min_alert_delay_s(cfg: dict) -> float:
    """The configured machine's fastest path from a fall to rider_down, in seconds.

    Dwell: the box must be missing vanish_s to suspect, then confirm_s more to
    alert. Evidence: alert_s of nobody riding. Rule: a height collapse or swimmer reading can open the suspicion on
    the fall frame itself, and the alert comes confirm_window_s later. A fall
    with less footage than this after it could not have been alerted by any
    run of this machine, so it is left out of ALERT_recall_enough_footage.
    """
    from ..dwell_machine import DwellConfig
    from ..evidence import EvidenceConfig
    from ..state_machine import StateMachineConfig

    logic = (cfg.get("decision") or {}).get("logic", "rule")
    if logic == "evidence":
        return round(EvidenceConfig.from_dict(cfg.get("evidence") or {}).alert_s, 6)
    if logic == "dwell":
        d = DwellConfig.from_dict(cfg.get("dwell") or {})
        return round(d.vanish_s + d.confirm_s, 6)
    return StateMachineConfig.from_dict(cfg.get("state_machine") or {}).confirm_window_s


# ----------------------------------------------------------------------------- videos

_VIDEO_INFO: dict[tuple[str, str], dict] = {}


def _probe_store(root: Path | None) -> Path:
    return cache_root(root) / "_videos.json"


def video_info(seg: dict, root: Path | None = None) -> dict:
    """fps, width, height and frame count of a segment's video.

    The video's own fps is used, not the label's rounded copy, because event
    times are frame / fps exactly as process_video computes them. Probes are
    remembered in runs/cache/_videos.json so a replay works without the video.
    """
    vid = seg["clip_id"]
    memo = (str(root), vid)
    if memo in _VIDEO_INFO:
        return _VIDEO_INFO[memo]
    store = _probe_store(root)
    known = {}
    if store.exists():
        try:
            known = json.loads(store.read_text())
        except json.JSONDecodeError:
            known = {}
    if vid in known:
        _VIDEO_INFO[memo] = known[vid]
        return known[vid]
    path = video_path(seg, root)
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(
            f"video {path} is missing and its size was never probed; frame height is "
            "needed for the box-height features"
        )
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    if not info["fps"] or not (1.0 <= info["fps"] <= 240.0):
        info["fps"] = float(seg["fps"])
    _VIDEO_INFO[memo] = info
    known[vid] = info
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
        tmp = store.with_suffix(".part")
        tmp.write_text(json.dumps(known, indent=1, sort_keys=True))
        tmp.replace(store)
    except OSError:
        pass  # a read-only checkout still replays, it just probes again next time
    return info


def _frame_reader(seg: dict, root: Path | None):
    """Yield frames f0, f0+1, ... of the segment's video, decoding from the start.

    Sequential grab() is slow on long videos but exact; a container seek can
    land on a neighboring keyframe, and label times are tied to frame f0.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path(seg, root)))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video_path(seg, root)} (needed for splash)")
    try:
        for _ in range(seg["f0"]):
            if not cap.grab():
                return
        for _ in range(seg["f0"], seg["f1"]):
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


# ----------------------------------------------------------------------------- replay


def trace_record(step: StepResult, n_dets: int) -> dict:
    """One processed frame in the prototype trace format (plus locked_id)."""
    rec = dataclasses.asdict(step.features)
    p = step.primary
    rec["primary"] = [round(v, 1) for v in p.xyxy] if p is not None else None
    rec["primary_id"] = getattr(p, "track_id", None)
    rec["n_dets"] = n_dets
    rec["state"] = step.state.value
    rec["locked_id"] = step.locked_id
    return rec


def needs_frames(session: DetectionSession, decode: str) -> bool:
    if decode not in DECODE_CHOICES:
        raise ValueError(f"decode must be one of {DECODE_CHOICES}, got {decode!r}")
    if decode == "auto":
        return bool(getattr(session.machine, "uses_splash", False))
    return decode == "always"


def segment_warm(seg: dict, mode: str) -> bool:
    """Warm start only where the label says a rider is already up at frame f0."""
    if mode not in ("warm", "cold"):
        raise ValueError(f"mode must be warm or cold, got {mode!r}")
    return mode == "warm" and bool(seg.get("starts_riding", False))


def classless_videos(
    segs: list[dict],
    tag: str,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
    root: Path | None = None,
) -> list[str]:
    """Videos whose cache, after the class map and keep filter, holds no class the
    tracker follows. A fine-tuned model with its own class names replays with
    no tracked person at all unless --class-map renames them."""
    from ..tracker import PERSON_CLASSES

    bad = []
    for vid in dict.fromkeys(s["clip_id"] for s in segs):
        names = cached_classes(load_cached_frames(tag, vid, root), class_map)
        if keep is not None:
            names &= set(keep)
        if not names & PERSON_CLASSES:
            bad.append(vid)
    return bad


def replay_segment(
    pipeline,
    seg: dict,
    tag: str,
    conf: float,
    warm: bool,
    decode: str = "auto",
    trace: bool = True,
    root: Path | None = None,
    tracker=None,
    class_map: dict[str, str] | None = None,
    keep: frozenset[str] | None = None,
) -> tuple[list[dict], list[dict] | None, bool]:
    """Run one segment; returns (events, trace or None, whether frames were decoded).

    Event and trace times are seconds from frame f0, as in the labels. `tracker`
    replaces the session's own (the sweep passes precomputed tracks through it).
    `class_map` and `keep` rename and filter cached classes (see cache.detections_at).
    """
    info = video_info(seg, root)
    fps = float(info["fps"])
    if tracker is None:
        session = pipeline.make_session(fps, info["width"], info["height"], warm=warm)
    else:
        roi = pipeline._pixel_roi(info["width"], info["height"])
        session = DetectionSession(
            pipeline.settings,
            fps=fps,
            frame_height=info["height"],
            roi=tuple(float(v) for v in roi) if roi else None,
            warm=warm,
            tracker=tracker,
            frame_width=info["width"],
        )
    frames = load_cached_frames(tag, seg["clip_id"], root)
    decode_now = needs_frames(session, decode)
    f0, f1 = seg["f0"], min(seg["f1"], len(frames))
    reader = _frame_reader(seg, root) if decode_now else None
    # With the rider rescue, the proxy return or the tracker's low boxes on,
    # read boxes down to the lowest floor and split them at `conf` exactly as
    # a live run splits its detector output.
    floor = min(conf, pipeline.settings.weak_floor)
    split = floor < conf
    events: list[dict] = []
    rows: list[dict] | None = [] if trace else None
    for i in range(f0, f1):
        frame = None
        if reader is not None:
            frame = next(reader, None)
            if frame is None:
                break  # video shorter than its cache: stop as process_video would
        dets = detections_at(frames, i, floor, class_map, keep)
        weak = None
        if split:
            dets, weak = split_detections(dets, conf)
        step = session.step((i - f0) / fps, dets, frame, weak=weak)
        for ev in step.events:
            events.append({"kind": ev.kind, "t": round(ev.t, 3), "meta": ev.meta})
        if rows is not None:
            rows.append(trace_record(step, len(dets)))
    if reader is not None:
        reader.close()
    return events, rows, decode_now


def source_fingerprint() -> dict:
    """SHA-256 over the package's own source (.py and .yaml, by relative path).

    The git revision alone cannot tell two runs apart while modules are
    uncommitted or untracked; this hash changes with any edit to the code that
    produced the run, committed or not.
    """
    import hashlib

    pkg = Path(__file__).resolve().parents[1]
    files = sorted(
        f for f in pkg.rglob("*")
        if f.suffix in (".py", ".yaml") and "__pycache__" not in f.parts and f.is_file()
    )
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(pkg).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return {"src_sha256": h.hexdigest(), "src_files": len(files)}


def git_revision(root: Path | None = None) -> dict:
    """HEAD, whether the working tree differs from it (untracked files under src/
    and configs/ count), how many such untracked files there are, and the
    package source hash, which identifies the code even when git cannot."""
    import subprocess

    cwd = str(root or repo_root())
    out: dict = {"rev": None, "dirty": None, "untracked_src": None, **source_fingerprint()}
    try:
        out["rev"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return out
    code = ("src/", "configs/")
    tracked = [ln for ln in status if not ln.startswith("??")]
    untracked = [ln for ln in status if ln.startswith("??") and ln[3:].startswith(code)]
    out["dirty"] = bool(tracked or untracked)
    out["untracked_src"] = len(untracked)
    return out
