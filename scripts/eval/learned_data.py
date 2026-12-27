"""Data loading and causal window features for the learned fall trigger.

Sources (read only):
  runs/eval/<base>-<set>/traces/<seg_id>.json   the session's per-frame locked track
  runs/eval/<base>-<set>/results.json           the hand rule's events (reference)
  runs/cache/yolov8n-960/<clip_id>.json         raw boxes down to conf 0.05 (index = video frame)
  data/labels/eval/<dataset>.segments.json      labels (times in seconds from frame f0)

The rider box comes from the session's trace (the age lock and ByteTrack), so the learned
trigger sees the same rider the dwell machine sees and inherits its handling of other people
in frame. The raw cache adds what the trace drops: the matched box's confidence, faint person
boxes below the tracker threshold near the rider's last position, and surfboard boxes.
Every feature at frame k uses frames 0..k only.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SETS = {
    "clipsw": ("clips", "warm"),
    "clipsc": ("clips", "cold"),
    "cwsa": ("cwsa", "cold"),
    "cwsa2dev": ("cwsa2dev", "cold"),
    "streamsdev": ("streamsdev", "cold"),
}
SEALED = ("cwsa2test", "streamstest")
TAG = "yolov8n-960"

FEATURES = [
    "pres_02", "pres_05", "pres_10", "tsince", "h_rel_last", "h_rel_min05", "log_asp_rel",
    "vy_center", "vy_top", "log_area_rel", "conf_02", "conf_trend", "faint_02", "d_person",
    "board_d", "log_ref_h", "ref_ok",
]
SEQ_INPUTS = ["pres", "h_rel", "log_asp_rel", "cy_rel", "top_rel", "conf", "faint", "board"]
SEQ_HZ = 15.0
SEQ_LEN = 23  # 1.5 s at 15 Hz


def _guard(name: str) -> None:
    if any(s in name for s in SEALED) or "test" in name:
        raise SystemExit(f"refusing to touch sealed data: {name}")


def load_segments(dataset: str) -> list[dict]:
    _guard(dataset)
    return json.loads((ROOT / f"data/labels/eval/{dataset}.segments.json").read_text())


def rider_groups() -> dict[str, str]:
    """clip_id -> group for cwsa and cwsa2dev passes: the rider's lowercased name."""
    out = {}
    for r in csv.DictReader(open(ROOT / "data/cwsa/cwsa2_split.csv")):
        if r["split"] == "dev":
            out[r["id"]] = "rider:" + r["rider"].strip().lower()
    for r in csv.DictReader(open(ROOT / "data/cwsa/channel_videos.csv")):
        if r["id"] in out:
            continue
        title = r.get("title") or ""
        if " - " in title:
            out.setdefault(r["id"], "rider:" + title.rsplit(" - ", 1)[1].strip().lower())
    return out


def group_of(seg: dict, riders: dict) -> str:
    ds = seg.get("dataset")
    if ds == "clips":
        return "clips:" + seg["source"]
    if ds in ("cwsa", "cwsa2dev"):
        g = riders.get(seg["clip_id"])
        if g is None:
            raise SystemExit(f"no rider for {seg['clip_id']}")
        return g
    if ds == "streamsdev":
        return "stream:" + seg["seg_id"]
    raise SystemExit(f"unknown dataset {ds}")


def scorable(seg: dict) -> bool:
    return seg["kind"] == "wakesurf" and not seg.get("slow_motion")


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def per_frame(trace: list[dict], cache_frames: list, f0: int, H: float) -> dict:
    """Per-frame arrays for one segment, boxes in frame-height units."""
    n = len(trace)
    t = np.array([r["t"] for r in trace], dtype=float)
    pres = np.zeros(n, bool)
    box = np.full((n, 4), np.nan)
    conf = np.zeros(n)
    nperson = np.zeros(n)
    persons, boards = [], []
    for k, r in enumerate(trace):
        raw = cache_frames[f0 + k] if f0 + k < len(cache_frames) else []
        pb = [b for b in raw if b[5] == "person"]
        persons.append(pb)
        boards.append([b for b in raw if b[5] == "surfboard" and b[4] >= 0.1])
        nperson[k] = sum(1 for b in pb if b[4] >= 0.25)
        p = r["primary"]
        if p is not None:
            pres[k] = True
            box[k] = np.array(p, float) / H
            best = 0.0
            for b in pb:
                if _iou(p, b) >= 0.5:
                    best = max(best, b[4])
            conf[k] = best
    return dict(t=t, pres=pres, box=box, conf=conf, nperson=nperson, persons=persons,
                boards=boards, H=H)


def _clip(x, lo, hi):
    return float(min(hi, max(lo, x)))


def window_features(pf: dict) -> tuple[np.ndarray, np.ndarray]:
    """(window features [n, len(FEATURES)], per-frame sequence inputs [n, len(SEQ_INPUTS)])."""
    t, pres, box, conf, H = pf["t"], pf["pres"], pf["box"], pf["conf"], pf["H"]
    n = len(t)
    h = box[:, 3] - box[:, 1]
    w = np.maximum(box[:, 2] - box[:, 0], 1e-6)
    cy = (box[:, 1] + box[:, 3]) / 2
    cx = (box[:, 0] + box[:, 2]) / 2
    top = box[:, 1]
    pres_f = pres.astype(float)
    cum_p = np.concatenate([[0.0], np.cumsum(pres_f)])
    cum_c = np.concatenate([[0.0], np.cumsum(conf)])
    cum_n = np.concatenate([[0.0], np.cumsum(pf["nperson"])])

    def lo(k, w_s):  # first index with t > t[k] - w_s
        return int(np.searchsorted(t, t[k] - w_s + 1e-9, side="left"))

    X = np.zeros((n, len(FEATURES)))
    S = np.zeros((n, len(SEQ_INPUTS)))
    faint = np.zeros(n)
    board_near = np.zeros(n)
    last = -1
    for k in range(n):
        if pres[k]:
            last = k
        # reference: present frames in [t-3, t-1]
        a, b = lo(k, 3.0), lo(k, 1.0)
        idx = np.nonzero(pres[a:b])[0] + a
        ref_ok = 1.0
        if len(idx) < 5:
            idx = np.nonzero(pres[a:k + 1])[0] + a
            ref_ok = 0.0
        if len(idx):
            ref_h = float(np.median(h[idx]))
            ref_asp = float(np.median(h[idx] / w[idx]))
            ref_area = float(np.median(h[idx] * w[idx]))
            ref_cy = float(np.median(cy[idx]))
            ref_top = float(np.median(top[idx]))
            ref_conf = float(np.mean(conf[idx]))
        else:
            ref_ok = 0.0
            ref_h, ref_asp, ref_area, ref_cy, ref_top, ref_conf = 0.3, 2.5, 0.036, 0.5, 0.35, 0.0
        ref_h = max(ref_h, 0.01)
        # faint person evidence near the last known rider box (raw boxes down to 0.05)
        if last >= 0:
            lcx, lcy = cx[last], cy[last]
            best = 0.0
            for bb in pf["persons"][k]:
                bcx = (bb[0] + bb[2]) / 2 / H
                bcy = (bb[1] + bb[3]) / 2 / H
                if math.hypot(bcx - lcx, bcy - lcy) <= 0.75 * ref_h:
                    best = max(best, bb[4])
            faint[k] = best
            fx, fy = cx[last], box[last, 3]
            dmin = 9.0
            for bb in pf["boards"][k]:
                bcx = (bb[0] + bb[2]) / 2 / H
                bcy = (bb[1] + bb[3]) / 2 / H
                dmin = min(dmin, math.hypot(bcx - fx, bcy - fy) / ref_h)
            board_near[k] = 1.0 if dmin <= 1.0 else 0.0
            board_d = min(dmin, 3.0)
        else:
            board_d = 3.0
        i02, i05, i10 = lo(k, 0.2), lo(k, 0.5), lo(k, 1.0)
        pres02 = (cum_p[k + 1] - cum_p[i02]) / (k + 1 - i02)
        pres05 = (cum_p[k + 1] - cum_p[i05]) / (k + 1 - i05)
        pres10 = (cum_p[k + 1] - cum_p[i10]) / (k + 1 - i10)
        if last >= 0:
            tsince = min(t[k] - t[last], 1.5)
            h_last = h[last] / ref_h
            asp_last = math.log(max(h[last] / w[last], 1e-3) / max(ref_asp, 1e-3))
            area_last = math.log(max(h[last] * w[last], 1e-6) / max(ref_area, 1e-6))
            # velocity: last present box vs a present box about 0.5 s earlier
            j0 = lo(last, 0.8)
            j1 = int(np.searchsorted(t, t[last] - 0.25, side="right"))
            cand = np.nonzero(pres[j0:j1])[0] + j0
            if len(cand):
                j = cand[np.argmin(np.abs(t[cand] - (t[last] - 0.5)))]
                dt = t[last] - t[j]
                vy_c = (cy[last] - cy[j]) / ref_h / dt
                vy_t = (top[last] - top[j]) / ref_h / dt
            else:
                vy_c = vy_t = 0.0
        else:
            tsince, h_last, asp_last, area_last, vy_c, vy_t = 1.5, 1.0, 0.0, 0.0, 0.0, 0.0
        recent = np.nonzero(pres[i05:k + 1])[0] + i05
        h_min = float(np.min(h[recent])) / ref_h if len(recent) else h_last
        conf02 = (cum_c[k + 1] - cum_c[i02]) / (k + 1 - i02)
        ref_n = (cum_n[b] - cum_n[a]) / (b - a) if b > a else 0.0
        n05 = (cum_n[k + 1] - cum_n[i05]) / (k + 1 - i05)
        X[k] = [
            pres02, pres05, pres10, tsince, _clip(h_last, 0, 3), _clip(h_min, 0, 3),
            _clip(asp_last, -2, 2), _clip(vy_c, -5, 5), _clip(vy_t, -5, 5),
            _clip(area_last, -3, 3), conf02, conf02 - ref_conf, max(faint[i02:k + 1]),
            _clip(n05 - ref_n, -3, 3), board_d, math.log(ref_h), ref_ok,
        ]
        if last >= 0:
            S[k] = [
                float(pres[k]), _clip(h_last, 0, 3), _clip(asp_last, -2, 2),
                _clip((cy[last] - ref_cy) / ref_h, -3, 3), _clip((top[last] - ref_top) / ref_h, -3, 3),
                conf[k], faint[k], board_near[k],
            ]
        else:
            S[k] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return X, S


def frame_labels(seg: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(in_eval, in_riding, y) per frame. y: 1 positive, 0 negative, -1 ignored in training.

    Evaluation region: labeled riding plus [fall, fall + 3 s] for every fall.
    Positive: [fall - 0.1, fall + 1.5]. Negative: riding with no fall in [t - 3, t + 0.5].
    Frames of an end-of-pass fade are removed afterwards by apply_cut, so they are never
    positives, negatives or scored.
    """
    riding = np.zeros(len(t), bool)
    for a, b in seg["riding"]:
        riding |= (t >= a) & (t <= b)
    ev = riding.copy()
    y = np.where(riding, 0, -1)
    for f in seg["falls"]:
        ev |= (t >= f["t"]) & (t <= f["t"] + 3.0)
        y[(t >= f["t"] - 0.5) & (t <= f["t"] + 3.0)] = -1
    for f in seg["falls"]:
        y[(t >= f["t"] - 0.1) & (t <= f["t"] + 1.5)] = 1
    y[~ev] = -1
    return ev, riding, y


def seq_index(t: np.ndarray) -> np.ndarray:
    """For each frame k, indices of the SEQ_LEN frames at a 15 Hz causal grid ending at k
    (the latest frame at or before each grid time, clamped to 0)."""
    grid = t[:, None] - (np.arange(SEQ_LEN)[::-1] / SEQ_HZ)[None, :]
    idx = np.searchsorted(t, grid + 1e-9, side="right") - 1
    return np.clip(idx, 0, None)


def build(set_name: str, base: str, cache_tag: str = TAG) -> list[dict]:
    """Per-segment records for one tuning set, built from a saved run."""
    _guard(set_name)
    ds, mode = SETS[set_name]
    run_dir = ROOT / f"runs/eval/{base}-{set_name}"
    results = {r["seg_id"]: r for r in json.loads((run_dir / "results.json").read_text())["results"]}
    videos = json.loads((ROOT / "runs/cache/_videos.json").read_text())
    riders = rider_groups()
    cache_cache: dict[str, list] = {}
    out = []
    for seg in load_segments(ds):
        seg.setdefault("dataset", ds)
        if not scorable(seg) or seg["seg_id"] not in results:
            continue
        tr_path = run_dir / "traces" / f"{seg['seg_id']}.json"
        trace = json.loads(tr_path.read_text())
        info = videos[seg["clip_id"]]
        fps = float(info["fps"])
        bad = max(abs(r["t"] - k / fps) for k, r in enumerate(trace))
        if bad > 1e-6:
            raise SystemExit(f"{seg['seg_id']}: trace t is not (frame - f0) / fps (off by {bad})")
        if seg["clip_id"] not in cache_cache:
            cache_cache = {seg["clip_id"]: json.loads(
                (ROOT / f"runs/cache/{cache_tag}/{seg['clip_id']}.json").read_text())["frames"]}
        pf = per_frame(trace, cache_cache[seg["clip_id"]], seg["f0"], float(info["height"]))
        X, S = window_features(pf)
        ev, riding, y = frame_labels(seg, pf["t"])
        events = results[seg["seg_id"]]["events"]
        out.append(dict(
            set=set_name, seg_id=seg["seg_id"], clip_id=seg["clip_id"], dataset=ds,
            group=group_of(seg, riders), warm=bool(results[seg["seg_id"]].get("warm")),
            fps=fps, t=pf["t"], X=X.astype(np.float32), S=S.astype(np.float32),
            h=(pf["box"][:, 3] - pf["box"][:, 1]).astype(np.float32),  # nan when absent
            pres=pf["pres"], in_eval=ev, riding=riding, y=y.astype(np.int8),
            # the hand machine is armed (RIDING) going into frame k: state after frame k - 1
            armed=np.concatenate([[False], np.array([r["state"] == "riding" for r in trace[:-1]])]),
            seg=dict(seg_id=seg["seg_id"], riding=seg["riding"], falls=seg["falls"],
                     end=(seg["f1"] - seg["f0"]) / seg["fps"], f0=seg["f0"], f1=seg["f1"],
                     fps=seg["fps"]),
            hand_susp=[e["t"] for e in events if e["kind"] == "fall_suspected"],
            hand_alert=[e["t"] for e in events if e["kind"] == "rider_down"],
        ))
    return out


PER_FRAME = ("t", "X", "S", "h", "pres", "in_eval", "riding", "y", "armed")


def apply_cut(rec: dict, cut_t: float) -> dict:
    """The record as if the segment ended at cut_t (an editor's fade starts just after it).
    Per-frame arrays keep frames with t <= cut_t, riding intervals are clipped, the hand
    rule's events after the cut are dropped and seg["end"] becomes cut_t. Falls are kept, so
    footage after a fall (seg["end"] - fall t) can be negative. Features are causal, so the
    frames that remain are unchanged."""
    if cut_t >= rec["seg"]["end"] - 1e-9:
        return rec
    n = int(np.searchsorted(rec["t"], cut_t + 1e-9, side="right"))
    out = dict(rec)
    for k in PER_FRAME:
        out[k] = rec[k][:n]
    seg = dict(rec["seg"])
    seg["riding"] = [[a, min(b, cut_t)] for a, b in seg["riding"] if a < cut_t]
    seg["end"] = cut_t
    seg["uncut_end"] = rec["seg"]["end"]
    out["seg"] = seg
    out["hand_susp"] = [x for x in rec["hand_susp"] if x <= cut_t]
    out["hand_alert"] = [x for x in rec["hand_alert"] if x <= cut_t]
    return out
