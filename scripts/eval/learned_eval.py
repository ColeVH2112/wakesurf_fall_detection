"""Turn per-frame scores into trigger events and score events with the evalkit's windows.

Trigger rule (fixed before any testing):
  armed    the rider box has been present continuously for ARM_S (WARM_ARM_S for the first
           arming of a warm-started shot), the same arming the dwell machine uses
  fire     first frame with score >= threshold while armed; the machine then disarms
  re-arm   presence for ARM_S again AND the score back below the threshold

Scoring, same windows as evalkit/scoring.py:
  hit within 1 s   a trigger in [fall - 0.3, fall + 1.0]
  hit within 3 s   a trigger in [fall - 0.3, fall + 3.0]
  latency          first trigger in [fall - 0.3, fall + 3.0] minus the fall time
  false trigger    a trigger inside labeled riding with no fall (any type) in [trig - 1.0, trig + 0.3]
                   (evalkit's spurious_suspicions uses wipeouts only; `wipe_only=True` reproduces it)
  post             footage left after the fall (segment end, after any fade cut, minus fall t);
                   summarize(min_post=...) keeps only falls with at least that much
"""

from __future__ import annotations

import math

import numpy as np

ARM_S, WARM_ARM_S = 0.8, 0.3
SLACK, W1, W3 = 0.3, 1.0, 3.0
MERGE_S = 1.0  # OR combination: a trigger this soon after a kept one is the same incident

STAYS_BOXED = [
    ("hX2l1b8aKio", 29.2), ("m1tMNU1tzPA-Scene-016", 1.83), ("Y2U67q9yqdg-Scene-011", 5.35),
    ("yVlVyPybSTI", 56.88), ("_6MlQ60VOR8", 46.98),
]


def triggers(t: np.ndarray, score: np.ndarray, pres: np.ndarray, thr: float, warm: bool,
             gate: np.ndarray | None = None) -> list[float]:
    """Trigger times. With `gate` (the hand machine's armed state per frame) the presence
    arming above is replaced by: fire only where the gate is open, and only once per
    excursion of the score above the threshold."""
    if gate is not None:
        # one trigger per run of score >= thr: its first frame with the gate open
        above = np.asarray(score) >= thr
        if not above.any():
            return []
        run = np.cumsum(np.diff(np.concatenate([[False], above]).astype(np.int8)) == 1)
        cand = np.nonzero(above & np.asarray(gate, bool))[0]
        _, first = np.unique(run[cand], return_index=True)
        return [float(t[k]) for k in cand[first]]
    out = []
    armed = False
    first = True
    run_start = None
    for k in range(len(t)):
        if pres[k]:
            if run_start is None:
                run_start = t[k]
        else:
            run_start = None
        if not armed and run_start is not None:
            need = WARM_ARM_S if (warm and first) else ARM_S
            if t[k] - run_start >= need - 1e-9 and score[k] < thr:
                armed = True
                first = False
        if armed and score[k] >= thr:
            out.append(float(t[k]))
            armed = False
            run_start = t[k] if pres[k] else None  # presence is counted again from here
    return out


def merge(*lists: list[float]) -> tuple[list[float], list[float]]:
    """OR of several trigger lists: (plain union, union with triggers less than MERGE_S after a
    kept one dropped). Score hits on the first and false triggers on the second."""
    union = sorted(v for lst in lists for v in lst)
    out: list[float] = []
    for x in union:
        if out and x - out[-1] < MERGE_S:
            continue
        out.append(x)
    return union, out


def score_segment(seg: dict, trig, wipe_only_spurious: bool = False) -> dict:
    """`trig` is a list of trigger times, or a tuple (hit list, false-count list) for the OR
    combination: hits come from the plain union, false triggers from the merged list, so a
    merged-away trigger can never turn a hit into a miss."""
    trig, false_src = trig if isinstance(trig, tuple) else (trig, trig)
    falls = sorted(seg["falls"], key=lambda f: f["t"])
    rows = []
    for f in falls:
        in1 = [x for x in trig if f["t"] - SLACK <= x <= f["t"] + W1]
        in3 = [x for x in trig if f["t"] - SLACK <= x <= f["t"] + W3]
        rows.append(dict(seg_id=seg["seg_id"], t=f["t"], type=f["type"],
                         hit1=bool(in1), hit3=bool(in3),
                         lat=(round(in3[0] - f["t"], 3) if in3 else None),
                         post=round(seg["end"] - f["t"], 3)))
    ref = [f for f in falls if f["type"] == "wipeout"] if wipe_only_spurious else falls
    false = [x for x in false_src
             if any(a <= x <= b for a, b in seg["riding"])
             and not any(f["t"] - SLACK <= x <= f["t"] + W1 for f in ref)]
    riding_s = sum(b - a for a, b in seg["riding"])
    return dict(falls=rows, false=false, riding_s=riding_s)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def summarize(per_seg: list[dict], min_post: float | None = None) -> dict:
    """Totals. With min_post, only falls with at least that much footage after them (after
    any fade cut) count toward recall and latency. False triggers are unaffected."""
    falls = [r for s in per_seg for r in s["falls"]
             if min_post is None or r["post"] >= min_post - 1e-9]
    n = len(falls)
    h1 = sum(r["hit1"] for r in falls)
    h3 = sum(r["hit3"] for r in falls)
    lats = sorted(r["lat"] for r in falls if r["lat"] is not None)
    fa = sum(len(s["false"]) for s in per_seg)
    mins = sum(s["riding_s"] for s in per_seg) / 60
    sb = [r for r in falls if (r["seg_id"], r["t"]) in {(a, b) for a, b in STAYS_BOXED}]
    return dict(
        n=n, hit1=h1, hit3=h3, hit1_ci=wilson(h1, n), hit3_ci=wilson(h3, n),
        lat_med=(round(float(np.median(lats)), 2) if lats else None),
        lat_p90=(round(float(np.percentile(lats, 90)), 2) if lats else None),
        false=fa, riding_min=round(mins, 2),
        false_per_min=(round(fa / mins, 3) if mins else None),
        stays_boxed_hit1=sum(r["hit1"] for r in sb), stays_boxed_hit3=sum(r["hit3"] for r in sb),
        stays_boxed_n=len(sb),
    )


def fmt(name: str, s: dict) -> str:
    return (f"{name:34s} 1s {s['hit1']:3d}/{s['n']:<3d} {str(s['hit1_ci']):15s} "
            f"3s {s['hit3']:3d}/{s['n']:<3d} {str(s['hit3_ci']):15s} "
            f"lat {str(s['lat_med']):5s}/{str(s['lat_p90']):5s} "
            f"FT {s['false']:4d} ({s['false_per_min']:.3f}/min) "
            f"boxed {s['stays_boxed_hit1']}/{s['stays_boxed_hit3']} of {s['stays_boxed_n']}")


def mcnemar(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p-value on the discordant pairs (binomial, p = 0.5)."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


# Rough stand-in for the dwell machine's confirm step after a learned suspicion (the shape cues'
# "full" route): rider_down CONFIRM_S after the trigger unless a box at least RETURN_RATIO of the
# reference height (median present height over REF_S before the trigger) has been back for
# RETURN_S by then. The real machine also requires the score to fall back below the threshold,
# which this ignores, so it can only undercount confirmations.
CONFIRM_S, RETURN_RATIO, RETURN_S, REF_S = 0.5, 0.6, 0.3, 1.0


def confirms(rec: dict, trig: float) -> bool | None:
    """True if the suspicion at `trig` would become rider_down, None if footage ends first."""
    t, h = rec["t"], rec["h"]
    pre = h[(t >= trig - REF_S) & (t < trig)]
    pre = pre[~np.isnan(pre)]
    if not len(pre):
        return True
    ref = float(np.median(pre))
    end = trig + CONFIRM_S
    if t[-1] < end - 1e-9:
        return None
    run = None
    for k in range(int(np.searchsorted(t, trig - 1e-9)), len(t)):
        if t[k] > end + 1e-9:
            break
        if not np.isnan(h[k]) and h[k] >= RETURN_RATIO * ref:
            run = t[k] if run is None else run
            if t[k] - run >= RETURN_S - 1e-9:
                return False
        else:
            run = None
    return True


def outside_incidents(rec: dict, trig: list[float], near_s: float = 3.0) -> list[float]:
    """Triggers outside the evaluation region (no labeled riding, not in [fall - 0.3,
    fall + 3]) with no hand fall_suspected or rider_down within near_s: new suspicions the
    trigger adds while nobody is riding."""
    seg = rec["seg"]
    hand = rec["hand_susp"] + rec["hand_alert"]
    out = []
    for x in trig:
        if any(a <= x <= b for a, b in seg["riding"]):
            continue
        if any(f["t"] - SLACK <= x <= f["t"] + W3 for f in seg["falls"]):
            continue
        if any(abs(x - y) <= near_s for y in hand):
            continue
        out.append(x)
    return out
