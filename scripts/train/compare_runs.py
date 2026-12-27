"""Paired comparison of two evalkit runs (A = baseline, B = candidate), fall by fall and alarm by alarm.

usage: .venv/bin/python scripts/train/compare_runs.py RUN_A RUN_B [--json OUT.json]

Falls (rescored with evalkit's scorer against the same labels, as `evalkit compare` does):
  ANY_WARNING  any suspicion or alert within [fall - 0.3, fall + 3 s], every fall type
  TRIGGER      fall_suspected on wipeouts the TRIGGER layer scores (pre_ok and >= 1 s of footage after)
  ALERT        rider_down on wipeouts whose alert status is TP/FN
  ALERT_ENOUGH alert inside the footage on wipeouts in ALERT_recall_enough_footage (alert_evaluable)
Gained = B hits and A misses. Lost = A hits and B misses. Seg ids and fall times are listed.
False alarms and spurious suspicions are matched by segment and time (within 1.0 s); unmatched ones are listed
as gained (only in B) or lost (only in A), with segment id and time.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from wakesurf_fall_detection.evalkit.compare import _load  # noqa: E402


def falls(rows):
    out = {}
    for r in rows:
        layered = {f["t"]: f for f in r["falls"]}
        for e in r["events"]:
            f = layered.get(e["t"]) if e["type"] == "wipeout" else None
            trig_ok = f is not None and f["pre_ok"] and f["post"] >= 1.0
            out[(r["seg"], e["t"], e["type"])] = {
                "ANY_WARNING": e["warned"],
                "TRIGGER": (f["first_suspicion"] is not None) if trig_ok else None,
                "ALERT": {"TP": True, "FN": False}.get(f["status"]) if f is not None else None,
                "ALERT_ENOUGH": (bool(f["alert_in_footage"]) if f.get("alert_evaluable") else None)
                if f is not None else None,
            }
    return out


def match_times(a, b, tol=1.0):
    a, b = sorted(a), sorted(b)
    used, lost = set(), []
    for t in a:
        j = next((j for j, u in enumerate(b) if j not in used and abs(u - t) <= tol), None)
        if j is None:
            lost.append(t)
        else:
            used.add(j)
    gained = [u for j, u in enumerate(b) if j not in used]
    return gained, lost


def compare(run_a, run_b):
    _, A, segs = _load(run_a)
    _, B, _ = _load(run_b, segs)
    fa, fb = falls(A["rows"]), falls(B["rows"])
    res = {"A": run_a, "B": run_b, "falls": {}, "false_alarms": {"gained": [], "lost": []},
           "spurious_suspicions": {"gained": [], "lost": []}}
    for layer in ("ANY_WARNING", "TRIGGER", "ALERT", "ALERT_ENOUGH"):
        g, l, na, nb, n = [], [], 0, 0, 0
        for k in sorted(set(fa) & set(fb)):
            x, y = fa[k][layer], fb[k][layer]
            if x is None or y is None:
                continue
            n += 1; na += bool(x); nb += bool(y)
            if y and not x:
                g.append([k[0], k[1], k[2]])
            if x and not y:
                l.append([k[0], k[1], k[2]])
        res["falls"][layer] = {"A": f"{na}/{n}", "B": f"{nb}/{n}", "gained": g, "lost": l}
    ra = {r["seg"]: r for r in A["rows"]}
    for r in B["rows"]:
        q = ra.get(r["seg"], {"false_alarms": [], "spurious_suspicions": []})
        for key in ("false_alarms", "spurious_suspicions"):
            g, l = match_times(q[key], r[key])
            res[key]["gained"] += [[r["seg"], t] for t in g]
            res[key]["lost"] += [[r["seg"], t] for t in l]
    for key, s in (("false_alarms", "false_alarms"), ("spurious_suspicions", "spurious_suspicions")):
        res[key]["A"], res[key]["B"] = A["summary"][s], B["summary"][s]
    for k in ("ANY_WARNING_recall", "TRIGGER_recall", "ALERT_recall", "ALERT_recall_enough_footage"):
        res.setdefault("summary", {})[k] = [A["summary"].get(k), B["summary"].get(k)]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = compare(a.run_a, a.run_b)
    print(f"A = {a.run_a}   B = {a.run_b}")
    for k, v in res["summary"].items():
        print(f"  {k:30s} A {v[0]}  B {v[1]}")
    for layer, v in res["falls"].items():
        print(f"  {layer:12s} A {v['A']}  B {v['B']}  gained {v['gained']}  lost {v['lost']}")
    for key in ("false_alarms", "spurious_suspicions"):
        v = res[key]
        print(f"  {key:20s} A {v['A']}  B {v['B']}  gained {v['gained']}  lost {v['lost']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
