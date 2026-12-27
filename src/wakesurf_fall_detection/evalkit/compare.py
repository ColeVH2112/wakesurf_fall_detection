"""`evalkit compare RUN_A RUN_B`: which falls one run catches that the other misses.

Both runs are rescored from their results.json against the same labels, then
paired fall by fall. Three outcomes are compared, each with an exact McNemar
test on the discordant falls (with a few dozen falls, a 2-fall difference is
noise, and this says so):
    warned   any warning (suspicion or alert) within [fall - 0.3, fall + 3.0 s]
    trigger  TRIGGER layer hit, on falls both runs could score
    alert    ALERT layer hit (TP), on falls both runs could score
False alarms and spurious suspicions are compared per segment.
"""

from __future__ import annotations

import json
from pathlib import Path

from .datasets import load_segments, repo_root
from .runner import run_dir, run_min_alert_delay_s
from .scoring import score
from .stats import mcnemar_exact


def _load(
    name: str, segs: list[dict] | None = None, root: Path | None = None
) -> tuple[dict, dict, list[dict]]:
    out = run_dir(name, root)
    run = json.loads((out / "results.json").read_text())
    meta = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    if segs is None:
        files = [str((root or repo_root()) / d) for d in meta.get("datasets") or []] or None
        segs, _ = load_segments(files, root)
    summary, rows = score(run, segs, min_alert_delay_s=run_min_alert_delay_s(meta))
    return meta, {"summary": summary, "rows": rows}, segs


def _falls(rows: list[dict]) -> dict[tuple, dict]:
    """(seg, t, type) -> outcomes of that fall."""
    out: dict[tuple, dict] = {}
    for r in rows:
        layered = {f["t"]: f for f in r["falls"]}
        for e in r["events"]:
            f = layered.get(e["t"]) if e["type"] == "wipeout" else None
            trig_ok = f is not None and f["pre_ok"] and f["post"] >= 1.0
            out[(r["seg"], e["t"], e["type"])] = {
                "warned": e["warned"],
                "latency": e["warning_latency_s"],
                "trigger": (f["first_suspicion"] is not None) if trig_ok else None,
                "alert": {"TP": True, "FN": False}.get(f["status"]) if f is not None else None,
            }
    return out


def compare_runs(
    run_a: str, run_b: str, show_all: bool = False, root: Path | None = None
) -> str:
    meta_a, a, segs = _load(run_a, root=root)
    meta_b, b, _ = _load(run_b, segs, root)  # same labels for both sides
    fa, fb = _falls(a["rows"]), _falls(b["rows"])
    keys = sorted(set(fa) & set(fb))
    lines = [f"A = {run_a} ({meta_a.get('mode')}, {meta_a.get('decision_logic')})",
             f"B = {run_b} ({meta_b.get('mode')}, {meta_b.get('decision_logic')})",
             f"{len(keys)} labeled falls paired", ""]
    lines.append(f"{'segment':34s} {'t':>6s} {'type':8s}  {'warned A/B':11s} {'lat A/B':13s} "
                 f"{'trigger':9s} {'alert':9s} change")

    def yn(v) -> str:
        return "-" if v is None else ("y" if v else "n")

    stats = {k: [0, 0, 0, 0] for k in ("warned", "trigger", "alert")}  # both, A only, B only, none
    for k in keys:
        x, y = fa[k], fb[k]
        changes = []
        for out in stats:
            if x[out] is None or y[out] is None:
                continue
            idx = 0 if x[out] and y[out] else 1 if x[out] else 2 if y[out] else 3
            stats[out][idx] += 1
            if idx == 1:
                changes.append(f"{out} lost")
            elif idx == 2:
                changes.append(f"{out} gained")
        if changes or show_all:
            lat = f"{x['latency']}/{y['latency']}"
            lines.append(
                f"{k[0][:34]:34s} {k[1]:6.2f} {k[2]:8s}  {yn(x['warned'])}/{yn(y['warned']):9s} "
                f"{lat:13s} {yn(x['trigger'])}/{yn(y['trigger']):7s} "
                f"{yn(x['alert'])}/{yn(y['alert']):7s} {', '.join(changes) or '='}"
            )
    lines.append("")
    for out, (both, a_only, b_only, none) in stats.items():
        n = both + a_only + b_only + none
        lines.append(
            f"{out:8s} A {both + a_only}/{n}  B {both + b_only}/{n}  "
            f"B gained {b_only}, lost {a_only}  exact McNemar p = {mcnemar_exact(a_only, b_only):.3g}"
        )
    sa, sb = a["summary"], b["summary"]
    lines.append(
        f"false alarms A {sa['false_alarms']}  B {sb['false_alarms']}   "
        f"spurious suspicions A {sa['spurious_suspicions']}  B {sb['spurious_suspicions']}"
    )
    ra = {r["seg"]: r for r in a["rows"]}
    for r in b["rows"]:
        q = ra.get(r["seg"])
        if q is None:
            continue
        if len(q["false_alarms"]) != len(r["false_alarms"]):
            lines.append(f"  false alarms {r['seg']}: A {q['false_alarms']}  B {r['false_alarms']}")
    return "\n".join(lines)
