"""Learned fall trigger on the locked rider's box track, compared with the hand rule.

Run from the repo root with the project venv (no GPU, no evalkit runs: everything is read
from the saved baseline runs runs/eval/r3x-base-<set>/, the detection cache and, for the fade
cut, the raw videos):

  PY=.venv/bin/python
  $PY scripts/eval/learned_trigger.py build            # features -> runs/learned/data.pkl (~15 s)
  $PY scripts/eval/learned_trigger.py fades            # end-of-pass fades -> runs/learned/fades.json (~30 s)
  $PY scripts/eval/learned_trigger.py check            # my scorer vs scored.json, per set (uncut)
  $PY scripts/eval/learned_trigger.py cv --model lr    # LOGO + transfer tests (~15 s with 8 jobs)
                                                       #   -> runs/learned/cv_lr.json, report_lr.json
  $PY scripts/eval/learned_trigger.py cv --model mlp --jobs 6   # same for the MLP (slower)
  $PY scripts/eval/learned_trigger.py cv --model gru --jobs 6   # same for the GRU
  $PY scripts/eval/learned_trigger.py report --model lr         # reprint a finished cv
  $PY scripts/eval/learned_trigger.py train --model lr # fit on all tuning data -> runs/learned/model_lr.pt
  $PY scripts/eval/learned_trigger.py score --model lr --base r3x-base [--sets ...] [--thr X]
                                                       # apply a trained model to saved traces

Options: --base NAME (saved run prefix, default r3x-base; a run must have traces), --sets
clipsw,clipsc,cwsa,cwsa2dev,streamsdev, --jobs N (cv worker processes), --seed N (inner fold
assignment and torch init), --suffix S (output name suffix), --drop f1,f2 (zero these features,
an ablation), --no-cut (keep fade frames; only for comparison with the first run). The sealed
sets (cwsa2test, streamstest) are refused by name.

Fade cut (learned_fades.py): competition passes end with an editor's fade to black, often less
than a second after a fall. Every command except check scores and trains on each segment only
up to just before its fade, so neither the learned score nor the hand rule gets credit for
frames a boat camera never produces. "post" is the footage left after a fall once cut.

The report compares, scored with the evalkit's windows (learned_eval.py):
  hand                    the saved run's fall_suspected events
  learned                 the learned score with its own presence arming (threshold thr_alone)
  learned_gated           the learned score, fired only while the hand machine is armed (RIDING)
  hand_or_learned_gated   the plug-in: the hand rule plus the gated learned trigger
                          (threshold thr_combo, the headline)
and, as baselines, the plain absence rule re-implemented on the same traces under the same
armings (time since the last present frame >= v, which is the dwell machine's vanish_s plus
one frame).

Folds: leave one group out. A group is the clip source (clips), the rider (cwsa and cwsa2dev,
from data/cwsa/cwsa2_split.csv and the pass titles in data/cwsa/channel_videos.csv) or the
stream window (streamsdev). Transfer tests: train without streamsdev and test on it, train
without clips and test on clips. Warm clip traces are used for training, cold ones only for
testing. Each fold picks two thresholds from its own training groups (inner grouped 5-fold
out-of-fold scores), never from the held-out group:
  thr_combo  scanning down from a high threshold, the lowest one at which hand OR gated learned
             still has no more false triggers during riding than the hand rule alone
  thr_alone  the lowest threshold at which the learned score alone, with its own arming, has a
             false-trigger rate per riding minute at or below the hand rule's
Hyperparameters are fixed in learned_models.py and never tuned.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import learned_data as D  # noqa: E402
import learned_eval as E  # noqa: E402
import learned_fades as FD  # noqa: E402
import learned_models as M  # noqa: E402

OUT = D.ROOT / "runs/learned"
EVAL_SETS = ["clipsw", "clipsc", "cwsa", "cwsa2dev", "streamsdev"]
POOLED = ["clipsw", "cwsa", "cwsa2dev", "streamsdev"]  # each fall once
TRAIN_SETS = ["clipsw", "cwsa", "cwsa2dev", "streamsdev"]
INNER_K = 5
COMBO_LOGITS = np.arange(24.0, -4.01, -0.25)
NEVER = 1.01  # a threshold no probability reaches


def load(path: Path | None = None, cut: bool = True, drop: tuple = ()) -> list[dict]:
    recs = pickle.loads((path or OUT / "data.pkl").read_bytes())
    if cut:
        fades = json.loads((OUT / "fades.json").read_text())
        recs = [D.apply_cut(r, FD.cut_for(key(r), fades[key(r)])) if key(r) in fades else r
                for r in recs]
    for f in drop:
        j = D.FEATURES.index(f)
        for r in recs:
            r["X"] = r["X"].copy()
            r["X"][:, j] = 0.0
    return recs


def cmd_build(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in a.sets.split(","):
        t0 = time.time()
        r = D.build(s, a.base)
        recs += r
        print(f"{s:10s} {len(r):4d} segments  {sum(len(x['t']) for x in r):7d} frames  "
              f"{time.time() - t0:.1f}s")
    (OUT / "data.pkl").write_bytes(pickle.dumps(recs))
    print(f"wrote {OUT / 'data.pkl'}")


def cmd_fades(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fades = FD.compute(a.jobs)
    (OUT / "fades.json").write_text(json.dumps(fades))
    for s in ("clipsw", "cwsa", "cwsa2dev"):
        v = {k: x for k, x in fades.items() if k.startswith(s + "/")}
        cut = [k for k, x in v.items() if FD.cut_for(k, x) < x["end"] - 1e-9]
        lost = sum(x["end"] - FD.cut_for(k, x) for k, x in v.items())
        print(f"{s:10s} {len(v):3d} segments, {len(cut):3d} cut at a fade, {lost:6.1f} s removed")
    print(f"wrote {OUT / 'fades.json'}")


def score_events(recs: list[dict], trig_of, wipe_only=False) -> list[dict]:
    return [E.score_segment(r["seg"], trig_of(r), wipe_only) for r in recs]


def cmd_check(a) -> None:
    recs = load(cut=False)
    ok = True
    for s in EVAL_SETS:
        rs = [r for r in recs if r["set"] == s]
        sc = json.loads((D.ROOT / f"runs/eval/{a.base}-{s}/scored.json").read_text())["summary"]
        warn = E.summarize(score_events(rs, lambda r: sorted(r["hand_susp"] + r["hand_alert"])))
        spur = sum(len(x["false"]) for x in score_events(rs, lambda r: r["hand_susp"], True))
        susp = E.summarize(score_events(rs, lambda r: r["hand_susp"]))
        mine = (f"{warn['hit3']}/{warn['n']}", spur, f"{susp['hit1']}/{susp['n']}")
        theirs = (sc["ANY_WARNING_recall"], sc["spurious_suspicions"],
                  sc["suspicion_within_1s_all_falls"])
        flag = "OK " if mine == theirs else "BAD"
        ok &= mine == theirs
        print(f"{flag} {s:10s} any_warning {mine[0]:>6s} vs {theirs[0]:>6s}   "
              f"spurious {mine[1]:3d} vs {theirs[1]:3d}   susp<=1s {mine[2]:>6s} vs {theirs[2]:>6s}")
    print("scorer matches scored.json" if ok else "SCORER MISMATCH")


# ----------------------------------------------------------------------------- cross-validation


def hand_rate(recs: list[dict]) -> float:
    s = E.summarize(score_events(recs, lambda r: r["hand_susp"]))
    return s["false_per_min"] or 0.0


def key(r: dict) -> str:
    return f"{r['set']}/{r['seg_id']}"


def thr_alone(recs: list[dict], scores: dict, target: float) -> float:
    """Lowest threshold whose own-arming false-trigger rate on `recs` is <= target (bisection
    in logit space, so saturated MLP and GRU scores near 1 are still resolved)."""
    lo, hi = -10.0, 30.0
    for _ in range(24):
        mid = (lo + hi) / 2
        thr = float(1 / (1 + np.exp(-mid)))
        s = E.summarize(score_events(
            recs, lambda r: E.triggers(r["t"], scores[key(r)], r["pres"], thr, r["warm"])))
        if s["false_per_min"] <= target:
            hi = mid
        else:
            lo = mid
    return float(1 / (1 + np.exp(-hi)))


def combo_false(recs: list[dict], scores: dict, thr: float) -> int:
    return sum(len(x["false"]) for x in score_events(recs, lambda r: E.merge(
        r["hand_susp"], E.triggers(r["t"], scores[key(r)], r["pres"], thr, r["warm"], r["armed"]))))


def thr_combo(recs: list[dict], scores: dict) -> float:
    """Scanning down a logit grid, the last threshold before hand OR gated learned first has
    more false triggers during riding on `recs` than the hand rule alone."""
    base = sum(len(x["false"]) for x in score_events(recs, lambda r: r["hand_susp"]))
    best = NEVER
    for x in COMBO_LOGITS:
        thr = float(1 / (1 + np.exp(-x)))
        if combo_false(recs, scores, thr) > base:
            break
        best = thr
    return best


def inner_thresholds(model: str, train: list[dict], target: float, seed: int) -> tuple:
    groups = sorted({r["group"] for r in train})
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(groups))
    folds = [set(order[i::INNER_K]) for i in range(INNER_K)]
    oof = {}
    for fset in folds:
        tr = [r for r in train if r["group"] not in fset]
        te = [r for r in train if r["group"] in fset]
        if not te or not tr:
            continue
        m = M.fit(model, tr, seed=seed)
        for r in te:
            oof[key(r)] = M.predict(m, r)
    return thr_alone(train, oof, target), thr_combo(train, oof)


def run_fold(model: str, train: list[dict], test: list[dict], seed: int) -> dict:
    target = hand_rate(train)
    ta, tc = inner_thresholds(model, train, target, seed)
    m = M.fit(model, train, seed=seed)
    return dict(thr=ta, thr_combo=tc, target=target, scores={key(r): M.predict(m, r) for r in test})


_RECS: list[dict] = []


def _fold_job(job: tuple) -> tuple:
    """One outer fold, run in a worker process (records come from the forked parent)."""
    import torch
    torch.set_num_threads(1)
    model, seed, kind, held = job
    train_pool = [r for r in _RECS if r["set"] in TRAIN_SETS]
    if kind == "group":
        train = [r for r in train_pool if r["group"] != held]
        test = [r for r in _RECS if r["group"] == held]  # includes cold clip traces
    else:
        train = [r for r in train_pool if r["set"] not in held]
        test = [r for r in _RECS if r["set"] in held]
    return job, run_fold(model, train, test, seed=seed)


def _drop(a) -> tuple:
    return tuple(f for f in a.drop.split(",") if f) if a.drop else ()


def cmd_cv(a) -> None:
    global _RECS
    import multiprocessing as mp
    recs = _RECS = load(cut=not a.no_cut, drop=_drop(a))
    groups = sorted({r["group"] for r in recs if r["set"] in TRAIN_SETS})
    jobs = [(a.model, a.seed, "group", g) for g in groups]
    jobs += [(a.model, a.seed, "transfer:streams", ("streamsdev",)),
             (a.model, a.seed, "transfer:clips", ("clipsw", "clipsc"))]
    t0 = time.time()
    oof_scores, oof_thr, oof_thr_c, transfer = {}, {}, {}, {}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for i, (job, res) in enumerate(pool.imap_unordered(_fold_job, jobs)):
            if job[2] == "group":
                oof_scores.update(res["scores"])
                for k in res["scores"]:
                    oof_thr[k] = res["thr"]
                    oof_thr_c[k] = res["thr_combo"]
            else:
                transfer[job[2].split(":")[1]] = res
            print(f"[{i + 1}/{len(jobs)}] {job[2]} {str(job[3]):40s} thr_alone {res['thr']:.4f} "
                  f"thr_combo {res['thr_combo']:.5f} (train hand rate {res['target']:.3f}/min)  "
                  f"{time.time() - t0:.0f}s", flush=True)
    out = dict(model=a.model, seed=a.seed, name=a.model + a.suffix, cut=not a.no_cut,
               drop=list(_drop(a)),
               oof={k: v.tolist() for k, v in oof_scores.items()}, thr=oof_thr, thr_combo=oof_thr_c,
               transfer={k: dict(thr=v["thr"], thr_combo=v["thr_combo"], target=v["target"],
                                 scores={kk: vv.tolist() for kk, vv in v["scores"].items()})
                         for k, v in transfer.items()})
    path = OUT / f"cv_{a.model}{a.suffix}.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}")
    report(recs, out)


# ----------------------------------------------------------------------------- reporting


def paired(base: list[dict], other: list[dict], kind: str, min_post: float | None = None):
    """Falls `other` catches and `base` misses (gained), and the reverse (lost)."""
    gained, lost = [], []
    for b, o in zip(base, other):
        for fb, fo in zip(b["falls"], o["falls"]):
            if min_post is not None and fb["post"] < min_post - 1e-9:
                continue
            tag = (fb["seg_id"], fb["t"], fb["type"], fb["post"])
            if fo[kind] and not fb[kind]:
                gained.append(tag)
            if fb[kind] and not fo[kind]:
                lost.append(tag)
    return gained, lost


def absence(r: dict, v: float) -> np.ndarray:
    """Score of the plain absence rule: 1 once the rider box has been gone v seconds."""
    return (r["X"][:, D.FEATURES.index("tsince")] >= v - 1e-6).astype(float)


SUBSETS = ((None, "all falls"), (1.0, "falls with >= 1 s footage after"),
           (2.0, "falls with >= 2 s footage after"))


def summ_all(per_seg: list[dict]) -> dict:
    return {str(p): E.summarize(per_seg, p) for p, _ in SUBSETS}


def fmt_all(name: str, s: dict) -> str:
    a, b, c = s["None"], s["1.0"], s["2.0"]
    return (f"{name:34s} all 1s {a['hit1']:3d}/{a['n']:<3d} 3s {a['hit3']:3d}  | post>=1 1s "
            f"{b['hit1']:3d}/{b['n']:<3d} 3s {b['hit3']:3d}  | post>=2 1s {c['hit1']:3d}/{c['n']:<3d} "
            f"3s {c['hit3']:3d}  | lat {str(a['lat_med']):5s}/{str(a['lat_p90']):5s} "
            f"FT {a['false']:3d} ({a['false_per_min']:.3f}/min)")


def report(recs: list[dict], cv: dict) -> dict:
    """Headline: the plug-in (hand OR gated learned) at the per-fold thr_combo. The learned
    score alone uses the per-fold thr_alone. Everything is scored on fade-cut segments."""
    oof = {k: np.asarray(v) for k, v in cv["oof"].items()}
    thr, thr_c = cv["thr"], cv.get("thr_combo", cv["thr"])
    rep: dict = dict(model=cv["model"], cut=cv.get("cut", False), drop=cv.get("drop", []),
                     tables={}, baselines={}, curve=[], paired={}, latency={}, stays_boxed=[],
                     false_detail={}, outside={}, transfer={})

    def learned(r, t=None):
        return E.triggers(r["t"], oof[key(r)], r["pres"], thr[key(r)] if t is None else t, r["warm"])

    def gated(r, t=None):
        return E.triggers(r["t"], oof[key(r)], r["pres"], thr[key(r)] if t is None else t,
                          r["warm"], r["armed"])

    def gated_c(r):
        return gated(r, thr_c[key(r)])

    def both(r, t=None):
        return E.merge(r["hand_susp"], gated(r, thr_c[key(r)] if t is None else t))

    def both_alone_thr(r):
        return E.merge(r["hand_susp"], gated(r))

    def hand(r):
        return r["hand_susp"]

    variants = (("hand", hand), ("learned", learned), ("learned_gated", gated),
                ("hand_or_learned_gated", both), ("hand_or_learned_gated@thr_alone", both_alone_thr))
    print(f"\n=== model {cv['model']} (fade cut {rep['cut']}, dropped {rep['drop']}) ===")
    print("per-fold thresholds from training folds: thr_combo for hand_or_learned_gated, "
          "thr_alone for the others")
    for sets, label in ((POOLED, "pooled"), (["clipsw"], "clipsw"), (["clipsc"], "clipsc"),
                        (["cwsa"], "cwsa"), (["cwsa2dev"], "cwsa2dev"), (["streamsdev"], "streamsdev")):
        rs = [r for r in recs if r["set"] in sets]
        row = {n: summ_all(score_events(rs, f)) for n, f in variants}
        rep["tables"][label] = row
        print(f"-- {label} {'(clips warm + cwsa + cwsa2dev + streamsdev, each fall once)' if label == 'pooled' else ''}")
        for n, sm in row.items():
            print(fmt_all(n, sm))

    rs = [r for r in recs if r["set"] in POOLED]
    h = score_events(rs, hand)
    print("\n-- pooled baselines: the plain absence rule on the same traces")
    for v in (0.1, 0.13, 0.2, 0.27, 0.33):
        ev = score_events(rs, lambda r: E.triggers(r["t"], absence(r, v), r["pres"], 0.5, r["warm"]))
        rep["baselines"][f"absent_{v}"] = summ_all(ev)
        print(fmt_all(f"absent >= {v} s (own arming)", rep["baselines"][f"absent_{v}"]))
        if v == 0.27:
            for kind, mp_ in (("hit1", 1.0), ("hit3", 2.0)):
                g, l = paired(h, ev, kind, mp_)
                rep["baselines"][f"absent_{v}.paired.{kind}"] = dict(gained=g, lost=l,
                                                                    p=E.mcnemar(len(g), len(l)))
                print(f"   vs hand {kind} (post>={mp_}): gained {len(g)} lost {len(l)} "
                      f"p={E.mcnemar(len(g), len(l))}  gained {g}  lost {l}")
    for v in (0.06, 0.1, 0.13, 0.2):
        sm = summ_all(score_events(rs, lambda r: E.merge(
            r["hand_susp"], E.triggers(r["t"], absence(r, v), r["pres"], 0.5, r["warm"], r["armed"]))))
        rep["baselines"][f"hand_or_absent_{v}_gated"] = sm
        print(fmt_all(f"hand OR absent >= {v} s gated", sm))

    print("\n-- pooled operating points (one threshold for every fold, out-of-fold scores: descriptive)")
    for x in (0, 1, 2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 12, 14, 16):
        t = float(1 / (1 + np.exp(-x)))
        rep["curve"].append(dict(
            logit=x, thr=t, learned=summ_all(score_events(rs, lambda r: learned(r, t))),
            hand_or_learned_gated=summ_all(score_events(rs, lambda r: both(r, t)))))
    for c in rep["curve"]:
        print(fmt_all(f"learned logit {c['logit']}", c["learned"]))
    for c in rep["curve"]:
        print(fmt_all(f"hand OR gated logit {c['logit']}", c["hand_or_learned_gated"]))

    print("\n-- paired falls against the hand rule, pooled, per-fold thresholds (exact McNemar p)")
    for name, f in variants[1:]:
        o = score_events(rs, f)
        for kind in ("hit1", "hit3"):
            for mp_ in (None, 1.0 if kind == "hit1" else 2.0):
                g, l = paired(h, o, kind, mp_)
                k = f"{name}.{kind}" + ("" if mp_ is None else f".post{mp_}")
                rep["paired"][k] = dict(gained=g, lost=l, p=E.mcnemar(len(g), len(l)))
                print(f"{k}: gained {len(g)} lost {len(l)} p={E.mcnemar(len(g), len(l))}")
                if name.startswith("hand_or"):
                    print(f"    gained {g}\n    lost   {l}")

    # latency: paired over falls both catch within 3 s. Never later by construction (the OR
    # contains every hand trigger), so the size of the gain is what matters.
    o = score_events(rs, both)
    d = []
    for b, c in zip(h, o):
        for fb, fc in zip(b["falls"], c["falls"]):
            if fb["lat"] is not None and fc["lat"] is not None:
                d.append(round(fb["lat"] - fc["lat"], 3))
    d = np.array(d)
    rep["latency"] = dict(n=len(d), earlier=int((d > 1e-6).sum()), same=int((np.abs(d) <= 1e-6).sum()),
                          later=int((d < -1e-6).sum()), median_gain=float(np.median(d)) if len(d) else None,
                          earlier_0_3=int((d >= 0.3 - 1e-6).sum()))
    print(f"\n-- latency, hand OR learned vs hand, paired over {len(d)} falls both catch within 3 s: "
          f"{rep['latency']}")

    print("\n-- stays-boxed falls (post = footage left after the fall once cut)")
    for sid, ft in E.STAYS_BOXED:
        r = next((x for x in rs if x["seg_id"] == sid), None)
        if r is None:
            continue
        hb = E.score_segment(r["seg"], hand(r))
        ob = E.score_segment(r["seg"], both(r))
        fb = next(x for x in hb["falls"] if abs(x["t"] - ft) < 1e-6)
        fo = next(x for x in ob["falls"] if abs(x["t"] - ft) < 1e-6)
        row = dict(seg_id=sid, t=ft, post=fb["post"], hand_lat=fb["lat"], combo_lat=fo["lat"],
                   judgeable=fb["post"] >= 1.0)
        rep["stays_boxed"].append(row)
        print(f"  {row}")

    print("\n-- false triggers during riding, pooled: hand OR learned minus hand, and confirm estimate")
    for name, f in (("hand", hand), ("hand_or_learned_gated", both)):
        rows = []
        for r in rs:
            sc = E.score_segment(r["seg"], f(r))
            for x in sc["false"]:
                rows.append((r["seg_id"], round(x, 2), x in r["hand_susp"]))
        rep["false_detail"][name] = rows
    new = []
    for r in rs:
        sc = E.score_segment(r["seg"], both(r))
        for x in sc["false"]:
            if x not in r["hand_susp"]:
                new.append((r["seg_id"], round(x, 2), E.confirms(r, x),
                            any(abs(x - y) <= 3.0 for y in r["hand_alert"])))
    rep["false_detail"]["added"] = new
    print(f"  added false triggers (seg, t, would confirm, near a hand rider_down): {new}")

    print("\n-- suspicions added while nobody is riding (outside riding and fall + 3 s, no hand event "
          "within 3 s), per-fold thr_combo and per-fold thr_alone")
    for name, f in (("thr_combo", gated_c), ("thr_alone", gated)):
        rows = []
        for r in recs:
            for x in E.outside_incidents(r, f(r)):
                rows.append((r["set"], r["seg_id"], round(x, 1), E.confirms(r, x)))
        rep["outside"][name] = rows
        print(f"  {name}: {len(rows)} (would confirm {sum(1 for x in rows if x[3])}) {rows}")

    for name, tv in cv.get("transfer", {}).items():
        sc = {k: np.asarray(v) for k, v in tv["scores"].items()}
        sets = ["streamsdev"] if name == "streams" else ["clipsw", "clipsc"]
        tc = tv.get("thr_combo", tv["thr"])
        print(f"\n-- transfer test {name}: thr_alone {tv['thr']:.4f}, thr_combo {tc:.5f} chosen on "
              f"the training sets (hand rate there {tv['target']:.3f}/min)")
        rep["transfer"][name] = dict(thr=tv["thr"], thr_combo=tc, target=tv["target"])

        def lt(r):
            return E.triggers(r["t"], sc[key(r)], r["pres"], tv["thr"], r["warm"])

        def lg(r, t=tv["thr"]):
            return E.triggers(r["t"], sc[key(r)], r["pres"], t, r["warm"], r["armed"])
        tvar = (("hand", hand), ("learned", lt), ("learned_gated", lg),
                ("hand_or_learned_gated", lambda r: E.merge(r["hand_susp"], lg(r, tc))),
                ("hand_or_learned_gated@thr_alone", lambda r: E.merge(r["hand_susp"], lg(r))))
        for s in sets:
            rr = [r for r in recs if r["set"] == s]
            row = {n: summ_all(score_events(rr, f)) for n, f in tvar}
            rep["transfer"][name][s] = row
            for n, sm in row.items():
                print(fmt_all(f"{s} {n}", sm))
            hh = score_events(rr, hand)
            for n2, f2 in tvar[1:]:
                for kind, mp_ in (("hit1", 1.0), ("hit3", 2.0)):
                    g, l = paired(hh, score_events(rr, f2), kind, mp_)
                    rep["transfer"][name][s][f"paired.{n2}.{kind}.post{mp_}"] = dict(gained=g, lost=l)
                    print(f"   {n2} {kind} post>={mp_}: gained {len(g)} lost {len(l)} {g if n2 == 'hand_or_learned_gated' else ''}")
            if s == "streamsdev":
                out_rows = [(r["seg_id"], round(x, 1), E.confirms(r, x))
                            for r in rr for x in E.outside_incidents(r, lg(r, tc))]
                rep["transfer"][name]["outside_thr_combo"] = out_rows
                print(f"   added suspicions outside riding at thr_combo: {len(out_rows)} {out_rows}")
    path = OUT / f"report_{cv.get('name', cv['model'])}.json"
    path.write_text(json.dumps(rep, indent=1))
    print(f"wrote {path}")
    return rep


def cmd_report(a) -> None:
    cv = json.loads((OUT / f"cv_{a.model}{a.suffix}.json").read_text())
    report(load(cut=cv.get("cut", False), drop=tuple(cv.get("drop", []))), cv)


def cmd_train(a) -> None:
    recs = [r for r in load(cut=not a.no_cut, drop=_drop(a)) if r["set"] in TRAIN_SETS]
    target = hand_rate(recs)
    ta, tc = inner_thresholds(a.model, recs, target, a.seed)
    m = M.fit(a.model, recs, seed=a.seed)
    path = OUT / f"model_{a.model}{a.suffix}.pt"
    M.save(m, path, extra=dict(threshold=tc, threshold_alone=ta, hand_rate_per_min=target,
                               features=D.FEATURES, seq_inputs=D.SEQ_INPUTS, dropped=list(_drop(a)),
                               fade_cut=not a.no_cut))
    print(f"threshold (hand OR learned, no added false triggers in training) {tc:.5f}, "
          f"threshold alone {ta:.4f} (hand rate {target:.3f}/min) -> {path}")


def cmd_score(a) -> None:
    m, extra = M.load(OUT / f"model_{a.model}{a.suffix}.pt")
    thr = a.thr if a.thr is not None else extra["threshold"]
    thr_a = a.thr if a.thr is not None else extra.get("threshold_alone", thr)
    fades = json.loads((OUT / "fades.json").read_text()) if not a.no_cut else {}
    drop = tuple(extra.get("dropped", []))
    recs = []
    for s in a.sets.split(","):
        for r in D.build(s, a.base):
            r = D.apply_cut(r, FD.cut_for(key(r), fades[key(r)])) if key(r) in fades else r
            for f in drop:
                r["X"][:, D.FEATURES.index(f)] = 0.0
            recs.append(r)
    for s in a.sets.split(","):
        rs = [r for r in recs if r["set"] == s]

        sc = {key(r): M.predict(m, r) for r in rs}

        def lt(r):
            return E.triggers(r["t"], sc[key(r)], r["pres"], thr_a, r["warm"])

        def lg(r):
            return E.merge(r["hand_susp"], E.triggers(r["t"], sc[key(r)], r["pres"], thr, r["warm"],
                                                      r["armed"]))
        print(f"-- {s} (threshold {thr:.5f}, alone {thr_a:.4f}; in-sample unless the model was "
              f"trained without {s})")
        print(fmt_all("hand", summ_all(score_events(rs, lambda r: r["hand_susp"]))))
        print(fmt_all("learned", summ_all(score_events(rs, lt))))
        print(fmt_all("hand OR learned gated", summ_all(score_events(rs, lg))))
    if m["name"] == "lr":
        w = m["model"].net.weight.detach().numpy()[0]
        print("logistic weights per standard deviation of each feature:")
        for name, wi in sorted(zip(D.FEATURES, w), key=lambda x: -abs(x[1])):
            print(f"  {name:14s} {wi:+.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "fades", "check", "cv", "report", "train", "score"])
    p.add_argument("--model", default="lr", choices=list(M.MODELS))
    p.add_argument("--base", default="r3x-base")
    p.add_argument("--sets", default=",".join(EVAL_SETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--jobs", type=int, default=6, help="worker processes")
    p.add_argument("--suffix", default="", help="cv/report/model file name suffix, e.g. _seed1")
    p.add_argument("--drop", default="", help="comma-separated features to zero (ablation)")
    p.add_argument("--no-cut", action="store_true", help="keep the frames of end-of-pass fades")
    a = p.parse_args()
    for s in a.sets.split(","):
        D._guard(s)
        if s not in D.SETS:
            raise SystemExit(f"unknown set {s}")
    for f in _drop(a):
        if f not in D.FEATURES:
            raise SystemExit(f"unknown feature {f}")
    {"build": cmd_build, "fades": cmd_fades, "check": cmd_check, "cv": cmd_cv, "report": cmd_report,
     "train": cmd_train, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
