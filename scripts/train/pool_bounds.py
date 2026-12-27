"""Pass bounds for the training pool, computed exactly as scripts/cwsa/pass_bounds.py does, plus the train/val split.

usage: .venv/bin/python scripts/train/pool_bounds.py [--pool data/cwsa/train_pool.csv] [--videos data/raw/cwsa_pool]
                                                     [--info runs/train/pool_info] [--val-frac 0.1] [--seed 20261117]
                                                     [--force]

For every downloaded pool video: profile() / bounds() / outro_cut() from scripts/cwsa/pass_bounds.py give f_start
(first non-black frame) and f_end (exclusive: the hard cut or fade that ends the shot, never after the CWSA outro).
The in-person rule is the same as pass_bounds.py: keep the first shot only when it is >= 30 s and <= 25 s from the
outro; otherwise the video is an edit of several camera angles (multi_shot). Multi-shot edits mix shore, drone and
boat views and have no single end-of-pass time, so they are marked status=unusable here and are not used. Passes whose
shot is shorter than 20 s are also unusable. Everything else becomes status=bounded.
info.json per video goes to <info>/<id>/info.json (same fields as pass_bounds.py).

Split: families (riders sharing a last name, fuzzy; families share boats) are shuffled with --seed and whole families
go to split=val until about --val-frac of the bounded passes are there; the rest are split=train. No rider or last
name is in both splits. The first run that adds this rule copies the earlier rider-only split (ft1, ft2) to split_v1.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import ROOT, CWSA_SCRIPTS, POOL_CSV, POOL_VIDEOS, TRAIN_RUNS, name_key, same_family, read_pool, write_pool  # noqa

sys.path.insert(0, str(CWSA_SCRIPTS))
from pass_bounds import profile, bounds, outro_cut, shots_between, BLACK  # noqa: E402


def bound_one(path, inperson, min_shot=5.0):
    fps, w, h, lum, diffs, white, blue = profile(path)
    n = len(lum)
    f_start, f_end, how, thr, cuts = bounds(fps, lum, diffs, white, blue, min_shot)
    flags = []
    oc = outro_cut(fps, lum, diffs, white, blue, cuts, f_start + int(round(min_shot * fps)))
    if inperson:
        first_s = (f_end - f_start) / fps
        gap_s = ((oc if oc is not None else n) - f_end) / fps
        if not (how != "none" and first_s >= 30 and gap_s <= 25):
            f_end = oc if oc is not None else n
            how = "outro" if oc is not None else "none"
            flags.append("multi_shot")
        elif oc is not None and oc < f_end:
            f_end, how = oc, "outro"
    elif oc is not None:
        if abs(oc - f_end) > fps:
            flags.append("end_check")
        if oc < f_end:
            f_end, how = oc, "outro"
    if how == "none":
        flags.append("no_cut_whole_video")
    else:
        tail = slice(f_end, n)
        if not (white[tail].any() or (blue[tail] >= 0.6).any()):
            flags.append("no_outro")
    if (f_end - f_start) / fps < 20:
        flags.append("short_shot")
    if (n - f_end) / fps > 15:
        flags.append("long_tail")
    if inperson:
        flags.append("inperson")
    info = {"id": path.stem, "path": str(path.resolve()), "fps": fps, "n_frames": n, "duration_s": round(n / fps, 3),
            "width": w, "height": h, "f_start": f_start, "f_end": f_end, "t_start": round(f_start / fps, 3),
            "t_end": round(f_end / fps, 3), "end_by": how, "cut_threshold": round(thr, 3),
            "cuts": [[round(c / fps, 3), round(float(diffs[c]), 3)] for c in cuts],
            "outro_cut_t": None if oc is None else round(oc / fps, 3),
            "shots": shots_between(f_start, f_end, cuts, lum, fps), "bounds_flag": " ".join(flags)}
    return info


def assign_split(rows, val_frac, seed):
    ok = [r for r in rows if r["status"] == "bounded"]
    for r in rows:   # keep the rider-only split that ft1 and ft2 were trained with
        if not r.get("split_v1") and r.get("split"):
            r["split_v1"] = r["split"]
    groups = []
    for r in ok:
        k = name_key(r["rider"])
        g = next((g for g in groups if any(same_family(x, k) for x in g[0])), None)
        if g is None:
            groups.append([[k], [r]])
        else:
            g[0].append(k)
            g[1].append(r)
    random.Random(f"{seed}-split").shuffle(groups)
    n_val, want = 0, round(val_frac * len(ok))
    for k, rs in groups:
        to_val = n_val < want
        for r in rs:
            r["split"] = "val" if to_val else "train"
        n_val += len(rs) if to_val else 0
    for r in rows:
        if r["status"] != "bounded":
            r["split"] = ""
    return n_val, len(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(POOL_CSV))
    ap.add_argument("--videos", default=str(POOL_VIDEOS))
    ap.add_argument("--info", default=str(TRAIN_RUNS / "pool_info"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    rows = read_pool(a.pool)
    for r in rows:
        if r["status"] not in ("downloaded", "bounded", "unusable"):
            continue
        v = Path(a.videos) / f"{r['id']}.mp4"
        if not v.exists():
            continue
        ip = Path(a.info) / r["id"] / "info.json"
        if ip.exists() and not a.force:
            I = json.load(open(ip))
        else:
            I = bound_one(v, r["group"] == "inperson")
            ip.parent.mkdir(parents=True, exist_ok=True)
            json.dump(I, open(ip, "w"), indent=1)
        r.update({"fps": f"{I['fps']:.5f}", "n_frames": I["n_frames"], "width": I["width"], "height": I["height"],
                  "f_start": I["f_start"], "f_end": I["f_end"], "t_start": f"{I['t_start']:.3f}",
                  "t_end": f"{I['t_end']:.3f}", "bounds_flag": I["bounds_flag"]})
        flags = I["bounds_flag"].split()
        r["status"] = "unusable" if ("multi_shot" in flags or "short_shot" in flags) else "bounded"
        print(f"{r['id']:12s} {r['group']:9s} start {I['t_start']:6.2f} end {I['t_end']:7.2f} "
              f"shot {I['t_end'] - I['t_start']:6.1f}s {r['status']:9s} {I['bounds_flag']}", flush=True)
    n_val, n_ok = assign_split(rows, a.val_frac, a.seed)
    write_pool(rows, a.pool)
    print(f"bounded {n_ok}, val {n_val}")


if __name__ == "__main__":
    main()
