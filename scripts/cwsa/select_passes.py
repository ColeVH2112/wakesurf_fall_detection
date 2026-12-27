"""Draw CWSA single-rider passes for labelling, by stratum, reproducibly.

usage: python scripts/cwsa/select_passes.py [--channel data/cwsa/channel_videos.csv] [--eval data/labels/eval/cwsa.segments.json]
                                            [--out data/cwsa/passes.csv] [--seed 20261118]

Strata (the 20 ids already in the eval set are excluded everywhere):
  short_online       the 50 shortest single_pass_online videos of at least 25 s (ties broken by id). Short passes are
                     enriched for falls, because the video cuts shortly after the rider goes down.
  short_continental  the 15 shortest single_pass_2020_continental videos (ties broken by id).
  inperson           20 random single_pass_other videos of 50-150 s (seeded shuffle).
  random_online      35 random single_pass_online videos from what is left after short_online (seeded shuffle).
                     This stratum is an unbiased sample of the remainder and is the one to use for the false-alarm rate.

candidate_lists() returns each stratum's full ordered candidate list. The first N are the selection; when a download
fails, download.py takes the next unused candidate of the same stratum (the next shortest, or the next in the seeded
shuffle), so replacements keep the stratum's definition.

Writes passes.csv with one row per selected pass. Columns filled later by download.py / pass_bounds.py are kept if the
file already exists (rerunning does not wipe download status or bounds).
"""
import argparse, csv, json, os, random

STRATA = [("short_online", 50), ("short_continental", 15), ("inperson", 20), ("random_online", 35)]
COLUMNS = ["id", "stratum", "rank", "duration_s", "year", "skim", "title", "status", "replaces",
           "fps", "n_frames", "width", "height", "f_start", "f_end", "t_start", "t_end", "bounds_flag", "batch"]
DEFAULT_SEED = 20261118


def candidate_lists(channel_csv, eval_json, seed=DEFAULT_SEED):
    rows = list(csv.DictReader(open(channel_csv)))
    held = {s["seg_id"] for s in json.load(open(eval_json))}
    rows = [r for r in rows if r["id"] not in held]
    dur = lambda r: float(r["duration_s"])
    by_id = lambda rs: sorted(rs, key=lambda r: r["id"])

    online = [r for r in rows if r["category"] == "single_pass_online"]
    short_online = sorted((r for r in online if dur(r) >= 25), key=lambda r: (dur(r), r["id"]))
    n_short = dict(STRATA)["short_online"]
    taken = {r["id"] for r in short_online[:n_short]}

    cont = sorted((r for r in rows if r["category"] == "single_pass_2020_continental"), key=lambda r: (dur(r), r["id"]))

    other = by_id([r for r in rows if r["category"] == "single_pass_other" and 50 <= dur(r) <= 150])
    random.Random(f"{seed}-inperson").shuffle(other)

    # Remainder after the short_online selection (not after its reserve): an unbiased sample of the rest of the category.
    rest = by_id([r for r in online if r["id"] not in taken])
    random.Random(f"{seed}-random_online").shuffle(rest)
    # A short_online replacement must not also be a random_online pick: short_online reserve skips ids drawn below.
    n_rand = dict(STRATA)["random_online"]
    rand_ids = {r["id"] for r in rest[:n_rand]}
    short_online = short_online[:n_short] + [r for r in short_online[n_short:] if r["id"] not in rand_ids]

    return {"short_online": short_online, "short_continental": cont, "inperson": other, "random_online": rest}


def read_passes(path):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path)))


def write_passes(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="data/cwsa/channel_videos.csv")
    ap.add_argument("--eval", default="data/labels/eval/cwsa.segments.json")
    ap.add_argument("--out", default="data/cwsa/passes.csv")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args()
    cands = candidate_lists(a.channel, a.eval, a.seed)
    old = {r["id"]: r for r in read_passes(a.out)}
    out = []
    for name, n in STRATA:
        for k, r in enumerate(cands[name][:n]):
            row = dict(old.get(r["id"], {}))
            row.update({"id": r["id"], "stratum": name, "rank": k, "duration_s": r["duration_s"], "year": r["year"],
                        "skim": r["skim"], "title": r["title"]})
            row.setdefault("status", "selected")
            out.append(row)
    # keep replacement rows that download.py appended earlier
    sel = {r["id"] for r in out}
    out += [r for r in old.values() if r["id"] not in sel and r.get("replaces")]
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids)), "duplicate id across strata"
    write_passes(a.out, out)
    for name, n in STRATA:
        rs = [r for r in out if r["stratum"] == name and not r.get("replaces")]
        ds = [float(r["duration_s"]) for r in rs]
        print(f"{name:18s} {len(rs):3d} of {len(cands[name])} candidates, duration {min(ds):.0f}-{max(ds):.0f} s")
    print("wrote", a.out, len(out), "rows")


if __name__ == "__main__":
    main()
