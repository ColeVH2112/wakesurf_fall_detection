"""Choose the CWSA training pool for pseudo-label fine-tuning: single-rider passes whose riders (and, as far as the
titles allow, boats) appear in no evaluation set.

usage: .venv/bin/python scripts/train/select_pool.py [--n-online 70] [--n-continental 0] [--n-inperson 14]
                                                     [--reserve 30] [--seed 20261117] [--out data/cwsa/train_pool.csv]

Excluded:
  - the 20 held-out passes in data/labels/eval/cwsa.segments.json
  - every row of data/cwsa/passes.csv (the cwsa2 validation set; only its ids and titles are read)
  - the next --reserve candidates of each cwsa2 stratum (scripts/cwsa/select_passes.candidate_lists), so a later
    replacement download in cwsa2 cannot pick a pool rider
  - riders of all of the above, matched on first + last name with accents folded and small misspellings allowed
    (pool_common.same_rider), and any title that mentions an excluded rider's first and last name
  - FAMILIES: any rider sharing an excluded rider's last name. Online passes are filmed from the rider's own boat,
    and families share boats (the eval set has Yoshihiro Saki; the channel also has Junko Saki).
  - in-person EVENTS that appear among the excluded passes (same event = same event boat), and in-person titles with
    no event or year (cannot be checked). Event names are normalized ("Fall Qualifier" = "Arizona Fall Qualifier",
    any "World ..." title = the worlds of that year).
Groups (categories as in scripts/cwsa/select_passes.py):
  online       single_pass_online, 25-120 s       (the 2020/2021 online series: the rider's own boat and camera)
  continental  single_pass_2020_continental, 25-120 s  (default 0: all three 2020 continental events are in cwsa2,
               and whether those riders used their own boats is not known from the titles)
  inperson     single_pass_other, 50-150 s        (event boats; pool_bounds.py marks multi-shot edits unusable)
Within a group, candidates are dealt round-robin over (event, division) buckets in a seeded order, one pass per rider
and at most --max-per-rider (2) across groups. The first --n-<group> are status=selected; the rest of the ordered list
is the reserve that download_pool.py draws from when a download fails or a pass is unusable.
Rerunning keeps the status/bounds/split columns of rows already in the file.
"""
import argparse, csv, json, random, sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import (ROOT, CWSA_SCRIPTS, POOL_CSV, parse_title, name_key, same_rider, title_mentions,  # noqa
                         read_pool, write_pool)

sys.path.insert(0, str(CWSA_SCRIPTS))
from select_passes import candidate_lists, STRATA  # noqa: E402

GROUPS = {"online": ("single_pass_online", 25, 120), "continental": ("single_pass_2020_continental", 25, 120),
          "inperson": ("single_pass_other", 50, 150)}


def division(title):
    t = title.lower()
    d = [w for w in ("amateur", "masters", "pro", "outlaw", "junior") if w in t]
    g = "women" if "women" in t or "female" in t else "men"
    s = "skim" if "skim" in t else "surf"
    return f"{d[0] if d else 'x'}-{g}-{s}"


def event_key(row):
    """Normalized (event, year) of an in-person title; None when the title gives no event or no year."""
    event, _ = parse_title(row["title"])
    w = set(event.replace("#", " ").split())
    year = row.get("year") or next((x for x in w if x.isdigit() and len(x) == 4), "")
    if not year or not w - {year} or event == "unknown-event":
        return None
    if w & {"world", "worlds"}:
        name = "worlds"
    elif {"fall", "qualifier"} <= w:
        name = "fall qualifier"
    elif {"pro", "tour"} <= w:
        name = "pro wake tour"
    else:
        name = " ".join(sorted(w - {year}))
    return name, year


def same_family(a, b):
    return a is not None and b is not None and (a[1] == b[1] or SequenceMatcher(None, a[1], b[1]).ratio() >= 0.85)


def exclusions(channel, eval_json, passes_csv, reserve):
    ids = {s["clip_id"] for s in json.load(open(eval_json))}
    ids |= {r["id"] for r in csv.DictReader(open(passes_csv))}
    cands = candidate_lists(str(channel), str(eval_json))
    for name, n in STRATA:
        ids |= {r["id"] for r in cands[name][: n + reserve]}
    by_id = {r["id"]: r for r in csv.DictReader(open(channel))}
    rows = [by_id[i] for i in ids if i in by_id]
    keys = {name_key(parse_title(r["title"])[1]) for r in rows} - {None}
    events = {event_key(r) for r in rows if r["category"] == "single_pass_other"} - {None}
    return ids, keys, events


def candidates(channel, ids, keys, events, seed):
    """Ordered candidate list per group, one pass per rider within the group (a rider's other passes go to the end).
    main() then selects in GROUPS order and skips riders already selected --max-per-rider times."""
    rows = list(csv.DictReader(open(channel)))
    out = {}
    for g, (cat, lo, hi) in GROUPS.items():
        buckets = defaultdict(list)
        for r in sorted(rows, key=lambda r: r["id"]):
            if r["category"] != cat or not (lo <= float(r["duration_s"]) <= hi) or r["id"] in ids:
                continue
            event, rider = parse_title(r["title"])
            k = name_key(rider)
            if k is None or any(same_rider(k, x) or same_family(k, x) for x in keys) or \
                    any(title_mentions(r["title"], x) for x in keys):
                continue
            if g == "inperson" and (event_key(r) is None or event_key(r) in events):
                continue
            buckets[(event, division(r["title"]))].append(dict(r, event=event, rider=rider))
        order = sorted(buckets)
        rng = random.Random(f"{seed}-{g}")
        rng.shuffle(order)
        for b in order:
            rng.shuffle(buckets[b])
        lst, later, taken = [], [], []
        while any(buckets.values()):
            for b in order:
                while buckets[b]:
                    r = buckets[b].pop()
                    k = name_key(r["rider"])
                    if any(same_rider(k, x) for x in taken):
                        later.append(r)
                        continue
                    taken.append(k)
                    lst.append(r)
                    break
        out[g] = lst + later
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default=str(ROOT / "data/cwsa/channel_videos.csv"))
    ap.add_argument("--eval", default=str(ROOT / "data/labels/eval/cwsa.segments.json"))
    ap.add_argument("--passes", default=str(ROOT / "data/cwsa/passes.csv"))
    ap.add_argument("--out", default=str(POOL_CSV))
    ap.add_argument("--n-online", type=int, default=70)
    ap.add_argument("--n-continental", type=int, default=0)
    ap.add_argument("--n-inperson", type=int, default=14)
    ap.add_argument("--reserve", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--max-per-rider", type=int, default=2, help="passes per rider across groups (1 within a group)")
    a = ap.parse_args()
    ids, keys, events = exclusions(a.channel, a.eval, a.passes, a.reserve)
    n = {"online": a.n_online, "continental": a.n_continental, "inperson": a.n_inperson}
    cands = candidates(a.channel, ids, keys, events, a.seed)
    old = {r["id"]: r for r in read_pool(a.out)}
    rows, chosen = [], []
    for g, lst in cands.items():
        n_g = 0
        for k, r in enumerate(lst):
            row = dict(old.get(r["id"], {}))
            row.update({"id": r["id"], "group": g, "event": r["event"], "rider": r["rider"], "rank": k,
                        "duration_s": r["duration_s"], "year": r["year"], "skim": r["skim"], "title": r["title"]})
            key = name_key(r["rider"])
            if not row.get("status"):
                pick = n_g < n[g] and sum(same_rider(key, x) for x in chosen) < a.max_per_rider
                row["status"] = "selected" if pick else "reserve"
            if row["status"] != "reserve":
                n_g += 1
                chosen.append(key)
            rows.append(row)
    write_pool(rows, a.out)
    print(f"excluded {len(ids)} ids, {len(keys)} riders (and their last names), {len(events)} in-person events")
    for g in cands:
        sel = [r for r in rows if r["group"] == g and r["status"] != "reserve"]
        ev = sorted({r["event"] for r in sel})
        print(f"{g:12s} {len(sel):3d} selected of {len(cands[g])} candidates, events: {ev if g != 'online' else len(ev)}")


if __name__ == "__main__":
    main()
