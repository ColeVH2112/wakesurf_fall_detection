"""Split the cwsa2 passes into a tuning half (dev) and a sealed test half, by rider.

usage: .venv/bin/python scripts/cwsa/split_cwsa2.py [--labels data/labels/eval/cwsa2.labels.json]
           [--passes data/cwsa/passes.csv] [--channel data/cwsa/channel_videos.csv]
           [--first data/labels/eval/cwsa.segments.json] [--out data/cwsa/cwsa2_split.csv]

The same rider usually films every pass from the same boat with the same camera, so a rider is
kept whole on one side. Riders who also appear in the first 20 passes (cwsa, which has been used
for tuning) go to dev. The rest are dealt in a fixed order (SHA-1 of the name) to whichever side
has fewer labeled rider-down events in that rider's stratum, then fewer riding seconds. Only the
labels are read, never a system output, so the test half stays unseen.

Run scripts/cwsa/build_segments.py afterwards: with the split file present it writes
data/labels/eval/cwsa2dev.segments.json and cwsa2test.segments.json.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict

DIVISION_WORDS = {
    "amateur", "pro", "masters", "outlaw", "juniors", "junior", "men", "women", "mens", "womens",
    "surf", "skim", "adaptive", "legends", "girls", "boys",
}


def rider_name(title: str) -> str:
    """The rider's name from a pass title, lower case."""
    t = title.strip()
    part = t.split(" - ")[-1] if " - " in t else re.split(r"\s{2,}", t)[0]
    words = [w for w in re.sub(r"\s+", " ", part).strip().split(" ")]
    while len(words) > 2 and words[0].lower() in DIVISION_WORDS:
        words = words[1:]
    return " ".join(words).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels/eval/cwsa2.labels.json")
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--channel", default="data/cwsa/channel_videos.csv")
    ap.add_argument("--first", default="data/labels/eval/cwsa.segments.json")
    ap.add_argument("--out", default="data/cwsa/cwsa2_split.csv")
    a = ap.parse_args()

    doc = json.load(open(a.labels))
    labels = doc["passes"] if isinstance(doc, dict) else doc
    passes = {r["id"]: r for r in csv.DictReader(open(a.passes))}
    channel = {r["id"]: r for r in csv.DictReader(open(a.channel))}
    first_riders = {
        rider_name(channel[s["clip_id"]]["title"])
        for s in json.load(open(a.first))
        if s["clip_id"] in channel
    }

    by_rider = defaultdict(list)
    for lab in labels:
        if not lab.get("usable", True):
            continue
        row = passes[lab["id"]]
        events = (1 if lab.get("fall_t") is not None else 0) + len(lab.get("other_falls", []))
        riding = float(row["t_end"]) - float(row["t_start"])
        by_rider[rider_name(row["title"])].append((lab["id"], row["stratum"], events, riding))

    tally = {s: defaultdict(lambda: [0, 0.0]) for s in ("dev", "test")}
    assigned = {}

    def put(name, side, why):
        for pid, stratum, events, riding in by_rider[name]:
            assigned[pid] = (name, side, why, stratum, events)
            tally[side][stratum][0] += events
            tally[side][stratum][1] += riding

    for name in sorted(by_rider):
        if name in first_riders:
            put(name, "dev", "rider also in the first 20 passes")
    rest = sorted(
        (n for n in by_rider if n not in first_riders),
        key=lambda n: hashlib.sha1(n.encode()).hexdigest(),
    )
    for name in rest:
        stratum = by_rider[name][0][1]
        d, t = tally["dev"][stratum], tally["test"][stratum]
        if (d[0], d[1]) == (t[0], t[1]):
            side = "dev" if int(hashlib.sha1(name.encode()).hexdigest(), 16) % 2 == 0 else "test"
        else:
            side = "dev" if (d[0], d[1]) < (t[0], t[1]) else "test"
        put(name, side, "dealt by rider")

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "rider", "split", "why", "stratum", "events"])
        for pid in sorted(assigned):
            w.writerow([pid, *assigned[pid]])
    for side in ("dev", "test"):
        n = sum(1 for v in assigned.values() if v[1] == side)
        ev = sum(v[0] for v in tally[side].values())
        mins = sum(v[1] for v in tally[side].values()) / 60
        parts = ", ".join(
            f"{s} {int(v[0])} ev / {v[1] / 60:.1f} min" for s, v in sorted(tally[side].items())
        )
        print(f"{side}: {n} passes, {ev} events, {mins:.1f} min in bounds ({parts})")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
