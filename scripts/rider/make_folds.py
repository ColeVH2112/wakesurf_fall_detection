"""Six folds over all tuning footage: each video is scored by a model that never saw its lake or source.

usage: .venv/bin/python scripts/rider/make_folds.py [--out runs/rider/folds.json]

The stream windows are held out one lake at a time. The clips (cut from four videos) are held out by source video and
the single passes by rider (the name at the end of the pass title), spread over the same six folds. Passes of a rider who
is named on screen in a stream window go to that window's fold. Riders without a name on screen may still be in both.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAKES = {
    "han": ["HQ93Jh6VLls_32640"],
    "edo": ["x_sIJN6phFA_21720"],
    "doussard": ["aNAAAzSWa_I_7200", "UIMMxRUW9Os_3600"],
    "arizona": ["burVD1p97p4_3600", "bropeAgDHS8_12300"],
    "sava": ["R47XgXu6dK8_2280", "R47XgXu6dK8_15480"],
    "sandy": ["ELolgpfpTAw_180", "vIOAf5-dbwQ_9000"],
}
STREAM_RIDERS = {"ovjDubukpXE": "han", "jxL5tJ0Rq-M": "sandy", "tOUEzznAgUY": "sandy"}  # Umemura, Suter
CLIPS = {"BD6oq1EC-mA": "han", "m1tMNU1tzPA": "edo", "Y2U67q9yqdg": "doussard", "aiRd7hJLA-Q": "doussard"}


def segments(name):
    d = json.loads((REPO / f"data/labels/eval/{name}.segments.json").read_text())
    return d if isinstance(d, list) else d["segments"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "runs/rider/folds.json"))
    a = ap.parse_args()
    folds = {k: list(v) for k, v in LAKES.items()}
    for s in segments("clips"):
        if s["clip_id"] not in folds[CLIPS[s["source"]]]:
            folds[CLIPS[s["source"]]].append(s["clip_id"])
    title = {}
    for f in ("channel_videos.csv", "passes.csv"):
        for r in csv.DictReader(open(REPO / "data/cwsa" / f)):
            title[r.get("id") or r.get("video_id")] = r["title"]
    riders, size = defaultdict(list), defaultdict(float)
    for name in ("cwsa", "cwsa2dev"):
        for s in segments(name):
            t = title.get(s["clip_id"], "")
            who = " ".join(t.split(" - ")[-1].lower().split()) or s["clip_id"]
            riders[who].append(s["clip_id"])
            size[who] += sum(q - p for p, q in s["riding"])
    load = {k: 0.0 for k in folds}
    for k, src in (("han", 2), ("edo", 1), ("doussard", 1)):  # these already hold clips
        load[k] = 60.0 * src
    for who in sorted(riders, key=lambda w: -size[w]):
        k = min(load, key=load.get)
        folds[k] += riders[who]
        load[k] += size[who]
    for v, k in STREAM_RIDERS.items():
        folds = {name: [x for x in f if x != v] + [v] * (name == k) for name, f in folds.items()}
    ids = [v for f in folds.values() for v in f]
    assert len(ids) == len(set(ids))
    Path(a.out).write_text(json.dumps(folds, indent=1))
    print(f"{len(riders)} riders in {sum(map(len, riders.values()))} passes, no title: "
          f"{[v for w in riders.values() for v in w if v not in title]}")
    for k, v in folds.items():
        print(f"  {k}: {len(v)} videos, passes with {load[k] / 60:.1f} min of riding (clips counted as 1 to 2 min)")


if __name__ == "__main__":
    main()
