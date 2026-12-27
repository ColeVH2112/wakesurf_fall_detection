"""Split the CWSA passes that have contact sheets into labelling batches, each a mix of strata.

usage: python scripts/cwsa/make_batches.py [--passes data/cwsa/passes.csv] [--sheets runs/cwsa_sheets]
                                           [--out runs/cwsa_labeling] [--n 6] [--seed 20261118]

Each stratum is shuffled (seeded) and dealt round-robin across the batches, continuing from where the previous stratum
stopped, then each batch is shuffled. Output: <out>/batch_1.json .. batch_N.json, each a list of
{"id", "fps", "f_start", "f_end", "t_start", "t_end", "bounds_note", "sheets": [absolute paths]}.
The stratum is NOT written to the batch files (annotators should not know which passes are expected to hold a fall);
bounds_note carries only the structural flags from pass_bounds.py (e.g. no_cut_whole_video), never 'inperson'.
The id -> batch map with strata is in data/cwsa/passes.csv only (column 'batch').
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_passes import STRATA, read_passes, write_passes  # noqa: E402

SHEETS = ["overview.jpg", "start.jpg", "end_1.jpg", "end_2.jpg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--sheets", default="runs/cwsa_sheets")
    ap.add_argument("--out", default="runs/cwsa_labeling")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    rows = read_passes(a.passes)
    ready = [r for r in rows if r.get("status") == "downloaded" and r.get("f_end")
             and all((Path(a.sheets) / r["id"] / s).exists() for s in SHEETS)]
    rng = random.Random(f"{a.seed}-batches")
    batches = [[] for _ in range(a.n)]
    k = 0
    for name, _ in STRATA:
        rs = sorted((r for r in ready if r["stratum"] == name), key=lambda r: r["id"])
        rng.shuffle(rs)
        for r in rs:
            batches[k % a.n].append(r); k += 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bmap = {}
    for i, b in enumerate(batches, 1):
        rng.shuffle(b)
        items = []
        for r in b:
            note = " ".join(f for f in (r.get("bounds_flag") or "").split() if f != "inperson")
            items.append({"id": r["id"], "fps": float(r["fps"]), "f_start": int(r["f_start"]), "f_end": int(r["f_end"]),
                          "t_start": float(r["t_start"]), "t_end": float(r["t_end"]), "bounds_note": note,
                          "sheets": [str((Path(a.sheets) / r["id"] / s).resolve()) for s in SHEETS]})
            bmap[r["id"]] = i
        json.dump(items, open(out / f"batch_{i}.json", "w"), indent=1)
        mix = {name: sum(r["stratum"] == name for r in b) for name, _ in STRATA}
        print(f"batch_{i}.json {len(items)} passes {mix}")
    for r in rows:
        r["batch"] = bmap.get(r["id"], "")
    write_passes(a.passes, rows)
    left = [r["id"] for r in rows if r.get("status") == "downloaded" and r["id"] not in bmap]
    if left:
        print("downloaded but not batched (no bounds or sheets yet):", left)


if __name__ == "__main__":
    main()
