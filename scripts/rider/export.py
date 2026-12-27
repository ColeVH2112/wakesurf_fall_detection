"""Put trained rider checks into one file for the pipeline (rider_check.weights).

usage: .venv/bin/python scripts/rider/export.py CHECKPOINT [CHECKPOINT ...] [--out models/rider_check.pt]

The pipeline averages the probabilities of all networks in the file. Weights are stored at half precision.
"""
import argparse
from pathlib import Path
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", default="models/rider_check.pt")
    a = ap.parse_args()
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.checkpoints]
    kinds = {(c["arch"], c["size"], c["context"]) for c in cks}
    if len(kinds) > 1:
        raise SystemExit(f"the checkpoints must share architecture, size and context, got {sorted(kinds)}")
    states = [{k: v.half() if v.is_floating_point() else v for k, v in c["state"].items()} for c in cks]
    seen = sorted(set().union(*(c["train"] for c in cks)))
    arch, size, context = kinds.pop()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(arch=arch, size=size, context=context, states=states, train=seen,
                    made_from=[c["args"] for c in cks]), out)
    print(f"{out}: {len(cks)} network(s), {out.stat().st_size / 1e6:.0f} MB, trained on {len(seen)} videos")


if __name__ == "__main__":
    main()
