"""Command line for the results viewer.

python -m wakesurf_fall_detection.review build runs/eval/A [runs/eval/B ...] --out runs/review/NAME [--open]
python -m wakesurf_fall_detection.review cards runs/eval/A --out DIR [--only failures]
python -m wakesurf_fall_detection.review clips runs/eval/A [runs/eval/B] --out runs/review/NAME [--per-kind N]
python -m wakesurf_fall_detection.review audit --out runs/review/label-audit [--dataset NAME ...]
python -m wakesurf_fall_detection.review audit-report EXPORT.json
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m wakesurf_fall_detection.review",
        description="Watch evaluation runs: static review site and failure cards.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="write a static site (opens from disk, no server)")
    b.add_argument("runs", nargs="+", help="evaluation run directories (runs/eval/NAME)")
    b.add_argument("--out", required=True, help="site directory, e.g. runs/review/NAME")
    b.add_argument("--open", action="store_true", help="open the overview in the default browser")
    b.add_argument("--title", default=None)

    c = sub.add_parser("cards", help="one PNG per failure (and per fall) with overlays burned in")
    c.add_argument("run", help="evaluation run directory")
    c.add_argument("--out", required=True)
    c.add_argument(
        "--only",
        choices=["failures", "all"],
        default="all",
        help="'failures' skips cards for falls that were handled correctly",
    )
    c.add_argument("--frames", type=int, default=12, help="frames per strip")
    c.add_argument("--seg", action="append", default=None, help="limit to these seg_ids")
    c.add_argument(
        "--no-spurious",
        action="store_true",
        help="skip spurious-suspicion cards (there can be hundreds per run)",
    )

    cl = sub.add_parser("clips", help="short MP4 clips of falls, false alarms and misses, with a page")
    cl.add_argument("runs", nargs="+", help="evaluation run directory, or two to show side by side "
                    "(events are taken from the last one). The runs need traces")
    cl.add_argument("--out", required=True, help="folder for the clips and index.html")
    cl.add_argument("--per-kind", type=int, default=12, help="at most this many clips per kind (0 = all)")
    cl.add_argument("--kinds", nargs="+", default=None,
                    help="caught missed late false_alarm nobody_riding (default: all)")
    cl.add_argument("--at", nargs="+", default=None, metavar="SEG@T",
                    help="only the events at these times, e.g. burVD1p97p4_3600@423.7")
    cl.add_argument("--panel-titles", nargs="+", default=None, help="one name per run, shown on the panels")
    cl.add_argument("--title", default="Clips")
    cl.add_argument("--jobs", type=int, default=3)
    cl.add_argument("--open", action="store_true", help="open the page in the default browser")

    au = sub.add_parser(
        "audit",
        help="write a label audit page from the label files alone (no run, no system output)",
    )
    au.add_argument("--out", required=True, help="site directory, e.g. runs/review/label-audit")
    au.add_argument(
        "--dataset",
        nargs="+",
        action="extend",
        default=None,
        help="datasets to include by name (default: every tuning set, sealed sets only when named)",
    )
    au.add_argument(
        "--labels",
        nargs="+",
        action="extend",
        type=Path,
        default=None,
        help="segment files to include",
    )
    au.add_argument("--root", default=".", help="repository root (labels and videos)")
    au.add_argument("--open", action="store_true", help="open the page in the default browser")

    ar = sub.add_parser("audit-report", help="summarize an exported label audit file")
    ar.add_argument("export", type=Path, help="the JSON file the audit page exported")
    ar.add_argument(
        "--root",
        default=None,
        help="repository root to check the label files against (default: the root the page was "
        "built from, or the current folder if that is gone)",
    )

    for p in (b, c, cl):
        p.add_argument("--root", default=".", help="repository root (labels, videos, runs/cache)")
        p.add_argument(
            "--labels",
            action="append",
            type=Path,
            default=None,
            help="ground-truth *.segments.json (default: data/labels/eval/*, without the sealed "
            "test sets)",
        )
        p.add_argument(
            "--cache", default=None, help="detection cache dir (default: ROOT/runs/cache)"
        )
    a = ap.parse_args(argv)

    if a.cmd == "audit":
        return _audit(a)
    if a.cmd == "audit-report":
        from .audit import load_export, report_lines, resolve_root

        export = load_export(a.export)
        print("\n".join(report_lines(export, resolve_root(export, a.root))))
        return 0

    if a.cmd == "build":
        from .site import build

        index = build(a.runs, a.out, root=a.root, labels=a.labels, cache_dir=a.cache, title=a.title)
        print(f"wrote {index}")
        if a.open:
            webbrowser.open(index.resolve().as_uri())
        return 0

    if a.cmd == "clips":
        from .clips import KINDS, write_clips

        only = [tuple(x.rsplit("@", 1)) for x in a.at] if a.at else None
        index = write_clips(
            a.runs, a.out, root=a.root, labels=a.labels, cache_dir=a.cache,
            per_kind=a.per_kind or None, kinds=tuple(a.kinds or KINDS), only=only,
            titles=a.panel_titles, page_title=a.title, jobs=a.jobs,
        )
        print(f"wrote {index}")
        if a.open:
            webbrowser.open(index.resolve().as_uri())
        return 0

    from .cards import write_cards

    paths = write_cards(
        a.run,
        a.out,
        root=a.root,
        labels=a.labels,
        cache_dir=a.cache,
        only_failures=a.only == "failures",
        n_frames=a.frames,
        segs=a.seg,
        skip_codes={"spurious"} if a.no_spurious else None,
    )
    print(f"wrote {len(paths)} cards to {a.out}")
    return 0


def _audit(a) -> int:
    from .audit import KINDS, build_audit

    index, per_ds = build_audit(a.out, root=a.root, labels=a.labels, datasets=a.dataset)
    sealed = [d for d in per_ds if d in _holdout()]
    if sealed:
        print(f"WARNING: sealed test set(s) included because they were named: {', '.join(sealed)}")
    w = max(len(d) for d in per_ds) if per_ds else 8
    print(
        f"{'dataset'.ljust(w)}  segments  falls  ride ends  ride starts  "
        "skim segments  falls in fade (left out)"
    )
    tot = {k: 0 for k in ("segments", *KINDS, "skim", "fade_left_out")}
    for d, c in per_ds.items():
        for k in tot:
            tot[k] += c[k]
        print(
            f"{d.ljust(w)}  {c['segments']:8d}  {c['fall']:5d}  {c['ride_end']:9d}  "
            f"{c['ride_start']:11d}  {c['skim']:13d}  {c['fade_left_out']:23d}"
        )
    print(
        f"{'total'.ljust(w)}  {tot['segments']:8d}  {tot['fall']:5d}  {tot['ride_end']:9d}  "
        f"{tot['ride_start']:11d}  {tot['skim']:13d}  {tot['fade_left_out']:23d}"
    )
    plural = {"fall": "falls", "ride_end": "ride ends with no fall", "ride_start": "ride starts"}
    print(f"items: {', '.join(f'{tot[k]} {plural[k]}' for k in KINDS)}")
    print(f"wrote {index}")
    if a.open:
        webbrowser.open(index.resolve().as_uri())
    return 0


def _holdout() -> frozenset:
    from ..evalkit.datasets import HOLDOUT_DATASETS

    return HOLDOUT_DATASETS


if __name__ == "__main__":
    sys.exit(main())
