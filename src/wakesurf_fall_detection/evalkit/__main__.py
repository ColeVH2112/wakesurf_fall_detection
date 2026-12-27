"""Command line for the evaluation harness. Run from the repo root:

    python -m wakesurf_fall_detection.evalkit cache --tag yolov8n-960 --weights yolov8n.pt --imgsz 960
    python -m wakesurf_fall_detection.evalkit run --name dwell-clips --tag yolov8n-960 \
        --config configs/default.yaml --dataset clips --mode warm
    python -m wakesurf_fall_detection.evalkit score dwell-clips
    python -m wakesurf_fall_detection.evalkit sweep \
        --spec src/wakesurf_fall_detection/evalkit/specs/dwell_grid.yaml
    python -m wakesurf_fall_detection.evalkit compare dwell-clips rule-clips
"""

from __future__ import annotations

import argparse
import json
import sys

from .replay import DECODE_CHOICES, overrides_from_sets

HEADLINE = (
    "ANY_WARNING_recall",
    "TRIGGER_recall",
    "ALERT_recall",
    "ALERT_recall_enough_footage",
    "ALERT_recall_any_type",
    "ALERT_any_type_median_latency_s",
    "false_alarms_while_riding",
    "false_alarms_while_riding_per_riding_hour",
    "false_alarms_while_riding_per_riding_hour_ci95_exact",
    "alerts_outside_riding",
    "alerts_after_rider_left",
    "alerts_outside_riding_per_session_hour",
    "spurious_suspicions",
    "spurious_suspicions_per_riding_min",
    "false_alarms",
    "of_which_premature",
    "false_alarms_per_riding_hour",
    "false_alarms_per_riding_hour_ci95_exact",
    "false_alarms_per_riding_hour_ci95_video_bootstrap",
    "riding_minutes",
)


def _print_summary(summary: dict, full: bool) -> None:
    if full:
        print(json.dumps(summary, indent=1))
        return
    for k in HEADLINE:
        v = summary.get(k)
        if k.endswith("_video_bootstrap") and summary.get("video_bootstrap_degenerate"):
            v = f"{v}  (degenerate: under 2 videos with false alarms or under 5 videos; " \
                "read the exact interval)"
        print(f"  {k:52s} {v}")
    for d, g in summary.get("by_dataset", {}).items():
        print(f"  [{d}] {g}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wakesurf_fall_detection.evalkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cache", help="run a detector once over every video, cache its boxes")
    c.add_argument("--tag", required=True, help="cache name: runs/cache/TAG/")
    c.add_argument("--weights", required=True)
    c.add_argument("--imgsz", type=int, required=True)
    c.add_argument("--dataset", nargs="+", default=None, help="dataset names (default: all)")
    c.add_argument("--only", nargs="+", default=None, help="seg_ids or video ids")
    c.add_argument("--conf-floor", type=float, default=0.05)
    c.add_argument("--device", default="mps")

    r = sub.add_parser("run", help="replay segments from cached detections and score them")
    r.add_argument("--name", required=True, help="output: runs/eval/NAME/")
    r.add_argument("--tag", required=True, help="detection cache tag")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--set", dest="sets", action="append", default=[],
                   metavar="KEY=VALUE", help="config override, repeatable")
    r.add_argument("--mode", choices=["warm", "cold"], default="cold",
                   help="warm: start mid-ride on shots labeled starts_riding")
    r.add_argument("--dataset", nargs="+", default=None)
    r.add_argument("--only", nargs="+", default=None)
    r.add_argument("--conf", type=float, default=None,
                   help="detector threshold on cached boxes (default: config detector.conf)")
    r.add_argument("--decode", choices=DECODE_CHOICES, default="auto",
                   help="decode video frames for the splash score: auto = only when the "
                        "decision machine reads it (rule yes, dwell no)")
    r.add_argument("--class-map", default=None, metavar="JSON",
                   help='rename cached classes, e.g. \'{"rider": "person"}\' for a fine-tuned '
                        "model whose names differ from the pipeline's")
    r.add_argument("--keep", default=None, metavar="CLS,CLS",
                   help="keep only these classes (after --class-map), e.g. person,surfboard")
    r.add_argument("--description", default="")
    r.add_argument("--jobs", type=int, default=None)
    r.add_argument("--no-trace", action="store_true")
    r.add_argument("--full", action="store_true", help="print the whole summary")

    s = sub.add_parser("score", help="rescore an existing run directory")
    s.add_argument("name")
    s.add_argument("--dataset", nargs="+", default=None)
    s.add_argument("--slack", type=float, default=0.3)
    s.add_argument("--include-slow", action="store_true")
    s.add_argument("--verbose", action="store_true", help="print rows with falls or alarms")
    s.add_argument("--full", action="store_true")

    w = sub.add_parser("sweep", help="grid of config overrides -> one CSV row per setting")
    w.add_argument("--spec", required=True)
    w.add_argument("--out", default=None, help="CSV path (default: runs/sweeps/<spec>.csv)")
    w.add_argument("--jobs", type=int, default=None)
    w.add_argument("--include-holdout", action="store_true", default=None,
                   help="also score held-out evaluations (CWSA); never ranked or totaled")
    w.add_argument("--class-map", default=None, metavar="JSON", help="as for run; replaces the spec's")
    w.add_argument("--keep", default=None, metavar="CLS,CLS", help="as for run; replaces the spec's")

    m = sub.add_parser("compare", help="paired per-fall table of two runs, exact McNemar")
    m.add_argument("run_a")
    m.add_argument("run_b")
    m.add_argument("--all", action="store_true", help="list unchanged falls too")

    a = ap.parse_args(argv)

    if a.cmd == "cache":
        from .cache import cache_videos
        from .datasets import filter_segments, load_segments

        segs, _ = load_segments(a.dataset)
        segs = filter_segments(segs, a.only)
        info = cache_videos(segs, a.tag, a.weights, a.imgsz, a.conf_floor, device=a.device)
        print({k: v for k, v in info.items() if k not in ("cached", "skipped")},
              f"cached {len(info['cached'])}, skipped {len(info['skipped'])} existing")
    elif a.cmd == "run":
        from .cache import parse_class_map, parse_keep
        from .runner import run_eval

        summary = run_eval(
            a.name, a.tag, a.config, overrides_from_sets(a.sets), mode=a.mode,
            datasets=a.dataset, conf=a.conf, only=a.only, decode=a.decode,
            description=a.description, jobs=a.jobs, trace=not a.no_trace,
            class_map=parse_class_map(a.class_map), keep=parse_keep(a.keep),
        )
        _print_summary(summary, a.full)
    elif a.cmd == "score":
        from .runner import score_run

        summary, rows = score_run(a.name, a.dataset, a.slack, a.include_slow)
        _print_summary(summary, a.full)
        if a.verbose:
            for row in rows:
                if row["falls"] or row["false_alarms"] or row["spurious_suspicions"]:
                    print(json.dumps(row))
    elif a.cmd == "sweep":
        from .cache import parse_class_map, parse_keep
        from .sweep import run_sweep

        run_sweep(a.spec, out=a.out, jobs=a.jobs, include_holdout=a.include_holdout,
                  class_map=parse_class_map(a.class_map), keep=parse_keep(a.keep))
    elif a.cmd == "compare":
        from .compare import compare_runs

        print(compare_runs(a.run_a, a.run_b, show_all=a.all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
