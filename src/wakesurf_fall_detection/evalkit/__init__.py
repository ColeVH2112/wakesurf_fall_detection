"""Evaluation harness: cache detections once, replay labeled segments through the
real DetectionSession, score them, sweep settings and compare runs.

    python -m wakesurf_fall_detection.evalkit cache|run|score|sweep|compare ...

See docs/evaluation.md for the commands and data/labels/eval/README.md for the labels.
"""

from .datasets import available_datasets, load_segments, repo_root
from .replay import replay_segment, resolve_config
from .scoring import score
from .stats import bootstrap_rate_per_hour, mcnemar_exact, wilson

__all__ = [
    "available_datasets",
    "bootstrap_rate_per_hour",
    "load_segments",
    "mcnemar_exact",
    "replay_segment",
    "repo_root",
    "resolve_config",
    "score",
    "wilson",
]
