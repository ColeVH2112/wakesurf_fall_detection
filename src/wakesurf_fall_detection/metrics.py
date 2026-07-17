"""Event-level evaluation — the product metrics (brief §8).

Frame-level mAP is a development signal; what matters is: of the labeled
falls, how many produced an alert, how fast, and how often did we cry wolf.

Ground truth comes from event-timeline CSVs (see docs/label_spec.md):
    video_id,t_seconds,label      label ∈ {start, riding, fall, swimming, pickup, end}
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from statistics import median


@dataclass
class VideoTimeline:
    video_id: str
    falls: list[float] = field(default_factory=list)
    riding_segments: list[tuple[float, float]] = field(default_factory=list)

    @property
    def riding_seconds(self) -> float:
        return sum(t1 - t0 for t0, t1 in self.riding_segments)


def load_timelines(path: str) -> dict[str, VideoTimeline]:
    """Parse a timeline CSV into per-video fall times and riding segments.

    A `riding` marker opens a segment; the next marker of any other label
    closes it. An unclosed segment is dropped (label an `end`).
    """
    rows: dict[str, list[tuple[float, str]]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.setdefault(row["video_id"], []).append(
                (float(row["t_seconds"]), row["label"].strip().lower())
            )

    out: dict[str, VideoTimeline] = {}
    for vid, marks in rows.items():
        tl = VideoTimeline(video_id=vid)
        riding_open: float | None = None
        for t, label in sorted(marks):
            if label == "fall":
                tl.falls.append(t)
            if label == "riding":
                if riding_open is None:
                    riding_open = t
            elif riding_open is not None:
                tl.riding_segments.append((riding_open, t))
                riding_open = None
        out[vid] = tl
    return out


@dataclass
class EventMetrics:
    n_falls: int
    n_detected: int
    n_false_alarms: int
    riding_seconds: float
    latencies: list[float] = field(default_factory=list)

    @property
    def recall(self) -> float:
        # A fall-free clip has nothing to miss: vacuous 1.0, not a fake 0%.
        return self.n_detected / self.n_falls if self.n_falls else 1.0

    @property
    def false_alarms_per_hour(self) -> float:
        hours = self.riding_seconds / 3600
        if hours > 0:
            return self.n_false_alarms / hours
        # No riding time but alarms anyway: infinitely bad, not silently 0.
        return float("inf") if self.n_false_alarms else 0.0

    @property
    def median_latency(self) -> float | None:
        return median(self.latencies) if self.latencies else None

    def summary(self) -> str:
        lat = f"{self.median_latency:.2f}s" if self.latencies else "n/a"
        return (
            f"recall {self.n_detected}/{self.n_falls} ({self.recall:.1%}) | "
            f"false alarms {self.n_false_alarms} ({self.false_alarms_per_hour:.2f}/h) | "
            f"median latency {lat}"
        )


def evaluate_events(
    alert_times: list[float],
    fall_times: list[float],
    riding_seconds: float,
    match_window_s: float = 3.0,
    pre_slack_s: float = 1.0,
) -> EventMetrics:
    """Match alerts to ground-truth falls; leftovers are false alarms.

    Each fall matches the earliest unused alert in
    [fall - pre_slack_s, fall + match_window_s] (the slack absorbs annotation
    timing error and early suspicion-based alerts). Latency is alert - fall,
    clamped to >= 0.
    """
    alerts = sorted(alert_times)
    used = [False] * len(alerts)
    detected = 0
    latencies: list[float] = []

    for fall in sorted(fall_times):
        for i, a in enumerate(alerts):
            if used[i]:
                continue
            if fall - pre_slack_s <= a <= fall + match_window_s:
                used[i] = True
                detected += 1
                latencies.append(max(a - fall, 0.0))
                break

    return EventMetrics(
        n_falls=len(fall_times),
        n_detected=detected,
        n_false_alarms=used.count(False),
        riding_seconds=riding_seconds,
        latencies=latencies,
    )
