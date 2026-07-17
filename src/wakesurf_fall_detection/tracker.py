"""Tracking-by-detection.

Two implementations behind one interface:
- SimpleIoUTracker: dependency-free greedy IoU matcher. Good enough for the
  single-rider case and for tests; no motion model.
- ByteTrackWrapper: supervision's ByteTrack (Kalman + two-pass association
  that keeps low-confidence boxes — the spray-occlusion behavior we want).
  Requires `supervision` + numpy; use it in the real pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .features import Detection


def iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(ix2 - ix1, 0.0), max(iy2 - iy1, 0.0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


@dataclass
class Track:
    track_id: int
    xyxy: tuple[float, float, float, float]
    cls: str
    conf: float
    hits: int = 1
    misses: int = 0
    matched: bool = True  # matched to a detection this frame


PERSON_CLASSES = {"person", "rider_up", "person_in_water"}


@dataclass
class SimpleIoUTracker:
    iou_thresh: float = 0.25
    max_misses: int = 30
    _tracks: list[Track] = field(default_factory=list)
    _next_id: int = 1

    def update(self, detections: list[Detection]) -> list[Track]:
        for tr in self._tracks:
            tr.matched = False

        # Greedy: highest-confidence detections claim the best-overlapping track.
        for det in sorted(detections, key=lambda d: d.conf, reverse=True):
            best, best_iou = None, self.iou_thresh
            for tr in self._tracks:
                if tr.matched:
                    continue
                overlap = iou(det.xyxy, tr.xyxy)
                if overlap >= best_iou:
                    best, best_iou = tr, overlap
            if best is not None:
                best.xyxy = det.xyxy
                best.cls = det.cls
                best.conf = det.conf
                best.hits += 1
                best.misses = 0
                best.matched = True
            else:
                self._tracks.append(
                    Track(self._next_id, det.xyxy, det.cls, det.conf)
                )
                self._next_id += 1

        for tr in self._tracks:
            if not tr.matched:
                tr.misses += 1
        self._tracks = [tr for tr in self._tracks if tr.misses <= self.max_misses]
        return list(self._tracks)

    def primary_person_track(self) -> Track | None:
        """The rider is the longest-lived person track currently matched."""
        candidates = [
            tr for tr in self._tracks if tr.matched and tr.cls in PERSON_CLASSES
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda tr: tr.hits)

    def primary_person_box(self) -> tuple[float, float, float, float] | None:
        tr = self.primary_person_track()
        return tr.xyxy if tr else None


class ByteTrackWrapper:
    """supervision.ByteTrack behind the same update()/primary_person_box() API."""

    def __init__(self, fps: float = 15.0, **kwargs):
        import warnings

        import numpy as np
        import supervision as sv

        self._np = np
        self._sv = sv
        # supervision 0.28+ deprecates sv.ByteTrack (removal in 0.30) but ships
        # no replacement API yet; pyproject pins supervision<0.30. Silence just
        # this one warning so it doesn't spam every pipeline/eval run.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, message=".*ByteTrack.*")
            self._tracker = sv.ByteTrack(frame_rate=max(int(round(fps)), 1), **kwargs)
        self._live: dict[int, Track] = {}
        self._hits: dict[int, int] = {}

    def update(self, detections: list[Detection]) -> list[Track]:
        np, sv = self._np, self._sv
        if detections:
            xyxy = np.array([d.xyxy for d in detections], dtype=np.float32)
            conf = np.array([d.conf for d in detections], dtype=np.float32)
            class_ids = np.arange(len(detections))
            dets = sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_ids)
        else:
            dets = sv.Detections.empty()
        tracked = self._tracker.update_with_detections(dets)

        self._live = {}
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            det = detections[int(tracked.class_id[i])] if detections else None
            self._hits[tid] = self._hits.get(tid, 0) + 1
            self._live[tid] = Track(
                track_id=tid,
                xyxy=tuple(float(v) for v in tracked.xyxy[i]),
                cls=det.cls if det else "person",
                conf=float(tracked.confidence[i]) if tracked.confidence is not None else 0.0,
                hits=self._hits[tid],
            )
        return list(self._live.values())

    def primary_person_track(self) -> Track | None:
        candidates = [tr for tr in self._live.values() if tr.cls in PERSON_CLASSES]
        if not candidates:
            return None
        return max(candidates, key=lambda tr: tr.hits)

    def primary_person_box(self) -> tuple[float, float, float, float] | None:
        tr = self.primary_person_track()
        return tr.xyxy if tr else None
