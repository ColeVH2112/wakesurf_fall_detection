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

from .features import Detection, iou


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
        self._last_seen: dict[int, int] = {}
        self._frame_count = 0
        # ByteTrack allocates monotonically-increasing track ids; without
        # pruning, _hits grows one entry per id ever seen — a slow memory
        # creep over 24/7 operation.
        self._prune_after_frames = 600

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

        self._frame_count += 1
        self._live = {}
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            det = detections[int(tracked.class_id[i])] if detections else None
            self._hits[tid] = self._hits.get(tid, 0) + 1
            self._last_seen[tid] = self._frame_count
            self._live[tid] = Track(
                track_id=tid,
                xyxy=tuple(float(v) for v in tracked.xyxy[i]),
                cls=det.cls if det else "person",
                conf=float(tracked.confidence[i]) if tracked.confidence is not None else 0.0,
                hits=self._hits[tid],
            )

        if self._frame_count % self._prune_after_frames == 0:
            stale = [
                tid
                for tid, seen in self._last_seen.items()
                if self._frame_count - seen > self._prune_after_frames
            ]
            for tid in stale:
                self._hits.pop(tid, None)
                self._last_seen.pop(tid, None)
        return list(self._live.values())

    def primary_person_track(self) -> Track | None:
        candidates = [tr for tr in self._live.values() if tr.cls in PERSON_CLASSES]
        if not candidates:
            return None
        return max(candidates, key=lambda tr: tr.hits)

    def primary_person_box(self) -> tuple[float, float, float, float] | None:
        tr = self.primary_person_track()
        return tr.xyxy if tr else None


def _center(box: tuple) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass
class RiderSelector:
    """Decides WHICH person track is the rider — and stays decided.

    Electing the rider by global hit-count fails the moment they fall: their
    track breaks, and any passenger who has been on screen longer inherits
    "primary," which silently suppresses the fall triggers. So:

    - Before a run (unlocked): elect the longest-lived person track, restricted
      to the tow-zone ROI when one is configured (passengers sit outside it).
    - Once RIDING is confirmed, the caller locks the elected track's ID.
    - While locked, only that track is the rider. If it disappears, select()
      returns None — absence becomes signal — rather than promoting a bystander.
    - A new track appearing near the rider's last position (search radius
      growing with the gap) inherits the lock: the same rider, re-detected
      with a fresh ID after spray or submersion.
    - The lock clears when the run ends (caller unlocks on IDLE) or, when not
      actively riding, after a long stale gap.
    """

    roi: tuple[float, float, float, float] | None = None  # pixel coords
    reacquire_max_gap_s: float = 6.0
    locked_id: int | None = None
    last_box: tuple[float, float, float, float] | None = None
    _lost_since: float | None = None

    def _in_roi(self, tr: Track) -> bool:
        if self.roi is None:
            return True
        cx, cy = _center(tr.xyxy)
        x1, y1, x2, y2 = self.roi
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def _reacquire_candidate(self, people: list[Track], gap_s: float) -> Track | None:
        if self.last_box is None:
            return None
        x1, y1, x2, y2 = self.last_box
        cx, cy = _center(self.last_box)
        last_area = max((x2 - x1) * (y2 - y1), 1e-6)
        # Search radius grows with the gap (rider drifts aft as the boat moves)
        # but is capped so a long absence can't reach across to a passenger.
        # The candidate's CENTER must fall inside the inflated region — using
        # the candidate's own extent would let any huge near-camera box
        # "overlap" its way into the lock. A size sanity check rejects
        # candidates wildly different from the rider's last known scale
        # (a foreground passenger is many times larger).
        inflate = 1.0 + 0.75 * min(gap_s, 2.5)
        hw = (x2 - x1) / 2 * inflate
        hh = (y2 - y1) / 2 * inflate
        near = []
        for tr in people:
            tcx, tcy = _center(tr.xyxy)
            if abs(tcx - cx) > hw or abs(tcy - cy) > hh:
                continue
            area = (tr.xyxy[2] - tr.xyxy[0]) * (tr.xyxy[3] - tr.xyxy[1])
            if not (0.2 <= area / last_area <= 5.0):
                continue
            near.append(tr)
        if not near:
            return None
        return min(
            near,
            key=lambda tr: (_center(tr.xyxy)[0] - cx) ** 2 + (_center(tr.xyxy)[1] - cy) ** 2,
        )

    def select(self, tracks: list[Track], t: float, riding: bool) -> Track | None:
        people = [
            tr for tr in tracks if tr.matched and tr.cls in PERSON_CLASSES and self._in_roi(tr)
        ]

        if self.locked_id is not None:
            current = next((tr for tr in people if tr.track_id == self.locked_id), None)
            if current is not None:
                self.last_box = current.xyxy
                self._lost_since = None
                return current
            if self._lost_since is None:
                self._lost_since = t
            gap = t - self._lost_since
            candidate = self._reacquire_candidate(people, gap)
            if candidate is not None:
                self.locked_id = candidate.track_id
                self.last_box = candidate.xyxy
                self._lost_since = None
                return candidate
            if gap > self.reacquire_max_gap_s and not riding:
                self.unlock()
            return None

        if not people:
            return None
        best = max(people, key=lambda tr: tr.hits)
        self.last_box = best.xyxy
        return best

    def lock(self, track: Track) -> None:
        """Lock onto a specific track — records its box atomically so a stale
        last_box from a different pre-lock election can't hijack re-acquisition."""
        self.locked_id = track.track_id
        self.last_box = track.xyxy
        self._lost_since = None

    def unlock(self) -> None:
        self.locked_id = None
        self._lost_since = None
