"""Tracking-by-detection.

Two implementations behind one interface:
- SimpleIoUTracker: dependency-free greedy IoU matcher. Good enough for the
  single-rider case and for tests; no motion model.
- ByteTrackWrapper: supervision's ByteTrack (Kalman + two-pass association
  that keeps low-confidence boxes — the spray-occlusion behavior we want).
  Requires `supervision` + numpy; use it in the real pipeline.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field

from .features import Detection, edge_cut, iou, upright


@dataclass
class Track:
    track_id: int
    xyxy: tuple[float, float, float, float]
    cls: str
    conf: float
    hits: int = 1
    misses: int = 0
    matched: bool = True  # matched to a detection this frame
    rider: float | None = None  # the rider check's probability, for the overlay


PERSON_CLASSES = {"person", "rider_up", "person_in_water"}


@dataclass
class SimpleIoUTracker:
    # Any box it gets can start a track, so the session never feeds it low boxes.
    takes_low_boxes = False  # class attribute (no annotation: not a dataclass field)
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
    """supervision.ByteTrack behind the same update()/primary_person_box() API.

    Boxes below track_activation_threshold (and above 0.1) only ever continue
    a track in ByteTrack's second association. The session feeds them when
    tracker.low_conf is on (takes_low_boxes)."""

    takes_low_boxes = True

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


def _dist(a: tuple, b: tuple) -> float:
    (ax, ay), (bx, by) = _center(a), _center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


TIE_BREAKS = ("order", "center")
# Age-lock tie: tracks whose detected time is within this of the oldest one
# (about three frames at 30 fps: people in view from the first frames of a
# shot, where a frame or two of detector start-up flicker decides nothing).
AGE_TIE_S = 0.1
# The locked rider's reference height (rescue and hand-off) is the median of
# the tracked boxes over this window, ending at the last tracked frame.
RIDER_REF_WINDOW_S = 1.0
# A rescue candidate that overlaps another tracked person this much is theirs.
RESCUE_OTHER_IOU = 0.5
# A track seen beside the locked rider this recently is another person (proxy()).
COVISIBLE_KEEP_S = 10.0
# Travel (see RiderSelector.travel): box centers are averaged over bins this
# long before their range is taken, so a one-frame box glitch (a split into
# upper and lower body, an arm raised) does not count as travel.
TRAVEL_BIN_S = 0.5
# Challenger (see RiderSelector): the challenger must be upright on at least
# this share of its frames in the window. A rider's box flickers wide for a
# frame or two in spray or during a trick.
CHALLENGE_UPRIGHT_SHARE = 0.5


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

    Two lock policies:
    - "state" (default): the caller locks when its decision machine reports
      riding_started; until then the longest-lived track is re-elected each frame.
    - "age": the selector locks by itself, independent of the decision state.
      While unlocked it returns None until some person track inside the ROI
      has been detected for lock_after_s, then locks the longest-detected one
      at once. Tying the lock to the decision state let a missed riding_started
      leave the rider unlocked; this policy removes that coupling.

    Optional extras, all off by default (the defaults reproduce the original
    behavior exactly):
    - tie_break "center": when several tracks are equally old at the age lock
      (within AGE_TIE_S), elect the one nearest the ROI center (the frame
      center without an ROI) instead of whichever the tracker listed first.
    - warm_lock_after_s: on a warm start (footage begins mid-ride, the system
      is assumed to have been watching), the first lock needs only this much
      detected time. Only evaluation replays start warm (process_video and the
      CLI never do), so this changes replay results, not live behavior.
    - handoff: when the locked track is lost and a NEW track (detected at most
      handoff_max_age_s) of the rider's height (within match_height_ratio) is
      within handoff_max_dist rider heights of the last box, the lock moves to
      it on the same frame. Covers the tracker re-starting the rider under a
      new id after a fast pan, where the box jumps farther than the gap-scaled
      re-acquire region reaches. The caller passes handoff_ok=False while a
      suspicion is open or the rider is down: a hand-off may keep the lock
      through an id switch, but it never ends a suspicion (only the original
      re-acquire can). Residual risk: a different rider-height person who
      appears within handoff_max_dist before the vanish rule fires takes the
      lock, and the fall is not seen.
    - rescue (see rescue()): while the locked track is missing, a person box
      the tracker did not report (below detector.conf, or unmatched) near the
      last box and of the rider's height stands in for it.
    - proxy (see proxy(), note_others(), follow()): inside an open vanish
      suspicion, a rider-shaped person box of any id near the rider's last
      tracked box stands in for the rider, unless someone else was seen near
      the rider lately. The session turns it on (rider_lock.proxy_conf).
    - rider-like election (elect_min_aspect, elect_edge_margin): the age lock
      counts only the time a track's box was upright and not cut by a frame
      edge. Measured on the clips it delayed the lock on riders filmed
      side-on (wide boxes) and lost warnings, so it is not recommended there.
    - challenger (challenge, see _challenger()): a picture-in-picture inset,
      a seated passenger or a mounted object stays put in the frame of a
      fixed camera, while a towed rider gets up out of the water and
      travels across the wake. When the lock holder has traveled less than
      challenge_static heights over the last challenge_window_s (static)
      while the machine is armed on it, has never traveled
      challenge_travel heights while it held the lock (challenge_spare_moved:
      a rider who stays put in the image, held in the pocket or followed by
      a panning camera, has moved that much getting up and keeps the
      lock), and another track has traveled at least challenge_travel
      heights over a history of challenge_min_span_s, is upright, is at
      least challenge_min_height and at most challenge_max_height of the
      frame tall and is not cut by a frame edge, the lock moves to that
      track. Only while armed: before arming the holder may be a swimmer
      waiting for a start (static by nature), and a released lock is
      re-elected anyway. The spare is per track: an inset commentator's box
      twitches past challenge_travel now and then, and the lock moving on
      to the next inset track id must not inherit that. So a holder that
      has not moved since it took the lock (footage that starts mid-ride
      with the rider already still in the image, or a still rider whose
      track the tracker restarts under a new id) can lose the lock to a
      moving bystander.
    - elect_skip_static: the age lock never elects a track that is static
      over a full window (an older static person no longer wins the lock).
    - relock (see try_relock()): after an alert, a tracked person box that has
      held the rider's height, stood upright, stayed uncut and at least
      relock_min_height of the frame tall, and stayed inside the proxy gate
      around the rider's last box for relock_persist_s, within
      relock_max_gap_s of the rider's last tracked frame, takes the lock.
      The session then re-arms the machine at once: the alarm was false
      and a fall that follows must alarm again.
    """

    roi: tuple[float, float, float, float] | None = None  # pixel coords
    reacquire_max_gap_s: float = 6.0
    policy: str = "state"  # "state" | "age"
    lock_after_s: float = 0.5  # "age": seconds of detection before a track can be locked
    tie_break: str = "order"  # "order" | "center" (see class docstring)
    frame_size: tuple[float, float] | None = None  # (width, height): the center tie-break
    warm: bool = False  # the session started mid-ride
    warm_lock_after_s: float | None = None  # first lock on a warm start; None = lock_after_s
    handoff: bool = False
    # Rider heights, center to center: a box split into upper and lower body
    # moves the center by about half a height; a quarter height of margin on top.
    handoff_max_dist: float = 0.75
    handoff_max_age_s: float = 1.0  # only a track this new can take the lock over
    # Rescue/hand-off: height within [r, 1/r] x rider height. 0.6 let a fallen
    # rider's late boxes through the rescue on the clips; 0.8 did not.
    match_height_ratio: float = 0.8
    rescue_max_dist: float = 0.5  # rider heights, from the last box to a rescue candidate
    # Rider-like election (age policy, off at 0): the age lock counts only the
    # time a track looked like a standing rider (features.upright and edge_cut with these
    # thresholds, and the edge test needs frame_size), so a swimmer waiting for a
    # start or a person cut off by the bottom frame edge is never elected.
    elect_min_aspect: float = 0.0
    elect_edge_margin: float = 0.0
    # Proxy return (see proxy()): the gate around the rider's last tracked box,
    # in rider heights, is proxy_dist + proxy_dist_rate x seconds since then.
    # The gate's clock starts at the last tracked frame, one frame before the
    # first missing one. A proxy return that clears before the alarm must
    # start by vanish_s + confirm_s - return_s after the first missing frame,
    # so with the candidate timing the gate reaches 0.5 + 1.0 x 0.467 = 0.967
    # rider heights at 15 fps (0.933 at 30 fps). A person who first appears
    # farther away than that cannot hide the alarm. The proxy runs only once
    # the suspicion is open (0.267 s after the last tracked frame at 15 fps),
    # so a return run ends 0.6 s after it at the earliest: a rider moving
    # sideways faster than about 1.8 rider heights per second leaves the gate
    # first (measured up to about 3 on streamsdev2) and the alarm stands.
    proxy_dist: float = 0.5
    proxy_dist_rate: float = 1.0
    proxy_height_ratio: float = 0.7  # height within [r, 1/r] x the rider's tracked height
    # 0 = off. Else a proxy box must be at least this tall for its width: a
    # standing rider. A fallen rider's body in the water is boxed wide.
    proxy_min_aspect: float = 0.0
    # 0 = off. Else no proxy while another person box (any id, tracked or not,
    # at or above the proxy floor, center outside the rider's box) was seen
    # within proxy_alone_dist rider heights of the tracked rider in the last
    # proxy_alone_s: with someone near, a rider-sized box near the rider's
    # last place may be them (see note_others()).
    proxy_alone_dist: float = 0.0
    proxy_alone_s: float = 10.0
    # False = off. Else after a suspicion cleared on boxes no track holds
    # (follow()), a proxy box must be held by a track until the locked track
    # is seen again: a rider who is really back is tracked within a few
    # frames, and a box the tracker never follows must not keep clearing
    # suspicions one after another.
    proxy_tracked_after_follow: bool = False
    # Challenger (off by default, see the class docstring and _challenger()).
    challenge: bool = False
    challenge_window_s: float = 6.0  # seconds of history the travel is measured over
    challenge_static: float = 0.1  # rider heights: a holder below this is static
    challenge_travel: float = 0.3  # rider heights: a challenger at or above this moves
    # A challenger's history must span this long before its travel counts, so
    # a box that is new on screen (a rider re-boxed after a stream freeze)
    # can win after a short look, while static needs the full window.
    challenge_min_span_s: float = 0.5
    challenge_min_aspect: float = 1.0  # a challenger is upright (height / width)
    challenge_edge_margin: float = 0.02  # ... and not cut by the bottom or a side edge
    # ... and at least this tall (fraction of the frame height). A towed
    # rider is a few meters behind the boat. A person this small in a boat
    # camera's frame is far away (on the shore, another boat), and pixel
    # jitter alone moves a tiny box by a large part of its height.
    challenge_min_height: float = 0.06
    # ... and at most this tall. A wakesurf rider rides a few meters behind
    # the transom, so on a stern or tower camera they are well under half
    # the frame tall. A person taller than this stands on the swim platform
    # or in the boat, near the camera. 0 = no upper bound.
    challenge_max_height: float = 0.5
    # True: a holder track that has traveled challenge_travel heights at any
    # time while it held the lock is never challenged (see the class docstring).
    challenge_spare_moved: bool = True
    elect_skip_static: bool = False
    # Relock after an alert (off by default, see try_relock()).
    relock: bool = False
    relock_persist_s: float = 0.3
    relock_max_gap_s: float = 2.0
    # A relock candidate is at least this tall (fraction of the frame
    # height), for the challenger's reason (challenge_min_height), and not
    # within relock_edge_margin of the bottom or a side edge (a person on
    # the swim platform or cut by the frame side).
    relock_min_height: float = 0.06
    relock_edge_margin: float = 0.02
    locked_id: int | None = None
    last_box: tuple[float, float, float, float] | None = None
    _lost_since: float | None = None
    # "age" bookkeeping: per track id, accumulated detected seconds and the
    # time it was last seen (time-based so it holds at any fps or stride).
    _seen_s: dict[int, float] = field(default_factory=dict)
    _ride_s: dict[int, float] = field(default_factory=dict)  # rider-like part of _seen_s
    _last_seen_t: dict[int, float] = field(default_factory=dict)
    _prev_t: float | None = None
    _locked_once: bool = False
    # (t, height px) of the locked rider's TRACKED boxes; rescued boxes never
    # enter it, so a slowly shrinking chain of rescues cannot lower the bar.
    _ref_hist: deque = field(default_factory=deque)
    _last_tracked_t: float = float("-inf")  # last frame the locked track itself was seen
    _rescue_anchor: tuple | None = None  # (t, box) of the last rescued box
    # Person track id -> last time it was seen on the same frame as the locked
    # rider (within COVISIBLE_KEEP_S): another person, never a stand-in for
    # the rider (proxy()).
    _covisible: dict = field(default_factory=dict)
    # Last time another person box was seen near the tracked rider (note_others()).
    _crowded_t: float = float("-inf")
    _followed: bool = False  # follow() ran since the locked track was last seen
    # Per person track id: (t, cx, cy, height, aspect, edge cut) of its boxes
    # over the last challenge_window_s (challenge, elect_skip_static).
    _motion: dict = field(default_factory=dict)
    # try_relock(): (track id, time it first qualified) of the current candidate.
    _relock_cand: tuple | None = None
    # Track ids that traveled challenge_travel heights while they held the
    # lock (challenge_spare_moved), since the lock was last released.
    _moved_ids: set = field(default_factory=set)
    # How the lock last changed hands on this select() call ("challenge" or
    # None), for the caller and the trace.
    switched: str | None = None

    def __post_init__(self) -> None:
        if self.policy not in ("state", "age"):
            raise ValueError(f"unknown rider lock policy {self.policy!r} (use 'state' or 'age')")
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(f"unknown rider lock tie_break {self.tie_break!r} (use {TIE_BREAKS})")
        for name in ("match_height_ratio", "proxy_height_ratio"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {getattr(self, name)}")
        if self.challenge_window_s <= 0:
            raise ValueError(f"challenge_window_s must be > 0, got {self.challenge_window_s}")

    def _tracks_motion(self) -> bool:
        return self.challenge or self.elect_skip_static

    def _update_motion(self, people: list[Track], t: float) -> None:
        """Record each person box (center, height, aspect, edge cut) and drop
        what is older than the window, and tracks gone that long."""
        keep = self.challenge_window_s + 1e-9
        for tr in people:
            x1, y1, x2, y2 = tr.xyxy
            h = max(y2 - y1, 1e-6)
            cut = False
            if self.frame_size is not None and self.challenge_edge_margin > 0:
                fw, fh = self.frame_size
                cut = edge_cut(self.challenge_edge_margin, bottom=y2 / fh, left=x1 / fw,
                               right=x2 / fw)
            hist = self._motion.setdefault(tr.track_id, deque())
            hist.append((t, (x1 + x2) / 2, (y1 + y2) / 2, h, h / max(x2 - x1, 1e-6), cut))
            while hist and hist[0][0] < t - keep:
                hist.popleft()
        for tid in [k for k, v in self._motion.items() if not v or v[-1][0] < t - keep]:
            del self._motion[tid]

    def travel(self, track_id: int, t: float) -> tuple[float, float] | None:
        """(travel, span) of a track over the last challenge_window_s: the
        range of its box center, binned by TRAVEL_BIN_S and taken along the
        axis that moved more, in units of its median height; span is the time
        its samples cover. None without at least two samples."""
        hist = self._motion.get(track_id)
        if not hist:
            return None
        win = [s for s in hist if s[0] >= t - self.challenge_window_s - 1e-9]
        if len(win) < 2:
            return None
        bins: dict[int, list] = {}
        for s in win:
            bins.setdefault(int((t - s[0]) / TRAVEL_BIN_S + 1e-9), []).append(s)
        cx = [sum(s[1] for s in b) / len(b) for b in bins.values()]
        cy = [sum(s[2] for s in b) / len(b) for b in bins.values()]
        h = statistics.median(s[3] for s in win)
        return max(max(cx) - min(cx), max(cy) - min(cy)) / h, win[-1][0] - win[0][0]

    def is_static(self, track_id: int, t: float) -> bool:
        """Seen across (nearly) the whole window and traveled less than
        challenge_static rider heights. One bin of slack: a track whose
        first box is up to TRAVEL_BIN_S short of the window still counts."""
        tv = self.travel(track_id, t)
        return (
            tv is not None
            and tv[1] >= self.challenge_window_s - TRAVEL_BIN_S - 1e-9
            and tv[0] < self.challenge_static
        )

    def _moved(self, track_id: int, t: float) -> bool:
        """Traveled at least challenge_travel heights over a history that
        spans challenge_min_span_s."""
        tv = self.travel(track_id, t)
        return (
            tv is not None
            and tv[1] >= self.challenge_min_span_s - 1e-9
            and tv[0] >= self.challenge_travel
        )

    def _riding_like(self, track_id: int, t: float) -> bool:
        """A challenger: moved (_moved()), upright on at least
        CHALLENGE_UPRIGHT_SHARE of its frames in the window, and its latest
        box between challenge_min_height and challenge_max_height of the
        frame tall (needs the frame size) and not cut by the bottom or a
        side frame edge."""
        if not self._moved(track_id, t):
            return False
        win = [s for s in self._motion[track_id] if s[0] >= t - self.challenge_window_s - 1e-9]
        if win[-1][5]:
            return False
        if self.frame_size is not None:
            fh = self.frame_size[1]
            if win[-1][3] < self.challenge_min_height * fh:
                return False
            if self.challenge_max_height > 0 and win[-1][3] > self.challenge_max_height * fh:
                return False
        up = sum(1 for s in win if upright(s[4], self.challenge_min_aspect))
        return up >= CHALLENGE_UPRIGHT_SHARE * len(win) - 1e-9

    def _challenger(self, people: list[Track], current: Track | None, t: float) -> Track | None:
        """The track that should take the lock from a holder that is present,
        static and (with challenge_spare_moved) has not moved since the lock
        began: among the riding-like tracks old enough to lock, the one
        detected longest."""
        if current is None or not self.is_static(current.track_id, t):
            return None
        if self.challenge_spare_moved and current.track_id in self._moved_ids:
            return None
        ready = [
            tr for tr in people
            if tr.track_id != self.locked_id
            and self._seen_s.get(tr.track_id, 0.0) >= self.lock_after_s - 1e-9
            and self._riding_like(tr.track_id, t)
        ]
        if not ready:
            return None
        return max(ready, key=lambda tr: (self._seen_s.get(tr.track_id, 0.0), tr.hits))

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

    def _update_ages(self, people: list[Track], t: float) -> None:
        """Accumulate each person track's detected time: a track seen on this
        call and the previous one earns the interval between them."""
        prev = self._prev_t
        filtered = self._elect_filtered()
        for tr in people:
            tid = tr.track_id
            if prev is not None and self._last_seen_t.get(tid) == prev:
                self._seen_s[tid] = self._seen_s.get(tid, 0.0) + (t - prev)
                if filtered and self._rider_like(tr):
                    self._ride_s[tid] = self._ride_s.get(tid, 0.0) + (t - prev)
            else:
                self._seen_s.setdefault(tid, 0.0)
            if filtered:
                self._ride_s.setdefault(tid, 0.0)
            self._last_seen_t[tid] = t
        self._prev_t = t
        stale = [tid for tid, seen in self._last_seen_t.items() if t - seen > 10.0]
        for tid in stale:
            self._last_seen_t.pop(tid, None)
            self._seen_s.pop(tid, None)
            self._ride_s.pop(tid, None)

    def _elect_filtered(self) -> bool:
        return self.elect_min_aspect > 0 or self.elect_edge_margin > 0

    def _rider_like(self, tr: Track) -> bool:
        """Upright (elect_min_aspect) and not cut by a frame edge (elect_edge_margin)."""
        x1, y1, x2, y2 = tr.xyxy
        if not upright((y2 - y1) / max(x2 - x1, 1e-6), self.elect_min_aspect):
            return False
        if self.frame_size is None:
            return True
        w, h = self.frame_size
        return not edge_cut(self.elect_edge_margin, y2 / h, y1 / h, x1 / w, x2 / w)

    def _elect_age(self, tid: int) -> float:
        """Detected seconds that count toward the age lock."""
        return (self._ride_s if self._elect_filtered() else self._seen_s).get(tid, 0.0)

    def seen_seconds(self, track_id: int) -> float:
        """Accumulated detected time of a track ("age" policy bookkeeping)."""
        return self._seen_s.get(track_id, 0.0)

    def rider_height(self) -> float | None:
        """Median height (px) of the locked rider's tracked boxes over the
        RIDER_REF_WINDOW_S ending at the last tracked frame; None before any."""
        if not self._ref_hist:
            return None
        return statistics.median(h for _, h in self._ref_hist)

    def _note_rider_box(self, box: tuple, t: float) -> None:
        self._followed = False
        self._last_tracked_t = t
        self._ref_hist.append((t, box[3] - box[1]))
        while self._ref_hist and self._ref_hist[0][0] < t - RIDER_REF_WINDOW_S - 1e-9:
            self._ref_hist.popleft()

    def _height_ok(self, box: tuple, ref_h: float) -> bool:
        r = self.match_height_ratio
        return r * ref_h <= box[3] - box[1] <= ref_h / r

    def _handoff_candidate(self, people: list[Track]) -> Track | None:
        ref_h = self.rider_height()
        if ref_h is None or self.last_box is None:
            return None
        near = [
            tr
            for tr in people
            if self._seen_s.get(tr.track_id, 0.0) <= self.handoff_max_age_s + 1e-9
            and self._height_ok(tr.xyxy, ref_h)
            and _dist(tr.xyxy, self.last_box) <= self.handoff_max_dist * ref_h
        ]
        if not near:
            return None
        return min(near, key=lambda tr: _dist(tr.xyxy, self.last_box))

    def _center_point(self) -> tuple[float, float] | None:
        if self.roi is not None:
            return _center(self.roi)
        if self.frame_size is not None:
            return self.frame_size[0] / 2, self.frame_size[1] / 2
        return None

    def _elect(self, ready: list[Track]) -> Track:
        """The age-lock election among tracks old enough to lock."""
        age = self._elect_age
        best = max(ready, key=lambda tr: (age(tr.track_id), tr.hits))
        point = self._center_point() if self.tie_break == "center" else None
        if point is None:
            return best
        oldest = age(best.track_id)
        tied = [tr for tr in ready if age(tr.track_id) >= oldest - AGE_TIE_S - 1e-9]
        if len(tied) < 2:
            return best
        px, py = point
        return min(
            tied, key=lambda tr: (_center(tr.xyxy)[0] - px) ** 2 + (_center(tr.xyxy)[1] - py) ** 2
        )

    def select(
        self, tracks: list[Track], t: float, riding: bool, handoff_ok: bool = True,
        challenge_ok: bool = False,
    ) -> Track | None:
        """The rider's track this frame, or None. `handoff_ok` False (a
        suspicion is open or the rider is down) disables the hand-off only.
        `challenge_ok` (the machine is armed: RIDING) lets the challenger
        move the lock, read only with the challenger on."""
        people = [
            tr for tr in tracks if tr.matched and tr.cls in PERSON_CLASSES and self._in_roi(tr)
        ]
        if self.policy == "age" or self.handoff:
            self._update_ages(people, t)
        if self._tracks_motion():
            self._update_motion(people, t)
        self.switched = None

        if self.locked_id is not None:
            current = next((tr for tr in people if tr.track_id == self.locked_id), None)
            if self.challenge and challenge_ok:
                rival = self._challenger(people, current, t)
                if rival is not None:
                    self.lock(rival)
                    self._note_rider_box(rival.xyxy, t)
                    self._moved_ids.add(rival.track_id)  # it moved: _riding_like()
                    self.switched = "challenge"
                    return rival
            if current is not None:
                self._relock_cand = None
                if (
                    self.challenge
                    and current.track_id not in self._moved_ids
                    and self._moved(current.track_id, t)
                ):
                    self._moved_ids.add(current.track_id)
                for tr in people:
                    if tr is not current:
                        self._covisible[tr.track_id] = t
                if len(self._covisible) > 64:
                    self._covisible = {k: v for k, v in self._covisible.items()
                                       if v >= t - COVISIBLE_KEEP_S}
                self.last_box = current.xyxy
                self._lost_since = None
                self._note_rider_box(current.xyxy, t)
                return current
            if self._lost_since is None:
                self._lost_since = t
            gap = t - self._lost_since
            candidate = self._reacquire_candidate(people, gap)
            if candidate is None and self.handoff and handoff_ok:
                candidate = self._handoff_candidate(people)
            if candidate is not None:
                self.locked_id = candidate.track_id
                self.last_box = candidate.xyxy
                self._lost_since = None
                self._note_rider_box(candidate.xyxy, t)
                return candidate
            if gap > self.reacquire_max_gap_s and not riding:
                self.unlock()
            return None

        if self.policy == "age":
            need = self.lock_after_s
            if self.warm and not self._locked_once and self.warm_lock_after_s is not None:
                need = self.warm_lock_after_s
            ready = [tr for tr in people if self._elect_age(tr.track_id) >= need - 1e-9]
            if self.elect_skip_static:
                ready = [tr for tr in ready if not self.is_static(tr.track_id, t)]
            if not ready:
                return None  # nobody established yet: no rider box this frame
            best = self._elect(ready)
            self.lock(best)
            self._note_rider_box(best.xyxy, t)
            return best

        if not people:
            return None
        best = max(people, key=lambda tr: tr.hits)
        self.last_box = best.xyxy
        return best

    def rescue(self, candidates: list[Detection], tracks: list[Track], t: float) -> Track | None:
        """A stand-in box for the locked rider while its track is missing.

        `candidates` are person boxes the tracker did not report as the rider:
        low-confidence boxes and boxes it left unmatched. One is accepted when
        it is within rescue_max_dist rider heights of the rider's last box, its
        height is within match_height_ratio of the rider's tracked height, and
        it does not belong to another tracked person. The height test is what
        keeps a fallen rider's small swimmer box from hiding the fall. The
        returned Track carries the locked id. A rescue leaves the re-acquire
        state (last_box, the lost-since clock) alone: anchoring re-acquisition
        on a rescued box let the loose area test there hand the lock to a
        sinking swimmer track. Consecutive rescues chain from their own anchor.
        """
        if self.locked_id is None or self.last_box is None:
            return None
        ref_h = self.rider_height()
        if ref_h is None:
            return None
        anchor = self.last_box
        if self._rescue_anchor is not None and self._rescue_anchor[0] >= self._last_tracked_t:
            anchor = self._rescue_anchor[1]
        others = [
            tr.xyxy for tr in tracks
            if tr.matched and tr.cls in PERSON_CLASSES and tr.track_id != self.locked_id
        ]
        best, best_d = None, self.rescue_max_dist * ref_h + 1e-9
        for d in candidates:
            if d.cls not in PERSON_CLASSES:
                continue
            if self.roi is not None:
                cx, cy = _center(d.xyxy)
                x1, y1, x2, y2 = self.roi
                if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                    continue
            if not self._height_ok(d.xyxy, ref_h):
                continue
            dd = _dist(d.xyxy, anchor)
            if dd > best_d:
                continue
            if any(iou(d.xyxy, o) >= RESCUE_OTHER_IOU for o in others):
                continue
            best, best_d = d, dd
        if best is None:
            return None
        self._rescue_anchor = (t, best.xyxy)
        return Track(
            track_id=self.locked_id, xyxy=best.xyxy, cls=best.cls, conf=best.conf, hits=0
        )

    def proxy(
        self, candidates: list[Detection], tracks: list[Track], t: float
    ) -> Track | None:
        """A stand-in for the locked rider while a suspicion is open and the
        locked track is missing: the person box (any id, tracked or not) of the
        rider's height (proxy_height_ratio of the tracked height) nearest the
        rider's last tracked box, within proxy_dist + proxy_dist_rate x (time
        since that box) rider heights, center to center. Only when that last
        box was itself at rider height: the rider blinked out standing.

        The tracker often restarts a fast-moving rider under a new id, or
        drops a confident box it could not associate, so the rider is boxed
        but under no id the lock follows. The caller passes only boxes at or
        above its confidence floor. Unlike rescue() it ignores track
        ownership and anchors on the last TRACKED box, so the gate widens with
        the time the rider has been gone. A box held by a track that was seen
        on the same frame as the rider (another person who was already there)
        is never a stand-in. With proxy_min_aspect the box must be upright,
        and with proxy_alone_dist there is no proxy at all while another
        person was seen near the rider (note_others()). It never moves the
        lock itself. The returned Track carries the locked id."""
        if self.locked_id is None or self.last_box is None:
            return None
        ref_h = self.rider_height()
        if ref_h is None:
            return None
        if self.proxy_alone_dist > 0 and t - self._crowded_t <= self.proxy_alone_s + 1e-9:
            return None
        r = self.proxy_height_ratio
        if self.last_box[3] - self.last_box[1] < r * ref_h:
            # The box was already short when it went: the rider was going
            # down (a crouch or a fall), not blinking out while standing.
            return None
        gap = max(0.0, t - self._last_tracked_t)
        best, best_d = None, (self.proxy_dist + self.proxy_dist_rate * gap) * ref_h + 1e-9
        others = [
            tr.xyxy for tr in tracks
            if tr.matched and tr.cls in PERSON_CLASSES
            and self._covisible.get(tr.track_id, float("-inf")) >= t - COVISIBLE_KEEP_S
        ]
        for d in candidates:
            if d.cls not in PERSON_CLASSES or not self._box_in_roi(d.xyxy):
                continue
            if not self._proxy_shape_ok(d.xyxy, ref_h):
                continue
            if self.proxy_tracked_after_follow and self._followed and not any(
                tr.matched and tr.cls in PERSON_CLASSES and tr.track_id != self.locked_id
                and iou(d.xyxy, tr.xyxy) >= RESCUE_OTHER_IOU for tr in tracks
            ):
                continue  # untracked, and the last clear was on untracked boxes
            dd = _dist(d.xyxy, self.last_box)
            if dd > best_d:
                continue
            if any(iou(d.xyxy, o) >= RESCUE_OTHER_IOU for o in others):
                continue
            best, best_d = d, dd
        if best is None:
            return None
        return Track(
            track_id=self.locked_id, xyxy=best.xyxy, cls=best.cls, conf=best.conf, hits=0
        )

    def try_relock(self, tracks: list[Track], t: float) -> Track | None:
        """After an alert, while the locked track is missing: a tracked person
        box that looks like the rider still up takes the lock.

        The candidate is a matched person track (any id but the locked one)
        that was never seen beside the rider (another person), whose box has
        the rider's height (proxy_height_ratio of the tracked height), is
        upright (proxy_min_aspect), is at least relock_min_height of the frame
        tall, is not within relock_edge_margin of the bottom or a side frame
        edge, and lies within the proxy gate (proxy_dist + proxy_dist_rate x
        seconds since the rider's last tracked box, in rider heights) of that
        box, no later than relock_max_gap_s after it. It must qualify on every
        frame for relock_persist_s (the same track throughout: a pending
        candidate is dropped when another track qualifies instead, when no
        track qualifies, and when the locked track is seen again). Anything
        left in the water after a fall falls behind the boat and its box
        shrinks out of the height band within a fraction of a second, and a
        swimmer's head is squat, so only a rider who is still up passes.
        Returns the track (now locked) or None."""
        if self.locked_id is None or self.last_box is None:
            self._relock_cand = None
            return None
        ref_h = self.rider_height()
        gap = t - self._last_tracked_t
        if ref_h is None or gap > self.relock_max_gap_s + 1e-9:
            self._relock_cand = None
            return None
        reach = (self.proxy_dist + self.proxy_dist_rate * max(gap, 0.0)) * ref_h + 1e-9
        best, best_d = None, reach
        for tr in tracks:
            if not tr.matched or tr.cls not in PERSON_CLASSES or tr.track_id == self.locked_id:
                continue
            if not self._box_in_roi(tr.xyxy) or not self._proxy_shape_ok(tr.xyxy, ref_h):
                continue
            if self._covisible.get(tr.track_id, float("-inf")) >= t - COVISIBLE_KEEP_S:
                continue
            if self.frame_size is not None:
                fw, fh = self.frame_size
                x1, y1, x2, y2 = tr.xyxy
                if y2 - y1 < self.relock_min_height * fh - 1e-9:
                    continue
                if edge_cut(self.relock_edge_margin, bottom=y2 / fh, left=x1 / fw,
                            right=x2 / fw):
                    continue
            dd = _dist(tr.xyxy, self.last_box)
            if dd <= best_d:
                best, best_d = tr, dd
        if best is None:
            self._relock_cand = None
            return None
        if self._relock_cand is None or self._relock_cand[0] != best.track_id:
            self._relock_cand = (best.track_id, t)
        if t - self._relock_cand[1] < self.relock_persist_s - 1e-9:
            return None
        self._relock_cand = None
        self.lock(best)
        self._note_rider_box(best.xyxy, t)
        return best

    def _proxy_shape_ok(self, box: tuple, ref_h: float) -> bool:
        """A box shaped like the standing rider: height within [r, 1/r] x the
        rider's tracked height (r = proxy_height_ratio) and, with
        proxy_min_aspect on, at least that tall for its width (a fallen
        rider's body in the water is boxed wide)."""
        r = self.proxy_height_ratio
        h = box[3] - box[1]
        if not r * ref_h <= h <= ref_h / r:
            return False
        return h >= self.proxy_min_aspect * (box[2] - box[0])

    def _box_in_roi(self, box: tuple) -> bool:
        if self.roi is None:
            return True
        cx, cy = _center(box)
        x1, y1, x2, y2 = self.roi
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def note_others(self, boxes: list[Detection], t: float) -> None:
        """Proxy bookkeeping (proxy_alone_dist): on a frame where the locked
        rider's own track was seen (select() at time t), note whether another
        person box lies within proxy_alone_dist rider heights of the rider,
        center to center. `boxes` are every person box the proxy could use,
        tracked or not, so a person the tracker drops or renumbers still
        counts. Only boxes the proxy itself would take for the rider count
        (_proxy_shape_ok): a small or odd box near the rider (a part box, a
        head in the water, spray) could never stand in for them. A box whose
        center lies inside the rider's box is the rider's own (a duplicate)."""
        if self.proxy_alone_dist <= 0 or self.locked_id is None or self.last_box is None:
            return
        if self._last_tracked_t != t:
            return  # the rider's track was not seen on this frame
        ref_h = self.rider_height()
        if ref_h is None:
            return
        rb = self.last_box
        reach = self.proxy_alone_dist * ref_h + 1e-9
        for d in boxes:
            if d.cls not in PERSON_CLASSES or not self._box_in_roi(d.xyxy):
                continue
            cx, cy = _center(d.xyxy)
            if rb[0] <= cx <= rb[2] and rb[1] <= cy <= rb[3]:
                continue
            if self._proxy_shape_ok(d.xyxy, ref_h) and _dist(d.xyxy, rb) <= reach:
                self._crowded_t = t
                return

    def follow(self, box: tuple, t: float) -> None:
        """The locked rider was verified at `box` at time t by boxes no track
        holds (a suspicion cleared on proxies): re-acquisition and the proxy
        gate restart from there. The rider's reference height is left alone,
        so stand-in boxes never set the height later boxes are held to."""
        self.last_box = box
        self._last_tracked_t = t
        self._lost_since = t
        self._rescue_anchor = None
        self._followed = True

    def lock(self, track: Track) -> None:
        """Lock onto a specific track — records its box atomically so a stale
        last_box from a different pre-lock election can't hijack re-acquisition."""
        if track.track_id != self.locked_id:
            self._ref_hist.clear()
            self._rescue_anchor = None
        self._followed = False
        self._relock_cand = None
        self.locked_id = track.track_id
        self.last_box = track.xyxy
        self._lost_since = None
        self._locked_once = True

    def unlock(self) -> None:
        self._covisible.clear()
        self._crowded_t = float("-inf")
        self._followed = False
        self._relock_cand = None
        self._moved_ids.clear()
        self.locked_id = None
        self._lost_since = None
        self._ref_hist.clear()
        self._rescue_anchor = None
