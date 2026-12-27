"""One run of the per-frame logic, decoupled from video decoding.

detections -> tracker -> rider selection/lock -> features -> decision machine.

FallDetectionPipeline.process_video drives a DetectionSession frame by frame;
an evaluation harness can drive the same object from cached detections and
get identical events without decoding a single frame. Side effects that need
the outside world (alert sounds, clip saving, overlays) stay with the caller.

Pure Python like the rest of the core: cv2 is only touched for the optional
splash score, and only when a frame is supplied and the machine uses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dwell_machine import AbsenceDwellMachine, DwellConfig
from .evidence import EvidenceConfig, EvidenceMachine
from .features import Detection, FeatureExtractor, FrameFeatures, compute_splash_score, iou
from .rider import RiderCheckConfig
from .state_machine import Event, EventStateMachine, RiderState, StateMachineConfig
from .tracker import (
    PERSON_CLASSES,
    TIE_BREAKS,
    ByteTrackWrapper,
    RiderSelector,
    SimpleIoUTracker,
    Track,
)
from .watch import Watch

# States in which the run is "hot": splash analysis matters and the lock must
# hold through gaps.
HOT_STATES = (RiderState.RIDING, RiderState.FALL_SUSPECTED, RiderState.RIDER_DOWN)

DECISION_LOGICS = ("rule", "dwell", "evidence")
LOCK_POLICIES = ("state", "age")
RIDER_ID = 1  # logic "evidence": the rider's box carries this id, other people count up from it
RESCUE_MIN_CONF = 0.05  # the lowest confidence the detection caches keep

# rider_lock keys -> (SessionSettings field, default). Every default reproduces
# the original behavior; see RiderSelector for what each one does.
_LOCK_KEYS = {
    "lock_after_s": ("lock_after_s", 0.5),
    "reacquire_max_gap_s": ("reacquire_max_gap_s", 6.0),
    "tie_break": ("tie_break", "order"),
    "warm_lock_after_s": ("warm_lock_after_s", None),
    "handoff": ("handoff", False),
    "handoff_max_dist": ("handoff_max_dist", 0.75),
    "handoff_max_age_s": ("handoff_max_age_s", 1.0),
    "rescue_conf": ("rescue_conf", 0.0),
    "rescue_max_dist": ("rescue_max_dist", 0.5),
    "match_height_ratio": ("match_height_ratio", 0.8),
    "elect_min_aspect": ("elect_min_aspect", 0.0),
    "elect_edge_margin": ("elect_edge_margin", 0.0),
    "proxy_conf": ("proxy_conf", 0.0),
    "proxy_dist": ("proxy_dist", 0.5),
    "proxy_dist_rate": ("proxy_dist_rate", 1.0),
    "proxy_height_ratio": ("proxy_height_ratio", 0.7),
    "proxy_min_aspect": ("proxy_min_aspect", 0.0),
    "proxy_alone_dist": ("proxy_alone_dist", 0.0),
    "proxy_alone_s": ("proxy_alone_s", 10.0),
    "proxy_tracked_after_follow": ("proxy_tracked_after_follow", False),
    "challenge": ("challenge", False),
    "challenge_window_s": ("challenge_window_s", 6.0),
    "challenge_static": ("challenge_static", 0.1),
    "challenge_travel": ("challenge_travel", 0.3),
    "challenge_min_span_s": ("challenge_min_span_s", 0.5),
    "challenge_min_aspect": ("challenge_min_aspect", 1.0),
    "challenge_edge_margin": ("challenge_edge_margin", 0.02),
    "challenge_min_height": ("challenge_min_height", 0.06),
    "challenge_max_height": ("challenge_max_height", 0.5),
    "challenge_spare_moved": ("challenge_spare_moved", True),
    "elect_skip_static": ("elect_skip_static", False),
    "relock": ("relock", False),
    "relock_persist_s": ("relock_persist_s", 0.3),
    "relock_max_gap_s": ("relock_max_gap_s", 2.0),
    "relock_min_height": ("relock_min_height", 0.06),
    "relock_edge_margin": ("relock_edge_margin", 0.02),
}
# Decision states in which the lock hand-off is off: a hand-off must never end
# an open suspicion or stand in for a rider who is down.
NO_HANDOFF_STATES = (RiderState.FALL_SUSPECTED, RiderState.RIDER_DOWN, RiderState.RECOVERY)
TRACKER_KINDS = ("bytetrack", "simple")
# ByteTrack's second (low-score) association reads only boxes above this
# confidence (fixed inside supervision's ByteTrack).
BYTETRACK_LOW_MIN = 0.1
BYTETRACK_MATCH_DEFAULT = 0.8  # supervision's minimum_matching_threshold default


def split_detections(detections: list[Detection], conf: float) -> tuple[list, list]:
    """(boxes at or above `conf`, boxes below it). A live run with the rider
    rescue or the tracker's low boxes on runs the detector at the lower floor
    and splits its output here; a replay splits cached boxes the same way, so
    both feed step() alike."""
    strong = [d for d in detections if d.conf >= conf]
    weak = [d for d in detections if d.conf < conf]
    return strong, weak


@dataclass
class StepResult:
    """Everything one step produced, for callers that render or score it."""

    t: float
    tracks: list[Track]
    primary: Track | None
    features: FrameFeatures
    events: list[Event]
    state: RiderState
    locked_id: int | None = None
    frame_idx: int | None = None  # set by process_video; None when replaying
    rescued: bool = False  # primary is a rescued box, not a tracker output
    proxied: bool = False  # primary is a proxy box (RiderSelector.proxy)
    cut_off: bool | None = None  # logic "evidence": the rider is cut off by the bottom edge (None: no rider)


@dataclass
class SessionSettings:
    """The config-derived choices a session needs, parsed once per pipeline."""

    # "rule" (EventStateMachine) | "dwell" (AbsenceDwellMachine) | "evidence"
    # (EvidenceMachine: no tracker and no lock, the rider check says on every
    # frame whether somebody is riding).
    logic: str = "rule"
    lock_policy: str = "state"  # "state" | "age"
    lock_after_s: float = 0.5
    reacquire_max_gap_s: float = 6.0
    tie_break: str = "order"
    warm_lock_after_s: float | None = None
    handoff: bool = False
    handoff_max_dist: float = 0.75
    handoff_max_age_s: float = 1.0
    rescue_conf: float = 0.0  # 0 = rescue off; else the lowest box confidence it may use
    rescue_max_dist: float = 0.5
    match_height_ratio: float = 0.8
    # Age lock: count only the time a track looked like a standing rider
    # (see RiderSelector, features.upright and features.edge_cut); 0 = off.
    elect_min_aspect: float = 0.0
    elect_edge_margin: float = 0.0
    # Proxy return (dwell logic only), 0 = off: while a vanish suspicion is
    # open and the locked track is missing, a person box at or above this
    # confidence, of the rider's height, near the rider's last tracked box
    # stands in for the rider whatever its id (RiderSelector.proxy). When the
    # suspicion clears on such a box and a track holds it, the lock moves to
    # that track.
    proxy_conf: float = 0.0
    proxy_dist: float = 0.5
    proxy_dist_rate: float = 1.0
    proxy_height_ratio: float = 0.7
    # 0 = off: a proxy box must be this tall for its width (a standing rider).
    proxy_min_aspect: float = 0.0
    # 0 = off: no proxy while another person was seen within this many rider
    # heights of the tracked rider in the last proxy_alone_s seconds.
    proxy_alone_dist: float = 0.0
    proxy_alone_s: float = 10.0
    # False = off: after a clear on boxes no track holds, the next proxy box
    # must be held by a track until the rider's own track is seen again.
    proxy_tracked_after_follow: bool = False
    # Challenger, off by default (RiderSelector): while the machine is armed
    # (RIDING), the lock moves from a holder that is static over
    # challenge_window_s and has not moved since the lock began to a track
    # that travels, is upright, is neither tiny nor near-camera tall and is
    # not cut by a frame edge. Never while a suspicion is open or the rider
    # is down: a new box must not end a suspicion, only the rider's return
    # can. At a switch the machine drops the previous holder's box history
    # and arms again on the new holder (AbsenceDwellMachine.rebase).
    challenge: bool = False
    challenge_window_s: float = 6.0
    challenge_static: float = 0.1
    challenge_travel: float = 0.3
    challenge_min_span_s: float = 0.5
    challenge_min_aspect: float = 1.0
    challenge_edge_margin: float = 0.02
    challenge_min_height: float = 0.06
    challenge_max_height: float = 0.5
    challenge_spare_moved: bool = True
    # False = off: the age lock skips tracks that are static over a full window.
    elect_skip_static: bool = False
    # Relock after an alert, off by default (dwell logic only, see
    # RiderSelector.try_relock): a tracked rider-shaped box near the rider's
    # last box takes the lock and the machine re-arms at once.
    relock: bool = False
    relock_persist_s: float = 0.3
    relock_max_gap_s: float = 2.0
    relock_min_height: float = 0.06
    relock_edge_margin: float = 0.02
    assume_upright: bool = False
    tracker_kind: str = "bytetrack"
    # detector.conf: boxes at or above it are "strong" (see split_detections).
    det_conf: float = 0.25
    # tracker.low_conf: 0 = off. Else ByteTrack also gets the boxes from this
    # confidence up to det_conf, which only its second association reads: they
    # extend a track that was matched on the previous frame (plain IoU >= 0.5
    # with its predicted box) and never start one. This is the low-score pass
    # ByteTrack is built around. With the detector filtered at det_conf it
    # never received a box.
    tracker_low_conf: float = 0.0
    # tracker.match_thresh: ByteTrack's first-association cost limit. The cost
    # is 1 - IoU x confidence, so at 0.8 a box at confidence 0.3 must overlap
    # the predicted box by IoU 0.67 to continue its track.
    tracker_match_thresh: float = BYTETRACK_MATCH_DEFAULT
    sm_config: StateMachineConfig = field(default_factory=StateMachineConfig)
    dwell_config: DwellConfig = field(default_factory=DwellConfig)
    evidence_config: EvidenceConfig = field(default_factory=EvidenceConfig)
    rider_check: RiderCheckConfig = field(default_factory=RiderCheckConfig)

    @classmethod
    def from_config(cls, config: dict) -> "SessionSettings":
        """Read the decision/rider_lock/features/tracker sections. Missing
        sections keep the original behavior (rule machine, state lock)."""
        decision = config.get("decision") or {}
        lock = config.get("rider_lock") or {}
        feats = config.get("features") or {}
        logic = decision.get("logic", "rule")
        if logic not in DECISION_LOGICS:
            raise ValueError(f"decision.logic must be one of {DECISION_LOGICS}, got {logic!r}")
        policy = lock.get("policy", "state")
        if policy not in LOCK_POLICIES:
            raise ValueError(f"rider_lock.policy must be one of {LOCK_POLICIES}, got {policy!r}")
        unknown = set(lock) - {"policy", *_LOCK_KEYS}
        if unknown:
            raise ValueError(f"unknown rider_lock config keys: {sorted(unknown)}")
        unknown = set(feats) - {"assume_upright"}
        if unknown:
            raise ValueError(f"unknown features config keys: {sorted(unknown)}")
        opts = {}
        for key, (name, default) in _LOCK_KEYS.items():
            v = lock.get(key, default)
            if isinstance(default, bool):
                if not isinstance(v, bool):
                    raise ValueError(f"rider_lock.{key} must be true or false, got {v!r}")
            elif isinstance(default, float) or (default is None and v is not None):
                v = float(v)
            opts[name] = v
        if opts["tie_break"] not in TIE_BREAKS:
            raise ValueError(f"rider_lock.tie_break must be one of {TIE_BREAKS}, got "
                             f"{opts['tie_break']!r}")
        for key in ("rescue_conf", "proxy_conf"):
            if opts[key] and opts[key] < RESCUE_MIN_CONF - 1e-12:
                raise ValueError(f"rider_lock.{key} must be 0 (off) or at least "
                                 f"{RESCUE_MIN_CONF}, got {opts[key]}")
        for key in ("proxy_dist", "proxy_dist_rate", "proxy_min_aspect", "proxy_alone_dist",
                    "proxy_alone_s", "challenge_static", "challenge_travel",
                    "challenge_min_span_s", "challenge_min_height",
                    "challenge_max_height", "challenge_min_aspect",
                    "challenge_edge_margin", "relock_persist_s", "relock_max_gap_s",
                    "relock_min_height", "relock_edge_margin"):
            if opts[key] < 0:
                raise ValueError(f"rider_lock.{key} must be >= 0, got {opts[key]}")
        if opts["challenge_window_s"] <= 0:
            raise ValueError("rider_lock.challenge_window_s must be > 0")
        # Logic "evidence" has no lock and reads none of these keys.
        if (opts["challenge"] or opts["elect_skip_static"] or opts["relock"]) and (
            logic != "evidence" and (policy != "age" or logic != "dwell")
        ):
            raise ValueError("rider_lock.challenge, elect_skip_static and relock need "
                             "rider_lock.policy age and decision.logic dwell")
        for key in ("match_height_ratio", "proxy_height_ratio"):
            if not 0.0 < opts[key] <= 1.0:
                raise ValueError(f"rider_lock.{key} must be in (0, 1]")
        trk = config.get("tracker") or {}
        unknown = set(trk) - {"kind", "low_conf", "match_thresh"}
        if unknown:
            raise ValueError(f"unknown tracker config keys: {sorted(unknown)}")
        kind = trk.get("kind", "bytetrack")
        if kind not in TRACKER_KINDS:
            raise ValueError(f"tracker.kind must be one of {TRACKER_KINDS}, got {kind!r}")
        det_conf = float((config.get("detector") or {}).get("conf", 0.25))
        low_conf = float(trk.get("low_conf", 0.0))
        if low_conf and not BYTETRACK_LOW_MIN - 1e-12 <= low_conf < det_conf:
            raise ValueError(f"tracker.low_conf must be 0 (off) or in [{BYTETRACK_LOW_MIN}, "
                             f"detector.conf={det_conf}), got {low_conf}")
        match_thresh = float(trk.get("match_thresh", BYTETRACK_MATCH_DEFAULT))
        if not 0.0 < match_thresh < 1.0:
            raise ValueError(f"tracker.match_thresh must be in (0, 1), got {match_thresh}")
        return cls(
            logic=logic,
            lock_policy=policy,
            **opts,
            assume_upright=bool(feats.get("assume_upright", False)),
            tracker_kind=kind,
            det_conf=det_conf,
            tracker_low_conf=low_conf,
            tracker_match_thresh=match_thresh,
            sm_config=StateMachineConfig.from_dict(config.get("state_machine") or {}),
            dwell_config=DwellConfig.from_dict(config.get("dwell") or {}),
            evidence_config=EvidenceConfig.from_dict(config.get("evidence") or {}),
            rider_check=RiderCheckConfig.from_dict(config.get("rider_check") or {}),
        )

    @property
    def weak_floor(self) -> float:
        """The lowest box confidence any consumer reads: det_conf, or the
        rescue, proxy or tracker low-box floor when one is on and lower. Boxes below
        det_conf travel in step()'s `weak` list."""
        if self.logic == "evidence":
            return min(self.det_conf, self.rider_check.min_conf)
        floors = [f for f in (self.rescue_conf, self.tracker_low_conf, self.proxy_conf) if f > 0]
        return min([self.det_conf, *floors])


def make_tracker(kind: str, fps: float, settings: SessionSettings | None = None):
    """The configured tracker. Without `settings` (or with its tracker keys at
    their defaults) ByteTrack runs with supervision's own defaults."""
    if kind == "simple":
        return SimpleIoUTracker()
    kwargs = {}
    if settings is not None:
        if settings.tracker_low_conf > 0:
            # Strong boxes (>= det_conf) are ByteTrack's high-score boxes, the
            # rest its low-score ones. supervision splits on a strict ">", so
            # sit just under det_conf to keep a box at exactly det_conf strong.
            kwargs["track_activation_threshold"] = settings.det_conf - 1e-6
        if settings.tracker_match_thresh != BYTETRACK_MATCH_DEFAULT:
            kwargs["minimum_matching_threshold"] = settings.tracker_match_thresh
    try:
        return ByteTrackWrapper(fps=fps, **kwargs)
    except ImportError:
        return SimpleIoUTracker()


class DetectionSession:
    """Per-frame state for one video or stream. Call step() once per processed frame."""

    def __init__(
        self,
        settings: SessionSettings,
        fps: float,
        frame_height: float,
        roi: tuple[float, float, float, float] | None = None,
        warm: bool = False,
        tracker=None,
        frame_width: float | None = None,
    ):
        """`fps` is the EFFECTIVE rate (after stride); `roi` is in pixel coords.
        `warm` starts as if the rider was already riding before the first frame.
        `frame_width` (with frame_height) locates the frame center for the
        rider-lock center tie-break when there is no ROI."""
        self.settings = settings
        self.roi = roi
        self.frame_size = (float(frame_width), float(frame_height)) if frame_width else None
        if settings.logic == "evidence":
            self.watch = Watch(settings.evidence_config, self.frame_size, roi)
            self.machine = EvidenceMachine(settings.evidence_config, warm=warm)
            self.extractor = FeatureExtractor(
                fps=fps, frame_height=frame_height,
                frame_width=float(frame_width) if frame_width else None,
            )
            return
        self.tracker = (
            tracker if tracker is not None else make_tracker(settings.tracker_kind, fps, settings)
        )
        self.selector = RiderSelector(
            roi=roi,
            reacquire_max_gap_s=settings.reacquire_max_gap_s,
            policy=settings.lock_policy,
            lock_after_s=settings.lock_after_s,
            tie_break=settings.tie_break,
            frame_size=(float(frame_width), float(frame_height)) if frame_width else None,
            warm=warm,
            warm_lock_after_s=settings.warm_lock_after_s,
            handoff=settings.handoff,
            handoff_max_dist=settings.handoff_max_dist,
            handoff_max_age_s=settings.handoff_max_age_s,
            match_height_ratio=settings.match_height_ratio,
            rescue_max_dist=settings.rescue_max_dist,
            elect_min_aspect=settings.elect_min_aspect,
            elect_edge_margin=settings.elect_edge_margin,
            proxy_dist=settings.proxy_dist,
            proxy_dist_rate=settings.proxy_dist_rate,
            proxy_height_ratio=settings.proxy_height_ratio,
            proxy_min_aspect=settings.proxy_min_aspect,
            proxy_alone_dist=settings.proxy_alone_dist,
            proxy_alone_s=settings.proxy_alone_s,
            proxy_tracked_after_follow=settings.proxy_tracked_after_follow,
            challenge=settings.challenge,
            challenge_window_s=settings.challenge_window_s,
            challenge_static=settings.challenge_static,
            challenge_travel=settings.challenge_travel,
            challenge_min_span_s=settings.challenge_min_span_s,
            challenge_min_aspect=settings.challenge_min_aspect,
            challenge_edge_margin=settings.challenge_edge_margin,
            challenge_min_height=settings.challenge_min_height,
            challenge_max_height=settings.challenge_max_height,
            challenge_spare_moved=settings.challenge_spare_moved,
            elect_skip_static=settings.elect_skip_static,
            relock=settings.relock,
            relock_persist_s=settings.relock_persist_s,
            relock_max_gap_s=settings.relock_max_gap_s,
            relock_min_height=settings.relock_min_height,
            relock_edge_margin=settings.relock_edge_margin,
        )
        self.extractor = FeatureExtractor(
            fps=fps, frame_height=frame_height, assume_upright=settings.assume_upright,
            frame_width=float(frame_width) if frame_width else None,
        )
        if settings.logic == "dwell":
            self.machine = AbsenceDwellMachine(settings.dwell_config, warm=warm)
        else:
            self.machine = EventStateMachine(settings.sm_config, warm=warm)
        self._last_box: tuple[float, float, float, float] | None = None

    @property
    def state(self) -> RiderState:
        return self.machine.state

    def step(
        self, t: float, detections: list[Detection], frame=None, weak: list[Detection] | None = None
    ) -> StepResult:
        """Advance one frame at time `t` (seconds). `detections` are the boxes
        at or above detector.conf; `weak` are boxes below it (down to
        settings.weak_floor), used only by the tracker's low-score association
        (tracker.low_conf), the rider rescue and the proxy return (see
        split_detections). `frame` (BGR) is only used for the splash score;
        pass None when replaying cached detections."""
        if self.settings.logic == "evidence":
            return self._step_evidence(t, detections, weak)
        machine, selector, settings = self.machine, self.selector, self.settings
        state_policy = settings.lock_policy == "state"

        # Track PEOPLE only: letting surfboard boxes into a class-agnostic
        # association can steal the rider's track.
        feed = list(detections)
        if settings.tracker_low_conf > 0 and getattr(self.tracker, "takes_low_boxes", False):
            feed += [d for d in (weak or ()) if d.conf >= settings.tracker_low_conf]
        tracks = self.tracker.update([d for d in feed if d.cls in PERSON_CLASSES])
        was_locked = selector.locked_id is not None
        primary = selector.select(
            tracks, t, riding=machine.state in HOT_STATES,
            handoff_ok=machine.state not in NO_HANDOFF_STATES,
            challenge_ok=machine.state == RiderState.RIDING,
        )
        pre_events: list[Event] = []
        if selector.switched == "challenge" and hasattr(machine, "rebase"):
            # Another person holds the lock now: the machine's box history
            # and running shape cues describe the previous holder, and it
            # arms again on the new one (lock_changed, back to STARTING).
            pre_events = machine.rebase(t)
        relocked = False
        if (
            primary is None
            and settings.relock
            and selector.locked_id is not None
            and machine.state == RiderState.RECOVERY
        ):
            # After an alert, with the rider's track gone: a tracked box that
            # has looked like the rider still up, near where they were, takes
            # the lock, and the machine re-arms below.
            primary = selector.try_relock(tracks, t)
            relocked = primary is not None
            if relocked and hasattr(machine, "rebase"):
                pre_events = machine.rebase(t)
        rescued = False
        if primary is None and settings.rescue_conf > 0 and selector.locked_id is not None:
            # Boxes the tracker did not hand back as the rider: unmatched ones
            # at detector.conf (the selector skips any that belong to another
            # track) and the weak ones down to the rescue floor.
            pool = list(detections) + [d for d in (weak or ()) if d.conf >= settings.rescue_conf]
            primary = selector.rescue(pool, tracks, t)
            rescued = primary is not None
        proxied = False
        if settings.proxy_conf > 0:
            pool = [d for d in (*detections, *(weak or ())) if d.conf >= settings.proxy_conf]
            # Is anyone else near the rider (proxy_alone_dist)? Only on frames
            # where the rider's own track was seen.
            selector.note_others(pool, t)
            if (
                primary is None
                and selector.locked_id is not None
                and getattr(machine, "suspect_reason", None) == "vanish"
            ):
                # An open vanish suspicion: any confident rider-sized person
                # box near the rider's last tracked box stands in for the rider.
                primary = selector.proxy(pool, tracks, t)
                proxied = primary is not None
        if (
            not was_locked
            and selector.locked_id is not None
            and primary is not None
            and settings.dwell_config.arm_credit_lock_age
            and hasattr(machine, "credit_arming")
        ):
            # A fresh age lock: the rider was in view for its detected time
            # already, and the election delay should not delay arming.
            machine.credit_arming(t - selector.seen_seconds(primary.track_id))
        box = primary.xyxy if primary is not None else None
        # State policy: the lock can miss its moment (riding_started can fire
        # on a frame where EMA keeps the dwell alive but the track blinked), so
        # retry every hot frame until it takes.
        if (
            state_policy
            and machine.state in HOT_STATES
            and selector.locked_id is None
            and primary is not None
        ):
            selector.lock(primary)

        splash = 0.0
        if frame is not None and machine.uses_splash and machine.state in HOT_STATES:
            ref_box = box or self._last_box
            if ref_box is not None:
                splash = compute_splash_score(frame, ref_box)
        if box is not None:
            self._last_box = box

        feats = self.extractor.update(t, detections, primary, splash_score=splash)
        events = pre_events + machine.update(feats)
        if relocked and hasattr(machine, "rearm"):
            events += machine.rearm(t, reason="relock")
        for ev in events:
            if ev.kind == "riding_started" and state_policy and primary is not None:
                selector.lock(primary)
            elif ev.kind == "suspicion_cleared" and proxied:
                # The rider is back under another id: the lock follows the
                # track that holds the box the suspicion cleared on. A box no
                # track holds yet moves the place the lock searches from.
                owner = _owner(primary.xyxy, tracks, selector.locked_id)
                if owner is not None:
                    selector.lock(owner)
                else:
                    selector.follow(primary.xyxy, t)
            elif ev.kind in ("recovery_complete", "start_abandoned"):
                # End of a run: free the lock so the next rider can be elected.
                selector.unlock()

        return StepResult(
            t=t,
            tracks=tracks,
            primary=primary,
            features=feats,
            events=events,
            state=machine.state,
            locked_id=selector.locked_id,
            rescued=rescued,
            proxied=proxied,
        )

    def _step_evidence(
        self, t: float, detections: list[Detection], weak: list[Detection] | None
    ) -> StepResult:
        """One frame with decision.logic "evidence": how likely is it that
        somebody in the picture (in the ROI, if there is one) is riding?"""
        cfg = self.settings
        people = [
            d for d in (*detections, *(weak or ()))
            if d.cls in PERSON_CLASSES and d.conf >= cfg.rider_check.min_conf and self._in_roi(d)
        ]
        if any(d.rider is None for d in people):
            # Without the probabilities the machine would never alert.
            raise ValueError(
                "decision.logic evidence needs the rider check's probability on every person box "
                "(live: rider_check.weights, replay: a cache tag like yolo11s-960+MODEL)"
            )
        who = self.watch.update(t, people)
        events = self.machine.update(FrameFeatures(t=t), who)
        # Shown as the rider: whoever is watched and closest to an alert, or up, sure and big.
        up = [x for x in who if x.now and x.p >= cfg.evidence_config.accept]
        rider = max(
            [x for x in who if x.armed] or up, default=None,
            key=lambda x: (x.doubt / x.limit(cfg.evidence_config), round(x.p, 1), x.now[0].size if x.now else 0.0),
        )
        box = rider.now[0].d if rider in up else None
        primary = Track(RIDER_ID, box.xyxy, box.cls, box.conf, rider=rider.p) if box else None
        others = [d for d in people if d is not box and d.conf >= cfg.det_conf]
        tracks = [
            Track(RIDER_ID + 1 + i, d.xyxy, d.cls, d.conf, rider=d.rider)
            for i, d in enumerate(others)
        ]
        feats = self.extractor.update(t, detections, primary)
        feats.riding = rider.p if rider else max(
            (d.rider for d in people if d.rider > 0 and self.watch.bottom_gap(d) > 0), default=0.0)
        if primary:
            feats.edge_gap = rider.edge_gap
        feats.doubt, feats.alert_at = self.machine.doubt, self.machine.alert_at
        return StepResult(
            t=t, tracks=[primary, *tracks] if primary else tracks, primary=primary, features=feats,
            events=events, state=self.machine.state,
            locked_id=RIDER_ID if self.machine.state != RiderState.IDLE else None,
            cut_off=self.watch.bottom_gap(box) == 0 if box else None,
        )

    def _in_roi(self, d: Detection) -> bool:
        if self.roi is None:
            return True
        x1, y1, x2, y2 = self.roi
        cx, cy = (d.xyxy[0] + d.xyxy[2]) / 2, (d.xyxy[1] + d.xyxy[3]) / 2
        return x1 <= cx <= x2 and y1 <= cy <= y2


# A proxy box belongs to a track whose box overlaps it this much.
PROXY_OWNER_IOU = 0.5


def _owner(box: tuple, tracks: list[Track], locked_id: int | None) -> Track | None:
    """The matched person track (other than the locked one) whose box overlaps
    `box` most, at least PROXY_OWNER_IOU, or None."""
    best, best_iou = None, PROXY_OWNER_IOU
    for tr in tracks:
        if not tr.matched or tr.cls not in PERSON_CLASSES or tr.track_id == locked_id:
            continue
        o = iou(tr.xyxy, box)
        if o >= best_iou:
            best, best_iou = tr, o
    return best
