"""The temporal event state machine — the heart of the system.

Models the lifecycle of a wake-surf run so that "person in the water" is only
an alarm when it *follows riding*:

    IDLE -> STARTING -> RIDING -> FALL_SUSPECTED -> RIDER_DOWN -> RECOVERY
                ^                     | (rider reacquired upright)
                |                     v
                +------------------ RIDING

Design rules (see fall_detection_brief.md §5.2):
- Deep-water starts and swimmers never alert from IDLE/STARTING.
- Track loss is *evidence* of a fall, not an error to suppress.
- Only upright reacquisition cancels a suspicion; at the end of the
  confirmation window the machine alerts (a vanished rider counts).
- Alerts are advisory ("digital spotter"); the false-positive cost is a chime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .features import FrameFeatures


class RiderState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RIDING = "riding"
    FALL_SUSPECTED = "fall_suspected"
    RIDER_DOWN = "rider_down"
    RECOVERY = "recovery"


@dataclass
class Event:
    # run_started | riding_started | fall_suspected | suspicion_cleared | rider_down |
    # rider_down_suppressed | recovery_started | recovery_complete | start_abandoned
    kind: str
    t: float
    state_from: RiderState
    state_to: RiderState
    meta: dict = field(default_factory=dict)


@dataclass
class StateMachineConfig:
    conf_thresh: float = 0.35  # class confidence considered "present"
    reacquire_conf: float = 0.40  # rider_up confidence that can cancel a suspicion
    start_min_s: float = 0.7  # person dwell before IDLE -> STARTING
    ride_confirm_s: float = 0.8  # upright dwell before STARTING/RECOVERY -> RIDING
    reacquire_s: float = 0.3  # upright dwell to cancel FALL_SUSPECTED
    confirm_window_s: float = 1.5  # FALL_SUSPECTED decision window
    track_lost_s: float = 0.5  # seconds without a primary track = "lost" (fps-independent)
    height_collapse_rel: float = -2.0  # relative shrink rate: box losing 200% of its own
    # height per second (halves in ~0.25 s). Relative so small/distant riders
    # can still trigger it — an absolute rate never fires on a small box.
    min_collapse_height: float = 0.03  # ignore collapse readings on tiny far-away boxes
    starting_clear_s: float = 4.0  # empty frames before STARTING -> IDLE
    recovery_clear_s: float = 6.0  # empty frames before RECOVERY -> IDLE
    splash_corroboration_min: float = 0.15  # peak splash that corroborates a vanish
    board_conf_min: float = 0.5  # board_loose is "near-conclusive" evidence, so it
    # must clear a HIGH confidence bar — low-conf board-shaped blobs on chop
    # are routine detector noise and must not corroborate an alert
    collapse_memory_s: float = 1.0  # collapse this recently before a vanish corroborates it
    vanish_alert_s: float = 4.0  # rider continuously missing this long -> alert regardless
    alert_cooldown_s: float = 5.0  # suppress a second alert within this window (anti-spam)
    class_flip_opens: bool = True  # False: the aspect-ratio "swimmer" reading can no longer
    # OPEN a suspicion from RIDING (it still corroborates one). On real footage that
    # trigger produced most spurious suspicions; False reproduces the measured control.

    @classmethod
    def from_dict(cls, d: dict) -> "StateMachineConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown state_machine config keys: {sorted(unknown)} "
                f"(valid: {sorted(cls.__dataclass_fields__)})"
            )
        return cls(**d)


class EventStateMachine:
    """The hand-written rule machine: cue-driven triggers plus corroboration."""

    # Tells the session whether per-frame splash analysis is worth computing.
    uses_splash = True

    def __init__(self, config: StateMachineConfig | None = None, warm: bool = False):
        """`warm` starts in RIDING, for footage that begins mid-ride (the deployed
        system would have watched the start before the clip began)."""
        self.cfg = config or StateMachineConfig()
        self.state = RiderState.RIDING if warm else RiderState.IDLE
        self._dwell_start: dict[str, float] = {}
        self._suspected_at: float | None = None
        self._suspect_reason: str | None = None
        self._suspect_splash_peak: float = 0.0
        self._splash_baseline: float = 0.0
        self._collapse_at: float | None = None
        self._last_alert_t: float | None = None

    # -- dwell helper: how long `condition` has been continuously true --
    def _dwell(self, name: str, condition: bool, t: float) -> float:
        if not condition:
            self._dwell_start.pop(name, None)
            return 0.0
        start = self._dwell_start.setdefault(name, t)
        return t - start

    def _transition(self, to: RiderState, kind: str, t: float, **meta) -> Event:
        ev = Event(kind=kind, t=t, state_from=self.state, state_to=to, meta=meta)
        self.state = to
        self._dwell_start.clear()
        return ev

    def update(self, f: FrameFeatures) -> list[Event]:
        cfg = self.cfg
        events: list[Event] = []

        rider = f.rider_up_conf >= cfg.conf_thresh
        rider_strong = f.rider_up_conf >= cfg.reacquire_conf
        swimmer = f.person_in_water_conf >= cfg.conf_thresh
        board_loose = f.board_loose_conf >= cfg.board_conf_min
        anyone = rider or swimmer or f.track_present
        lost = f.time_since_track >= cfg.track_lost_s
        # Prefer the least-squares smoothed relative velocity (jitter-robust);
        # fall back to endpoint velocity over instantaneous height when the
        # caller supplies only the legacy fields.
        rel_vel = f.box_height_rel_vel
        if rel_vel is None and f.box_height_vel is not None and f.box_height_frac:
            rel_vel = f.box_height_vel / f.box_height_frac
        collapsing = (
            rel_vel is not None
            and f.box_height_frac is not None
            and f.box_height_frac >= cfg.min_collapse_height
            and rel_vel <= cfg.height_collapse_rel
        )

        if self.state == RiderState.IDLE:
            if self._dwell("person", anyone, f.t) >= cfg.start_min_s:
                events.append(self._transition(RiderState.STARTING, "run_started", f.t))

        elif self.state == RiderState.STARTING:
            if self._dwell("rider", rider, f.t) >= cfg.ride_confirm_s:
                events.append(self._transition(RiderState.RIDING, "riding_started", f.t))
            elif self._dwell("empty", not anyone, f.t) >= cfg.starting_clear_s:
                events.append(self._transition(RiderState.IDLE, "start_abandoned", f.t))

        elif self.state == RiderState.RIDING:
            # Rolling baseline of ambient splash while riding: corroboration
            # later requires a peak clearly ABOVE this, so sustained wake spray
            # (or glare saturating the near-white mask) can't self-confirm.
            # Deliberately SLOW (~7 s time constant at 15 fps): the fall's own
            # splash burst starts seconds before the track loss registers, and
            # a fast baseline would absorb the burst and raise the bar against
            # the very event it exists to confirm.
            self._splash_baseline = 0.99 * self._splash_baseline + 0.01 * f.splash_score
            if collapsing:
                self._collapse_at = f.t
            reason = None
            if cfg.class_flip_opens and swimmer and not rider:
                reason = "class_flip"
            elif lost and not rider:
                # A confidently-visible rider whose *track* hiccupped (tracker
                # re-activation gap) is not a suspicion — guard prevents
                # RIDING<->FALL_SUSPECTED churn on tracker restarts.
                reason = "track_lost"
            elif collapsing:
                reason = "height_collapse"
            if reason is not None:
                self._suspected_at = f.t
                self._suspect_reason = reason
                self._suspect_splash_peak = f.splash_score
                events.append(
                    self._transition(
                        RiderState.FALL_SUSPECTED, "fall_suspected", f.t, reason=reason
                    )
                )

        elif self.state == RiderState.FALL_SUSPECTED:
            self._suspect_splash_peak = max(self._suspect_splash_peak, f.splash_score)
            suspect_elapsed = f.t - (self._suspected_at or f.t)
            if self._dwell("reacquired", rider_strong, f.t) >= cfg.reacquire_s:
                events.append(self._transition(RiderState.RIDING, "suspicion_cleared", f.t))
                self._suspected_at = None
            elif suspect_elapsed >= cfg.confirm_window_s and not rider_strong:
                # Window elapsed without upright reacquisition. Alert only with
                # positive evidence — and for a track-loss suspicion, evidence
                # INDEPENDENT of the loss itself (a loss can't confirm the very
                # suspicion it opened: sun glare or a pan would self-confirm).
                # Independent corroborators: a swimmer, a loose board, a splash
                # burst during the suspicion, or a height collapse just before
                # the vanish. A rider who is *still missing* with no evidence
                # is neither alerted nor cleared — we hold, and escalate to an
                # alert at vanish_alert_s: a missing rider during an active run
                # cannot go unreported just because the splash was off-camera.
                splash_hit = self._suspect_splash_peak >= max(
                    cfg.splash_corroboration_min, 2.5 * self._splash_baseline
                )
                collapse_preceded = (
                    self._collapse_at is not None
                    and self._suspected_at is not None
                    and self._suspected_at - self._collapse_at <= cfg.collapse_memory_s
                )
                if self._suspect_reason == "track_lost":
                    corroborated = swimmer or board_loose or splash_hit or collapse_preceded
                else:
                    corroborated = swimmer or lost or board_loose or splash_hit
                # Escalation keys on "no upright rider," NOT on `lost`: a
                # transient sub-threshold phantom track (whitecap, spray)
                # keeps `lost` false and would otherwise defeat the
                # missing-rider guarantee indefinitely.
                escalate = (not rider) and suspect_elapsed >= cfg.vanish_alert_s
                if corroborated or escalate:
                    meta = dict(
                        reason=self._suspect_reason,
                        suspected_at=self._suspected_at,
                        escalated=not corroborated,
                        corroboration={
                            "swimmer": swimmer,
                            "track_lost": lost,
                            "board_loose": board_loose,
                            "splash_peak": self._suspect_splash_peak,
                            "collapse_preceded": collapse_preceded,
                        },
                    )
                    in_cooldown = (
                        self._last_alert_t is not None
                        and f.t - self._last_alert_t < cfg.alert_cooldown_s
                    )
                    if in_cooldown:
                        events.append(
                            self._transition(
                                RiderState.RECOVERY, "rider_down_suppressed", f.t, **meta
                            )
                        )
                    else:
                        self._last_alert_t = f.t
                        events.append(
                            self._transition(RiderState.RIDER_DOWN, "rider_down", f.t, **meta)
                        )
                    self._suspected_at = None
                elif rider:
                    # Roll back only on actual upright-rider evidence. Mere
                    # track presence is NOT enough — a sub-threshold phantom
                    # (whitecap, spray blob) rolling the suspicion back would
                    # reset the escalation clock every cycle and livelock the
                    # missing-rider guarantee.
                    events.append(
                        self._transition(
                            RiderState.RIDING,
                            "suspicion_cleared",
                            f.t,
                            reason="no_corroboration",
                        )
                    )
                    self._suspected_at = None
                # else: no rider evidence yet — hold in FALL_SUSPECTED until
                # evidence arrives, the rider reappears, or vanish_alert_s.

        elif self.state == RiderState.RIDER_DOWN:
            # Instantaneous alert state; settle into RECOVERY on the next frame.
            events.append(self._transition(RiderState.RECOVERY, "recovery_started", f.t))

        elif self.state == RiderState.RECOVERY:
            if self._dwell("rider", rider, f.t) >= cfg.ride_confirm_s:
                events.append(self._transition(RiderState.RIDING, "riding_started", f.t))
            elif self._dwell("empty", not anyone, f.t) >= cfg.recovery_clear_s:
                events.append(self._transition(RiderState.IDLE, "recovery_complete", f.t))

        return events
