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
    kind: str  # run_started | riding_started | fall_suspected | suspicion_cleared | rider_down | recovery_complete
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
    def __init__(self, config: StateMachineConfig | None = None):
        self.cfg = config or StateMachineConfig()
        self.state = RiderState.IDLE
        self._dwell_start: dict[str, float] = {}
        self._suspected_at: float | None = None
        self._suspect_reason: str | None = None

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
        board_loose = f.board_loose_conf >= cfg.conf_thresh
        anyone = rider or swimmer or f.track_present
        lost = f.time_since_track >= cfg.track_lost_s
        collapsing = (
            f.box_height_vel is not None
            and f.box_height_frac is not None
            and f.box_height_frac >= cfg.min_collapse_height
            and f.box_height_vel / f.box_height_frac <= cfg.height_collapse_rel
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
            reason = None
            if swimmer and not rider:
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
                events.append(
                    self._transition(
                        RiderState.FALL_SUSPECTED, "fall_suspected", f.t, reason=reason
                    )
                )

        elif self.state == RiderState.FALL_SUSPECTED:
            if self._dwell("reacquired", rider_strong, f.t) >= cfg.reacquire_s:
                events.append(self._transition(RiderState.RIDING, "suspicion_cleared", f.t))
                self._suspected_at = None
            elif f.t - (self._suspected_at or f.t) >= cfg.confirm_window_s and not rider_strong:
                # Window elapsed without upright reacquisition. Alert ONLY with
                # positive fall evidence at window end: a swimmer, a lost track
                # (the rider vanished — the "leaves the frame" case the system
                # exists for), or a loose board. A suspicion that opened on a
                # momentary class/height flicker (common for small, distant, or
                # backlit riders) and has none of these is not a fall — roll
                # back rather than alert on nothing. Late-arriving evidence
                # simply re-opens the suspicion on the next qualifying frame.
                corroborated = swimmer or lost or board_loose
                if corroborated:
                    events.append(
                        self._transition(
                            RiderState.RIDER_DOWN,
                            "rider_down",
                            f.t,
                            reason=self._suspect_reason,
                            suspected_at=self._suspected_at,
                            corroboration={
                                "swimmer": swimmer,
                                "track_lost": lost,
                                "board_loose": board_loose,
                                "splash_score": f.splash_score,
                            },
                        )
                    )
                    self._suspected_at = None
                else:
                    events.append(
                        self._transition(
                            RiderState.RIDING,
                            "suspicion_cleared",
                            f.t,
                            reason="no_corroboration",
                        )
                    )
                    self._suspected_at = None

        elif self.state == RiderState.RIDER_DOWN:
            # Instantaneous alert state; settle into RECOVERY on the next frame.
            events.append(self._transition(RiderState.RECOVERY, "recovery_started", f.t))

        elif self.state == RiderState.RECOVERY:
            if self._dwell("rider", rider, f.t) >= cfg.ride_confirm_s:
                events.append(self._transition(RiderState.RIDING, "riding_started", f.t))
            elif self._dwell("empty", not anyone, f.t) >= cfg.recovery_clear_s:
                events.append(self._transition(RiderState.IDLE, "recovery_complete", f.t))

        return events
