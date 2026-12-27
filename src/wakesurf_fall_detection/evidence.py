"""Evidence machine: alert when somebody who was riding has not been riding for a moment.

The rider check (rider.py) gives every person box the probability that this person is
up and riding, and watch.py keeps the people apart. Everybody has a clock of their own
that looks at one number per frame, that person's probability p (0 when they have no
box), and once armed keeps a running total, `doubt`, in seconds:

    p = 0        the frame adds its duration to the doubt
    p = accept   the frame changes nothing
    p = 1        the frame takes heal_rate x its duration away
    in between   in proportion

    arm      arm_s of clear riding within the last arm_window_s
    suspect  the doubt reaches suspect_s  -> fall_suspected
    alert    the doubt reaches alert_s    -> rider_down
             (edge_alert_s if the person was last seen at the edge of the picture)

A rider the detector loses for a few frames, or a crouch the rider check gets wrong once,
adds a little doubt that the next good frames take away. A fall leaves nobody riding
there, so the doubt grows until the alert, whether or not the fallen rider is still boxed
in the water. After an alert the clock is disarmed until it has seen clear riding again,
so one fall alarms once and a swimmer cannot set it off.

Nobody has to be picked as the rider: whoever has ridden for arm_s is watched, and only
their own riding keeps their clock quiet. A passenger who looks like a rider can cause a
false alarm by sitting down, but cannot stand in for the rider as long as watch.py keeps
the two apart. While somebody is watched already, a second person is watched too once they
have ridden more clearly (second_p) or for longer (steady_s).

A rider on the rope can swing out of the picture and back. When their last box touched the
left, right or top edge, the alert waits for edge_alert_s of doubt: long enough for the
rider to come back, and a fall out there still alarms. Somebody cut off by the bottom edge
is watched only after steady_s of steady riding: on a boat camera that is mostly the next
rider or the crew at the stern.

Every duration is in seconds of FrameFeatures.t. A frame counts for the time since the
previous one, at most MAX_FRAME_S or the usual interval if that is longer. So after a stall
of any length one empty frame is not enough for an alarm (from 1.5 frames per second), and
frames that arrive in bursts count in full while the gaps are shorter than MAX_FRAME_S.
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .features import FrameFeatures
from .state_machine import Event, RiderState

_EPS = 1e-9
MAX_FRAME_S = 0.5  # a frame counts for up to this long however fast the frames usually come


@dataclass
class EvidenceConfig:
    accept: float = 0.5  # riding probability that counts neither way
    heal_rate: float = 2.3  # clear riding removes doubt this many times faster than it builds
    suspect_s: float = 0.2  # doubt for fall_suspected
    alert_s: float = 0.7  # doubt for rider_down
    edge_alert_s: float = 2.0  # ... when the rider was last seen at the edge of the picture
    edge_margin: float = 0.01  # share of the picture that counts as its edge (0 = no edge rules)
    follow_dist: float = 1.5  # somebody who moved is looked for within this many box sizes of their last place
    follow_rate: float = 0.5  # ... plus this many per second since then
    arm_p: float = 0.6  # riding probability that counts toward arming
    arm_s: float = 0.8  # ... for this long in total
    arm_window_s: float = 2.0  # ... within this window
    second_p: float = 0.8  # riding probability that counts while somebody else is watched already
    steady_s: float = 3.0  # ... or arm_p after this much steady riding. Somebody cut off by the bottom edge needs it at second_p
    warm_arm_s: float = 0.3  # first arming when the footage begins mid-ride
    starting_clear_s: float = 4.0  # nobody riding for this long: STARTING -> IDLE
    recovery_clear_s: float = 6.0  # ... RECOVERY -> IDLE

    def __post_init__(self) -> None:
        for name in ("accept", "arm_p", "second_p"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"evidence.{name} must be in (0, 1), got {getattr(self, name)}")
        for name in ("heal_rate", "suspect_s", "alert_s", "arm_s", "arm_window_s", "steady_s",
                     "warm_arm_s", "follow_dist"):
            if getattr(self, name) <= 0:
                raise ValueError(f"evidence.{name} must be > 0, got {getattr(self, name)}")
        if not self.accept <= self.arm_p <= self.second_p:
            raise ValueError("evidence.accept, arm_p and second_p must not go down in this order")
        if self.suspect_s > self.alert_s:
            raise ValueError("evidence.suspect_s must not be above evidence.alert_s")
        if self.edge_alert_s < self.alert_s:
            raise ValueError("evidence.edge_alert_s must not be below evidence.alert_s")
        if not 0.0 <= self.edge_margin < 0.5:
            raise ValueError(f"evidence.edge_margin must be in [0, 0.5), got {self.edge_margin}")
        if self.follow_rate < 0:
            raise ValueError(f"evidence.follow_rate must not be negative, got {self.follow_rate}")
        if max(self.arm_s, self.warm_arm_s) > self.arm_window_s:
            raise ValueError("evidence.arm_s and warm_arm_s must not be above evidence.arm_window_s")

    @classmethod
    def from_dict(cls, d: dict) -> "EvidenceConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown evidence config keys: {sorted(unknown)} "
                f"(valid: {sorted(cls.__dataclass_fields__)})"
            )
        return cls(**d)


class Clock:
    """The alarm clock of one person. Set p, edge_gap, clear_p and can_arm, then tick()."""

    def __init__(self) -> None:
        self.p = 0.0  # how likely it is that they are up and riding in this frame
        self.edge_gap: float | None = None  # share of the picture between them and its edge
        self.can_arm = True
        self.clear_p: float | None = None  # the p that counts toward arming, None = arm_p
        self.clear = False  # clear riding in this frame
        self.armed = False
        self.suspected = False
        self.doubt = 0.0
        self.since: float | None = None  # the doubt has been above 0 since then
        self.at_edge = False  # where they were last up
        self.alarmed = False  # at least once
        self._rode: deque[tuple[float, float]] = deque()  # (t, s) of clear riding, arm_window_s long

    @property
    def ridden(self) -> float:
        """Seconds of clear riding within the last arm_window_s."""
        return sum(s for _, s in self._rode)

    def limit(self, cfg: EvidenceConfig) -> float:
        """The doubt that alerts now."""
        return cfg.edge_alert_s if self.at_edge else cfg.alert_s

    def tick(self, t: float, dt: float, cfg: EvidenceConfig, need: float) -> None:
        """One frame of `dt` seconds. `need` seconds of clear riding arm the clock."""
        p = self.p if self.p > 0 else 0.0  # nan counts as nobody
        if self.armed or self.clear_p is None:
            self.clear = p >= cfg.arm_p
        else:
            self.clear = p >= self.clear_p and self.can_arm
        if self.clear:
            self._rode.append((t, dt))
        while self._rode and self._rode[0][0] <= t - cfg.arm_window_s + _EPS:
            self._rode.popleft()
        if p >= cfg.accept:
            self.at_edge = cfg.edge_margin > 0 and self.edge_gap is not None and self.edge_gap <= cfg.edge_margin
        if self.armed:
            self._add_doubt(t, dt, p, cfg)
        elif self.clear and self.ridden >= need - _EPS:
            self.armed = True

    def _add_doubt(self, t: float, dt: float, p: float, cfg: EvidenceConfig) -> None:
        rate = 1.0 - p / cfg.accept
        if rate < 0:  # 0 at accept, -heal_rate at p = 1
            rate *= cfg.heal_rate * cfg.accept / (1.0 - cfg.accept)
        if self.doubt <= 0 and rate > 0:
            self.since = t
        self.doubt = max(0.0, self.doubt + rate * dt)
        if self.doubt <= 0:
            self.since, self.suspected = None, False
        elif self.doubt >= cfg.suspect_s - _EPS:
            self.suspected = True

    def alerts(self, cfg: EvidenceConfig) -> bool:
        return self.suspected and not self.p >= cfg.accept and self.doubt >= self.limit(cfg) - _EPS

    def disarm(self) -> None:
        """After an alert. Riding seen before the fall never arms the clock again."""
        self.armed = self.suspected = False
        self.doubt, self.since, self.alarmed = 0.0, None, True
        self._rode.clear()


class FrameTime:
    """How many seconds a frame stands for: the time since the previous one, at most
    MAX_FRAME_S or the usual interval if that is longer."""

    def __init__(self) -> None:
        self.usual = 0.0  # seconds from one frame to the next, usually
        self._last: float | None = None
        self._dts: deque[float] = deque(maxlen=31)

    def step(self, t: float) -> float:
        if self._last is None:
            self._last = t
            return 0.0
        dt, self._last = max(0.0, t - self._last), t
        if dt > 0:
            self._dts.append(dt)
            self.usual = statistics.median(self._dts)
        return min(dt, max(MAX_FRAME_S, self.usual))


class EvidenceMachine:
    """Same update() and event kinds as the other decision machines. The state is that of
    everybody together: RIDING while somebody is watched, FALL_SUSPECTED while one of them
    is in doubt."""

    uses_splash = False

    def __init__(self, config: EvidenceConfig | None = None, warm: bool = False):
        """`warm` treats the footage as starting mid-ride: the first arming
        needs only warm_arm_s of clear riding."""
        self.cfg = config or EvidenceConfig()
        self.state = RiderState.STARTING if warm else RiderState.IDLE
        self.doubt = 0.0  # of whoever is closest to an alert
        self.alert_at = self.cfg.alert_s  # the doubt that alerts for them now
        self._need = self.cfg.warm_arm_s if warm else self.cfg.arm_s
        self._time = FrameTime()
        self._last_riding: float | None = None  # last frame with clear riding, or the first of a warm start
        self._only = Clock()

    def _go(self, to: RiderState, kind: str, t: float, **meta) -> Event:
        ev = Event(kind=kind, t=t, state_from=self.state, state_to=to, meta=meta)
        self.state = to
        return ev

    def urgent(self, people: Sequence[Clock]) -> Clock | None:
        """Whoever is watched and closest to an alert."""
        return max((x for x in people if x.armed), key=lambda x: x.doubt / x.limit(self.cfg), default=None)

    def update(self, f: FrameFeatures, people: Sequence[Clock] | None = None) -> list[Event]:
        """One frame. `people` is everybody in the picture (watch.Watch). Without it there
        is one person, described by f.riding and f.edge_gap."""
        cfg, t = self.cfg, f.t
        if people is None:
            self._only.p, self._only.edge_gap = f.riding or 0.0, f.edge_gap
            people = [self._only]
        dt = self._time.step(t)
        for x in people:
            x.tick(t, dt, cfg, self._need)
        if any(x.clear for x in people) or (self._last_riding is None and self.state == RiderState.STARTING):
            self._last_riding = t
        idle = t - self._last_riding if self._last_riding is not None else float("inf")
        worst = self.urgent(people)
        self.doubt, self.alert_at = (worst.doubt, worst.limit(cfg)) if worst else (0.0, cfg.alert_s)
        events: list[Event] = []

        if self.state == RiderState.RIDER_DOWN:  # lasts one frame
            events.append(self._go(RiderState.RECOVERY, "recovery_started", t))
        if self.state == RiderState.IDLE and idle <= 0:
            events.append(self._go(RiderState.STARTING, "run_started", t))

        if self.state in (RiderState.STARTING, RiderState.RECOVERY):
            if worst is not None:
                self._need = cfg.arm_s
                events.append(self._go(RiderState.RIDING, "riding_started", t))
            elif self.state == RiderState.STARTING and idle >= cfg.starting_clear_s - _EPS:
                self._need = cfg.arm_s
                events.append(self._go(RiderState.IDLE, "start_abandoned", t))
            elif self.state == RiderState.RECOVERY and idle >= cfg.recovery_clear_s - _EPS:
                events.append(self._go(RiderState.IDLE, "recovery_complete", t))

        if self.state in (RiderState.RIDING, RiderState.FALL_SUSPECTED):
            suspected = [x for x in people if x.armed and x.suspected]
            if self.state == RiderState.FALL_SUSPECTED and not suspected:
                events.append(self._go(RiderState.RIDING, "suspicion_cleared", t))
            if self.state == RiderState.RIDING and suspected:
                events.append(self._go(RiderState.FALL_SUSPECTED, "fall_suspected", t, **_why(self.urgent(suspected))))
            down = [x for x in suspected if x.alerts(cfg)]
            if down:
                first = self.urgent(down)
                self.doubt, self.alert_at = first.doubt, first.limit(cfg)
                events.append(self._go(RiderState.RIDER_DOWN, "rider_down", t, **_why(first)))
                for x in down:
                    x.disarm()
        return events


def _why(x: Clock) -> dict:
    return {"reason": "last seen riding at the edge of the picture" if x.at_edge else "stopped riding", "since": x.since}
