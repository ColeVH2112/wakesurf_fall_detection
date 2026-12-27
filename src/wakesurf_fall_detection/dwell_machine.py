"""Absence-dwell decision machine: alert when the locked rider box stays gone.

On real footage the box aspect-ratio "swimmer" cue behind the rule machine
(state_machine.py) caused almost all of its spurious suspicions. This machine
ignores box shape and keys on the one signal a stock detector gives reliably:
whether the locked rider's box is there at all.

    arm      the rider box has been present continuously for arm_s
    suspect  the box has been missing for vanish_s                  -> fall_suspected
    confirm  confirm_s later -> rider_down, unless a box at least
             return_height_ratio x the pre-vanish height (median over the
             ref_window_s before the vanish) has been back for return_s
    re-arm   after a cleared suspicion, once presence reaches arm_s
             (or at once with rearm_on_clear)

The decision core is a port of the 2026-11-17 prototype (design.py, machine()).
On top of it sit the RiderState lifecycle, an alert cooldown, and a RECOVERY
that resumes RIDING only for a rider-height box. After an alert the same
height gate also holds for the first arming after the lock is released, so a
swimmer bobbing in the water cannot re-arm the machine and set off a second
alarm, even as a new track.

Every duration is measured in seconds from FrameFeatures.t, so behavior does
not depend on the video frame rate or the processing stride. The two kinds of
presence dwell lean toward recall in opposite directions:
- the return dwell, which can stop an alert, is timed from its first frame
  (t - first present time), so at a low processed rate a single blip cannot
  clear a suspicion;
- the arming and recovery dwells, which let the machine watch for a fall,
  credit the first frame with the interval since the previous frame, as the
  prototype did, so the machine never arms later than the prototype.

Session lifecycle options (all off by default, see DwellConfig): riding
evidence, so that after a fall only a box that looks like a standing rider
re-arms the machine (one incident, one alert), with a scope that can calibrate
itself to the camera, and a frame-bottom gate against people on the swim
platform.

Optional cues for a fallen rider who stays boxed (all off by default): a held
height drop, a held aspect collapse, both at once, and the box-shrink cue.
Each is routed "full" (a suspicion that confirms into rider_down like a
vanish) or "early" (a fall_suspected that can chirp but never alerts by
itself). An early suspicion escalates to a full one when the box then stays
missing for vanish_s or a full cue fires; the escalation is announced as a
second fall_suspected (meta from_early) on exactly the frame the vanish rule
would have opened its suspicion, so an early chirp never delays or hides the
real suspicion. Any suspicion is cleared by a rider-height return.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

from .features import FrameFeatures, edge_cut, upright
from .state_machine import Event, RiderState

# Float slack on dwell comparisons, as in the prototype: 0.1 s built from
# 1/30 s steps must still count as 0.1 s.
_EPS = 1e-9

CUE_ROUTES = ("none", "early", "full")  # "none", not "off": YAML reads off as false
SHRINK_ROUTES = ("full", "early")
# Shape cues in the order they are checked when several fire on one frame.
SHAPE_CUES = ("collapse", "drop", "aspect")
EVIDENCE_SCOPES = ("always", "after_fall", "after_rider_fall", "after_fall_calibrated")
EDGE_ARM_SCOPES = ("always", "evidence")


@dataclass
class DwellConfig:
    vanish_s: float = 0.2  # rider box missing this long -> fall_suspected
    confirm_s: float = 0.5  # suspicion not cleared this long after it opened -> rider_down
    return_s: float = 0.3  # a returning rider-height box must stay this long to clear
    return_height_ratio: float = 0.6  # "rider-height" = at least this x the pre-vanish height
    ref_window_s: float = 1.0  # pre-vanish height = median over this window before the vanish
    arm_s: float = 0.8  # continuous presence before the machine can suspect a fall
    warm_arm_s: float = 0.3  # first arming on a warm start (footage begins mid-ride)
    # A cleared suspicion goes straight back to RIDING instead of waiting for
    # arm_s of presence. Off reproduces the prototype; on closes the window in
    # which a fall right after a cleared dip is not watched.
    rearm_on_clear: bool = False
    # After an alert, the first arming (in RECOVERY, or in STARTING after the
    # lock was released) needs a rider-height box, measured against the fallen
    # rider's pre-vanish height. Stops a re-boxed swimmer from re-arming.
    post_fall_arm_gate: bool = True
    # A second alert inside this window is suppressed, but only until the rider
    # has been verified back up (the machine re-armed on a rider-height box), so
    # it can never silence a real fall that follows a false alarm.
    alert_cooldown_s: float = 5.0
    starting_clear_s: float = 4.0  # absence before STARTING -> IDLE (releases the lock)
    recovery_clear_s: float = 6.0  # absence before RECOVERY -> IDLE (releases the lock)
    # Optional box-shrink cue, OFF at 0. A present box shorter than shrink_ratio x
    # its own median height over [t - shrink_lag_start_s, t - shrink_lag_end_s]
    # counts as missing. It catches a fallen rider who stays boxed, but on the
    # measured footage it added false alarms, so it stays off by default.
    shrink_ratio: float = 0.0
    shrink_lag_start_s: float = 1.5
    shrink_lag_end_s: float = 0.5
    # The lag window must hold boxed samples covering this long, both as a span
    # and as a count at the processed rate (0.3 s = the prototype's 10 frames at 30 fps).
    # The shape cues below need the same coverage of their reference window.
    shrink_min_cover_s: float = 0.3
    # Where the shrink cue goes: "full" counts a shrunk box as missing, so it
    # can alert (the original behavior); "early" opens an early-warning
    # suspicion once the box has stayed shrunk for vanish_s, which never
    # becomes rider_down by itself.
    shrink_route: str = "full"
    # Held shape cues, each "none", "early" or "full" (see module docstring).
    # A cue's condition compares the box with the rider's own median over the
    # ref_window_s before the condition started (frozen at that moment), and
    # the cue fires once the condition has held for its hold time:
    #   drop:     height below drop_ratio x the reference height
    #   aspect:   height/width below aspect_ratio x the reference aspect
    #   collapse: both at once
    # A cue suspicion clears only when the box is back at rider height AND its
    # condition no longer holds, for return_s.
    drop_cue: str = "none"
    drop_hold_s: float = 0.3
    aspect_cue: str = "none"
    aspect_hold_s: float = 0.3
    collapse_cue: str = "none"
    collapse_hold_s: float = 0.2
    drop_ratio: float = 0.6
    aspect_ratio: float = 0.5
    # The first arming after an age lock counts the locked track's detected
    # time from before the lock (the session calls credit_arming), so the
    # lock's election delay does not delay arming. Off = the original timing.
    arm_credit_lock_age: bool = False
    # A gap in the rider box shorter than this does not restart the arming
    # run (a one- or two-frame detector blink is not evidence the rider left).
    # 0 = any missing frame restarts it (the original rule). Arming itself
    # still needs a box on the arming frame; absence for the vanish rule is
    # unaffected.
    arm_gap_s: float = 0.0
    # The return dwell's counterpart (0 = off, the original rule): inside an
    # open suspicion, a run of MISSING frames shorter than this does not
    # restart a rider-height return. A box that is present but short (or
    # still in the shape that opened a cue suspicion) always restarts it, and
    # the return must be at rider height on the frame that clears. A missing
    # frame carries no information about the rider, a short box does.
    return_gap_s: float = 0.0
    # Optional arming gates, OFF at 0: the box must be at least this tall
    # (fraction of frame height) / this tall-for-its-width to count toward arming.
    min_arm_height_frac: float = 0.0
    min_arm_aspect: float = 0.0
    # Session lifecycle (all off by default). Riding evidence: every arming
    # (STARTING or RECOVERY -> RIDING) in scope (below) also needs the box to
    # have looked like a standing rider for ride_evidence_s within the last
    # ride_window_s of the current presence run: upright (features.upright,
    # aspect >= ride_aspect) and not cut by the frame bottom or a side
    # (features.edge_cut with edge_margin). A side cut narrows the box, so a
    # cut squat swimmer can look upright. A top cut only shortens it, so an
    # upright box cut at the top is upright. A fallen rider in the water or a
    # swimmer waiting for a start is a squat box and cannot re-arm the
    # machine, so one incident alarms once. 0 = off.
    ride_evidence_s: float = 0.0
    ride_aspect: float = 1.0  # taller than wide (1.4 lost a streams fall, see configs/stages)
    ride_window_s: float = 2.0
    # Which armings need the evidence:
    #   "always": all of them, except the first one on a warm start.
    #   "after_fall": the armings after any alert, until one succeeds.
    #   "after_rider_fall": the armings after an alert on a box that itself
    #     showed riding evidence (ride_evidence_s in the ride_window_s before
    #     it vanished), until one succeeds.
    #   "after_fall_calibrated": "after_fall", but only once the session has
    #     had an alert on such a box. A camera that has shown a fallen rider
    #     upright and uncut will show the next rider the same way. A camera
    #     that never does (side-on, close-up) never turns the requirement on.
    # A box seen side-on (a handheld camera beside the rider) takes in the
    # board's length and is often wider than tall while riding. On the clips
    # "always" lost 3 cold-start warnings.
    ride_evidence_scope: str = "always"
    # Fraction of the frame: a box whose bottom edge is this close to the
    # frame bottom is a near-camera person (swim platform, deck) and cannot
    # arm the machine (see edge_arm_scope), and a box this close to the
    # bottom or a side is never riding evidence. 0 = off.
    edge_margin: float = 0.0
    # Which armings the bottom-edge gate blocks: "always", or "evidence": only
    # the armings that need riding evidence (see ride_evidence_scope). A rider
    # filmed close up (a zoomed handheld camera) is often cut by the frame
    # bottom while riding, so "always" can stop a cold start from arming.
    edge_arm_scope: str = "always"
    # RECOVERY re-arms on arm_s of a box at least return_height_ratio x the
    # fallen rider's height (the original rule). False: RECOVERY re-arms like
    # STARTING (arm_s of presence, plus riding evidence when that is on), so a
    # next rider smaller in frame than the fallen one is not locked out. With
    # this false, also set post_fall_arm_gate false and turn ride_evidence_s
    # on, or a re-boxed swimmer can re-arm and alarm twice.
    recovery_height_gate: bool = True

    def __post_init__(self) -> None:
        if self.shrink_route not in SHRINK_ROUTES:
            raise ValueError(f"dwell.shrink_route must be one of {SHRINK_ROUTES}, "
                             f"got {self.shrink_route!r}")
        if self.ride_evidence_scope not in EVIDENCE_SCOPES:
            raise ValueError(f"dwell.ride_evidence_scope must be one of {EVIDENCE_SCOPES}, "
                             f"got {self.ride_evidence_scope!r}")
        if self.edge_arm_scope not in EDGE_ARM_SCOPES:
            raise ValueError(f"dwell.edge_arm_scope must be one of {EDGE_ARM_SCOPES}, "
                             f"got {self.edge_arm_scope!r}")
        for name in SHAPE_CUES:
            route = getattr(self, f"{name}_cue")
            if route not in CUE_ROUTES:
                raise ValueError(f"dwell.{name}_cue must be one of {CUE_ROUTES}, got {route!r}")

    @classmethod
    def from_dict(cls, d: dict) -> "DwellConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown dwell config keys: {sorted(unknown)} "
                f"(valid: {sorted(cls.__dataclass_fields__)})"
            )
        return cls(**d)

    def cue_route(self, name: str) -> str:
        """"none" | "early" | "full" for a shape cue or "shrink"."""
        if name == "shrink":
            return "none" if self.shrink_ratio <= 0 else self.shrink_route
        return getattr(self, f"{name}_cue")

    def cue_hold(self, name: str) -> float:
        return self.vanish_s if name == "shrink" else getattr(self, f"{name}_hold_s")


def _run_start(since: float | None, cond: bool, start: float) -> float | None:
    """Start time of the current continuous run of `cond` (None when it is false);
    `start` is what a run beginning on this frame counts from."""
    if not cond:
        return None
    return start if since is None else since


class AbsenceDwellMachine:
    """Drop-in alternative to EventStateMachine: same update() and event kinds."""

    uses_splash = False  # decisions never read splash; the session skips computing it

    def __init__(self, config: DwellConfig | None = None, warm: bool = False):
        """`warm` treats the footage as starting mid-ride: the machine waits in
        STARTING and arms after only warm_arm_s of presence the first time."""
        self.cfg = config or DwellConfig()
        self.state = RiderState.STARTING if warm else RiderState.IDLE
        self._next_arm_s = self.cfg.warm_arm_s if warm else self.cfg.arm_s
        self._last_t: float | None = None
        self._dts: deque[float] = deque(maxlen=31)  # recent processed-frame intervals
        self._hist: deque[tuple[float, float]] = deque()  # (t, height_frac) of boxed frames
        self._absent_since: float | None = None
        self._absent_reason = "vanish"
        self._arm_since: float | None = None  # start of continuous arm-eligible presence
        self._recover_since: float | None = None  # ... of continuous rider-height presence
        self._return_since: float | None = None  # ... of a qualifying return in a suspicion
        self._suspected_at: float | None = None
        self._vanished_at: float | None = None
        self._suspect_reason: str | None = None
        self._ref_height: float | None = None  # pre-vanish height of the last suspicion
        self._last_alert_t: float | None = None
        self._after_fall = False  # an alert happened and the machine has not re-armed since
        # Optional cues (all inactive with the default config).
        self._cues = [n for n in ("shrink", *SHAPE_CUES)
                      if self.cfg.cue_route(n) != "none"
                      and not (n == "shrink" and self.cfg.shrink_route == "full")]
        self._ahist: deque[tuple[float, float]] = deque()  # (t, aspect) of boxed frames
        # Per cue: [run start, frozen ref height, frozen ref aspect, shape seen in the run]
        self._runs: dict[str, list] = {n: [None, None, None, False] for n in self._cues}
        self._armed_at: float | None = None  # last entry into RIDING
        self._suspect_full = True  # the open suspicion may confirm into rider_down
        self._suspect_cue: str | None = None  # the cue that opened it (None: vanish/shrink-full)
        self._arm_credit: float | None = None  # see credit_arming
        self._arm_gap_since: float | None = None  # start of a blink inside an arming run
        self._return_gap_since: float | None = None  # ... inside a return run (return_gap_s)
        self._warm_first = warm  # the first arming of a warm start needs no riding evidence
        self._evidence: deque[tuple[float, float]] = deque()  # (t, credited s) rider-like frames
        self._evidence_floor: float | None = None  # last alert: evidence counts only after it
        self._rider_fell = False  # an alert on a box that showed riding evidence (calibration)

    def credit_arming(self, since: float) -> None:
        """The rider has been in view since `since` (before the session's lock
        existed). The arming run that starts on the next update counts from
        there; used once (DwellConfig.arm_credit_lock_age)."""
        self._arm_credit = since

    def rearm(self, t: float, **meta) -> list[Event]:
        """The rider was verified up after an alert (the session's relock: a
        tracked box of the rider's height, upright, near the rider's last box,
        held for a while). From RECOVERY, arm at once, which also ends the
        alert cooldown, so a fall right after a false alarm alarms again.
        Any other state: nothing."""
        if self.state != RiderState.RECOVERY:
            return []
        ev = self._arm(t)
        ev.meta.update(meta)
        return [ev]

    def rebase(self, t: float) -> list[Event]:
        """The lock moved to another person at time t (the session's
        challenger switch or relock). Call before this frame's update().
        Box history and running shape cues describe the previous holder, so
        they are dropped: the cues' reference and the vanish reference height
        are built from the new holder's boxes only. From RIDING the machine
        goes back to STARTING (event lock_changed) with a fresh arming run:
        like any person the machine starts to watch, the new holder must be
        boxed for arm_s before a vanish counts. In any other state only the
        history is dropped (the relock re-arms through rearm())."""
        self._hist.clear()
        self._ahist.clear()
        for run in self._runs.values():
            run[:] = [None, None, None, False]
        if self.state != RiderState.RIDING:
            return []
        self._arm_since = None
        self._recover_since = None
        self._arm_gap_since = None
        self._next_arm_s = self.cfg.arm_s
        return [self._transition(RiderState.STARTING, "lock_changed", t)]

    @property
    def suspect_reason(self) -> str | None:
        """What opened the current suspicion ("vanish", "shrink" or a shape
        cue name), None when no suspicion is open."""
        return self._suspect_reason if self.state == RiderState.FALL_SUSPECTED else None

    # -- helpers --
    def absent_for(self, t: float) -> float:
        """Seconds the rider box has been continuously missing (0 if present)."""
        return 0.0 if self._absent_since is None else t - self._absent_since

    @staticmethod
    def _held(since: float | None, t: float) -> float:
        return 0.0 if since is None else t - since

    def _transition(self, to: RiderState, kind: str, t: float, **meta) -> Event:
        ev = Event(kind=kind, t=t, state_from=self.state, state_to=to, meta=meta)
        self.state = to
        return ev

    def _arm(self, t: float) -> Event:
        """Enter RIDING. Every arming after an alert has seen a rider-height box
        (or, with recovery_height_gate off, riding evidence), which proves the
        rider was up, so the alert cooldown ends here."""
        self._next_arm_s = self.cfg.arm_s
        self._warm_first = False
        self._after_fall = False
        self._last_alert_t = None
        self._armed_at = t
        return self._transition(RiderState.RIDING, "riding_started", t)

    def _covered(self, hist, t0: float, t1: float) -> list[float] | None:
        """Values of `hist` in [t0, t1) when they cover shrink_min_cover_s, as a
        span and as a gap-free sample count at the processed rate; else None."""
        win = [(tt, v) for tt, v in hist if t0 <= tt < t1]
        if not win or not self._dts:
            return None
        cover = self.cfg.shrink_min_cover_s
        if win[-1][0] - win[0][0] < cover - _EPS:
            return None
        dt = statistics.median(self._dts)
        if dt > 0 and len(win) < cover / dt + 1 - 1e-6:
            return None
        return [v for _, v in win]

    def _cue_holds(self, name: str, h: float, a: float | None, ref_h, ref_a) -> bool:
        cfg = self.cfg
        drop = ref_h is not None and h < cfg.drop_ratio * ref_h
        flat = a is not None and ref_a is not None and a < cfg.aspect_ratio * ref_a
        if name == "drop":
            return drop
        if name == "aspect":
            return flat
        return drop and flat  # collapse

    def _update_cues(self, t: float, present: bool, h: float | None, a: float | None) -> None:
        """Advance each active cue's run (before this frame enters the history).

        A run is a stretch of frames on which the box is either missing or in
        the cue's shape, as the shrink cue's "shrunk counts as missing" always
        was; it ends on a boxed frame of normal shape. Its reference (median
        height and aspect over the ref_window_s before it) is frozen when it
        starts. Only a run that has shown the cue's shape at least once can
        fire: a plain vanish belongs to the vanish rule."""
        if not self._cues:
            return
        cfg = self.cfg
        refs = None
        for name in self._cues:
            run = self._runs[name]  # [since, ref_h, ref_a, shaped]
            if run[0] is None:
                if refs is None:
                    hs = self._covered(self._hist, t - cfg.ref_window_s, t)
                    as_ = self._covered(self._ahist, t - cfg.ref_window_s, t)
                    refs = (
                        statistics.median(hs) if hs else None,
                        statistics.median(as_) if as_ else None,
                    )
                if not present or h is None:
                    run[:] = [t, refs[0], refs[1], False]
                    continue
                on = self._shrunk(t, h) if name == "shrink" else self._cue_holds(name, h, a, *refs)
                if on:
                    run[:] = [t, refs[0], refs[1], True]
            elif present and h is not None:
                if name == "shrink":
                    on = self._shrunk(t, h)
                else:
                    on = self._cue_holds(name, h, a, run[1], run[2])
                if on:
                    run[3] = True
                else:
                    run[:] = [None, None, None, False]

    def _fired(self, t: float, route: str) -> str | None:
        """The first active cue on this route held long enough since arming."""
        for name in self._cues:
            since = self._runs[name][0]
            if (
                self.cfg.cue_route(name) == route
                and since is not None
                and self._runs[name][3]
                and self._armed_at is not None
                and since >= self._armed_at - _EPS
                and t - since >= self.cfg.cue_hold(name) - _EPS
            ):
                return name
        return None

    def _cue_ref_height(self, name: str) -> float | None:
        since, ref_h, _, _ = self._runs[name]
        if ref_h is not None:
            return ref_h
        pre = [hh for tt, hh in self._hist if since - self.cfg.ref_window_s <= tt < since]
        return statistics.median(pre) if pre else None

    def _open_cue_suspicion(self, name: str, t: float, early: bool) -> Event:
        since = self._runs[name][0]
        self._ref_height = self._cue_ref_height(name)
        self._suspected_at = t
        self._vanished_at = since
        self._suspect_reason = name
        self._suspect_full = not early
        self._suspect_cue = name
        self._return_since = None
        meta = dict(reason=name, vanished_at=since, ref_height=self._ref_height)
        if early:
            meta["early"] = True
        return self._transition(RiderState.FALL_SUSPECTED, "fall_suspected", t, **meta)

    def _escalate(self, t: float) -> Event | None:
        """An early suspicion becomes a full one when the box has been missing
        for vanish_s (the vanish rule, with its own pre-vanish reference) or a
        full cue fires. The confirm delay counts from here."""
        cfg = self.cfg
        if self._absent_since is not None and t - self._absent_since >= cfg.vanish_s - _EPS:
            v = self._absent_since
            pre = [hh for tt, hh in self._hist if v - cfg.ref_window_s <= tt < v]
            self._ref_height = statistics.median(pre) if pre else None
            self._vanished_at, self._suspect_reason, self._suspect_cue = v, self._absent_reason, None
        else:
            name = self._fired(t, "full")
            if name is None:
                return None
            self._ref_height = self._cue_ref_height(name)
            self._vanished_at, self._suspect_reason, self._suspect_cue = (
                self._runs[name][0], name, name)
        self._suspected_at = t
        self._suspect_full = True
        self._return_since = None
        # Announced like any full suspicion, on the frame the vanish rule (or
        # the full cue) would have opened one, so the early suspicion before
        # it can never hide or delay the real one.
        return Event(
            kind="fall_suspected", t=t, state_from=self.state, state_to=self.state,
            meta=dict(reason=self._suspect_reason, vanished_at=self._vanished_at,
                      ref_height=self._ref_height, from_early=True),
        )

    def _shrunk(self, t: float, h: float) -> bool:
        cfg = self.cfg
        lag = [
            (tt, hh)
            for tt, hh in self._hist
            if t - cfg.shrink_lag_start_s <= tt < t - cfg.shrink_lag_end_s
        ]
        if not lag or not self._dts:
            return False
        if lag[-1][0] - lag[0][0] < cfg.shrink_min_cover_s - _EPS:
            return False
        # Span alone lets two samples far apart through when the history has
        # gaps; also require the sample count a gap-free span would have.
        dt = statistics.median(self._dts)
        if dt > 0 and len(lag) < cfg.shrink_min_cover_s / dt + 1 - 1e-6:
            return False
        return h < cfg.shrink_ratio * statistics.median(hh for _, hh in lag)

    def _arm_ok(self, f: FrameFeatures, h: float | None) -> bool:
        cfg = self.cfg
        if cfg.min_arm_height_frac > 0 and (h is None or h < cfg.min_arm_height_frac):
            return False
        if cfg.min_arm_aspect > 0 and (f.box_aspect is None or f.box_aspect < cfg.min_arm_aspect):
            return False
        if edge_cut(cfg.edge_margin, bottom=f.box_bottom_frac) and (
            cfg.edge_arm_scope == "always" or self._needs_evidence()
        ):
            return False
        return True

    def _needs_evidence(self) -> bool:
        """Whether the next arming needs riding evidence (ride_evidence_scope)."""
        cfg = self.cfg
        if cfg.ride_evidence_s <= 0 or self._warm_first:
            return False
        return cfg.ride_evidence_scope == "always" or self._after_fall

    def _track_evidence(self, f: FrameFeatures, t: float, prev_t: float, arm_ok: bool) -> None:
        """Record the rider-like frames (upright, not cut by the frame bottom or
        a side, and arm-eligible). Each is credited with the interval since the previous
        processed frame, capped at twice the usual interval so the first frame
        after a gap cannot stand in for the gap."""
        cfg = self.cfg
        if cfg.ride_evidence_s <= 0:
            return
        if (
            arm_ok
            and upright(f.box_aspect, cfg.ride_aspect)
            and not edge_cut(cfg.edge_margin, bottom=f.box_bottom_frac,
                             left=f.box_left_frac, right=f.box_right_frac)
        ):
            cap = 2 * statistics.median(self._dts) if self._dts else 0.0
            self._evidence.append((t, min(t - prev_t, cap)))
        # Long enough to look back from an alert to the window before its vanish.
        keep = cfg.ride_window_s + cfg.vanish_s + cfg.confirm_s + 1.0
        while self._evidence and self._evidence[0][0] < t - keep:
            self._evidence.popleft()

    def _evidence_in(self, t0: float, t1: float) -> float:
        return sum(d for tt, d in self._evidence if t0 - _EPS <= tt <= t1 + _EPS)

    def _evidence_ok(self, t: float) -> bool:
        """Riding evidence for an arming at t: rider-like time within the last
        ride_window_s of the current presence run, counting only frames after
        the last alert. True whenever the arming needs no evidence."""
        cfg = self.cfg
        if not self._needs_evidence():
            return True
        if self._arm_since is None:
            return False
        lo = max(t - cfg.ride_window_s, self._arm_since)
        if self._evidence_floor is not None:
            lo = max(lo, self._evidence_floor + 1e-6)
        return self._evidence_in(lo, t) >= cfg.ride_evidence_s - _EPS

    def _after_alert(self, t: float) -> None:
        """Bookkeeping when a suspicion confirms (alert or suppressed alert).

        With riding evidence on: evidence from before the fall never counts
        toward re-arming, and the fallen box's height is kept as the post-fall
        reference only if that box looked like a rider before it vanished
        (ride_evidence_s of rider-like time in the ride_window_s before the
        vanish). An alert on someone who was never riding (a person on the
        swim platform) must not set the height a next rider has to reach (this
        matters only with the height gates on). With scope after_rider_fall,
        only such a rider's fall makes the next arming need evidence, and with
        after_fall_calibrated, every alert does once one such fall was seen."""
        cfg = self.cfg
        if cfg.ride_evidence_s <= 0:
            self._after_fall = True
            return
        self._evidence_floor = t
        v = self._vanished_at if self._vanished_at is not None else t
        rider = self._evidence_in(v - cfg.ride_window_s, v) >= cfg.ride_evidence_s - _EPS
        if not rider:
            self._ref_height = None
        self._rider_fell = self._rider_fell or rider
        scope = cfg.ride_evidence_scope
        if scope == "after_rider_fall":
            self._after_fall = rider
        elif scope == "after_fall_calibrated":
            self._after_fall = self._rider_fell
        else:
            self._after_fall = True

    def _return_blink(self, t: float, ok: bool, present: bool) -> bool:
        """True when this frame is a short detector blink inside a return run
        (return_gap_s), so the run goes on through it."""
        if ok or self.cfg.return_gap_s <= 0 or present or self._return_since is None:
            self._return_gap_since = None
            return False
        if self._return_gap_since is None:
            self._return_gap_since = t
        return t - self._return_gap_since < self.cfg.return_gap_s - _EPS

    def _rider_height(self, h: float | None) -> bool:
        if self._ref_height is None:
            return True
        return h is not None and h >= self.cfg.return_height_ratio * self._ref_height

    def _prune(self, t: float) -> None:
        # Keep enough history for the pre-vanish reference (measured back from
        # the vanish, which may be older than t) and for the shrink lag window.
        anchor = self._absent_since if self._absent_since is not None else t
        keep = max(self.cfg.ref_window_s, self.cfg.shrink_lag_start_s) + 0.5
        while self._hist and self._hist[0][0] < anchor - keep:
            self._hist.popleft()
        while self._ahist and self._ahist[0][0] < anchor - keep:
            self._ahist.popleft()

    def _clear_suspicion(self) -> None:
        self._suspected_at = None
        self._vanished_at = None
        self._suspect_reason = None
        self._return_since = None
        self._return_gap_since = None
        self._suspect_full = True
        self._suspect_cue = None

    # -- main step --
    def update(self, f: FrameFeatures) -> list[Event]:
        cfg = self.cfg
        t = f.t
        prev_t = t if self._last_t is None else min(self._last_t, t)
        if t > prev_t:
            self._dts.append(t - prev_t)
        self._last_t = t

        present = f.track_present
        h = f.box_height_frac if present else None
        self._update_cues(t, present, h, f.box_aspect if present else None)
        shrunk = False
        if present and h is not None:
            # History holds every boxed frame, before the shrink cue can veto it,
            # so a shrinking box is still compared against its own true height.
            if cfg.shrink_ratio > 0 and cfg.shrink_route == "full" and self._shrunk(t, h):
                present, shrunk = False, True
            self._hist.append((t, h))
            if self._cues and f.box_aspect is not None:
                self._ahist.append((t, f.box_aspect))

        arm_ok = present and self._arm_ok(f, h)
        # Arming runs credit the gap before their first frame (see module docstring).
        start = prev_t
        if self._arm_credit is not None:
            if arm_ok and self._arm_since is None:
                start = min(prev_t, self._arm_credit)
            self._arm_credit = None
        keep = False  # a blink shorter than arm_gap_s: the arming run goes on through it
        if arm_ok:
            self._arm_gap_since = None
        elif self._arm_since is not None and cfg.arm_gap_s > 0:
            if self._arm_gap_since is None:
                self._arm_gap_since = t
            keep = t - self._arm_gap_since < cfg.arm_gap_s - _EPS
            if not keep:
                self._arm_gap_since = None
        if not keep:
            self._arm_since = _run_start(self._arm_since, arm_ok, start)
        self._recover_since = _run_start(
            self._recover_since, arm_ok and self._rider_height(h), prev_t
        )
        self._track_evidence(f, t, prev_t, arm_ok)
        if present:
            self._absent_since = None
        elif self._absent_since is None:
            self._absent_since = t
            self._absent_reason = "shrink" if shrunk else "vanish"
        self._prune(t)

        events: list[Event] = []
        state = self.state

        if state == RiderState.IDLE:
            if present:
                events.append(self._transition(RiderState.STARTING, "run_started", t))

        elif state == RiderState.STARTING:
            # After an alert, only a rider-height box may arm (a released lock
            # can elect the fallen rider's swimmer box as a new track).
            gated = self._after_fall and cfg.post_fall_arm_gate
            run = self._recover_since if gated else self._arm_since
            if present and self._held(run, t) >= self._next_arm_s - _EPS and self._evidence_ok(t):
                events.append(self._arm(t))
            elif self.absent_for(t) >= cfg.starting_clear_s - _EPS and not present:
                events.append(self._transition(RiderState.IDLE, "start_abandoned", t))

        elif state == RiderState.RIDING:
            if self._absent_since is not None and t - self._absent_since >= cfg.vanish_s - _EPS:
                v = self._absent_since
                pre = [hh for tt, hh in self._hist if v - cfg.ref_window_s <= tt < v]
                self._ref_height = statistics.median(pre) if pre else None
                self._suspected_at = t
                self._vanished_at = v
                self._suspect_reason = self._absent_reason
                self._return_since = None
                events.append(
                    self._transition(
                        RiderState.FALL_SUSPECTED,
                        "fall_suspected",
                        t,
                        reason=self._suspect_reason,
                        vanished_at=v,
                        ref_height=self._ref_height,
                    )
                )
            elif self._cues:
                # A running cue fires on schedule even if the box has since
                # gone missing (a cue followed by a vanish is one fall).
                name = self._fired(t, "full")
                early = name is None
                if early:
                    name = self._fired(t, "early")
                if name is not None:
                    events.append(self._open_cue_suspicion(name, t, early))

        elif state == RiderState.FALL_SUSPECTED:
            if not self._suspect_full:
                ev = self._escalate(t)
                if ev is not None:
                    events.append(ev)
            ok = present and self._rider_height(h)
            if ok and self._suspect_cue is not None and self._runs[self._suspect_cue][0] is not None:
                ok = False  # the box is back but still in the shape that opened the suspicion
            # Timed from the first returning frame: one frame alone never clears.
            if not self._return_blink(t, ok, present):
                self._return_since = _run_start(self._return_since, ok, t)
            if ok and self._held(self._return_since, t) >= cfg.return_s - _EPS:
                # The rider was armed before the vanish and is back at rider
                # height. Prototype: re-arm only once presence covers arm_s and
                # wait in STARTING until then; rearm_on_clear re-arms at once.
                armed = cfg.rearm_on_clear or self._held(self._arm_since, t) >= cfg.arm_s - _EPS
                if armed:
                    self._armed_at = t
                events.append(
                    self._transition(
                        RiderState.RIDING if armed else RiderState.STARTING,
                        "suspicion_cleared",
                        t,
                        reason="returned",
                        suspected_at=self._suspected_at,
                        vanished_at=self._vanished_at,
                    )
                )
                self._clear_suspicion()
            elif self._suspect_full and t - self._suspected_at >= cfg.confirm_s - _EPS:
                meta = dict(
                    reason=self._suspect_reason,
                    suspected_at=self._suspected_at,
                    vanished_at=self._vanished_at,
                    ref_height=self._ref_height,
                    escalated=False,
                    absent_s=self.absent_for(t),
                )
                in_cooldown = (
                    self._last_alert_t is not None
                    and t - self._last_alert_t < cfg.alert_cooldown_s
                )
                if in_cooldown:
                    events.append(
                        self._transition(RiderState.RECOVERY, "rider_down_suppressed", t, **meta)
                    )
                else:
                    self._last_alert_t = t
                    events.append(self._transition(RiderState.RIDER_DOWN, "rider_down", t, **meta))
                self._after_alert(t)
                self._clear_suspicion()

        elif state == RiderState.RIDER_DOWN:
            # Instantaneous alert state; settle into RECOVERY on the next frame.
            events.append(self._transition(RiderState.RECOVERY, "recovery_started", t))

        elif state == RiderState.RECOVERY:
            if cfg.recovery_height_gate:
                ready = self._held(self._recover_since, t) >= cfg.arm_s - _EPS
            else:
                ready = present and self._held(self._arm_since, t) >= cfg.arm_s - _EPS
            if ready and self._evidence_ok(t):
                events.append(self._arm(t))
            elif self.absent_for(t) >= cfg.recovery_clear_s - _EPS and not present:
                events.append(self._transition(RiderState.IDLE, "recovery_complete", t))

        return events
