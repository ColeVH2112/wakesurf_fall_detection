"""Who is who: keeps the people in the picture apart, so that each has an alarm clock.

decision.logic "evidence" does not pick a rider. Everybody the rider check takes for one
gets a clock of their own (evidence.Clock), and the alarm sounds when any of them stops
riding. What could still hide a fall is a mix-up: the fallen rider's clock is handed
somebody else's box and goes on seeing a rider. This module is there to prevent that. For
every frame:

1. Everybody looks for their box at their own place. Whoever was up also looks within
   reach of it, for somebody who is up, because a rider can make a quick step and the
   camera can shake. _rank() says whose claim comes first. Whoever is plainly still there
   keeps their own box, and somebody who is missing can only be in a box that nobody has
   a better claim to.
2. The detector often boxes a person twice, whole and from the waist up, or boxes their
   spray. Boxes that overlap are one person, unless two people who have both been around
   for alert_s hold them.
3. All other boxes are new people. Somebody who is not up is remembered too when they are
   in view together with a rider, so they are not taken for that rider when they stand up.

Everybody who was in view for alert_s is remembered for KNOWN_S. A passenger the detector
loses for a moment is still that passenger when they come back.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from .evidence import Clock, EvidenceConfig, FrameTime
from .features import Detection, iou

# A box is at somebody's place with this much overlap (intersection over union). With few
# frames per second people move further from one frame to the next, so it falls by 1 per
# second of the usual time between two. Below SAME_PLACE_MIN somebody at the stern could
# pass for a rider who fell above them.
SAME_PLACE, SAME_PLACE_MIN = 0.5, 0.4
# Two boxes of one frame can be one person with this share of the smaller one inside the
# other. If only one of them ends at the bottom edge (somebody at the stern in front of the
# rider), they must have three edges in common instead.
INSIDE = 0.6
SHARED = 0.1  # an edge is shared within this share of the smaller box's size
AT_BOTTOM = 0.1  # a box ends at the bottom edge within this share of its size, because boxes waver
DOWN = 0.15  # somebody lower down than this, in box sizes, and at the bottom edge is somebody else
OTHER_SIZE = 2.0  # somebody this many times bigger or smaller is somebody else
STEP = 0.6  # somebody who does not ride is looked for within this many box sizes
KNOWN_S = 6.0  # somebody who was in view for alert_s is remembered this long after their last box
UNSEEN_S = 1.0  # ... and anybody else this long


class Box(NamedTuple):
    """One person box, and how it ends below."""

    t: float
    d: Detection
    size: float  # the longer side
    cut: bool  # reaches the bottom edge
    low: bool  # ends at the bottom edge, or nearly


class Person(Clock):
    """Somebody in the picture: their clock and their boxes."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_s = 0.0  # how long they have been in the picture
        self.steady = 0.0  # seconds of riding at second_p, less those without, up to steady_s
        self.fair = 0.0  # the same at arm_p
        self.now: list[Box] = []  # in this frame, the one that is surely theirs first
        self.first: Box | None = None  # that one, in the first frame that showed them
        self.last: Box | None = None  # ... and in the last one
        self.up: list[Box] = []  # that one, when they were up within the last alert_s

    def places(self) -> list[Box]:
        return [*self.up, self.last]


class Watch:
    """Everybody in the picture. Call update() once per frame, then hand the people to
    EvidenceMachine.update()."""

    def __init__(
        self,
        config: EvidenceConfig,
        frame_size: tuple[float, float] | None = None,
        roi: tuple[float, float, float, float] | None = None,
    ):
        """`frame_size` is (width, height), `roi` the part the detector sees, in pixels.
        The rules for the picture's edges need the frame size."""
        self.cfg = config
        self.frame_size = frame_size
        self.roi = roi
        self.people: list[Person] = []
        self.t = 0.0  # seconds of picture so far, so a stalled camera makes nobody older
        self._before = 0.0  # the same in the previous frame
        self._time = FrameTime()

    def update(self, t: float, boxes: list[Detection]) -> list[Person]:
        """Everybody who is known, with what this frame says about them. Every box needs
        a riding probability."""
        cfg = self.cfg
        dt = self._time.step(t)
        self._before, self.t = self.t, self.t + dt
        seen = [self._box(d) for d in boxes]
        groups = _groups([b for b in seen if self._up(b)])
        for x in self.people:
            x.now = []
        holder = self._claim(seen)
        for g in groups:
            x = next((holder[id(b)] for b in g if id(b) in holder), None)
            free = [b for b in g if id(b) not in holder]
            if x:
                x.now += free  # the other boxes of somebody up are theirs too
            elif free:
                self._new(free)
        if any(x.armed and x.now and self._up(x.now[0]) for x in self.people):
            for b in seen:
                if not self._up(b) and id(b) not in holder and not any(_one_person(a, b) for g in groups for a in g):
                    self._new([b])

        watched = any(x.armed for x in self.people)
        for x in self.people:
            x.p = max((b.d.rider for b in x.now), default=0.0)
            if x.now:
                x.last = x.now[0]
                x.seen_s += dt
            if x.p >= cfg.accept:
                x.up.append(x.now[0])
                x.edge_gap = min(self.edge_gap(b.d) for b in x.now) if self.frame_size else None
            x.up = [b for b in x.up if b.t >= self.t - cfg.alert_s]
            x.steady = self._steady(x.steady, dt if x.p >= cfg.second_p else -dt)
            x.fair = self._steady(x.fair, dt if x.p >= cfg.arm_p else -dt)
            x.clear_p = cfg.second_p if watched and x.fair < cfg.steady_s else cfg.arm_p
            x.can_arm = self._can_arm(x, watched)
        self.people = [x for x in self.people if x.armed or self.t - x.last.t <= (
            KNOWN_S if x.seen_s >= cfg.alert_s else UNSEEN_S)]
        return self.people

    def _up(self, b: Box) -> bool:
        return b.d.rider >= self.cfg.accept

    def _steady(self, s: float, dt: float) -> float:
        return min(max(0.0, s + dt), self.cfg.steady_s)

    def _claim(self, seen: list[Box]) -> dict[int, Person]:
        """Rules 1 and 2: who is in which box. Returns the holders by id of the box."""
        new = self.cfg.alert_s
        same = max(SAME_PLACE_MIN, SAME_PLACE - self._time.usual)
        claims = []
        for x in self.people:
            for b in seen:
                here = x.last.t >= self._before and iou(x.last.d.xyxy, b.d.xyxy) > same
                near = here or any(iou(a.d.xyxy, b.d.xyxy) > same for a in x.places())
                if near or (self._up(b) and self._reaches(x, b)):
                    fit = max(_fit(a, b) for a in x.places()) - (0 if near else 1 - b.d.rider)
                    claims.append((self._rank(x, b, here, near), -fit, near, x, b))
        claims.sort(key=lambda c: c[:2])

        holder: dict[int, Person] = {}
        for _, _, near, x, b in claims:
            if x.now or id(b) in holder:
                continue
            if not near and any(_one_person(h, b) and _shared(h, b) >= 2 for y in self.people for h in y.now):
                continue  # more likely another box of somebody who has one already
            holder[id(b)], x.now = x, [b]
        for _, _, near, x, b in claims:  # whoever is left without a box may be part of the holder
            y = holder.get(id(b))
            if not x.now and x in self.people and y and y is not x and (near or self._piece(y, x)) \
                    and min(x.seen_s, y.seen_s) < new and any(_one_person(a, b) for a in x.places()):
                holder[id(b)] = self._merge(x, y, b)
        return holder

    def _rank(self, x: Person, b: Box, here: bool, near: bool) -> int:
        """Whose claim to a box comes first. `here`: they were in that place one frame ago,
        `near`: within the last alert_s they were up, or when last seen."""
        if x.armed and not self._up(b):
            return 4  # they have stopped riding, unless this is somebody else
        if here:
            return 0
        if near and self.t - x.last.t <= UNSEEN_S:
            return 1  # lost for a moment
        return 2 if x.armed or x.seen_s >= self.cfg.alert_s else 3  # nobody knows them yet

    @staticmethod
    def _piece(y: Person, x: Person) -> bool:
        """Did y first appear as a box that touched x's?"""
        return any(a.t == y.first.t and iou(a.d.xyxy, y.first.d.xyxy) > 0 for a in x.up)

    def _merge(self, x: Person, y: Person, b: Box) -> Person:
        """Two people are one, and this is their box. Whoever is watched stays."""
        keep, drop = (x, y) if x.armed and not y.armed else (y, x)
        drop.now, keep.now = [], [b]
        self.people.remove(drop)
        return keep

    def _new(self, boxes: list[Box]) -> None:
        x = Person()
        x.now, x.first, x.last = boxes, boxes[0], boxes[0]
        self.people.append(x)

    def _can_arm(self, x: Person, watched: bool) -> bool:
        """Somebody cut off by the bottom edge is mostly the next rider or the crew at the
        stern. They start a ride after steady_s of steady riding (the camera points too
        high), or if they had an alarm before, which may have been a false one. While
        somebody is watched already, nobody near the bottom edge does."""
        if not x.now:
            return False
        big = max(x.now, key=lambda b: b.size)
        if big.low and watched:
            return False
        return not big.cut or x.alarmed or x.steady >= self.cfg.steady_s

    def _reaches(self, x: Person, b: Box) -> bool:
        """Can this box of somebody who is up be the person, going by where they were and how
        big they were? One at the bottom edge only if their feet were about as low before.
        Whoever rides is looked for further away. Anybody else has made a step at most."""
        cfg = self.cfg
        rides = x.armed or x.fair > 0
        if not rides and (self.t - x.last.t > UNSEEN_S or not self._up(x.last)):
            return False
        for a in x.up or [x.last]:
            if b.low and b.d.xyxy[3] - a.d.xyxy[3] > DOWN * a.size:
                continue
            if max(a.size, b.size) > OTHER_SIZE * min(a.size, b.size):
                continue
            far = cfg.follow_dist + cfg.follow_rate * (self.t - a.t) if rides else STEP
            if _distance(a.d, b.d) <= far * max(a.size, b.size):
                return True
        return False

    def _box(self, d: Detection) -> Box:
        size = max(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1])
        gap = self.bottom_gap(d)
        return Box(self.t, d, size, cut=gap <= 0, low=gap <= AT_BOTTOM * size)

    def bottom_gap(self, d: Detection) -> float:
        """Pixels between a box and the bottom edge of what the detector sees (the frame,
        or the ROI). 0 within edge_margin of it, infinite with the edge rules off."""
        margin = self.cfg.edge_margin
        if self.frame_size is None or margin <= 0:
            return math.inf
        gap = (self.roi[3] if self.roi else self.frame_size[1]) - d.xyxy[3]
        return 0.0 if gap <= margin * self.frame_size[1] else gap

    def edge_gap(self, d: Detection) -> float:
        """How far a box is from the left, right or top edge of what the detector sees,
        as a share of the frame's width or height."""
        w, h = self.frame_size
        x1, y1, x2, _ = self.roi or (0.0, 0.0, w, h)
        return max(0.0, min((d.xyxy[0] - x1) / w, (x2 - d.xyxy[2]) / w, (d.xyxy[1] - y1) / h))


def _groups(boxes: list[Box]) -> list[list[Box]]:
    """Boxes of one frame that can be one person, the biggest first."""
    groups: list[list[Box]] = []
    for b in sorted(boxes, key=lambda b: -b.size):
        hit = [g for g in groups if any(_one_person(a, b) for a in g)]
        groups = [g for g in groups if g not in hit]
        groups.append(sorted((a for g in hit for a in g), key=lambda a: -a.size) + [b])
    return groups


def _one_person(a: Box, b: Box) -> bool:
    """Can two boxes of (almost) the same moment show one person?"""
    if a.low != b.low:
        return _shared(a, b) >= 3
    p, q = a.d.xyxy, b.d.xyxy
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    area = min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1]))
    return w > 0 and h > 0 and w * h >= INSIDE * area


def _shared(a: Box, b: Box) -> int:
    """How many edges two boxes have in common. A second box of the same person is mostly
    the first one cut off at one side."""
    near = SHARED * min(a.size, b.size)
    return sum(abs(p - q) <= near for p, q in zip(a.d.xyxy, b.d.xyxy))


def _fit(a: Box, b: Box) -> float:
    """How well box b fits the place a: the overlap, less for middles that are apart."""
    p, q = a.d.xyxy, b.d.xyxy
    across = math.hypot(max(p[2], q[2]) - min(p[0], q[0]), max(p[3], q[3]) - min(p[1], q[1]))
    return iou(p, q) - (_distance(a.d, b.d) / max(across, 1.0)) ** 2


def _distance(a: Detection, b: Detection) -> float:
    """Between the middles of two boxes, in pixels."""
    p, q = a.xyxy, b.xyxy
    return math.hypot(p[0] + p[2] - q[0] - q[2], p[1] + p[3] - q[1] - q[3]) / 2
