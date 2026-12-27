"""Per-frame feature extraction: turns raw detections + track state into the
compact FrameFeatures vector the event state machine consumes.

Pure Python by design — the state machine and its tests must run without
numpy/cv2 installed. The optional splash score (needs cv2) lives in
`compute_splash_score` and is injected by the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Detection:
    """One detector output box in pixel coords."""

    xyxy: tuple[float, float, float, float]
    conf: float
    cls: str  # "rider_up" | "person_in_water" | "board_loose" | "person" (phase-1 stock model)
    rider: float | None = None  # P(this person is up and riding) from the rider check, None = not scored

    @property
    def width(self) -> float:
        return max(self.xyxy[2] - self.xyxy[0], 1e-6)

    @property
    def height(self) -> float:
        return max(self.xyxy[3] - self.xyxy[1], 1e-6)

    @property
    def aspect(self) -> float:
        return self.height / self.width


@dataclass
class FrameFeatures:
    """Everything the state machine sees about one frame."""

    t: float  # seconds since video start
    rider_up_conf: float = 0.0
    person_in_water_conf: float = 0.0
    board_loose_conf: float = 0.0
    track_present: bool = False
    frames_since_track: int = 0
    time_since_track: float = 0.0  # seconds since the primary track last matched
    box_height_frac: float | None = None  # primary box height / frame height
    box_height_vel: float | None = None  # d(box_height_frac)/dt, 1/s
    box_height_rel_vel: float | None = None  # height_vel / median height over window, 1/s
    box_aspect: float | None = None  # primary box height / width (raw, unsmoothed)
    splash_score: float = 0.0  # 0..1, bright-burst proxy near the rider
    # Primary box edges as fractions of the frame (left/right need the frame width).
    box_bottom_frac: float | None = None
    box_top_frac: float | None = None
    box_left_frac: float | None = None
    box_right_frac: float | None = None
    # decision.logic "evidence" only: the highest probability that a person in
    # view is up and riding (0 = nobody), the machine's running doubt (s) and the
    # doubt at which it alerts now.
    riding: float | None = None
    doubt: float | None = None
    alert_at: float | None = None
    # Share of the picture between the rider's box and the nearest left, right or
    # top edge (0 = touches it).
    edge_gap: float | None = None


def upright(aspect: float | None, min_aspect: float) -> bool:
    """A box at least `min_aspect` times taller than wide (always true at 0).

    A person standing on a board, seen from the boat along the wake, is two to
    three times taller than wide. A swimmer's head and shoulders are about as
    wide as tall. The ratio does not depend on the distance to the camera, but
    it does depend on the view: seen side-on, the box takes in the board's
    length and is often wider than tall while riding."""
    return min_aspect <= 0 or (aspect is not None and aspect >= min_aspect)


def edge_cut(
    margin: float,
    bottom: float | None = None,
    top: float | None = None,
    left: float | None = None,
    right: float | None = None,
) -> bool:
    """Whether a box reaches within `margin` (fraction of the frame) of any of
    the given frame edges (positions as fractions of the frame, None = not
    checked). Off at margin 0. A box the frame cuts off belongs to someone
    close to the camera (swim platform, deck) or leaving the view, and its
    shape is not the person's."""
    if margin <= 0:
        return False
    return (
        any(v is not None and v >= 1.0 - margin for v in (bottom, right))
        or any(v is not None and v <= margin for v in (top, left))
    )


def _as_box(primary):
    """Accept a Track (has .xyxy), a bare (x1,y1,x2,y2) tuple, or None."""
    if primary is None:
        return None
    return getattr(primary, "xyxy", primary)


def _board_containment(board: tuple, rider_box: tuple, inflate: float = 0.4) -> float:
    """Fraction of the board box inside the rider box inflated by `inflate`
    on every side — the geometry of a board underfoot (boards sit at the
    rider's feet and stick out sideways, so raw IoU is useless here)."""
    x1, y1, x2, y2 = rider_box
    w, h = x2 - x1, y2 - y1
    rx1, ry1 = x1 - w * inflate, y1 - h * inflate
    rx2, ry2 = x2 + w * inflate, y2 + h * inflate
    bx1, by1, bx2, by2 = board
    ix = max(min(bx2, rx2) - max(bx1, rx1), 0.0)
    iy = max(min(by2, ry2) - max(by1, ry1), 0.0)
    area = max((bx2 - bx1) * (by2 - by1), 1e-6)
    return ix * iy / area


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


# Phase-1 shim: a stock COCO model only says "person". Split its confidence
# into rider-like vs swimmer-like using box geometry until the fine-tuned
# classes (Phase 2) replace this. An upright rider is tall and reasonably
# large; a swimmer is a short, squat box (head/shoulders above water).
UPRIGHT_ASPECT = 1.4
MIN_RIDER_HEIGHT_FRAC = 0.04


def split_person_conf(det: Detection, frame_height: float) -> tuple[float, float]:
    """Return (rider_up_conf, person_in_water_conf) for a generic 'person' box."""
    height_frac = det.height / frame_height
    if det.aspect >= UPRIGHT_ASPECT and height_frac >= MIN_RIDER_HEIGHT_FRAC:
        return det.conf, 0.0
    return 0.0, det.conf


@dataclass
class FeatureExtractor:
    """Assembles FrameFeatures per frame with light temporal smoothing.

    Confidences are EMA-smoothed so single-frame detector flicker doesn't
    whipsaw the state machine; box-height velocity uses a short finite
    difference over `vel_window_s`.
    """

    fps: float
    frame_height: float
    ema_alpha: float = 0.45
    vel_window_s: float = 0.3
    last_box_memory_s: float = 4.0  # how long the rider's last box anchors board logic
    board_novelty_s: float = 3.0  # a "board" visible longer than this is furniture
    # Control variant: read every stock "person" primary box as upright, i.e.
    # switch off the aspect-ratio swimmer shim. On real footage that shim
    # caused most spurious suspicions; this reproduces the measured control.
    assume_upright: bool = False
    frame_width: float | None = None  # only for the box edge fractions

    _ema: dict[str, float] = field(default_factory=dict)
    _height_hist: list[tuple[float, float]] = field(default_factory=list)  # (t, height_frac)
    _frames_since_track: int = 0
    _last_present_t: float | None = None
    _first_t: float | None = None
    _last_primary_box: tuple[float, float, float, float] | None = None
    _last_primary_t: float | None = None
    _board_hist: list[dict] = field(default_factory=list)  # {box, first_t, last_t}

    def _board_age(self, box: tuple, t: float) -> float:
        """Continuous visible age of a board-shaped detection. Boats carry
        board-shaped furniture (rack boards, towable tubes) that is 'far from
        the rider' all day — only a NEWLY-appeared board is fall evidence."""
        # Long match gap (4 s): furniture detections FLICKER — a towable tube
        # blinking in and out of the detector must keep accumulating age
        # across gaps, or it re-registers as "new" forever. A genuinely loose
        # board still reads age~0 in the alert window because it appears in a
        # location with no board history at all.
        matched = None
        for entry in self._board_hist:
            if t - entry["last_t"] <= 4.0 and iou(box, entry["box"]) > 0.3:
                matched = entry
                break
        if matched is None:
            self._board_hist.append({"box": box, "first_t": t, "last_t": t})
            age = 0.0
        else:
            matched["box"] = box
            matched["last_t"] = t
            age = t - matched["first_t"]
        self._board_hist = [e for e in self._board_hist if t - e["last_t"] <= 4.0]
        return age

    def _smooth(self, key: str, value: float) -> float:
        prev = self._ema.get(key, value)
        out = self.ema_alpha * value + (1 - self.ema_alpha) * prev
        self._ema[key] = out
        return out

    def update(
        self,
        t: float,
        detections: list[Detection],
        primary,
        splash_score: float = 0.0,
    ) -> FrameFeatures:
        """`primary` is the rider's Track (has .xyxy/.cls/.conf), a bare box
        tuple, or None. The rider's up/in-water state is read from the PRIMARY
        track alone — a passenger's squat box elsewhere in frame must not
        inflate person_in_water_conf (the multi-person pollution that drives
        false suspicions on real boat footage). board_loose, being a distinct
        object rather than a person state, is still taken frame-wide.
        """
        raw = {"rider_up": 0.0, "person_in_water": 0.0, "board_loose": 0.0}

        primary_box = _as_box(primary)
        primary_cls = getattr(primary, "cls", None)
        primary_conf = getattr(primary, "conf", 0.0)
        if primary_box is not None:
            if primary_cls in (None, "person"):
                # Stock detector: geometry shim on the rider's OWN box.
                det = Detection(xyxy=primary_box, conf=primary_conf or 1.0, cls="person")
                if self.assume_upright:
                    raw["rider_up"] = det.conf
                else:
                    raw["rider_up"], raw["person_in_water"] = split_person_conf(
                        det, self.frame_height
                    )
            elif primary_cls == "rider_up":
                raw["rider_up"] = primary_conf
            elif primary_cls == "person_in_water":
                raw["person_in_water"] = primary_conf

        if self._first_t is None:
            self._first_t = t
        if primary_box is not None:
            self._last_primary_box = primary_box
            self._last_primary_t = t

        for det in detections:
            # A fine-tuned model labels board_loose directly. With stock COCO
            # weights, a "surfboard" detection is only LOOSE when it is away
            # from the rider — current box, or the last-known box within
            # memory. Two deliberate choices: (1) containment (intersection /
            # board area) against an inflated rider box, not IoU — IoU of a
            # thin board against a tall person box is bounded near zero even
            # underfoot; (2) a board near where the rider vanished does NOT
            # count — that's the rider's own board with the person detection
            # dropped, and letting it corroborate would self-confirm the very
            # track loss it accompanies. No reference box at all -> not loose.
            if det.cls == "board_loose":
                raw["board_loose"] = max(raw["board_loose"], det.conf)
            elif det.cls == "surfboard":
                age = self._board_age(det.xyxy, t)
                ref = primary_box
                if ref is None and self._last_primary_t is not None:
                    if t - self._last_primary_t <= self.last_box_memory_s:
                        ref = self._last_primary_box
                if (
                    ref is not None
                    and age <= self.board_novelty_s
                    and _board_containment(det.xyxy, ref) < 0.25
                ):
                    raw["board_loose"] = max(raw["board_loose"], det.conf)

        track_present = primary_box is not None
        if track_present:
            self._frames_since_track = 0
            self._last_present_t = t
        else:
            self._frames_since_track += 1

        height_frac = None
        height_vel = None
        height_rel_vel = None
        aspect = None
        edges = {}
        if primary_box is not None:
            height_frac = (primary_box[3] - primary_box[1]) / self.frame_height
            edges = dict(
                box_top_frac=primary_box[1] / self.frame_height,
                box_bottom_frac=primary_box[3] / self.frame_height,
            )
            if self.frame_width:
                edges["box_left_frac"] = primary_box[0] / self.frame_width
                edges["box_right_frac"] = primary_box[2] / self.frame_width
            aspect = (primary_box[3] - primary_box[1]) / max(primary_box[2] - primary_box[0], 1e-6)
            # Differentiate the SMOOTHED height with a least-squares slope over
            # the whole window, normalized by the window median — endpoint
            # differences on raw height turn small-rider box jitter into fake
            # collapse velocities.
            smoothed_h = self._smooth("height", height_frac)
            self._height_hist.append((t, smoothed_h))
            cutoff = t - self.vel_window_s
            self._height_hist = [(ht, hv) for ht, hv in self._height_hist if ht >= cutoff]
            n = len(self._height_hist)
            if n >= 2:
                (t0, h0), (t1, h1) = self._height_hist[0], self._height_hist[-1]
                if t1 > t0:
                    height_vel = (h1 - h0) / (t1 - t0)
            if n >= 3:
                mean_t = sum(ht for ht, _ in self._height_hist) / n
                mean_h = sum(hv for _, hv in self._height_hist) / n
                denom = sum((ht - mean_t) ** 2 for ht, _ in self._height_hist)
                if denom > 0:
                    slope = (
                        sum((ht - mean_t) * (hv - mean_h) for ht, hv in self._height_hist)
                        / denom
                    )
                    med = sorted(hv for _, hv in self._height_hist)[n // 2]
                    if med > 0:
                        height_rel_vel = slope / med

        return FrameFeatures(
            t=t,
            rider_up_conf=self._smooth("rider_up", raw["rider_up"]),
            person_in_water_conf=self._smooth("person_in_water", raw["person_in_water"]),
            board_loose_conf=self._smooth("board_loose", raw["board_loose"]),
            track_present=track_present,
            frames_since_track=self._frames_since_track,
            # Wall-clock, not frame arithmetic: on a live source slower than
            # the frame budget, frame counting under-measures real absence
            # time and stretches every loss threshold by the slowdown factor.
            time_since_track=(
                0.0
                if track_present
                else t - (self._last_present_t if self._last_present_t is not None else self._first_t)
            ),
            box_height_frac=height_frac,
            box_height_vel=height_vel,
            box_height_rel_vel=height_rel_vel,
            box_aspect=aspect,
            splash_score=splash_score,
            **edges,
        )


def compute_splash_score(frame_bgr, box, pad: float = 1.5):
    """Bright-pixel burst near the rider's last known box (spray is near-white).

    Returns fraction of near-white pixels in the padded box region, 0..1.
    Requires cv2 + numpy; the pipeline injects the result into
    FeatureExtractor.update() so core logic stays dependency-free.
    """
    import cv2
    import numpy as np

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * pad, (y2 - y1) * pad
    xa, ya = max(int(cx - bw / 2), 0), max(int(cy - bh / 2), 0)
    xb, yb = min(int(cx + bw / 2), w), min(int(cy + bh / 2), h)
    region = frame_bgr[ya:yb, xa:xb]
    if region.size == 0:
        return 0.0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] > 225) & (hsv[..., 1] < 60)
    return float(np.count_nonzero(bright)) / bright.size
