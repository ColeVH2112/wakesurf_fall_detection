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
    splash_score: float = 0.0  # 0..1, bright-burst proxy near the rider


def _as_box(primary):
    """Accept a Track (has .xyxy), a bare (x1,y1,x2,y2) tuple, or None."""
    if primary is None:
        return None
    return getattr(primary, "xyxy", primary)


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

    _ema: dict[str, float] = field(default_factory=dict)
    _height_hist: list[tuple[float, float]] = field(default_factory=list)  # (t, height_frac)
    _frames_since_track: int = 0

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
                raw["rider_up"], raw["person_in_water"] = split_person_conf(
                    det, self.frame_height
                )
            elif primary_cls == "rider_up":
                raw["rider_up"] = primary_conf
            elif primary_cls == "person_in_water":
                raw["person_in_water"] = primary_conf

        for det in detections:
            if det.cls == "board_loose":
                raw["board_loose"] = max(raw["board_loose"], det.conf)

        track_present = primary_box is not None
        if track_present:
            self._frames_since_track = 0
        else:
            self._frames_since_track += 1

        height_frac = None
        height_vel = None
        if primary_box is not None:
            height_frac = (primary_box[3] - primary_box[1]) / self.frame_height
            self._height_hist.append((t, height_frac))
            cutoff = t - self.vel_window_s
            self._height_hist = [(ht, hv) for ht, hv in self._height_hist if ht >= cutoff]
            if len(self._height_hist) >= 2:
                (t0, h0), (t1, h1) = self._height_hist[0], self._height_hist[-1]
                if t1 > t0:
                    height_vel = (h1 - h0) / (t1 - t0)

        return FrameFeatures(
            t=t,
            rider_up_conf=self._smooth("rider_up", raw["rider_up"]),
            person_in_water_conf=self._smooth("person_in_water", raw["person_in_water"]),
            board_loose_conf=self._smooth("board_loose", raw["board_loose"]),
            track_present=track_present,
            frames_since_track=self._frames_since_track,
            time_since_track=self._frames_since_track / self.fps,
            box_height_frac=height_frac,
            box_height_vel=height_vel,
            splash_score=splash_score,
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
