"""Rider check: is the person in this box riding a wave right now?

The detector finds people. On a real session the people are the rider, jet-ski
drivers, swimmers waiting for a start, the crew on the platform and, in a
broadcast, a commentator in a corner picture. This second stage looks at a
square crop around each person box and returns the probability that the person
is up and riding.

`crop_square` is the one definition of the crop: training data
(scripts/rider/extract_crops.py), cached probabilities and the live pipeline
all use it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .features import Detection

CROP_SIZE = 128  # px, the stored crop
CROP_CONTEXT = 2.0  # crop side / longer box side: the wave, board or jet ski stay in view
CROP_MIN_SIDE = 24  # px in the frame; a tiny box still gets some surroundings
PAD_VALUE = 114  # gray outside the frame, as in the detector's letterbox


def crop_square(
    frame: np.ndarray,
    box: tuple[float, float, float, float],
    size: int = CROP_SIZE,
    context: float = CROP_CONTEXT,
) -> np.ndarray:
    """The square around `box` (x1, y1, x2, y2 in frame pixels), resized to
    size x size. Parts outside the frame are gray, so a person cut off by the
    frame edge looks cut off."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    side = int(round(max(CROP_MIN_SIDE, context * max(x2 - x1, y2 - y1))))
    left = int(round((x1 + x2) / 2 - side / 2))
    top = int(round((y1 + y2) / 2 - side / 2))
    xa, ya = max(0, left), max(0, top)
    xb, yb = min(w, left + side), min(h, top + side)
    if xb <= xa or yb <= ya:
        return np.full((size, size, 3), PAD_VALUE, np.uint8)
    patch = frame[ya:yb, xa:xb]
    if xa != left or ya != top or xb != left + side or yb != top + side:
        patch = cv2.copyMakeBorder(
            patch, ya - top, top + side - yb, xa - left, left + side - xb,
            cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3,
        )
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(patch, (size, size), interpolation=interp)


def view(crop: np.ndarray, size: int, context: float) -> np.ndarray:
    """What a model sees: the middle of a stored crop, `context` box sides wide,
    at size x size. The stored crop is CROP_CONTEXT box sides wide."""
    n = crop.shape[0]
    k = int(round(n * context / CROP_CONTEXT))
    if k < n:
        a = (n - k) // 2
        crop = crop[a : a + k, a : a + k]
    if crop.shape[0] == size:
        return crop
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


ARCHS = ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0")
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_model(arch: str = "resnet18", pretrained: bool = False):
    """An ImageNet backbone with one output (the logit of P(riding))."""
    import torch.nn as nn
    import torchvision.models as M

    if arch not in ARCHS:
        raise ValueError(f"rider check arch must be one of {ARCHS}, got {arch!r}")
    net = getattr(M, arch)(weights="DEFAULT" if pretrained else None)
    if arch == "resnet18":
        net.fc = nn.Linear(net.fc.in_features, 1)
    else:
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
    return net


def normalize(x):
    """RGB batch in 0..1 -> ImageNet-normalized."""
    mean = x.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class RiderCheck:
    """Scores the person boxes of a frame: a copy of each Detection with `rider`
    filled in. `weights` is a checkpoint of scripts/rider/train.py, or several of
    them in one file (scripts/rider/export.py), whose probabilities are averaged."""

    def __init__(self, weights: str, device: str | None = None, min_conf: float = 0.1):
        import torch

        from .detector import resolve_device

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        self.size, self.context = int(ckpt["size"]), float(ckpt["context"])
        self.min_conf = min_conf
        self.device = resolve_device(device)
        self.models = []
        for state in ckpt.get("states") or [ckpt["state"]]:
            net = build_model(ckpt["arch"])
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
            self.models.append(net.eval().to(self.device))
        # The first pass compiles; do it now and not when the first rider gets up.
        self.probabilities(np.zeros((1, self.size, self.size, 3), np.uint8))

    def probabilities(self, crops: np.ndarray) -> list[float]:
        """P(riding) for a batch of views (N, size, size, 3), BGR."""
        import torch

        with torch.no_grad():
            x = torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2).flip(1).float() / 255
            x = normalize(x)
            p = sum(torch.sigmoid(net(x).squeeze(1)) for net in self.models) / len(self.models)
            return p.float().cpu().tolist()

    def __call__(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        rows = [i for i, d in enumerate(detections) if d.cls == "person" and d.conf >= self.min_conf]
        if not rows:
            return detections
        crops = np.stack([
            view(crop_square(frame, detections[i].xyxy), self.size, self.context) for i in rows
        ])
        out = list(detections)
        for i, v in zip(rows, self.probabilities(crops)):
            out[i] = replace(detections[i], rider=v)
        return out


@dataclass
class RiderCheckConfig:
    """The rider_check section, used by decision.logic "evidence"."""

    weights: str | None = None  # scripts/rider/export.py
    min_conf: float = 0.1  # detector confidence a person box needs to be looked at

    def __post_init__(self) -> None:
        if not 0.0 < self.min_conf <= 1.0:
            raise ValueError(f"rider_check.min_conf must be in (0, 1], got {self.min_conf}")

    @classmethod
    def from_dict(cls, d: dict) -> "RiderCheckConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown rider_check config keys: {sorted(unknown)} "
                f"(valid: {sorted(cls.__dataclass_fields__)})"
            )
        return cls(**d)
