"""Detector wrapper. Phase 1 uses a stock Ultralytics model's `person` class;
Phase 2 swaps in fine-tuned weights with the custom classes
(rider_up / person_in_water / board_loose) with no pipeline changes.
"""

from __future__ import annotations

from .features import Detection


def resolve_device(device: str | None) -> str:
    """None or "auto" -> mps, then cuda, then cpu.

    Ultralytics itself treats device=None as CPU in this build (measured
    78 ms vs 23 ms per frame against mps on an M-series Mac), which would
    silently blow the frame budget, so "auto" must be resolved here.
    """
    if device not in (None, "", "auto"):
        return str(device)
    try:
        import torch
    except ImportError:
        return "cpu"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class UltralyticsDetector:
    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.25,
        imgsz: int = 960,
        device: str | None = None,
        keep_classes: set[str] | None = None,
    ):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = resolve_device(device)
        self.names = self.model.names  # id -> class name
        # Stock COCO weights: keep 'person' plus 'surfboard' — a surfboard box
        # that does NOT overlap the rider is the Phase-1 proxy for the
        # board_loose class (strong fall evidence). Fine-tuned weights: keep all.
        if keep_classes is None:
            stock = set(self.names.values()) >= {"person", "car", "dog"}
            keep_classes = {"person", "surfboard"} if stock else set(self.names.values())
        self.keep_classes = keep_classes

    def __call__(self, frame_bgr) -> list[Detection]:
        results = self.model.predict(
            frame_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        out: list[Detection] = []
        for box in results.boxes:
            cls_name = self.names[int(box.cls)]
            if cls_name not in self.keep_classes:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            out.append(Detection(xyxy=(x1, y1, x2, y2), conf=float(box.conf), cls=cls_name))
        return out
