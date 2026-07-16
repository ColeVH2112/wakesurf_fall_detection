"""Model-assisted pre-labeling: run a stock person detector over sampled frames
and write YOLO-format label files, so labeling in CVAT/Label Studio/Roboflow is
correction rather than drawing (brief §6.2).

    python scripts/prelabel.py [data/frames] [data/labels/prelabels]

Pre-labels use class 0 (rider_up) for tall boxes and 1 (person_in_water) for
squat boxes via the same phase-1 geometry shim as the live pipeline — fix them
during review, that's the point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from wakesurf_fall_detection.detector import UltralyticsDetector
from wakesurf_fall_detection.features import split_person_conf

CLASS_IDS = {"rider_up": 0, "person_in_water": 1, "board_loose": 2}


def main(frames_dir: str = "data/frames", out_dir: str = "data/labels/prelabels") -> None:
    detector = UltralyticsDetector()
    out_root = Path(out_dir)
    frames = sorted(Path(frames_dir).rglob("*.jpg"))
    print(f"{len(frames)} frames to pre-label")

    for i, frame_path in enumerate(frames):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lines = []
        for det in detector(frame):
            rider, _swim = split_person_conf(det, h)
            cls_id = CLASS_IDS["rider_up"] if rider > 0 else CLASS_IDS["person_in_water"]
            x1, y1, x2, y2 = det.xyxy
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        out = out_root / frame_path.parent.name / f"{frame_path.stem}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + ("\n" if lines else ""))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(frames)}")
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
