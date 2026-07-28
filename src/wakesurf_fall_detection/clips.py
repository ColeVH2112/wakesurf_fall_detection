"""Alert clip capture: a rolling buffer of the recent past that becomes an
mp4 the moment a fall is detected (pre-roll + post-roll).

Frames are held JPEG-encoded — raw 1080p BGR at 15 fps would be ~90 MB/s of
buffer; JPEG at quality 88 is ~30x smaller for visually-identical review
footage. cv2 is imported lazily so importing this module stays cheap.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path


class ClipBuffer:
    def __init__(
        self,
        out_dir: str | Path,
        stem: str,
        fps: float,
        pre_s: float = 12.0,
        post_s: float = 6.0,
        jpeg_quality: int = 88,
    ):
        self.out_dir = Path(out_dir)
        self.stem = stem
        self.fps = fps
        self.pre_s = pre_s
        self.post_s = post_s
        self.jpeg_quality = jpeg_quality
        self._ring: deque[tuple[float, bytes]] = deque()
        self._active: list[tuple[float, bytes]] | None = None
        self._post_end: float = 0.0
        self._trigger_t: float = 0.0
        self.saved: list[Path] = []

    def add(self, t: float, frame_bgr) -> Path | None:
        """Feed every processed frame; returns a path when a clip finalizes."""
        import cv2

        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return None
        entry = (t, jpeg.tobytes())

        self._ring.append(entry)
        while self._ring and t - self._ring[0][0] > self.pre_s:
            self._ring.popleft()

        if self._active is not None:
            self._active.append(entry)
            if t >= self._post_end:
                return self._finalize()
        return None

    @property
    def is_active(self) -> bool:
        """True while a triggered clip is still recording its post-roll."""
        return self._active is not None

    def trigger(self, t: float) -> None:
        """An alert fired: capture pre-roll now, keep recording post-roll."""
        if self._active is not None:
            # Overlapping alert: extend the current clip instead of splitting.
            self._post_end = t + self.post_s
            return
        self._trigger_t = t
        self._active = list(self._ring)
        self._post_end = t + self.post_s

    def close(self) -> Path | None:
        """Flush an in-progress clip (video ended during post-roll)."""
        if self._active is not None:
            return self._finalize()
        return None

    def _finalize(self) -> Path | None:
        import cv2
        import numpy as np

        frames = self._active or []
        self._active = None
        if not frames:
            return None

        first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        h, w = first.shape[:2]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.stem}_alert_{self._trigger_t:07.1f}s.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        try:
            for _, jpeg in frames:
                writer.write(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        finally:
            writer.release()
        self.saved.append(path)
        return path
