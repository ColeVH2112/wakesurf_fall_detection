"""Alert clip capture: a rolling buffer of the recent past that becomes an
mp4 the moment a fall is detected (pre-roll + post-roll).

Frames are held JPEG-encoded — raw 1080p BGR at 15 fps would be ~90 MB/s of
buffer; JPEG at quality 88 is ~30x smaller for visually-identical review
footage. The mp4 is written by a thread: it takes seconds, and the next fall can
come in that time. cv2 is imported lazily so importing this module stays cheap.
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path

from .alerts import say


class ClipBuffer:
    def __init__(
        self,
        out_dir: str | Path,
        stem: str,
        fps: float | None,
        pre_s: float = 12.0,
        post_s: float = 6.0,
        jpeg_quality: int = 88,
    ):
        """fps None: play a clip at the rate its frames came in (a live camera)."""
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
        self._writing: list[threading.Thread] = []

    def add(self, t: float, frame_bgr) -> Path | None:
        """Feed every processed frame; returns a path when a clip is complete and
        being written."""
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
        """Flush an in-progress clip (video ended during post-roll) and wait until
        every clip is on disk."""
        path = self._finalize() if self._active is not None else None
        for thread in self._writing:
            thread.join()
        return path

    def _finalize(self) -> Path | None:
        frames = self._active or []
        self._active = None
        if not frames:
            return None
        fps = self.fps
        if fps is None:
            fps = max(1.0, (len(frames) - 1) / max(frames[-1][0] - frames[0][0], 1e-3))
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            say(f"WARNING: no alert clip saved: {e}")
            return None
        path = self.out_dir / f"{self.stem}_alert_{self._trigger_t:07.1f}s.mp4"
        thread = threading.Thread(target=_write_mp4, args=(path, [j for _, j in frames], fps))
        thread.start()
        self._writing = [t for t in self._writing if t.is_alive()] + [thread]
        self.saved.append(path)
        return path


def _write_mp4(path: Path, jpegs: list[bytes], fps: float) -> None:
    import cv2
    import numpy as np

    writer = None
    for jpeg in jpegs:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if writer is None:
            size = (img.shape[1], img.shape[0])
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                say(f"WARNING: no alert clip saved: cannot write {path}")
                return
        writer.write(img)
    writer.release()
