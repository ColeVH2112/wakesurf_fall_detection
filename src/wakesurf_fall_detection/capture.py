"""Reading a live camera: always its newest frame, and never the end of the run.

A camera does not wait. Frames read in order by a computer that is slower than
the camera are older and older, and so is the alarm. So a thread reads the camera
all the time and keeps only the newest frame, with the time it came in. The same
thread opens a camera that stopped sending again, for as long as it takes.

A camera that hangs can also send its last picture over and over, with the rider
still up on it. A picture that is the same as the one before is not a new frame,
and a camera that sends nothing else is opened again too.

Whatever the reason, a camera that sends nothing, frames that cannot be read or a
computer that hangs: when no frame has been watched for LOST_S, the Watchdog says so.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from .alerts import say

LOST_S = 2.0  # no frame watched for this long: nobody is watching the rider
LOST_REPEAT_S = 10.0  # and the driver is told so again this often
FROZEN_S = 5.0  # the same picture for this long: open the camera again
RETRY_S = 1.0  # between attempts to open it again
# Two pictures are the same one if at most SAME_SHARE of their pixels differ by more
# than SAME_LEVELS of 255. Moving water is never that still for more than 0.13 s in the
# four recorded sessions whose stream did not stutter, and 18 freezes of 2 to 5 s in the
# other six were.
SAME_LEVELS, SAME_SHARE = 3, 0.01


class LiveCamera:
    """The newest frame of a camera that is already open (`capture`, a cv2.VideoCapture).

    `reopen` returns a new capture of the same camera. With `stride` N only every
    Nth frame is decoded.
    """

    def __init__(self, capture, reopen: Callable, stride: int = 1, lost_s: float = LOST_S,
                 retry_s: float = RETRY_S):
        self.sent = 0  # new frames since the first one that was read, counting only every stride-th
        self._reading = False
        self._capture, self._reopen = capture, reopen
        self._stride, self._lost_s, self._retry_s = stride, lost_s, retry_s
        self._newest: tuple[float, object] | None = None
        self._last_picture, self._new_at = None, 0.0  # a few pixels of the last new frame, and when
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def read(self) -> tuple[float, object] | None:
        """(time.monotonic() when it came in, frame) for the newest frame not read
        yet, or None when none came in for lost_s."""
        with self._ready:
            self._ready.wait_for(lambda: self._newest is not None, timeout=self._lost_s)
            newest, self._newest = self._newest, None
            if newest is not None and not self._reading:
                self.sent, self._reading = 1, True
        return newest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)  # it may be stuck in a read: it is a daemon

    def _run(self) -> None:
        n = 0
        while not self._stop.is_set():
            try:
                ok = self._next(decode=n % self._stride == 0)
            except Exception:  # a broken frame, or a driver that gave up
                ok = False
            n += 1
            while not ok and not self._stop.wait(self._retry_s):
                ok = self._open_again()
        self._capture.release()

    def _next(self, decode: bool) -> bool:
        """Take the camera's next frame. False: it sent none, or the same one for too long."""
        if not self._capture.grab():
            return False
        if not decode:
            return True
        ok, frame = self._capture.retrieve()
        now = time.monotonic()
        if ok and self._is_new(frame):
            self._new_at = now
            with self._ready:
                self._newest = (now, frame)
                self.sent += 1
                self._ready.notify()
        return ok and now - self._new_at < FROZEN_S

    def _open_again(self) -> bool:
        try:
            self._capture.release()
            self._capture = self._reopen()
            self._new_at = time.monotonic()
            return self._capture.isOpened()
        except Exception:
            return False

    def _is_new(self, frame) -> bool:
        picture, last = frame[::16, ::16].astype(int), self._last_picture
        if last is not None and last.shape == picture.shape:
            if (abs(picture - last) > SAME_LEVELS).mean() <= SAME_SHARE:
                return False
        self._last_picture = picture
        return True


class Watchdog:
    """Calls `alarm(seconds)` when no frame has been watched for lost_s, and again every
    repeat_s. In a thread of its own, so it also speaks up when the loop is stuck."""

    def __init__(self, alarm: Callable[[float], None], lost_s: float = LOST_S,
                 repeat_s: float = LOST_REPEAT_S):
        self._alarm, self._lost_s, self._repeat_s = alarm, lost_s, repeat_s
        self._watched_at = time.monotonic()
        self._told_at: float | None = None  # when the driver was last told
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)
        self._thread.start()

    def watched(self) -> float | None:
        """A frame was watched. Returns how long none had been, if the driver was told."""
        with self._lock:
            now = time.monotonic()
            blind = now - self._watched_at if self._told_at is not None else None
            self._watched_at, self._told_at = now, None
        return blind

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            with self._lock:
                now, told = time.monotonic(), self._told_at
                blind = now - self._watched_at
                tell = blind >= self._lost_s and (told is None or now - told >= self._repeat_s)
                if tell:
                    self._told_at = now
            if tell:
                try:
                    self._alarm(blind)
                except Exception as e:  # the next alarm must still come
                    say(f"WARNING: the camera alarm failed: {e!r}")


def stay_awake() -> subprocess.Popen | None:
    """Keep a Mac from going to sleep in the middle of a run, where it would watch
    nobody. Ends with this process, or when terminated."""
    if sys.platform != "darwin":
        return None
    try:
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except OSError:
        return None
