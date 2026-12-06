"""Threaded camera capture that always hands out the newest frame with its arrival timestamp."""
from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 60):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {index}. On macOS grant Camera access to your terminal/IDE "
                "(System Settings > Privacy & Security > Camera) and try --camera 1 for Continuity Camera."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._running = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self.measured_fps = 0.0

    @property
    def size(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def start(self) -> Camera:
        self._running = True
        self._thread.start()
        return self

    def _loop(self) -> None:
        t_prev = None
        while self._running:
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            if t_prev is not None:
                inst = 1.0 / max(1e-4, t - t_prev)
                self.measured_fps = inst if self.measured_fps == 0 else 0.9 * self.measured_fps + 0.1 * inst
            t_prev = t
            with self._cond:
                self._frame, self._t, self._seq = frame, t, self._seq + 1
                self._cond.notify_all()

    def read(self, last_seq: int, timeout: float = 0.5) -> tuple[int, float, np.ndarray] | None:
        """Block until a frame newer than last_seq is available. Returns (seq, t, frame)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > last_seq or not self._running, timeout):
                return None
            if self._frame is None:
                return None
            return self._seq, self._t, self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def list_cameras(max_index: int = 6) -> list[tuple[int, int, int]]:
    found = []
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            found.append((i, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        cap.release()
    return found


class VideoFileSource:
    """Replays a recorded clip with the same read() contract as Camera, paced at the clip's FPS.
    Timestamps come from the container (CAP_PROP_POS_MSEC) rebased onto perf_counter, so the
    tracker sees true inter-frame dt even if the machine can't keep up."""

    def __init__(self, path: str, realtime: bool = True):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        self.realtime = realtime
        self.fps_nominal = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.measured_fps = self.fps_nominal
        self._seq = 0
        self._t0 = time.perf_counter()

    @property
    def size(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def start(self) -> VideoFileSource:
        self._t0 = time.perf_counter()
        return self

    def read(self, last_seq: int, timeout: float = 0.5) -> tuple[int, float, np.ndarray] | None:
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._seq += 1
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if pos <= 0:
            pos = self._seq / self.fps_nominal
        t = self._t0 + pos
        if self.realtime:
            delay = t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        return self._seq, t, frame

    def close(self) -> None:
        self.cap.release()
