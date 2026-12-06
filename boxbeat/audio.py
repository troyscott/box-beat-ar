"""Low-latency transient (thwack) detector on the mic stream.

Detection runs on short hops of a pre-emphasised signal (first difference ~ +6 dB/oct high-pass, which
suppresses voice/music bass and HVAC rumble while keeping the broadband impact click). A hop fires when
its energy exceeds an adaptive noise floor by `threshold_db`. Onset timestamps are sample-accurate and
mapped into the time.perf_counter() domain so they are comparable to video frame timestamps.
"""
from __future__ import annotations

import math
import queue
import time
from dataclasses import dataclass

import numpy as np

from .config import AudioConfig


@dataclass
class OnsetEvent:
    t: float          # perf_counter seconds
    level_db: float   # hop energy, dBFS
    floor_db: float


class OnsetDetector:
    """Pure DSP; no I/O. Feed blocks with the perf_counter time of their first sample."""

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self.sr = cfg.samplerate
        self.hop = cfg.hop
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_t0 = 0.0            # time of _buf[0]
        self._prev_sample = 0.0
        self._floor_db = -70.0
        self._alpha = 1.0 - math.exp(-self.hop / (self.sr * cfg.floor_tau_s))
        self._last_onset_t = -1e9
        self.level_db = -120.0        # last hop level, for metering
        self._warmup = max(1, int(0.25 * self.sr / self.hop))
        self._warm_hops = 0

    @property
    def floor_db(self) -> float:
        return self._floor_db

    def process(self, block: np.ndarray, t0: float) -> list[OnsetEvent]:
        x = np.asarray(block, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        # Pre-emphasis across block boundaries.
        d = np.empty_like(x)
        d[0] = x[0] - self._prev_sample
        d[1:] = np.diff(x)
        self._prev_sample = float(x[-1])

        if self._buf.size == 0:
            self._buf_t0 = t0
        self._buf = np.concatenate([self._buf, d])
        n_hops = self._buf.size // self.hop
        if n_hops == 0:
            return []
        frames = self._buf[: n_hops * self.hop].reshape(n_hops, self.hop)
        energy = np.mean(frames.astype(np.float64) ** 2, axis=1)
        levels = 10.0 * np.log10(energy + 1e-12)

        events: list[OnsetEvent] = []
        c = self.cfg
        for i, lvl in enumerate(levels):
            lvl = float(lvl)
            t_hop = self._buf_t0 + i * self.hop / self.sr
            self.level_db = lvl
            if self._warm_hops < self._warmup:
                # Seed the floor from the first ~250 ms instead of guessing; no detections meanwhile.
                self._warm_hops += 1
                n = self._warm_hops
                self._floor_db = lvl if n == 1 else self._floor_db + (lvl - self._floor_db) / n
                continue
            above = lvl - self._floor_db
            if (above >= c.threshold_db and lvl >= c.abs_floor_db
                    and t_hop - self._last_onset_t >= c.refractory_s):
                # Refine to the first sample in the hop that crosses half the hop peak.
                f = np.abs(frames[i])
                k = int(np.argmax(f >= 0.5 * f.max()))
                t_on = t_hop + k / self.sr
                events.append(OnsetEvent(t_on, lvl, self._floor_db))
                self._last_onset_t = t_on
            # Asymmetric EMA: falls fast, rises slowly, and ignores hops that are themselves transients,
            # so impacts don't raise the floor but sustained noise (music, fan) does.
            if above < c.threshold_db:
                a = self._alpha if above > 0 else min(1.0, self._alpha * 8)
                self._floor_db += a * above

        consumed = n_hops * self.hop
        self._buf = self._buf[consumed:]
        self._buf_t0 += consumed / self.sr
        return events


class MicStream:
    """sounddevice InputStream wrapper. Onset detection runs inside the PortAudio callback (numpy on
    a 256-sample block is ~tens of µs) and events are handed to the main thread via a queue."""

    def __init__(self, cfg: AudioConfig):
        import sounddevice as sd  # imported lazily so tests don't need PortAudio

        self.cfg = cfg
        self.detector = OnsetDetector(cfg)
        self.events: queue.SimpleQueue[OnsetEvent] = queue.SimpleQueue()
        self.status_flags = 0
        self._sd = sd
        self._stream = sd.InputStream(
            device=cfg.device, channels=1, samplerate=cfg.samplerate, blocksize=cfg.blocksize,
            dtype="float32", latency="low", callback=self._callback,
        )
        self._clock_offset = 0.0  # perf_counter - stream.time

    def _callback(self, indata, frames, time_info, status):  # PortAudio thread
        if status:
            self.status_flags += 1
        adc = getattr(time_info, "inputBufferAdcTime", 0.0) or 0.0
        if adc > 0:
            t0 = adc + self._clock_offset
        else:
            # Some CoreAudio devices report 0; fall back to "now minus block duration".
            t0 = time.perf_counter() - frames / self.cfg.samplerate
        for ev in self.detector.process(indata[:, 0], t0):
            self.events.put(ev)

    def start(self) -> MicStream:
        self._stream.start()
        # Sample both clocks back-to-back; repeat and keep the tightest pair.
        best = (1e9, 0.0)
        for _ in range(20):
            a = time.perf_counter()
            st = self._stream.time
            b = time.perf_counter()
            if b - a < best[0]:
                best = (b - a, (a + b) / 2 - st)
        self._clock_offset = best[1]
        return self

    def drain(self) -> list[OnsetEvent]:
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    @property
    def input_latency_s(self) -> float:
        return float(self._stream.latency)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def list_devices() -> str:
    import sounddevice as sd
    return str(sd.query_devices())
