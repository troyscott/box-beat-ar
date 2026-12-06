"""Vision/audio sensor fusion and timing classification."""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from .audio import OnsetEvent
from .config import FusionConfig
from .vision import ImpactEvent

# Audio events reach the main thread ~1 block + 1 hop after their ADC time; frames take one loop tick.
_SLACK_S = 0.025


class HitKind(StrEnum):
    CONFIRMED = "confirmed"
    VISION_ONLY = "vision_only"
    AUDIO_ONLY = "audio_only"


@dataclass
class Hit:
    kind: HitKind
    t: float                          # best-estimate impact time (audio time when available)
    x: float | None = None
    y: float | None = None
    offset_ms: float | None = None    # (latency-corrected vision t) - (audio t)
    vision: ImpactEvent | None = None
    audio: OnsetEvent | None = None

    def counts(self, require: str) -> bool:
        if require == "both":
            return self.kind is HitKind.CONFIRMED
        if require == "vision":
            return self.kind in (HitKind.CONFIRMED, HitKind.VISION_ONLY)
        if require == "audio":
            return self.kind in (HitKind.CONFIRMED, HitKind.AUDIO_ONLY)
        raise ValueError(require)


class HitFuser:
    """Pairs vision impacts with audio onsets inside ±window after compensating camera latency.

    Events are held until no partner can still arrive (now - latency - window), then emitted as
    CONFIRMED / VISION_ONLY / AUDIO_ONLY. Unpaired events are the false-positive diagnostics.
    """

    def __init__(self, cfg: FusionConfig, learn: bool = False):
        self.cfg = cfg
        self.learn = learn
        self._vision: deque[ImpactEvent] = deque()
        self._audio: deque[OnsetEvent] = deque()
        self.offsets_ms: deque[float] = deque(maxlen=200)   # rolling residuals for confirmed hits
        self.learned_ms: list[float] = []                   # raw (uncompensated) offsets in learn mode

    @property
    def window_s(self) -> float:
        return (self.cfg.learn_window_ms if self.learn else self.cfg.window_ms) / 1000.0

    @property
    def latency_s(self) -> float:
        return 0.0 if self.learn else self.cfg.video_latency_ms / 1000.0

    def add_vision(self, ev: ImpactEvent) -> None:
        self._vision.append(ev)

    def add_audio(self, ev: OnsetEvent) -> None:
        self._audio.append(ev)

    def poll(self, now: float) -> list[Hit]:
        hits: list[Hit] = []
        w, lat = self.window_s, self.latency_s

        # Greedy nearest-neighbour pairing in time order.
        for v in list(self._vision):
            tv = v.t - lat
            best, best_d = None, None
            for a in self._audio:
                d = tv - a.t
                if abs(d) <= w and (best_d is None or abs(d) < abs(best_d)):
                    best, best_d = a, d
            if best is not None:
                self._vision.remove(v)
                self._audio.remove(best)
                off_ms = best_d * 1000.0
                if self.learn:
                    self.learned_ms.append((v.t - best.t) * 1000.0)
                else:
                    self.offsets_ms.append(off_ms)
                hits.append(Hit(HitKind.CONFIRMED, best.t, v.x, v.y, off_ms, v, best))

        # Expire events whose partner window has closed. Vision arrives `lat` late, so audio must wait for it.
        # A vision event is stamped ~lat late already, so its audio partner (stamped at ADC time) is
        # in the queue by now - w. An audio event must wait lat + w for its late-arriving vision partner.
        while self._vision and now - w - _SLACK_S > self._vision[0].t:
            v = self._vision.popleft()
            hits.append(Hit(HitKind.VISION_ONLY, v.t - lat, v.x, v.y, vision=v))
        while self._audio and now - lat - w - _SLACK_S > self._audio[0].t:
            a = self._audio.popleft()
            hits.append(Hit(HitKind.AUDIO_ONLY, a.t, audio=a))

        hits.sort(key=lambda h: h.t)
        return hits

    def suggested_latency_ms(self) -> float | None:
        if len(self.learned_ms) < 5:
            return None
        return statistics.median(self.learned_ms)

    def residual_stats(self) -> tuple[float, float] | None:
        if len(self.offsets_ms) < 3:
            return None
        return statistics.median(self.offsets_ms), statistics.pstdev(self.offsets_ms)


# --------------------------------------------------------------------------- rhythm / reaction timing

class Timing(StrEnum):
    EARLY = "EARLY"
    PERFECT = "PERFECT"
    LATE = "LATE"


@dataclass
class BeatClock:
    """Metronome grid anchored at t0. Classifies a hit by its offset to the nearest beat."""
    bpm: float
    t0: float
    perfect_ms: float = 45.0
    _history: list[float] = field(default_factory=list)

    @property
    def period(self) -> float:
        return 60.0 / self.bpm

    def beat_index(self, t: float) -> int:
        return round((t - self.t0) / self.period)

    def next_beat(self, t: float) -> float:
        n = int((t - self.t0) // self.period) + 1
        return self.t0 + n * self.period

    def classify(self, t: float) -> tuple[Timing, float]:
        err_ms = (t - (self.t0 + self.beat_index(t) * self.period)) * 1000.0
        self._history.append(err_ms)
        if abs(err_ms) <= self.perfect_ms:
            return Timing.PERFECT, err_ms
        return (Timing.EARLY if err_ms < 0 else Timing.LATE), err_ms
