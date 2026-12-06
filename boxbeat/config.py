"""Runtime configuration and persisted HSV calibration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class HSVConfig:
    # Red wraps the OpenCV hue circle (0..179), so two hue bands are OR'd together.
    h_lo1: int = 0
    h_hi1: int = 10
    h_lo2: int = 165
    h_hi2: int = 179
    s_lo: int = 120
    s_hi: int = 255
    v_lo: int = 70
    v_hi: int = 255
    blur: int = 5            # Gaussian kernel (odd), 0 disables
    morph: int = 5           # open/close kernel, 0 disables
    min_radius_px: int = 8
    min_circularity: float = 0.55


@dataclass
class TrackerConfig:
    # Constant-acceleration Kalman on (x, y, r). Units: px, seconds.
    # process_noise_* = sqrt of white-jerk spectral density. Higher = trusts measurements more, fewer
    # false impacts at swing apexes but less sensitive to soft punches. Tuned on the spring sim in tests/.
    process_noise_pos: float = 10_000.0
    process_noise_r: float = 2_000.0
    meas_noise_px: float = 3.0
    meas_noise_r: float = 2.0
    max_coast_s: float = 0.25           # drop track after this long without a detection
    gate_px: float = 250.0              # reject detections farther than this from prediction


@dataclass
class ImpactConfig:
    # A punch is a maneuver: the Kalman innovation spikes and the velocity direction flips.
    nis_threshold: float = 12.0         # normalized innovation squared (chi2, 3 dof; p~0.007) trigger
    min_angle_deg: float = 60.0         # pre vs post velocity direction change
    min_speed_px_s: float = 250.0       # post-impact speed floor
    speed_jump_ratio: float = 2.5       # alternative trigger: |v_post| / |v_pre| (ball at rest then struck)
    refractory_s: float = 0.12


@dataclass
class AudioConfig:
    device: int | str | None = None
    samplerate: int = 48_000
    blocksize: int = 256
    hop: int = 128                      # ~2.7 ms @ 48 kHz
    threshold_db: float = 15.0          # onset must exceed noise floor by this much
    abs_floor_db: float = -55.0         # ignore anything quieter than this (dBFS)
    floor_tau_s: float = 1.5            # noise-floor EMA time constant
    refractory_s: float = 0.08


@dataclass
class FusionConfig:
    window_ms: float = 30.0             # ± match window after latency compensation
    video_latency_ms: float = 0.0       # camera pipeline delay; added to audio side (see README)
    learn_window_ms: float = 250.0      # wide window used by --learn-latency
    require: str = "both"               # both | vision | audio
    cooldown_ms: float = 150.0          # debounce after a counted hit (ball rebound / double-thwack)


@dataclass
class AppConfig:
    hsv: HSVConfig = field(default_factory=HSVConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    impact: ImpactConfig = field(default_factory=ImpactConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> AppConfig:
        cfg = cls()
        if not path.exists():
            return cfg
        raw: dict[str, Any] = json.loads(path.read_text())
        for section in fields(cls):
            sub = getattr(cfg, section.name)
            for k, v in raw.get(section.name, {}).items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
        return cfg
