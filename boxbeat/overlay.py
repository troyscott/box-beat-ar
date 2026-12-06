"""HUD drawing on the BGR frame (OpenCV only; Phase 2 replaces this with a proper renderer)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .fusion import Hit, HitKind

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, YELLOW = (80, 230, 80), (60, 60, 240), (40, 220, 240)
CYAN, WHITE, GREY = (230, 200, 40), (255, 255, 255), (150, 150, 150)


@dataclass
class Flash:
    x: float
    y: float
    t: float
    color: tuple[int, int, int]
    label: str


@dataclass
class HudState:
    confirmed: int = 0
    vision_only: int = 0
    audio_only: int = 0
    ppm: float = 0.0
    fps: float = 0.0
    nis: float = 0.0
    nis_thr: float = 25.0
    level_db: float = -120.0
    floor_db: float = -70.0
    thr_db: float = 15.0
    residual: tuple[float, float] | None = None
    latency_ms: float = 0.0
    require: str = "both"
    timing_label: str = ""
    beat_phase: float | None = None      # 0..1 within current beat, None if no metronome
    flashes: list[Flash] = field(default_factory=list)


def _text(img, s, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_track(img: np.ndarray, pos: np.ndarray | None, vel: np.ndarray | None, det_ok: bool) -> None:
    if pos is None:
        return
    x, y, r = (int(v) for v in pos)
    cv2.circle(img, (x, y), max(2, r), GREEN if det_ok else GREY, 2, cv2.LINE_AA)
    cv2.circle(img, (x, y), 3, GREEN, -1)
    if vel is not None:
        tip = (int(x + vel[0] * 0.08), int(y + vel[1] * 0.08))   # 80 ms look-ahead
        cv2.arrowedLine(img, (x, y), tip, CYAN, 2, cv2.LINE_AA, tipLength=0.25)


def draw_trail(img: np.ndarray, pts) -> None:
    """Fading polyline of recent ball centres (oldest first)."""
    pts = list(pts)
    n = len(pts)
    for i in range(1, n):
        k = i / n
        cv2.line(img, (int(pts[i - 1][0]), int(pts[i - 1][1])), (int(pts[i][0]), int(pts[i][1])),
                 (int(CYAN[0] * k), int(CYAN[1] * k), int(CYAN[2] * k)), max(1, int(6 * k)), cv2.LINE_AA)


def on_hit(hud: HudState, hit: Hit, now: float) -> None:
    if hit.x is None:
        return
    color = {HitKind.CONFIRMED: GREEN, HitKind.VISION_ONLY: YELLOW, HitKind.AUDIO_ONLY: RED}[hit.kind]
    label = "HIT" if hit.kind is HitKind.CONFIRMED else ("V?" if hit.kind is HitKind.VISION_ONLY else "A?")
    hud.flashes.append(Flash(hit.x, hit.y, now, color, label))


def draw_hud(img: np.ndarray, hud: HudState, now: float, mask: np.ndarray | None = None) -> None:
    h, w = img.shape[:2]

    # Hit flashes: expanding ring, 350 ms.
    keep = []
    for f in hud.flashes:
        age = now - f.t
        if age > 0.35:
            continue
        keep.append(f)
        k = age / 0.35
        cv2.circle(img, (int(f.x), int(f.y)), int(30 + 90 * k), f.color, max(1, int(8 * (1 - k))), cv2.LINE_AA)
        _text(img, f.label, (int(f.x) + 20, int(f.y) - 20), 0.9, f.color, 2)
    hud.flashes = keep

    # Counter panel.
    _text(img, f"PUNCHES {hud.confirmed}", (20, 50), 1.4, GREEN, 3)
    _text(img, f"PPM {hud.ppm:5.1f}   counting: {hud.require}", (20, 85), 0.6)
    _text(img, f"vision-only {hud.vision_only}   audio-only {hud.audio_only}", (20, 110), 0.6, YELLOW)
    res = f"{hud.residual[0]:+.1f} +/- {hud.residual[1]:.1f} ms" if hud.residual else "--"
    _text(img, f"AV residual {res}   cam latency comp {hud.latency_ms:.0f} ms", (20, 135), 0.6, GREY)
    _text(img, f"{hud.fps:4.0f} fps", (w - 110, 30), 0.6, GREY)
    if hud.timing_label:
        col = GREEN if hud.timing_label.startswith("PERFECT") else YELLOW
        _text(img, hud.timing_label, (w // 2 - 120, 60), 1.2, col, 3)

    # Meters (bottom-left): vision NIS and audio level vs threshold.
    def meter(y0, label, val, lo, hi, thr, color):
        x0, bw, bh = 20, 260, 14
        frac = float(np.clip((val - lo) / (hi - lo), 0, 1))
        tfrac = float(np.clip((thr - lo) / (hi - lo), 0, 1))
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (40, 40, 40), -1)
        cv2.rectangle(img, (x0, y0), (x0 + int(bw * frac), y0 + bh), color, -1)
        cv2.line(img, (x0 + int(bw * tfrac), y0 - 3), (x0 + int(bw * tfrac), y0 + bh + 3), WHITE, 2)
        _text(img, label, (x0 + bw + 10, y0 + 12), 0.5)

    meter(h - 60, f"NIS {hud.nis:5.1f}", np.log1p(hud.nis), 0, np.log1p(200), np.log1p(hud.nis_thr), CYAN)
    meter(h - 35, f"mic {hud.level_db:5.1f} dB", hud.level_db, -90, 0, hud.floor_db + hud.thr_db, RED)

    # Beat indicator.
    if hud.beat_phase is not None:
        cx, cy = w - 60, h - 60
        pulse = max(0.0, 1.0 - hud.beat_phase * 4)
        cv2.circle(img, (cx, cy), 28, GREY, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(8 + 20 * pulse), WHITE, -1, cv2.LINE_AA)

    if mask is not None:
        pw, ph = w // 4, h // 4
        small = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
        img[h - ph - 80: h - 80, w - pw - 10: w - 10] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(img, (w - pw - 10, h - ph - 80), (w - 10, h - 80), GREY, 1)
