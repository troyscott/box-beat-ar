"""Red ball segmentation, Kalman tracking, and impact (velocity-reversal) detection."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import HSVConfig, ImpactConfig, TrackerConfig

# --------------------------------------------------------------------------- segmentation

def red_mask(frame_bgr: np.ndarray, c: HSVConfig) -> np.ndarray:
    img = frame_bgr
    if c.blur and c.blur >= 3:
        k = c.blur | 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo1 = np.array([c.h_lo1, c.s_lo, c.v_lo], np.uint8)
    hi1 = np.array([c.h_hi1, c.s_hi, c.v_hi], np.uint8)
    lo2 = np.array([c.h_lo2, c.s_lo, c.v_lo], np.uint8)
    hi2 = np.array([c.h_hi2, c.s_hi, c.v_hi], np.uint8)
    m1 = cv2.inRange(hsv, lo1, hi1)
    m2 = cv2.inRange(hsv, lo2, hi2)
    mask = cv2.bitwise_or(m1, m2)
    if c.morph and c.morph >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.morph, c.morph))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def sample_hsv_range(frame_bgr: np.ndarray, x: int, y: int, c: HSVConfig, radius: int = 12) -> HSVConfig:
    """Derive HSV bounds from a patch around (x, y). Used by click-to-calibrate."""
    h, w = frame_bgr.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius)
    y0, y1 = max(0, y - radius), min(h, y + radius)
    patch = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue = patch[:, 0]
    # Unwrap red around 0/180 so percentiles are meaningful.
    hue_u = np.where(hue > 90, hue - 180, hue)
    h_lo, h_hi = (int(v) for v in np.percentile(hue_u, [2, 98]))
    h_lo, h_hi = max(-89, h_lo - 4), min(179, h_hi + 4)
    s_lo = max(0, int(np.percentile(patch[:, 1], 2)) - 30)
    v_lo = max(0, int(np.percentile(patch[:, 2], 2)) - 40)
    out = HSVConfig(**{**c.__dict__})
    if h_lo < 0:
        out.h_lo1, out.h_hi1 = 0, max(0, h_hi)
        out.h_lo2, out.h_hi2 = 180 + h_lo, 179
    else:
        out.h_lo1, out.h_hi1 = h_lo, h_hi
        out.h_lo2, out.h_hi2 = 179, 179  # second band effectively disabled
    out.s_lo, out.v_lo = s_lo, v_lo
    return out


@dataclass
class Detection:
    x: float
    y: float
    r: float
    circularity: float
    area: float


def detect_ball(mask: np.ndarray, c: HSVConfig, prior_xy: tuple[float, float] | None = None,
                gate_px: float = 1e9) -> Detection | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Detection | None = None
    best_score = -1.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * c.min_radius_px ** 2 * 0.5:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        if r < c.min_radius_px:
            continue
        # Area ratio vs enclosing circle: robust to motion blur elongation, unlike perimeter-based circularity.
        circ = area / (math.pi * r * r + 1e-6)
        if circ < c.min_circularity:
            continue
        score = area * circ
        if prior_xy is not None:
            d = math.hypot(x - prior_xy[0], y - prior_xy[1])
            if d > gate_px:
                continue
            score /= 1.0 + d / 50.0
        if score > best_score:
            best_score, best = score, Detection(x, y, r, circ, area)
    return best


# --------------------------------------------------------------------------- tracking

class KalmanTracker:
    """Constant-acceleration KF on z = [x, y, r]; state s = [p(3), v(3), a(3)].

    CA (not CV) on purpose: a spring-loaded reflex ball decelerates hard at the end of every swing.
    A CA model predicts that smooth apex reversal, so the innovation only spikes on a true impulse
    (near-instant velocity change = jerk), which is exactly a punch.
    Hand-rolled (vs cv2.KalmanFilter) for variable dt and direct access to the innovation / NIS.
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.s = np.zeros(9)
        self.P = np.eye(9)
        self.t: float | None = None
        self.t_last_meas: float | None = None
        self.H = np.hstack([np.eye(3), np.zeros((3, 6))])
        self.R = np.diag([cfg.meas_noise_px ** 2, cfg.meas_noise_px ** 2, cfg.meas_noise_r ** 2])
        self._q = np.array([cfg.process_noise_pos, cfg.process_noise_pos, cfg.process_noise_r]) ** 2
        # Diagnostics from the most recent update.
        self.last_nis = 0.0
        self.last_prior_v = np.zeros(3)
        self.last_innovation = np.zeros(3)

    @property
    def active(self) -> bool:
        return self.t is not None

    @property
    def pos(self) -> np.ndarray:
        return self.s[:3]

    @property
    def vel(self) -> np.ndarray:
        return self.s[3:6]

    @property
    def acc(self) -> np.ndarray:
        return self.s[6:]

    def reset(self) -> None:
        self.t = None
        self.t_last_meas = None

    def _F_Q(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        eye = np.eye(3)
        F = np.eye(9)
        F[:3, 3:6] = eye * dt
        F[:3, 6:] = eye * dt * dt / 2
        F[3:6, 6:] = eye * dt
        # Discrete white-jerk model (Bar-Shalom), per axis.
        blk = np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                        [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                        [dt ** 3 / 6, dt ** 2 / 2, dt]])
        Q = np.zeros((9, 9))
        for ax in range(3):
            idx = [ax, ax + 3, ax + 6]
            Q[np.ix_(idx, idx)] = blk * self._q[ax]
        return F, Q

    def predict(self, t: float) -> np.ndarray:
        if self.t is None:
            return self.s[:3]
        dt = max(1e-4, t - self.t)
        F, Q = self._F_Q(dt)
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q
        self.t = t
        if self.t_last_meas is not None and t - self.t_last_meas > self.cfg.max_coast_s:
            self.reset()
        return self.s[:3]

    def update(self, t: float, z: np.ndarray) -> float:
        """Fuse a measurement. Returns NIS (chi-square, 3 dof). Call predict(t) first."""
        if self.t is None:
            self.s = np.concatenate([z, np.zeros(6)])
            self.P = np.diag([25.0, 25.0, 9.0] + [1e6] * 3 + [1e8] * 3)
            self.t = self.t_last_meas = t
            self.last_nis = 0.0
            self.last_prior_v = np.zeros(3)
            return 0.0
        self.last_prior_v = self.s[3:6].copy()
        y = z - self.H @ self.s
        S = self.H @ self.P @ self.H.T + self.R
        S_inv = np.linalg.inv(S)
        nis = float(y @ S_inv @ y)
        K = self.P @ self.H.T @ S_inv
        self.s = self.s + K @ y
        I_KH = np.eye(9) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T   # Joseph form: stays PSD under big innovations
        self.t_last_meas = t
        self.last_nis, self.last_innovation = nis, y
        return nis

    def reinit_velocity(self, v: np.ndarray, var_v: float = 1e5, var_a: float = 1e7) -> None:
        """Maneuver recovery: snap velocity to the post-impact estimate, zero acceleration, open covariance."""
        self.s[3:6] = v
        self.s[6:] = 0.0
        self.P[3:, :] = 0
        self.P[:, 3:] = 0
        self.P[3:6, 3:6] = np.eye(3) * var_v
        self.P[6:, 6:] = np.eye(3) * var_a


# --------------------------------------------------------------------------- impact detection

@dataclass
class ImpactEvent:
    t: float                 # estimated impact time (perf_counter seconds, uncompensated)
    x: float
    y: float
    r: float
    nis: float
    angle_deg: float
    speed_pre: float
    speed_post: float


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0))))


class ImpactDetector:
    """Wraps KalmanTracker and flags velocity reversals / impulses.

    Trigger = NIS spike (measurement far outside predicted covariance) AND either
      * direction change > min_angle_deg (ball swinging back, gets punched forward), or
      * speed jump > speed_jump_ratio (ball near rest, gets punched).
    r is included so a punch straight away from a front-facing camera (radius shrinks) still registers.
    """

    def __init__(self, tracker_cfg: TrackerConfig, cfg: ImpactConfig):
        self.cfg = cfg
        self.kf = KalmanTracker(tracker_cfg)
        self._last_meas: tuple[float, np.ndarray] | None = None
        self._last_event_t = -1e9

    def step(self, t: float, det: Detection | None) -> ImpactEvent | None:
        self.kf.predict(t)
        if det is None:
            if not self.kf.active:
                self._last_meas = None
            return None
        z = np.array([det.x, det.y, det.r])
        was_active = self.kf.active
        prev = self._last_meas
        nis = self.kf.update(t, z)
        self._last_meas = (t, z)
        if not was_active or prev is None:
            return None

        dt = max(1e-4, t - prev[0])
        v_post = (z - prev[1]) / dt
        v_pre = self.kf.last_prior_v
        c = self.cfg
        speed_post = float(np.linalg.norm(v_post[:2]) + abs(v_post[2]) * 2.0)
        speed_pre = float(np.linalg.norm(v_pre[:2]) + abs(v_pre[2]) * 2.0)
        angle = _angle_deg(v_pre, v_post)

        if nis < c.nis_threshold or speed_post < c.min_speed_px_s:
            return None
        reversal = angle >= c.min_angle_deg
        jump = speed_post / max(speed_pre, 1.0) >= c.speed_jump_ratio
        if not (reversal or jump):
            return None
        # The filter has just been dragged by a maneuver; re-lock on the new velocity regardless of refractory.
        self.kf.reinit_velocity(v_post)
        if t - self._last_event_t < c.refractory_s:
            return None
        self._last_event_t = t
        # Impact happened somewhere in (prev_t, t]; midpoint is the unbiased estimate.
        t_hit = t - dt / 2.0
        return ImpactEvent(t_hit, det.x, det.y, det.r, nis, angle, speed_pre, speed_post)
