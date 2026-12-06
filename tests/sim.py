"""Synthetic reflex-ball kinematics for tests: damped 2D spring with instantaneous velocity impulses."""
from __future__ import annotations

import numpy as np


def simulate(punch_times, fps=60.0, duration=6.0, k=110.0, c=1.2, impulse=(-1600.0, -300.0),
             noise_px=1.0, seed=0, center=(640.0, 360.0), r=40.0):
    """Returns (t[], z[N,3], impacts[]): frame timestamps, noisy (x, y, r) measurements, true impact times.

    k: spring stiffness (1/s^2), c: damping (1/s). ~1.7 Hz natural frequency, like a stalk reflex ball.
    A punch scheduled at time T lands at the first instant >= T where the ball is coming back toward the
    puncher (velocity opposes `impulse`), which is how people actually hit a reflex ball. The actual impact
    times are returned.
    """
    rng = np.random.default_rng(seed)
    sub = 20
    dt = 1.0 / (fps * sub)
    pos = np.zeros(2)
    vel = np.array([0.0, 0.0])
    punches = sorted(punch_times)
    pi = 0
    ts, zs, actual = [], [], []
    n = int(duration * fps * sub)
    for i in range(n):
        t = i * dt
        if pi < len(punches) and t >= punches[pi] and (vel @ np.asarray(impulse) <= 0):
            # Ball is struck: whatever it was doing, it now flies away from the puncher.
            vel = np.array(impulse, dtype=float) * (1.0 + 0.1 * rng.standard_normal())
            actual.append(t)
            pi += 1
        acc = -k * pos - c * vel
        vel = vel + acc * dt
        pos = pos + vel * dt
        if i % sub == 0:
            ts.append(t)
            # Front-facing camera sees a slight radius change with x-displacement (toward/away).
            zs.append([center[0] + pos[0] + rng.normal(0, noise_px),
                       center[1] + pos[1] + rng.normal(0, noise_px),
                       r * (1.0 + pos[0] / 2000.0) + rng.normal(0, noise_px * 0.5)])
    return np.array(ts), np.array(zs), np.array(actual)
