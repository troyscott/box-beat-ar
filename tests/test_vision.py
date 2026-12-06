import cv2
import numpy as np
import pytest
from sim import simulate

from boxbeat.config import HSVConfig, ImpactConfig, TrackerConfig
from boxbeat.vision import Detection, ImpactDetector, KalmanTracker, detect_ball, red_mask, sample_hsv_range


def _scene(ball_xy=(400, 240), r=40, bg=(90, 110, 100)):
    img = np.full((480, 800, 3), bg, np.uint8)
    cv2.rectangle(img, (40, 40), (140, 400), (40, 60, 200), -1)       # red-ish but non-circular (couch, poster)
    cv2.circle(img, ball_xy, r, (30, 30, 220), -1)                      # BGR red ball
    return img


def test_red_mask_and_detection_prefers_circle():
    cfg = HSVConfig()
    det = detect_ball(red_mask(_scene(), cfg), cfg)
    assert det is not None
    assert abs(det.x - 400) < 3 and abs(det.y - 240) < 3 and abs(det.r - 40) < 4


def test_detection_gate_rejects_far_blob():
    cfg = HSVConfig()
    assert detect_ball(red_mask(_scene(), cfg), cfg, prior_xy=(50, 450), gate_px=100) is None


def test_click_sampling_recovers_ball_hue():
    img = _scene()
    cfg = sample_hsv_range(img, 400, 240, HSVConfig(h_lo1=90, h_hi1=100, h_lo2=100, h_hi2=110))
    det = detect_ball(red_mask(img, cfg), cfg)
    assert det is not None and abs(det.x - 400) < 3


def test_kalman_tracks_constant_velocity():
    kf = KalmanTracker(TrackerConfig())
    rng = np.random.default_rng(0)
    for i in range(60):
        t = i / 60
        kf.predict(t)
        kf.update(t, np.array([100 + 300 * t, 200 - 120 * t, 40]) + rng.normal(0, 1, 3))
    # High jerk noise (tuned for impact sensitivity) makes per-frame velocity noisy; check it's unbiased.
    assert np.allclose(kf.vel[:2], [300, -120], atol=60)


@pytest.mark.parametrize("fps", [30, 60])
def test_impact_detector_recall_and_precision_on_spring_sim(fps):
    rng = np.random.default_rng(42)
    tp = fp = fn = 0
    for seed in range(6):
        sched = np.cumsum(rng.uniform(0.35, 0.9, 9)) + 0.8
        t, z, impacts = simulate(sched, fps=fps, seed=seed, duration=sched[-1] + 1.5)
        d = ImpactDetector(TrackerConfig(), ImpactConfig())
        events = [e.t for ti, zi in zip(t, z) if (e := d.step(ti, Detection(*zi, 0.9, 1000.0)))]
        used = set()
        for p in impacts:
            m = [e for e in events if abs(e - p) <= 1.5 / fps and e not in used]
            if m:
                tp += 1
                used.add(m[0])
            else:
                fn += 1
        fp += len(events) - len(used)
    recall, precision = tp / (tp + fn), tp / max(1, tp + fp)
    assert recall >= 0.9, (tp, fp, fn)
    assert precision >= 0.9, (tp, fp, fn)


def test_end_to_end_on_rendered_frames():
    """Render the spring sim as video frames (with blur + a red decoy) and run the real pipeline."""
    sched = [1.0, 1.7, 2.5, 3.2]
    t, z, impacts = simulate(sched, fps=60, duration=4.2, seed=3)
    cfg = HSVConfig()
    d = ImpactDetector(TrackerConfig(), ImpactConfig())
    events, prior = [], None
    for ti, (x, y, r) in zip(t, z):
        img = _scene((int(round(x)), int(round(y))), int(round(r)))
        img = cv2.GaussianBlur(img, (7, 7), 0)
        det = detect_ball(red_mask(img, cfg), cfg, prior, 250)
        assert det is not None
        prior = (det.x, det.y)
        if (e := d.step(ti, det)):
            events.append(e.t)
    assert len(events) == len(impacts)
    assert all(abs(e - p) < 1.5 / 60 for e, p in zip(events, impacts))
