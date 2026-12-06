"""Headless smoke test: render a clip, run the real `run` command loop with GUI calls stubbed."""
import csv

import cv2
import numpy as np
from sim import simulate

from boxbeat import app


def test_run_command_on_rendered_clip(tmp_path, monkeypatch):
    t, z, impacts = simulate([1.0, 1.8, 2.6], fps=30, duration=3.5, seed=5)
    clip = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (800, 480))
    for x, y, r in z:
        img = np.full((480, 800, 3), (90, 110, 100), np.uint8)
        cv2.circle(img, (int(x), int(y)), int(r), (30, 30, 220), -1)
        w.write(img)
    w.release()

    shown = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda _n, img: shown.append(img.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda *_: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    rc = app.main(["run", "--camera", str(clip), "--fast", "--no-audio", "--quiet",
                   "--config", str(tmp_path / "cal.json"), "--log-dir", str(tmp_path / "sessions")])
    assert rc == 0 and len(shown) > 90
    rows = list(csv.DictReader(next((tmp_path / "sessions").glob("*.csv")).open()))
    counted = [r for r in rows if r["counted"] == "1"]
    assert len(counted) == len(impacts)
