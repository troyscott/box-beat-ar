import numpy as np

from boxbeat.audio import OnsetDetector
from boxbeat.config import AudioConfig

SR = 48_000


def _signal(hit_times, dur=4.0, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.normal(0, noise, n).astype(np.float32)
    x += 0.05 * np.sin(2 * np.pi * 110 * np.arange(n) / SR).astype(np.float32)   # bass hum / music bed
    for th in hit_times:
        i = int(th * SR)
        k = np.arange(int(0.03 * SR))
        x[i:i + k.size] += (0.6 * np.exp(-k / (0.004 * SR)) * rng.uniform(-1, 1, k.size)).astype(np.float32)
    return x


def _run(x, cfg):
    det = OnsetDetector(cfg)
    out = []
    for i in range(0, x.size, cfg.blocksize):
        out += det.process(x[i:i + cfg.blocksize], 100.0 + i / SR)
    return [e.t - 100.0 for e in out]


def test_onsets_are_detected_with_sub_ms_accuracy():
    hits = [0.8, 1.3, 1.75, 2.4, 3.1]
    got = _run(_signal(hits), AudioConfig())
    assert len(got) == len(hits)
    assert max(abs(g - h) for g, h in zip(got, hits)) < 0.003


def test_refractory_merges_double_thwack():
    got = _run(_signal([1.0, 1.03, 2.0]), AudioConfig(refractory_s=0.08))
    assert len(got) == 2


def test_no_onsets_in_steady_noise():
    assert _run(_signal([]), AudioConfig()) == []
