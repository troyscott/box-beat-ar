from boxbeat.audio import OnsetEvent
from boxbeat.config import FusionConfig
from boxbeat.fusion import BeatClock, HitFuser, HitKind, Timing
from boxbeat.vision import ImpactEvent


def V(t, x=100.0):
    return ImpactEvent(t, x, 50.0, 30.0, 50.0, 150.0, 400.0, 1500.0)


def A(t):
    return OnsetEvent(t, -20.0, -60.0)


def test_pairs_within_window_after_latency_compensation():
    f = HitFuser(FusionConfig(window_ms=30, video_latency_ms=80))
    f.add_audio(A(1.000))
    f.add_vision(V(1.095))          # 80 ms camera latency + 15 ms residual
    hits = f.poll(1.2)
    assert [h.kind for h in hits] == [HitKind.CONFIRMED]
    assert abs(hits[0].offset_ms - 15) < 1e-6


def test_unpaired_events_expire_as_diagnostics():
    f = HitFuser(FusionConfig(window_ms=30, video_latency_ms=0))
    f.add_audio(A(1.0))             # e.g. foot stomp
    f.add_vision(V(2.0))            # e.g. apex false positive
    assert f.poll(1.01) == []       # still waiting for partners
    kinds = sorted(h.kind.value for h in f.poll(3.0))
    assert kinds == ["audio_only", "vision_only"]


def test_audio_waits_for_late_vision():
    f = HitFuser(FusionConfig(window_ms=30, video_latency_ms=100))
    f.add_audio(A(1.0))
    assert f.poll(1.12) == []       # vision partner could still be in flight
    f.add_vision(V(1.10))
    assert f.poll(1.13)[0].kind is HitKind.CONFIRMED


def test_learn_mode_estimates_latency():
    f = HitFuser(FusionConfig(), learn=True)
    for i in range(10):
        f.add_audio(A(i * 1.0))
        f.add_vision(V(i * 1.0 + 0.072 + (i % 3 - 1) * 0.005))
        f.poll(i * 1.0 + 0.5)
    assert abs(f.suggested_latency_ms() - 72) < 6


def test_counts_respects_require_mode():
    f = HitFuser(FusionConfig(window_ms=30))
    f.add_vision(V(1.0))
    (h,) = f.poll(2.0)
    assert h.counts("vision") and not h.counts("both") and not h.counts("audio")


def test_beat_clock_classification():
    b = BeatClock(bpm=120, t0=0.0, perfect_ms=45)
    assert b.classify(1.02)[0] is Timing.PERFECT
    assert b.classify(0.92)[0] is Timing.EARLY
    assert b.classify(1.10)[0] is Timing.LATE
