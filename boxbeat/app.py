"""CLI: devices | calibrate | run  (python -m boxbeat <cmd> --help)."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, VideoFileSource, list_cameras
from .config import AppConfig, HSVConfig
from .fusion import BeatClock, HitFuser, HitKind
from .overlay import HudState, draw_hud, draw_track, draw_trail, on_hit
from .vision import ImpactDetector, detect_ball, red_mask, sample_hsv_range

DEFAULT_CFG = Path("calibration.json")


def _open_source(args):
    src = args.camera
    if src.isdigit():
        return Camera(int(src), args.width, args.height, args.fps).start()
    return VideoFileSource(src, realtime=not args.fast).start()


# --------------------------------------------------------------------------- devices

def cmd_devices(_args) -> int:
    print("Cameras (index, w, h):")
    for i, w, h in list_cameras():
        print(f"  {i}: {w}x{h}")
    try:
        from .audio import list_devices
        print("\nAudio devices:\n" + list_devices())
    except Exception as e:  # noqa: BLE001
        print(f"\nAudio unavailable: {e}")
    return 0


# --------------------------------------------------------------------------- calibrate

_TRACKBARS = [  # (name, attr, max)
    ("H lo 1", "h_lo1", 179), ("H hi 1", "h_hi1", 179),
    ("H lo 2", "h_lo2", 179), ("H hi 2", "h_hi2", 179),
    ("S lo", "s_lo", 255), ("S hi", "s_hi", 255),
    ("V lo", "v_lo", 255), ("V hi", "v_hi", 255),
    ("blur", "blur", 21), ("morph", "morph", 21),
    ("min r px", "min_radius_px", 100), ("min circ %", "min_circularity", 100),
]


def cmd_calibrate(args) -> int:
    cfg = AppConfig.load(args.config)
    cam = _open_source(args)
    win, ctl = "boxbeat calibrate", "boxbeat HSV"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.namedWindow(ctl, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ctl, 420, 520)

    def push_to_trackbars(h: HSVConfig) -> None:
        for name, attr, _ in _TRACKBARS:
            v = getattr(h, attr)
            cv2.setTrackbarPos(name, ctl, int(v * 100) if attr == "min_circularity" else int(v))

    for name, _attr, mx in _TRACKBARS:
        cv2.createTrackbar(name, ctl, 0, mx, lambda _v: None)
    push_to_trackbars(cfg.hsv)

    state = {"frame": None, "click": None}
    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)

    print("Click the ball to auto-sample HSV, refine with sliders. [s] save  [r] reset defaults  [q] quit")
    seq = 0
    try:
        while True:
            got = cam.read(seq)
            if got is None:
                if isinstance(cam, VideoFileSource):
                    cam.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            seq, _t, frame = got
            frame = cv2.flip(frame, 1) if args.mirror else frame
            for name, attr, _ in _TRACKBARS:
                v = cv2.getTrackbarPos(name, ctl)
                setattr(cfg.hsv, attr, v / 100.0 if attr == "min_circularity" else v)
            if state["click"] is not None:
                # Window may be scaled; map display coords by the frame size (WINDOW_NORMAL keeps aspect).
                x, y = state["click"]
                cfg.hsv = sample_hsv_range(frame, min(x, frame.shape[1] - 1), min(y, frame.shape[0] - 1), cfg.hsv)
                push_to_trackbars(cfg.hsv)
                state["click"] = None
            mask = red_mask(frame, cfg.hsv)
            det = detect_ball(mask, cfg.hsv)
            vis = frame.copy()
            if det:
                cv2.circle(vis, (int(det.x), int(det.y)), int(det.r), (80, 230, 80), 2)
                cv2.putText(vis, f"r={det.r:.0f} circ={det.circularity:.2f}", (int(det.x) + 10, int(det.y) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 230, 80), 2)
            fill = 100.0 * np.count_nonzero(mask) / mask.size
            cv2.putText(vis, f"mask fill {fill:.2f}%  ({'BALL' if det else 'no ball'})", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(win, np.hstack([vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                cfg.save(args.config)
                print(f"saved {args.config}")
            if k == ord("r"):
                cfg.hsv = HSVConfig()
                push_to_trackbars(cfg.hsv)
    finally:
        cam.close()
        cv2.destroyAllWindows()
    return 0


# --------------------------------------------------------------------------- run

def cmd_run(args) -> int:
    cfg = AppConfig.load(args.config)
    if args.latency_ms is not None:
        cfg.fusion.video_latency_ms = args.latency_ms
    if args.window_ms is not None:
        cfg.fusion.window_ms = args.window_ms
    if args.require:
        cfg.fusion.require = args.require
    if args.audio_device is not None:
        cfg.audio.device = int(args.audio_device) if args.audio_device.isdigit() else args.audio_device

    cam = _open_source(args)
    mic = None
    if not args.no_audio:
        from .audio import MicStream
        mic = MicStream(cfg.audio).start()
        print(f"mic input latency (PortAudio-reported): {mic.input_latency_s * 1000:.1f} ms")
    elif cfg.fusion.require == "both":
        cfg.fusion.require = "vision"

    detector = ImpactDetector(cfg.tracker, cfg.impact)
    fuser = HitFuser(cfg.fusion, learn=args.learn_latency)
    hud = HudState(nis_thr=cfg.impact.nis_threshold, thr_db=cfg.audio.threshold_db,
                   latency_ms=fuser.latency_s * 1000, require=cfg.fusion.require)
    beat = BeatClock(args.bpm, time.perf_counter()) if args.bpm else None
    counted_times: deque[float] = deque()
    trail: deque[tuple[float, float]] = deque(maxlen=args.trail)
    cooldown_s = cfg.fusion.cooldown_ms / 1000.0
    last_counted_t: float | None = None

    log_path = Path(args.log_dir) / f"{datetime.now():%Y%m%d-%H%M%S}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", newline="")
    log = csv.writer(log_f)
    log.writerow(["t_s", "kind", "counted", "x", "y", "av_offset_ms", "nis", "angle_deg", "speed_post_px_s",
                  "audio_db", "interval_ms", "debounced", "timing", "timing_err_ms"])
    t_start = time.perf_counter()

    writer = None
    if args.record:
        w, h = cam.size
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

    def handle(hit, now: float) -> None:
        nonlocal last_counted_t
        counted = hit.counts(cfg.fusion.require)
        debounced = counted and last_counted_t is not None and hit.t - last_counted_t < cooldown_s
        counted = counted and not debounced
        interval_ms = (hit.t - last_counted_t) * 1000.0 if counted and last_counted_t is not None else None
        timing, terr = ("", None)
        if debounced:
            pass
        elif hit.kind is HitKind.CONFIRMED:
            hud.confirmed += 1
        elif hit.kind is HitKind.VISION_ONLY:
            hud.vision_only += 1
        else:
            hud.audio_only += 1
        if counted:
            last_counted_t = hit.t
            counted_times.append(hit.t)
            if beat:
                tm, terr = beat.classify(hit.t)
                timing = tm.value
                hud.timing_label = f"{timing} {terr:+.0f}ms"
            on_hit(hud, hit, now)
            if not args.quiet:
                iv = f"{interval_ms:6.0f} ms" if interval_ms is not None else "     --  "
                off = f"{hit.offset_ms:+5.1f} ms" if hit.offset_ms is not None else "   n/a  "
                print(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  #{len(counted_times):<4d} {hit.kind.value:<11s}"
                      f" interval {iv}  av {off}  {timing}", flush=True)
        elif hit.kind is not HitKind.AUDIO_ONLY and not debounced:
            on_hit(hud, hit, now)
        v, a = hit.vision, hit.audio
        log.writerow([f"{hit.t - t_start:.4f}", hit.kind.value, int(counted),
                      f"{hit.x:.1f}" if hit.x is not None else "", f"{hit.y:.1f}" if hit.y is not None else "",
                      f"{hit.offset_ms:.1f}" if hit.offset_ms is not None else "",
                      f"{v.nis:.1f}" if v else "", f"{v.angle_deg:.0f}" if v else "",
                      f"{v.speed_post:.0f}" if v else "", f"{a.level_db:.1f}" if a else "",
                      f"{interval_ms:.0f}" if interval_ms is not None else "", int(debounced), timing,
                      f"{terr:.1f}" if terr is not None else ""])

    win = "boxbeat"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    show_mask = False
    seq = 0
    now = time.perf_counter()
    mode = "LEARN LATENCY: punch steadily ~20x" if args.learn_latency else ""
    print("[q] quit  [m] mask  [r] reset counters" + ("  [l] apply learned latency" if args.learn_latency else ""))
    try:
        while True:
            got = cam.read(seq)
            if got is None:
                if isinstance(cam, VideoFileSource):
                    break
                continue
            seq, t_frame, frame = got
            if writer is not None:
                writer.write(frame)
            if args.mirror:
                frame = cv2.flip(frame, 1)

            mask = red_mask(frame, cfg.hsv)
            prior = tuple(detector.kf.pos[:2]) if detector.kf.active else None
            det = detect_ball(mask, cfg.hsv, prior, cfg.tracker.gate_px)
            impact = detector.step(t_frame, det)
            if impact:
                fuser.add_vision(impact)
            if mic:
                for ev in mic.drain():
                    fuser.add_audio(ev)

            now = time.perf_counter() if not isinstance(cam, VideoFileSource) else t_frame
            for hit in fuser.poll(now):
                handle(hit, now)

            while counted_times and now - counted_times[0] > 60.0:
                counted_times.popleft()
            elapsed = min(60.0, now - t_start)
            hud.ppm = len(counted_times) * 60.0 / max(elapsed, 5.0)
            hud.fps = cam.measured_fps
            hud.nis = detector.kf.last_nis if det else 0.0
            if mic:
                hud.level_db, hud.floor_db = mic.detector.level_db, mic.detector.floor_db
            hud.residual = fuser.residual_stats()
            if beat:
                hud.beat_phase = ((now - beat.t0) % beat.period) / beat.period

            if det is not None:
                trail.append((det.x, det.y))
            elif not detector.kf.active:
                trail.clear()
            vis = frame
            draw_trail(vis, trail)
            draw_track(vis, detector.kf.pos if detector.kf.active else None,
                       detector.kf.vel if detector.kf.active else None, det is not None)
            draw_hud(vis, hud, now, mask if show_mask else None)
            if args.learn_latency:
                sug = fuser.suggested_latency_ms()
                msg = f"{mode}   pairs={len(fuser.learned_ms)}   median={sug:.0f} ms" if sug is not None else \
                      f"{mode}   pairs={len(fuser.learned_ms)}"
                cv2.putText(vis, msg, (20, vis.shape[0] - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 240), 2)
            cv2.imshow(win, vis)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("m"):
                show_mask = not show_mask
            if k == ord("r"):
                hud.confirmed = hud.vision_only = hud.audio_only = 0
                counted_times.clear()
                t_start = now
                last_counted_t = None
            if k == ord("l") and args.learn_latency:
                sug = fuser.suggested_latency_ms()
                if sug is not None:
                    cfg.fusion.video_latency_ms = round(sug, 1)
                    cfg.save(args.config)
                    print(f"saved video_latency_ms={cfg.fusion.video_latency_ms} to {args.config}")
        # Flush events still waiting for a partner.
        for hit in fuser.poll(time.perf_counter() + 10.0 if not isinstance(cam, VideoFileSource) else now + 10.0):
            handle(hit, now)
    finally:
        cam.close()
        if mic:
            mic.close()
        if writer is not None:
            writer.release()
        log_f.close()
        cv2.destroyAllWindows()

    total = hud.confirmed + hud.vision_only + hud.audio_only
    print(f"confirmed={hud.confirmed} vision_only={hud.vision_only} audio_only={hud.audio_only} "
          f"(agreement {100 * hud.confirmed / total:.0f}%)" if total else "no events")
    if args.learn_latency and fuser.suggested_latency_ms() is not None:
        print(f"suggested video_latency_ms = {fuser.suggested_latency_ms():.1f}  (press [l] in-app to save)")
    print(f"log: {log_path}")
    return 0


# --------------------------------------------------------------------------- entry

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="boxbeat", description="Box Beat AR – Phase 1 punch detector")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--camera", default="0", help="camera index or path to a video file")
        sp.add_argument("--width", type=int, default=1280)
        sp.add_argument("--height", type=int, default=720)
        sp.add_argument("--fps", type=int, default=60)
        sp.add_argument("--mirror", action="store_true", help="flip horizontally (selfie view)")
        sp.add_argument("--fast", action="store_true", help="video file: don't pace to real time")
        sp.add_argument("--config", type=Path, default=DEFAULT_CFG)

    sub.add_parser("devices", help="list cameras and audio devices").set_defaults(fn=cmd_devices)

    sp = sub.add_parser("calibrate", help="HSV sliders + click-to-sample, saves calibration.json")
    common(sp)
    sp.set_defaults(fn=cmd_calibrate)

    sp = sub.add_parser("run", help="live tracker + audio fusion + punch counter")
    common(sp)
    sp.add_argument("--audio-device", help="sounddevice index or name substring")
    sp.add_argument("--no-audio", action="store_true", help="vision only (implies --require vision)")
    sp.add_argument("--require", choices=["both", "vision", "audio"], help="which events count as a punch")
    sp.add_argument("--latency-ms", type=float, help="override camera latency compensation")
    sp.add_argument("--window-ms", type=float, help="override ± fusion window")
    sp.add_argument("--learn-latency", action="store_true", help="pair with a wide window and estimate camera latency")
    sp.add_argument("--bpm", type=float, help="visual metronome; classify hits EARLY/PERFECT/LATE")
    sp.add_argument("--record", help="write raw frames to this .mp4 for offline tuning")
    sp.add_argument("--log-dir", default="sessions")
    sp.add_argument("--trail", type=int, default=24, help="trajectory trail length in frames (0 = off)")
    sp.add_argument("--quiet", action="store_true", help="don't print each hit to the console")
    sp.set_defaults(fn=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
