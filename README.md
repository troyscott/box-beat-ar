# Box Beat AR

Mixed-reality reflex-ball boxing trainer. Punch a real red reflex ball; the camera and microphone agree on
*when* you hit it, and an AR overlay turns that into score, rhythm, and stats. Everything runs locally:
no cloud, no network latency.

This repo is **Phase 1**: the sensor core. A webcam (or iPhone via Continuity Camera) tracks the ball, the mic
catches the thwack, and a fusion layer only counts a punch when both agree within ±30 ms.

## Concept on a page

```mermaid
flowchart LR
  subgraph Input
    CAM[Camera 60 fps<br/>threaded, newest-frame]
    MIC[Mic 48 kHz<br/>256-sample blocks]
  end
  subgraph Vision
    HSV[HSV dual-band red mask<br/>+ morphology] --> DET[Contour pick<br/>area x circularity, gated]
    DET --> KF[Constant-accel Kalman<br/>x, y, r]
    KF --> IMP[Impact detector<br/>NIS spike + direction flip]
  end
  subgraph Audio
    PE[Pre-emphasis<br/>HPF] --> ON[2.7 ms hop energy<br/>vs adaptive floor] --> TS[Sample-accurate<br/>onset time]
  end
  subgraph Fusion
    F[Pair within ±30 ms<br/>after camera-latency comp] --> CD[150 ms cooldown]
  end
  CAM --> HSV
  MIC --> PE
  IMP --> F
  TS --> F
  CD --> HUD[HUD: count, PPM, trail,<br/>flashes, meters]
  CD --> LOG[Console + CSV session log]
```

| Event | Meaning | Counts by default |
|---|---|---|
| `confirmed` | vision impact and audio onset agree | yes |
| `vision_only` | ball maneuvered, no thwack (e.g. you brushed it, tracker glitch) | no |
| `audio_only` | thwack with no ball impulse (foot stomp, clap, door) | no |

The unpaired counts are your false-positive diagnostics. Phase 1 goal: drive them to ~0 for your room.

## Setup (macOS)

```bash
git clone https://github.com/troyscott/box-beat-ar.git && cd box-beat-ar
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # sounddevice wheels bundle PortAudio on macOS
python -m boxbeat devices      # find camera + mic indices
```

Grant **Camera** and **Microphone** to your terminal/IDE in System Settings > Privacy & Security, then
restart it. Continuity Camera usually shows up as camera index 1 (or 2).

## Workflow

**1. Calibrate color** (once per room/lighting)

```bash
python -m boxbeat calibrate --camera 0
```

Click the ball to auto-sample its HSV range, then refine with sliders until the mask is a clean disc and
everything else is black. Watch for skin and red clothing. Raise `S lo` first, then `min circ %`. Press `s` to save
`calibration.json`.

**2. Learn camera latency** (once per camera)

Cameras deliver frames 50–150 ms after the photons hit the sensor (Continuity Camera is usually at the high
end; these figures are typical, measure yours). Audio is stamped at ADC time, so the vision side has to be
shifted back before a ±30 ms window means anything.

```bash
python -m boxbeat run --camera 0 --learn-latency
```

Punch steadily ~20 times. The HUD shows the median AV offset. Press `l` to save it to `calibration.json`.

**3. Train**

```bash
python -m boxbeat run --camera 0              # count fused hits
python -m boxbeat run --camera 0 --bpm 120    # visual metronome, EARLY / PERFECT / LATE
python -m boxbeat run --camera 0 --record clip.mp4   # also save raw video for offline tuning
python -m boxbeat run --camera clip.mp4 --no-audio   # replay a clip, vision only
```

Keys: `q` quit, `m` mask preview, `r` reset counters. Each session writes `sessions/YYYYmmdd-HHMMSS.csv`
(one row per event, including unpaired ones) and prints counted hits with strike interval to the console.

Don't play an audible metronome or music through speakers while tuning: the mic will hear it. Use headphones.

## Tuning

All parameters live in `calibration.json` (written on first save; see `boxbeat/config.py` for defaults).

| Symptom | Knob |
|---|---|
| Lots of `vision_only` at swing apexes | raise `tracker.process_noise_pos` or `impact.nis_threshold` |
| Soft punches missed by vision | lower `impact.nis_threshold` / `impact.min_speed_px_s` |
| Lots of `audio_only` | raise `audio.threshold_db`; use a mic closer to the ball |
| Hits missed by audio | lower `audio.threshold_db` / `audio.abs_floor_db` |
| Confirmed rate low but both sides fire | re-run `--learn-latency`; check `AV residual` spread on HUD |
| Double counts on rebound | raise `fusion.cooldown_ms` |

## Design notes

- **Constant-acceleration Kalman, not constant-velocity.** A reflex ball on a spring stalk reverses direction
  hard at the end of every swing. A CV model reads that as a maneuver and fires false impacts; a CA model
  predicts it, so innovation (NIS) only spikes on a near-instant velocity change, which is a punch. On the
  spring simulator in `tests/`, the CV model fired on most swing apexes; the CA model holds ≥90% recall and
  precision at 30 and 60 fps (asserted in tests), before audio fusion removes the rest.
- **Impact = NIS spike AND (direction flip > 60° OR speed jump > 2.5x).** Radius is in the state so a punch
  straight away from a front-facing camera still registers. Impact time is the midpoint between frames, so
  vision timing error is about half a frame (~8 ms at 60 fps, ~16 ms at 30 fps). Prefer 60 fps.
- **Audio uses 128-sample hops, not a 1024-sample buffer.** 1024 samples is 21 ms at 48 kHz, which eats most of
  a ±30 ms window. Short hops on a pre-emphasised signal give sub-3 ms onset timestamps; RMS per hop is
  compared against an adaptive noise floor that ignores transients and adapts to sustained noise.
- **Clocks.** Video frames are stamped with `perf_counter()` on arrival; audio onsets use PortAudio's
  `inputBufferAdcTime` mapped into the same clock. The constant camera delay is learned, not guessed.
- **Fusion holds events** until no partner can still arrive (audio waits `latency + window`), so HUD
  counts lag a punch by ~latency + 55 ms. Fine for counting; Phase 2 visual effects should fire on the vision
  event immediately and reconcile.

## Tests

```bash
pytest -q
```

Covers HSV segmentation and click sampling, Kalman convergence, impact recall/precision on a damped-spring
simulation at 30 and 60 fps, audio onset accuracy (< 3 ms) and steady-noise rejection, fusion pairing, latency
learning and expiry, beat classification, and a headless end-to-end run over a rendered clip. CI runs on
Python 3.11–3.13. Live camera/mic paths need real hardware.

## Roadmap

- **Phase 1 (this):** sensor core, calibration, fused punch counter, session CSV.
- **Phase 2:** AR visuals and rhythm engine: target zones, hit sparks, beat track, streak multipliers.
- **Phase 3:** session telemetry in Postgres (PPM, accuracy, streaks, reaction latency trends); port to
  Unity + Meta Quest 3 Passthrough.

## License

MIT
