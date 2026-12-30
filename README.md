# Ping

**Camera-less ultrasonic sonar for laptops** — senses 8 mid-air hand gestures, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture (Phases 1–7.6)

- **`web/` (Phases 1, 4, 5, 6, 7, 7.5 & 7.6 UI)** — Full-bleed **100% camera-free** React 19 + TypeScript + Vite stage (`/`) featuring Microsoft Animated Fluent Emojis, Apple Memoji studio radial gradients, spring-physics micro-choreography, and two hidden panels:
  - **Raw Sonar Proof Drawer (`D`):** Environment selector (`Auto`/`Quiet`/`Balanced`/`Loud`), live **Classifier Switcher** (`PingNet Hybrid` ↔ `DSP Rules`), **Live 1-Shot Adapt** (`Capture Shot` + `Reset`), auto-reset **Viva Room Lock (2 shots/gesture)**, visible `Gate:` + `Doppler:` readout above the MTI heatmap, and a subtle footer link to **Training Studio ↗**.
  - **Dev Simulator Bar (`H`):** Includes `Live Sonar` / `Sim Override` toggle for `1`–`8` & `0` keyboard gesture previews.
- **Cross-Modal Teacher-Student Training Studio (`/?studio=1`, Phases 7–7.6)** — Strictly lazy-loaded (`React.lazy()`) and completely excluded from the initial `/` bundle (**`0` MediaPipe imports, `0` `getUserMedia` calls on `/`**). Uses `@mediapipe/tasks-vision` 21-point hand landmarks locally in-browser strictly at training time to verify gesture physics, coach/auto-reject sloppy reps, send the exact vision-detected peak timestamp (`peakOffsetMs`) to slice the backend's `4.0 s` (`100`-frame) full-fidelity sonar ring buffer, manage 1-click per-user Undo, trigger async **M4 MPS retraining** (`ml/.venv/bin/python -m ping_ml.phase6_eval --engine-version phase6_100hz [--env-tier-filter quiet|balanced|loud]`), hot-reload exported ONNX/hybrid artifacts, and display the per-class **Readiness Scorecard** (`ml/reports/studio_readiness.json`, including `envTierCounts`, `userCounts`, and `perTierIdleFpr`). Includes `Camera Off (Manual Pace)` for dark rooms / hard-negative recording and `?studio=1&studio_mock=1` deterministic synthetic landmarks for E2E QA.
  - **Phase 7.5 Hostel Disturbance Guard & Auto-Resume:** Automatically locks calibrated room acoustic tier (`quiet <= -53.2 dB`, `balanced`, `loud >= -38.4 dB`), rejects sudden noise spikes (`+6 / +8 / +10 dB` over baseline, `noise_gated > 15%`, or broadband swamp) with HTTP `200 { saved: false, reason: "disturbance" }` without affecting prior reps, polls `GET /api/studio/room-noise-status` until calm (`>= 1.5 s`) and retries only the affected rep, offers **`Auto-salvage hostel noise → hard_negative`** (`sublabel="hostel_ambient_auto"`, `disturbance_auto=1`, `4 s` cooldown, capped at `repsPerClass`), and persists `room` / `user` / `repsPerClass` / `mode` / `autoSalvage` in `localStorage` for per-user session auto-resume.
  - **Phase 7.6 Live Canvas Gesture Guide, Instant Flagging & Right-Panel Sync:** Silent visual-only coaching (`studioCanvasGuide.ts` + `evaluateLiveProgress` in `gestureCoach.ts`) renders a dynamic sweet-spot box, animated ghost gesture guides for all 8 archetypes, severity-colored 21-point skeleton trails, live progress bars + flipping checklist pills, and ~1.1 s emerald/amber/red flash badges directly over the webcam canvas. `POST /api/studio/save-clip` returns `savedClip` + updated `counts` and `GET /api/studio/dataset-stats` returns `recentClips` so the right panel updates immediately with zero polling lag (`Saved` / `Flagged` / `Noise Paused` counters, active `Recording` row accent, emerald `row-saved-flash` pulse + per-rep dots, and rolling 5-entry Live Rep Log).
- **`backend/` (Phases 2, 2.5, 2.6, 4 & 6 Engine)** — Lean Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) server (**zero PyTorch dependency** — runs pure `numpy` + `scipy` + `onnxruntime` CPU inference):
  - **100 Hz Sub-Frame Multi-Tone Stereo CW-Doppler + FMCW (`48 kHz`, 4 × 10 ms sub-hops / 40 ms block):**
    - Left tones **`{16.8, 17.4 kHz}`** (672 & 696 exact integer cycles/block) + Right tones **`{18.2, 18.8 kHz}`** (728 & 752 exact cycles/block) combined per side via SNR-weighted **Maximal-Ratio Combining (MRC)**, sharp **64 ms Hann Doppler FFT**, and **LLAP-style LEVD static-vector tracking** (`cw_amp = 0.30/tone`).
    - Shared **`19.35–20.35 kHz`** FMCW chirp (`fmcw_amp = 0.20`, peak TX `0.80 <= 0.85`) for static-range `hold` and **NeuroKit2** CW + FMCW contactless breathing fusion.
  - **Noise Immunity & Relative Blast Gate:** Guard-band (`15.0–16.3 kHz`) + broadband speech/knock (`2–12 kHz`) stateful Butterworth SOS monitors, relative broadband blast gating (prevents strong close-range hand sidelobes from self-gating), and adaptive `quiet`/`balanced`/`loud` profiles.
  - **Optional Camera-Less MacBook SPU Fusion (`spu_sensors.py` + `scripts/spu_sidecar.py`):** Zero-`sudo`, zero-failure safe listener on `/tmp/ping_spu.sock` supporting **IMU vibration veto** (`350 ms` typing/knock rejection) and **ALS shadow `hold` assist** (`>= 15 lux` baseline, `>= 18%` drop for `>= 450 ms`). Falls back silently to `acoustic_only` when the sidecar isn't running.
  - **Zero-Skew Shared Tensor & Motion-Burst Alignment (`features.py` + `rocket_dtw.py`):** Peak-centered `align_motion_window` + Doppler-first `(5, 40, 32)` tensor (`L`, `R`, `R-L`, `d/dt mean`, `FMCW`), pure-NumPy **MiniROCKET** (`576`-d: `504` PPV/Max + `72` kinematics), and **Sakoe-Chiba banded DTW** (`band=4`).
  - **Live `PingNetONNXClassifier` (`onnx_classifier.py`):** Motion-burst event segmentation (`idle_watch → capturing_burst → align & hybrid classify → latch → cooldown`), fusing `PingNet ONNX` + `MiniROCKET/Ridge` + `DTW` + `Prototypes` with persistent **Stage-2 Viva Room Lock** (`ml/artifacts/live_room_profile.npz`, gitignored).
- **`ml/` (Phases 3, 5 & 6 Training & Evaluation)** — Isolated Python 3.13 environment (`ml/.venv`, editable-installed `ping_ml` & `ping_backend`) with PyTorch `PingNet` (`60,594` params), **RobuCIR zero-hand 12× physics augmentation** (`augment_robucir.py`, strictly inside train folds), and 5-model zero-leakage 5-Fold CV (`phase6_eval.py`, executed locally on MacBook Air M4 MPS; [ablation_table.md](ml/reports/ablation_table.md)).

## Live MacBook Air M4 Frequency Sweep (Before vs. After)

Measured idle steady-state (`dwell_blocks=8`, `warmup_blocks=8`, `MacBook Air Speakers → Microphone`):

| Channel | Old Phase 2.6 Tone | Old SNR / `dop_mu` | New Phase 6 Tones | New SNR / `dop_mu` | Improvement |
| --- | --- | --- | --- | --- | --- |
| Left | `17,600 Hz` | `26.5 dB` / `0.059423` | `16,800 Hz`, `17,400 Hz` | `49.7 dB` / `0.004276`, `47.0 dB` / `0.002316` | **+23.2 dB SNR · 26× quieter floor** |
| Right | `18,400 Hz` | `46.3 dB` / `0.002726` | `18,200 Hz`, `18,800 Hz` | `49.6 dB` / `0.001671`, `41.8 dB` / `0.001900` | **+3.3 dB SNR · 1.6× quieter floor** |

## macOS Audio Setup (Critical)

1. Open **Control Center → Mic Mode** and set it to **Standard** (Voice Isolation filters out 16.8–20.35 kHz!).
2. Keep laptop volume comfortably audible/mid-high (`50–75%`).
3. Grant microphone access to Terminal / your Python runner when prompted.

## Quick Start

```bash
# Backend (Python 3.13, lean — onnxruntime only, no PyTorch)
uv venv --python 3.13 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt

# Frontend
cd web && npm install && cd ..

# Run both (live 100 Hz multi-tone ultrasonic sonar, defaults to PingNet Hybrid)
./scripts/dev.sh

# Or synthetic 48 kHz mock sonar (no hardware required)
./scripts/dev.sh --mock
```

Open `http://localhost:5173`. The top-left status dot turns **emerald** when live WebSocket telemetry is streaming (`ws://localhost:8000/ws/ping`).

## 30-Second Viva Room Lock Ritual

1. Open a quiet/live room tab and press **`C`** (`Adapt Room`, 5 s) to lock the room's FMCW and multi-tone Doppler idle floors + Stage-1 idle embedding centroid.
2. Press **`D`** to open **Sonar Proof**, then click **`Viva Room Lock (2 shots/gesture)`** to capture 2 live shots for each of the 7 gestures into persistent `ml/artifacts/live_room_profile.npz` (auto-reloaded on restart; press `Reset` to wipe).
3. *(Optional)* Run `sudo backend/.venv/bin/python backend/scripts/spu_sidecar.py` only if you want MacBook ALS shadow `hold` assist + IMU typing/knock veto; `./scripts/dev.sh` runs cleanly in pure acoustic mode without `sudo`.

## Keyboard Shortcuts (Safari & Chrome)

- `D` — Toggle **Sonar Proof Drawer** (Classifier toggle, `Capture Shot` / `Viva Room Lock` / `Reset`, Environment selector, heatmap)
- `C` — Run 5-second **Adapt Room** calibration
- `T` — Cycle Memoji studio gradient background
- `H` — Toggle **Dev Simulator Bar** (`Live Sonar` / `Sim Override` toggle)
- `F` — Toggle Fullscreen stage mode (standard + WebKit Safari API; HUD fades after 2 s idle)
- `1`–`8` — Preview gestures (`1` idle, `2` wave, `3` push, `4` pull, `5` hold, `6` double tap, `7` orbit, `8` swipe)
- `0` — Toggle absent/sleeping ↔ approaching/seated
- `Esc` — Close open popover or drawer

## Real MacBook Air Benchmark (Phase 6 — Honest Single-Room 5-Fold CV)

Trained and evaluated on **135 real MacBook Air clips** (`room_loud`, user `bala`, `15` per gesture + `15` `hard_negative` clips under `idle`; recorded with the earlier Phase 5 engine — see [ml/reports/ablation_table.md](ml/reports/ablation_table.md)). Note: `colab-mcp` was detached post-restart, so Phase 6 training ran locally on **MacBook Air M4 MPS** GPU.

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 11.8% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 48.9% | 20.0% | 20.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 48.8% | 16.7% | 13.3% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 32.2% | 46.7% | 60.0% | Pending Room 2 | 2.43 ms |
| **PingNet Hybrid (MiniROCKET + PingNet + DTW + Protos)** | **51.3%** | **20.0%** | **20.0%** | **Pending Room 2** | **2.43 ms** |

- **Improvement over Phase 5:** `40.7%` → **`51.3%`** (`+10.6%` real macro-F1, **4.3×** DSP baseline), Hard-Neg Idle FPR **`26.7%` → `20.0%`** (MiniROCKET alone **`13.3%`**).
- **Hybrid Bundle:** `ml/artifacts/hybrid_bundle.npz` (`38,861` bytes) · `pingnet.onnx` (`60,594` params, ONNX parity `max_abs_diff = 3.81e-06`) · standalone hybrid CPU `p50 = 2.38 ms`, **`p95 = 2.43 ms`**.
- **Live MacBook Air M4 CoreAudio idle check (`mock_audio=False`, 2 s auto-cal + 4.5 s steady-state):**
  - `left_snr = 48.7 dB`, `right_snr = 43.6 dB`, `dop_l_mu = 0.001752`, `dop_r_mu = 0.000919`, **`false_flips = 0`**
  - Steady-state end-to-end pipeline: `p50 = 4.63 ms`, **`p95 = 9.03 ms`** (`< 10 ms` budget, `4×` below 40 ms block period).

## Recording Fresh Phase 6 Data & Retraining

```bash
# Auto-paced recording using the new 100 Hz multi-tone engine (preview with --dry-run)
ml/.venv/bin/python -m ping_ml.record_dataset \
  --mode gesture --room room_viva --user bala --reps 15 --auto-pace --include-hard-negatives

# Re-run Phase 6 zero-leakage 5-Fold CV & regenerate hybrid artifacts + plots
ml/.venv/bin/python -m ping_ml.phase6_eval \
  --data-dir ml/recordings --artifacts-dir ml/artifacts --reports-dir ml/reports --aug-factor 12
```

## Verification

```bash
# Backend (34 tests: DSP, NeuroKit2, noise immunity, stereo Doppler, ONNX parity, Phase 6 hybrid/SPU/room lock, Phase 7/7.5 Studio & disturbance guard)
backend/.venv/bin/pytest -v backend/tests

# ML (13 tests: shared tensor contract, splits, ONNX export, RobuCIR, auto-pace dry-run, notebook, readiness & env-tier filter)
ml/.venv/bin/pytest -v ml/tests

# Frontend (typecheck, 26 unit tests & production build)
cd web && npx tsc --noEmit && npm test && npm run build
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
