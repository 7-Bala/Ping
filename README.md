# Ping

[Project log — latest work, priorities and roadmap](PROJECT_LOG.md)

**Camera-less ultrasonic sonar for laptops** — senses 7 mid-air hand gestures plus Idle, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture

- **`web/` (Phases 1–9 UI)** — Full-bleed **100% camera-free** React 19 + TypeScript + Vite stage (`/`) featuring Microsoft Animated Fluent Emojis, Apple Memoji studio radial gradients, spring-physics micro-choreography, and three toggleable panels (all hidden by default):
  - **Live Acoustic Feedback Bar (`F`, Phase 9):** Minimal camera-free bar near the bottom edge showing the latest prediction with one-click **`✓ Right`** (`Y`), **`✕ Wrong`** (gesture chips + `Idle / Fan Noise`), **`Missed Gesture`** fallback (captures latest 1.6 s ring window), and live corrections counter (`POST /api/feedback/save-live-burst` saves exact live bursts to disk for batch retraining — zero online per-click gradient updates).
  - **Raw Sonar Proof Drawer (`D`):** Environment selector (`Auto`/`Quiet`/`Balanced`/`Loud`), live **Classifier Switcher** (`PingNet Hybrid` ↔ `DSP Rules`), **Live 1-Shot Adapt** (`Capture Shot` + `Reset`), auto-reset **Viva Room Lock (2 shots/gesture)**, `Gate:` + `Doppler:` readout (including `Abstained (uncertain)` conformal cutoff status), **Fan Shield & TX Health** (`Fan Hz`, `SVD dB`, `NF ratio`, `Peak`/`IMD`), **`Live Feedback Mode (F)`** toggle, and footer link to **Training Studio ↗**.
  - **Dev Simulator Bar (`H`):** Includes `Live Sonar` / `Sim Override` toggle for `1`–`8` & `0` keyboard gesture previews.
- **Training Studio** opens at `/?studio=1`. Choose a room, user and goal in Session settings. Select Push, Double Tap, Wave or Pull and press Start practice. Pause releases the camera. The next prompt stays within these four gestures and skips completed goals.
  - **Camera coach** offers all seven gestures and Idle even after the queue is full. Select a gesture and press Start coach. Follow the animation, hand trail, live correction and checklist. Stop coach releases the camera. Coaching never saves clips.
  - Directed recording requires valid camera motion and at least five in-range frames. A camera match at 90% or a matching sonar burst at 50% can then trigger a save. Both paths require 38 dB on both channels. Background recording and automatic model updates are off.
  - **Record Idle** collects eight quiet sonar windows separately from gesture progress. Keep hands outside the camera view and Studio visible for about 21 seconds. The camera checks for 1.6 seconds of clear frames before each save. Pause stops further captures. Training removes exact duplicate stereo windows before splitting and reserves clean Idle examples alongside hard negatives. See the [Phase 11 comparison](ml/reports/phase11_review.md).
  - Preview and Deep train use the existing full dataset across rooms and gestures. The practice queue only changes which gestures you record.
- **`backend/` (Phases 2–9 Engine)** — Lean Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) server (**zero PyTorch dependency** — runs pure `numpy` + `scipy` + `onnxruntime` CPU inference):
  - **100 Hz Sub-Frame Multi-Tone Stereo CW-Doppler + FMCW (`48 kHz`, 4 × 10 ms sub-hops / 40 ms block):** Left `{16.8, 17.4 kHz}` + Right `{18.2, 18.8 kHz}` MRC + LLAP LEVD static-vector tracking + shared `19.35–20.35 kHz` FMCW + **NeuroKit2** CW/FMCW breathing.
  - **Phase 9 Fan/Clutter DSP Shield & TX Health (`sonar_engine.py`):** Pre-demodulation **`> 16.0 kHz` 4th-order Chebyshev-I SOS high-pass filter** (`-176.3 dB` @ `200 Hz`, `-120.4 dB` @ `1 kHz`, `< 0.30 dB` loss across `16.8–20.35 kHz`), **FMCW Spatial Range Shield** (`15–65 cm` near-field vs `> 75 cm` far-field clutter), calibrated **periodic fan blade-pass detector (`5.5–18 Hz`) + `iirnotch` envelope attenuation**, **Rank-2 SVD background clutter projection** (attenuation tapers during strong hand bursts), and live **speaker clipping/IMD `txHealth` monitor**.
  - **Zero-Skew Features, Conformal Abstention & Burst History (`features.py`, `rocket_dtw.py`, `onnx_classifier.py`):** Carrier-suppressed `build_5ch_tensor`, `72`-d `extract_v2_physics_features`, `MiniROCKET` (`576`-d), Sakoe-Chiba banded `DTW`, balanced 5-head fusion + covariate-shift-aware room lock, per-class **conformal abstention thresholds** (`Abstained (uncertain)`), lightweight `< 0.4 ms` Physics v2 idle heartbeat staggered away from NeuroKit2 refreshes (`p95 = 7.09 ms` live CoreAudio), and 5-burst memory ring for `✓/✕` feedback.
- **`ml/` (Phases 3–9 Training & Evaluation)** — Isolated Python 3.13 environment (`ml/.venv`) with multi-task `PingNet` (`kinematics_head` predicting `(B, 40, 4)` during training, omitted from classification-only fused ONNX export), clutter-bank SNR `6–18 dB` mixing inside training folds (`augment_robucir.py`), **Deep Optimize** (`3`-seed EMA ensemble, fold-internal `Physics v2 C` & `MiniROCKET α` tuning, fold-local calibration targeting ≤4% Idle and 0% hard-negative false positives), and [ablation_table.md](ml/reports/ablation_table.md).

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
- `F` — Toggle camera-free **Live Acoustic Feedback Bar** (`✓ Right` [`Y`], `✕ Wrong`, `Missed Gesture`)
- `Shift+F` — Toggle Fullscreen stage mode (standard + WebKit Safari API; HUD fades after 2 s idle)
- `1`–`8` — Preview gestures (`1` idle, `2` wave, `3` push, `4` pull, `5` hold, `6` double tap, `7` orbit, `8` swipe)
- `0` — Toggle absent/sleeping ↔ approaching/seated
- `Esc` — Close open popover or drawer

## Phase 10.1 evaluation

The current manifest contains 175 eligible clips across two rooms. The 25-per-class cap selects 130 clips for training, including 25 Idle examples (four hard negatives). The filter excludes 82 legacy Shadow clips, 13 low-quality clips and 14 quarantined clips. Studio tracks new Gold by room and user before the cap. Cross-room evaluation is pending because `room1` has only two Waves and 20 automatic negatives.

The five heads use weighted log probabilities. Each fold fits temperature on its own validation partition using Brier score plus half the expected calibration error. The same partition determines abstention cutoffs. The activity gate can reduce the combined probability of a gesture but cannot increase it. See [evaluation results](ml/reports/ablation_results.json) for per-head confidence and false-positive rates.

| Development evaluation | Prior report (`e358bea`) | Five-fold replay |
| --- | ---: | ---: |
| Hybrid macro-F1 | 81.03% | 81.86% |
| Macro-F1 after abstention | 76.29% | 68.69% |
| Idle false positives before abstention | 12% | 8% |
| Idle false positives after abstention | 4% | 0/25 |
| Hard-negative false positives after abstention | 0% | 0/4 |

The prior run used four effective folds and selected fusion settings across pooled predictions. The new split and calibration procedure prevent a direct comparison. On the new folds, median confidence on correct active predictions was 78.99% with legacy scoring and 72.51% with calibrated fusion. The 25 unanimous correct active examples had a fused median of 83.74%.

Both false triggers were Holds. After observing those errors, we required at least 94% confidence for a burst-only Hold. This reduced Hold F1 from 84.21% before abstention to 26.09% afterward. These are development results on the same recordings. The separate sustained palm detector needs live gesture testing, and the 85% macro-F1 goal remains open.

On the MacBook Air, full CPU inference including features and DTW took 3.03 ms p95 across 202 recorded windows, down from 4.16 ms. The narrower evaluation harness measured 2.51 ms p95. A five-second steady-state CoreAudio idle check recorded 127 frames, zero false flips and 6.43 ms p95 pipeline latency.

Studio Preview freezes the deployed ONNX. It reuses held-out PingNet and prototype predictions only when clip versions and all split assignments match the full training run. Otherwise the evaluation uses Physics, MiniROCKET and DTW alone. The deployed model still uses all five heads.

## Recording Fresh Phase 6 Data & Retraining

```bash
# Auto-paced recording using the new 100 Hz multi-tone engine (preview with --dry-run)
ml/.venv/bin/python -m ping_ml.record_dataset \
  --mode gesture --room room_viva --user bala --reps 15 --auto-pace --include-hard-negatives

# Re-run Phase 6 zero-leakage 5-Fold CV & regenerate hybrid artifacts + plots
ml/.venv/bin/python -m ping_ml.phase6_eval \
  --data-dir "$PWD/ml/recordings" --artifacts-dir "$PWD/ml/runs/manual/artifacts" --reports-dir "$PWD/ml/runs/manual/reports" --engine-version phase6_100hz --deep-optimize --aug-factor 12
```

## Candidate models and independent checks

Studio Preview only evaluates. Deep train writes to a fresh local folder under `ml/runs/`. Training leaves the active files intact. The studio checks matched folds, unchanged data during training, three seeds, raw macro-F1 of at least 85% without regression, improved gated F1, no increase in Idle hits (at most 4%), zero hard-negative hits, export parity and inference p95 below 4 ms. Different fold assignments or missing evaluation caches require a new comparable baseline before automatic deployment. Studio reports when it keeps the current model. The initial tracked artifacts remain the fallback. Stop the server before rolling back one deployment.

```bash
PYTHONPATH=backend backend/.venv/bin/python -m ping_backend.model_registry --rollback
```

Run offline experiments from the project root. The temporal study resumes completed folds by data and source fingerprint. Local review flags are suggestions for inspection.

```bash
PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.research
PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.room_trial
PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.collection_trial
```

For a fresh test, stop the servers first. Double-click [check-ping.command](scripts/check-ping.command) or use the command below. Run this command in a new room, follow the prompts and use a different participant alias for each person. The trial uses no camera and saves only results under `ml/runs/trials`. It assumes the participant follows each instruction. A missed, repeated or incorrect gesture fails that attempt. Keep these results separate from training. Reserve another untouched session after tuning.

```bash
PYTHONPATH=backend backend/.venv/bin/python -m ping_backend.live_trial --room room2 --participant p1
```

## Verification

```bash
# Backend (DSP, fan/SVD shield, txHealth, quarantine, quick-refresh, directed Gold live-burst, feedback/clutter, NeuroKit2, ONNX parity, conformal & Studio)
backend/.venv/bin/pytest -v backend/tests

# ML (SNR-invariant Physics v2, MS SupCon PingNet, feature cache, hard-example weights, quarantine, Gold filter, distillation, ensemble ONNX, clutter mixing, conformal & readiness)
ml/.venv/bin/pytest -v ml/tests

# Frontend (typecheck, unit tests & production build)
cd web && npx tsc --noEmit && npm test && npm run build
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
