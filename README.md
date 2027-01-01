# Ping

**Camera-less ultrasonic sonar for laptops** — senses 8 mid-air hand gestures, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture (Phases 1–9)

- **`web/` (Phases 1–9 UI)** — Full-bleed **100% camera-free** React 19 + TypeScript + Vite stage (`/`) featuring Microsoft Animated Fluent Emojis, Apple Memoji studio radial gradients, spring-physics micro-choreography, and three toggleable panels (all hidden by default):
  - **Live Acoustic Feedback Bar (`F`, Phase 9):** Minimal camera-free bar near the bottom edge showing the latest prediction with one-click **`✓ Right`** (`Y`), **`✕ Wrong`** (gesture chips + `Idle / Fan Noise`), **`Missed Gesture`** fallback (captures latest 1.6 s ring window), and live corrections counter (`POST /api/feedback/save-live-burst` saves exact live bursts to disk for batch retraining — zero online per-click gradient updates).
  - **Raw Sonar Proof Drawer (`D`):** Environment selector (`Auto`/`Quiet`/`Balanced`/`Loud`), live **Classifier Switcher** (`PingNet Hybrid` ↔ `DSP Rules`), **Live 1-Shot Adapt** (`Capture Shot` + `Reset`), auto-reset **Viva Room Lock (2 shots/gesture)**, `Gate:` + `Doppler:` readout (including `Abstained (uncertain)` conformal cutoff status), **Fan Shield & TX Health** (`Fan Hz`, `SVD dB`, `NF ratio`, `Peak`/`IMD`), **`Live Feedback Mode (F)`** toggle, and footer link to **Training Studio ↗**.
  - **Dev Simulator Bar (`H`):** Includes `Live Sonar` / `Sim Override` toggle for `1`–`8` & `0` keyboard gesture previews.
- **Cross-Modal Teacher-Student Training Studio (`/?studio=1`, Phases 7–9)** — Strictly lazy-loaded (`React.lazy()`) and completely excluded from the initial `/` bundle (**`0` MediaPipe imports, `0` `getUserMedia` calls on `/`**).
  - **Guided Recording** | **Shadow Live Practice (Phases 9–9.4):** Mirrored 21-pt MediaPipe coach alongside a live `/ws/ping` sonar emoji inset with two sub-modes:
    - **Directed Auto-Save (`≥ 90%`, default, hands-free):** Smart Live-Focus queue or Single Gesture directs you (`DO: WAVE · 4/15` + live Vision confidence bar with a marked `90%` line). Whenever Vision agrees with the directed target at **`≥ 90%`**, acoustic SNR `≥ 38 dB`, and count `< repsPerClass`, Ping automatically saves the exact peak-centered **live burst** + `(40, 4)` 3D `vision_kinematics` via `POST /api/studio/save-live-directed` (`source="directed_live_90"` — zero clicks!). Surfaces a **`Retrain Now (Deep M4)`** CTA after `>= 10` new Gold clips.
    - **Freeform Shadow (`≥ 90%` opt-in, default OFF):** Read-only monitoring unless you explicitly enable `Auto-save ≥ 90% confident mismatches (Gold, capped)` (`source="shadow_gold_90"`). Legacy noisy `shadow_practice` clips remain excluded from Gold counts, room lock, and training (untouched on disk).
  - **Fan Clutter Bank, TX Check & Fast/Deep Optimize (Phase 9):** `Record 12 s Fan / Room Clutter` (`POST /api/studio/capture-clutter`), clickable **`TX` Volume / Clipping Check** pill (`POST /api/studio/volume-check`), and **`Fast Retrain (~45 s)`** vs **`Deep Optimize (M4 MPS, ~3–5 min)`** toggle (passing `--deep-optimize`).
  - **Phase 7.5–7.6 Guard & Live Canvas Coach:** Hostel disturbance guard (`+6 / +8 / +10 dB`, `noise_gated > 15%`), auto env-tier tagging, `Auto-salvage hostel noise → hard_negative`, per-user `localStorage` auto-resume, silent 60 FPS Canvas 2D ghost guides + instant right-panel sync, and full Readiness Scorecard (`5-Fold F1`, `HN Idle FPR`, per-class chips, `Top Up Weak (<85%)`).
- **`backend/` (Phases 2–9 Engine)** — Lean Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) server (**zero PyTorch dependency** — runs pure `numpy` + `scipy` + `onnxruntime` CPU inference):
  - **100 Hz Sub-Frame Multi-Tone Stereo CW-Doppler + FMCW (`48 kHz`, 4 × 10 ms sub-hops / 40 ms block):** Left `{16.8, 17.4 kHz}` + Right `{18.2, 18.8 kHz}` MRC + LLAP LEVD static-vector tracking + shared `19.35–20.35 kHz` FMCW + **NeuroKit2** CW/FMCW breathing.
  - **Phase 9 Fan/Clutter DSP Shield & TX Health (`sonar_engine.py`):** Pre-demodulation **`> 16.0 kHz` 4th-order Chebyshev-I SOS high-pass filter** (`-176.3 dB` @ `200 Hz`, `-120.4 dB` @ `1 kHz`, `< 0.30 dB` loss across `16.8–20.35 kHz`), **FMCW Spatial Range Shield** (`15–65 cm` near-field vs `> 75 cm` far-field clutter), calibrated **periodic fan blade-pass detector (`3–18 Hz`) + `iirnotch` envelope attenuation**, **Rank-2 SVD background clutter projection** (`alpha = 0.72` bounded), and live **speaker clipping/IMD `txHealth` monitor**.
  - **Zero-Skew Features, Conformal Abstention & Burst History (`features.py`, `rocket_dtw.py`, `onnx_classifier.py`):** Carrier-suppressed `build_5ch_tensor`, `66`-d `extract_v2_physics_features`, `MiniROCKET` (`576`-d), Sakoe-Chiba banded `DTW`, balanced 5-head fusion + covariate-shift-aware room lock, per-class **conformal abstention thresholds** (`Abstained (uncertain)`), lightweight `< 0.4 ms` Physics v2 idle heartbeat staggered away from NeuroKit2 refreshes (`p95 = 7.09 ms` live CoreAudio), and 5-burst memory ring for `✓/✕` feedback.
- **`ml/` (Phases 3–9 Training & Evaluation)** — Isolated Python 3.13 environment (`ml/.venv`) with multi-task `PingNet` (`kinematics_head` predicting `(B, 40, 4)` during training, omitted from classification-only fused ONNX export), clutter-bank SNR `6–18 dB` mixing inside training folds (`augment_robucir.py`), **Deep Optimize** (`3`-seed EMA ensemble, fold-internal `Physics v2 C` & `MiniROCKET α` tuning, leave-one-fold-out conformal abstention targeting `<= 8%` Idle/HN FPR), and [ablation_table.md](ml/reports/ablation_table.md).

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

## Real MacBook Air Benchmark (Phase 10 — Honest Gold-Only Zero-Leakage CV)

Trained and evaluated strictly on **138 Gold-tier real MacBook Air clips** (`room_viva`, user `bala`, excluded `82` legacy `shadow_practice` + `13` low-quality + `0` quarantined, `4` hard negatives under `idle`, `18` w/ 3D vision kinematics, `136` fan/room clutter snippets; see [ml/reports/ablation_table.md](ml/reports/ablation_table.md)). All scalers, augmentations (`±6` frame shift & `0.85–1.15×` speed warp), `2×` hard-example weights (`6` missed live/directed clips), `SupCon` pairs (`τ = 0.12`), and conformal thresholds fit strictly inside each CV training fold.

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 3.9% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 71.5% | 12.0% | 25.0% | Pending Room 2 | — |
| Physics v2 (`v3_snr_inv_72`, SNR-Invariant) | 72.5% | 16.0% | 25.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 77.9% | 20.0% | 25.0% | Pending Room 2 | — |
| PingNet (Multi-Scale SupCon) | 61.3% | 36.0% | 75.0% | Pending Room 2 | 2.60 ms |
| **PingNet Hybrid (Phase 10: 5-Head)** | **81.5%** | **24.0%** | **25.0%** | **Pending Room 2** | **2.60 ms** |
| **PingNet Hybrid + Conformal Abstention (`α=0.06`)** | **76.0%** | **4.0%** | **0.0%** | **Pending Room 2** | **2.60 ms** |

- **Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF):** `Push 90.9%` · `Double Tap 87.0%` · `Idle 86.4%` · `Pull 85.7%` · `Hold 80.0%` · `Orbit 79.0%` · `Wave 73.7%` · `Swipe 69.2%`.
- **Improvement over Phase 9.3:** Hybrid **`78.5%` → `81.5%`** (`+3.0%`), Conformal LOFO **`75.2%` → `76.0%`** (`+0.8%`), Conformal Idle FPR **`8.0%` → `4.0%`** (`2×` quieter!), Hard-Neg Idle FPR **`0.0%`**.
- **Phase 10 Speed & Features:**
  - Multi-scale `PingNet` (`k=3,7,15` + dual-scale core/global pooling + training-only `SupCon` `proj_head`, `96,822` params/seed, `290,466` fused 3-seed ONNX, parity `max_abs_diff = 7.15e-07`, `43,762`-byte bundle).
  - SNR-invariant `Physics v2` (`v3_snr_inv_72`, 72-d, `< 0.05` shift under 2×/4× gain scaling on outer-shoulder & dual-scale temporal dims).
  - Versioned per-clip feature cache (`ml/artifacts/.feature_cache/`, cold `384.2 ms` for 138 clips) + **`--quick-refresh`** (`0.67 s` warm cache, `138/138` hits; `POST /api/studio/quick-refresh` + Auto-Refresh every `+12` Directed Gold clips).
  - Confusion-driven active queue (`selectNextConfusionQueueTarget`) + non-destructive OOF suspect flagging (`14` flagged in current run, `POST /api/studio/quarantine`).
- **CPU & Live CoreAudio Latency:** Standalone Hybrid CPU `p50 = 2.49 ms`, **`p95 = 2.60 ms`** (`ONNX 1.21 ms + MiniROCKET 0.47 ms + DTW 0.89 ms`). Live 5 s MacBook Air M4 CoreAudio (`mock_audio=False`): `false_flips = 0`, `p50 = 4.08 ms`, **`p95 = 6.77 ms`** (`< 10 ms` budget).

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
# Backend (45 tests: DSP, fan/SVD shield, txHealth, quarantine, quick-refresh, directed Gold live-burst, feedback/clutter, NeuroKit2, ONNX parity, conformal & Studio)
backend/.venv/bin/pytest -v backend/tests

# ML (22 tests: SNR-invariant Physics v2, MS SupCon PingNet, feature cache, hard-example weights, quarantine, Gold filter, distillation, ensemble ONNX, clutter mixing, conformal & readiness)
ml/.venv/bin/pytest -v ml/tests

# Frontend (typecheck, 32 unit tests & production build)
cd web && npx tsc --noEmit && npm test && npm run build
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
