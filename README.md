# Ping

**Camera-less ultrasonic sonar for laptops** — senses 8 mid-air hand gestures, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture (Phases 1–5)

- **`web/` (Phase 1, 4 & 5 UI)** — Full-bleed React 19 + TypeScript + Vite stage featuring Microsoft Animated Fluent Emojis (vendored locally for 100% offline use), Apple Memoji studio radial gradients, spring-physics micro-choreography, Safari/Chrome-safe keyboard shortcuts (`e.key` + `e.code`, WebKit fullscreen fallback, `Escape` close), and two hidden panels:
  - **Raw Sonar Proof Drawer (`D`):** Environment selector (`Auto`/`Quiet`/`Balanced`/`Loud`), live **Classifier Switcher** (`PingNet ONNX` ↔ `DSP Rules`), **Live 1-Shot Adapt** (`Capture Shot` + `Reset`), hand-lock prominence meter, Range-Time MTI heatmap, breathing phase trace, 8-class confidence bars, and latency.
  - **Dev Simulator Bar (`H`):** Includes `Live Sonar` / `Sim Override` toggle so `1`–`8` & `0` keyboard gestures can be tested cleanly even while live WebSocket sonar is streaming.
- **`backend/` (Phase 2, 2.5, 2.6 & 4 Engine)** — Lean Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) server (**zero PyTorch dependency** — runs pure `numpy` + `onnxruntime` CPU inference):
  - **Hybrid Stereo CW-Doppler + FMCW at `48 kHz` (`40 ms` / `25 FPS`):** Left `17.6 kHz` CW (704 cycles/block) + Right `18.4 kHz` CW (736 cycles/block) for phase-continuous signed Doppler & lateral balance, plus a shared `18.95–20.15 kHz` FMCW chirp for `10–90 cm` depth, static `hold`, and 64-bin `sonarRow` waterfall.
  - **Noise Immunity & Breathing:** Guard-band (`13.5–15.8 kHz`) stateful Butterworth SOS monitor, clap/transient blanking, adaptive `quiet`/`balanced`/`loud` profiles, and **NeuroKit2** CW + FMCW contactless breathing fusion.
  - **Zero-Skew Shared Tensor Builder (`backend/ping_backend/features.py`):** Pure-NumPy `(5, 40, 32)` tensor builder imported directly by `ml/ping_ml/features.py` (`max_abs_diff == 0.0`).
  - **Live `PingNetONNXClassifier` (`backend/ping_backend/onnx_classifier.py`):** Rolling 40-frame (`1.6 s`) inference (`12.5 Hz`), temperature scaling + prototype cosine similarity + Ridge blending, exponential likelihood fusion (`alpha = 0.45`), live **Stage-1 idle centroid adaptation** during `Adapt Room`, and instant `< 5 ms` **Stage-2 1-shot prototype updates**.
- **`ml/` (Phase 3 & 5 Training & Evaluation)** — Isolated Python 3.13 environment (`ml/.venv`, editable-installed `ping_ml` & `ping_backend`) with PyTorch `PingNet` (`60,594` params), **Google Colab Tesla T4 GPU (`colab-mcp`)** fine-tuning, leakage-free **5-Fold Stratified CV** for single-room real datasets, and Swiss-minimal reports ([ablation_table.md](ml/reports/ablation_table.md)).

## macOS Audio Setup (Critical)

1. Open **Control Center → Mic Mode** and set it to **Standard** (Voice Isolation filters out 17.6–20.15 kHz!).
2. Keep laptop volume comfortably audible/mid-high (`50–75%`).
3. Grant microphone access to Terminal / your Python runner when prompted.

## Quick Start

```bash
# Backend (Python 3.13, lean — onnxruntime only, no PyTorch)
uv venv --python 3.13 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt

# Frontend
cd web && npm install && cd ..

# Run both (live ultrasonic sonar, defaults to PingNet ONNX when artifact exists)
./scripts/dev.sh

# Or synthetic 48 kHz mock sonar (no hardware required)
./scripts/dev.sh --mock
```

Open `http://localhost:5173`. The top-left status dot turns **emerald** when live WebSocket telemetry is streaming (`ws://localhost:8000/ws/ping`).

## Keyboard Shortcuts (Safari & Chrome)

Shortcuts work anywhere (including while toolbar buttons or sliders are focused; ignored only inside text inputs):

- `D` — Toggle **Sonar Proof Drawer** (Classifier toggle, `Capture Shot` / `Reset`, Environment selector, heatmap)
- `C` — Run 5-second **Adapt Room** calibration (noise floors + Stage-1 live idle centroid shift)
- `T` — Cycle Memoji studio gradient background
- `H` — Toggle **Dev Simulator Bar** (`Live Sonar` / `Sim Override` toggle)
- `F` — Toggle Fullscreen stage mode (standard + WebKit Safari API; HUD fades after 2 s idle)
- `1`–`8` — Preview gestures (`1` idle, `2` wave, `3` push, `4` pull, `5` hold, `6` double tap, `7` orbit, `8` swipe)
- `0` — Toggle absent/sleeping ↔ approaching/seated
- `Esc` — Close open popover or drawer

## Real MacBook Air Benchmark (Phase 5 — Honest Single-Room 5-Fold CV)

Trained and evaluated on **135 real MacBook Air clips** (`room_loud`, user `bala`, `15` per gesture + `15` `hard_negative` clips under `idle`, `0` bad files — see [ml/reports/ablation_table.md](ml/reports/ablation_table.md)):

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Depth MAE | ONNX p95 |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 11.8% | 0.0% | 0.0% | Pending Room 2 | N/A (real unmeasured) | — |
| LightGBM Tabular Baseline | 52.2% | 16.7% | 13.3% | Pending Room 2 | N/A (real unmeasured) | — |
| PingNet (Real-Trained, Raw) | 32.5% | 56.7% | 46.7% | Pending Room 2 | N/A (real unmeasured) | 1.00 ms |
| **PingNet + Prototypes (Real-Trained)** | **40.7%** | **36.7%** | **26.7%** | **Pending Room 2** | **N/A (real unmeasured)** | **1.00 ms** |

*(Phase 3 synthetic 3-room benchmark: `PingNet + Stage 1 & 2 (5s Adaptation)` achieved `99.3%` LORO across 768 clips.)*

Live MacBook Air M4 hardware idle check (`mock_audio=False`, real-trained `pingnet.onnx`, 2 s auto-cal + 4 s real idle):
- `leftSnrDb = 38.9 dB`, `rightSnrDb = 52.3 dB`, `activeEnvironment = balanced`, **`false_flips = 0`**
- **ONNX Runtime CPU (local M4):** standalone `p50 = 0.36 ms`, **`p95 = 0.38 ms`**; in-loop `p50 = 1.36 ms`, `p95 = 2.04 ms`
- **Full end-to-end pipeline:** `p50 = 2.70 ms`, **`p95 = 6.02 ms`**

## Recording More Data & Retraining (No `PYTHONPATH` Needed)

```bash
# Editable install (done once)
uv venv --python 3.13 ml/.venv
uv pip install --python ml/.venv/bin/python -r ml/requirements.txt
uv pip install --python ml/.venv/bin/python --no-deps -e ./backend -e ./ml

# Record Room 2 or additional reps (hard negatives mapped to idle)
ml/.venv/bin/python -m ping_ml.record_dataset \
  --mode gesture --room room_quiet --user bala --reps 20 --include-hard-negatives

# Run honest evaluation & regenerate artifacts (auto-switches to full LORO when >= 2 rooms exist!)
ml/.venv/bin/python -m ping_ml.evaluate \
  --data-dir ml/recordings --artifacts-dir ml/artifacts --reports-dir ml/reports
```

## Verification

```bash
# Backend (21 tests: DSP, NeuroKit2, noise immunity, stereo Doppler, ONNX parity/latency/WS)
backend/.venv/bin/pytest -v backend/tests

# ML (9 tests: shared tensor contract, 1-room k-fold & multi-room splits, ONNX export, Option B, notebook)
ml/.venv/bin/pytest -v ml/tests

# Frontend (typecheck, 20 unit tests & production build)
cd web && npx tsc --noEmit && npm test && npm run build
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
