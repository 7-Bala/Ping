# Ping

**Camera-less ultrasonic sonar for laptops** — senses 8 mid-air hand gestures, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture (Phases 1–4)

- **`web/` (Phase 1 & 4 UI)** — Full-bleed React 19 + TypeScript + Vite stage featuring Microsoft Animated Fluent Emojis (vendored locally for 100% offline use), Apple Memoji studio radial gradients, spring-physics micro-choreography, and a hidden Raw Sonar Proof Drawer (`D`) + Dev Simulator (`H`). The drawer houses the adaptive environment selector (`Auto` / `Quiet` / `Balanced` / `Loud`), hand-lock prominence meter, live **Classifier Switcher** (`PingNet ONNX` vs `DSP Rules`), and Option B room adaptation status.
- **`backend/` (Phase 2, 2.5, 2.6 & 4 Engine)** — Lean Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) server (**zero PyTorch dependency** — runs pure `numpy` + `onnxruntime` CPU inference):
  - **Hybrid Stereo CW-Doppler + FMCW at `48 kHz` (`40 ms` / `25 FPS`):** Left `17.6 kHz` CW tone (704 cycles/block) + Right `18.4 kHz` CW tone (736 cycles/block) for phase-continuous signed Doppler & lateral balance, plus a shared `18.95–20.15 kHz` FMCW chirp for `10–90 cm` depth, static `hold`, and 64-bin `sonarRow` waterfall.
  - **Noise Immunity & Breathing:** Guard-band (`13.5–15.8 kHz`) stateful Butterworth SOS monitor, clap/transient blanking, adaptive `quiet` / `balanced` / `loud` profiles, and **NeuroKit2** CW + FMCW contactless breathing fusion.
  - **Zero-Skew Shared Tensor Builder (`backend/ping_backend/features.py`):** Exact pure-NumPy `(5, 40, 32)` tensor builder imported directly by `ml/ping_ml/features.py` (`max_abs_diff == 0.0`).
  - **Live `PingNetONNXClassifier` (`backend/ping_backend/onnx_classifier.py`):** Rolling 40-frame (`1.6 s`) sliding-window inference (`12.5 Hz`), temperature scaling + prototype cosine similarity + Ridge blending, exponential likelihood fusion (`alpha = 0.45`), live **Stage-1 idle centroid adaptation** during 5 s `Adapt Room`, and instant `< 5 ms` **Stage-2 1-shot prototype updates**. Automatically falls back to `DSPKinematicClassifier` when `pingnet.onnx` is absent.
- **`ml/` (Phase 3 Training & Evaluation)** — Isolated Python 3.13 environment (`ml/.venv`) with PyTorch `PingNet` (`60,594` params, ONNX parity `max_abs_diff = 3.81e-06`), **Google Colab GPU (`colab-mcp`)** training notebook ([colab_train_pingnet.ipynb](ml/colab_train_pingnet.ipynb), pulling `ISAC-GROUP/ISAC-Gesture` via GitHub shallow clone), and Option B cross-room evaluation reports ([ablation_table.md](ml/reports/ablation_table.md)).

## macOS Audio Setup (Critical)

Before running **live** ultrasonic sonar on macOS:
1. Open **Control Center → Mic Mode** and set it to **Standard** (Voice Isolation filters out 18–20 kHz!).
2. Keep laptop volume comfortably audible/mid-high (`50–75%`) so the speaker drives a clean ultrasonic waveform without clipping.
3. Grant microphone access to Terminal / your Python runner when prompted.

## Quick Start

### 1. Install dependencies
```bash
# Backend (Python 3.13, lean — onnxruntime only, no PyTorch)
uv venv --python 3.13 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt

# Frontend
cd web && npm install && cd ..
```

### 2. Run both backend & frontend
```bash
# Live ultrasonic sonar (speaker + mic, defaults to PingNet ONNX when artifact exists)
./scripts/dev.sh

# Synthetic 48 kHz mock sonar (no hardware required)
./scripts/dev.sh --mock
```

Open `http://localhost:5173`. The top-left status dot turns **emerald** when live WebSocket telemetry is streaming (`ws://localhost:8000/ws/ping`).

- `C` (or **Adapt Room**): 5-second room calibration (FMCW/Doppler noise floors + Stage-1 live idle prototype shift)
- `D`: Toggle the **Sonar Proof Drawer** (switch `PingNet ONNX` ↔ `DSP Rules`, `Auto`/`Quiet`/`Balanced`/`Loud`, live heatmap, breathing phase, prominence meter, confidence bars, latency)
- `H`: Toggle the local simulator bar
- `T`: Cycle Memoji studio gradients
- `F`: Fullscreen stage mode (HUD fades after 2 s idle)

### Standalone Backend Flags
```bash
# Default: auto-selects PingNet ONNX when ml/artifacts/pingnet.onnx exists
backend/.venv/bin/python -m ping_backend.main --port 8000 --classifier onnx

# Force rule-based DSP baseline engine
backend/.venv/bin/python -m ping_backend.main --port 8000 --classifier dsp

# Custom model/prototype paths or synthetic mock stream
backend/.venv/bin/python -m ping_backend.main --port 8000 --mock \
  --model-path ml/artifacts/pingnet.onnx \
  --proto-path ml/artifacts/prototypes.npz
```

### Live WebSocket Commands (`ws://localhost:8000/ws/ping`)
- `{"type": "calibrate_room", "durationSec": 5}` — Runs Stage-1 room noise floor & idle prototype calibration
- `{"type": "set_environment", "mode": "auto" | "quiet" | "balanced" | "loud"}` — Switches acoustic environment profile
- `{"type": "set_classifier", "mode": "onnx" | "dsp"}` — Live zero-downtime switch between `PingNet ONNX` and `DSP Rules`
- `{"type": "adapt_gesture_shot", "gesture": "wave" | ...}` — Instant pure-NumPy Stage-2 1-shot prototype update
- `{"type": "reset_adaptation"}` — Restores base class prototypes from `prototypes.npz`
- `{"type": "reset_background"}` — Resets EMA clutter trackers

## Benchmarks (Phase 3 Colab T4 + Phase 4 Live MacBook Air M4)

Full ablation suite (`768` stereo CW-Doppler + FMCW clips, `PingNet` `60,594` params — see [ml/reports/ablation_table.md](ml/reports/ablation_table.md)):

| Method | Within-Room F1 | LOUO F1 | LORO F1 | Quiet / Balanced / Loud | Loud Idle FPR | Depth MAE |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 28.7% | 27.7% | 22.2% | 52.2 / 11.6 / 2.8 | 0.0% | 11.35 cm |
| LightGBM Tabular Baseline | 100.0% | 99.9% | 95.0% | 93.3 / 100.0 / 91.7 | 0.0% | — |
| PingNet (Raw) | 97.4% | 99.0% | 78.7% | 38.1 / 97.9 / 100.0 | 0.0% | 5.29 cm |
| PingNet + Stage 1b (AdaBN) | 97.4% | 99.0% | 97.2% | 99.2 / 98.7 / 93.8 | 0.0% | 5.29 cm |
| PingNet + Stage 1c (Tent/FiLM) | 97.4% | 99.0% | 98.5% | 97.5 / 97.9 / 100.0 | 0.0% | 5.29 cm |
| **PingNet + Stage 1 & 2 (5s Adaptation)** | **97.4%** | **99.0%** | **99.3%** | **99.2 / 98.7 / 100.0** | **0.0%** | **5.29 cm** |

Live MacBook Air M4 CoreAudio + ONNX idle verification (2 s auto-cal + 4 s real speaker/mic idle, `mock_audio=False`):
- `leftSnrDb = 47.8 dB`, `rightSnrDb = 51.1 dB`, `activeEnvironment = balanced`, **`false_flips = 0`**
- **ONNX Runtime CPU inference:** `p50 = 1.42 ms`, **`p95 = 1.96 ms`**
- **Full end-to-end pipeline:** `p50 = 3.01 ms`, **`p95 = 5.52 ms`**

## Real-Data Recording & Colab Retraining Loop

```bash
# Install isolated ML environment (Python 3.13)
uv venv --python 3.13 ml/.venv
uv pip install --python ml/.venv/bin/python -r ml/requirements.txt

# 1. Guided live MacBook Air recording (hard negatives mapped to idle)
ml/.venv/bin/python -m ping_ml.record_dataset \
  --mode gesture --room bedroom_quiet --user bala --reps 20 --include-hard-negatives

# 2. Train on Google Colab GPU (see ml/COLAB_MCP.md) or locally:
cd ml && .venv/bin/python -m ping_ml.train --data-dir data_synthetic --out-dir artifacts

# 3. Re-run Within-Room / LOUO / LORO + Option B ablations & regenerate charts
cd ml && .venv/bin/python -m ping_ml.evaluate --data-dir data_synthetic --artifacts-dir artifacts --reports-dir reports
```

Restart the backend (or replace `ml/artifacts/pingnet.onnx` + `ml/artifacts/prototypes.npz`) and Phase 4 loads the updated artifacts automatically.

## Verification
```bash
# Backend (21 tests: DSP, NeuroKit2, noise immunity, stereo Doppler, ONNX parity/latency/WS)
backend/.venv/bin/pytest -v backend/tests

# ML (8 tests: shared tensor contract, splits, ONNX export, Option B, Colab notebook compile)
ml/.venv/bin/pytest -v ml/tests

# Frontend (typecheck, 20 unit tests & production build)
cd web && npx tsc --noEmit && npm test && npm run build
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
