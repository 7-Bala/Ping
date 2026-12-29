# Ping

**Camera-less ultrasonic sonar for laptops** — senses 8 mid-air hand gestures, presence wake/sleep, hand proximity/velocity, and phase-synced contactless breathing using only a stock speaker and microphone, adapting to any room in 5 seconds.

## Architecture

- **`web/`** — Full-bleed React 19 + TypeScript + Vite stage featuring Microsoft Animated Fluent Emojis (vendored locally for 100% offline use), Apple Memoji studio radial gradients, spring-physics micro-choreography, and a hidden Raw Sonar Proof Drawer (`D`) + Dev Simulator (`H`).
- **`backend/`** — Python 3.13 + FastAPI + WebSocket (`ws://localhost:8000/ws/ping`) running a **Hybrid Stereo CW-Doppler + FMCW** acoustic engine at `48 kHz` (`40 ms` / `25 FPS`):
  - **Left speaker CW tone (`17.6 kHz`, exact 704 cycles/block)** and **Right speaker CW tone (`18.4 kHz`, exact 736 cycles/block)** — phase-continuous, unwindowed, 6× cleaner motion separation, unambiguous signed velocity, and Left-vs-Right lateral sensing for `swipe` and `orbit`.
  - **Shared FMCW range chirp (`18.95–20.15 kHz`)** — absolute `10–90 cm` depth, static `hold` detection, and 64-bin `sonarRow` waterfall.
  - **Guard-band noise monitor (`13.5–15.8 kHz`)** — stateful Butterworth SOS filtering, broadband clap blanking, adaptive `quiet` / `balanced` / `loud` environment modes, and **NeuroKit2** CW + FMCW contactless breathing fusion.
- **`ml/`** — Phase 3 Stereo CW-Doppler + FMCW ML pipeline: compact `PingNet` (`60,594` params, ONNX Runtime CPU `p95 = 0.44 ms` on MacBook Air M4), **Google Colab GPU (`colab-mcp`)** execution, **Option B (5-second cross-room adaptation)**, and reproducible evaluation reports ([ablation_table.md](ml/reports/ablation_table.md)).

## macOS Audio Setup (Critical)

Before running **live** ultrasonic sonar on macOS:
1. Open **Control Center → Mic Mode** and set it to **Standard** (Voice Isolation filters out 18–20 kHz!).
2. Keep laptop volume comfortably audible/mid-high (`50–75%`) so the speaker drives a clean 18–20 kHz chirp without clipping.
3. Grant microphone access to Terminal / your Python runner when prompted.

## Quick Start

### 1. Install dependencies
```bash
# Backend (Python 3.13)
uv venv --python 3.13 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt

# Frontend
cd web && npm install && cd ..
```

### 2. Run both backend & frontend
```bash
# Live ultrasonic sonar (speaker + mic)
./scripts/dev.sh

# Synthetic 48 kHz mock sonar (no hardware required)
./scripts/dev.sh --mock
```

Open `http://localhost:5173`. The top-left status dot turns **emerald** when live WebSocket telemetry is streaming (`ws://localhost:8000/ws/ping`). Press `C` (or click **Adapt Room**) for 5-second room calibration, `D` for the live Raw Sonar Proof Drawer, `H` for the local simulator bar, `T` to cycle Memoji gradients, and `F` for fullscreen stage mode.

### Standalone Commands
```bash
# Backend only (mock mode)
cd backend && .venv/bin/python -m ping_backend.main --port 8000 --mock

# Backend only (live CoreAudio)
cd backend && .venv/bin/python -m ping_backend.main --port 8000

# Frontend only (auto-fallback to simulator when backend is offline)
cd web && npm run dev

# Frontend pure offline simulator (skips WebSocket connection attempts)
# open http://localhost:5173/?sim=1
```

## Verification
```bash
# Backend tests (DSP range accuracy, NeuroKit2 breathing, classifier, FastAPI WS)
cd backend && .venv/bin/pytest -v

# Frontend typecheck, unit tests & production build
cd web && npx tsc --noEmit && npm test && npm run build

# ML tests (5-channel tensor contract, leakage-free splits, ONNX parity, adaptation, notebook)
cd ml && .venv/bin/pytest -v
```

## Phase 3 ML & Colab GPU Workflow

See [ml/COLAB_MCP.md](ml/COLAB_MCP.md) for `googlecolab/colab-mcp` setup and [ml/reports/ablation_table.md](ml/reports/ablation_table.md) for the full Within-Room / LOUO / LORO + 5s Room Adaptation benchmark.

```bash
# Install isolated ML environment (Python 3.13)
uv venv --python 3.13 ml/.venv
uv pip install --python ml/.venv/bin/python -r ml/requirements.txt

# Guided live MacBook Air recording (with hard negatives mapped to idle)
ml/.venv/bin/python -m ping_ml.record_dataset \
  --mode gesture --room bedroom_quiet --user bala --reps 20 --include-hard-negatives

# Train PingNet & export ONNX + prototypes bundle locally
cd ml && .venv/bin/python -m ping_ml.train --data-dir data_synthetic --out-dir artifacts

# Run full baseline + Option B ablation suite & regenerate charts
cd ml && .venv/bin/python -m ping_ml.evaluate --data-dir data_synthetic --artifacts-dir artifacts --reports-dir reports
```

## Emoji Attribution
Animated emoji assets under `web/public/emojis/` are vendored from Microsoft's **Animated Fluent Emojis** (`MIT License`). See [web/public/emojis/ATTRIBUTION.md](web/public/emojis/ATTRIBUTION.md).
