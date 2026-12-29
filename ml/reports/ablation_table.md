# Ping Phase 3 — Ablation Table

- **Dataset:** `768` stereo CW-Doppler + FMCW clips (`room_hall_loud, room_lab_balanced, room_studio`)
- **Model:** `PingNet` (`60,594` params, ONNX parity `max_abs_diff = 3.81e-06`)
- **ONNX CPU Latency:** `p50 = 0.52 ms`, `p95 = 0.80 ms`

| Method | Within-Room F1 | LOUO F1 | LORO F1 | Quiet / Balanced / Loud | Loud Idle FPR | Depth MAE | ONNX p95 |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 28.7% | 27.7% | 22.2% | 52.2 / 11.6 / 2.8 | 0.0% | 11.35 cm | — |
| LightGBM Tabular Baseline | 100.0% | 99.9% | 95.0% | 93.3 / 100.0 / 91.7 | 0.0% | — | — |
| PingNet (Raw) | 97.4% | 99.0% | 78.7% | 38.1 / 97.9 / 100.0 | 0.0% | 5.29 cm | 0.80 ms |
| PingNet + Stage 1a (Room Norm) | 97.4% | 99.0% | 54.4% | 3.6 / 95.8 / 63.7 | 0.0% | 5.29 cm | 0.80 ms |
| PingNet + Stage 1b (Room Norm + AdaBN) | 97.4% | 99.0% | 97.2% | 99.2 / 98.7 / 93.8 | 0.0% | 5.29 cm | 0.80 ms |
| PingNet + Stage 1c (Room Norm + Tent/FiLM) | 97.4% | 99.0% | 98.5% | 97.5 / 97.9 / 100.0 | 0.0% | 5.29 cm | 0.80 ms |
| PingNet + Stage 1 & 2 (5s Room Adaptation) | 97.4% | 99.0% | 99.3% | 99.2 / 98.7 / 100.0 | 0.0% | 5.29 cm | 0.80 ms |
