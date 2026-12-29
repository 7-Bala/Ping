# Ping Phase 5 — Real MacBook Air Evaluation Table

- **Dataset:** `135` real clips (`room_loud`, user `bala`, `15` hard negatives under `idle`)
- **Model:** `PingNet` (`60,594` params, ONNX parity `max_abs_diff = 2.38e-07`, deployed `T = 0.581`)
- **Protocol:** Leakage-free **5-Fold Stratified CV** (stratified by `sublabel` so `hard_negative` is balanced across folds)
- **Cross-Room / Cross-User:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`
- **ONNX CPU Latency (cuda):** `p50 = 0.82 ms`, `p95 = 1.00 ms`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Depth MAE | ONNX p95 |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 11.8% | 0.0% | 0.0% | Pending Room 2 | N/A (real unmeasured) | — |
| LightGBM Tabular Baseline | 52.2% | 16.7% | 13.3% | Pending Room 2 | N/A (real unmeasured) | — |
| PingNet (Real-Trained) | 32.5% | 56.7% | 46.7% | Pending Room 2 | N/A (real unmeasured) | 1.00 ms |
| PingNet + Prototypes (Real-Trained) | 40.7% | 36.7% | 26.7% | Pending Room 2 | N/A (real unmeasured) | 1.00 ms |

### Per-Class Real Macro-F1 (PingNet Best OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 61.3% | 9.5% | 43.5% | 43.8% | 53.8% | 29.4% | 45.2% | 39.0% |
