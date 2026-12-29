# Ping Phase 6 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `135` real clips (`room_loud`, user `bala`, `15` hard negatives under `idle`)
- **Augmentation:** RobuCIR zero-hand physics augmentation (`12×` strictly inside each training fold)
- **Hybrid:** `PingNet` (`60,594` params, ONNX parity `max_abs_diff = 3.81e-06`) + `MiniROCKET/Ridge` + `DTW (band=4)` + `Prototypes` (`weights = 0.25/0.50/0.10/0.15`)
- **Hybrid Bundle:** `38,861` bytes | **CPU Latency:** `p50 = 2.38 ms`, `p95 = 2.43 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 11.8% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 48.9% | 20.0% | 20.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 48.8% | 16.7% | 13.3% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 32.2% | 46.7% | 60.0% | Pending Room 2 | 2.43 ms |
| PingNet Hybrid (MiniROCKET + PingNet + DTW + Protos) | 51.3% | 20.0% | 20.0% | Pending Room 2 | 2.43 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 76.2% | 24.2% | 64.0% | 35.7% | 80.0% | 27.6% | 48.3% | 54.5% |
