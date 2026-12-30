# Ping Phase 8 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `110` real clips (`room_viva`, user `bala`, `20` hard negatives under `idle`)
- **Augmentation:** Class-aware RobuCIR physics-preserving augmentation (`12×` strictly inside each training fold)
- **Hybrid:** `PingNet` (`60,594` params, ONNX parity `max_abs_diff = 1.19e-06`) + `MiniROCKET/Ridge` + `DTW (band=4)` + `Prototypes` + `Physics v2` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `False`)
- **Hybrid Bundle:** `42,394` bytes | **CPU Latency:** `p50 = 1.81 ms`, `p95 = 2.10 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 6.8% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 59.4% | 17.5% | 30.0% | Pending Room 2 | — |
| Physics v2 (66-d Carrier-Suppressed) | 73.4% | 15.0% | 25.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 73.3% | 25.0% | 35.0% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 69.2% | 32.5% | 45.0% | Pending Room 2 | 2.10 ms |
| PingNet Hybrid (Phase 8: 5-Head + Gate) | 76.8% | 22.5% | 35.0% | Pending Room 2 | 2.10 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 82.7% | 72.7% | 85.7% | 84.2% | 57.1% | 90.0% | 60.0% | 81.8% |
