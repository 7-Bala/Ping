# Ping Phase 9 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `168` real clips (`room_viva`, user `bala`, `17` hard negatives under `idle`, `56` w/ vision kinematics, `136` clutter snippets)
- **Mode:** `Deep Optimize (3-seed EMA + tuned Physics/ROCKET + Conformal)` (`60` ep, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet` (`191,490` params, ONNX parity `max_abs_diff = 7.15e-07`) + `MiniROCKET/Ridge (α=625)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (C=0.15)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `True`)
- **Conformal Abstention (`α=0.06`):** LOFO Macro-F1 `61.8%`, Idle FPR `24.0%`, Hard-Neg FPR `29.4%`
- **Hybrid Bundle:** `44,630` bytes | **CPU Latency:** `p50 = 2.41 ms`, `p95 = 2.53 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 3.3% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 70.0% | 32.0% | 35.3% | Pending Room 2 | — |
| Physics v2 (66-d Carrier-Suppressed) | 71.2% | 52.0% | 58.8% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 67.2% | 48.0% | 52.9% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 54.5% | 64.0% | 70.6% | Pending Room 2 | 2.53 ms |
| PingNet Hybrid (Phase 9: 5-Head + Gate) | 71.9% | 36.0% | 41.2% | Pending Room 2 | 2.53 ms |
| PingNet Hybrid + Conformal Abstention | 61.8% | 24.0% | 29.4% | Pending Room 2 | 2.53 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 58.2% | 57.1% | 86.7% | 76.9% | 58.8% | 76.9% | 81.5% | 79.1% |
