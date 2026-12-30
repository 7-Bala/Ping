# Ping Phase 9 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `141` real clips (`room_viva`, user `bala`, `20` hard negatives under `idle`, `0` w/ vision kinematics, `0` clutter snippets)
- **Mode:** `Deep Optimize (3-seed EMA + tuned Physics/ROCKET + Conformal)` (`60` ep, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet` (`191,490` params, ONNX parity `max_abs_diff = 1.67e-06`) + `MiniROCKET/Ridge (α=100)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (C=0.15)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `True`)
- **Conformal Abstention (`α=0.06`):** LOFO Macro-F1 `60.0%`, Idle FPR `12.5%`, Hard-Neg FPR `25.0%`
- **Hybrid Bundle:** `44,655` bytes | **CPU Latency:** `p50 = 2.41 ms`, `p95 = 2.45 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 5.6% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 66.2% | 25.0% | 35.0% | Pending Room 2 | — |
| Physics v2 (66-d Carrier-Suppressed) | 71.6% | 25.0% | 50.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 67.1% | 40.0% | 50.0% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 63.0% | 52.5% | 75.0% | Pending Room 2 | 2.45 ms |
| PingNet Hybrid (Phase 9: 5-Head + Gate) | 71.7% | 15.0% | 30.0% | Pending Room 2 | 2.45 ms |
| PingNet Hybrid + Conformal Abstention | 60.0% | 12.5% | 25.0% | Pending Room 2 | 2.45 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 78.2% | 70.3% | 95.2% | 73.7% | 60.6% | 94.7% | 40.0% | 60.9% |
