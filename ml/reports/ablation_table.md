# Ping Phase 9 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `137` Gold-tier real clips (`room_viva`, user `bala`, excluded `82` shadow + `13` low-quality, `4` hard negatives under `idle`, `18` w/ vision kinematics, `136` clutter snippets)
- **Mode:** `Deep Optimize (3-seed EMA + tuned Physics/ROCKET + Conformal)` (`60` ep, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet` (`191,490` params, ONNX parity `max_abs_diff = 3.81e-06`) + `MiniROCKET/Ridge (α=350)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (C=0.35)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `False`)
- **Conformal Abstention (`α=0.06`):** LOFO Macro-F1 `75.2%`, Idle FPR `8.0%`, Hard-Neg FPR `0.0%`
- **Hybrid Bundle:** `43,270` bytes | **CPU Latency:** `p50 = 2.41 ms`, `p95 = 2.51 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 3.9% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 68.4% | 16.0% | 25.0% | Pending Room 2 | — |
| Physics v2 (66-d Carrier-Suppressed) | 73.4% | 16.0% | 50.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 75.9% | 20.0% | 25.0% | Pending Room 2 | — |
| PingNet (Pretrained + RobuCIR) | 50.5% | 36.0% | 75.0% | Pending Room 2 | 2.51 ms |
| PingNet Hybrid (Phase 9: 5-Head + Gate) | 78.5% | 20.0% | 25.0% | Pending Room 2 | 2.51 ms |
| PingNet Hybrid + Conformal Abstention | 75.2% | 8.0% | 0.0% | Pending Room 2 | 2.51 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 85.1% | 70.3% | 83.3% | 70.6% | 78.3% | 90.9% | 75.7% | 74.1% |
