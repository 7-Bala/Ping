# Ping Phase 10 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `138` Gold-tier real clips (`room_viva`, user `bala`, excluded `82` shadow + `13` low-quality + `0` quarantined, `4` hard negatives under `idle`, `18` w/ vision kinematics, `136` clutter snippets)
- **Mode:** `Deep Optimize (3-seed Multi-Scale SupCon EMA + SNR-Inv Physics + Conformal)` (`60` ep, avg `591.9 ms/ep` on `mps`, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet MS-SupCon` (`290,466` params, ONNX parity `max_abs_diff = 7.15e-07`) + `MiniROCKET/Ridge (α=175)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (v3_snr_inv_72, C=0.15)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `False`)
- **Conformal Abstention (`α=0.06`):** LOFO Macro-F1 `76.0%`, Idle FPR `4.0%`, Hard-Neg FPR `0.0%`
- **Diagnostics:** Feature cache `hits=0/misses=138` (`384.2 ms`), Suspect OOF clips flagged `14` (non-destructive)
- **Hybrid Bundle:** `43,762` bytes | **CPU Latency:** `p50 = 2.49 ms`, `p95 = 2.60 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 3.9% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 71.5% | 12.0% | 25.0% | Pending Room 2 | — |
| Physics v2 (72-d SNR-Invariant) | 72.5% | 16.0% | 25.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 77.9% | 20.0% | 25.0% | Pending Room 2 | — |
| PingNet (Multi-Scale SupCon) | 61.3% | 36.0% | 75.0% | Pending Room 2 | 2.60 ms |
| PingNet Hybrid (Phase 10: 5-Head + Gate) | 81.5% | 24.0% | 25.0% | Pending Room 2 | 2.60 ms |
| PingNet Hybrid + Conformal Abstention | 76.0% | 4.0% | 0.0% | Pending Room 2 | 2.60 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 86.4% | 73.7% | 90.9% | 85.7% | 80.0% | 87.0% | 79.0% | 69.2% |
