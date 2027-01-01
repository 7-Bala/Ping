# Ping Phase 10.1 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `172` Gold-tier real clips (`room1, room_viva`, user `bala`, excluded `82` shadow + `13` low-quality + `14` quarantined, `4` hard negatives under `idle`, `91` w/ vision kinematics, `144` clutter snippets)
- **Mode:** `Deep Optimize (3-seed Multi-Scale SupCon EMA + SNR-Inv Physics + Conformal)` (`60` ep, avg `771.9 ms/ep` on `mps`, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet MS-SupCon` (`290,466` params, ONNX parity `max_abs_diff = 7.15e-07`) + `MiniROCKET/Ridge (α=450)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (v3_snr_inv_72, C=0.15)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `True`)
- **Conformal Abstention (`α=0.06`):** fold-local Macro-F1 `65.2%`, Idle FPR `0.0%`, Hard-Neg FPR `0.0%`
- **Diagnostics:** Feature cache `hits=94/misses=78` (`246.7 ms`), Suspect OOF clips flagged `15` (non-destructive)
- **Hybrid Bundle:** `45,672` bytes | **CPU Latency:** `p50 = 1.81 ms`, `p95 = 1.86 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 3.5% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 65.6% | 16.0% | 25.0% | Pending Room 2 | — |
| Physics v2 (72-d SNR-Invariant) | 74.6% | 12.0% | 25.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 70.3% | 20.0% | 0.0% | Pending Room 2 | — |
| PingNet (Multi-Scale SupCon) | 68.3% | 36.0% | 100.0% | Pending Room 2 | 1.86 ms |
| PingNet Hybrid (Phase 10: 5-Head + Gate) | 74.5% | 12.0% | 25.0% | Pending Room 2 | 1.86 ms |
| PingNet Hybrid + Conformal Abstention | 65.2% | 0.0% | 0.0% | Pending Room 2 | 1.86 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 73.3% | 60.9% | 82.3% | 54.5% | 79.0% | 94.1% | 64.5% | 87.0% |
