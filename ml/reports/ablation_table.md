# Ping Phase 10 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `130` Gold-tier real clips (`room1, room_viva`, user `bala`, excluded `82` shadow + `13` low-quality + `14` quarantined, `4` hard negatives under `idle`, `20` w/ vision kinematics, `144` clutter snippets)
- **Mode:** `Deep Optimize (3-seed Multi-Scale SupCon EMA + SNR-Inv Physics + Conformal)` (`60` ep, avg `608.7 ms/ep` on `mps`, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet MS-SupCon` (`290,466` params, ONNX parity `max_abs_diff = 3.81e-06`) + `MiniROCKET/Ridge (α=250)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (v3_snr_inv_72, C=0.35)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `True`)
- **Conformal Abstention (`α=0.06`):** LOFO Macro-F1 `76.3%`, Idle FPR `4.0%`, Hard-Neg FPR `0.0%`
- **Diagnostics:** Feature cache `hits=130/misses=0` (`49.3 ms`), Suspect OOF clips flagged `7` (non-destructive)
- **Hybrid Bundle:** `45,841` bytes | **CPU Latency:** `p50 = 2.52 ms`, `p95 = 2.71 ms`
- **Cross-Room / Depth:** LORO = `Computed` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 4.1% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 71.5% | 16.0% | 0.0% | Pending Room 2 | — |
| Physics v2 (72-d SNR-Invariant) | 84.9% | 12.0% | 0.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 85.0% | 20.0% | 0.0% | Pending Room 2 | — |
| PingNet (Multi-Scale SupCon) | 64.5% | 28.0% | 50.0% | Pending Room 2 | 2.71 ms |
| PingNet Hybrid (Phase 10: 5-Head + Gate) | 81.0% | 12.0% | 0.0% | Pending Room 2 | 2.71 ms |
| PingNet Hybrid + Conformal Abstention | 76.3% | 4.0% | 0.0% | Pending Room 2 | 2.71 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 80.0% | 92.3% | 100.0% | 75.0% | 72.2% | 95.2% | 62.1% | 71.4% |
