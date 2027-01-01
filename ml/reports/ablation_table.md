# Ping Phase 10.1 — Real MacBook Air Hybrid Evaluation Table

- **Dataset:** `130` Gold-tier real clips (`room1, room_viva`, user `bala`, excluded `82` shadow + `13` low-quality + `14` quarantined, `4` hard negatives under `idle`, `20` w/ vision kinematics, `144` clutter snippets)
- **Mode:** `Deep Optimize (3-seed Multi-Scale SupCon EMA + SNR-Inv Physics + Conformal)` (`60` ep, avg `603.2 ms/ep` on `mps`, RobuCIR `12×` strictly inside train folds)
- **Hybrid:** `PingNet MS-SupCon` (`290,466` params, ONNX parity `max_abs_diff = 3.81e-06`) + `MiniROCKET/Ridge (α=250)` + `DTW (band=4)` + `Prototypes` + `Physics v2 (v3_snr_inv_72, C=0.15)` (`weights = 0.16/0.22/0.08/0.08/0.46`, Stage-1 gate `True`)
- **Conformal Abstention (`α=0.06`):** fold-local Macro-F1 `68.7%`, Idle FPR `0.0%`, Hard-Neg FPR `0.0%`
- **Diagnostics:** Feature cache `hits=130/misses=0` (`50.1 ms`), Suspect OOF clips flagged `10` (non-destructive)
- **Hybrid Bundle:** `46,034` bytes | **CPU Latency:** `p50 = 2.48 ms`, `p95 = 2.51 ms`
- **Cross-Room / Depth:** LORO = `Pending Room 2` · LOUO = `Pending User 2` · Depth MAE = `N/A (real unmeasured)`

| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |
| --- | ---: | ---: | ---: | :---: | ---: |
| DSP Kinematic Baseline (Phase 2.6) | 4.1% | 0.0% | 0.0% | Pending Room 2 | — |
| LightGBM Kinematic Baseline (72-d) | 71.2% | 16.0% | 0.0% | Pending Room 2 | — |
| Physics v2 (72-d SNR-Invariant) | 76.6% | 16.0% | 25.0% | Pending Room 2 | — |
| MiniROCKET + Ridge (RobuCIR 12×) | 75.8% | 24.0% | 0.0% | Pending Room 2 | — |
| PingNet (Multi-Scale SupCon) | 61.3% | 28.0% | 75.0% | Pending Room 2 | 2.51 ms |
| PingNet Hybrid (Phase 10: 5-Head + Gate) | 81.9% | 8.0% | 0.0% | Pending Room 2 | 2.51 ms |
| PingNet Hybrid + Conformal Abstention | 68.7% | 0.0% | 0.0% | Pending Room 2 | 2.51 ms |

### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)

| Gesture | Idle | Wave | Push | Pull | Hold | Double Tap | Orbit | Swipe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 83.6% | 76.5% | 100.0% | 78.8% | 84.2% | 95.2% | 62.5% | 74.1% |
