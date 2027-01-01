# Offline development checks

250 unique eligible clips. 147 flagged for review. Local review list in `ml/runs/research/b5f40b0c8131deba2bac1ee31fff/review.json`. No labels changed.

## Group holdouts

Core plus Idle, physics logistic baseline, F1 over represented test classes. Sessions inferred from ten-minute gaps. No sealed data.

- room room1 · 95 train, 108 test, 5/5 classes, F1 56.3%
- room room_viva · 108 train, 95 test, 5/5 classes, F1 57.3%
- day 2026-12-30 · 123 train, 80 test, 5/5 classes, F1 61.0%
- day 2026-12-31 · 189 train, 14 test, 4/5 classes, F1 37.2%
- day 2027-01-01 · 94 train, 109 test, 5/5 classes, F1 53.1%
- session 0 · 149 train, 54 test, 5/5 classes, F1 62.3%
- session 1 · 177 train, 26 test, 2/5 classes, F1 94.9%
- session 2 · 193 train, 10 test, 2/5 classes, F1 10.0%
- session 3 · 199 train, 4 test, 3/5 classes, F1 55.6%
- session 4 · 202 train, 1 test, 1/5 classes, F1 0.0%
- session 5 · 181 train, 22 test, 2/5 classes, F1 20.0%
- session 6 · 200 train, 3 test, 3/5 classes, F1 66.7%
- session 7 · 128 train, 75 test, 4/5 classes, F1 59.9%
- session 8 · 195 train, 8 test, 1/5 classes, F1 100.0%
- user unavailable with one group

## Temporal experiments

Five outer folds with inner validation for stopping and abstention. Mean probabilities across seeds 17, 42 and 73. Latency is worst single-network CPU p95, excluding preprocessing. RobuCIR alternates original and augmented trajectories. Camera adds an auxiliary loss on visible hands. Guided adds matched time stretch to sonar and camera. All three use the dual architecture. Masked uses reconstruction pretraining. Student uses dual teacher soft labels.

| Model | Raw F1 | Gated F1 | Idle hits | Hard hits | Brier | ms |
|---|---|---|---|---|---|---|
| single | 60.7% | 53.8% | 10/67 | 9/40 | 0.505 | 0.281 |
| dual | 60.9% | 56.8% | 13/67 | 11/40 | 0.481 | 0.320 |
| masked | 60.1% | 56.0% | 14/67 | 11/40 | 0.508 | 0.452 |
| guided | 60.5% | 57.0% | 12/67 | 11/40 | 0.488 | 0.392 |
| student | 61.8% | 54.1% | 11/67 | 9/40 | 0.490 | 0.208 |
| robucir | 62.7% | 59.0% | 12/67 | 10/40 | 0.476 | 0.852 |
| camera | 60.2% | 56.5% | 14/67 | 12/40 | 0.479 | 0.594 |

## Review order

Single-network out-of-fold miss rate. Review existing uncertain clips before requesting repetitions.

- wave · 76.3%
- pull · 42.1%
- push · 20.0%
- double_tap · 10.0%
