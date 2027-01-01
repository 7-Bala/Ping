# Phase 11 development comparison

Flag source: 2027-01-01T12:23:46Z. Run from the project root with `PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.phase11_review`.

Three fast heads only (Physics, MiniROCKET and DTW). Fixed weights and hyperparameters. Each split fits its own activity gate, scaling, temperature and abstention thresholds. No deployed neural weights or report flags enter fitting. Scores are after abstention. Core F1 compares identical examples of the four practice gestures plus Idle. Unknown hits count excluded gestures accepted as any active gesture. Vetoes count known active clips switched from an active prediction to Idle. Last four columns are recalls. Hard negatives are a subset of Idle. The explicit Idle comparison keeps test and validation partitions identical, excludes deliberate Idle from validation and varies its inclusion in training only. Adjacent windows are correlated.

## 250 clips · all eligible

| Training | Known F1 | Core F1 | Idle hits | Hard hits | Unknown hits | Vetoes | Push | Double Tap | Wave | Pull |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 gestures | 73.5% | 73.5% | 5/67 | 4/40 | 12/47 | 11/136 | 24/30 | 27/30 | 16/38 | 23/38 |
| 5 gestures | 73.1% | 70.1% | 5/67 | 4/40 | 9/37 | 18/146 | 25/30 | 27/30 | 10/38 | 23/38 |
| 6 gestures | 60.9% | 70.3% | 6/67 | 5/40 | 9/17 | 28/166 | 25/30 | 27/30 | 12/38 | 21/38 |
| 7 gestures | 56.1% | 70.2% | 5/67 | 4/40 | — | 30/183 | 25/30 | 25/30 | 17/38 | 15/38 |
| 7 gestures without explicit Idle (0/8 quiet hits) | 55.8% | 69.6% | 5/67 | 4/40 | — | 27/183 | 24/30 | 25/30 | 17/38 | 15/38 |
| 7 gestures with explicit Idle (0/8 quiet hits) | 56.1% | 70.2% | 5/67 | 4/40 | — | 30/183 | 25/30 | 25/30 | 17/38 | 15/38 |
| Test room1, +0 | 54.8% | 54.8% | 2/28 | 2/20 | — | 24/72 | 9/18 | 15/18 | 1/18 | 10/18 |
| Test room1, +8 | 52.7% | 52.7% | 3/28 | 3/20 | — | 26/72 | 6/18 | 16/18 | 1/18 | 11/18 |
| Test room_viva, +0 | 49.7% | 49.7% | 1/39 | 1/20 | 4/47 | 4/48 | 6/8 | 5/8 | 1/16 | 1/16 |
| Test room_viva, +8 | 65.5% | 65.5% | 3/39 | 2/20 | 13/47 | 6/48 | 7/8 | 8/8 | 6/16 | 2/16 |

Room rows use the other room for fitting and calibration. Both arms reserve the first two target examples per core gesture. +8 refits with those eight labels. This is a support experiment, not live Room Lock. No target Idle labels enter fitting. Rooms differ in collection methods and negative coverage.

## 172 clips · capped

| Training | Known F1 | Core F1 | Idle hits | Hard hits | Unknown hits | Vetoes | Push | Double Tap | Wave | Pull |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 gestures | 72.2% | 72.2% | 2/25 | 2/11 | 11/47 | 5/100 | 21/25 | 24/25 | 10/25 | 14/25 |
| 5 gestures | 76.7% | 73.0% | 3/25 | 2/11 | 11/37 | 4/110 | 21/25 | 24/25 | 11/25 | 14/25 |
| 6 gestures | 60.9% | 69.6% | 3/25 | 2/11 | 8/17 | 19/130 | 19/25 | 24/25 | 10/25 | 13/25 |
| 7 gestures | 64.0% | 72.3% | 3/25 | 2/11 | — | 17/147 | 21/25 | 23/25 | 11/25 | 13/25 |

## Review queue

Flagged errors are model disagreements, not confirmed bad labels. SNR is the lower channel in dB. Scale change is the recorded ending minus starting palm scale. Positive suggests Push and negative suggests Pull. Flat tail counts trailing frames with zero stored velocity.

| Clip | Label → prediction | Source | SNR | Scale change | Flat tail | Checks |
|---|---|---|---:|---:|---:|---|
| room1_bala_dirsn_pull_018_1798804953679 | pull → push | directed_sonar_match | 51.3 | +0.100 | 19 | sonar-triggered, opposite scale direction |
| room1_bala_dir90_wave_013_1798804803165 | wave → pull | directed_live_90 | 45.3 | +0.040 | 19 | review |
| room1_bala_dir90_wave_003_1798804681286 | wave → push | directed_live_90 | 54.1 | -0.282 | 19 | review |
| room_viva_bala_pull_015_1798713982412 | pull → orbit | studio | 58.7 | -0.150 | 0 | review |
| room_viva_bala_fb_wave_024_1798786924241 | wave → orbit | live_feedback | 0.0 | — | — | SNR unavailable or zero |
| room1_bala_dirsn_pull_012_1798804873541 | pull → wave | directed_sonar_match | 54.0 | -0.009 | 19 | sonar-triggered |
| room1_bala_dir90_pull_019_1798804961814 | pull → double_tap | directed_live_90 | 55.2 | -0.136 | 19 | review |
| room_viva_bala_fb_orbit_017_1798791842255 | orbit → pull | live_feedback | 49.0 | — | — | review |
| room1_bala_dir90_push_011_1798804818763 | push → pull | directed_live_90 | 50.6 | +0.148 | 19 | review |
| room_viva_bala_orbit_005_1798644925150 | orbit → swipe | studio | 55.9 | — | — | review |
| room_viva_bala_pull_001_1798645221888 | pull → idle | studio | 43.8 | — | — | review |
| room_viva_bala_wave_021_1798713920291 | wave → idle | studio | 63.1 | -0.072 | 0 | review |
| room_viva_bala_orbit_009_1798644938552 | orbit → wave | studio | 50.4 | — | — | review |
| room1_bala_dir90_wave_008_1798804727423 | wave → double_tap | directed_live_90 | 53.5 | +0.027 | 19 | review |
| room_viva_bala_idle_010_1798648000516 | idle → hold | studio | 45.0 | — | — | review |
