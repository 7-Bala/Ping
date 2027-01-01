# Room Lock development comparison

Mean across ten deterministic support draws per room. Same test clips in each pair. The source-only physics classifier sees no target data. The adapted arm adds two examples per core gesture to the live DTW and kinematic matcher using the standard low-shift blend. This isolates the matcher and excludes neural prototype updates and continuous gating. Overlapping draws are not independent trials.

| Target | Test per draw | Base F1 | Base Idle hits | Adapted F1 | Adapted Idle hits |
|---|---|---|---|---|---|
| room1 | 100 | 56.0% | 53.6% | 57.6% | 59.6% |
| room_viva | 87 | 57.1% | 7.7% | 64.1% | 28.7% |
