# Collection replay

Core gestures and Idle. Start with the opposite room and reveal target labels in batches of four. Stop after two batches without a validation F1 gain above one percentage point or at 24 labels. Target validation and test samples never enter the pool. Mean of ten paired random splits, with overlapping recordings. This estimates label review cost, not live repetition counts.

| Target | Selection | Mean labels | Initial F1 | Final F1 | Final Idle hit rate |
|---|---|---|---|---|---|
| room1 | random | 14.8 | 55.7% | 60.2% | 39.0% |
| room1 | uncertainty + novelty | 16.4 | 55.7% | 64.1% | 27.0% |
| room_viva | random | 15.6 | 55.8% | 65.2% | 12.3% |
| room_viva | uncertainty + novelty | 12.0 | 55.8% | 60.0% | 11.5% |
