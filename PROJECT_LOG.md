# Ping project log

**Latest · T21 · Waiting for Bala · 2027-01-02**

The updated runtime keeps the previous model. The deep candidate missed the accuracy and Idle targets. Independent human testing remains open.

# YOUR ACTION REQUIRED

Reply to resume, defer or cancel independent live validation. To resume in another room, double-click [check-ping.command](scripts/check-ping.command). Follow the prompts once yourself and once with a second person using different aliases. Reply when done, or say if a second person is unavailable. No repeat of the 80 gestures or eight Idle recordings is requested.

**Next recommendation** — Review the independent results before any additional collection. Verify real-hand Studio cues and Pause, then rehearse the viva.

## Current decisions

- Practice focuses on **Push, Double Tap, Wave and Pull**. Bala reports these work well. The Studio queue is limited to four. Coach mode covers all seven and Idle. The deployed classifier and retraining still cover all seven gestures plus Idle.
- Prioritize accuracy over training speed. Minimize new recording work. No bulk collection commitment.
- Stop project servers after use. Colab MCP is optional for heavy training.
- Keep the demo camera-free, use the camera only for Studio verification, and preserve original recordings. Keep PyTorch in the ML environment.
- [README](README.md) · [Reliability audit](AUDIT.md) · [Evaluation table](ml/reports/ablation_table.md) · [Readiness report](ml/reports/studio_readiness.json)

## Task history

Newest first. T01–T05 summarize prior conversation and repository evidence. Commit IDs identify shipped work. Advice alone does not authorize implementation.

| ID | Bala’s request | Status | Result and evidence |
| --- | --- | --- | --- |
| T21 | Continue after the usage cap. | Waiting for Bala | 2027-01-02 · Picked up the verified, staged T20 changes for the pending Git sync. Independent live validation remains queued under R03, R09 and R14. |
| T20 | Complete remaining Ping work. | Waiting for Bala | 2027-01-01 · R03–R14, R16. Staged deployment, save recovery, strict recording checks, [model comparisons](ml/reports/research.md) and [Room Lock trial](ml/reports/room_trial.md). [Collection replay](ml/reports/collection_trial.md). [Deep candidate](ml/reports/t20_candidate.json) retained offline. Human tests pending. |
| T19 | What work remains? | Done | 2027-01-01 · Prioritized R10, R09 and R04. Real-hand coach checks and viva validation remain open. No new recording request. |
| T18 | Verify Idle, evaluate the model, add camera guidance for every gesture and stop unused servers. | Done | 2027-01-01 · R03/R04/R06. Eight distinct room1 windows, lower channel ≥55.9 dB. All eight now selected. [Matched comparison](ml/reports/phase11_review.md) found 0/8 quiet hits and 5/67 total Idle hits in both arms. Isolated Quick Refresh scored 71.84% three-head raw macro-F1 and 12% post-gate Idle FPR. Kept the current deployment. Local compute sufficed. 121 tests passed. Coach verified with synthetic landmarks, real-hand validation pending. |
| T17 | Add Idle to Studio for false triggers at rest. | Done | 2027-01-01 · R06. Bala confirmed 8/8. T18 verified the files and added camera checks for future Idle capture. |
| T16 | Execute the flagged-clip review and gesture comparison. Organize phases. | Done for first analysis · roadmap ongoing | 2027-01-01 · R02/R04/R07. [Results](ml/reports/phase11_review.md). Reviewed 15 flags. Excluded 11 duplicate Idle copies before splitting, leaving 242 unique examples. Fixed future motion-window alignment. All 119 tests passed. No user clips changed. |
| T15 | Bala confirmed 80/80 practice completion. | Done | Verified 20 directed recordings each for Push, Double Tap, Wave and Pull in room1. The saved report records 100 eligible room1 clips before balancing. No repeat requested. |
| T14 | Update Studio after training finishes. | Done | Restored the saved 172-clip report on idle and added Test model. Browser checks used simulated transitions and the real report. 37 tests, typecheck and build passed. No retraining. |
| T13 | Enlarge the training dashboard camera window. | Done | Responsive preview measured 823×460 and 942×560 at the two laptop sizes. Simulated video and overlay bounds matched on desktop and mobile. TypeScript, build and 37 tests passed. |
| T12 | Asked whether training is finished or still running without stopping anything (screenshot at `17:52:59` showed `Training...`), then asked when it is safe to stop the server. | Done | Confirmed via `GET /api/studio/retrain-status`, process check and artifact timestamps: **finished and hot-reloaded** at `2027-01-01T12:23:46Z` (`17:53:46 IST`, `914.8 s` elapsed), with `error: None` and no active writes under `ml/recordings` or `ml/artifacts` — safe to stop servers (`Ctrl+C`) whenever ready. Updated [pingnet.pt](ml/artifacts/pingnet.pt), [pingnet.onnx](ml/artifacts/pingnet.onnx), [hybrid_bundle.npz](ml/artifacts/hybrid_bundle.npz), [prototypes.npz](ml/artifacts/prototypes.npz), [ablation_table.md](ml/reports/ablation_table.md) and [studio_readiness.json](ml/reports/studio_readiness.json). Results: `172/253` balanced Gold clips (`max-per-class=25`), raw Hybrid 5-fold Macro-F1 `74.5%` (`12.0%` Idle FPR, `25.0%` Hard-Neg FPR), Conformal `65.2%` (`0.0%` Idle & Hard-Neg FPR), CPU `p95 = 1.86 ms`. Flagged `15` suspect OOF clips (`7` from `room1` directed capture, including `pull` and `wave`). Cross-room LORO remains pending Room 2. Related: R02, R04. |
| T11 | Shared screenshot of completed 80/80 Studio session (`room1`) and asked what to do next. | Done | Verified 80 directed clips in `ml/recordings/manifest.csv`: `push` 20 (6 vision-90%, 14 sonar-match, 17/20 matched, med L 52.5 / R 54.0 dB), `double_tap` 20 (1/19, 19/20 matched, L 51.5 / R 54.8 dB), `wave` 20 (16/4, 7/20 matched, L 53.5 / R 53.8 dB), `pull` 20 (7/13, 14/20 matched, L 53.4 / R 53.9 dB). Camera is off. Recommended clicking **Refresh** or **Deep train**, then **← Back to demo** to test live. Related: R03, R04. |
| T10 | Asked how to start the server. | Done | Provided `./scripts/dev.sh` (live and `--mock`), separate backend/frontend commands, URLs and macOS audio prerequisites from [scripts/dev.sh](scripts/dev.sh) and [README.md](README.md). Follow-up gave a single copy-pasteable command with `cd /Users/bala/Documents/Ping` and no `#` comments for interactive zsh. Servers remain stopped. |
| T09 | Stop the servers. | Done | Verified no listeners on ports 5173 and 8000. |
| T08 | Repeat unanswered action requests and wait before advancing. Record Orbit feedback. | Done | Updated AGENTS.md. Bala reports Orbit now triggers promptly when recognized. Accuracy remains unverified. No model or practice queue changes. |
| T07 | Start the server and link directly to training from `/`. | Done | Live backend calibrated. Verified navigation to `/?studio=1` at 1280, 1440 and 390 px with zero camera calls. TypeScript, build and 37 web tests passed. Local changes only. |
| T06 | Keep a persistent task, recommendation and phase log. Make required actions prominent. | Done | Added this file, linked it from the README and set the update and attention rules in AGENTS.md. |
| T05 | Completely rebuild Studio around the four gestures that work well. | Done | R01 delivered in `6bbd71f`. On-demand camera, four progress rows, automatic advancement, calibration and training controls. 115 tests passed. Simulated final Push released the camera. Live idle p95 was 6.28 ms with zero flips over five seconds. Real-hand verification remains open under R03. |
| T04 | Find realistic alternatives to collecting 3,000 clips and consider dropping hard gestures. | Advice delivered | Proposed comparing gesture sets, targeted collection, few-shot adaptation and continuous capture. A possible 140 additional reps plus background recording was an estimate. T05 settled the practice set. R02 and R05–R08 remain proposals. |
| T03 | Recommend stricter training and maximum accuracy even if training is slower. | Advice delivered | Proposed phases 11–15, quality controls, independent evaluation, model promotion and research training. T04 replaced the large collection plan. No accuracy target has been certified. |
| T02 | Take ownership, audit Ping and fix critical bugs. | Done within documented scope | `1ba85d8` fixed six issues across manifests, Undo, filtering, quarantine, WebSockets and camera cleanup. 114 tests passed. See [audit scope and remaining risks](AUDIT.md). |
| T01 | Implement and verify the six Phase 10.1 fixes. | Done | `d1508f1` updated fusion, directed capture, cap handling, far-field gating, salvage and Studio feedback. 110 tests passed. Development results and Hold tradeoff below. |

## Recommendations

P0 = critical to trustworthy results. P1 = high value. P2 = optional experiment. Proposed work awaits assignment. Completed recommendations stay visible.

| ID | Priority | Phase | Recommendation | Status and completion evidence |
| --- | --- | --- | --- | --- |
| R01 | P1 | Studio | ~~Simplify practice to the four gestures Bala selected.~~ | Done · T05 · `6bbd71f`. The queue excludes other classes and stops at the four goals. |
| R02 | P0 | 11.1 | ~~Compare four, five, six and seven gestures on matched folds.~~ | Done · T16. [Three-head comparison](ml/reports/phase11_review.md). Four-gesture capped core F1 69.4% vs seven-gesture 70.6%. Four accepted 14/47 unknowns. Keep deployed model. Separate Hold deferred to R11. |
| R03 | P1 | Studio | Verify the redesigned capture flow with real hands. | Waiting for real hands · T20. Verify corrective cues, Pause and camera release on the revised build. |
| R04 | P0 | 11.0 | Introduce strict recording quality checks and independent labels. | Partial · T16–T20. Stereo deduplication, clipping, SNR, peak alignment, in-range hand and motion checks. [Local review queue](ml/reports/research.md) flags sonar-triggered and uncertain examples. Human label review remains open. |
| R05 | P1 | 11.0 | Request only informative repetitions. | Evaluated · T20. [Paired replay](ml/reports/collection_trial.md) stops on a validation plateau. Mixed results across rooms. Keep collection optional until a live trial supports new prompts. |
| R06 | P1 | 11.0 | Segment continuous practice and review background negatives. | Partial · T20. Movement requires a completed burst and stale Pull cannot retrigger. Prompted typing and chair checks await a human run. |
| R07 | P1 | 11.1 | ~~Evaluate adaptation with two examples per gesture in a new room.~~ | Done · T16/T20. [Room matcher comparison](ml/reports/room_trial.md) on disjoint target examples. F1 improved in both rooms, with more Idle hits in both. Keep adaptation manual. |
| R08 | P2 | 13.0 | ~~Extend physics-based augmentation and camera-to-sonar supervision.~~ | Done · T20. [Matched study](ml/reports/research.md) found gated F1 of 59.0% with RobuCIR, 56.5% with camera supervision and 57.0% with synchronized time stretch. None deployed. |
| R09 | P0 | 11.1 | Add independent session, day, room and user splits, a sealed test set and long idle runs. | Partial · T20. [Room, day and inferred session splits](ml/reports/research.md). One participant. A separate local trial keeps decisions outside training. Independent human sessions still needed. |
| R10 | P0 | 11.2 | ~~Version models and promote only verified improvements.~~ | Done · T20. [Registry](backend/ping_backend/model_registry.py) stages Studio candidates and checks fingerprints, matched folds, metrics and loadability. [Tests](backend/tests/test_deployment.py) cover rejection, failed reload and rollback. Different folds require rebaselining. |
| R11 | P1 | 12.0 | Evaluate sustained Hold separately from moving gestures. | Partial · T20. Removed shadow-only and range-only triggers. Tested stationary reflectors, unstable range, sustained evidence and release. Real palms and bystanders still need verification. |
| R12 | P1 | 12.1 | ~~Add resumable research training with nested validation, early stopping and multi-seed search.~~ | Done · T20. [Research runner](ml/ping_ml/research.py) resumes by fold and seed, tunes abstention on validation and stops on validation loss. [F1, calibration and latency](ml/reports/research.md). |
| R13 | P2 | 13.0 | ~~Compare temporal networks, multi-branch fusion, pretraining and distillation.~~ | Done · T20. [Single and dual temporal branches, reconstruction pretraining and distillation](ml/reports/research.md). No deployment. Excess Idle hits. |
| R14 | P1 | 14–15 | Validate the chosen model across rooms and people, then rehearse the viva. | Partial · T20. Browser checks passed. [Prompted test](scripts/check-ping.command) ready for a second person and new room before viva rehearsal. |
| R15 | P2 | Data | Collect 3,000–5,000+ examples up front. | Superseded · T04. Use R02 and R05 first. |
| R16 | P1 | Storage | ~~Recover clips left unindexed by interrupted saves.~~ | Done · T20. CLI and Studio journal pending saves. Simulated interruptions before and after indexing recovered exactly once. Audit of 505 manifest rows found no missing files or unindexed active clips. |

## Phase roadmap

Phase 11 was also described as **Data-Efficient Intelligence**. That name covers the proposed work below. The four-gesture Studio redesign did not complete the ML roadmap.

| Phase | Scope | Status |
| --- | --- | --- |
| 11.0 | Strict Gold capture and efficient collection | Partial foundation · R04–R06 |
| 11.1 | Gesture comparison, evaluation and adaptation | Comparisons done · R09 partial |
| 11.2 | Model registry, promotion gates and rollback | Implemented · R10 |
| 12.0 | Dedicated Hold and temporal validation | Synthetic checks passed · R11 live pending |
| 12.1 | Research training mode | Implemented · R12 |
| 13.0 | Architecture experiments and distillation | Experiments complete · R08, R13 |
| 14.0 | Multi-room and multi-user validation | Human trials pending · R14 |
| 15.0 | Performance and viva verification | Human trials pending · R14 |

### Earlier milestones

These shipped milestones come from Git history. They describe what was introduced at the time. Later work changed some features.

| Phase | Delivered | Git evidence |
| --- | --- | --- |
| 1 | Animated demo and sonar display | `561c1c7` |
| 2, 2.5, 2.6 | Live sonar, breathing, noise handling and stereo Doppler | `ce6f672`, `aa1bfa0`, `257e79d` |
| 3–5 | PingNet, ONNX inference, adaptation and real-data training | `640bfff`, `668cd86`, `72552bc` |
| 6, 6.5, 6.6 | Hybrid classifier, burst capture and Room Lock | `b22801f`, `1dc0b84`, `e81f505` |
| 7, 7.5, 7.6 | Camera coaching, disturbance checks and canvas guidance | `1b98f29`, `bc930a8`, `097ba3e` |
| 8 | Peak alignment and hybrid gating | `bcac049` |
| 9–9.4 | Fan suppression, feedback, room calibration, quality filtering and directed saves | `f2e7213`, `9a552e2`, `00e5cb2`, `64317d2`, `0400503` |
| 10, 10.1 | Multiscale training, quarantine, refresh, calibrated fusion and Studio fixes | `c6a330b`, `e358bea`, `d1508f1` |

## Evidence and goals

T01 used 130 of 175 eligible clips. Five-fold development macro-F1 was **81.86%** before abstention and **68.69%** afterward. Hold F1 fell from 84.21% to 26.09%. The stricter Hold rule followed inspection of the same data. Zero false positives among 25 Idle clips, including four hard negatives, needs independent confirmation. These scores cover seven gestures plus Idle.

T12 (Deep Optimize after `room1` 80/80) used 172 of 253 balanced Gold clips (`max-per-class=25`). Five-fold development macro-F1 was **74.5%** raw (`12.0%` Idle FPR, `25.0%` Hard-Neg FPR) and **65.2%** after conformal abstention (`0.0%` Idle FPR, `0.0%` Hard-Neg FPR), with CPU `p95 = 1.86 ms`. Fifteen suspect OOF clips were flagged (7 from `room1` directed saves), and Pull (`54.5%`) / Wave (`60.9%`) dropped most. Cross-room LORO and multi-user LOUO remain pending.

The original viva targets were ≥85% macro-F1, ≤4% Idle false positives after abstention, zero observed hard-negative false positives, full CPU inference p95 under 4 ms and live pipeline p95 under 10 ms. T03 proposed stretch goals of 95% raw, 90% after abstention and 90% cross-room macro-F1. Four-gesture development comparisons exist. Independent live accuracy remains unknown.

T20 used all eight room1 Idle windows in a new balanced set of 172 from 250 distinct eligible recordings. Three seeds × 60 epochs on the M4. Raw macro-F1 73.27%, gated 66.37%, Idle 2/25 including 1/11 hard negatives, hybrid p95 2.076 ms. T12 had different fold assignments and no room1 Idle, so the difference cannot establish an improvement. The active model is unchanged. Preview also retained it. Updated runtime ambient check over 300.04 seconds recorded 7,502 frames with zero gesture events and 3.88 ms p95. No participant labels or real-hand claims.

Final T20 checks passed sequentially. Backend 65, ML 33, web 40, TypeScript and production build. Earlier concurrent workloads exceeded latency limits. No limits were relaxed. At 1440×900 and 1280×800 the demo requested neither the camera nor Studio assets, and Studio opened without console errors. Final five-second live check recorded 126 frames, no flips and 6.05 ms p95. Project servers stopped.
