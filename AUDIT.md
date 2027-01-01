# Ping reliability audit

Baseline `d1508f1`. This pass covered recording integrity, ML dataset selection, camera lifecycle and live telemetry. Static checks covered Python sources and tests, TypeScript and the development shell script. The Colab notebook, external datasets, optional sensor hardware and live seven-gesture accuracy were outside runtime verification.

## Findings and fixes

| Priority | Failure | Change |
| --- | --- | --- |
| High | The CLI wrote 11 values under Studio's 19-column header. New recordings could be counted as legacy and excluded from training. | Both writers now share a schema and stamp new clips with the engine version. Historical clips remain unchanged. |
| High | Concurrent manifest edits could lose rows. Undo removed a clip before committing the new CSV. | Serialize updates across Mac processes and replace the CSV atomically. Undo now archives the file in `ml/recordings/.undone/` after removing the row. The archive retains audio and consumes disk space. |
| High | A nonexistent engine selection could silently train on every engine. | Reject empty matches. Untagged rows belong to `phase5_legacy`. |
| High | Unreadable quarantine lists could silently reintroduce excluded examples. | Accept the two known formats, stop on invalid data and serialize updates. |
| High | Sending telemetry awaited each browser inside the DSP loop. | Give each connection one pending frame. A slow browser may skip intermediate telemetry. |
| High | A MediaPipe or playback failure after camera permission left the stream active. | Release the tracks and reset hand state on failure. Ignore errors from cancelled sessions. |

## Remaining risks

A recording file and its CSV row still require separate filesystem operations. A crash between the two can leave an unindexed file. Atomic updates rewrite the manifest on each save, so benchmark again if the dataset grows substantially. The deployment model and reports also span multiple files. A future deployment should publish them as a versioned set after validation.

The Hold sensitivity tradeoff documented in the README remains open. No model weights, thresholds or user recordings were changed in this pass.
