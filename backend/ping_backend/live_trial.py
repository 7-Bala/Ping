"""Prompt a fresh, camera-free trial. Store only decisions, never audio or clips."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import time
from tempfile import TemporaryDirectory

import numpy as np

from .config import SonarConfig
from .model_registry import active, write
from .server import PingPipelineRuntime

CORE = ("push", "pull", "wave", "double_tap")


def schedule(reps, idle_seconds, seed):
    rng = random.Random(seed)
    prompts = [("idle", idle_seconds, "Stay still")]
    for _ in range(reps):
        order = list(CORE)
        rng.shuffle(order)
        prompts.extend(
            (label, 4, label.replace("_", " ").title() + " once, then rest")
            for label in order
        )
    if reps:
        prompts.extend(
            [
                ("idle", 12, "Type normally"),
                ("idle", 12, "Shift in your chair without gesturing"),
            ]
        )
    return prompts


def summarize(rows):
    seconds = sum(row["seconds"] for row in rows if row["expected"] == "idle")
    idle_hits = sum(len(row["events"]) for row in rows if row["expected"] == "idle")
    accuracy = {}
    for name in CORE:
        attempts = [row for row in rows if row["expected"] == name]
        if attempts:
            accuracy[name] = sum(row["events"] == [name] for row in attempts) / len(
                attempts
            )
    return dict(
        idle_seconds=seconds,
        idle_hits=idle_hits,
        events_per_hour=3600 * idle_hits / seconds if seconds else None,
        exact_trial_accuracy=accuracy,
    )


def run(args):
    root = Path(__file__).resolve().parents[2] / "ml"
    version = active(root)
    started = datetime.now(timezone.utc)
    seed = int(started.timestamp() * 1000)
    prompts = schedule(args.reps, args.idle_seconds, seed)
    rows = []
    latency = []
    with TemporaryDirectory() as tmp:
        cfg = SonarConfig(
            mock_audio=False,
            recordings_dir=tmp,
            live_room_profile_path=str(Path(tmp) / "profile.npz"),
        )
        runtime = PingPipelineRuntime(cfg)
        clf = runtime.onnx_classifier
        if not clf or not clf.available or runtime.classifier is not clf:
            raise RuntimeError("No active ONNX classifier")
        print("Calibrating. Stay still until the first prompt.", flush=True)
        runtime.spu.start()
        try:
            runtime.engine.start()
            start = time.monotonic()
            last = "idle"
            for label, duration, cue in prompts:
                begin = None
                events = []
                count = 0
                while True:
                    raw = runtime.engine.read_next_raw(0.2)
                    now = time.monotonic()
                    if now - start > 45 + sum(p[1] for p in prompts):
                        raise TimeoutError("No reliable audio stream")
                    if raw is None:
                        continue
                    frame = runtime._step_once(raw)
                    if (
                        frame.calibrating
                        or not runtime.engine.calibrated
                        or len(clf._dop_l_buf) < 40
                    ):
                        if begin is not None:
                            raise RuntimeError("Calibration interrupted")
                        continue
                    if begin is None:
                        begin = now
                        print(f"{cue} ({duration}s)", flush=True)
                    count += 1
                    latency.append(frame.latencyMs)
                    if frame.gesture != "idle" and frame.gesture != last:
                        events.append(frame.gesture)
                    last = frame.gesture
                    if now - begin >= duration:
                        break
                if count < duration * 23:
                    raise RuntimeError("Too many missing audio frames")
                rows.append(
                    dict(
                        expected=label,
                        prompt=cue,
                        events=events,
                        seconds=now - begin,
                        frames=count,
                    )
                )
        finally:
            runtime.engine.stop()
            runtime.spu.stop()
    if version != active(root):
        raise RuntimeError("Model changed during the trial")
    summary = summarize(rows)
    summary["p95_ms"] = float(np.percentile(latency, 95))
    path = root / "runs" / "trials" / f"{seed}.json"
    write(
        path,
        dict(
            timestamp=started.isoformat(),
            room=args.room,
            participant=args.participant,
            model=version.name,
            summary=summary,
            rows=rows,
        ),
    )
    print(summary, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", required=True)
    parser.add_argument("--participant", required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--idle-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.reps < 0 or args.idle_seconds < 1:
        parser.error("Use nonnegative reps and positive Idle time")
    run(args)
