"""Guided interactive MacBook Air dataset recorder built on live Phase 2.6 `SonarEngine`."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from . import PING_GESTURES
from .features import WINDOW_FRAMES
from ping_backend.config import SonarConfig
from ping_backend.sonar_engine import SonarEngine, SonarFrame

HARD_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "talking loudly",
    "hand clapping / snaps",
    "desk knocks",
    "keyboard typing",
    "chair shifting",
)


def _append_manifest(manifest_path: Path, row: dict[str, object]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not manifest_path.exists()
    fieldnames = [
        "path",
        "label",
        "sublabel",
        "room",
        "user",
        "active_environment",
        "ambient_noise_db",
        "hand_cm",
        "rep",
        "left_snr_db",
        "right_snr_db",
    ]
    with manifest_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _collect_frames(engine: SonarEngine, n_frames: int) -> tuple[list[SonarFrame], list[np.ndarray]]:
    frames: list[SonarFrame] = []
    raw_chunks: list[np.ndarray] = []
    while len(frames) < n_frames:
        rx = engine.read_next_raw(timeout=0.5)
        if rx is None:
            continue
        fr = engine.process_frame(rx)
        if fr.locked:
            frames.append(fr)
            raw_chunks.append(np.clip(rx * 32767.0, -32768, 32767).astype(np.int16))
    return frames, raw_chunks


def _run_calibration(engine: SonarEngine, duration_sec: float = 5.0) -> None:
    print(f"\n[Calibration] Stay still for {duration_sec:.1f}s to measure room floor...")
    # Warm up + lock direct path first
    while engine.direct_bin is None:
        rx = engine.read_next_raw(timeout=0.5)
        if rx is not None:
            engine.process_frame(rx)
    engine.start_calibration(duration_sec)
    last_print = 0.0
    while engine.calibrating:
        rx = engine.read_next_raw(timeout=0.5)
        if rx is None:
            continue
        fr = engine.process_frame(rx)
        now = time.monotonic()
        if now - last_print >= 0.5:
            last_print = now
            pct = int(round(fr.calibration_progress * 100))
            print(
                f"  calibrating {pct:3d}% | env={fr.active_environment} "
                f"L_SNR={fr.left_snr_db:.1f}dB R_SNR={fr.right_snr_db:.1f}dB "
                f"noise={fr.ambient_noise_db:.1f}dB"
            )
    print(
        f"[Calibration] Done! env={engine.active_environment} "
        f"L_SNR={engine.left_snr_db:.1f}dB R_SNR={engine.right_snr_db:.1f}dB\n"
    )


def record_gestures(
    room: str,
    user: str,
    reps: int,
    include_hard_negatives: bool,
    out_dir: Path,
    mock: bool = False,
    auto_pace: bool = False,
    classes: list[str] | None = None,
    dry_run: bool = False,
) -> int:
    selected = [g for g in (classes or list(PING_GESTURES)) if g in PING_GESTURES]
    if not selected:
        raise ValueError(f"No valid gestures in --classes; choose from {PING_GESTURES}")

    plan: list[tuple[str, str, str]] = []
    for g in selected:
        for _ in range(reps):
            plan.append((g, g, f"Perform '{g.upper()}'"))
    if include_hard_negatives:
        for hn in HARD_NEGATIVE_PROMPTS:
            for _ in range(max(2, reps // 4)):
                plan.append(("idle", "hard_negative", f"HARD NEGATIVE — {hn} (no hand gesture!)"))

    if dry_run:
        print(f"[DRY RUN] Would record {len(plan)} clips (classes={selected}, auto_pace={auto_pace}, room={room}, user={user})")
        for i, (lbl, sub, prompt) in enumerate(plan[:5]):
            print(f"  [{i + 1}/{len(plan)}] {lbl}/{sub}: {prompt}")
        return len(plan)

    cfg = SonarConfig(startup_calibration_sec=0.0, mock_audio=mock)
    engine = SonarEngine(cfg)
    engine.start()
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    saved = 0
    try:
        _run_calibration(engine, 5.0)
        print(f"Recording {len(plan)} clips into {out_dir} (room={room}, user={user}, auto_pace={auto_pace}).")
        if auto_pace:
            print("Hands-free mode active: NO Enter keypresses needed (zero desk-tap contamination)!\n")
        else:
            print("Controls after each clip: [Enter] keep | [r] redo | [q] quit\n")

        for idx, (label, sublabel, prompt) in enumerate(plan):
            while True:
                if auto_pace:
                    print(f"[{idx + 1}/{len(plan)}] {prompt} — get ready...")
                    time.sleep(0.9)
                else:
                    input(f"[{idx + 1}/{len(plan)}] {prompt} — press Enter when ready...")
                for c in (3, 2, 1):
                    print(f"  {c}...")
                    time.sleep(0.32 if auto_pace else 0.35)
                print("  REC ●")
                frames, raw_chunks = _collect_frames(engine, WINDOW_FRAMES)
                max_prom = float(np.max([max(f.doppler_ratio, float(np.max(f.fast_energy_z))) for f in frames]))
                peak_raw = float(np.max(np.abs(np.concatenate(raw_chunks)))) / 32767.0
                env_now = frames[-1].active_environment
                amb_db = float(np.median([f.ambient_noise_db for f in frames]))
                print(
                    f"  Captured {len(frames)} frames | env={env_now} noise={amb_db:.1f}dB "
                    f"L={frames[-1].left_snr_db:.1f}dB R={frames[-1].right_snr_db:.1f}dB "
                    f"prom={max_prom:.2f}x peak={peak_raw:.2f}"
                )
                if not auto_pace:
                    ans = input("  Keep? [Enter=yes, r=redo, q=quit]: ").strip().lower()
                    if ans == "r":
                        print("  Redoing clip...")
                        continue
                    if ans == "q":
                        return saved
                ts = int(time.time() * 1000)
                rel_path = f"clips/{room}_{user}_{sublabel}_{idx:03d}_{ts}.npz"
                np.savez_compressed(
                    out_dir / rel_path,
                    doppler_l=np.stack([f.doppler_spec_l for f in frames], axis=0).astype(np.float32),
                    doppler_r=np.stack([f.doppler_spec_r for f in frames], axis=0).astype(np.float32),
                    complex_fast=np.stack([f.z_fast for f in frames], axis=0).astype(np.complex64),
                    complex_slow=np.stack([f.z_slow for f in frames], axis=0).astype(np.complex64),
                    room_mu=engine.room_mu.astype(np.float32),
                    room_sigma=engine.room_sigma.astype(np.float32),
                    doppler_l_mu=np.float32(engine.doppler_l_mu),
                    doppler_r_mu=np.float32(engine.doppler_r_mu),
                    hand_cm_est=np.float32(-1.0),
                    active_environment=np.asarray(env_now),
                    ambient_noise_db=np.float32(amb_db),
                    rx_audio_i16=np.concatenate(raw_chunks),
                )
                _append_manifest(manifest_path, {
                    "path": rel_path,
                    "label": label,
                    "sublabel": sublabel,
                    "room": room,
                    "user": user,
                    "active_environment": env_now,
                    "ambient_noise_db": round(amb_db, 2),
                    "hand_cm": -1.0,
                    "rep": idx,
                    "left_snr_db": frames[-1].left_snr_db,
                    "right_snr_db": frames[-1].right_snr_db,
                })
                saved += 1
                if auto_pace:
                    print("  ✓ Auto-saved (resting 0.8s)...\n")
                    time.sleep(0.8)
                break
        return saved
    finally:
        engine.stop()


def record_breathing(
    room: str,
    user: str,
    reps: int,
    bpm: float,
    out_dir: Path,
    duration_sec: float = 20.0,
    mock: bool = False,
) -> None:
    cfg = SonarConfig(startup_calibration_sec=0.0, mock_audio=mock)
    engine = SonarEngine(cfg)
    engine.start()
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    cycle_s = 60.0 / max(6.0, min(30.0, bpm))
    n_frames = int(round(duration_sec * cfg.fps))

    try:
        _run_calibration(engine, 5.0)
        for rep in range(reps):
            input(f"[Breathing {rep + 1}/{reps}] Target {bpm:.1f} BPM ({duration_sec:.0f}s). Press Enter to start...")
            frames: list[SonarFrame] = []
            raw_chunks: list[np.ndarray] = []
            t0 = time.monotonic()
            last_phase = ""
            while len(frames) < n_frames:
                rx = engine.read_next_raw(timeout=0.5)
                if rx is None:
                    continue
                fr = engine.process_frame(rx)
                if not fr.locked:
                    continue
                frames.append(fr)
                raw_chunks.append(np.clip(rx * 32767.0, -32768, 32767).astype(np.int16))
                pos = ((time.monotonic() - t0) % cycle_s) / cycle_s
                cue = "INHALE ↑" if pos < 0.45 else "EXHALE ↓"
                if cue != last_phase:
                    last_phase = cue
                    print(f"  [{len(frames) / cfg.fps:4.1f}s] {cue}")
            ts = int(time.time() * 1000)
            rel_path = f"clips/breath_{room}_{user}_{int(bpm)}bpm_{rep:02d}_{ts}.npz"
            np.savez_compressed(
                out_dir / rel_path,
                doppler_l=np.stack([f.doppler_spec_l for f in frames], axis=0).astype(np.float32),
                doppler_r=np.stack([f.doppler_spec_r for f in frames], axis=0).astype(np.float32),
                complex_fast=np.stack([f.z_fast for f in frames], axis=0).astype(np.complex64),
                complex_slow=np.stack([f.z_slow for f in frames], axis=0).astype(np.complex64),
                room_mu=engine.room_mu.astype(np.float32),
                room_sigma=engine.room_sigma.astype(np.float32),
                doppler_l_mu=np.float32(getattr(engine, "_doppler_l_mu", 0.004)),
                doppler_r_mu=np.float32(getattr(engine, "_doppler_r_mu", 0.004)),
                target_bpm=np.float32(bpm),
                active_environment=np.asarray(frames[-1].active_environment),
                ambient_noise_db=np.float32(np.median([f.ambient_noise_db for f in frames])),
                rx_audio_i16=np.concatenate(raw_chunks),
            )
            _append_manifest(manifest_path, {
                "path": rel_path,
                "label": "breathing",
                "sublabel": f"{bpm:.1f}bpm",
                "room": room,
                "user": user,
                "active_environment": frames[-1].active_environment,
                "ambient_noise_db": round(float(np.median([f.ambient_noise_db for f in frames])), 2),
                "hand_cm": -1.0,
                "rep": rep,
                "left_snr_db": frames[-1].left_snr_db,
                "right_snr_db": frames[-1].right_snr_db,
            })
            print(f"  Saved {rel_path}\n")
    finally:
        engine.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ping Phase 3 guided live dataset recorder.")
    parser.add_argument("--mode", choices=["gesture", "breathing"], required=True)
    parser.add_argument("--room", required=True, help="Room identifier, e.g., bedroom_quiet")
    parser.add_argument("--user", required=True, help="User identifier, e.g., bala")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--bpm", type=float, default=15.0)
    parser.add_argument("--include-hard-negatives", action="store_true")
    parser.add_argument("--auto-pace", action="store_true", help="Hands-free countdown recording (zero Enter taps)")
    parser.add_argument("--classes", default=None, help="Comma-separated gesture subset, e.g., wave,double_tap")
    parser.add_argument("--dry-run", action="store_true", help="Print recording plan without opening audio hardware")
    parser.add_argument("--out-dir", default="ml/recordings")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cls_list = [s.strip() for s in args.classes.split(",") if s.strip()] if args.classes else None
    if args.mode == "gesture":
        record_gestures(
            args.room,
            args.user,
            args.reps,
            args.include_hard_negatives,
            out_dir,
            mock=args.mock,
            auto_pace=args.auto_pace,
            classes=cls_list,
            dry_run=args.dry_run,
        )
    else:
        record_breathing(args.room, args.user, args.reps, args.bpm, out_dir, mock=args.mock)


if __name__ == "__main__":
    main()
