"""Multi-room, multi-user, multi-noise stereo dataset generator built on Phase 2.6 `SonarEngine`."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import PING_GESTURES, PingGesture
from .features import WINDOW_FRAMES
from ping_backend.config import EnvironmentName, SonarConfig
from ping_backend.sonar_engine import MockSonarSource, SonarEngine, SonarFrame


@dataclass(frozen=True, slots=True)
class RoomSpec:
    name: str
    env_profile: EnvironmentName
    rir_taps: tuple[tuple[int, float], ...]
    lr_gain_tilt: tuple[float, float]
    extra_clutter_db: float


ROOM_SPECS: tuple[RoomSpec, ...] = (
    RoomSpec(
        name="room_studio",
        env_profile="quiet",
        rir_taps=((0, 1.0),),
        lr_gain_tilt=(1.0, 1.0),
        extra_clutter_db=0.0,
    ),
    RoomSpec(
        name="room_lab_balanced",
        env_profile="balanced",
        rir_taps=((0, 1.0), (140, 0.24), (320, 0.14)),
        lr_gain_tilt=(1.18, 0.84),
        extra_clutter_db=4.0,
    ),
    RoomSpec(
        name="room_hall_loud",
        env_profile="loud",
        rir_taps=((0, 1.0), (185, 0.34), (420, 0.22), (760, 0.12)),
        lr_gain_tilt=(0.76, 1.24),
        extra_clutter_db=9.0,
    ),
)

USER_NAMES: tuple[str, ...] = ("u1", "u2", "u3", "u4")


def _make_trajectory(
    gesture: PingGesture,
    t0: float,
    rng: np.random.Generator,
    user_speed_scale: float,
) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]], float, bool]:
    """Builds a realistic 2D `(x, z, gain)` trajectory + ground-truth median hand depth (cm)."""
    gain_base = float(rng.uniform(0.32, 0.48))
    x_bias = float(rng.uniform(-5.0, 5.0))
    z_base = float(rng.uniform(24.0, 46.0))
    is_hard_neg = False

    if gesture == "idle":
        # 50% of idle clips include hard negatives (clap / knock / speech bursts)
        is_hard_neg = bool(rng.random() < 0.50)

        def _idle(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            zeros = np.zeros_like(t_abs)
            return zeros, np.full_like(t_abs, 36.0), zeros

        return _idle, -1.0, is_hard_neg

    if gesture == "wave":
        freq = float(rng.uniform(1.65, 2.55)) * user_speed_scale
        amp = float(rng.uniform(6.0, 10.0))
        onset = float(rng.uniform(0.05, 0.25))
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))

        def _wave(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tau = t_abs - t0 - onset
            active = (tau >= 0.0) & (tau <= 1.25)
            z = z_base + amp * np.sin(2.0 * np.pi * freq * tau + phase0)
            return np.full_like(t_abs, x_bias), z, np.where(active, gain_base, 0.0)

        return _wave, z_base, False

    if gesture == "push":
        z_start = float(rng.uniform(52.0, 68.0))
        span = float(rng.uniform(24.0, 38.0))
        dur = float(rng.uniform(0.55, 0.95)) / user_speed_scale
        onset = float(rng.uniform(0.10, 0.35))

        def _push(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tau = t_abs - t0 - onset
            active = (tau >= 0.0) & (tau <= dur)
            p = np.clip(tau / max(0.2, dur), 0.0, 1.0)
            return np.full_like(t_abs, x_bias), z_start - span * p, np.where(active, gain_base, 0.0)

        return _push, z_start - 0.5 * span, False

    if gesture == "pull":
        z_start = float(rng.uniform(18.0, 30.0))
        span = float(rng.uniform(24.0, 38.0))
        dur = float(rng.uniform(0.55, 0.95)) / user_speed_scale
        onset = float(rng.uniform(0.10, 0.35))

        def _pull(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tau = t_abs - t0 - onset
            active = (tau >= 0.0) & (tau <= dur)
            p = np.clip(tau / max(0.2, dur), 0.0, 1.0)
            return np.full_like(t_abs, x_bias), z_start + span * p, np.where(active, gain_base, 0.0)

        return _pull, z_start + 0.5 * span, False

    if gesture == "hold":
        z_hold = float(rng.uniform(20.0, 48.0))
        drift = float(rng.uniform(-0.3, 0.3))

        def _hold(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tau = t_abs - t0
            return np.full_like(t_abs, x_bias), z_hold + drift * np.sin(2.0 * np.pi * 0.4 * tau), np.full_like(t_abs, gain_base * 1.1)

        return _hold, z_hold, False

    if gesture == "double_tap":
        t1 = float(rng.uniform(0.22, 0.38))
        sep = float(rng.uniform(0.28, 0.46))
        t2 = t1 + sep
        w = float(rng.uniform(0.055, 0.075))
        z_tap = float(rng.uniform(22.0, 36.0))

        def _dtap(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tau = t_abs - t0
            g1 = np.exp(-((tau - t1) / w) ** 2)
            g2 = np.exp(-((tau - t2) / w) ** 2)
            g = np.maximum(g1, g2)
            return np.full_like(t_abs, x_bias), z_tap - 9.0 * g, gain_base * np.where(g > 0.2, g, 0.0)

        return _dtap, z_tap - 3.0, False

    if gesture == "orbit":
        freq = float(rng.uniform(0.60, 0.90)) * user_speed_scale
        rx = float(rng.uniform(16.0, 26.0))
        rz = float(rng.uniform(8.0, 14.0))
        direction = 1.0 if rng.random() < 0.5 else -1.0
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))

        def _orbit(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ang = direction * 2.0 * np.pi * freq * (t_abs - t0) + phase0
            return x_bias + rx * np.cos(ang), z_base + rz * np.sin(ang), np.full_like(t_abs, gain_base)

        return _orbit, z_base, False

    # swipe: lateral L->R or R->L pass across stereo speakers
    direction = 1.0 if rng.random() < 0.5 else -1.0
    dur = float(rng.uniform(0.48, 0.80)) / user_speed_scale
    onset = float(rng.uniform(0.15, 0.45))
    z_sw = float(rng.uniform(19.0, 30.0))

    def _swipe(t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tau = t_abs - t0 - onset
        active = (tau >= 0.0) & (tau <= dur)
        p = np.clip(tau / max(0.2, dur), 0.0, 1.0)
        x = direction * (-34.0 + 68.0 * p)
        return x, np.full_like(t_abs, z_sw), np.where(active, gain_base * 1.15, 0.0)

    return _swipe, z_sw, False


def _apply_room_rir(rx: np.ndarray, taps: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    if len(taps) <= 1:
        return rx
    max_tap = max(i for i, _ in taps)
    rir = np.zeros(max_tap + 1, dtype=np.float64)
    for idx, amp in taps:
        rir[idx] = amp * (1.0 if idx == 0 else float(rng.uniform(0.82, 1.18)))
    return np.convolve(rx, rir, mode="full")[: rx.size]


def generate_synthetic_dataset(
    out_dir: str | Path = "ml/data_synthetic",
    reps_per_cell: int = 8,
    seed: int = 2026,
    rooms: tuple[RoomSpec, ...] = ROOM_SPECS,
    users: tuple[str, ...] = USER_NAMES,
    noise_pool: object | None = None,
    save_raw_audio: bool = False,
) -> Path:
    """Generates a balanced multi-room, multi-user stereo `.npz` dataset + `manifest.csv`.

    Default size: `3 rooms × 4 users × 8 classes × 8 reps = 768 clips`.
    """
    dst = Path(out_dir)
    clips_dir = dst / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # User-specific speed/body-scale variation so LOUO tests genuine generalization
    user_scales = {u: float(rng.uniform(0.84, 1.18)) for u in users}
    rows: list[dict[str, object]] = []

    for r_idx, room in enumerate(rooms):
        cfg = SonarConfig(
            warmup_frames=6,
            lock_frames=6,
            startup_calibration_sec=0.0,
            environment_mode=room.env_profile,
            mock_audio=True,
        )
        # Warm up & calibrate once per room so every clip shares realistic room noise floor
        cal_engine = SonarEngine(cfg)
        cal_src = MockSonarSource(cfg, scripted=False, noise_profile=room.env_profile, seed=seed + r_idx * 1000)
        cal_src.set_target(None)
        cal_engine.start()
        cal_engine.start_calibration(1.0)
        for i in range(44):
            raw = _apply_room_rir(cal_src.next_frame().astype(np.float64), room.rir_taps, rng)
            cal_engine.process_frame(raw, timestamp=i * cfg.chirp_dur)

        room_mu = cal_engine.room_mu.astype(np.float32)
        room_sigma = cal_engine.room_sigma.astype(np.float32)
        dop_l_mu = float(getattr(cal_engine, "_doppler_l_mu", 0.004))
        dop_r_mu = float(getattr(cal_engine, "_doppler_r_mu", 0.004))

        for u_idx, user in enumerate(users):
            u_scale = user_scales[user]
            for g_idx, gesture in enumerate(PING_GESTURES):
                for rep in range(reps_per_cell):
                    # Reset a fresh engine seeded with this room's lock/cal state (fast & leak-free)
                    eng = SonarEngine(cfg)
                    eng._direct_bin = cal_engine.direct_bin
                    eng._calibrated = True
                    eng._startup_cal_done = True
                    eng._room_mu = room_mu.astype(np.float64).copy()
                    eng._room_sigma = room_sigma.astype(np.float64).copy()
                    eng._doppler_l_mu = dop_l_mu
                    eng._doppler_r_mu = dop_r_mu
                    eng._bg_fast = None
                    eng._bg_slow = None
                    eng._frame_index = cfg.warmup_frames

                    clip_seed = seed + r_idx * 10000 + u_idx * 1000 + g_idx * 100 + rep
                    src = MockSonarSource(cfg, scripted=False, noise_profile=room.env_profile, seed=clip_seed)
                    src.breathing_bpm = float(rng.uniform(11.0, 20.0))
                    src.set_target(None)

                    # Settle 10 idle frames so EMA and CW ring start clean
                    for k in range(10):
                        raw = _apply_room_rir(src.next_frame().astype(np.float64), room.rir_taps, rng)
                        eng.process_frame(raw, timestamp=k * cfg.chirp_dur)

                    t0 = 10 * cfg.chirp_dur
                    traj_fn, gt_depth_cm, is_hard_neg = _make_trajectory(gesture, t0, rng, u_scale)
                    src.set_trajectory(traj_fn)

                    frames: list[SonarFrame] = []
                    raw_chunks: list[np.ndarray] = []
                    clap_at = int(rng.integers(6, WINDOW_FRAMES - 6)) if is_hard_neg else -1
                    for k in range(WINDOW_FRAMES):
                        if k == clap_at:
                            src.inject_clap(float(rng.uniform(0.70, 1.15)))
                        rx = _apply_room_rir(src.next_frame().astype(np.float64), room.rir_taps, rng)
                        if noise_pool is not None and len(noise_pool) > 0:  # type: ignore[arg-type]
                            n_seg = noise_pool.sample(rx.size, rng)  # type: ignore[attr-defined]
                            gain_n = 0.015 if room.env_profile == "quiet" else (0.04 if room.env_profile == "balanced" else 0.12)
                            rx = np.clip(rx + gain_n * n_seg, -1.0, 1.0)
                        if save_raw_audio:
                            raw_chunks.append(np.clip(rx * 32767.0, -32768, 32767).astype(np.int16))
                        fr = eng.process_frame(rx, timestamp=(10 + k) * cfg.chirp_dur)
                        frames.append(fr)

                    # Apply room speaker L/R tilt consistently to Doppler spectra
                    dop_l = np.stack([f.doppler_spec_l for f in frames], axis=0) * room.lr_gain_tilt[0]
                    dop_r = np.stack([f.doppler_spec_r for f in frames], axis=0) * room.lr_gain_tilt[1]
                    z_fast = np.stack([f.z_fast for f in frames], axis=0).astype(np.complex64)
                    z_slow = np.stack([f.z_slow for f in frames], axis=0).astype(np.complex64)
                    ambient_db = float(np.median([f.ambient_noise_db for f in frames]))

                    rel_path = f"clips/{room.name}_{user}_{gesture}_{rep:02d}.npz"
                    save_kwargs: dict[str, object] = {
                        "doppler_l": dop_l.astype(np.float32),
                        "doppler_r": dop_r.astype(np.float32),
                        "complex_fast": z_fast,
                        "complex_slow": z_slow,
                        "room_mu": room_mu,
                        "room_sigma": room_sigma,
                        "doppler_l_mu": np.float32(dop_l_mu),
                        "doppler_r_mu": np.float32(dop_r_mu),
                        "hand_cm_est": np.float32(gt_depth_cm),
                        "active_environment": np.asarray(room.env_profile),
                        "ambient_noise_db": np.float32(ambient_db),
                    }
                    if save_raw_audio and raw_chunks:
                        save_kwargs["rx_audio_i16"] = np.concatenate(raw_chunks)
                    np.savez_compressed(dst / rel_path, **save_kwargs)

                    rows.append({
                        "path": rel_path,
                        "label": gesture,
                        "sublabel": "hard_negative" if is_hard_neg else gesture,
                        "room": room.name,
                        "user": user,
                        "active_environment": room.env_profile,
                        "ambient_noise_db": round(ambient_db, 2),
                        "hand_cm": round(gt_depth_cm, 2),
                        "rep": rep,
                    })

    manifest = pd.DataFrame(rows)
    manifest_path = dst / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-room stereo Ping synthetic dataset.")
    parser.add_argument("--out-dir", default="ml/data_synthetic")
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-raw-audio", action="store_true")
    args = parser.parse_args()
    path = generate_synthetic_dataset(
        out_dir=args.out_dir,
        reps_per_cell=args.reps,
        seed=args.seed,
        save_raw_audio=args.save_raw_audio,
    )
    print(f"Generated synthetic manifest: {path}")


if __name__ == "__main__":
    main()
