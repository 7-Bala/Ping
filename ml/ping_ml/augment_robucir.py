"""RobuCIR zero-hand physics augmentation for real ultrasonic gesture clips.

Expands small real-world datasets (~108 train clips per fold) by 12x with strictly
physics-valid perturbations — ALWAYS applied ONLY inside each training fold (never
on validation or test clips!).
"""

from __future__ import annotations

import numpy as np


def _time_speed_warp(arr: np.ndarray, speed: float) -> np.ndarray:
    """Resamples axis 0 at `speed` (0.80x–1.25x), edge-clamping back to length T."""
    t_len = arr.shape[0]
    if t_len < 4 or abs(speed - 1.0) < 1e-3:
        return arr
    src_t = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
    # Center-anchored warp so peak remains centered
    dst_t = np.clip(0.5 + (src_t - 0.5) * speed, 0.0, 1.0)
    if arr.ndim == 2:
        out = np.empty_like(arr)
        for c in range(arr.shape[1]):
            out[:, c] = np.interp(dst_t, src_t, arr[:, c])
        return out
    return arr


def _shift_time_edge(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0 or arr.shape[0] <= 1:
        return arr
    t_len = arr.shape[0]
    out = np.empty_like(arr)
    if shift > 0:
        s = min(shift, t_len - 1)
        out[:s] = arr[:1]
        out[s:] = arr[: t_len - s]
    else:
        s = min(-shift, t_len - 1)
        out[: t_len - s] = arr[s:]
        out[t_len - s :] = arr[-1:]
    return out


def augment_robucir_tensor(
    tensor: np.ndarray,
    rng: np.random.Generator,
    hn_bg_pool: np.ndarray | None = None,
    max_time_shift: int = 5,
) -> np.ndarray:
    """Applies RobuCIR physics-valid augmentation to a `(5, 40, 32)` Doppler-first tensor."""
    x = np.asarray(tensor, dtype=np.float32).copy()
    c_len, t_len, f_bins = x.shape

    # 1. Temporal speed warp (0.80x .. 1.25x)
    speed = float(rng.uniform(0.80, 1.25))
    if abs(speed - 1.0) >= 0.02:
        for c in range(c_len):
            x[c] = _time_speed_warp(x[c], speed)

    # 2. Time shift ±5 frames
    shift_t = int(rng.integers(-max_time_shift, max_time_shift + 1))
    if shift_t != 0:
        for c in range(c_len):
            x[c] = _shift_time_edge(x[c], shift_t)

    # 3. Subtle Doppler velocity scale / bin shift (±1 bin on channels 0..3)
    d_shift = int(rng.integers(-1, 2))
    if d_shift != 0:
        x[:4] = np.roll(x[:4], d_shift, axis=2)

    # 4. Left / Right tweeter gain tilt & multipath fading simulation (0.75x..1.25x)
    gl = float(rng.uniform(0.75, 1.25))
    gr = float(rng.uniform(0.75, 1.25))
    x[0] *= gl
    x[1] *= gr
    x[2] = x[1] - x[0]

    # 5. Low-level real hard-negative background mixing (-12..-20 dB) for chatter invariance
    if hn_bg_pool is not None and hn_bg_pool.shape[0] > 0 and rng.random() < 0.65:
        bg = hn_bg_pool[int(rng.integers(0, hn_bg_pool.shape[0]))]
        db = float(rng.uniform(-20.0, -12.0))
        mix_g = float(10.0 ** (db / 20.0))
        x[:2] += mix_g * bg[:2]
        x[4] += mix_g * bg[4]
        x[2] = x[1] - x[0]

    # 6. Mild calibrated additive Gaussian noise
    x += rng.normal(0.0, 0.015, size=x.shape).astype(np.float32)

    # 7. Mild SpecAugment time/frequency masking
    if rng.random() < 0.25:
        tw = int(rng.integers(1, 4))
        t0 = int(rng.integers(0, max(1, t_len - tw)))
        x[:, t0 : t0 + tw, :] *= 0.2
    if rng.random() < 0.25:
        fw = int(rng.integers(1, 3))
        f0 = int(rng.integers(0, max(1, f_bins - fw)))
        x[:, :, f0 : f0 + fw] *= 0.2

    x[0] = np.clip(x[0], 0.0, 8.0)
    x[1] = np.clip(x[1], 0.0, 8.0)
    x[2] = np.clip(x[2], -6.0, 6.0)
    x[3] = np.clip(x[3], -4.0, 4.0)
    x[4] = np.clip(x[4], -0.4, 4.0)
    return x.astype(np.float32)


def augment_robucir_trajectory(
    traj_12: np.ndarray,
    rng: np.random.Generator,
    hn_traj_pool: np.ndarray | None = None,
    max_time_shift: int = 4,
) -> np.ndarray:
    """Applies matching RobuCIR augmentation to a `(12, 40)` MiniROCKET/DTW trajectory."""
    x = np.asarray(traj_12, dtype=np.float32).copy()
    c_len, t_len = x.shape

    # 1. Temporal speed warp (0.80x..1.25x)
    speed = float(rng.uniform(0.80, 1.25))
    if abs(speed - 1.0) >= 0.02:
        src_t = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
        dst_t = np.clip(0.5 + (src_t - 0.5) * speed, 0.0, 1.0)
        for c in range(c_len):
            x[c] = np.interp(dst_t, src_t, x[c])

    # 2. Time shift
    shift_t = int(rng.integers(-max_time_shift, max_time_shift + 1))
    if shift_t != 0:
        out = np.empty_like(x)
        if shift_t > 0:
            s = min(shift_t, t_len - 1)
            out[:, :s] = x[:, :1]
            out[:, s:] = x[:, : t_len - s]
        else:
            s = min(-shift_t, t_len - 1)
            out[:, : t_len - s] = x[:, s:]
            out[:, t_len - s :] = x[:, -1:]
        x = out

    # 3. L/R tweeter gain tilt & velocity scale jitter
    gl = float(rng.uniform(0.78, 1.24))
    gr = float(rng.uniform(0.78, 1.24))
    x[0:2] *= gl
    x[2:4] *= gr
    v_scale = float(rng.uniform(0.86, 1.16))
    x[4:7] *= v_scale

    # 4. Low-level real hard-negative floor mixing (-12..-20 dB)
    if hn_traj_pool is not None and hn_traj_pool.shape[0] > 0 and rng.random() < 0.60:
        bg = hn_traj_pool[int(rng.integers(0, hn_traj_pool.shape[0]))]
        mix_g = float(10.0 ** (float(rng.uniform(-20.0, -12.0)) / 20.0))
        x += mix_g * bg

    # 5. Mild Gaussian noise
    x += rng.normal(0.0, 0.025, size=x.shape).astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def expand_robucir_dataset(
    x_tensors: np.ndarray,
    trajs_12: np.ndarray,
    y: np.ndarray,
    factor: int = 12,
    hn_mask: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expands `(X, T, y)` by `factor` (1 original + `factor - 1` RobuCIR copies per clip)."""
    rng = np.random.default_rng(seed)
    n = x_tensors.shape[0]
    reps = max(1, int(factor))
    hn_x = x_tensors[hn_mask] if (hn_mask is not None and np.any(hn_mask)) else None
    hn_t = trajs_12[hn_mask] if (hn_mask is not None and np.any(hn_mask)) else None

    out_x = [x_tensors]
    out_t = [trajs_12]
    out_y = [y]
    for _ in range(reps - 1):
        ax = np.stack([augment_robucir_tensor(x_tensors[i], rng, hn_bg_pool=hn_x) for i in range(n)], axis=0)
        at = np.stack([augment_robucir_trajectory(trajs_12[i], rng, hn_traj_pool=hn_t) for i in range(n)], axis=0)
        out_x.append(ax)
        out_t.append(at)
        out_y.append(y.copy())
    return (
        np.concatenate(out_x, axis=0).astype(np.float32),
        np.concatenate(out_t, axis=0).astype(np.float32),
        np.concatenate(out_y, axis=0).astype(np.int64),
    )
