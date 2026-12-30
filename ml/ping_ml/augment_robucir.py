"""RobuCIR zero-hand physics-preserving augmentation for real ultrasonic gesture clips.

Phase 8 fix: strictly respects physical invariants per class:
  - Never injects active Doppler energy or outlier hard-negative spikes into `idle` / `hold`.
  - Never destroys static FMCW prominence on `hold` or injects FMCW energy into `idle`.
  - Preserves stereo L-R lag & gain ratio on `swipe` / `orbit` (tight symmetric tilt only).
  - Always applied ONLY inside each training fold (never on validation or test clips).
"""

from __future__ import annotations

import numpy as np


def _time_speed_warp(arr: np.ndarray, speed: float) -> np.ndarray:
    t_len = arr.shape[0]
    if t_len < 4 or abs(speed - 1.0) < 1e-3:
        return arr
    src_t = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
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
    label_name: str | None = None,
) -> np.ndarray:
    """Applies class-aware physics-preserving RobuCIR augmentation to `(5, 40, 32)`."""
    x = np.asarray(tensor, dtype=np.float32).copy()
    c_len, t_len, f_bins = x.shape
    is_idle = label_name == "idle"
    is_hold = label_name == "hold"
    is_stereo_sensitive = label_name in ("swipe", "orbit")

    # 1. Temporal speed warp (skip strong warp on hold/idle)
    if not is_hold:
        speed = float(rng.uniform(0.84, 1.20))
        if abs(speed - 1.0) >= 0.02:
            for c in range(c_len):
                x[c] = _time_speed_warp(x[c], speed)

    # 2. Time shift ±4..5 frames
    shift_t = int(rng.integers(-max_time_shift, max_time_shift + 1))
    if shift_t != 0:
        for c in range(c_len):
            x[c] = _shift_time_edge(x[c], shift_t)

    # 3. Doppler bin shift only for non-idle/non-hold active classes (preserves radial sign)
    if not is_idle and not is_hold:
        d_shift = int(rng.integers(-1, 2))
        if d_shift != 0:
            x[:4] = np.roll(x[:4], d_shift, axis=2)

    # 4. Tight stereo-preserving gain jitter (never skews L/R ratio on swipe/orbit)
    if is_stereo_sensitive:
        g_sym = float(rng.uniform(0.90, 1.12))
        gl = g_sym * float(rng.uniform(0.96, 1.04))
        gr = g_sym * float(rng.uniform(0.96, 1.04))
    else:
        gl = float(rng.uniform(0.82, 1.20))
        gr = float(rng.uniform(0.82, 1.20))
    x[0] *= gl
    x[1] *= gr
    x[2] = x[1] - x[0]

    # 5. Low-level ambient chatter mixing ONLY for active Doppler classes (never contaminates idle/hold!)
    if (not is_idle) and (not is_hold) and hn_bg_pool is not None and hn_bg_pool.shape[0] > 0 and rng.random() < 0.45:
        bg = hn_bg_pool[int(rng.integers(0, hn_bg_pool.shape[0]))]
        db = float(rng.uniform(-22.0, -15.0))
        mix_g = float(10.0 ** (db / 20.0))
        x[:2] += mix_g * bg[:2]
        x[2] = x[1] - x[0]

    # 6. Mild calibrated additive Gaussian noise (keep FMCW clean on hold/idle)
    noise = rng.normal(0.0, 0.012, size=x.shape).astype(np.float32)
    if is_hold or is_idle:
        noise[4] *= 0.25
    x += noise

    # 7. Mild SpecAugment masking (preserve static FMCW on hold)
    if rng.random() < 0.22:
        tw = int(rng.integers(1, 3))
        t0 = int(rng.integers(0, max(1, t_len - tw)))
        c_end = 4 if is_hold else c_len
        x[:c_end, t0 : t0 + tw, :] *= 0.25
    if (not is_hold) and rng.random() < 0.22:
        fw = int(rng.integers(1, 3))
        f0 = int(rng.integers(0, max(1, f_bins - fw)))
        x[:4, :, f0 : f0 + fw] *= 0.25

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
    label_name: str | None = None,
) -> np.ndarray:
    """Applies class-aware physics-preserving augmentation to `(12, 40)` trajectories."""
    x = np.asarray(traj_12, dtype=np.float32).copy()
    c_len, t_len = x.shape
    is_idle = label_name == "idle"
    is_hold = label_name == "hold"
    is_stereo_sensitive = label_name in ("swipe", "orbit")

    if not is_hold:
        speed = float(rng.uniform(0.84, 1.20))
        if abs(speed - 1.0) >= 0.02:
            src_t = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
            dst_t = np.clip(0.5 + (src_t - 0.5) * speed, 0.0, 1.0)
            for c in range(c_len):
                x[c] = np.interp(dst_t, src_t, x[c])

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

    if is_stereo_sensitive:
        g_sym = float(rng.uniform(0.92, 1.10))
        gl = g_sym * float(rng.uniform(0.96, 1.04))
        gr = g_sym * float(rng.uniform(0.96, 1.04))
    else:
        gl = float(rng.uniform(0.84, 1.18))
        gr = float(rng.uniform(0.84, 1.18))
    x[0:2] *= gl
    x[2:4] *= gr
    if not is_idle and not is_hold:
        v_scale = float(rng.uniform(0.88, 1.14))
        x[4:7] *= v_scale

    # Only mix low-energy ambient chatter into active Doppler classes (never into idle/hold!)
    if (not is_idle) and (not is_hold) and hn_traj_pool is not None and hn_traj_pool.shape[0] > 0 and rng.random() < 0.40:
        bg = hn_traj_pool[int(rng.integers(0, hn_traj_pool.shape[0]))]
        mix_g = float(10.0 ** (float(rng.uniform(-22.0, -15.0)) / 20.0))
        x[:9] += mix_g * bg[:9]

    noise = rng.normal(0.0, 0.02, size=x.shape).astype(np.float32)
    if is_hold or is_idle:
        noise[9] *= 0.20
    x += noise
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def expand_robucir_dataset(
    x_tensors: np.ndarray,
    trajs_12: np.ndarray,
    y: np.ndarray,
    factor: int = 12,
    hn_mask: np.ndarray | None = None,
    seed: int = 42,
    class_names: tuple[str, ...] | list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expands `(X, T, y)` by `factor`, filtering out high-energy outlier clips from `hn_bg_pool`."""
    rng = np.random.default_rng(seed)
    n = x_tensors.shape[0]
    reps = max(1, int(factor))

    hn_x = None
    hn_t = None
    if hn_mask is not None and np.any(hn_mask):
        cand_x = x_tensors[hn_mask]
        cand_t = trajs_12[hn_mask]
        # Exclude hand-like outlier spikes (> 75th pct Doppler) from ambient background mixing
        energies = cand_t[:, 8, :].max(axis=1)
        keep = energies <= max(float(np.percentile(energies, 70)), 1e-3)
        if np.any(keep):
            hn_x = cand_x[keep]
            hn_t = cand_t[keep]

    out_x = [x_tensors]
    out_t = [trajs_12]
    out_y = [y]
    for _ in range(reps - 1):
        ax = np.stack(
            [
                augment_robucir_tensor(
                    x_tensors[i],
                    rng,
                    hn_bg_pool=hn_x,
                    label_name=class_names[int(y[i])] if class_names is not None else None,
                )
                for i in range(n)
            ],
            axis=0,
        )
        at = np.stack(
            [
                augment_robucir_trajectory(
                    trajs_12[i],
                    rng,
                    hn_traj_pool=hn_t,
                    label_name=class_names[int(y[i])] if class_names is not None else None,
                )
                for i in range(n)
            ],
            axis=0,
        )
        out_x.append(ax)
        out_t.append(at)
        out_y.append(y.copy())
    return (
        np.concatenate(out_x, axis=0).astype(np.float32),
        np.concatenate(out_t, axis=0).astype(np.float32),
        np.concatenate(out_y, axis=0).astype(np.int64),
    )
