"""Zero-skew pure-NumPy Doppler-first 5-channel tensor builder & motion-burst alignment.

Shared directly between `backend/` live inference and `ml/` training/evaluation
so train/serve feature skew is identically zero.
"""

from __future__ import annotations

import numpy as np

NUM_CHANNELS = 5
WINDOW_FRAMES = 40  # 1.6 s at 25 FPS (160 sub-hops at 100 Hz internal rate)
FREQ_BINS = 32


def pool_to_bins(arr: np.ndarray, out_bins: int = FREQ_BINS) -> np.ndarray:
    """Pools or resamples a `(T, B)` array along axis 1 into `(T, out_bins)` cleanly."""
    t_len, src_bins = arr.shape
    if src_bins == out_bins:
        return arr.astype(np.float32, copy=False)
    if src_bins > out_bins and src_bins % out_bins == 0:
        factor = src_bins // out_bins
        return arr.reshape(t_len, out_bins, factor).mean(axis=2).astype(np.float32)
    src_x = np.linspace(0.0, 1.0, src_bins, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, out_bins, dtype=np.float64)
    out = np.empty((t_len, out_bins), dtype=np.float32)
    for ti in range(t_len):
        out[ti] = np.interp(dst_x, src_x, arr[ti])
    return out


def pad_or_center_crop_time(arr: np.ndarray, target_t: int = WINDOW_FRAMES) -> np.ndarray:
    """Pads short sequences or center-crops long ones along axis 0 to `target_t`."""
    t_len = arr.shape[0]
    if t_len == target_t:
        return arr
    if t_len > target_t:
        start = (t_len - target_t) // 2
        return arr[start : start + target_t]
    pad_before = (target_t - t_len) // 2
    pad_after = target_t - t_len - pad_before
    pad_width = [(pad_before, pad_after)] + [(0, 0)] * (arr.ndim - 1)
    return np.pad(arr, pad_width, mode="edge" if t_len > 0 else "constant")


def _shift_time_edge(arr: np.ndarray, shift: int) -> np.ndarray:
    """Shifts array along axis 0 by `shift` frames with edge clamping."""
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


def align_motion_window(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    max_shift: int = 10,
    min_active_energy: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Peak-centers active stereo motion bursts to the middle frame of the window.

    Leaves low-energy `idle` / calm `hold` windows unshifted (`shift=0`).
    Returns `(aligned_dop_l, aligned_dop_r, aligned_z_fast, applied_shift)`.
    """
    dl = np.asarray(doppler_l, dtype=np.float32)
    dr = np.asarray(doppler_r, dtype=np.float32)
    zf = np.asarray(complex_fast, dtype=np.complex64)
    t_len = dl.shape[0]
    if t_len < 6:
        return dl, dr, zf, 0

    f_bins = dl.shape[1]
    mid = f_bins // 2
    side_mask = np.ones(f_bins, dtype=bool)
    side_mask[max(0, mid - 1) : min(f_bins, mid + 2)] = False

    dl_norm = np.log1p(np.maximum(0.0, dl[:, side_mask]) / (float(doppler_l_mu) + 1e-6))
    dr_norm = np.log1p(np.maximum(0.0, dr[:, side_mask]) / (float(doppler_r_mu) + 1e-6))
    env = 0.5 * (dl_norm.mean(axis=1) + dr_norm.mean(axis=1))
    baseline = float(np.percentile(env, 20))
    excess = np.maximum(0.0, env - baseline)
    peak_ex = float(np.max(excess))

    if peak_ex < min_active_energy or float(np.sum(excess)) <= 1e-6:
        return dl, dr, zf, 0

    t_idx = np.arange(t_len, dtype=np.float64)
    centroid = float(np.sum(t_idx * excess) / np.sum(excess))
    target_center = 0.5 * (t_len - 1)
    shift = int(np.clip(round(target_center - centroid), -max_shift, max_shift))
    if shift == 0:
        return dl, dr, zf, 0
    return (
        _shift_time_edge(dl, shift),
        _shift_time_edge(dr, shift),
        _shift_time_edge(zf, shift),
        shift,
    )


def build_5ch_tensor(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    room_mu: np.ndarray,
    room_sigma: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    target_t: int = WINDOW_FRAMES,
    target_f: int = FREQ_BINS,
    align_motion: bool = True,
) -> np.ndarray:
    """Builds the deterministic Doppler-first `(5, 40, 32)` float32 Phase 6 tensor.

    Channels:
      0: Aligned Left CW Doppler (log1p normalized vs calibrated `doppler_l_mu`)
      1: Aligned Right CW Doppler (log1p normalized vs calibrated `doppler_r_mu`)
      2: Stereo Lateral Difference (`Ch 1 - Ch 0`, isolates L<->R `swipe` & `orbit`)
      3: Temporal Doppler Delta (`d/dt` of `0.5 * (Ch 0 + Ch 1)`, isolates `double_tap`)
      4: FMCW Room-Normalized MTI Magnitude (`clip(z, -2, 20) / 5`, static `hold` cue)
    """
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    if align_motion:
        dl, dr, zf, _ = align_motion_window(dl, dr, zf, doppler_l_mu, doppler_r_mu)

    dl = pool_to_bins(np.maximum(0.0, dl), target_f)
    dr = pool_to_bins(np.maximum(0.0, dr), target_f)

    ch0 = np.clip(np.log1p(dl / (float(doppler_l_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)
    ch1 = np.clip(np.log1p(dr / (float(doppler_r_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)
    ch2 = np.clip(ch1 - ch0, -6.0, 6.0).astype(np.float32)

    mean_dop = 0.5 * (ch0 + ch1)
    ch3 = np.zeros_like(mean_dop, dtype=np.float32)
    if target_t >= 2:
        ch3[1:] = np.clip(mean_dop[1:] - mean_dop[:-1], -4.0, 4.0)

    mu = np.asarray(room_mu, dtype=np.float32).reshape(1, -1)
    sig = np.maximum(np.asarray(room_sigma, dtype=np.float32).reshape(1, -1), 1e-3)
    if mu.shape[1] != zf.shape[1]:
        mu = pool_to_bins(mu, zf.shape[1])
        sig = pool_to_bins(sig, zf.shape[1])

    mag = np.abs(zf)
    z_score = (mag - mu) / sig
    z_pooled = pool_to_bins(z_score, target_f)
    ch4 = (np.clip(z_pooled, -2.0, 20.0) / 5.0).astype(np.float32)

    tensor = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32, copy=False)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
