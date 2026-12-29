"""Zero-skew pure-NumPy 5-channel Stereo CW-Doppler + FMCW tensor builder.

Shared directly between `backend/` live ONNX inference and `ml/` training/evaluation
so train/serve feature skew is identically zero.
"""

from __future__ import annotations

import numpy as np

NUM_CHANNELS = 5
WINDOW_FRAMES = 40  # 1.6 s at 25 FPS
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
) -> np.ndarray:
    """Builds the deterministic `(5, 40, 32)` float32 PingNet tensor.

    Channels:
      0: Left CW Doppler (17.6 kHz), log1p normalized vs calibrated `doppler_l_mu`
      1: Right CW Doppler (18.4 kHz), log1p normalized vs calibrated `doppler_r_mu`
      2: FMCW room-normalized MTI magnitude (10–90 cm), clipped `[-2, 20] / 5`
      3: Magnitude-weighted `cos(dphi)` phase velocity across consecutive FMCW frames
      4: Magnitude-weighted `sin(dphi)` phase velocity across consecutive FMCW frames
    """
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    dl = pool_to_bins(np.maximum(0.0, dl), target_f)
    dr = pool_to_bins(np.maximum(0.0, dr), target_f)

    ch0 = np.clip(np.log1p(dl / (float(doppler_l_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)
    ch1 = np.clip(np.log1p(dr / (float(doppler_r_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)

    mu = np.asarray(room_mu, dtype=np.float32).reshape(1, -1)
    sig = np.maximum(np.asarray(room_sigma, dtype=np.float32).reshape(1, -1), 1e-3)
    if mu.shape[1] != zf.shape[1]:
        mu = pool_to_bins(mu, zf.shape[1])
        sig = pool_to_bins(sig, zf.shape[1])

    mag = np.abs(zf)
    z_score = (mag - mu) / sig
    z_pooled = pool_to_bins(z_score, target_f)
    ch2 = (np.clip(z_pooled, -2.0, 20.0) / 5.0).astype(np.float32)

    # Wrap-free complex phase delta weighted by normalized echo magnitude
    dprod = np.zeros_like(zf, dtype=np.complex64)
    if target_t >= 2:
        dprod[1:] = zf[1:] * np.conj(zf[:-1])
    dprod_mag = np.abs(dprod) + 1e-6
    unit = dprod / dprod_mag
    weight = np.tanh(np.maximum(0.0, z_score) / 6.0).astype(np.float32)
    cos_raw = (np.real(unit) * weight).astype(np.float32)
    sin_raw = (np.imag(unit) * weight).astype(np.float32)
    ch3 = pool_to_bins(cos_raw, target_f)
    ch4 = pool_to_bins(sin_raw, target_f)

    tensor = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32, copy=False)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
