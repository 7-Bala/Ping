"""Zero-skew pure-NumPy Doppler-first 5-channel tensor builder & motion-burst alignment.

Shared directly between `backend/` live inference and `ml/` training/evaluation
so train/serve feature skew is identically zero.

Phase 8 fix: suppresses static Hann CW carrier sidelobe leakage in bins 13..18
using per-window 20th-percentile baseline subtraction so real hand motion in
both carrier-shoulder (`±15..26 Hz`) and outer (`±30..160 Hz`) bands shines cleanly.
"""

from __future__ import annotations

from pathlib import Path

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


def _motion_envelope(
    dl: np.ndarray,
    dr: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
) -> np.ndarray:
    """Carrier-leakage-free motion envelope combining outer sidebands + shoulder excess."""
    f_bins = dl.shape[1]
    idx = np.arange(f_bins)
    mid = f_bins // 2
    # Outer bands exclude leaked carrier bins 13..18 (for 32 bins)
    outer_mask = (idx < max(0, mid - 3)) | (idx > min(f_bins - 1, mid + 2))
    if not np.any(outer_mask):
        outer_mask = np.ones(f_bins, dtype=bool)
    shoulder_mask = (~outer_mask) & ((idx < mid - 1) | (idx > mid))

    mu_l = max(float(doppler_l_mu), 1e-6)
    mu_r = max(float(doppler_r_mu), 1e-6)

    dl_pos = np.maximum(0.0, dl)
    dr_pos = np.maximum(0.0, dr)
    out_l = np.log1p(dl_pos[:, outer_mask].sum(axis=1) / mu_l)
    out_r = np.log1p(dr_pos[:, outer_mask].sum(axis=1) / mu_r)

    if np.any(shoulder_mask):
        lb = np.percentile(dl_pos[:, shoulder_mask], 20, axis=0, keepdims=True)
        rb = np.percentile(dr_pos[:, shoulder_mask], 20, axis=0, keepdims=True)
        sh_l = np.log1p(
            10.0 * np.maximum(0.0, dl_pos[:, shoulder_mask] - lb).sum(axis=1)
            / (float(lb.sum()) + 1e-4)
        )
        sh_r = np.log1p(
            10.0 * np.maximum(0.0, dr_pos[:, shoulder_mask] - rb).sum(axis=1)
            / (float(rb.sum()) + 1e-4)
        )
    else:
        sh_l = np.zeros_like(out_l)
        sh_r = np.zeros_like(out_r)

    return 0.35 * (out_l + out_r) + 0.30 * (sh_l + sh_r)


def align_motion_window(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    max_shift: int = 12,
    min_active_energy: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Peak-centers active stereo motion bursts to the middle frame of the window.

    Uses carrier-leakage-free outer + baseline-subtracted shoulder energy so static
    Hann sidelobes never bias alignment. Leaves low-energy `idle` / calm `hold` unshifted.
    """
    dl = np.asarray(doppler_l, dtype=np.float32)
    dr = np.asarray(doppler_r, dtype=np.float32)
    zf = np.asarray(complex_fast, dtype=np.complex64)
    t_len = dl.shape[0]
    if t_len < 6:
        return dl, dr, zf, 0

    env = _motion_envelope(dl, dr, doppler_l_mu, doppler_r_mu)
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


def center_burst_on_peak(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    max_shift: int = 12,
    min_active_energy: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Unified burst framing helper shared across training, sync-room-lock, and live streaming."""
    return align_motion_window(
        doppler_l,
        doppler_r,
        complex_fast,
        doppler_l_mu,
        doppler_r_mu,
        max_shift=max_shift,
        min_active_energy=min_active_energy,
    )


def _carrier_suppressed_log_spec(spec: np.ndarray, floor_mu: float) -> np.ndarray:
    """Suppresses static Hann carrier lobes (bins 13..18) via per-bin baseline subtraction."""
    arr = pool_to_bins(np.maximum(0.0, spec), FREQ_BINS).astype(np.float32)
    mu = max(float(floor_mu), 1e-6)
    base = np.percentile(arr, 20, axis=0, keepdims=True)
    excess = np.maximum(0.0, arr - base)

    out = np.empty_like(arr, dtype=np.float32)
    idx = np.arange(FREQ_BINS)
    outer = (idx <= 12) | (idx >= 19)
    # Outer carrier-free bins keep calibrated floor SNR; inner carrier bins use normalized temporal excess
    out[:, outer] = np.log1p(arr[:, outer] / mu)
    out[:, ~outer] = np.log1p(12.0 * excess[:, ~outer] / (base[:, ~outer] + 1e-4))
    return np.clip(out, 0.0, 8.0).astype(np.float32)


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
    """Builds the deterministic Doppler-first `(5, 40, 32)` float32 Phase 6 / 8 tensor.

    Channels:
      0: Aligned Carrier-Suppressed Left CW Doppler
      1: Aligned Carrier-Suppressed Right CW Doppler
      2: Stereo Lateral Difference (`Ch 1 - Ch 0`, isolates L<->R `swipe` & `orbit`)
      3: Temporal Doppler Delta (`d/dt` of `0.5 * (Ch 0 + Ch 1)`, isolates `double_tap`)
      4: FMCW Log-Magnitude / Range Energy (static `hold` cue, resilient to raw `room_mu` scale)
    """
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    if align_motion:
        dl, dr, zf, _ = center_burst_on_peak(dl, dr, zf, doppler_l_mu, doppler_r_mu)

    ch0 = _carrier_suppressed_log_spec(dl, doppler_l_mu)
    ch1 = _carrier_suppressed_log_spec(dr, doppler_r_mu)
    if target_f != FREQ_BINS:
        ch0 = pool_to_bins(ch0, target_f)
        ch1 = pool_to_bins(ch1, target_f)
    ch2 = np.clip(ch1 - ch0, -6.0, 6.0).astype(np.float32)

    mean_dop = 0.5 * (ch0 + ch1)
    ch3 = np.zeros_like(mean_dop, dtype=np.float32)
    if target_t >= 2:
        ch3[1:] = np.clip(mean_dop[1:] - mean_dop[:-1], -4.0, 4.0)

    mag = np.abs(zf)
    mu = np.asarray(room_mu, dtype=np.float32).reshape(1, -1)
    sig = np.maximum(np.asarray(room_sigma, dtype=np.float32).reshape(1, -1), 1e-3)
    if mu.shape[1] != mag.shape[1]:
        mu = pool_to_bins(mu, mag.shape[1])
        sig = pool_to_bins(sig, mag.shape[1])

    # Use raw log-energy when `mag` sits far below raw `room_mu` (Phase 6 real hardware MTI scale),
    # otherwise fall back cleanly to z-score normalization (synthetic / calibrated MTI scale).
    if float(np.median(mag)) < 0.25 * max(float(np.median(mu)), 1e-4):
        fmcw_feat = np.log1p(mag / 1e-3) / 3.0
        ch4 = np.clip(pool_to_bins(fmcw_feat, target_f), 0.0, 4.0).astype(np.float32)
    else:
        z_score = (mag - mu) / sig
        z_pooled = pool_to_bins(z_score, target_f)
        ch4 = (np.clip(z_pooled, -2.0, 20.0) / 5.0).astype(np.float32)

    tensor = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32, copy=False)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def clip_acoustic_quality(fp: Path) -> tuple[float, float, float]:
    """Computes `(max_dr, sh_excess, self_pk_med)` on a single `.npz` clip."""
    with np.load(fp, allow_pickle=False) as c:
        dl = np.asarray(c["doppler_l"], dtype=np.float32)
        dr = np.asarray(c["doppler_r"], dtype=np.float32)
        dl_mu = max(float(c["doppler_l_mu"]), 1e-6)
        dr_mu = max(float(c["doppler_r_mu"]), 1e-6)
    dl_o = np.sum(dl[:, :12], axis=1) + np.sum(dl[:, 20:], axis=1)
    dr_o = np.sum(dr[:, :12], axis=1) + np.sum(dr[:, 20:], axis=1)
    max_dr = float(np.max(np.maximum(dl_o / dl_mu, dr_o / dr_mu)))
    rel_l = float(np.max(dl_o)) / max(float(np.median(dl_o)), 1e-5)
    rel_r = float(np.max(dr_o)) / max(float(np.median(dr_o)), 1e-5)
    self_pk_med = max(rel_l, rel_r)
    sh_vec = np.concatenate([dl[:, [13, 14, 17, 18]], dr[:, [13, 14, 17, 18]]], axis=1)
    sh_med = np.median(sh_vec, axis=0)
    sh_mad = np.maximum(1.4826 * np.median(np.abs(sh_vec - sh_med), axis=0), 1e-4)
    sh_excess = float(np.max(np.mean(np.maximum(0.0, sh_vec - sh_med) / sh_mad, axis=1)))
    return max_dr, sh_excess, self_pk_med
