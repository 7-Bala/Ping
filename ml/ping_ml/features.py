"""Unified 5-channel Stereo CW-Doppler + FMCW tensor contract, tabular features, and 48 kHz mixing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import PING_GESTURES, PingGesture  # ensures backend path is configured
from ping_backend.config import SonarConfig
from ping_backend.sonar_engine import SonarEngine, SonarFrame

NUM_CHANNELS = 5
WINDOW_FRAMES = 40  # 1.6 s at 25 FPS
FREQ_BINS = 32
GESTURE_TO_IDX: dict[PingGesture, int] = {g: i for i, g in enumerate(PING_GESTURES)}
IDX_TO_GESTURE: dict[int, PingGesture] = {i: g for i, g in enumerate(PING_GESTURES)}


def _pool_to_bins(arr: np.ndarray, out_bins: int = FREQ_BINS) -> np.ndarray:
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


def _pad_or_center_crop_time(arr: np.ndarray, target_t: int = WINDOW_FRAMES) -> np.ndarray:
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


def build_tensor_from_arrays(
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
    """Builds the deterministic `(5, 40, 32)` float32 Phase 3/4 tensor.

    Channels:
      0: Left CW Doppler (17.6 kHz), log1p normalized vs calibrated `doppler_l_mu`
      1: Right CW Doppler (18.4 kHz), log1p normalized vs calibrated `doppler_r_mu`
      2: FMCW room-normalized MTI magnitude (10–90 cm), clipped `[-2, 20] / 5`
      3: Magnitude-weighted `cos(dphi)` phase velocity across consecutive FMCW frames
      4: Magnitude-weighted `sin(dphi)` phase velocity across consecutive FMCW frames
    """
    dl = _pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = _pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = _pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    dl = _pool_to_bins(np.maximum(0.0, dl), target_f)
    dr = _pool_to_bins(np.maximum(0.0, dr), target_f)

    ch0 = np.clip(np.log1p(dl / (float(doppler_l_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)
    ch1 = np.clip(np.log1p(dr / (float(doppler_r_mu) + 1e-6)), 0.0, 8.0).astype(np.float32)

    mu = np.asarray(room_mu, dtype=np.float32).reshape(1, -1)
    sig = np.maximum(np.asarray(room_sigma, dtype=np.float32).reshape(1, -1), 1e-3)
    if mu.shape[1] != zf.shape[1]:
        mu = _pool_to_bins(mu, zf.shape[1])
        sig = _pool_to_bins(sig, zf.shape[1])

    mag = np.abs(zf)
    z_score = (mag - mu) / sig
    z_pooled = _pool_to_bins(z_score, target_f)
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
    ch3 = _pool_to_bins(cos_raw, target_f)
    ch4 = _pool_to_bins(sin_raw, target_f)

    tensor = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32, copy=False)
    return np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def build_tensor_from_frames(
    frames: Sequence[SonarFrame],
    engine: SonarEngine,
    target_t: int = WINDOW_FRAMES,
    target_f: int = FREQ_BINS,
) -> np.ndarray:
    """Convenience builder directly from live or replayed Phase 2.6 `SonarFrame`s."""
    dop_l = np.stack([f.doppler_spec_l for f in frames], axis=0)
    dop_r = np.stack([f.doppler_spec_r for f in frames], axis=0)
    z_fast = np.stack([f.z_fast for f in frames], axis=0)
    return build_tensor_from_arrays(
        doppler_l=dop_l,
        doppler_r=dop_r,
        complex_fast=z_fast,
        room_mu=engine.room_mu,
        room_sigma=engine.room_sigma,
        doppler_l_mu=float(getattr(engine, "_doppler_l_mu", 0.004)),
        doppler_r_mu=float(getattr(engine, "_doppler_r_mu", 0.004)),
        target_t=target_t,
        target_f=target_f,
    )


def build_tensor_from_clip(clip: MappingOrNpz, target_t: int = WINDOW_FRAMES, target_f: int = FREQ_BINS) -> np.ndarray:
    """Builds `(5, 40, 32)` tensor directly from a saved `.npz` clip dict."""
    return build_tensor_from_arrays(
        doppler_l=clip["doppler_l"],
        doppler_r=clip["doppler_r"],
        complex_fast=clip["complex_fast"],
        room_mu=clip["room_mu"],
        room_sigma=clip["room_sigma"],
        doppler_l_mu=float(clip["doppler_l_mu"]),
        doppler_r_mu=float(clip["doppler_r_mu"]),
        target_t=target_t,
        target_f=target_f,
    )


MappingOrNpz = Any


def extract_tabular_features(tensor: np.ndarray) -> np.ndarray:
    """Extracts 56 physics-informed tabular features from a `(5, 40, 32)` tensor for LightGBM."""
    t = np.asarray(tensor, dtype=np.float32)
    ch_l, ch_r, ch_mag, ch_cos, ch_sin = t[0], t[1], t[2], t[3], t[4]
    _, f_bins = ch_l.shape
    mid = f_bins // 2
    # Ignore narrow central carrier bins [mid-1, mid+1)
    neg_l = ch_l[:, : max(1, mid - 1)]
    pos_l = ch_l[:, min(f_bins - 1, mid + 1) :]
    neg_r = ch_r[:, : max(1, mid - 1)]
    pos_r = ch_r[:, min(f_bins - 1, mid + 1) :]

    el_neg = neg_l.mean(axis=1)
    el_pos = pos_l.mean(axis=1)
    er_neg = neg_r.mean(axis=1)
    er_pos = pos_r.mean(axis=1)
    el_tot = el_neg + el_pos
    er_tot = er_neg + er_pos

    vel_asym = (el_pos + er_pos) - (el_neg + er_neg)
    lr_bal = (er_tot - el_tot) / (er_tot + el_tot + 1e-6)
    half_t = el_tot.shape[0] // 2

    # Signed velocity proxy & zero-crossings
    vel_zc = float(np.sum(np.diff(np.signbit(vel_asym))))
    lr_zc = float(np.sum(np.diff(np.signbit(lr_bal))))

    # Onset lag (normalized by window length)
    th_l = max(float(np.percentile(el_tot, 65)), 0.15)
    th_r = max(float(np.percentile(er_tot, 65)), 0.15)
    idx_l = np.where(el_tot >= th_l)[0]
    idx_r = np.where(er_tot >= th_r)[0]
    onset_lag = float((int(idx_r[0]) - int(idx_l[0])) / max(1, el_tot.size)) if (idx_l.size and idx_r.size) else 0.0
    peak_lag = float((int(np.argmax(er_tot)) - int(np.argmax(el_tot))) / max(1, el_tot.size))

    # FMCW depth, prominence & spread
    peak_bins = np.argmax(ch_mag, axis=1).astype(np.float32) / float(max(1, f_bins - 1))
    peak_vals = np.max(ch_mag, axis=1)
    med_vals = np.median(ch_mag, axis=1)
    prom = peak_vals - med_vals
    spread = (ch_mag >= 0.5 * np.maximum(peak_vals[:, None], 0.25)).mean(axis=1)

    # Doppler energy burstiness (counts separated high-energy peaks for double-tap)
    tot_dop = 0.5 * (el_tot + er_tot)
    dop_th = max(float(np.mean(tot_dop) + 0.65 * np.std(tot_dop)), 0.25)
    above = (tot_dop >= dop_th).astype(np.int32)
    burst_count = float(np.sum((above[1:] == 1) & (above[:-1] == 0)) + int(above[0]))

    # Out-of-phase correlation between lateral balance and radial velocity asymmetry (orbit!)
    lr_c = lr_bal - float(np.mean(lr_bal))
    va_c = vel_asym - float(np.mean(vel_asym))
    denom = float(np.linalg.norm(lr_c) * np.linalg.norm(va_c)) + 1e-6
    lr_va_corr = float(np.dot(lr_c, va_c) / denom)

    # Spectral frequency centroid of Left/Right active Doppler bins
    freq_grid = np.linspace(-1.0, 1.0, f_bins, dtype=np.float32)
    cent_l = float(np.sum(ch_l * freq_grid[None, :]) / (np.sum(ch_l) + 1e-6))
    cent_r = float(np.sum(ch_r * freq_grid[None, :]) / (np.sum(ch_r) + 1e-6))

    # Temporal phase-delta energies
    cos_mean = float(np.mean(ch_cos))
    cos_std = float(np.std(ch_cos))
    sin_mean = float(np.mean(ch_sin))
    sin_std = float(np.std(ch_sin))
    sin_zc = float(np.sum(np.diff(np.signbit(ch_sin.mean(axis=1)))))

    feats = [
        # L/R Doppler summaries (16)
        float(np.mean(el_tot)), float(np.std(el_tot)), float(np.max(el_tot)), float(np.percentile(el_tot, 90)),
        float(np.mean(er_tot)), float(np.std(er_tot)), float(np.max(er_tot)), float(np.percentile(er_tot, 90)),
        float(np.mean(el_pos)), float(np.mean(el_neg)), float(np.mean(er_pos)), float(np.mean(er_neg)),
        float(np.max(el_pos)), float(np.max(el_neg)), float(np.max(er_pos)), float(np.max(er_neg)),
        # Early vs late L/R handoff (6)
        float(np.mean(el_tot[:half_t])), float(np.mean(el_tot[half_t:])),
        float(np.mean(er_tot[:half_t])), float(np.mean(er_tot[half_t:])),
        onset_lag, peak_lag,
        # Lateral balance & velocity asymmetry (12)
        float(np.mean(lr_bal)), float(np.std(lr_bal)), float(np.max(lr_bal) - np.min(lr_bal)),
        float(np.mean(lr_bal[half_t:]) - np.mean(lr_bal[:half_t])), lr_zc, lr_va_corr,
        float(np.mean(vel_asym)), float(np.std(vel_asym)), float(np.max(vel_asym)), float(np.min(vel_asym)),
        vel_zc, burst_count,
        # FMCW depth, prominence & spread (12)
        float(np.mean(peak_bins)), float(np.std(peak_bins)), float(peak_bins[-1] - peak_bins[0]),
        float(np.max(peak_bins) - np.min(peak_bins)),
        float(np.mean(peak_vals)), float(np.std(peak_vals)), float(np.max(peak_vals)), float(np.percentile(peak_vals, 90)),
        float(np.mean(prom)), float(np.max(prom)), float(np.mean(spread)), float(np.std(spread)),
        # Spectral centroids & FMCW phase delta (10)
        cent_l, cent_r,
        float(np.mean(ch_l)), float(np.mean(ch_r)), float(np.mean(ch_mag)),
        cos_mean, cos_std, sin_mean, sin_std, sin_zc,
    ]
    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def augment_tensor(
    tensor: np.ndarray,
    rng: np.random.Generator,
    max_time_shift: int = 4,
    gain_tilt_range: float = 0.22,
    noise_std: float = 0.04,
    spec_mask_prob: float = 0.35,
) -> np.ndarray:
    """Physics-safe augmentations preserving signed Doppler velocity and stereo orientation."""
    out = np.asarray(tensor, dtype=np.float32).copy()
    _, t_len, f_bins = out.shape

    # 1. Time shift ±4 frames (edge-clamped)
    shift_t = int(rng.integers(-max_time_shift, max_time_shift + 1))
    if shift_t > 0:
        out[:, shift_t:, :] = out[:, : t_len - shift_t, :]
        out[:, :shift_t, :] = out[:, :1, :]
    elif shift_t < 0:
        s = -shift_t
        out[:, : t_len - s, :] = out[:, s:, :]
        out[:, t_len - s :, :] = out[:, -1:, :]

    # 2. Subtle L/R gain tilt (models off-center seating / hardware speaker mismatch)
    tilt = float(rng.uniform(-gain_tilt_range, gain_tilt_range))
    out[0] *= 1.0 + tilt
    out[1] *= 1.0 - tilt

    # 3. Subtle FMCW range shift (±1 bin)
    shift_r = int(rng.integers(-1, 2))
    if shift_r != 0:
        out[2:] = np.roll(out[2:], shift_r, axis=2)

    # 4. Gaussian floor jitter
    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)

    # 5. Lightweight SpecAugment time/freq masking
    if rng.random() < spec_mask_prob:
        tw = int(rng.integers(1, 5))
        t0 = int(rng.integers(0, max(1, t_len - tw)))
        out[:, t0 : t0 + tw, :] *= 0.1
    if rng.random() < spec_mask_prob:
        fw = int(rng.integers(1, 4))
        f0 = int(rng.integers(0, max(1, f_bins - fw)))
        out[:, :, f0 : f0 + fw] *= 0.1

    out[0] = np.clip(out[0], 0.0, 8.0)
    out[1] = np.clip(out[1], 0.0, 8.0)
    out[2] = np.clip(out[2], -0.4, 4.0)
    out[3] = np.clip(out[3], -1.0, 1.0)
    out[4] = np.clip(out[4], -1.0, 1.0)
    return out


def mix_48k_noise_and_reprocess(
    rx_audio: np.ndarray,
    cfg: SonarConfig | None = None,
    noise_48k: np.ndarray | None = None,
    snr_db: float | None = None,
    clap_amp: float = 0.0,
    add_rir: bool = False,
    rng: np.random.Generator | None = None,
    n_warmup_cal_frames: int = 36,
) -> tuple[np.ndarray, float, str]:
    """Mixes real 48 kHz noise / claps / sparse RIR onto raw `rx_audio` and re-runs Phase 2.6 `SonarEngine`.

    Returns `(tensor_5x40x32, ambient_noise_db, active_environment)`.
    """
    gen = rng or np.random.default_rng(0)
    use_cfg = cfg or SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=0.0,
        environment_mode="auto",
        mock_audio=True,
    )
    raw = np.asarray(rx_audio, dtype=np.float64).copy()
    if raw.ndim == 2:
        raw = raw[:, 0]
    if np.issubdtype(rx_audio.dtype, np.integer):
        raw = raw / 32767.0

    # Optional sparse reverberant room impulse response (late wall reflections)
    if add_rir and raw.size > 1200:
        rir = np.zeros(960, dtype=np.float64)
        rir[0] = 1.0
        for tap_idx, amp in ((140, 0.22), (310, 0.14), (580, 0.08)):
            if tap_idx < rir.size:
                rir[tap_idx] = amp * float(gen.uniform(0.7, 1.2))
        raw = np.convolve(raw, rir, mode="full")[: raw.size]

    # Optional real 48 kHz DEMAND room noise mixing
    if noise_48k is not None and noise_48k.size > 0:
        n_src = np.asarray(noise_48k, dtype=np.float64).reshape(-1)
        if n_src.size < raw.size:
            reps = int(np.ceil(raw.size / n_src.size))
            n_src = np.tile(n_src, reps)
        start = int(gen.integers(0, max(1, n_src.size - raw.size)))
        noise_seg = n_src[start : start + raw.size]
        if snr_db is not None:
            sig_rms = float(np.sqrt(np.mean(raw * raw))) + 1e-9
            noi_rms = float(np.sqrt(np.mean(noise_seg * noise_seg))) + 1e-9
            target_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            noise_seg = noise_seg * (target_rms / noi_rms)
        raw = np.clip(raw + noise_seg, -1.0, 1.0)

    # Optional sharp transient clap impulse
    if clap_amp > 0.0 and raw.size > use_cfg.n_samples * 2:
        pos = int(gen.integers(raw.size // 4, (3 * raw.size) // 4))
        tail_n = min(raw.size - pos, 1200)
        tail_t = np.arange(tail_n, dtype=np.float64) / use_cfg.fs
        raw[pos : pos + tail_n] += clap_amp * np.exp(-tail_t / 0.0045) * gen.normal(0.0, 1.0, size=tail_n)
        raw = np.clip(raw, -1.0, 1.0)

    # Reprocess through the exact Phase 2.6 SonarEngine DSP
    engine = SonarEngine(use_cfg)
    n_s = use_cfg.n_samples
    n_frames = raw.size // n_s
    # Warm up and lock using clean prefix (first `n_warmup_cal_frames` frames if long enough)
    pre_n = min(n_warmup_cal_frames, max(0, n_frames - WINDOW_FRAMES))
    frames: list[SonarFrame] = []
    if pre_n > 0:
        engine.start_calibration(max(0.5, (pre_n - use_cfg.warmup_frames - use_cfg.lock_frames) * use_cfg.chirp_dur))
    for i in range(n_frames):
        chunk = raw[i * n_s : (i + 1) * n_s]
        fr = engine.process_frame(chunk, timestamp=i * use_cfg.chirp_dur)
        if i >= pre_n and fr.locked:
            frames.append(fr)

    if not frames:
        # Fallback: process whole raw audio keeping any locked frame
        engine = SonarEngine(use_cfg)
        for i in range(n_frames):
            fr = engine.process_frame(raw[i * n_s : (i + 1) * n_s], timestamp=i * use_cfg.chirp_dur)
            if fr.locked:
                frames.append(fr)

    if not frames:
        return np.zeros((NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS), dtype=np.float32), -60.0, "balanced"

    tensor = build_tensor_from_frames(frames[-WINDOW_FRAMES:], engine)
    return tensor, float(frames[-1].ambient_noise_db), str(frames[-1].active_environment)
