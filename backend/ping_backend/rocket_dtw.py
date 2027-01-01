"""Pure-NumPy multi-scale MiniROCKET, carrier-suppressed physics & Sakoe-Chiba banded DTW.

Runs strictly on CPU in pure `numpy` (< 2.5 ms total per burst/window on MacBook Air M4).
Shared identically between `ml/` training/evaluation and `backend/` live hybrid inference.

Phase 8 fix: eliminates static Hann CW carrier sidelobe leakage from bins 13..18
in `extract_12ch_trajectory` while preserving subtle low-speed motion in bins 13..14
and 17..18 via baseline-subtracted excess, and exposes `extract_v2_physics_features`
(66-d un-normalized + stereo-lag + static-FMCW physics vector) identically at train and serve.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any

import numpy as np

from .config import SPEED_OF_SOUND_CM_S
from .features import WINDOW_FRAMES, center_burst_on_peak, pad_or_center_crop_time
from .schemas import PING_GESTURES, PingGesture

TRAJ_CHANNELS = 12
DTW_CHANNELS = 6
PHYSICS_FEATURE_VERSION = "v3_snr_inv_72"
PHYSICS_V2_DIM = 72
_GESTURE_TO_IDX: dict[PingGesture, int] = {g: i for i, g in enumerate(PING_GESTURES)}


def _safe_band_masks(f_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(neg_out, pos_out, neg_in, pos_in, outer_band)` masks excluding carrier center."""
    idx = np.arange(f_bins)
    mid = f_bins // 2
    if f_bins == 32:
        neg_out = idx <= 12
        pos_out = idx >= 19
        neg_in = (idx == 13) | (idx == 14)
        pos_in = (idx == 17) | (idx == 18)
    else:
        neg_out = idx < max(0, mid - 3)
        pos_out = idx > min(f_bins - 1, mid + 2)
        neg_in = (idx >= max(0, mid - 3)) & (idx < max(0, mid - 1))
        pos_in = (idx > mid) & (idx <= min(f_bins - 1, mid + 2))
    return neg_out, pos_out, neg_in, pos_in, (neg_out | pos_out)


def _count_sign_reversals(x: np.ndarray, deadband: float = 0.15) -> float:
    revs = 0
    last_s = 0
    for v in x:
        if abs(float(v)) < deadband:
            continue
        s = 1 if v > 0 else -1
        if last_s != 0 and s != last_s:
            revs += 1
        last_s = s
    return float(revs)


def extract_12ch_trajectory(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    room_mu: np.ndarray,
    room_sigma: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    guard_ratio: np.ndarray | float | None = None,
    f_left: float = 17_100.0,
    f_right: float = 18_500.0,
    cw_spec_max_hz: float = 160.0,
    align_motion: bool = True,
    target_t: int = WINDOW_FRAMES,
) -> np.ndarray:
    """Builds the carrier-suppressed `(12, 40)` float32 trajectory for MiniROCKET + DTW."""
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    if align_motion:
        dl, dr, zf, _ = center_burst_on_peak(dl, dr, zf, doppler_l_mu, doppler_r_mu)

    dl = np.maximum(0.0, dl).astype(np.float64)
    dr = np.maximum(0.0, dr).astype(np.float64)
    f_bins = dl.shape[1]
    freqs = np.linspace(-cw_spec_max_hz, cw_spec_max_hz, f_bins, dtype=np.float64)
    neg_out, pos_out, neg_in, pos_in, band_out = _safe_band_masks(f_bins)

    mu_l = max(float(doppler_l_mu), 1e-6)
    mu_r = max(float(doppler_r_mu), 1e-6)

    # Outer carrier-free sidebands (calibrated SNR vs floor)
    el_pos_out = np.sum(dl[:, pos_out], axis=1) / mu_l
    el_neg_out = np.sum(dl[:, neg_out], axis=1) / mu_l
    er_pos_out = np.sum(dr[:, pos_out], axis=1) / mu_r
    er_neg_out = np.sum(dr[:, neg_out], axis=1) / mu_r

    # Carrier-shoulder excess (baseline-subtracted so static Hann lobe vanishes!)
    dl_base = np.percentile(dl, 20, axis=0, keepdims=True)
    dr_base = np.percentile(dr, 20, axis=0, keepdims=True)
    dl_ex = np.maximum(0.0, dl - dl_base)
    dr_ex = np.maximum(0.0, dr - dr_base)

    el_pos_sh = 12.0 * np.sum(dl_ex[:, pos_in], axis=1) / (float(np.sum(dl_base[:, pos_in])) + 1e-4)
    el_neg_sh = 12.0 * np.sum(dl_ex[:, neg_in], axis=1) / (float(np.sum(dl_base[:, neg_in])) + 1e-4)
    er_pos_sh = 12.0 * np.sum(dr_ex[:, pos_in], axis=1) / (float(np.sum(dr_base[:, pos_in])) + 1e-4)
    er_neg_sh = 12.0 * np.sum(dr_ex[:, neg_in], axis=1) / (float(np.sum(dr_base[:, neg_in])) + 1e-4)

    ch_el_pos = np.log1p(el_pos_out + el_pos_sh)
    ch_el_neg = np.log1p(el_neg_out + el_neg_sh)
    ch_er_pos = np.log1p(er_pos_out + er_pos_sh)
    ch_er_neg = np.log1p(er_neg_out + er_neg_sh)

    el_tot = el_pos_out + el_neg_out + el_pos_sh + el_neg_sh
    er_tot = er_pos_out + er_neg_out + er_pos_sh + er_neg_sh

    # Carrier-free signed radial velocity in cm/s
    f_band = freqs[band_out]
    bl = dl[:, band_out]
    br = dr[:, band_out]
    sl = np.sum(bl, axis=1)
    sr = np.sum(br, axis=1)
    vel_l = np.where(sl > 1e-12, (bl @ f_band) / (sl + 1e-12), 0.0) * (SPEED_OF_SOUND_CM_S / (2.0 * f_left))
    vel_r = np.where(sr > 1e-12, (br @ f_band) / (sr + 1e-12), 0.0) * (SPEED_OF_SOUND_CM_S / (2.0 * f_right))
    vel_mean = (el_tot * vel_l + er_tot * vel_r) / (el_tot + er_tot + 1e-12)

    lr_bal = (er_tot - el_tot) / (er_tot + el_tot + 1e-6)
    tot_dop_ratio = np.log1p(np.maximum(el_tot, er_tot))

    # FMCW prominence / log-energy (handles raw hardware MTI scale gracefully)
    mag = np.abs(zf).astype(np.float64)
    rmu = np.asarray(room_mu, dtype=np.float64).reshape(1, -1)
    rsig = np.maximum(np.asarray(room_sigma, dtype=np.float64).reshape(1, -1), 1e-3)
    if float(np.median(mag)) < 0.25 * max(float(np.median(rmu)), 1e-4):
        fmcw_prom = np.log1p(np.max(mag, axis=1) / 1e-3) / 2.0
    elif rmu.shape[1] == mag.shape[1]:
        z_f = np.maximum(0.0, (mag - rmu) / rsig)
        fmcw_prom = np.log1p(np.max(z_f, axis=1))
    else:
        z_f = np.maximum(0.0, mag / (np.median(mag, axis=1, keepdims=True) + 1e-3))
        fmcw_prom = np.log1p(np.max(z_f, axis=1))

    if guard_ratio is None:
        ch_guard = tot_dop_ratio.copy()
    elif np.ndim(guard_ratio) == 0:
        ch_guard = np.full(target_t, float(np.log1p(max(0.0, float(guard_ratio)))), dtype=np.float64)
    else:
        g_arr = pad_or_center_crop_time(np.asarray(guard_ratio, dtype=np.float64), target_t)
        ch_guard = np.log1p(np.maximum(0.0, g_arr))

    b_comb = (bl / mu_l) + (br / mu_r)
    b_peak = np.max(b_comb, axis=1)
    b_mean = np.mean(b_comb, axis=1) + 1e-6
    crest = np.clip(np.log1p(b_peak / b_mean), 0.0, 5.0)

    traj = np.stack(
        [
            ch_el_pos,
            ch_el_neg,
            ch_er_pos,
            ch_er_neg,
            np.clip(vel_l / 40.0, -4.0, 4.0),
            np.clip(vel_r / 40.0, -4.0, 4.0),
            np.clip(vel_mean / 40.0, -4.0, 4.0),
            np.clip(lr_bal, -1.0, 1.0),
            np.clip(tot_dop_ratio, 0.0, 8.0),
            np.clip(fmcw_prom, 0.0, 6.0),
            np.clip(ch_guard, 0.0, 8.0),
            crest,
        ],
        axis=0,
    ).astype(np.float32)
    return np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)


def extract_v2_physics_features(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    guard_ratio: np.ndarray | float | None = None,
    f_left: float = 17_100.0,
    f_right: float = 18_500.0,
    align_motion: bool = True,
    target_t: int = WINDOW_FRAMES,
) -> np.ndarray:
    """Shared 66-d un-normalized + stereo-lag + carrier-shoulder + static-FMCW physics vector.

    Separates `idle`/`hard_negative`, `hold`, `wave`, `push`, `pull`, `double_tap`, `orbit`,
    and `swipe` identically in offline CV (`phase6_eval.py`) and live inference (`onnx_classifier.py`).
    """
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    if align_motion:
        dl, dr, zf, _ = center_burst_on_peak(dl, dr, zf, doppler_l_mu, doppler_r_mu)

    dl = np.maximum(0.0, dl).astype(np.float64)
    dr = np.maximum(0.0, dr).astype(np.float64)
    zm = np.abs(zf).astype(np.float64)
    mu_l = max(float(doppler_l_mu), 1e-6)
    mu_r = max(float(doppler_r_mu), 1e-6)
    t_len, f_bins = dl.shape
    half = max(1, t_len // 2)

    neg_out, pos_out, neg_in, pos_in, band_out = _safe_band_masks(f_bins)
    freqs = np.linspace(-160.0, 160.0, f_bins, dtype=np.float64)
    fb_out = freqs[band_out]

    # Per-bin baseline-subtracted excess kills static Hann carrier lobe cleanly
    dl_base = np.percentile(dl, 20, axis=0, keepdims=True)
    dr_base = np.percentile(dr, 20, axis=0, keepdims=True)
    dl_ex = np.maximum(0.0, dl - dl_base)
    dr_ex = np.maximum(0.0, dr - dr_base)

    # 1. Outer carrier-free energies (self-normalized against carrier floor for SNR/volume invariance)
    l_car_med = float(np.median(dl[:, max(0, f_bins // 2 - 1) : min(f_bins, f_bins // 2 + 1)].sum(1))) if f_bins >= 4 else 0.0
    r_car_med = float(np.median(dr[:, max(0, f_bins // 2 - 1) : min(f_bins, f_bins // 2 + 1)].sum(1))) if f_bins >= 4 else 0.0
    mu_l_eff = max(mu_l, l_car_med * 0.008)
    mu_r_eff = max(mu_r, r_car_med * 0.008)
    lp_out = dl[:, pos_out].sum(1) / mu_l_eff
    ln_out = dl[:, neg_out].sum(1) / mu_l_eff
    rp_out = dr[:, pos_out].sum(1) / mu_r_eff
    rn_out = dr[:, neg_out].sum(1) / mu_r_eff
    lt_out = lp_out + ln_out
    rt_out = rp_out + rn_out

    # 2. Inner carrier-shoulder modulation (volume-invariant)
    l_sh_neg = dl_ex[:, neg_in].sum(1) / (float(dl_base[:, neg_in].sum()) + 1e-4)
    l_sh_pos = dl_ex[:, pos_in].sum(1) / (float(dl_base[:, pos_in].sum()) + 1e-4)
    r_sh_neg = dr_ex[:, neg_in].sum(1) / (float(dr_base[:, neg_in].sum()) + 1e-4)
    r_sh_pos = dr_ex[:, pos_in].sum(1) / (float(dr_base[:, pos_in].sum()) + 1e-4)
    l_sh_tot = l_sh_neg + l_sh_pos
    r_sh_tot = r_sh_neg + r_sh_pos

    ll_out = np.log1p(lt_out)
    lr_out = np.log1p(rt_out)
    ll_sh = np.log1p(l_sh_tot * 10.0)
    lr_sh = np.log1p(r_sh_tot * 10.0)
    lp_l = np.log1p(lp_out)
    ln_l = np.log1p(ln_out)
    rp_l = np.log1p(rp_out)
    rn_l = np.log1p(rn_out)

    # 3. Signed velocity & asymmetry
    bl = dl[:, band_out]
    br = dr[:, band_out]
    vl = (bl @ fb_out) / (bl.sum(1) + 1e-12) * (SPEED_OF_SOUND_CM_S / (2.0 * f_left))
    vr = (br @ fb_out) / (br.sum(1) + 1e-12) * (SPEED_OF_SOUND_CM_S / (2.0 * f_right))
    sh_diff_l = l_sh_pos - l_sh_neg
    sh_diff_r = r_sh_pos - r_sh_neg
    out_diff_l = lp_out - ln_out

    sp_l, sn_l = float(lp_out.sum()), float(ln_out.sum())
    sp_r, sn_r = float(rp_out.sum()), float(rn_out.sum())
    asym_out_l = (sp_l - sn_l) / (sp_l + sn_l + 1e-6)
    asym_out_r = (sp_r - sn_r) / (sp_r + sn_r + 1e-6)
    ssp_l, ssn_l = float(l_sh_pos.sum()), float(l_sh_neg.sum())
    asym_sh_l = (ssp_l - ssn_l) / (ssp_l + ssn_l + 1e-6)
    ssp_r, ssn_r = float(r_sh_pos.sum()), float(r_sh_neg.sum())
    asym_sh_r = (ssp_r - ssn_r) / (ssp_r + ssn_r + 1e-6)
    alt_out = min(sp_l, sn_l) / (max(sp_l, sn_l) + 1e-6)
    alt_sh = min(ssp_l, ssn_l) / (max(ssp_l, ssn_l) + 1e-6)

    # 4. Burst segmentation (double_tap valley & count)
    env = lt_out + l_sh_tot * 40.0
    th = max(float(np.median(env) + 0.35 * (env.max() - np.median(env))), 4.0)
    above = (env >= th).astype(np.int32)
    starts = float(np.sum((above[1:] == 1) & (above[:-1] == 0)) + above[0])
    th2 = max(float(np.median(lt_out) + 0.35 * (lt_out.max() - np.median(lt_out))), 5.0)
    ab2 = (lt_out >= th2).astype(np.int32)
    starts_out = float(np.sum((ab2[1:] == 1) & (ab2[:-1] == 0)) + ab2[0])
    mid_lo, mid_hi = max(0, t_len // 3), min(t_len, (2 * t_len) // 3 + 1)
    mid_dip = float(np.min(env[mid_lo:mid_hi]) / (float(np.max(env)) + 1e-5))

    # 5. Stereo lateral balance, linear slope, lag, velocity correlation & Lissajous area
    lrb_out = (rt_out - lt_out) / (rt_out + lt_out + 1e-6)
    lrb_sh = (r_sh_tot - l_sh_tot) / (r_sh_tot + l_sh_tot + 1e-6)
    t_grid = np.linspace(-1.0, 1.0, t_len)
    lrb_slope = float(np.dot(t_grid, lrb_sh - lrb_sh.mean()) / (np.dot(t_grid, t_grid) + 1e-6))
    lrb_delta = float(lrb_sh[half:].mean() - lrb_sh[:half].mean())
    lr_lag_sh = float(int(np.argmax(r_sh_tot)) - int(np.argmax(l_sh_tot))) / float(t_len)
    lc = ll_sh - ll_sh.mean()
    rc = lr_sh - lr_sh.mean()
    best_lag, best_corr = 0, -1.0
    for lag in range(-8, 9):
        a = lc[: t_len - lag] if lag >= 0 else lc[-lag:]
        b = rc[lag:] if lag >= 0 else rc[: t_len + lag]
        dn = float(np.linalg.norm(a) * np.linalg.norm(b))
        cc = float(np.dot(a, b) / dn) if dn > 1e-8 else 0.0
        if cc > best_corr:
            best_corr = cc
            best_lag = lag
    vc_l = vl - vl.mean()
    vc_r = vr - vr.mean()
    v_corr = float(np.dot(vc_l, vc_r) / (float(np.linalg.norm(vc_l) * np.linalg.norm(vc_r)) + 1e-6))
    q_a = lrb_sh - lrb_sh.mean()
    q_b = sh_diff_l - sh_diff_l.mean()
    q_corr = abs(float(np.dot(q_a, q_b) / (float(np.linalg.norm(q_a) * np.linalg.norm(q_b)) + 1e-6)))
    # Lissajous loop area between lateral balance and radial shoulder motion (isolates `orbit` vs `swipe`)
    liss_area = float(np.mean(lrb_sh[:-1] * sh_diff_l[1:] - lrb_sh[1:] * sh_diff_l[:-1])) if t_len >= 2 else 0.0

    # 6. SNR- & volume-invariant carrier-shoulder excess bin stds (eliminates raw +27σ spikes!)
    def _col_rel_std(arr_ex: np.ndarray, arr_base: np.ndarray, b_idx: int) -> float:
        if b_idx >= arr_ex.shape[1]:
            return 0.0
        ref = float(arr_base[:, b_idx].mean()) + 1e-4
        return float(np.log1p((arr_ex[:, b_idx].std() / ref) * 10.0))

    b13s = _col_rel_std(dl_ex, dl_base, 13)
    b14s = _col_rel_std(dl_ex, dl_base, 14)
    b17s = _col_rel_std(dl_ex, dl_base, 17)
    b18s = _col_rel_std(dl_ex, dl_base, 18)
    r12s = _col_rel_std(dr_ex, dr_base, 12)
    r14s = _col_rel_std(dr_ex, dr_base, 14)
    r17s = _col_rel_std(dr_ex, dr_base, 17)
    r19s = _col_rel_std(dr_ex, dr_base, 19)

    rl_sh_ratio = float(np.log1p((r_sh_tot.std() + 1e-5) / (l_sh_tot.std() + 1e-5)))
    rl_out_ratio = float(np.log1p((rt_out.max() + 1e-5) / (lt_out.max() + 1e-5)))

    # 7. Static FMCW energy & stillness ratio (isolates `hold` vs `idle`)
    zf_log = np.log1p(zm.max(1) / 1e-3)
    zf_med = float(np.median(zf_log))
    zf_ratio = float(zf_log.mean() / (ll_sh.mean() + 0.3))
    b_comb = (bl / mu_l_eff) + (br / mu_r_eff)
    crest = float(np.mean(np.log1p(b_comb.max(1) / (b_comb.mean(1) + 1e-6))))
    act_sh = float(np.mean(l_sh_tot >= 0.08))
    act_out = float(np.mean(lt_out >= 5.0))
    f_l_max_bin = float(np.argmax(dl_ex[:, band_out].sum(0))) / max(1.0, float(band_out.sum()))

    # 7b. Phase 10 dual-scale temporal summary (0.5 s core peak sub-window vs full 1.6 s window)
    sh_tot_both = l_sh_tot + r_sh_tot
    pk_i = int(np.argmax(env))
    c_half = min(6, max(2, t_len // 6))
    c0 = max(0, pk_i - c_half)
    c1 = min(t_len, pk_i + c_half + 1)
    core_env = env[c0:c1]
    env_mean = float(np.mean(env)) + 1e-5
    env_sum = float(np.sum(env)) + 1e-5
    core_to_full_ratio = float(np.log1p(float(np.mean(core_env)) / env_mean))
    core_energy_frac = float(np.sum(core_env) / env_sum)
    burst_dur_frac = float(np.mean(env >= max(float(np.max(env)) * 0.35, 1e-4)))
    env_conc = float(np.log1p(float(np.std(env)) / env_mean))
    core_peak_offset = float((pk_i - 0.5 * (t_len - 1)) / max(1.0, float(t_len)))
    sh_core_to_full = float(
        np.log1p(float(np.mean(sh_tot_both[c0:c1])) / (float(np.mean(sh_tot_both)) + 1e-5))
    )

    # 8. Guard ratio stats (mean, max, p90) for idle/hard_neg vs active rejection
    if guard_ratio is None:
        gr_mean = float(np.mean(ll_out))
        gr_max = float(np.max(ll_out))
        gr_p90 = float(np.percentile(ll_out, 90))
    elif np.ndim(guard_ratio) == 0:
        gv = float(np.log1p(max(0.0, float(guard_ratio))))
        gr_mean = gr_max = gr_p90 = gv
    else:
        g_arr = np.log1p(np.maximum(0.0, pad_or_center_crop_time(np.asarray(guard_ratio, dtype=np.float64), target_t)))
        gr_mean = float(np.mean(g_arr))
        gr_max = float(np.max(g_arr))
        gr_p90 = float(np.percentile(g_arr, 90))

    feats = np.asarray(
        [
            float(ll_out.max()), float(ll_out.mean()), float(ll_out.std()), float(np.percentile(ll_out, 90)),
            float(lr_out.max()), float(lr_out.mean()), float(lr_out.std()),
            float(ll_sh.max()), float(ll_sh.mean()), float(ll_sh.std()), float(np.percentile(ll_sh, 90)),
            float(lr_sh.max()), float(lr_sh.mean()), float(lr_sh.std()),
            float(lp_l.max()), float(ln_l.max()), float(rp_l.max()), float(rn_l.max()),
            asym_out_l, asym_out_r, asym_sh_l, asym_sh_r,
            alt_out, alt_sh,
            float(vl.max()) / 40.0, float(vl.min()) / 40.0, float(vl.std()) / 40.0,
            float(vr.std()) / 40.0, v_corr,
            _count_sign_reversals(sh_diff_l, 0.025),
            _count_sign_reversals(sh_diff_l, 0.06),
            _count_sign_reversals(out_diff_l, 2.0),
            _count_sign_reversals(sh_diff_r, 0.015),
            starts, starts_out, mid_dip, act_sh, act_out,
            float(lrb_out.mean()), float(lrb_out.std()), float(lrb_sh.mean()), float(lrb_sh.std()),
            lrb_slope, lrb_delta, lr_lag_sh, float(best_lag) / 8.0, best_corr, q_corr, liss_area,
            rl_sh_ratio, rl_out_ratio,
            b13s, b14s, b17s, b18s, r12s, r14s, r17s, r19s,
            float(zf_log.mean()), zf_med, zf_ratio, crest, f_l_max_bin,
            gr_mean, gr_p90,
            core_to_full_ratio, core_energy_frac, burst_dur_frac, env_conc, core_peak_offset, sh_core_to_full,
        ],
        dtype=np.float32,
    )
    assert feats.size == PHYSICS_V2_DIM, f"Expected {PHYSICS_V2_DIM} physics v2 features, got {feats.size}"
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_6ch_dtw_trajectory(traj_12: np.ndarray) -> np.ndarray:
    """Projects `(12, T)` trajectory into z-normalized `(6, T)` DTW template space."""
    t = np.asarray(traj_12, dtype=np.float32)
    pos_e = 0.5 * (t[0] + t[2])
    neg_e = 0.5 * (t[1] + t[3])
    raw = np.stack([t[4], t[5], t[7], pos_e, neg_e, t[9]], axis=0)
    mu = raw.mean(axis=1, keepdims=True)
    sd = np.maximum(raw.std(axis=1, keepdims=True), 1e-3)
    return ((raw - mu) / sd).astype(np.float32)


def extract_rich_kinematics(traj_12: np.ndarray) -> np.ndarray:
    """Extracts 72 physics-grounded kinematic features from `(12, 40)` trajectory."""
    t = np.asarray(traj_12, dtype=np.float32)
    c_len, t_len = t.shape
    half = t_len // 2

    feats: list[float] = []
    for ci in range(c_len):
        col = t[ci]
        feats.extend([
            float(np.mean(col)),
            float(np.std(col)),
            float(np.max(col)),
            float(np.percentile(col, 90)),
        ])

    el_tot = t[0] + t[1]
    er_tot = t[2] + t[3]
    vel_l, vel_r, vel_m, lr_b, dop_r, fmcw_p = t[4], t[5], t[6], t[7], t[8], t[9]

    feats.extend([
        float(np.mean(el_tot[:half])),
        float(np.mean(el_tot[half:])),
        float(np.mean(er_tot[:half])),
        float(np.mean(er_tot[half:])),
    ])

    pos_l, neg_l = float(np.sum(t[0])), float(np.sum(t[1]))
    pos_r, neg_r = float(np.sum(t[2])), float(np.sum(t[3]))
    feats.extend([
        pos_l / (pos_l + neg_l + 1e-6),
        pos_r / (pos_r + neg_r + 1e-6),
        (pos_l + pos_r) / (pos_l + pos_r + neg_l + neg_r + 1e-6),
    ])

    feats.extend([
        _count_sign_reversals(vel_m, 0.18),
        _count_sign_reversals(vel_l, 0.18),
        _count_sign_reversals(vel_r, 0.18),
        _count_sign_reversals(lr_b, 0.12),
    ])

    b_th = max(float(np.mean(dop_r) + 0.55 * np.std(dop_r)), 0.8)
    above = (dop_r >= b_th).astype(np.int32)
    starts = np.where((above[1:] == 1) & (above[:-1] == 0))[0] + 1
    if above[0] == 1:
        starts = np.concatenate([[0], starts])
    ends = np.where((above[:-1] == 1) & (above[1:] == 0))[0]
    if above[-1] == 1:
        ends = np.concatenate([ends, [t_len - 1]])
    burst_count = float(starts.size)
    if starts.size >= 2:
        gap = float(np.mean(starts[1:] - ends[:-1])) / float(t_len)
    else:
        gap = 0.0
    if starts.size >= 1 and ends.size >= 1:
        m = min(starts.size, ends.size)
        width = float(np.mean(ends[:m] - starts[:m] + 1)) / float(t_len)
    else:
        width = 0.0
    active_frac = float(np.mean(above))
    feats.extend([burst_count, gap, width, active_frac])

    lc = el_tot - float(np.mean(el_tot))
    rc = er_tot - float(np.mean(er_tot))
    denom = float(np.linalg.norm(lc) * np.linalg.norm(rc)) + 1e-6
    best_lag, best_corr = 0, -1.0
    for lag in range(-6, 7):
        if lag >= 0:
            a = lc[: t_len - lag]
            b = rc[lag:]
        else:
            a = lc[-lag:]
            b = rc[: t_len + lag]
        if a.size < 4:
            continue
        c = float(np.dot(a, b) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6))
        if c > best_corr:
            best_corr = c
            best_lag = lag
    feats.extend([float(best_lag) / 6.0, float(best_corr if best_corr > -0.9 else 0.0)])

    lrb_c = lr_b - float(np.mean(lr_b))
    vm_c = vel_m - float(np.mean(vel_m))
    quad_corr = float(np.dot(lrb_c, vm_c) / (float(np.linalg.norm(lrb_c) * np.linalg.norm(vm_c)) + 1e-6))
    lr_span = float(np.max(lr_b) - np.min(lr_b))
    lr_delta = float(np.mean(lr_b[half:]) - np.mean(lr_b[:half]))
    feats.extend([abs(quad_corr), lr_span, lr_delta])

    w_e = np.maximum(0.0, dop_r - float(np.min(dop_r)))
    t_grid = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    centroid_t = float(np.sum(t_grid * w_e) / (np.sum(w_e) + 1e-6))
    vel_span = float(np.max(vel_m) - np.min(vel_m))
    still_ratio = float(np.mean((fmcw_p > 1.2) & (dop_r < 1.2)))
    lr_corr = float(np.dot(lc, rc) / denom)
    feats.extend([centroid_t, vel_span, still_ratio, lr_corr])

    assert len(feats) == 72, f"Expected 72 kinematic features, got {len(feats)}"
    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class MiniROCKETExtractor:
    """Deterministic pure-NumPy multi-scale MiniROCKET + 72-d kinematics (`576` features total)."""

    def __init__(
        self,
        in_channels: int = TRAJ_CHANNELS,
        dilations: tuple[int, ...] = (1, 2, 4),
        seed: int = 2026,
    ) -> None:
        self.in_channels = int(in_channels)
        self.dilations = tuple(int(d) for d in dilations)
        self.seed = int(seed)

        combos = list(itertools.combinations(range(9), 3))
        rng = np.random.default_rng(self.seed)
        self.kernels = np.zeros((len(combos), self.in_channels, 9), dtype=np.float32)
        for ki, pos_idx in enumerate(combos):
            k_vec = np.full(9, -1.0, dtype=np.float32)
            k_vec[list(pos_idx)] = 2.0
            n_ch = int(rng.integers(2, min(5, self.in_channels + 1)))
            ch_sel = rng.choice(self.in_channels, size=n_ch, replace=False)
            weights = rng.uniform(0.6, 1.4, size=n_ch).astype(np.float32)
            weights /= float(np.sum(weights)) + 1e-6
            for c_i, w_i in zip(ch_sel.tolist(), weights.tolist()):
                self.kernels[ki, c_i] = k_vec * w_i
        self.biases = np.linspace(-0.45, 0.45, len(combos), dtype=np.float32)
        rng.shuffle(self.biases)

    @property
    def num_features(self) -> int:
        return len(self.biases) * len(self.dilations) * 2 + 72

    def transform_one(self, traj_12: np.ndarray) -> np.ndarray:
        x = np.asarray(traj_12, dtype=np.float32)
        mu = x.mean(axis=1, keepdims=True)
        sd = np.maximum(x.std(axis=1, keepdims=True), 1e-3)
        xn = (x - mu) / sd
        c_len, t_len = xn.shape

        rocket_parts: list[np.ndarray] = []
        k_flat = self.kernels.reshape(self.kernels.shape[0], -1)
        for d in self.dilations:
            eff_len = 8 * d + 1
            if eff_len > t_len:
                pad_tot = eff_len - t_len
                xp = np.pad(xn, ((0, 0), (pad_tot // 2, pad_tot - pad_tot // 2)), mode="edge")
            else:
                pad_half = (eff_len - 1) // 2
                xp = np.pad(xn, ((0, 0), (pad_half, pad_half)), mode="edge")
            n_win = xp.shape[1] - eff_len + 1
            idx = np.arange(n_win)[:, None] + (np.arange(9) * d)[None, :]
            patches = xp[:, idx].transpose(1, 0, 2).reshape(n_win, c_len * 9)
            resp = patches @ k_flat.T - self.biases[None, :]
            ppv = (resp > 0.0).mean(axis=0).astype(np.float32)
            mx = resp.max(axis=0).astype(np.float32)
            rocket_parts.append(ppv)
            rocket_parts.append(mx)

        kin = extract_rich_kinematics(x)
        out = np.concatenate([*rocket_parts, kin], axis=0).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_batch(self, trajs: np.ndarray) -> np.ndarray:
        return np.stack([self.transform_one(t) for t in trajs], axis=0).astype(np.float32)


PHYSICS_DIM = 18

_LEGACY_IDX_18: tuple[int, ...] = (
    4 * 4 + 1, 4 * 4 + 2,
    5 * 4 + 1, 5 * 4 + 2,
    6 * 4 + 0, 6 * 4 + 1, 6 * 4 + 2,
    7 * 4 + 1, 7 * 4 + 2,
    8 * 4 + 1, 8 * 4 + 2,
    9 * 4 + 1, 9 * 4 + 2,
    55, 57, 58,
    59, 60,
)


def downsample_dtw_20(traj_6: np.ndarray) -> np.ndarray:
    """Fast 20-frame downsample of a `(6, T)` DTW trajectory for < 0.5 ms CPU matching."""
    arr = np.asarray(traj_6, dtype=np.float32)
    t_len = arr.shape[1]
    if t_len == 20:
        return arr
    if t_len == 40:
        return arr.reshape(arr.shape[0], 20, 2).mean(axis=2).astype(np.float32)
    src_x = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, 20, dtype=np.float64)
    return np.stack([np.interp(dst_x, src_x, arr[c]) for c in range(arr.shape[0])], axis=0).astype(
        np.float32
    )


def extract_compact_physics_signature(traj_12: np.ndarray) -> np.ndarray:
    """Extracts 18 orthogonal physical gesture cues separating all 7 gestures from 2–3 shots/class."""
    t = np.asarray(traj_12, dtype=np.float32)
    t_len = max(1, t.shape[1])

    e_l = t[0] + t[1]
    e_r = t[2] + t[3]
    e_pos = float(np.sum(t[0] + t[2]))
    e_neg = float(np.sum(t[1] + t[3]))
    vel_l = t[4]
    vel_r = t[5]
    vel_m = t[6]
    lr_b = t[7]
    dop_r = t[8]
    fmcw_p = t[9]
    crest = t[11]

    vel_int = float(np.mean(vel_m))
    asym = (e_pos - e_neg) / (e_pos + e_neg + 1e-6)
    peak_pos = float(np.max(vel_m))
    peak_neg = float(np.min(vel_m))
    vel_l_std = float(np.std(vel_l))
    vel_r_std = float(np.std(vel_r))
    vel_m_std = float(np.std(vel_m))
    vel_revs = _count_sign_reversals(vel_m, deadband=0.14)
    alt_energy = min(e_pos, e_neg) / (max(e_pos, e_neg) + 1e-6)

    b_th = max(float(np.mean(dop_r) + 0.50 * np.std(dop_r)), 0.75)
    above = (dop_r >= b_th).astype(np.int32)
    starts = np.where((above[1:] == 1) & (above[:-1] == 0))[0] + 1
    if above[0] == 1:
        starts = np.concatenate([[0], starts])
    burst_count = float(starts.size)
    mid_lo = max(0, t_len // 3)
    mid_hi = min(t_len, (2 * t_len) // 3 + 1)
    mid_dip = float(np.min(dop_r[mid_lo:mid_hi])) / (float(np.max(dop_r)) + 1e-5)

    lr_swing = float(np.max(lr_b) - np.min(lr_b))
    lr_std = float(np.std(lr_b))
    lr_lag = float(int(np.argmax(e_r)) - int(np.argmax(e_l))) / float(t_len)

    lc = lr_b - float(np.mean(lr_b))
    vc = vel_m - float(np.mean(vel_m))
    denom = float(np.linalg.norm(lc) * np.linalg.norm(vc))
    corr = abs(float(np.dot(lc, vc) / denom)) if denom > 1e-6 else 0.0
    quad = 1.0 - max(0.0, min(1.0, corr))

    hold_score = float(np.mean(fmcw_p)) / (float(np.mean(np.abs(vel_m))) + 0.15)
    dur_frac = float(np.mean(above))
    crest_m = float(np.mean(crest))

    vec = np.asarray(
        [
            vel_int, asym, peak_pos, peak_neg,
            vel_l_std, vel_r_std, vel_m_std,
            vel_revs, alt_energy,
            burst_count, mid_dip,
            lr_swing, lr_std, lr_lag, quad,
            hold_score, dur_frac, crest_m,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _to_physics_18(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == PHYSICS_DIM:
        return arr
    if arr.size >= 72:
        return arr[list(_LEGACY_IDX_18)].astype(np.float32)
    out = np.zeros(PHYSICS_DIM, dtype=np.float32)
    copy_n = min(PHYSICS_DIM, arr.size)
    out[:copy_n] = arr[:copy_n]
    return out


def extract_room_signature(traj_12: np.ndarray) -> np.ndarray:
    return extract_compact_physics_signature(traj_12)


def compute_room_match_logits(
    traj_6: np.ndarray,
    kin_vec: np.ndarray,
    dtw_bank: DTWTemplateBank,
    live_kin_templates: dict[PingGesture, list[np.ndarray]],
    idle_kin_baseline: np.ndarray | None = None,
    dtw_temp: float = 0.34,
    kin_scale: float = 5.5,
    motion_active: bool = True,
) -> tuple[np.ndarray, int]:
    """Sharp room-first logits blending compact 18-d orthogonal physics + 20-frame banded DTW."""
    q_dtw = downsample_dtw_20(traj_6)
    live_distances = iter(_bank_distances(
        q_dtw, [t for g in PING_GESTURES if g != "idle" for t in dtw_bank.live_templates[g]], 3,
    ))
    q_raw = _to_physics_18(kin_vec)

    per_class: dict[PingGesture, list[np.ndarray]] = {}
    all_vecs: list[np.ndarray] = []
    for g in PING_GESTURES:
        if g == "idle":
            continue
        items = [_to_physics_18(tk) for tk in live_kin_templates.get(g, [])]
        if items:
            per_class[g] = items
            all_vecs.extend(items)

    if len(all_vecs) >= 2:
        mat = np.stack(all_vecs, axis=0)
        mu_room = mat.mean(axis=0)
        sd_room = np.maximum(mat.std(axis=0), 0.25)
    elif idle_kin_baseline is not None:
        mu_room = _to_physics_18(idle_kin_baseline)
        sd_room = np.ones(PHYSICS_DIM, dtype=np.float32)
    else:
        mu_room = np.zeros(PHYSICS_DIM, dtype=np.float32)
        sd_room = np.ones(PHYSICS_DIM, dtype=np.float32)

    q_c = (q_raw - mu_room) / sd_room
    q_norm = float(np.linalg.norm(q_c)) + 1e-6

    eff_scale = float(kin_scale)
    if len(per_class) >= 2:
        cens = {
            g: np.mean([(v - mu_room) / sd_room for v in vs], axis=0)
            for g, vs in per_class.items()
        }
        within_d: list[float] = []
        between_d: list[float] = []
        gs_keys = list(per_class.keys())
        for g in gs_keys:
            c_g = cens[g]
            for v in per_class[g]:
                vn = (v - mu_room) / sd_room
                within_d.append(float(np.linalg.norm(vn - c_g)))
        for i in range(len(gs_keys)):
            for j in range(i + 1, len(gs_keys)):
                between_d.append(float(np.linalg.norm(cens[gs_keys[i]] - cens[gs_keys[j]])))
        if within_d and between_d:
            gap = max(0.25, float(np.mean(between_d)) - 0.5 * float(np.mean(within_d)))
            eff_scale = float(max(4.5, min(9.5, 4.8 + 1.15 * gap)))

    logits = np.full(len(PING_GESTURES), -5.0, dtype=np.float32)
    locked_active = 0

    for ci, g in enumerate(PING_GESTURES):
        if g == "idle":
            if idle_kin_baseline is not None:
                ib = _to_physics_18(idle_kin_baseline)
                idle_dist = float(np.linalg.norm(q_raw - ib)) / (float(np.linalg.norm(ib)) + 2.5)
                logits[ci] = (
                    float(3.0 - 2.4 * idle_dist)
                    if not motion_active
                    else float(-3.2 - 1.0 * idle_dist)
                )
            else:
                logits[ci] = 2.2 if not motion_active else -3.2
            continue

        live_dtw = dtw_bank.live_templates.get(g, [])
        live_k = per_class.get(g, [])
        if not live_dtw and not live_k:
            continue
        locked_active += 1

        d_score = -4.0
        if live_dtw:
            best_d = min(next(live_distances) for _ in live_dtw)
            d_score = float((1.50 - best_d) / max(0.14, dtw_temp))

        k_score = -4.0
        if live_k:
            std_vs = [(v - mu_room) / sd_room for v in live_k]
            cen = np.mean(std_vs, axis=0)
            c_norm = float(np.linalg.norm(cen)) + 1e-6
            cos_c = float(np.dot(q_c, cen) / (q_norm * c_norm))
            dist_c = float(np.linalg.norm(q_c - cen)) / np.sqrt(float(PHYSICS_DIM))
            cos_nn = max(
                float(np.dot(q_c, sv) / (q_norm * (float(np.linalg.norm(sv)) + 1e-6)))
                for sv in std_vs
            )
            k_score = float((0.60 * cos_c + 0.40 * cos_nn) * eff_scale - 1.2 * dist_c)

        if live_dtw and live_k:
            logits[ci] = 0.35 * d_score + 0.65 * k_score
        elif live_k:
            logits[ci] = k_score
        else:
            logits[ci] = d_score

    return logits, locked_active


def banded_dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 4) -> float:
    """Fast Sakoe-Chiba banded DTW distance between two `(C, T)` multivariate sequences."""
    _, t_a = a.shape
    _, t_b = b.shape
    eff_band = max(int(band), abs(t_a - t_b))
    a2 = np.sum(a * a, axis=0)[:, None]
    b2 = np.sum(b * b, axis=0)[None, :]
    cost = np.maximum(0.0, a2 + b2 - 2.0 * (a.T @ b))

    inf = 1e12
    prev = np.full(t_b + 1, inf, dtype=np.float64)
    curr = np.full(t_b + 1, inf, dtype=np.float64)
    prev[0] = 0.0

    for i in range(1, t_a + 1):
        curr.fill(inf)
        j_lo = max(1, i - eff_band)
        j_hi = min(t_b, i + eff_band)
        row_cost = cost[i - 1]
        for j in range(j_lo, j_hi + 1):
            c_min = prev[j]
            if prev[j - 1] < c_min:
                c_min = prev[j - 1]
            if curr[j - 1] < c_min:
                c_min = curr[j - 1]
            curr[j] = row_cost[j - 1] + c_min
        prev, curr = curr, prev

    return float(np.sqrt(max(0.0, prev[t_b]) / max(1, t_a + t_b)))


@lru_cache(maxsize=20)
def _dtw_diagonals(band: int) -> tuple[tuple[np.ndarray, ...], ...]:
    """Independent cells on each anti-diagonal of the fixed 20-frame grid."""
    i, j = np.indices((20, 20))
    rows = []
    for diagonal in range(39):
        a, b = np.where((i + j == diagonal) & (np.abs(i - j) <= band))
        rows.append((a, b, a + 1, b + 1))
    return tuple(rows)


def _bank_distances(query: np.ndarray, templates: list[np.ndarray], band: int) -> np.ndarray:
    """Evaluate the scalar DTW recurrence across all templates in one pass."""
    if not templates:
        return np.empty(0)
    bank = np.stack([downsample_dtw_20(t) for t in templates])
    squares = np.sum(query * query, axis=0)[:, None] + np.sum(bank * bank, axis=1)[:, None, :]
    cost = np.maximum(0, squares - 2.0 * (query.T @ bank)).transpose(1, 2, 0)
    dp = np.full((21, 21, len(bank)), 1e12, dtype=np.float64)
    dp[0, 0] = 0
    for a, b, i, j in _dtw_diagonals(max(0, band)):
        dp[i, j] = cost[a, b] + np.minimum(dp[a, b], np.minimum(dp[a, j], dp[i, b]))
    return np.sqrt(dp[-1, -1] / 40.0)


class DTWTemplateBank:
    """Per-class Sakoe-Chiba banded DTW trajectory template bank with live Room Lock updates."""

    def __init__(
        self,
        band: int = 4,
        temperature: float = 0.42,
        max_live_per_class: int = 6,
    ) -> None:
        self.band = int(band)
        self.temperature = float(max(0.05, temperature))
        self.max_live_per_class = int(max(1, max_live_per_class))
        self.base_templates: dict[PingGesture, list[np.ndarray]] = {g: [] for g in PING_GESTURES}
        self.live_templates: dict[PingGesture, list[np.ndarray]] = {g: [] for g in PING_GESTURES}

    @property
    def has_templates(self) -> bool:
        return any(self.base_templates[g] or self.live_templates[g] for g in PING_GESTURES)

    @property
    def live_count(self) -> int:
        return sum(len(self.live_templates[g]) for g in PING_GESTURES)

    def fit_medoids(
        self,
        trajs_6: np.ndarray,
        labels: np.ndarray,
        medoids_per_class: int = 2,
    ) -> DTWTemplateBank:
        for cls_i, g in enumerate(PING_GESTURES):
            idx = np.where(labels == cls_i)[0]
            if idx.size == 0:
                self.base_templates[g] = []
                continue
            subset = np.asarray(trajs_6[idx], dtype=np.float32)
            n = subset.shape[0]
            if n <= medoids_per_class:
                self.base_templates[g] = [subset[k].copy() for k in range(n)]
                continue
            flat = subset.reshape(n, -1)
            dist_mat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2)
            med1 = int(np.argmin(dist_mat.sum(axis=1)))
            chosen = [med1]
            while len(chosen) < medoids_per_class:
                min_to_chosen = np.min(dist_mat[:, chosen], axis=1)
                scores = min_to_chosen - 0.35 * (dist_mat.mean(axis=1))
                scores[chosen] = -1e9
                chosen.append(int(np.argmax(scores)))
            self.base_templates[g] = [subset[k].copy() for k in chosen]
        return self

    def add_live_template(self, gesture: PingGesture, traj_6: np.ndarray) -> None:
        arr = np.asarray(traj_6, dtype=np.float32).copy()
        bucket = self.live_templates[gesture]
        bucket.append(arr)
        if len(bucket) > self.max_live_per_class:
            bucket.pop(0)

    def reset_live(self) -> None:
        self.live_templates = {g: [] for g in PING_GESTURES}

    def predict_logits(self, traj_6: np.ndarray, live_boost: float = 0.85) -> np.ndarray:
        q = downsample_dtw_20(np.asarray(traj_6, dtype=np.float32))
        logits = np.full(len(PING_GESTURES), -4.0, dtype=np.float32)
        templates = [t for g in PING_GESTURES for t in (*self.base_templates[g], *self.live_templates[g])]
        distances = _bank_distances(q, templates, self.band)
        offset = 0
        for ci, g in enumerate(PING_GESTURES):
            mid = offset + len(self.base_templates[g])
            end = mid + len(self.live_templates[g])
            if end > offset:
                distances[mid:end] *= live_boost
                logits[ci] = -distances[offset:end].min() / self.temperature
            offset = end
        return logits

    def to_arrays(self, prefix: str = "dtw") -> dict[str, np.ndarray]:
        payload: dict[str, np.ndarray] = {
            f"{prefix}_band": np.asarray([self.band], dtype=np.int32),
            f"{prefix}_temp": np.asarray([self.temperature], dtype=np.float32),
        }
        for ci, g in enumerate(PING_GESTURES):
            base = self.base_templates[g]
            if base:
                payload[f"{prefix}_base_{ci}"] = np.stack(base, axis=0).astype(np.float32)
            live = self.live_templates[g]
            if live:
                payload[f"{prefix}_live_{ci}"] = np.stack(live, axis=0).astype(np.float32)
        return payload

    def load_arrays(self, data: Any, prefix: str = "dtw", load_base: bool = True, load_live: bool = True) -> None:
        if f"{prefix}_band" in data.files:
            self.band = int(np.asarray(data[f"{prefix}_band"]).reshape(-1)[0])
        if f"{prefix}_temp" in data.files:
            self.temperature = float(max(0.05, np.asarray(data[f"{prefix}_temp"]).reshape(-1)[0]))
        for ci, g in enumerate(PING_GESTURES):
            if load_base and f"{prefix}_base_{ci}" in data.files:
                arr = np.asarray(data[f"{prefix}_base_{ci}"], dtype=np.float32)
                self.base_templates[g] = [arr[k].copy() for k in range(arr.shape[0])]
            if load_live and f"{prefix}_live_{ci}" in data.files:
                arr = np.asarray(data[f"{prefix}_live_{ci}"], dtype=np.float32)
                self.live_templates[g] = [arr[k].copy() for k in range(arr.shape[0])]
