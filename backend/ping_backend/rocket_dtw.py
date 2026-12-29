"""Pure-NumPy multi-scale MiniROCKET, 72-d kinematics, and Sakoe-Chiba banded DTW matcher.

Runs strictly on CPU in pure `numpy` (< 2.5 ms total per burst/window on MacBook Air M4).
Shared identically between `ml/` training/evaluation and `backend/` live hybrid inference.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .config import SPEED_OF_SOUND_CM_S
from .features import WINDOW_FRAMES, align_motion_window, pad_or_center_crop_time
from .schemas import PING_GESTURES, PingGesture

TRAJ_CHANNELS = 12
DTW_CHANNELS = 6
_GESTURE_TO_IDX: dict[PingGesture, int] = {g: i for i, g in enumerate(PING_GESTURES)}


def extract_12ch_trajectory(
    doppler_l: np.ndarray,
    doppler_r: np.ndarray,
    complex_fast: np.ndarray,
    room_mu: np.ndarray,
    room_sigma: np.ndarray,
    doppler_l_mu: float,
    doppler_r_mu: float,
    guard_ratio: np.ndarray | float | None = None,
    f_left: float = 17_600.0,
    f_right: float = 18_400.0,
    cw_spec_max_hz: float = 160.0,
    align_motion: bool = True,
    target_t: int = WINDOW_FRAMES,
) -> np.ndarray:
    """Builds the `(12, 40)` float32 trajectory tensor for MiniROCKET + DTW + kinematics."""
    dl = pad_or_center_crop_time(np.asarray(doppler_l, dtype=np.float32), target_t)
    dr = pad_or_center_crop_time(np.asarray(doppler_r, dtype=np.float32), target_t)
    zf = pad_or_center_crop_time(np.asarray(complex_fast, dtype=np.complex64), target_t)

    if align_motion:
        dl, dr, zf, _ = align_motion_window(dl, dr, zf, doppler_l_mu, doppler_r_mu)

    dl = np.maximum(0.0, dl).astype(np.float64)
    dr = np.maximum(0.0, dr).astype(np.float64)
    f_bins = dl.shape[1]
    freqs = np.linspace(-cw_spec_max_hz, cw_spec_max_hz, f_bins, dtype=np.float64)
    pos_m = freqs >= 18.0
    neg_m = freqs <= -18.0
    band_m = pos_m | neg_m

    mu_l = max(float(doppler_l_mu), 1e-6)
    mu_r = max(float(doppler_r_mu), 1e-6)

    el_pos = np.sum(dl[:, pos_m], axis=1)
    el_neg = np.sum(dl[:, neg_m], axis=1)
    er_pos = np.sum(dr[:, pos_m], axis=1)
    er_neg = np.sum(dr[:, neg_m], axis=1)
    el_tot = el_pos + el_neg
    er_tot = er_pos + er_neg

    # Log-normalized directional Doppler energies
    ch_el_pos = np.log1p(el_pos / mu_l)
    ch_el_neg = np.log1p(el_neg / mu_l)
    ch_er_pos = np.log1p(er_pos / mu_r)
    ch_er_neg = np.log1p(er_neg / mu_r)

    f_band = freqs[band_m]
    bl = dl[:, band_m]
    br = dr[:, band_m]
    sl = np.sum(bl, axis=1)
    sr = np.sum(br, axis=1)
    vel_l = np.where(sl > 1e-12, (bl @ f_band) / (sl + 1e-12), 0.0) * (SPEED_OF_SOUND_CM_S / (2.0 * f_left))
    vel_r = np.where(sr > 1e-12, (br @ f_band) / (sr + 1e-12), 0.0) * (SPEED_OF_SOUND_CM_S / (2.0 * f_right))
    vel_mean = (el_tot * vel_l + er_tot * vel_r) / (el_tot + er_tot + 1e-12)

    # Normalized stereo lateral balance using calibrated ratios (fair across L/R speaker skew)
    rl = el_tot / mu_l
    rr = er_tot / mu_r
    lr_bal = (rr - rl) / (rr + rl + 1e-6)
    tot_dop_ratio = np.log1p(np.maximum(rl, rr))

    # FMCW prominence per frame
    rmu = np.asarray(room_mu, dtype=np.float64).reshape(1, -1)
    rsig = np.maximum(np.asarray(room_sigma, dtype=np.float64).reshape(1, -1), 1e-3)
    mag = np.abs(zf).astype(np.float64)
    if rmu.shape[1] == mag.shape[1]:
        z_f = np.maximum(0.0, (mag - rmu) / rsig)
    else:
        z_f = np.maximum(0.0, mag / (np.median(mag, axis=1, keepdims=True) + 1e-3))
    fmcw_prom = np.log1p(np.max(z_f, axis=1))

    # Ultrasonic-to-broadband guard ratio (if scalar/array provided; fallback = calibrated Doppler envelope)
    if guard_ratio is None:
        ch_guard = tot_dop_ratio.copy()
    elif np.ndim(guard_ratio) == 0:
        ch_guard = np.full(target_t, float(np.log1p(max(0.0, float(guard_ratio)))), dtype=np.float64)
    else:
        g_arr = pad_or_center_crop_time(np.asarray(guard_ratio, dtype=np.float64), target_t)
        ch_guard = np.log1p(np.maximum(0.0, g_arr))

    # Spectral crest factor across Doppler sidebands (high for crisp hand, flat for broadband noise)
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


def extract_6ch_dtw_trajectory(traj_12: np.ndarray) -> np.ndarray:
    """Projects `(12, T)` trajectory into z-normalized `(6, T)` DTW template space."""
    t = np.asarray(traj_12, dtype=np.float32)
    pos_e = 0.5 * (t[0] + t[2])
    neg_e = 0.5 * (t[1] + t[3])
    raw = np.stack([t[4], t[5], t[7], pos_e, neg_e, t[9]], axis=0)
    mu = raw.mean(axis=1, keepdims=True)
    sd = np.maximum(raw.std(axis=1, keepdims=True), 1e-3)
    return ((raw - mu) / sd).astype(np.float32)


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


def extract_rich_kinematics(traj_12: np.ndarray) -> np.ndarray:
    """Extracts 72 physics-grounded kinematic features from `(12, 40)` trajectory."""
    t = np.asarray(traj_12, dtype=np.float32)
    c_len, t_len = t.shape
    half = t_len // 2

    # 1. Per-channel summary quantiles (12 * 4 = 48)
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

    # 2. Early vs late L/R energy handoff (4)
    feats.extend([
        float(np.mean(el_tot[:half])),
        float(np.mean(el_tot[half:])),
        float(np.mean(er_tot[:half])),
        float(np.mean(er_tot[half:])),
    ])

    # 3. Signed velocity dominance pos / (pos + neg) (3)
    pos_l, neg_l = float(np.sum(t[0])), float(np.sum(t[1]))
    pos_r, neg_r = float(np.sum(t[2])), float(np.sum(t[3]))
    feats.extend([
        pos_l / (pos_l + neg_l + 1e-6),
        pos_r / (pos_r + neg_r + 1e-6),
        (pos_l + pos_r) / (pos_l + pos_r + neg_l + neg_r + 1e-6),
    ])

    # 4. Sign reversal counts (4)
    feats.extend([
        _count_sign_reversals(vel_m, 0.18),
        _count_sign_reversals(vel_l, 0.18),
        _count_sign_reversals(vel_r, 0.18),
        _count_sign_reversals(lr_b, 0.12),
    ])

    # 5. Burst count, inter-burst gap, burst width, active fraction (4)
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

    # 6. L<->R cross-correlation lag peak (2)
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

    # 7. Lateral balance vs velocity quadrature (orbit!), span, delta (3)
    lrb_c = lr_b - float(np.mean(lr_b))
    vm_c = vel_m - float(np.mean(vel_m))
    quad_corr = float(np.dot(lrb_c, vm_c) / (float(np.linalg.norm(lrb_c) * np.linalg.norm(vm_c)) + 1e-6))
    lr_span = float(np.max(lr_b) - np.min(lr_b))
    lr_delta = float(np.mean(lr_b[half:]) - np.mean(lr_b[:half]))
    feats.extend([abs(quad_corr), lr_span, lr_delta])

    # 8. Energy centroid time, velocity dynamic range, FMCW stillness ratio, L/R corr (4)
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
    """Deterministic pure-NumPy multi-scale MiniROCKET + 72-d kinematics (`576` features total).

    Uses the canonical 84 ternary `{-1, +2}` kernels of length 9 across dilations `{1, 2, 4}`,
    extracting PPV (Proportion of Positive Values) and Max per kernel (`84 * 3 * 2 = 504` features).
    """

    def __init__(
        self,
        in_channels: int = TRAJ_CHANNELS,
        dilations: tuple[int, ...] = (1, 2, 4),
        seed: int = 2026,
    ) -> None:
        self.in_channels = int(in_channels)
        self.dilations = tuple(int(d) for d in dilations)
        self.seed = int(seed)

        # Canonical C(9, 3) = 84 MiniROCKET binary/ternary kernels
        combos = list(itertools.combinations(range(9), 3))
        rng = np.random.default_rng(self.seed)
        # Randomly assign each kernel to a channel mix (2-3 active channels) for fast multivariate mixing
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
        # Fixed zero-centered biases spread across quantiles [-0.45, +0.45]
        self.biases = np.linspace(-0.45, 0.45, len(combos), dtype=np.float32)
        rng.shuffle(self.biases)

    @property
    def num_features(self) -> int:
        return len(self.biases) * len(self.dilations) * 2 + 72

    def transform_one(self, traj_12: np.ndarray) -> np.ndarray:
        """Transforms a single `(12, T)` trajectory into a `(576,)` float32 feature vector."""
        x = np.asarray(traj_12, dtype=np.float32)
        # Per-channel z-norm stabilizes cross-room scale shifts before convolutions
        mu = x.mean(axis=1, keepdims=True)
        sd = np.maximum(x.std(axis=1, keepdims=True), 1e-3)
        xn = (x - mu) / sd
        c_len, t_len = xn.shape

        rocket_parts: list[np.ndarray] = []
        k_flat = self.kernels.reshape(self.kernels.shape[0], -1)  # (84, C*9)
        for d in self.dilations:
            eff_len = 8 * d + 1
            if eff_len > t_len:
                pad_tot = eff_len - t_len
                xp = np.pad(xn, ((0, 0), (pad_tot // 2, pad_tot - pad_tot // 2)), mode="edge")
            else:
                pad_half = (eff_len - 1) // 2
                xp = np.pad(xn, ((0, 0), (pad_half, pad_half)), mode="edge")
            # Build strided `(N_win, C*9)` matrix cleanly via indexing
            n_win = xp.shape[1] - eff_len + 1
            idx = np.arange(n_win)[:, None] + (np.arange(9) * d)[None, :]
            # Gather: (C, N_win, 9) -> (N_win, C*9)
            patches = xp[:, idx].transpose(1, 0, 2).reshape(n_win, c_len * 9)
            # Single BLAS matmul for all 84 kernels simultaneously!
            resp = patches @ k_flat.T - self.biases[None, :]  # (N_win, 84)
            ppv = (resp > 0.0).mean(axis=0).astype(np.float32)
            mx = resp.max(axis=0).astype(np.float32)
            rocket_parts.append(ppv)
            rocket_parts.append(mx)

        kin = extract_rich_kinematics(x)
        out = np.concatenate([*rocket_parts, kin], axis=0).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_batch(self, trajs: np.ndarray) -> np.ndarray:
        return np.stack([self.transform_one(t) for t in trajs], axis=0).astype(np.float32)


def extract_room_signature(traj_12: np.ndarray) -> np.ndarray:
    """168-d room-matching signature: 72-d kinematics + 12x8 temporal envelope summary."""
    t = np.asarray(traj_12, dtype=np.float32)
    k72 = extract_rich_kinematics(t)
    c_len, t_len = t.shape
    if t_len == 40:
        t8 = t.reshape(c_len, 8, 5).mean(axis=2).reshape(-1)
    else:
        src_x = np.linspace(0.0, 1.0, t_len, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, 8, dtype=np.float64)
        t8 = np.stack([np.interp(dst_x, src_x, t[c]) for c in range(c_len)], axis=0).reshape(-1)
    return np.nan_to_num(
        np.concatenate([k72, t8.astype(np.float32)], axis=0),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)


def compute_room_match_logits(
    traj_6: np.ndarray,
    kin_vec: np.ndarray,
    dtw_bank: DTWTemplateBank,
    live_kin_templates: dict[PingGesture, list[np.ndarray]],
    idle_kin_baseline: np.ndarray | None = None,
    dtw_temp: float = 0.34,
    kin_scale: float = 6.0,
    motion_active: bool = True,
) -> tuple[np.ndarray, int]:
    """Sharp room-first logits blending live DTW trajectories + room-standardized cosine similarity.

    Standardizing across all locked live shots cancels the common positive-energy offset so
    every gesture points in a distinct direction (`wave != push != pull != hold != ...`).
    Returns `(logits_8, num_locked_non_idle_gestures)`.
    """
    q_dtw = np.asarray(traj_6, dtype=np.float32)
    q_raw = np.asarray(kin_vec, dtype=np.float32)

    # Collect matching-dimension live templates across all non-idle classes for room standardization
    all_vecs: list[np.ndarray] = []
    for g in PING_GESTURES:
        if g == "idle":
            continue
        for tk in live_kin_templates.get(g, []):
            if tk.size == q_raw.size:
                all_vecs.append(tk)

    use_std = len(all_vecs) >= 2
    if use_std:
        mat = np.stack(all_vecs, axis=0)
        mu_room = mat.mean(axis=0)
        sd_room = np.maximum(mat.std(axis=0), 0.25)
        q_c = (q_raw - mu_room) / sd_room
    elif idle_kin_baseline is not None and idle_kin_baseline.size == q_raw.size:
        mu_room = idle_kin_baseline
        sd_room = np.ones_like(q_raw)
        q_c = q_raw - mu_room
    else:
        mu_room = np.zeros_like(q_raw)
        sd_room = np.ones_like(q_raw)
        q_c = q_raw
    q_norm = float(np.linalg.norm(q_c)) + 1e-6

    logits = np.full(len(PING_GESTURES), -4.5, dtype=np.float32)
    locked_active = 0

    for ci, g in enumerate(PING_GESTURES):
        if g == "idle":
            if idle_kin_baseline is not None and idle_kin_baseline.size == q_raw.size:
                idle_dist = float(np.linalg.norm(q_raw - idle_kin_baseline)) / (
                    float(np.linalg.norm(idle_kin_baseline)) + 4.0
                )
                logits[ci] = (
                    float(2.8 - 2.6 * idle_dist)
                    if not motion_active
                    else float(-2.6 - 1.0 * idle_dist)
                )
            else:
                logits[ci] = 2.0 if not motion_active else -2.6
            continue

        live_dtw = dtw_bank.live_templates.get(g, [])
        live_kin = [tk for tk in live_kin_templates.get(g, []) if tk.size == q_raw.size]
        if not live_dtw and not live_kin:
            continue
        locked_active += 1

        d_score = -4.0
        if live_dtw:
            best_d = min(banded_dtw_distance(q_dtw, tmpl, band=dtw_bank.band) for tmpl in live_dtw)
            d_score = float((1.55 - best_d) / max(0.12, dtw_temp))

        k_score = -4.0
        if live_kin:
            best_cos = -1.0
            for tk in live_kin:
                t_c = (tk - mu_room) / sd_room
                cos = float(np.dot(q_c, t_c) / (q_norm * (float(np.linalg.norm(t_c)) + 1e-6)))
                if cos > best_cos:
                    best_cos = cos
            k_score = float(best_cos * kin_scale)

        if live_dtw and live_kin:
            logits[ci] = 0.35 * d_score + 0.65 * k_score
        elif live_kin:
            logits[ci] = k_score
        else:
            logits[ci] = d_score

    return logits, locked_active


def banded_dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 4) -> float:
    """Fast Sakoe-Chiba banded DTW distance between two `(C, T)` multivariate sequences."""
    _, t_a = a.shape
    _, t_b = b.shape
    eff_band = max(int(band), abs(t_a - t_b))
    # Precompute pairwise squared Euclidean cost matrix (T_a, T_b)
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a^T b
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
        """Selects up to `medoids_per_class` representative real trajectories per class."""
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
            # Compute mean vector distances quickly to pick diverse medoids (no O(n^2) DTW stall)
            flat = subset.reshape(n, -1)
            dist_mat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2)
            med1 = int(np.argmin(dist_mat.sum(axis=1)))
            chosen = [med1]
            while len(chosen) < medoids_per_class:
                # Pick farthest-from-chosen central candidate for coverage of fast/slow reps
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
        """Returns 8-class similarity logits (`-min_dtw_dist / temperature`)."""
        q = np.asarray(traj_6, dtype=np.float32)
        logits = np.full(len(PING_GESTURES), -4.0, dtype=np.float32)
        for ci, g in enumerate(PING_GESTURES):
            best = 1e9
            for tmpl in self.base_templates[g]:
                d = banded_dtw_distance(q, tmpl, band=self.band)
                if d < best:
                    best = d
            for tmpl in self.live_templates[g]:
                # Slight bonus for room-matched live templates captured during Viva Room Lock
                d = banded_dtw_distance(q, tmpl, band=self.band) * live_boost
                if d < best:
                    best = d
            if best < 1e8:
                logits[ci] = float(-best / self.temperature)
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
