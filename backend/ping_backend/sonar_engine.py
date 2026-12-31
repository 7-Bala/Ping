"""Phase 6 100 Hz Sub-Frame Multi-Tone Stereo CW-Doppler (MRC + LLAP I/Q) + FMCW acoustic engine."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, cheby1, iirnotch, sosfilt, tf2sos
from scipy.signal.windows import hann, tukey

from .config import (
    ENV_MODES,
    ENVIRONMENT_PROFILES,
    SPEED_OF_SOUND_CM_S,
    EnvironmentMode,
    EnvironmentName,
    EnvironmentProfile,
    SonarConfig,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SonarFrame:
    """Processed 100 Hz sub-frame Multi-Tone Stereo CW-Doppler + FMCW frame."""

    timestamp: float
    frame_index: int
    locked: bool
    direct_bin: int
    raw_mag: np.ndarray
    z_fast: np.ndarray
    z_slow: np.ndarray
    fast_mag: np.ndarray
    fast_energy_z: np.ndarray
    sonar_row: list[float]  # 64-bin normalized [0..1] display slice
    calibrating: bool
    calibration_progress: float
    calibrated: bool
    gross_motion_z: float
    # Phase 2.5 noise-immunity diagnostics
    environment_mode: EnvironmentMode
    active_environment: EnvironmentName
    profile: EnvironmentProfile
    guard_rms: float
    ambient_noise_db: float
    noise_gated: bool
    # Phase 2.6 / 6 Stereo CW-Doppler features (MRC-combined over 2 tones/side)
    e_l_pos: float
    e_l_neg: float
    e_r_pos: float
    e_r_neg: float
    vel_l_cms: float
    vel_r_cms: float
    lr_balance: float  # [-1 Left .. +1 Right]
    doppler_ratio_l: float
    doppler_ratio_r: float
    doppler_ratio: float
    doppler_spec_l: np.ndarray  # 32-bin -160..+160 Hz MRC normalized slice
    doppler_spec_r: np.ndarray  # 32-bin -160..+160 Hz MRC normalized slice
    cw_r_slow: complex  # DC-removed slow Right CW I/Q for NeuroKit2 breathing
    left_snr_db: float
    right_snr_db: float
    stereo_mode: bool
    # Phase 6 100 Hz sub-frame kinematics & ultrasonic-to-broadband guard ratio
    subframe_kinematics: np.ndarray = field(
        default_factory=lambda: np.zeros((4, 8), dtype=np.float32)
    )
    ultrasonic_guard_ratio: float = 1.0
    # Phase 9 Fan/Clutter DSP Shield & Speaker Volume/Clipping Diagnostics
    near_field_ratio: float = 1.0
    far_field_clutter_db: float = -60.0
    fan_detected_hz: float | None = None
    clutter_suppression_db: float = 0.0
    peak_abs: float = 0.0
    imd_db: float = -45.0
    tx_health: dict[str, object] = field(
        default_factory=lambda: {
            "status": "optimal",
            "peakAbs": 0.0,
            "imdDb": -45.0,
            "lSnrDb": 0.0,
            "rSnrDb": 0.0,
            "recommendation": "Signal clean — keep speaker volume near 70–80%.",
        }
    )


def _tukey_win(cfg: SonarConfig) -> np.ndarray:
    return tukey(cfg.n_samples, alpha=cfg.tukey_alpha).astype(np.float64)


def _downsample_64(values: np.ndarray, out_bins: int) -> list[float]:
    if values.size == 0:
        return [0.0] * out_bins
    src_x = np.linspace(0.0, 1.0, values.size, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, out_bins, dtype=np.float64)
    sampled = np.interp(dst_x, src_x, values)
    return [float(min(1.0, max(0.0, v))) for v in sampled]


def _downsample_spectrum(freqs: np.ndarray, power: np.ndarray, max_hz: float, bins: int) -> np.ndarray:
    """Resamples centered complex FFT power spectrum over [-max_hz, +max_hz] into `bins` floats."""
    mask = (freqs >= -max_hz) & (freqs <= max_hz)
    if not np.any(mask):
        return np.zeros(bins, dtype=np.float32)
    f_sub = freqs[mask]
    p_sub = power[mask]
    grid = np.linspace(-max_hz, max_hz, bins, dtype=np.float64)
    return np.interp(grid, f_sub, p_sub).astype(np.float32)


class MockSonarSource:
    """2D physics-accurate multi-tone stereo speaker (L x=-12 cm, R x=+12 cm -> mic x=0) synthesizer.

    Emits all 4 exact-integer CW tones (`f_left_tones`, `f_right_tones`) plus FMCW chirp echoes
    so the real 100 Hz sub-frame MRC demodulator, LLAP static-vector filter, matched filter,
    NeuroKit2 estimator, and hybrid classifier execute end-to-end.
    """

    LEFT_SPK_X = -12.0
    RIGHT_SPK_X = 12.0

    def __init__(
        self,
        cfg: SonarConfig,
        scripted: bool = True,
        noise_profile: EnvironmentName = "balanced",
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.scripted = scripted
        self.noise_profile: EnvironmentName = noise_profile
        self._rng = np.random.default_rng(seed)
        self._t_local = np.arange(cfg.n_samples, dtype=np.float64) / cfg.fs
        self._tukey = _tukey_win(cfg)
        self._slope = cfg.bandwidth_hz / cfg.chirp_dur
        self._frame_idx = 0
        self._direct_delay_samples = 8

        self.breathing_bpm: float = 15.0
        self.chest_cm: float = 48.0
        self.chest_amp_cm: float = 0.11
        self.present: bool = True
        self._suppress_hand: bool = False
        self._pending_claps: deque[float] = deque()

        self._manual_target_fn: object | None = None
        self._manual_hand_xz: tuple[float, float] | None = None
        self._manual_hand_gain: float = 0.42

    def set_target(self, hand_cm: float | None, gain: float = 0.42, x_cm: float = 0.0) -> None:
        self.scripted = False
        self._manual_target_fn = None
        self._manual_hand_xz = None if hand_cm is None else (x_cm, hand_cm)
        self._manual_hand_gain = gain

    def set_trajectory(self, fn: object) -> None:
        self.scripted = False
        self._manual_target_fn = fn

    def set_noise_profile(self, profile: EnvironmentName) -> None:
        self.noise_profile = profile

    def inject_clap(self, amplitude: float = 0.90) -> None:
        self._pending_claps.append(max(0.1, min(1.5, float(amplitude))))

    def set_calibrating_quiet(self, quiet: bool) -> None:
        self._suppress_hand = quiet

    def _fmcw_echo(self, delay_cm: float, gain: float) -> np.ndarray:
        extra_s = (2.0 * delay_cm) / SPEED_OF_SOUND_CM_S
        delay_s = self._direct_delay_samples / self.cfg.fs + extra_s
        tau = (self._t_local - delay_s) % self.cfg.chirp_dur
        phase = 2.0 * np.pi * (self.cfg.f_start * tau + 0.5 * self._slope * tau * tau)
        idx = (tau / self.cfg.chirp_dur) * (self.cfg.n_samples - 1)
        env = np.interp(idx, np.arange(self.cfg.n_samples, dtype=np.float64), self._tukey)
        return gain * env * np.cos(phase)

    def _cw_echo(self, t_abs: np.ndarray, freq: float, path_cm: np.ndarray | float, gain: np.ndarray | float) -> np.ndarray:
        delay_s = self._direct_delay_samples / self.cfg.fs + (path_cm / SPEED_OF_SOUND_CM_S)
        return gain * np.sin(2.0 * np.pi * freq * (t_abs - delay_s))

    def _scripted_xz(self, t_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t0 = float(t_abs[0]) % 36.0
        n = t_abs.size
        zeros = np.zeros(n, dtype=np.float64)
        if t0 < 5.5:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 9.0:
            tau = t_abs % 36.0 - 5.5
            z = 34.0 + 7.5 * np.sin(2.0 * np.pi * 2.0 * tau)
            return zeros, z, np.full(n, 0.36)
        if t0 < 11.2:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 12.6:
            tau = np.clip((t_abs % 36.0 - 11.2) / 1.4, 0.0, 1.0)
            return zeros, 62.0 - 38.0 * tau, np.full(n, 0.40)
        if t0 < 15.0:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 16.4:
            tau = np.clip((t_abs % 36.0 - 15.0) / 1.4, 0.0, 1.0)
            return zeros, 24.0 + 38.0 * tau, np.full(n, 0.40)
        if t0 < 18.8:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 22.0:
            return zeros, np.full(n, 30.0), np.full(n, 0.46)
        if t0 < 24.2:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 25.8:
            tau = t_abs % 36.0 - 24.2
            g1 = np.exp(-((tau - 0.25) / 0.065) ** 2)
            g2 = np.exp(-((tau - 0.65) / 0.065) ** 2)
            g = np.maximum(g1, g2)
            return zeros, 26.0 - 10.0 * g, 0.42 * np.where(g > 0.2, g, 0.0)
        if t0 < 28.0:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 32.0:
            tau = t_abs % 36.0 - 28.0
            ang = 2.0 * np.pi * 0.72 * tau
            return 22.0 * np.cos(ang), 34.0 + 10.0 * np.sin(ang), np.full(n, 0.36)
        if t0 < 33.4:
            tau = np.clip((t_abs % 36.0 - 32.0) / 0.85, 0.0, 1.0)
            active = ((t_abs % 36.0 - 32.0) <= 0.85).astype(np.float64)
            x = -34.0 + 68.0 * tau
            z = np.full(n, 24.0)
            return x, z, 0.42 * active
        return zeros, np.full(n, 35.0), zeros

    def _ambient_noise(self) -> np.ndarray:
        n = self.cfg.n_samples
        if self.noise_profile == "quiet":
            broadband_std = 0.0018
            speech_std = 0.0040
        elif self.noise_profile == "loud":
            broadband_std = 0.062
            speech_std = 0.14
        else:
            broadband_std = 0.013
            speech_std = 0.032

        noise = self._rng.normal(0.0, broadband_std, size=n)
        t = self._t_local
        noise += speech_std * (
            0.55 * np.sin(2.0 * np.pi * 420.0 * t + self._rng.uniform(0, 6.28))
            + 0.35 * np.sin(2.0 * np.pi * 1150.0 * t + self._rng.uniform(0, 6.28))
            + 0.25 * np.sin(2.0 * np.pi * 2400.0 * t + self._rng.uniform(0, 6.28))
        )
        if self._pending_claps:
            amp = self._pending_claps.popleft()
            pos = int(self._rng.integers(n // 8, n // 2))
            decay = np.zeros(n, dtype=np.float64)
            tail_t = np.arange(n - pos, dtype=np.float64) / self.cfg.fs
            decay[pos:] = np.exp(-tail_t / 0.0045)
            noise += amp * decay * self._rng.normal(0.0, 1.0, size=n)
        return noise

    def next_frame(self) -> np.ndarray:
        t_abs = self._frame_idx * self.cfg.chirp_dur + self._t_local
        self._frame_idx += 1

        # 1. Direct speaker-to-mic acoustic coupling (all 4 multi-tone CW carriers + FMCW)
        rx = self._fmcw_echo(0.0, 0.36)
        for fl in self.cfg.f_left_tones:
            rx += self._cw_echo(t_abs, fl, 0.0, 0.32)
        for fr in self.cfg.f_right_tones:
            rx += self._cw_echo(t_abs, fr, 0.0, 0.32)

        # 2. Static room clutter reflections (FMCW)
        rx += self._fmcw_echo(42.0, 0.08) + self._fmcw_echo(72.0, 0.06)

        if self.present:
            # 3. Physically accurate chest breathing
            breath_hz = self.breathing_bpm / 60.0
            chest_disp = self.chest_amp_cm * np.sin(2.0 * np.pi * breath_hz * t_abs)
            chest_z = self.chest_cm + chest_disp
            rx += self._cw_echo(t_abs, self.cfg.f_right_tones[0], 2.0 * chest_z, 0.14)
            rx += self._fmcw_echo(float(np.mean(chest_z)), 0.14)

            # 4. 2D stereo hand reflector
            if not self._suppress_hand:
                if self._manual_target_fn is not None:
                    x_cm, z_cm, h_gain = self._manual_target_fn(t_abs)  # type: ignore[misc]
                elif self.scripted:
                    x_cm, z_cm, h_gain = self._scripted_xz(t_abs)
                elif self._manual_hand_xz is not None:
                    x_cm = np.full(t_abs.size, self._manual_hand_xz[0], dtype=np.float64)
                    z_cm = np.full(t_abs.size, self._manual_hand_xz[1], dtype=np.float64)
                    h_gain = np.full(t_abs.size, self._manual_hand_gain, dtype=np.float64)
                else:
                    x_cm = np.zeros(t_abs.size, dtype=np.float64)
                    z_cm = np.full(t_abs.size, 35.0, dtype=np.float64)
                    h_gain = np.zeros(t_abs.size, dtype=np.float64)

                if float(np.max(h_gain)) > 0.0:
                    d_mic = np.sqrt(x_cm * x_cm + z_cm * z_cm)
                    d_l = np.sqrt((x_cm - self.LEFT_SPK_X) ** 2 + z_cm * z_cm)
                    d_r = np.sqrt((x_cm - self.RIGHT_SPK_X) ** 2 + z_cm * z_cm)
                    path_l = d_l + d_mic
                    path_r = d_r + d_mic
                    att_l = 1.0 / (1.0 + (d_l / 22.0) ** 2.2)
                    att_r = 1.0 / (1.0 + (d_r / 22.0) ** 2.2)
                    for fl in self.cfg.f_left_tones:
                        rx += self._cw_echo(t_abs, fl, path_l, 0.58 * h_gain * att_l)
                    for fr in self.cfg.f_right_tones:
                        rx += self._cw_echo(t_abs, fr, path_r, 0.58 * h_gain * att_r)
                    mean_z = float(np.clip(np.mean(z_cm), self.cfg.min_cm, self.cfg.max_cm))
                    mean_g = float(np.mean(h_gain)) * 0.65
                    rx += self._fmcw_echo(mean_z, mean_g)

        rx += self._ambient_noise()
        return rx.astype(np.float32)


class _ToneDemodState:
    """Phase-continuous baseband I/Q state for one CW tone with LLAP LEVD static-vector tracker."""

    def __init__(self, freq_hz: float, t_block: np.ndarray, lpf_sos: np.ndarray, fft_len: int) -> None:
        self.freq_hz = float(freq_hz)
        self.lo = np.exp(-1j * 2.0 * np.pi * self.freq_hz * t_block)
        self.zi = np.zeros((lpf_sos.shape[0], 2), dtype=np.complex128)
        self.ring = np.zeros(fft_len, dtype=np.complex128)
        self.static_vec: complex | None = None
        self.last_carrier: float = 1e-6


class SonarEngine:
    """Phase 6 100 Hz sub-frame Multi-Tone Stereo CW-Doppler (MRC + LLAP) + FMCW DSP pipeline."""

    def __init__(self, cfg: SonarConfig | None = None) -> None:
        self.cfg = cfg or SonarConfig()
        self._n = self.cfg.n_samples
        self._sub_n = max(1, self._n // max(1, self.cfg.subframe_count))
        t = np.arange(self._n, dtype=np.float64) / self.cfg.fs
        self._tukey = _tukey_win(self.cfg)
        self._slope = self.cfg.bandwidth_hz / self.cfg.chirp_dur

        # Exact integer-cycle orthogonal CW tones (NO windowing -> phase-continuous!)
        cw_l = sum(self.cfg.cw_amp * np.sin(2.0 * np.pi * fl * t) for fl in self.cfg.f_left_tones)
        cw_r = sum(self.cfg.cw_amp * np.sin(2.0 * np.pi * fr * t) for fr in self.cfg.f_right_tones)
        fmcw = (
            self.cfg.fmcw_amp
            * self._tukey
            * np.cos(2.0 * np.pi * (self.cfg.f_start * t + 0.5 * self._slope * t * t))
        )

        # Peak per-channel <= 2*0.30 + 0.20 = 0.80 (strictly capped <= 0.85)
        self._base_tx_left = (cw_l + fmcw).astype(np.float32)
        self._base_tx_right = (cw_r + fmcw).astype(np.float32)
        self._base_tx_mono = (0.5 * (cw_l + cw_r) + fmcw).astype(np.float32)
        self._gain_scale: float = 1.0
        self._stereo_mode: bool = True

        # Stateful 6th-order Butterworth SOS low-pass filters for complex baseband I/Q
        self._cw_lpf_sos = butter(
            self.cfg.cw_lpf_order,
            self.cfg.cw_lpf_hz,
            btype="lowpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._left_states = [
            _ToneDemodState(f, t, self._cw_lpf_sos, self.cfg.cw_fft_len)
            for f in self.cfg.f_left_tones
        ]
        self._right_states = [
            _ToneDemodState(f, t, self._cw_lpf_sos, self.cfg.cw_fft_len)
            for f in self.cfg.f_right_tones
        ]

        # Sharp 64 ms Hann-windowed centered complex FFT (1000 Hz baseband)
        self._cw_win = hann(self.cfg.cw_fft_len).astype(np.float64)
        self._cw_freqs = np.fft.fftshift(
            np.fft.fftfreq(self.cfg.cw_fft_len, d=1.0 / self.cfg.baseband_fs)
        )
        self._cw_carrier_mask = np.abs(self._cw_freqs) <= self.cfg.cw_carrier_hz
        self._cw_pos_mask = (self._cw_freqs >= self.cfg.cw_doppler_min_hz) & (
            self._cw_freqs <= self.cfg.cw_doppler_max_hz
        )
        self._cw_neg_mask = (self._cw_freqs <= -self.cfg.cw_doppler_min_hz) & (
            self._cw_freqs >= -self.cfg.cw_doppler_max_hz
        )
        self._cw_r_slow_bg: complex | None = None

        # Precompute SNR & 3rd-order IMD FFT masks over 1920-pt Hann-windowed rx frame
        self._rx_win = hann(self._n).astype(np.float64)
        self._rx_freqs = np.fft.rfftfreq(self._n, d=1.0 / self.cfg.fs)
        self._snr_left_masks = [np.abs(self._rx_freqs - f) <= 35.0 for f in self.cfg.f_left_tones]
        self._snr_right_masks = [np.abs(self._rx_freqs - f) <= 35.0 for f in self.cfg.f_right_tones]
        self._snr_noise_mask = (self._rx_freqs >= self.cfg.guard_low_hz) & (
            self._rx_freqs <= self.cfg.guard_high_hz
        )
        # Exact 3rd-order IMD product bands between {16.8, 17.4, 18.2, 18.8} kHz (spike on DRC/limiter clip)
        imd_freqs = (16_200.0, 17_600.0, 18_000.0, 19_000.0)
        self._imd_mask = np.zeros_like(self._rx_freqs, dtype=bool)
        for f_imd in imd_freqs:
            self._imd_mask |= np.abs(self._rx_freqs - f_imd) <= 45.0
        self._last_left_snr_db = 0.0
        self._last_right_snr_db = 0.0
        self._last_imd_db = -45.0
        self._peak_history: deque[float] = deque(maxlen=max(10, int(round(1.0 * self.cfg.fps))))

        # Phase 9 strict pre-demodulation >16.0 kHz SOS high-pass filter (order=4, <0.35 dB passband loss)
        self._hp_sos = cheby1(
            self.cfg.hp_order,
            self.cfg.hp_passband_ripple_db,
            self.cfg.hp_cutoff_hz,
            btype="highpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)

        # Stateful continuous 8th-order Butterworth SOS bandpass for FMCW range channel
        self._bp_sos = butter(
            self.cfg.bandpass_order,
            [self.cfg.bandpass_low_hz, self.cfg.bandpass_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2), dtype=np.float64)

        # Guard-band ultrasonic probe (15.0–16.3 kHz) + broadband speech/knock probe (2–12 kHz)
        self._guard_sos = butter(
            self.cfg.guard_order,
            [self.cfg.guard_low_hz, self.cfg.guard_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._guard_zi = np.zeros((self._guard_sos.shape[0], 2), dtype=np.float64)
        self._speech_sos = butter(
            6,
            [self.cfg.speech_low_hz, self.cfg.speech_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._speech_zi = np.zeros((self._speech_sos.shape[0], 2), dtype=np.float64)

        # Single-FFT analytic bandpass + Hann-windowed circular matched filter for FMCW
        ref = fmcw * hann(self._n)
        freqs = np.fft.fftfreq(self._n, d=1.0 / self.cfg.fs)
        band_mask = (freqs >= (self.cfg.f_start - 150.0)) & (freqs <= (self.cfg.f_end + 150.0))
        self._matched_filter = np.zeros(self._n, dtype=np.complex128)
        self._matched_filter[band_mask] = 2.0 * np.conj(np.fft.fft(ref)[band_mask])

        # Frame alignment & locking state
        self._frame_index = 0
        self._direct_candidates: list[int] = []
        self._direct_bin: int | None = None
        self._bg_fast: np.ndarray | None = None
        self._bg_slow: np.ndarray | None = None
        self._startup_cal_done = False

        # Unified Stage-1 Room Calibration (FMCW + Stereo CW Doppler floors)
        n_range = self.cfg.max_bin - self.cfg.min_bin
        self._room_mu = np.zeros(n_range, dtype=np.float64)
        self._room_sigma = np.full(n_range, 0.025, dtype=np.float64)
        self._doppler_l_mu: float = 0.004
        self._doppler_l_sigma: float = 0.002
        self._doppler_r_mu: float = 0.004
        self._doppler_r_sigma: float = 0.002

        self._calibrated = False
        self._calibrating = False
        self._cal_target_frames = 0
        self._cal_buffer: list[np.ndarray] = []
        self._cal_dop_l: list[float] = []
        self._cal_dop_r: list[float] = []
        self._cal_dop_env_100hz: list[float] = []
        self._cal_clutter_vecs: list[np.ndarray] = []
        self._cal_nf_ratios: list[float] = []
        self._cal_ff_dbs: list[float] = []
        self._cal_progress = 0.0

        # Phase 9 / 9.2 calibrated periodic fan blade-pass notch, Rank-2 SVD clutter & idle NF/FF baseline
        self._fan_hz: float | None = None
        self._fan_notch_sos: np.ndarray | None = None
        self._fan_notch_zi: np.ndarray | None = None
        self._clutter_mean: np.ndarray | None = None
        self._clutter_u: np.ndarray | None = None  # (k, 64) right singular vectors
        self._last_clutter_supp_db: float = 0.0
        self._last_near_field_ratio: float = 1.0
        self._last_far_field_db: float = -60.0
        self._idle_nf_ratio: float = 1.0
        self._idle_ff_db: float = -60.0
        self._last_tx_health: dict[str, object] = {
            "status": "optimal",
            "peakAbs": 0.0,
            "imdDb": -45.0,
            "lSnrDb": 0.0,
            "rSnrDb": 0.0,
            "recommendation": "Signal clean — keep speaker volume near 70–80%.",
        }

        # Adaptive environment state & rolling 2.5 s guard/speech RMS history
        self._env_mode: EnvironmentMode = self.cfg.environment_mode
        self._active_env: EnvironmentName = (
            "balanced" if self._env_mode == "auto" else self._env_mode
        )
        self._env_candidate: EnvironmentName = self._active_env
        self._env_candidate_time: float = 0.0
        guard_maxlen = max(12, int(round(self.cfg.ambient_window_sec * self.cfg.fps)))
        self._guard_history: deque[float] = deque(maxlen=guard_maxlen)
        self._speech_history: deque[float] = deque(maxlen=guard_maxlen)
        self._last_ambient_db: float = -60.0
        self._last_frame_ts: float | None = None

        # Audio stream & bounded drop-oldest queue
        self._rx_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self.cfg.queue_maxsize)
        self._stream: object | None = None
        self._tx_cursor = 0
        self._mock_source: MockSonarSource | None = (
            MockSonarSource(self.cfg) if self.cfg.mock_audio else None
        )
        self._running = False
        self._lock = threading.Lock()

    @property
    def tx_left(self) -> np.ndarray:
        return np.clip(self._base_tx_left * self._gain_scale, -0.85, 0.85)

    @property
    def tx_right(self) -> np.ndarray:
        return np.clip(self._base_tx_right * self._gain_scale, -0.85, 0.85)

    @property
    def stereo_mode(self) -> bool:
        return self._stereo_mode

    @property
    def left_snr_db(self) -> float:
        return self._last_left_snr_db

    @property
    def right_snr_db(self) -> float:
        return self._last_right_snr_db

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    @property
    def direct_bin(self) -> int | None:
        return self._direct_bin

    @property
    def environment_mode(self) -> EnvironmentMode:
        return self._env_mode

    @property
    def active_environment(self) -> EnvironmentName:
        return self._active_env

    @property
    def active_profile(self) -> EnvironmentProfile:
        return ENVIRONMENT_PROFILES[self._active_env]

    @property
    def ambient_noise_db(self) -> float:
        return self._last_ambient_db

    @property
    def room_mu(self) -> np.ndarray:
        return self._room_mu.copy()

    @property
    def room_sigma(self) -> np.ndarray:
        return self._room_sigma.copy()

    @property
    def doppler_l_mu(self) -> float:
        return float(self._doppler_l_mu)

    @property
    def doppler_r_mu(self) -> float:
        return float(self._doppler_r_mu)

    @property
    def fan_detected_hz(self) -> float | None:
        return self._fan_hz

    @property
    def clutter_suppression_db(self) -> float:
        return round(float(self._last_clutter_supp_db), 2)

    @property
    def tx_health(self) -> dict[str, object]:
        return dict(self._last_tx_health)

    @property
    def near_field_ratio(self) -> float:
        return round(float(self._last_near_field_ratio), 3)

    @property
    def far_field_clutter_db(self) -> float:
        return round(float(self._last_far_field_db), 1)

    @property
    def idle_near_field_ratio(self) -> float:
        return round(float(self._idle_nf_ratio), 3)

    @property
    def idle_far_field_db(self) -> float:
        return round(float(self._idle_ff_db), 1)

    @property
    def mock_source(self) -> MockSonarSource | None:
        return self._mock_source

    def apply_ultrasonic_highpass(self, raw: np.ndarray, stateful: bool = True) -> np.ndarray:
        """Applies the Phase 9 >16.0 kHz pre-demodulation high-pass filter."""
        arr = np.asarray(raw, dtype=np.float64)
        if stateful:
            out, self._hp_zi = sosfilt(self._hp_sos, arr, zi=self._hp_zi)
            return out
        return np.asarray(sosfilt(self._hp_sos, arr), dtype=np.float64)

    def fit_clutter_model(
        self,
        dop_env_100hz: np.ndarray,
        clutter_vecs: np.ndarray,
        env_fs: float = 100.0,
    ) -> tuple[float | None, np.ndarray | None]:
        """Fits periodic fan blade-pass notch (5.5–18 Hz) and Rank-2 SVD clutter subspace."""
        fan_hz: float | None = None
        env = np.asarray(dop_env_100hz, dtype=np.float64).reshape(-1)
        if env.size >= 40:
            ec = env - float(np.mean(env))
            spec = np.abs(np.fft.rfft(ec * hann(ec.size))) ** 2
            freqs = np.fft.rfftfreq(ec.size, d=1.0 / env_fs)
            band = (freqs >= self.cfg.fan_freq_min_hz) & (freqs <= self.cfg.fan_freq_max_hz)
            if np.any(band):
                b_spec = spec[band]
                b_freqs = freqs[band]
                pk_idx = int(np.argmax(b_spec))
                pk_val = float(b_spec[pk_idx])
                med_val = float(np.median(b_spec)) + 1e-12
                total_ac = float(np.sum(spec[freqs >= 1.0])) + 1e-12
                if (
                    pk_val > 1e-4
                    and pk_val >= self.cfg.fan_prominence_mult * med_val
                    and (pk_val / total_ac) >= 0.08
                ):
                    cand_hz = float(b_freqs[pk_idx])
                    if cand_hz >= self.cfg.fan_freq_min_hz:
                        fan_hz = round(cand_hz, 2)

        clutter_u: np.ndarray | None = None
        clutter_mean: np.ndarray | None = None
        mat = np.asarray(clutter_vecs, dtype=np.float64)
        if mat.ndim == 2 and mat.shape[0] >= 4 and mat.shape[1] >= 4:
            clutter_mean = np.median(mat, axis=0)
            xc = mat - clutter_mean[None, :]
            col_energy = float(np.sum(xc * xc))
            if col_energy > 1e-12:
                _, s_vals, vt = np.linalg.svd(xc, full_matrices=False)
                rank = min(int(self.cfg.svd_clutter_rank), vt.shape[0])
                if rank > 0 and s_vals[0] > 1e-8:
                    clutter_u = vt[:rank].copy()

        self._fan_hz = fan_hz
        if fan_hz is not None and fan_hz < 0.45 * env_fs:
            b_n, a_n = iirnotch(fan_hz, Q=6.0, fs=env_fs)
            self._fan_notch_sos = tf2sos(b_n, a_n)
            self._fan_notch_zi = np.zeros((self._fan_notch_sos.shape[0], 2), dtype=np.float64)
        else:
            self._fan_notch_sos = None
            self._fan_notch_zi = None
        self._clutter_mean = clutter_mean
        self._clutter_u = clutter_u
        return fan_hz, clutter_u

    def apply_clutter_projection(
        self,
        dop_spec_l: np.ndarray,
        dop_spec_r: np.ndarray,
        dop_ratio_raw: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Projects out the calibrated Rank-2 SVD clutter subspace with burst-gated dynamic alpha.

        Applies full suppression on calm idle/fan air, smoothly tapering down during active hand
        motion (`dop_ratio_raw`) so strong near-field reflections are never crushed.
        """
        if self._clutter_u is None or self._clutter_mean is None:
            return dop_spec_l, dop_spec_r, 0.0
        n_l = dop_spec_l.size
        x = np.concatenate([dop_spec_l, dop_spec_r]).astype(np.float64)
        if x.size != self._clutter_mean.size:
            return dop_spec_l, dop_spec_r, 0.0
        xc = x - self._clutter_mean
        proj = (xc @ self._clutter_u.T) @ self._clutter_u
        base_alpha = max(0.0, min(0.90, float(self.cfg.svd_clutter_alpha)))
        if dop_ratio_raw is not None:
            burst_scale = float(np.clip((2.6 - float(dop_ratio_raw)) / 1.4, 0.15, 1.0))
            alpha = base_alpha * burst_scale
        else:
            alpha = base_alpha
        xc_clean = xc - alpha * proj
        e_in = float(np.sum(xc * xc))
        e_out = float(np.sum(xc_clean * xc_clean))
        supp_db = 10.0 * math.log10((e_in + 1e-12) / (e_out + 1e-12)) if e_in > 1e-12 else 0.0
        x_clean = np.maximum(0.0, self._clutter_mean + xc_clean)
        return (
            x_clean[:n_l].astype(np.float32),
            x_clean[n_l:].astype(np.float32),
            float(max(0.0, supp_db)),
        )

    def _compute_tx_health(self, peak_abs: float, imd_db: float, l_snr: float, r_snr: float) -> dict[str, object]:
        if peak_abs >= self.cfg.clipping_peak_thresh or imd_db > self.cfg.imd_warn_db:
            status = "clipping_or_limiter"
            rec = "Clipping or speaker limiter active — lower volume to ~70–80%."
        elif min(l_snr, r_snr) < self.cfg.quiet_snr_db:
            status = "too_quiet"
            rec = "Raise volume or tilt screen toward you"
        else:
            status = "optimal"
            rec = "Signal clean — keep speaker volume near 70–80%."
        return {
            "status": status,
            "peakAbs": round(float(peak_abs), 3),
            "imdDb": round(float(imd_db), 1),
            "lSnrDb": round(float(l_snr), 1),
            "rSnrDb": round(float(r_snr), 1),
            "recommendation": rec,
        }

    def set_environment_mode(self, mode: EnvironmentMode) -> None:
        if mode not in ENV_MODES:
            return
        with self._lock:
            self._env_mode = mode
            if mode != "auto":
                self._active_env = mode
                self._env_candidate = mode
                self._env_candidate_time = 0.0
            self._sync_tx_gain()

    def _sync_tx_gain(self) -> None:
        target = self.active_profile.tx_gain_target
        scale = target / 0.72
        peak_base = max(1e-3, 2.0 * self.cfg.cw_amp + self.cfg.fmcw_amp)
        max_allowed = 0.85 / peak_base
        self._gain_scale = max(0.1, min(max_allowed, scale))

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.cfg.mock_audio:
            self._stereo_mode = True
            logger.info("SonarEngine started in MOCK 100 Hz multi-tone stereo mode (48 kHz)")
            return

        import sounddevice as sd

        out_dev = self.cfg.device_out
        try:
            dev_info = sd.query_devices(out_dev, kind="output")
            max_out_ch = int(dev_info.get("max_output_channels", 1))
        except Exception:
            max_out_ch = 2

        self._stereo_mode = max_out_ch >= 2
        device: tuple[int | str | None, int | str | None] | None = None
        if self.cfg.device_in is not None or self.cfg.device_out is not None:
            device = (self.cfg.device_in, self.cfg.device_out)

        channels: tuple[int, int] | int = (1, 2) if self._stereo_mode else 1

        def _callback(
            indata: np.ndarray,
            outdata: np.ndarray,
            frames: int,
            _time_info: object,
            _status: object,
        ) -> None:
            n = self._n
            c = self._tx_cursor
            end = c + frames
            scale = self._gain_scale

            if self._stereo_mode:
                txl = self._base_tx_left
                txr = self._base_tx_right
                if end <= n:
                    outdata[:, 0] = np.clip(txl[c:end] * scale, -0.85, 0.85)
                    outdata[:, 1] = np.clip(txr[c:end] * scale, -0.85, 0.85)
                    self._tx_cursor = 0 if end == n else end
                else:
                    first = n - c
                    outdata[:first, 0] = np.clip(txl[c:] * scale, -0.85, 0.85)
                    outdata[first:, 0] = np.clip(txl[: frames - first] * scale, -0.85, 0.85)
                    outdata[:first, 1] = np.clip(txr[c:] * scale, -0.85, 0.85)
                    outdata[first:, 1] = np.clip(txr[: frames - first] * scale, -0.85, 0.85)
                    self._tx_cursor = frames - first
            else:
                txm = self._base_tx_mono
                if end <= n:
                    outdata[:, 0] = np.clip(txm[c:end] * scale, -0.85, 0.85)
                    self._tx_cursor = 0 if end == n else end
                else:
                    first = n - c
                    outdata[:first, 0] = np.clip(txm[c:] * scale, -0.85, 0.85)
                    outdata[first:, 0] = np.clip(txm[: frames - first] * scale, -0.85, 0.85)
                    self._tx_cursor = frames - first

            rx = indata[:, 0].copy()
            try:
                self._rx_queue.put_nowait(rx)
            except queue.Full:
                try:
                    self._rx_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._rx_queue.put_nowait(rx)
                except queue.Full:
                    pass

        stream = sd.Stream(
            samplerate=self.cfg.fs,
            blocksize=self._n,
            channels=channels,
            dtype="float32",
            device=device,
            callback=_callback,
        )
        stream.start()
        self._stream = stream
        logger.info(
            "SonarEngine started live 100 Hz multi-tone CoreAudio stream at %d Hz (L=%s, R=%s, stereo=%s)",
            self.cfg.fs,
            self.cfg.f_left_tones,
            self.cfg.f_right_tones,
            self._stereo_mode,
        )

    def stop(self) -> None:
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:  # pragma: no cover
                logger.warning("Error closing audio stream: %s", exc)
        while True:
            try:
                self._rx_queue.get_nowait()
            except queue.Empty:
                break

    def read_next_raw(self, timeout: float = 0.2) -> np.ndarray | None:
        if self.cfg.mock_audio:
            if self._mock_source is None:
                self._mock_source = MockSonarSource(self.cfg)
            return self._mock_source.next_frame()
        try:
            return self._rx_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def start_calibration(self, duration_sec: float | None = None) -> None:
        dur = max(0.4, min(15.0, float(duration_sec or self.cfg.default_calibration_sec)))
        with self._lock:
            self._calibrating = True
            self._cal_progress = 0.0
            self._cal_buffer = []
            self._cal_dop_l = []
            self._cal_dop_r = []
            self._cal_dop_env_100hz = []
            self._cal_clutter_vecs = []
            self._cal_target_frames = max(5, int(round(dur * self.cfg.fps)))
            if self._mock_source is not None:
                self._mock_source.set_calibrating_quiet(True)

    def reset_background(self) -> None:
        with self._lock:
            self._bg_fast = None
            self._bg_slow = None
            self._cw_r_slow_bg = None
            for st in (*self._left_states, *self._right_states):
                st.static_vec = None

    def _classify_raw_env(self, med_guard: float) -> EnvironmentName:
        if not self._calibrated:
            if med_guard >= self.cfg.loud_guard_rms_thresh:
                return "loud"
            if med_guard <= self.cfg.quiet_guard_rms_thresh:
                return "quiet"
            return "balanced"
        sigma_med = float(np.median(self._room_sigma))
        if med_guard >= self.cfg.loud_guard_rms_thresh or sigma_med >= self.cfg.loud_sigma_thresh:
            return "loud"
        if med_guard <= self.cfg.quiet_guard_rms_thresh and sigma_med <= self.cfg.quiet_sigma_thresh:
            return "quiet"
        return "balanced"

    def _update_environment(self, med_guard: float, dt: float) -> EnvironmentName:
        if self._env_mode != "auto":
            self._active_env = self._env_mode
            self._sync_tx_gain()
            return self._active_env

        desired = self._classify_raw_env(med_guard)
        if desired == self._active_env:
            self._env_candidate = desired
            self._env_candidate_time = 0.0
        elif desired == self._env_candidate:
            self._env_candidate_time += dt
            if self._env_candidate_time >= self.cfg.env_switch_hysteresis_sec:
                self._active_env = desired
                self._env_candidate_time = 0.0
                self._sync_tx_gain()
        else:
            self._env_candidate = desired
            self._env_candidate_time = dt

        return self._active_env

    def _mrc_side_spectrum(
        self,
        states: list[_ToneDemodState],
    ) -> tuple[float, float, float, np.ndarray]:
        """Combines 2 orthogonal CW tones per speaker via SNR-weighted Maximal-Ratio Combining."""
        freqs = self._cw_freqs
        pos_m = self._cw_pos_mask
        neg_m = self._cw_neg_mask
        band_m = pos_m | neg_m
        f_band = freqs[band_m]

        specs: list[np.ndarray] = []
        weights: list[float] = []
        vel_num = 0.0
        vel_den = 0.0

        for st in states:
            spec = np.abs(np.fft.fftshift(np.fft.fft(st.ring * self._cw_win))) ** 2
            car_p = float(np.sum(spec[self._cw_carrier_mask])) + 1e-12
            st.last_carrier = car_p
            norm_spec = spec / car_p
            specs.append(norm_spec)
            weights.append(car_p)

            p_b = norm_spec[band_m]
            w_b = float(np.sum(p_b)) * car_p
            if w_b > 1e-12:
                v_tone = float(np.sum(f_band * p_b) / (float(np.sum(p_b)) + 1e-12)) * (
                    SPEED_OF_SOUND_CM_S / (2.0 * st.freq_hz)
                )
                vel_num += w_b * v_tone
                vel_den += w_b

        w_sum = sum(weights) + 1e-12
        mrc = sum((w / w_sum) * sp for w, sp in zip(weights, specs))
        e_pos = float(np.sum(mrc[pos_m]))
        e_neg = float(np.sum(mrc[neg_m]))
        vel = (vel_num / vel_den) if vel_den > 1e-12 else 0.0
        return e_pos, e_neg, vel, mrc

    def _compute_cw_doppler_100hz(
        self, arr: np.ndarray, skip_ring_update: bool = False
    ) -> tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
        complex,
        np.ndarray,
    ]:
        """Runs 100 Hz (4 × 10 ms sub-hop) multi-tone MRC + LLAP LEVD static-vector Doppler."""
        decim = self.cfg.cw_decim
        sub_count = max(1, self.cfg.subframe_count)
        sub_n = self._n // sub_count
        sub_kin = np.zeros((sub_count, 8), dtype=np.float32)

        # Mix & low-pass all 4 tones continuously across the 40 ms block (zero boundary clicks)
        bb_left_all: list[np.ndarray] = []
        bb_right_all: list[np.ndarray] = []
        if not skip_ring_update:
            for st in self._left_states:
                lp, st.zi = sosfilt(self._cw_lpf_sos, arr * st.lo, zi=st.zi)
                bb_left_all.append(lp[::decim])
            for st in self._right_states:
                lp, st.zi = sosfilt(self._cw_lpf_sos, arr * st.lo, zi=st.zi)
                bb_right_all.append(lp[::decim])

        cw_r_slow = 0j
        if not skip_ring_update and bb_right_all:
            # Frame-averaged slow Right CW (primary clean tone) for NeuroKit2 breathing
            cw_r_mean = complex(np.mean(bb_right_all[0]))
            if self._cw_r_slow_bg is None:
                self._cw_r_slow_bg = cw_r_mean
            cw_r_slow = cw_r_mean - self._cw_r_slow_bg
            self._cw_r_slow_bg = (
                (1.0 - self.cfg.slow_bg_alpha) * self._cw_r_slow_bg
                + self.cfg.slow_bg_alpha * cw_r_mean
            )

        e_l_pos = e_l_neg = e_r_pos = e_r_neg = vel_l = vel_r = lr_bal = 0.0
        mrc_l = np.zeros(self.cfg.cw_fft_len, dtype=np.float64)
        mrc_r = np.zeros(self.cfg.cw_fft_len, dtype=np.float64)

        bb_per_sub = max(1, (sub_n // decim))
        for s_idx in range(sub_count):
            if not skip_ring_update:
                s0 = s_idx * bb_per_sub
                s1 = s0 + bb_per_sub
                for st, bb in zip(self._left_states, bb_left_all):
                    seg = bb[s0:s1]
                    if seg.size > 0:
                        # LLAP-style LEVD static-vector tracking (preserves slow drift, subtracts DC)
                        seg_m = complex(np.mean(seg))
                        if st.static_vec is None:
                            st.static_vec = seg_m
                        else:
                            st.static_vec = 0.996 * st.static_vec + 0.004 * seg_m
                        st.ring = np.roll(st.ring, -seg.size)
                        st.ring[-seg.size :] = seg
                for st, bb in zip(self._right_states, bb_right_all):
                    seg = bb[s0:s1]
                    if seg.size > 0:
                        seg_m = complex(np.mean(seg))
                        if st.static_vec is None:
                            st.static_vec = seg_m
                        else:
                            st.static_vec = 0.996 * st.static_vec + 0.004 * seg_m
                        st.ring = np.roll(st.ring, -seg.size)
                        st.ring[-seg.size :] = seg

            elp, eln, vl, ml = self._mrc_side_spectrum(self._left_states)
            erp, ern, vr, mr = self._mrc_side_spectrum(self._right_states)
            elt = elp + eln
            ert = erp + ern
            dr_l = elt / max(self._doppler_l_mu, 1e-6)
            dr_r = ert / max(self._doppler_r_mu, 1e-6)
            lb = float((dr_r - dr_l) / (dr_r + dr_l + 1e-12))
            sub_kin[s_idx] = (elp, eln, erp, ern, vl, vr, lb, max(dr_l, dr_r))

            e_l_pos += elp
            e_l_neg += eln
            e_r_pos += erp
            e_r_neg += ern
            vel_l += vl
            vel_r += vr
            lr_bal += lb
            mrc_l += ml
            mrc_r += mr

        inv_s = 1.0 / float(sub_count)
        e_l_pos *= inv_s
        e_l_neg *= inv_s
        e_r_pos *= inv_s
        e_r_neg *= inv_s
        vel_l *= inv_s
        vel_r *= inv_s
        lr_bal *= inv_s
        mrc_l *= inv_s
        mrc_r *= inv_s

        dop_spec_l = _downsample_spectrum(self._cw_freqs, mrc_l, self.cfg.cw_spec_max_hz, self.cfg.cw_spec_bins)
        dop_spec_r = _downsample_spectrum(self._cw_freqs, mrc_r, self.cfg.cw_spec_max_hz, self.cfg.cw_spec_bins)

        return (
            e_l_pos,
            e_l_neg,
            e_r_pos,
            e_r_neg,
            vel_l,
            vel_r,
            lr_bal,
            dop_spec_l,
            dop_spec_r,
            cw_r_slow,
            sub_kin,
        )

    def _compute_cw_snrs(self, arr: np.ndarray) -> tuple[float, float, float]:
        pwr = np.abs(np.fft.rfft(arr * self._rx_win)) ** 2
        noise_bins = pwr[self._snr_noise_mask]
        noise_med = float(np.median(noise_bins)) + 1e-18 if noise_bins.size else 1e-12
        pk_l = max(
            (float(np.max(pwr[m])) for m in self._snr_left_masks if np.any(m)),
            default=1e-12,
        )
        pk_r = max(
            (float(np.max(pwr[m])) for m in self._snr_right_masks if np.any(m)),
            default=1e-12,
        )
        carrier_ref = max(pk_l, pk_r, 1e-18)
        imd_bins = pwr[self._imd_mask]
        imd_pk = float(np.max(imd_bins)) if imd_bins.size else 1e-18
        imd_db = 10.0 * math.log10(max(1e-18, imd_pk) / carrier_ref)
        return (
            round(10.0 * math.log10(max(1e-18, pk_l) / noise_med), 1),
            round(10.0 * math.log10(max(1e-18, pk_r) / noise_med), 1),
            round(float(max(-90.0, min(0.0, imd_db))), 1),
        )

    def process_frame(self, rx: np.ndarray, timestamp: float | None = None) -> SonarFrame:
        now = time.perf_counter() if timestamp is None else timestamp
        dt = self.cfg.chirp_dur if self._last_frame_ts is None else max(
            0.005, min(0.2, now - self._last_frame_ts)
        )
        self._last_frame_ts = now

        arr = np.asarray(rx, dtype=np.float64)
        if arr.size != self._n:
            padded = np.zeros(self._n, dtype=np.float64)
            copy_n = min(self._n, arr.size)
            padded[:copy_n] = arr[:copy_n]
            arr = padded

        idx = self._frame_index
        self._frame_index += 1

        # 1. Raw pre-filter peak monitor + ultrasonic guard-band (15.0–16.3 kHz) + speech/knock (2–12 kHz)
        frame_peak_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
        self._peak_history.append(frame_peak_abs)
        peak_abs_1s = max(self._peak_history) if self._peak_history else frame_peak_abs

        guard_arr, self._guard_zi = sosfilt(self._guard_sos, arr, zi=self._guard_zi)
        guard_rms = float(np.sqrt(np.mean(guard_arr * guard_arr)))
        speech_arr, self._speech_zi = sosfilt(self._speech_sos, arr, zi=self._speech_zi)
        speech_rms = float(np.sqrt(np.mean(speech_arr * speech_arr)))
        ambient_db = float(20.0 * math.log10(guard_rms + 1e-9))
        self._last_ambient_db = ambient_db

        has_guard_hist = len(self._guard_history) >= 8
        med_guard = float(np.median(self._guard_history)) if self._guard_history else guard_rms
        med_speech = float(np.median(self._speech_history)) if self._speech_history else speech_rms
        self._guard_history.append(guard_rms)
        self._speech_history.append(speech_rms)

        with self._lock:
            active_env = self._update_environment(med_guard, dt)
            profile = ENVIRONMENT_PROFILES[active_env]

        guard_jump = (
            has_guard_hist
            and med_guard > 1e-4
            and guard_rms > profile.transient_mult * med_guard
        )

        # Phase 9 pre-demodulation >16.0 kHz high-pass rejects fan rumble/speech before CW & FMCW DSP
        arr_ultra = self.apply_ultrasonic_highpass(arr, stateful=True)

        # 2. 100 Hz sub-frame Multi-Tone MRC Stereo CW Doppler + LLAP I/Q
        (
            e_l_pos,
            e_l_neg,
            e_r_pos,
            e_r_neg,
            vel_l_cms,
            vel_r_cms,
            lr_balance,
            dop_spec_l,
            dop_spec_r,
            cw_r_slow,
            sub_kin,
        ) = self._compute_cw_doppler_100hz(arr_ultra, skip_ring_update=guard_jump)

        if idx % 5 == 0 or idx == self.cfg.warmup_frames:
            (
                self._last_left_snr_db,
                self._last_right_snr_db,
                self._last_imd_db,
            ) = self._compute_cw_snrs(arr)
        self._last_tx_health = self._compute_tx_health(
            peak_abs_1s, self._last_imd_db, self._last_left_snr_db, self._last_right_snr_db
        )

        # Compute raw pre-suppression Doppler ratio so fan notch & SVD fade down during hand bursts
        e_l_raw_tot = e_l_pos + e_l_neg
        e_r_raw_tot = e_r_pos + e_r_neg
        dop_ratio_raw = max(
            e_l_raw_tot / max(self._doppler_l_mu, 1e-6),
            e_r_raw_tot / max(self._doppler_r_mu, 1e-6),
        )

        # Apply calibrated periodic fan notch (5.5–18 Hz, burst-gated) & dynamic Rank-2 SVD clutter projection
        dop_env_raw = sub_kin[:, 0] + sub_kin[:, 1] + sub_kin[:, 2] + sub_kin[:, 3]
        if (
            self._fan_notch_sos is not None
            and self._fan_notch_zi is not None
            and self._fan_hz is not None
            and self._fan_hz >= self.cfg.fan_freq_min_hz
            and not self._calibrating
        ):
            notched, self._fan_notch_zi = sosfilt(
                self._fan_notch_sos, dop_env_raw.astype(np.float64), zi=self._fan_notch_zi
            )
            raw_notch_scale = float(
                np.clip(
                    (np.mean(np.abs(notched)) + 1e-9) / (np.mean(np.abs(dop_env_raw)) + 1e-9),
                    0.15,
                    1.0,
                )
            )
            notch_gate = float(np.clip((2.6 - dop_ratio_raw) / 1.0, 0.0, 1.0))
            notch_scale = 1.0 - notch_gate * (1.0 - raw_notch_scale)
        else:
            notch_scale = 1.0

        dop_spec_l_raw = dop_spec_l
        dop_spec_r_raw = dop_spec_r
        if not self._calibrating and self._clutter_u is not None:
            dop_spec_l, dop_spec_r, supp_db = self.apply_clutter_projection(
                dop_spec_l, dop_spec_r, dop_ratio_raw=dop_ratio_raw
            )
            self._last_clutter_supp_db = 0.85 * self._last_clutter_supp_db + 0.15 * supp_db

        e_l_tot = (e_l_pos + e_l_neg) * notch_scale
        e_r_tot = (e_r_pos + e_r_neg) * notch_scale
        doppler_ratio_l = e_l_tot / max(self._doppler_l_mu, 1e-6)
        doppler_ratio_r = e_r_tot / max(self._doppler_r_mu, 1e-6)
        doppler_ratio = max(doppler_ratio_l, doppler_ratio_r)

        # Ultrasonic-to-broadband ratio separates true hand echoes from speech/claps/knocks
        speech_jump = speech_rms / max(med_speech, 1e-4)
        guard_jump_ratio = guard_rms / max(med_guard, 1e-4)
        ambient_jump = max(1.0, 0.5 * (speech_jump + guard_jump_ratio))
        ultrasonic_guard_ratio = float(doppler_ratio / ambient_jump)

        # 3. FMCW Range Channel (fed with >16 kHz high-passed audio)
        bp_arr, self._bp_zi = sosfilt(self._bp_sos, arr_ultra, zi=self._bp_zi)
        z = np.fft.ifft(np.fft.fft(bp_arr) * self._matched_filter)
        mag = np.abs(z)

        min_b = self.cfg.min_bin
        max_b = self.cfg.max_bin
        c_min = self.cfg.chest_min_bin - min_b
        c_max = self.cfg.chest_max_bin - min_b
        n_range = max_b - min_b

        if idx < self.cfg.warmup_frames:
            return SonarFrame(
                timestamp=now,
                frame_index=idx,
                locked=False,
                direct_bin=0,
                raw_mag=np.zeros(n_range, dtype=np.float64),
                z_fast=np.zeros(n_range, dtype=np.complex128),
                z_slow=np.zeros(c_max - c_min, dtype=np.complex128),
                fast_mag=np.zeros(n_range, dtype=np.float64),
                fast_energy_z=np.zeros(n_range, dtype=np.float64),
                sonar_row=[0.0] * self.cfg.sonar_bins,
                calibrating=self._calibrating,
                calibration_progress=self._cal_progress,
                calibrated=self._calibrated,
                gross_motion_z=0.0,
                environment_mode=self._env_mode,
                active_environment=active_env,
                profile=profile,
                guard_rms=guard_rms,
                ambient_noise_db=round(ambient_db, 1),
                noise_gated=guard_jump,
                e_l_pos=0.0,
                e_l_neg=0.0,
                e_r_pos=0.0,
                e_r_neg=0.0,
                vel_l_cms=0.0,
                vel_r_cms=0.0,
                lr_balance=0.0,
                doppler_ratio_l=1.0,
                doppler_ratio_r=1.0,
                doppler_ratio=1.0,
                doppler_spec_l=np.zeros(self.cfg.cw_spec_bins, dtype=np.float32),
                doppler_spec_r=np.zeros(self.cfg.cw_spec_bins, dtype=np.float32),
                cw_r_slow=0j,
                left_snr_db=self._last_left_snr_db,
                right_snr_db=self._last_right_snr_db,
                stereo_mode=self._stereo_mode,
                subframe_kinematics=np.zeros((self.cfg.subframe_count, 8), dtype=np.float32),
                ultrasonic_guard_ratio=1.0,
            )

        if self._direct_bin is None:
            peak_bin = int(np.argmax(mag))
            self._direct_candidates.append(peak_bin)
            if len(self._direct_candidates) >= self.cfg.lock_frames:
                self._direct_bin = Counter(self._direct_candidates).most_common(1)[0][0]
                if not self._startup_cal_done and self.cfg.startup_calibration_sec > 0.0:
                    self._startup_cal_done = True
                    self.start_calibration(self.cfg.startup_calibration_sec)
            else:
                return SonarFrame(
                    timestamp=now,
                    frame_index=idx,
                    locked=False,
                    direct_bin=peak_bin,
                    raw_mag=np.zeros(n_range, dtype=np.float64),
                    z_fast=np.zeros(n_range, dtype=np.complex128),
                    z_slow=np.zeros(c_max - c_min, dtype=np.complex128),
                    fast_mag=np.zeros(n_range, dtype=np.float64),
                    fast_energy_z=np.zeros(n_range, dtype=np.float64),
                    sonar_row=[0.0] * self.cfg.sonar_bins,
                    calibrating=self._calibrating,
                    calibration_progress=self._cal_progress,
                    calibrated=self._calibrated,
                    gross_motion_z=0.0,
                    environment_mode=self._env_mode,
                    active_environment=active_env,
                    profile=profile,
                    guard_rms=guard_rms,
                    ambient_noise_db=round(ambient_db, 1),
                    noise_gated=guard_jump,
                    e_l_pos=e_l_pos,
                    e_l_neg=e_l_neg,
                    e_r_pos=e_r_pos,
                    e_r_neg=e_r_neg,
                    vel_l_cms=vel_l_cms,
                    vel_r_cms=vel_r_cms,
                    lr_balance=lr_balance,
                    doppler_ratio_l=doppler_ratio_l,
                    doppler_ratio_r=doppler_ratio_r,
                    doppler_ratio=doppler_ratio,
                    doppler_spec_l=dop_spec_l,
                    doppler_spec_r=dop_spec_r,
                    cw_r_slow=cw_r_slow,
                    left_snr_db=self._last_left_snr_db,
                    right_snr_db=self._last_right_snr_db,
                    stereo_mode=self._stereo_mode,
                    subframe_kinematics=sub_kin,
                    ultrasonic_guard_ratio=ultrasonic_guard_ratio,
                )

        # Direct-path align & phase lock
        z_shift = np.roll(z, -self._direct_bin)
        z0 = z_shift[0]
        z0_mag = float(abs(z0))
        if z0_mag >= 1e-3:
            z_locked = z_shift * (np.conj(z0) / (z0_mag * z0_mag))
        else:
            z_locked = z_shift
        z_range = z_locked[min_b:max_b]
        raw_mag = np.abs(z_range)

        with self._lock:
            if self._bg_fast is None or self._bg_slow is None:
                self._bg_fast = z_range.copy()
                self._bg_slow = z_range.copy()

            z_fast = z_range - self._bg_fast
            z_slow = z_range - self._bg_slow
            fast_mag = np.abs(z_fast)

            if self._calibrated:
                fast_energy_z = np.maximum(0.0, (fast_mag - self._room_mu) / self._room_sigma)
            else:
                med = float(np.median(fast_mag))
                noise_floor = max(med * 1.4826, float(np.std(fast_mag)) * 0.9, 0.03)
                fast_energy_z = np.maximum(0.0, (fast_mag - med) / noise_floor)

            # Broadband impulse gate: a genuine clap/bang spikes the guard/speech bands (15–16.3 kHz
            # or 2–12 kHz). Never self-gate a smooth close-range ultrasonic hand reflection as noise!
            peak_z = float(np.max(fast_energy_z)) if fast_energy_z.size else 0.0
            blast_thresh = max(2.5, 0.35 * peak_z)
            blast_ratio = float(np.mean(fast_energy_z > blast_thresh)) if fast_energy_z.size else 0.0
            is_broadband_blast = (blast_ratio > profile.blast_bin_ratio) and (
                guard_jump_ratio > 1.8 or speech_jump > 2.2
            )
            noise_gated = bool(guard_jump or is_broadband_blast)

            if not noise_gated:
                self._bg_fast = (
                    (1.0 - self.cfg.fast_bg_alpha) * self._bg_fast
                    + self.cfg.fast_bg_alpha * z_range
                )
                self._bg_slow = (
                    (1.0 - self.cfg.slow_bg_alpha) * self._bg_slow
                    + self.cfg.slow_bg_alpha * z_range
                )

            # 4. Unified Room Calibration (FMCW + Multi-Tone Stereo CW Doppler idle floors)
            cal_active = self._calibrating
            cal_progress = self._cal_progress
            if self._calibrating:
                if not noise_gated:
                    self._cal_buffer.append(fast_mag.copy())
                    self._cal_dop_l.append(e_l_tot)
                    self._cal_dop_r.append(e_r_tot)
                    self._cal_dop_env_100hz.extend(float(v) for v in dop_env_raw)
                    self._cal_clutter_vecs.append(
                        np.concatenate([dop_spec_l_raw, dop_spec_r_raw]).astype(np.float64)
                    )
                count = len(self._cal_buffer)
                cal_progress = min(1.0, count / max(1, self._cal_target_frames))
                self._cal_progress = cal_progress
                if count >= self._cal_target_frames:
                    stack = np.vstack(self._cal_buffer)
                    mu = np.median(stack, axis=0)
                    mad = 1.4826 * np.median(np.abs(stack - mu), axis=0)
                    std = np.std(stack, axis=0)
                    med_floor = float(np.median(mad)) * 0.65
                    floor = max(med_floor, float(np.mean(std)) * 0.5, 0.022)
                    p95_spread = np.maximum(0.0, np.percentile(stack, 95, axis=0) - mu)
                    self._room_mu = mu
                    self._room_sigma = np.maximum.reduce([mad, np.full_like(mad, floor), p95_spread * 0.9])

                    dl = np.asarray(self._cal_dop_l, dtype=np.float64)
                    dr = np.asarray(self._cal_dop_r, dtype=np.float64)
                    dl_med = float(np.median(dl))
                    dr_med = float(np.median(dr))
                    dl_p95 = float(np.percentile(dl, 95))
                    dr_p95 = float(np.percentile(dr, 95))
                    # Guard floor against p95 room flutter so calm idle air never spikes > 2x
                    self._doppler_l_mu = max(dl_med, dl_p95 * 1.15, 1e-3)
                    self._doppler_r_mu = max(dr_med, dr_p95 * 1.15, 1e-3)
                    self._doppler_l_sigma = max(1.4826 * float(np.median(np.abs(dl - dl_med))), 1e-4)
                    self._doppler_r_sigma = max(1.4826 * float(np.median(np.abs(dr - dr_med))), 1e-4)

                    # Phase 9 periodic fan blade-pass notch & Rank-2 SVD clutter subspace
                    if len(self._cal_clutter_vecs) >= 4:
                        self.fit_clutter_model(
                            np.asarray(self._cal_dop_env_100hz, dtype=np.float64),
                            np.vstack(self._cal_clutter_vecs),
                            env_fs=self.cfg.fps * float(self.cfg.subframe_count),
                        )
                    if self._cal_nf_ratios:
                        self._idle_nf_ratio = float(np.median(self._cal_nf_ratios))
                    if self._cal_ff_dbs:
                        self._idle_ff_db = float(np.median(self._cal_ff_dbs))

                    self._calibrated = True
                    self._calibrating = False
                    cal_active = False
                    cal_progress = 1.0
                    self._cal_buffer = []
                    self._cal_dop_l = []
                    self._cal_dop_r = []
                    self._cal_dop_env_100hz = []
                    self._cal_clutter_vecs = []
                    self._cal_nf_ratios = []
                    self._cal_ff_dbs = []
                    if self._env_mode == "auto":
                        self._active_env = self._classify_raw_env(med_guard)
                        self._env_candidate = self._active_env
                        self._env_candidate_time = 0.0
                        self._sync_tx_gain()
                        active_env = self._active_env
                        profile = ENVIRONMENT_PROFILES[active_env]
                    if self._mock_source is not None:
                        self._mock_source.set_calibrating_quiet(False)
            elif self._cal_progress >= 1.0:
                self._cal_progress = 0.0

        norm_row = np.tanh(fast_energy_z / 7.5)
        if noise_gated:
            norm_row = norm_row * 0.25
        sonar_row = _downsample_64(norm_row, self.cfg.sonar_bins)

        # Phase 9 FMCW Spatial Range Shield (15–65 cm near-field vs > 75 cm far-field clutter)
        r_cm = (min_b + np.arange(n_range, dtype=np.float64)) * self.cfg.cm_per_sample
        nf_mask = (r_cm >= self.cfg.near_field_min_cm) & (r_cm <= self.cfg.near_field_max_cm)
        ff_mask = r_cm >= self.cfg.far_field_min_cm
        nf_e = float(np.mean(fast_mag[nf_mask] ** 2)) if np.any(nf_mask) else 0.0
        ff_e = float(np.mean(fast_mag[ff_mask] ** 2)) if np.any(ff_mask) else 0.0
        if nf_e <= 1e-7 and ff_e <= 1e-7:
            near_field_ratio = 1.0
        else:
            near_field_ratio = float(max(0.0, min(20.0, nf_e / (ff_e + 1e-8))))
        far_field_clutter_db = float(20.0 * math.log10(math.sqrt(ff_e) + 1e-9))
        self._last_near_field_ratio = near_field_ratio
        self._last_far_field_db = far_field_clutter_db
        with self._lock:
            if self._calibrating and not noise_gated:
                self._cal_nf_ratios.append(near_field_ratio)
                self._cal_ff_dbs.append(far_field_clutter_db)

        chest_z_slice = fast_energy_z[c_min:c_max]
        gross_motion_z = float(np.percentile(chest_z_slice, 95)) if chest_z_slice.size else 0.0

        return SonarFrame(
            timestamp=now,
            frame_index=idx,
            locked=True,
            direct_bin=self._direct_bin,
            raw_mag=raw_mag,
            z_fast=z_fast,
            z_slow=z_slow[c_min:c_max],
            fast_mag=fast_mag,
            fast_energy_z=fast_energy_z,
            sonar_row=sonar_row,
            calibrating=cal_active,
            calibration_progress=cal_progress,
            calibrated=self._calibrated,
            gross_motion_z=gross_motion_z,
            environment_mode=self._env_mode,
            active_environment=active_env,
            profile=profile,
            guard_rms=guard_rms,
            ambient_noise_db=round(ambient_db, 1),
            noise_gated=noise_gated,
            e_l_pos=e_l_pos,
            e_l_neg=e_l_neg,
            e_r_pos=e_r_pos,
            e_r_neg=e_r_neg,
            vel_l_cms=vel_l_cms,
            vel_r_cms=vel_r_cms,
            lr_balance=lr_balance,
            doppler_ratio_l=doppler_ratio_l,
            doppler_ratio_r=doppler_ratio_r,
            doppler_ratio=doppler_ratio,
            doppler_spec_l=dop_spec_l,
            doppler_spec_r=dop_spec_r,
            cw_r_slow=cw_r_slow,
            left_snr_db=self._last_left_snr_db,
            right_snr_db=self._last_right_snr_db,
            stereo_mode=self._stereo_mode,
            subframe_kinematics=sub_kin,
            ultrasonic_guard_ratio=ultrasonic_guard_ratio,
            near_field_ratio=round(near_field_ratio, 3),
            far_field_clutter_db=round(far_field_clutter_db, 1),
            fan_detected_hz=self._fan_hz,
            clutter_suppression_db=round(self._last_clutter_supp_db, 2),
            peak_abs=round(peak_abs_1s, 3),
            imd_db=round(self._last_imd_db, 1),
            tx_health=dict(self._last_tx_health),
        )
