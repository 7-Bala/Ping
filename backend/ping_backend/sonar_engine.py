"""Hybrid Stereo CW-Doppler (17.6 kHz L / 18.4 kHz R) + FMCW (18.95–20.15 kHz) acoustic engine."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt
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
    """Processed Hybrid Stereo CW-Doppler + FMCW frame produced by `SonarEngine`."""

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
    # Phase 2.6 Stereo CW-Doppler features & Phase 3 PingNet tensors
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
    doppler_spec_l: np.ndarray  # 32-bin -160..+160 Hz normalized slice
    doppler_spec_r: np.ndarray  # 32-bin -160..+160 Hz normalized slice
    cw_r_slow: complex  # DC-removed slow 18.4 kHz I/Q for NeuroKit2 breathing
    left_snr_db: float
    right_snr_db: float
    stereo_mode: bool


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
    """2D physics-accurate stereo speaker (L x=-12 cm, R x=+12 cm -> mic x=0) echo synthesizer.

    Produces continuous-phase 17.6 kHz Left CW, 18.4 kHz Right CW, and 18.95–20.15 kHz FMCW
    chirp echoes so the REAL demodulator, FFT Doppler analyzer, matched filter, NeuroKit2
    estimator, and classifier run end-to-end.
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

        # Optional deterministic overrides for unit tests
        self.breathing_bpm: float = 15.0
        self.chest_cm: float = 48.0
        self.chest_amp_cm: float = 0.11
        self.present: bool = True
        self._suppress_hand: bool = False
        self._pending_claps: deque[float] = deque()

        # Manual 2D target override: callable(t_abs) -> (x_cm, z_cm, gain) | None
        self._manual_target_fn: object | None = None
        self._manual_hand_xz: tuple[float, float] | None = None
        self._manual_hand_gain: float = 0.42

    def set_target(self, hand_cm: float | None, gain: float = 0.42, x_cm: float = 0.0) -> None:
        self.scripted = False
        self._manual_target_fn = None
        self._manual_hand_xz = None if hand_cm is None else (x_cm, hand_cm)
        self._manual_hand_gain = gain

    def set_trajectory(self, fn: object) -> None:
        """Sets custom trajectory callable `fn(t_abs_array) -> (x_cm, z_cm, gain)`."""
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
        """Smooth 2D demo choreography exercising all 8 gestures through stereo physics."""
        t0 = float(t_abs[0]) % 36.0
        n = t_abs.size
        zeros = np.zeros(n, dtype=np.float64)
        if t0 < 5.5:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 9.0:
            # Wave: rapid oscillating radial motion (~2.0 Hz)
            tau = t_abs % 36.0 - 5.5
            z = 34.0 + 7.5 * np.sin(2.0 * np.pi * 2.0 * tau)
            return zeros, z, np.full(n, 0.36)
        if t0 < 11.2:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 12.6:
            # Push: strong approach toward laptop
            tau = np.clip((t_abs % 36.0 - 11.2) / 1.4, 0.0, 1.0)
            return zeros, 62.0 - 38.0 * tau, np.full(n, 0.40)
        if t0 < 15.0:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 16.4:
            # Pull: strong recede away from laptop
            tau = np.clip((t_abs % 36.0 - 15.0) / 1.4, 0.0, 1.0)
            return zeros, 24.0 + 38.0 * tau, np.full(n, 0.40)
        if t0 < 18.8:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 22.0:
            # Hold: calm static palm at 30 cm
            return zeros, np.full(n, 30.0), np.full(n, 0.46)
        if t0 < 24.2:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 25.8:
            # Double tap: two crisp brief radial pulses separated by ~340 ms
            tau = t_abs % 36.0 - 24.2
            g1 = np.exp(-((tau - 0.25) / 0.065) ** 2)
            g2 = np.exp(-((tau - 0.65) / 0.065) ** 2)
            g = np.maximum(g1, g2)
            return zeros, 26.0 - 10.0 * g, 0.42 * np.where(g > 0.2, g, 0.0)
        if t0 < 28.0:
            return zeros, np.full(n, 35.0), zeros
        if t0 < 32.0:
            # Orbit: circular (x, z) trajectory modulating lr_balance and radial velocity out of phase
            tau = t_abs % 36.0 - 28.0
            ang = 2.0 * np.pi * 0.72 * tau
            return 22.0 * np.cos(ang), 34.0 + 10.0 * np.sin(ang), np.full(n, 0.36)
        if t0 < 33.4:
            # Swipe: lateral Left -> Right pass across stereo speakers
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

        # 1. Direct speaker-to-mic acoustic coupling (strong carrier for both CW channels + FMCW)
        rx = (
            self._cw_echo(t_abs, self.cfg.f_left, 0.0, 0.60)
            + self._cw_echo(t_abs, self.cfg.f_right, 0.0, 0.60)
            + self._fmcw_echo(0.0, 0.42)
        )

        # 2. Static room clutter reflections (FMCW)
        rx += self._fmcw_echo(42.0, 0.08) + self._fmcw_echo(72.0, 0.06)

        if self.present:
            # 3. Physically accurate chest breathing (15.0 BPM sinusoidal displacement)
            breath_hz = self.breathing_bpm / 60.0
            chest_disp = self.chest_amp_cm * np.sin(2.0 * np.pi * breath_hz * t_abs)
            chest_z = self.chest_cm + chest_disp
            rx += self._cw_echo(t_abs, self.cfg.f_right, 2.0 * chest_z, 0.14)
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
                    # Realistic stereo acoustic proximity weighting for Left vs Right speaker
                    att_l = 1.0 / (1.0 + (d_l / 22.0) ** 2.2)
                    att_r = 1.0 / (1.0 + (d_r / 22.0) ** 2.2)
                    rx += self._cw_echo(t_abs, self.cfg.f_left, path_l, h_gain * att_l)
                    rx += self._cw_echo(t_abs, self.cfg.f_right, path_r, h_gain * att_r)
                    mean_z = float(np.clip(np.mean(z_cm), self.cfg.min_cm, self.cfg.max_cm))
                    mean_g = float(np.mean(h_gain)) * 0.65
                    rx += self._fmcw_echo(mean_z, mean_g)

        rx += self._ambient_noise()
        return rx.astype(np.float32)


class SonarEngine:
    """Hybrid Stereo CW-Doppler + FMCW acoustic DSP pipeline with loud-room noise immunity."""

    def __init__(self, cfg: SonarConfig | None = None) -> None:
        self.cfg = cfg or SonarConfig()
        self._n = self.cfg.n_samples
        t = np.arange(self._n, dtype=np.float64) / self.cfg.fs
        self._tukey = _tukey_win(self.cfg)
        self._slope = self.cfg.bandwidth_hz / self.cfg.chirp_dur

        # Exact integer-cycle CW tones (NO windowing -> phase-continuous across frames!)
        cw_l = self.cfg.cw_amp * np.sin(2.0 * np.pi * self.cfg.f_left * t)
        cw_r = self.cfg.cw_amp * np.sin(2.0 * np.pi * self.cfg.f_right * t)
        fmcw = (
            self.cfg.fmcw_amp
            * self._tukey
            * np.cos(2.0 * np.pi * (self.cfg.f_start * t + 0.5 * self._slope * t * t))
        )

        # Orthogonal stereo transmit buffers (peak sum <= 0.76 * gain_scale <= 0.90)
        self._base_tx_left = (cw_l + fmcw).astype(np.float32)
        self._base_tx_right = (cw_r + fmcw).astype(np.float32)
        self._base_tx_mono = (0.5 * (cw_l + cw_r) + fmcw).astype(np.float32)
        self._gain_scale: float = 1.0
        self._stereo_mode: bool = True  # updated on start() from real hardware capability

        # Phase-continuous complex local oscillators for CW demodulation
        self._lo_l = np.exp(-1j * 2.0 * np.pi * self.cfg.f_left * t)
        self._lo_r = np.exp(-1j * 2.0 * np.pi * self.cfg.f_right * t)

        # Stateful 6th-order Butterworth SOS low-pass filters for complex baseband I/Q
        self._cw_lpf_sos = butter(
            self.cfg.cw_lpf_order,
            self.cfg.cw_lpf_hz,
            btype="lowpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._cw_zi_l = np.zeros((self._cw_lpf_sos.shape[0], 2), dtype=np.complex128)
        self._cw_zi_r = np.zeros((self._cw_lpf_sos.shape[0], 2), dtype=np.complex128)

        # Rolling 256-sample complex baseband ring buffers (1000 Hz -> 256 ms window)
        self._cw_ring_l = np.zeros(self.cfg.cw_fft_len, dtype=np.complex128)
        self._cw_ring_r = np.zeros(self.cfg.cw_fft_len, dtype=np.complex128)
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

        # Precompute SNR FFT masks over 1920-pt Hann-windowed rx frame
        self._rx_win = hann(self._n).astype(np.float64)
        self._rx_freqs = np.fft.rfftfreq(self._n, d=1.0 / self.cfg.fs)
        self._snr_left_mask = np.abs(self._rx_freqs - self.cfg.f_left) <= 35.0
        self._snr_right_mask = np.abs(self._rx_freqs - self.cfg.f_right) <= 35.0
        self._snr_noise_mask = (self._rx_freqs >= self.cfg.guard_low_hz) & (
            self._rx_freqs <= self.cfg.guard_high_hz
        )
        self._last_left_snr_db = 0.0
        self._last_right_snr_db = 0.0

        # Stateful continuous 8th-order Butterworth SOS bandpass for FMCW range channel
        self._bp_sos = butter(
            self.cfg.bandpass_order,
            [self.cfg.bandpass_low_hz, self.cfg.bandpass_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2), dtype=np.float64)

        # Guard-band 8th-order SOS bandpass (13.5–15.8 kHz) pure acoustic noise probe
        self._guard_sos = butter(
            self.cfg.guard_order,
            [self.cfg.guard_low_hz, self.cfg.guard_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._guard_zi = np.zeros((self._guard_sos.shape[0], 2), dtype=np.float64)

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
        self._cal_progress = 0.0

        # Adaptive environment state & rolling 2.5 s guard-band RMS history
        self._env_mode: EnvironmentMode = self.cfg.environment_mode
        self._active_env: EnvironmentName = (
            "balanced" if self._env_mode == "auto" else self._env_mode
        )
        self._env_candidate: EnvironmentName = self._active_env
        self._env_candidate_time: float = 0.0
        guard_maxlen = max(12, int(round(self.cfg.ambient_window_sec * self.cfg.fps)))
        self._guard_history: deque[float] = deque(maxlen=guard_maxlen)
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
        return np.clip(self._base_tx_left * self._gain_scale, -0.90, 0.90)

    @property
    def tx_right(self) -> np.ndarray:
        return np.clip(self._base_tx_right * self._gain_scale, -0.90, 0.90)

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
    def mock_source(self) -> MockSonarSource | None:
        return self._mock_source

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
        # Scale base 0.76 peak safely up to <= 0.90 in loud mode
        scale = target / 0.72
        max_allowed = 0.90 / max(1e-3, self.cfg.cw_amp + self.cfg.fmcw_amp)
        self._gain_scale = max(0.1, min(max_allowed, scale))

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.cfg.mock_audio:
            self._stereo_mode = True
            logger.info("SonarEngine started in MOCK stereo CW+FMCW mode (48 kHz)")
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
                    outdata[:, 0] = np.clip(txl[c:end] * scale, -0.90, 0.90)
                    outdata[:, 1] = np.clip(txr[c:end] * scale, -0.90, 0.90)
                    self._tx_cursor = 0 if end == n else end
                else:
                    first = n - c
                    outdata[:first, 0] = np.clip(txl[c:] * scale, -0.90, 0.90)
                    outdata[first:, 0] = np.clip(txl[: frames - first] * scale, -0.90, 0.90)
                    outdata[:first, 1] = np.clip(txr[c:] * scale, -0.90, 0.90)
                    outdata[first:, 1] = np.clip(txr[: frames - first] * scale, -0.90, 0.90)
                    self._tx_cursor = frames - first
            else:
                txm = self._base_tx_mono
                if end <= n:
                    outdata[:, 0] = np.clip(txm[c:end] * scale, -0.90, 0.90)
                    self._tx_cursor = 0 if end == n else end
                else:
                    first = n - c
                    outdata[:first, 0] = np.clip(txm[c:] * scale, -0.90, 0.90)
                    outdata[first:, 0] = np.clip(txm[: frames - first] * scale, -0.90, 0.90)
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
            "SonarEngine started live CoreAudio stream at %d Hz (stereo=%s)",
            self.cfg.fs,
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
            self._cal_target_frames = max(5, int(round(dur * self.cfg.fps)))
            if self._mock_source is not None:
                self._mock_source.set_calibrating_quiet(True)

    def reset_background(self) -> None:
        with self._lock:
            self._bg_fast = None
            self._bg_slow = None
            self._cw_r_slow_bg = None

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

    def _compute_cw_doppler(
        self, arr: np.ndarray, skip_ring_update: bool = False
    ) -> tuple[float, float, float, float, float, float, float, np.ndarray, np.ndarray, complex]:
        """Runs phase-continuous complex I/Q demodulation + 256-pt Hann FFT for L & R CW."""
        if not skip_ring_update:
            mix_l = arr * self._lo_l
            mix_r = arr * self._lo_r

            lp_l, self._cw_zi_l = sosfilt(self._cw_lpf_sos, mix_l, zi=self._cw_zi_l)
            lp_r, self._cw_zi_r = sosfilt(self._cw_lpf_sos, mix_r, zi=self._cw_zi_r)

            decim = self.cfg.cw_decim
            bb_l = lp_l[::decim]
            bb_r = lp_r[::decim]
            k = bb_l.size

            self._cw_ring_l = np.roll(self._cw_ring_l, -k)
            self._cw_ring_r = np.roll(self._cw_ring_r, -k)
            self._cw_ring_l[-k:] = bb_l
            self._cw_ring_r[-k:] = bb_r

            # Frame-averaged slow Right CW I/Q for contactless breathing (DC-removed via slow EMA)
            cw_r_mean = complex(np.mean(bb_r))
            if self._cw_r_slow_bg is None:
                self._cw_r_slow_bg = cw_r_mean
            cw_r_slow = cw_r_mean - self._cw_r_slow_bg
            self._cw_r_slow_bg = (
                (1.0 - self.cfg.slow_bg_alpha) * self._cw_r_slow_bg
                + self.cfg.slow_bg_alpha * cw_r_mean
            )
        else:
            cw_r_slow = 0j

        # 256-pt Hann-windowed centered complex FFT
        spec_l = np.abs(np.fft.fftshift(np.fft.fft(self._cw_ring_l * self._cw_win))) ** 2
        spec_r = np.abs(np.fft.fftshift(np.fft.fft(self._cw_ring_r * self._cw_win))) ** 2

        car_l = float(np.sum(spec_l[self._cw_carrier_mask])) + 1e-12
        car_r = float(np.sum(spec_r[self._cw_carrier_mask])) + 1e-12

        pos_m = self._cw_pos_mask
        neg_m = self._cw_neg_mask
        freqs = self._cw_freqs

        e_l_pos = float(np.sum(spec_l[pos_m])) / car_l
        e_l_neg = float(np.sum(spec_l[neg_m])) / car_l
        e_r_pos = float(np.sum(spec_r[pos_m])) / car_r
        e_r_neg = float(np.sum(spec_r[neg_m])) / car_r

        band_m = pos_m | neg_m
        p_band_l = spec_l[band_m]
        p_band_r = spec_r[band_m]
        f_band = freqs[band_m]

        sum_l = float(np.sum(p_band_l))
        sum_r = float(np.sum(p_band_r))
        vel_l_cms = (
            float(np.sum(f_band * p_band_l) / sum_l) * (SPEED_OF_SOUND_CM_S / (2.0 * self.cfg.f_left))
            if sum_l > 1e-12
            else 0.0
        )
        vel_r_cms = (
            float(np.sum(f_band * p_band_r) / sum_r) * (SPEED_OF_SOUND_CM_S / (2.0 * self.cfg.f_right))
            if sum_r > 1e-12
            else 0.0
        )

        e_l_tot = e_l_pos + e_l_neg
        e_r_tot = e_r_pos + e_r_neg
        lr_balance = float((e_r_tot - e_l_tot) / (e_r_tot + e_l_tot + 1e-12))

        dop_spec_l = _downsample_spectrum(freqs, spec_l / car_l, self.cfg.cw_spec_max_hz, self.cfg.cw_spec_bins)
        dop_spec_r = _downsample_spectrum(freqs, spec_r / car_r, self.cfg.cw_spec_max_hz, self.cfg.cw_spec_bins)

        return (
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
        )

    def _compute_cw_snrs(self, arr: np.ndarray) -> tuple[float, float]:
        pwr = np.abs(np.fft.rfft(arr * self._rx_win)) ** 2
        noise_bins = pwr[self._snr_noise_mask]
        noise_med = float(np.median(noise_bins)) + 1e-18 if noise_bins.size else 1e-12
        pk_l = float(np.max(pwr[self._snr_left_mask])) if np.any(self._snr_left_mask) else 1e-12
        pk_r = float(np.max(pwr[self._snr_right_mask])) if np.any(self._snr_right_mask) else 1e-12
        return (
            round(10.0 * math.log10(max(1e-18, pk_l) / noise_med), 1),
            round(10.0 * math.log10(max(1e-18, pk_r) / noise_med), 1),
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

        # 1. Guard-band acoustic ambient noise monitor (13.5–15.8 kHz)
        guard_arr, self._guard_zi = sosfilt(self._guard_sos, arr, zi=self._guard_zi)
        guard_rms = float(np.sqrt(np.mean(guard_arr * guard_arr)))
        ambient_db = float(20.0 * math.log10(guard_rms + 1e-9))
        self._last_ambient_db = ambient_db

        has_guard_hist = len(self._guard_history) >= 8
        med_guard = float(np.median(self._guard_history)) if self._guard_history else guard_rms
        self._guard_history.append(guard_rms)

        with self._lock:
            active_env = self._update_environment(med_guard, dt)
            profile = ENVIRONMENT_PROFILES[active_env]

        guard_jump = (
            has_guard_hist
            and med_guard > 1e-4
            and guard_rms > profile.transient_mult * med_guard
        )

        # 2. Stereo CW Baseband I/Q Demodulator (freeze ring & filter state during clap spikes)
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
        ) = self._compute_cw_doppler(arr, skip_ring_update=guard_jump)

        if idx % 5 == 0 or idx == self.cfg.warmup_frames:
            self._last_left_snr_db, self._last_right_snr_db = self._compute_cw_snrs(arr)

        e_l_tot = e_l_pos + e_l_neg
        e_r_tot = e_r_pos + e_r_neg
        doppler_ratio_l = e_l_tot / max(self._doppler_l_mu, 1e-6)
        doppler_ratio_r = e_r_tot / max(self._doppler_r_mu, 1e-6)
        doppler_ratio = max(doppler_ratio_l, doppler_ratio_r)

        # 3. FMCW Range Channel (stateful 8th-order SOS bandpass 18.8–20.3 kHz + matched filter)
        bp_arr, self._bp_zi = sosfilt(self._bp_sos, arr, zi=self._bp_zi)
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
                )

        # Direct-path align & phase lock (guarded when |z0| < 1e-3)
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

            blast_ratio = float(np.mean(fast_energy_z > 2.5)) if fast_energy_z.size else 0.0
            noise_gated = bool(guard_jump or blast_ratio > profile.blast_bin_ratio)

            if not noise_gated:
                self._bg_fast = (
                    (1.0 - self.cfg.fast_bg_alpha) * self._bg_fast
                    + self.cfg.fast_bg_alpha * z_range
                )
                self._bg_slow = (
                    (1.0 - self.cfg.slow_bg_alpha) * self._bg_slow
                    + self.cfg.slow_bg_alpha * z_range
                )

            # 4. Unified Room Calibration (FMCW + Stereo CW Doppler idle floors)
            cal_active = self._calibrating
            cal_progress = self._cal_progress
            if self._calibrating:
                if not noise_gated:
                    self._cal_buffer.append(fast_mag.copy())
                    self._cal_dop_l.append(e_l_tot)
                    self._cal_dop_r.append(e_r_tot)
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
                    # Guard against speaker/room CW sideband bursts (e.g. ±25/50 Hz idle peaks)
                    self._doppler_l_mu = max(dl_med, dl_p95 * 0.85, 1e-4)
                    self._doppler_r_mu = max(dr_med, dr_p95 * 0.85, 1e-4)
                    self._doppler_l_sigma = max(1.4826 * float(np.median(np.abs(dl - dl_med))), 1e-4)
                    self._doppler_r_sigma = max(1.4826 * float(np.median(np.abs(dr - dr_med))), 1e-4)

                    self._calibrated = True
                    self._calibrating = False
                    cal_active = False
                    cal_progress = 1.0
                    self._cal_buffer = []
                    self._cal_dop_l = []
                    self._cal_dop_r = []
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
        )
