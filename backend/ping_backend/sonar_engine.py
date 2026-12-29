"""48 kHz FMCW ultrasonic sonar DSP engine with stateful SOS filtering, guard-band noise gating, and adaptive room calibration."""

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
    """Processed complex range frame produced by `SonarEngine`."""

    timestamp: float
    frame_index: int
    locked: bool
    direct_bin: int
    raw_mag: np.ndarray  # |z_locked[min_bin:max_bin]|
    z_fast: np.ndarray  # Complex fast MTI slice [min_bin:max_bin]
    z_slow: np.ndarray  # Complex slow MTI slice [chest_min_bin:chest_max_bin]
    fast_mag: np.ndarray  # |z_fast|
    fast_energy_z: np.ndarray  # Room-normalized fast MTI energy (>= 0)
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


def _tukey_win(cfg: SonarConfig) -> np.ndarray:
    return tukey(cfg.n_samples, alpha=cfg.tukey_alpha).astype(np.float64)


def _downsample_64(values: np.ndarray, out_bins: int) -> list[float]:
    if values.size == 0:
        return [0.0] * out_bins
    src_x = np.linspace(0.0, 1.0, values.size, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, out_bins, dtype=np.float64)
    sampled = np.interp(dst_x, src_x, values)
    return [float(min(1.0, max(0.0, v))) for v in sampled]


class MockSonarSource:
    """Physics-accurate 48 kHz FMCW echo + ambient noise synthesizer for CI and hardware-free dev."""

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
        self._t = np.arange(cfg.n_samples, dtype=np.float64) / cfg.fs
        self._tukey = _tukey_win(cfg)
        self._slope = cfg.bandwidth_hz / cfg.chirp_dur
        self._frame_idx = 0
        self._direct_delay_samples = 8

        # Optional deterministic overrides for unit tests
        self.breathing_bpm: float = 15.0
        self.chest_cm: float = 48.0
        self.chest_amp_cm: float = 0.11
        self.manual_hand_cm: float | None = None
        self.manual_hand_gain: float = 0.44
        self.present: bool = True
        self._suppress_hand: bool = False
        self._pending_claps: deque[float] = deque()

    def set_target(self, hand_cm: float | None, gain: float = 0.44) -> None:
        self.scripted = False
        self.manual_hand_cm = hand_cm
        self.manual_hand_gain = gain

    def set_noise_profile(self, profile: EnvironmentName) -> None:
        self.noise_profile = profile

    def inject_clap(self, amplitude: float = 0.85) -> None:
        self._pending_claps.append(max(0.1, min(1.5, float(amplitude))))

    def set_calibrating_quiet(self, quiet: bool) -> None:
        self._suppress_hand = quiet

    def _chirp_echo(self, delay_cm: float, gain: float) -> np.ndarray:
        extra_s = (2.0 * delay_cm) / SPEED_OF_SOUND_CM_S
        delay_s = self._direct_delay_samples / self.cfg.fs + extra_s
        tau = (self._t - delay_s) % self.cfg.chirp_dur
        phase = 2.0 * np.pi * (self.cfg.f_start * tau + 0.5 * self._slope * tau * tau)
        idx = (tau / self.cfg.chirp_dur) * (self.cfg.n_samples - 1)
        env = np.interp(idx, np.arange(self.cfg.n_samples, dtype=np.float64), self._tukey)
        return gain * env * np.cos(phase)

    def _scripted_hand(self, elapsed: float) -> tuple[float | None, float]:
        cycle = elapsed % 34.0
        if cycle < 6.0:
            return None, 0.0
        if cycle < 9.5:
            t = cycle - 6.0
            return 34.0 + 7.5 * math.sin(2.0 * math.pi * 2.1 * t), 0.48
        if cycle < 11.8:
            return None, 0.0
        if cycle < 13.4:
            t = (cycle - 11.8) / 1.6
            return 52.0 - 26.0 * min(1.0, t / 0.65), 0.50
        if cycle < 15.6:
            return None, 0.0
        if cycle < 17.2:
            t = (cycle - 15.6) / 1.6
            return 24.0 + 28.0 * min(1.0, t / 0.65), 0.50
        if cycle < 19.2:
            return None, 0.0
        if cycle < 22.0:
            t = cycle - 19.2
            return 30.0 + 0.4 * math.sin(t * 2.0), 0.48
        if cycle < 24.0:
            return None, 0.0
        if cycle < 25.5:
            t = cycle - 24.0
            g1 = math.exp(-((t - 0.25) / 0.075) ** 2)
            g2 = math.exp(-((t - 0.62) / 0.075) ** 2)
            if g1 > 0.25 or g2 > 0.25:
                return 26.0 - 9.0 * max(g1, g2), 0.48 * max(g1, g2)
            return None, 0.0
        if cycle < 27.2:
            return None, 0.0
        if cycle < 31.0:
            t = cycle - 27.2
            return 38.0 + 5.5 * math.sin(2.0 * math.pi * 0.72 * t), 0.46
        if cycle < 32.0:
            t = cycle - 31.0
            if 0.20 <= t <= 0.40:
                return 32.0, 0.52
            return None, 0.0
        return None, 0.0

    def _ambient_noise(self) -> np.ndarray:
        n = self.cfg.n_samples
        if self.noise_profile == "quiet":
            broadband_std = 0.0020
            speech_std = 0.0040
        elif self.noise_profile == "loud":
            # Strong speech/traffic + high guard-band energy (13.5-16 kHz)
            broadband_std = 0.065
            speech_std = 0.14
        else:
            broadband_std = 0.014
            speech_std = 0.032

        # Broadband white/room noise spanning guard + ultrasonic band
        noise = self._rng.normal(0.0, broadband_std, size=n)
        # Simulated low-frequency speech/fan rumble (huge below 4 kHz, tests SOS rejection)
        t = self._t
        speech_carrier = (
            0.55 * np.sin(2.0 * np.pi * 420.0 * t + self._rng.uniform(0, 6.28))
            + 0.35 * np.sin(2.0 * np.pi * 1150.0 * t + self._rng.uniform(0, 6.28))
            + 0.25 * np.sin(2.0 * np.pi * 2400.0 * t + self._rng.uniform(0, 6.28))
        )
        noise += speech_std * speech_carrier

        # Optional sharp clap / desk slam transient impulse
        if self._pending_claps:
            amp = self._pending_claps.popleft()
            pos = int(self._rng.integers(n // 8, n // 2))
            decay = np.zeros(n, dtype=np.float64)
            tail_t = np.arange(n - pos, dtype=np.float64) / self.cfg.fs
            decay[pos:] = np.exp(-tail_t / 0.0045)
            clap_burst = amp * decay * self._rng.normal(0.0, 1.0, size=n)
            noise += clap_burst

        return noise

    def next_frame(self) -> np.ndarray:
        elapsed = self._frame_idx * self.cfg.chirp_dur
        self._frame_idx += 1

        rx = self._chirp_echo(0.0, 0.85)
        rx += self._chirp_echo(42.0, 0.14)
        rx += self._chirp_echo(72.0, 0.11)

        if self.present:
            breath_hz = self.breathing_bpm / 60.0
            chest_disp_cm = self.chest_amp_cm * math.sin(2.0 * math.pi * breath_hz * elapsed)
            rx += self._chirp_echo(self.chest_cm + chest_disp_cm, 0.22)

            if not self._suppress_hand:
                if self.scripted:
                    h_cm, h_gain = self._scripted_hand(elapsed)
                else:
                    h_cm, h_gain = self.manual_hand_cm, self.manual_hand_gain
                if h_cm is not None and h_gain > 0.0:
                    rx += self._chirp_echo(max(self.cfg.min_cm, min(self.cfg.max_cm, h_cm)), h_gain)

        rx += self._ambient_noise()
        return rx.astype(np.float32)


class SonarEngine:
    """Full-duplex 48 kHz FMCW ultrasonic DSP pipeline with loud-room noise immunity."""

    def __init__(self, cfg: SonarConfig | None = None) -> None:
        self.cfg = cfg or SonarConfig()
        self._n = self.cfg.n_samples
        t = np.arange(self._n, dtype=np.float64) / self.cfg.fs
        self._tukey = _tukey_win(self.cfg)
        self._slope = self.cfg.bandwidth_hz / self.cfg.chirp_dur
        self._base_tx_chirp = (
            self._tukey
            * np.cos(2.0 * np.pi * (self.cfg.f_start * t + 0.5 * self._slope * t * t))
        ).astype(np.float32)
        self.tx_chirp = (self.cfg.tx_gain * self._base_tx_chirp).astype(np.float32)
        self._live_tx_gain: float = self.cfg.tx_gain

        # Stateful continuous 8th-order Butterworth SOS bandpass (17.7–20.3 kHz)
        self._bp_sos = butter(
            self.cfg.bandpass_order,
            [self.cfg.bandpass_low_hz, self.cfg.bandpass_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2), dtype=np.float64)

        # Guard-band SOS bandpass (13.5–16.0 kHz) pure acoustic noise probe
        self._guard_sos = butter(
            self.cfg.guard_order,
            [self.cfg.guard_low_hz, self.cfg.guard_high_hz],
            btype="bandpass",
            fs=self.cfg.fs,
            output="sos",
        )
        self._guard_zi = np.zeros((self._guard_sos.shape[0], 2), dtype=np.float64)

        # Precompute single-FFT analytic bandpass + Hann-windowed circular matched filter
        ref = self.tx_chirp.astype(np.float64) * hann(self._n)
        freqs = np.fft.fftfreq(self._n, d=1.0 / self.cfg.fs)
        band_mask = (freqs >= (self.cfg.f_start - 400.0)) & (freqs <= (self.cfg.f_end + 400.0))
        self._matched_filter = np.zeros(self._n, dtype=np.complex128)
        self._matched_filter[band_mask] = 2.0 * np.conj(np.fft.fft(ref)[band_mask])

        # Frame alignment & locking state
        self._frame_index = 0
        self._direct_candidates: list[int] = []
        self._direct_bin: int | None = None
        self._bg_fast: np.ndarray | None = None
        self._bg_slow: np.ndarray | None = None
        self._startup_cal_done = False

        # Stage-1 Room Calibration statistics over [min_bin:max_bin]
        n_range = self.cfg.max_bin - self.cfg.min_bin
        self._room_mu = np.zeros(n_range, dtype=np.float64)
        self._room_sigma = np.full(n_range, 0.025, dtype=np.float64)
        self._calibrated = False
        self._calibrating = False
        self._cal_target_frames = 0
        self._cal_buffer: list[np.ndarray] = []
        self._cal_progress = 0.0

        # Adaptive environment state & rolling 2.5s guard-band RMS history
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
        if self._active_env == "loud":
            desired = min(0.85, max(self.cfg.tx_gain, target))
        else:
            desired = min(0.85, self.cfg.tx_gain)
        self._live_tx_gain = desired

    def start(self) -> None:
        """Starts CoreAudio full-duplex stream (or mock mode if `cfg.mock_audio=True`)."""
        if self._running:
            return
        self._running = True
        if self.cfg.mock_audio:
            logger.info("SonarEngine started in MOCK mode (48 kHz synthetic FMCW waveforms)")
            return

        import sounddevice as sd

        device: tuple[int | str | None, int | str | None] | None = None
        if self.cfg.device_in is not None or self.cfg.device_out is not None:
            device = (self.cfg.device_in, self.cfg.device_out)

        def _callback(
            indata: np.ndarray,
            outdata: np.ndarray,
            frames: int,
            _time_info: object,
            _status: object,
        ) -> None:
            out = outdata[:, 0]
            tx = self._base_tx_chirp
            gain = self._live_tx_gain
            n = self._n
            c = self._tx_cursor
            end = c + frames
            if end <= n:
                out[:] = tx[c:end] * gain
                self._tx_cursor = 0 if end == n else end
            else:
                first = n - c
                out[:first] = tx[c:] * gain
                out[first:] = tx[: frames - first] * gain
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
            channels=1,
            dtype="float32",
            device=device,
            callback=_callback,
        )
        stream.start()
        self._stream = stream
        logger.info("SonarEngine started live CoreAudio stream at %d Hz", self.cfg.fs)

    def stop(self) -> None:
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:  # pragma: no cover - hardware cleanup guard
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
            self._cal_target_frames = max(5, int(round(dur * self.cfg.fps)))
            if self._mock_source is not None:
                self._mock_source.set_calibrating_quiet(True)

    def reset_background(self) -> None:
        with self._lock:
            self._bg_fast = None
            self._bg_slow = None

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

    def process_frame(self, rx: np.ndarray, timestamp: float | None = None) -> SonarFrame:
        """Runs continuous SOS bandpass, guard-band noise monitor, matched filter, MTI, and calibration."""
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

        # 1. Stateful continuous SOS bandpass pre-filters (zero boundary clicks, >70 dB rejection)
        bp_arr, self._bp_zi = sosfilt(self._bp_sos, arr, zi=self._bp_zi)
        guard_arr, self._guard_zi = sosfilt(self._guard_sos, arr, zi=self._guard_zi)

        guard_rms = float(np.sqrt(np.mean(guard_arr * guard_arr)))
        ambient_db = float(20.0 * math.log10(guard_rms + 1e-9))
        self._last_ambient_db = ambient_db

        # Evaluate transient spike BEFORE appending current frame to rolling median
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

        # 2. Single-FFT analytic bandpass + Hann-windowed circular matched filter
        z = np.fft.ifft(np.fft.fft(bp_arr) * self._matched_filter)
        mag = np.abs(z)

        min_b = self.cfg.min_bin
        max_b = self.cfg.max_bin
        c_min = self.cfg.chest_min_bin - min_b
        c_max = self.cfg.chest_max_bin - min_b
        n_range = max_b - min_b

        # Warmup discard so audio buffers & SOS filter state settle cleanly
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
            )

        # 3. Direct-path peak lock across `lock_frames` post-warmup frames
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
                )

        # Align direct path to bin 0 & complex phase lock against direct path
        # Guard tiny |z0| (muted speaker or Voice Isolation) so thermal noise never blows up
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

            # Compute candidate z-score BEFORE deciding whether to freeze EMA clutter updates
            if self._calibrated:
                fast_energy_z = np.maximum(0.0, (fast_mag - self._room_mu) / self._room_sigma)
            else:
                med = float(np.median(fast_mag))
                noise_floor = max(med * 1.4826, float(np.std(fast_mag)) * 0.9, 0.03)
                fast_energy_z = np.maximum(0.0, (fast_mag - med) / noise_floor)

            blast_ratio = float(np.mean(fast_energy_z > 2.5)) if fast_energy_z.size else 0.0
            noise_gated = bool(guard_jump or blast_ratio > profile.blast_bin_ratio)

            # Freeze EMA background updates on noise-gated impulses so clutter map never poisons
            if not noise_gated:
                self._bg_fast = (
                    (1.0 - self.cfg.fast_bg_alpha) * self._bg_fast
                    + self.cfg.fast_bg_alpha * z_range
                )
                self._bg_slow = (
                    (1.0 - self.cfg.slow_bg_alpha) * self._bg_slow
                    + self.cfg.slow_bg_alpha * z_range
                )

            # 4. Stage-1 Live Room Calibration (ignores clap-corrupted frames!)
            cal_active = self._calibrating
            cal_progress = self._cal_progress
            if self._calibrating:
                if not noise_gated:
                    self._cal_buffer.append(fast_mag.copy())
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
                    self._room_mu = mu
                    # Scale sigma cleanly above idle chest breathing crests (max_p95 margin)
                    p95_spread = np.maximum(0.0, np.percentile(stack, 95, axis=0) - mu)
                    self._room_sigma = np.maximum.reduce([mad, np.full_like(mad, floor), p95_spread * 0.9])
                    self._calibrated = True
                    self._calibrating = False
                    cal_active = False
                    cal_progress = 1.0
                    self._cal_buffer = []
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
            # Softly dim row indicator during blanked clap/impulse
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
        )
