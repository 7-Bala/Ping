"""48 kHz FMCW ultrasonic sonar DSP engine with dual-timescale MTI and room calibration."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import hann, tukey

from .config import SPEED_OF_SOUND_CM_S, SonarConfig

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
    gross_motion_z: float  # Mean/peak motion score across chest zone


def _build_chirp(cfg: SonarConfig, t: np.ndarray, delay_s: float = 0.0) -> np.ndarray:
    """Evaluates a circularly wrapped Tukey-tapered linear FMCW up-chirp."""
    dur = cfg.chirp_dur
    slope = cfg.bandwidth_hz / dur
    tau = (t - delay_s) % dur
    phase = 2.0 * np.pi * (cfg.f_start * tau + 0.5 * slope * tau * tau)
    # Periodic Tukey envelope shifted identically with delay_s
    idx = (tau / dur) * (cfg.n_samples - 1)
    env = np.interp(idx, np.arange(cfg.n_samples, dtype=np.float64), _tukey_win(cfg))
    return env * np.cos(phase)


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
    """Physics-accurate 48 kHz FMCW echo synthesizer for CI, QA, and hardware-free dev.

    Generates real delayed chirp waveforms (direct leak, static clutter, 0.25 Hz chest
    motion, and optional moving hand target) that traverse the EXACT same FFT matched
    filter, phase lock, MTI, NeuroKit2, and classifier pipeline as live CoreAudio.
    """

    def __init__(self, cfg: SonarConfig, scripted: bool = True, seed: int = 42) -> None:
        self.cfg = cfg
        self.scripted = scripted
        self._rng = np.random.default_rng(seed)
        self._t = np.arange(cfg.n_samples, dtype=np.float64) / cfg.fs
        self._tukey = _tukey_win(cfg)
        self._slope = cfg.bandwidth_hz / cfg.chirp_dur
        self._frame_idx = 0
        self._direct_delay_samples = 8

        # Optional deterministic overrides for unit tests
        self.breathing_bpm: float = 15.0
        self.chest_cm: float = 48.0
        self.chest_amp_cm: float = 0.11  # ~2.2 mm peak-to-peak realistic quiet breathing
        self.manual_hand_cm: float | None = None
        self.manual_hand_gain: float = 0.36
        self.present: bool = True
        self._suppress_hand: bool = False

    def set_target(self, hand_cm: float | None, gain: float = 0.38) -> None:
        self.scripted = False
        self.manual_hand_cm = hand_cm
        self.manual_hand_gain = gain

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
        """Smooth demo choreography cycling gently through all 8 gestures."""
        cycle = elapsed % 34.0
        if cycle < 6.0:
            # Calm seated idle (breathing dominates)
            return None, 0.0
        if cycle < 9.5:
            # Wave: rapid oscillating approach/recede (~2.2 Hz)
            t = cycle - 6.0
            return 34.0 + 7.5 * math.sin(2.0 * math.pi * 2.1 * t), 0.42
        if cycle < 11.8:
            # Idle pause
            return None, 0.0
        if cycle < 13.4:
            # Push: sustained approach toward screen
            t = (cycle - 11.8) / 1.6
            return 52.0 - 26.0 * min(1.0, t / 0.65), 0.46
        if cycle < 15.6:
            return None, 0.0
        if cycle < 17.2:
            # Pull: sustained recede away from screen
            t = (cycle - 15.6) / 1.6
            return 24.0 + 28.0 * min(1.0, t / 0.65), 0.46
        if cycle < 19.2:
            return None, 0.0
        if cycle < 22.0:
            # Hold: steady open palm near 30 cm
            t = cycle - 19.2
            return 30.0 + 0.4 * math.sin(t * 2.0), 0.46
        if cycle < 24.0:
            return None, 0.0
        if cycle < 25.5:
            # Double tap: two brief approach impulses separated by ~320 ms
            t = cycle - 24.0
            g1 = math.exp(-((t - 0.25) / 0.075) ** 2)
            g2 = math.exp(-((t - 0.62) / 0.075) ** 2)
            if g1 > 0.25 or g2 > 0.25:
                return 26.0 - 9.0 * max(g1, g2), 0.44 * max(g1, g2)
            return None, 0.0
        if cycle < 27.2:
            return None, 0.0
        if cycle < 31.0:
            # Orbit: smooth lower-frequency circular modulation
            t = cycle - 27.2
            return 38.0 + 5.5 * math.sin(2.0 * math.pi * 0.72 * t), 0.40
        if cycle < 32.0:
            # Swipe: brief transient spike (< 240 ms)
            t = cycle - 31.0
            if 0.20 <= t <= 0.40:
                return 32.0, 0.50
            return None, 0.0
        return None, 0.0

    def next_frame(self) -> np.ndarray:
        elapsed = self._frame_idx * self.cfg.chirp_dur
        self._frame_idx += 1

        # 1. Strong speaker-to-mic direct path leak
        rx = self._chirp_echo(0.0, 0.85)
        # 2. Static room clutter reflections (tested against dual-EMA subtraction)
        rx += self._chirp_echo(42.0, 0.14)
        rx += self._chirp_echo(72.0, 0.11)

        if self.present:
            # 3. Physically accurate chest displacement producing phase excursion at 19 kHz
            breath_hz = self.breathing_bpm / 60.0
            chest_disp_cm = self.chest_amp_cm * math.sin(2.0 * math.pi * breath_hz * elapsed)
            rx += self._chirp_echo(self.chest_cm + chest_disp_cm, 0.22)

            # 4. Optional hand echo target
            if not self._suppress_hand:
                if self.scripted:
                    h_cm, h_gain = self._scripted_hand(elapsed)
                else:
                    h_cm, h_gain = self.manual_hand_cm, self.manual_hand_gain
                if h_cm is not None and h_gain > 0.0:
                    rx += self._chirp_echo(max(self.cfg.min_cm, min(self.cfg.max_cm, h_cm)), h_gain)

        # 5. Quiet thermal microphone noise floor
        rx += self._rng.normal(0.0, 0.0022, size=self.cfg.n_samples)
        return rx.astype(np.float32)


class SonarEngine:
    """Full-duplex 48 kHz FMCW ultrasonic DSP pipeline."""

    def __init__(self, cfg: SonarConfig | None = None) -> None:
        self.cfg = cfg or SonarConfig()
        self._n = self.cfg.n_samples
        t = np.arange(self._n, dtype=np.float64) / self.cfg.fs
        self._tukey = _tukey_win(self.cfg)
        self._slope = self.cfg.bandwidth_hz / self.cfg.chirp_dur
        self.tx_chirp = (
            self.cfg.tx_gain
            * self._tukey
            * np.cos(2.0 * np.pi * (self.cfg.f_start * t + 0.5 * self._slope * t * t))
        ).astype(np.float32)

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

        # Stage-1 Room Calibration statistics over [min_bin:max_bin]
        n_range = self.cfg.max_bin - self.cfg.min_bin
        self._room_mu = np.zeros(n_range, dtype=np.float64)
        self._room_sigma = np.full(n_range, 0.015, dtype=np.float64)
        self._calibrated = False
        self._calibrating = False
        self._cal_target_frames = 0
        self._cal_buffer: list[np.ndarray] = []
        self._cal_progress = 0.0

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
    def room_mu(self) -> np.ndarray:
        return self._room_mu.copy()

    @property
    def room_sigma(self) -> np.ndarray:
        return self._room_sigma.copy()

    @property
    def mock_source(self) -> MockSonarSource | None:
        return self._mock_source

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
            # Fill speaker buffer seamlessly from looping chirp
            out = outdata[:, 0]
            tx = self.tx_chirp
            n = self._n
            c = self._tx_cursor
            end = c + frames
            if end <= n:
                out[:] = tx[c:end]
                self._tx_cursor = 0 if end == n else end
            else:
                first = n - c
                out[:first] = tx[c:]
                out[first:] = tx[: frames - first]
                self._tx_cursor = frames - first

            # Enqueue microphone frame with drop-oldest policy (never stall CoreAudio)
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
        """Stops CoreAudio stream cleanly without hanging threads."""
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:  # pragma: no cover - hardware cleanup guard
                logger.warning("Error closing audio stream: %s", exc)
        # Drain queue
        while True:
            try:
                self._rx_queue.get_nowait()
            except queue.Empty:
                break

    def read_next_raw(self, timeout: float = 0.2) -> np.ndarray | None:
        """Reads the next 40 ms audio block (real mic or synthetic mock)."""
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

    def process_frame(self, rx: np.ndarray, timestamp: float | None = None) -> SonarFrame:
        """Runs single-FFT matched filtering, phase lock, MTI, and calibration on one 40 ms frame."""
        now = time.perf_counter() if timestamp is None else timestamp
        arr = np.asarray(rx, dtype=np.float64)
        if arr.size != self._n:
            padded = np.zeros(self._n, dtype=np.float64)
            copy_n = min(self._n, arr.size)
            padded[:copy_n] = arr[:copy_n]
            arr = padded

        idx = self._frame_index
        self._frame_index += 1

        # 1. Single-FFT analytic bandpass + Hann-windowed circular matched filter
        z = np.fft.ifft(np.fft.fft(arr) * self._matched_filter)
        mag = np.abs(z)

        min_b = self.cfg.min_bin
        max_b = self.cfg.max_bin
        c_min = self.cfg.chest_min_bin - min_b
        c_max = self.cfg.chest_max_bin - min_b
        n_range = max_b - min_b

        # Warmup discard so audio buffers & speaker settle cleanly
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
            )

        # 2. Direct-path peak lock across `lock_frames` post-warmup frames (mode/median)
        if self._direct_bin is None:
            peak_bin = int(np.argmax(mag))
            self._direct_candidates.append(peak_bin)
            if len(self._direct_candidates) >= self.cfg.lock_frames:
                self._direct_bin = Counter(self._direct_candidates).most_common(1)[0][0]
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
                )

        # Align direct path to bin 0 & complex phase lock against direct path
        z_shift = np.roll(z, -self._direct_bin)
        z0 = z_shift[0]
        denom = (z0.real * z0.real + z0.imag * z0.imag) + 1e-12
        z_locked = z_shift * np.conj(z0) / denom

        # Extract working range window [10 cm, 90 cm]
        z_range = z_locked[min_b:max_b]
        raw_mag = np.abs(z_range)

        # 3. Dual-timescale complex EMA clutter subtraction
        with self._lock:
            if self._bg_fast is None or self._bg_slow is None:
                self._bg_fast = z_range.copy()
                self._bg_slow = z_range.copy()
            z_fast = z_range - self._bg_fast
            self._bg_fast = (
                (1.0 - self.cfg.fast_bg_alpha) * self._bg_fast
                + self.cfg.fast_bg_alpha * z_range
            )
            z_slow = z_range - self._bg_slow
            self._bg_slow = (
                (1.0 - self.cfg.slow_bg_alpha) * self._bg_slow
                + self.cfg.slow_bg_alpha * z_range
            )

            fast_mag = np.abs(z_fast)

            # 4. Live Stage-1 Room Calibration (median + MAD floor)
            cal_active = self._calibrating
            cal_progress = self._cal_progress
            if self._calibrating:
                self._cal_buffer.append(fast_mag.copy())
                count = len(self._cal_buffer)
                cal_progress = min(1.0, count / max(1, self._cal_target_frames))
                self._cal_progress = cal_progress
                if count >= self._cal_target_frames:
                    stack = np.vstack(self._cal_buffer)
                    mu = np.median(stack, axis=0)
                    mad = 1.4826 * np.median(np.abs(stack - mu), axis=0)
                    std = np.std(stack, axis=0)
                    med_floor = float(np.median(mad)) * 0.5
                    # Floor prevents ultra-quiet bins from amplifying thermal noise
                    floor = max(med_floor, float(np.mean(std)) * 0.25, 1e-4)
                    self._room_mu = mu
                    self._room_sigma = np.maximum(mad, floor)
                    self._calibrated = True
                    self._calibrating = False
                    cal_active = False
                    cal_progress = 1.0
                    self._cal_buffer = []
                    if self._mock_source is not None:
                        self._mock_source.set_calibrating_quiet(False)
            elif self._cal_progress >= 1.0:
                self._cal_progress = 0.0

            if self._calibrated:
                fast_energy_z = np.maximum(0.0, (fast_mag - self._room_mu) / self._room_sigma)
            else:
                # Sensible uncalibrated scale anchored above subtle breathing/thermal floor
                med = float(np.median(fast_mag))
                noise_floor = max(med * 1.4826, float(np.std(fast_mag)) * 0.9, 0.03)
                fast_energy_z = np.maximum(0.0, (fast_mag - med) / noise_floor)

        # Normalize 64-bin heatmap row cleanly into [0, 1]
        norm_row = np.tanh(fast_energy_z / 7.5)
        sonar_row = _downsample_64(norm_row, self.cfg.sonar_bins)

        chest_z_slice = fast_energy_z[c_min:c_max]
        # Ignore isolated tiny quiet-breathing peaks; gross motion lifts broad chest zone energy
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
        )
