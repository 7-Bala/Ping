"""Configuration parameters and adaptive environment profiles for Ping Hybrid Stereo CW-Doppler + FMCW."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SPEED_OF_SOUND_CM_S = 34300.0

EnvironmentName = Literal["quiet", "balanced", "loud"]
EnvironmentMode = Literal["auto", "quiet", "balanced", "loud"]
ClassifierMode = Literal["onnx", "dsp"]

ENV_NAMES: tuple[EnvironmentName, ...] = ("quiet", "balanced", "loud")
ENV_MODES: tuple[EnvironmentMode, ...] = ("auto", "quiet", "balanced", "loud")
CLASSIFIER_MODES: tuple[ClassifierMode, ...] = ("onnx", "dsp")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = str(_REPO_ROOT / "ml" / "artifacts" / "pingnet.onnx")
DEFAULT_PROTO_PATH = str(_REPO_ROOT / "ml" / "artifacts" / "prototypes.npz")


@dataclass(frozen=True, slots=True)
class EnvironmentProfile:
    """Detection thresholds, latching, and gain tuning per acoustic environment."""

    name: EnvironmentName
    peak_z_thresh: float
    prominence_thresh: float
    doppler_ratio_thresh: float
    active_bin_ratio_max: float
    min_confirm_frames: int
    min_confidence: float
    latch_ms: float
    cooldown_ms: float
    transient_mult: float
    blast_bin_ratio: float
    tx_gain_target: float


ENVIRONMENT_PROFILES: dict[EnvironmentName, EnvironmentProfile] = {
    "quiet": EnvironmentProfile(
        name="quiet",
        peak_z_thresh=4.5,
        prominence_thresh=2.4,
        doppler_ratio_thresh=3.2,
        active_bin_ratio_max=0.50,
        min_confirm_frames=3,
        min_confidence=0.62,
        latch_ms=750.0,
        cooldown_ms=400.0,
        transient_mult=4.5,
        blast_bin_ratio=0.58,
        tx_gain_target=0.72,
    ),
    "balanced": EnvironmentProfile(
        name="balanced",
        peak_z_thresh=6.0,
        prominence_thresh=3.0,
        doppler_ratio_thresh=4.2,
        active_bin_ratio_max=0.50,
        min_confirm_frames=3,
        min_confidence=0.72,
        latch_ms=850.0,
        cooldown_ms=500.0,
        transient_mult=4.0,
        blast_bin_ratio=0.55,
        tx_gain_target=0.72,
    ),
    "loud": EnvironmentProfile(
        name="loud",
        peak_z_thresh=8.0,
        prominence_thresh=3.8,
        doppler_ratio_thresh=5.5,
        active_bin_ratio_max=0.45,
        min_confirm_frames=4,
        min_confidence=0.80,
        latch_ms=950.0,
        cooldown_ms=600.0,
        transient_mult=2.8,
        blast_bin_ratio=0.48,
        tx_gain_target=0.80,
    ),
}


@dataclass(slots=True)
class SonarConfig:
    """Verified MacBook Air M4 Hybrid Stereo CW-Doppler + FMCW acoustic parameters."""

    fs: int = 48_000
    chirp_dur: float = 0.04  # 40 ms block -> 1920 samples, 25 FPS

    # Orthogonal 3-band stereo transmit signal (exact integer cycles for CW tones!)
    f_left: float = 17_600.0  # 17600 * 0.04 = 704.0 exact cycles (phase-continuous)
    f_right: float = 18_400.0  # 18400 * 0.04 = 736.0 exact cycles (phase-continuous)
    cw_amp: float = 0.52
    f_start: float = 18_950.0  # Shared FMCW range chirp (300 Hz guard above Right Doppler)
    f_end: float = 20_150.0
    fmcw_amp: float = 0.24
    tukey_alpha: float = 0.10

    min_cm: float = 10.0
    max_cm: float = 90.0
    tx_gain: float = 0.72  # Base scaling reference; max per-channel amplitude capped <= 0.90

    # Stereo CW baseband I/Q demodulator
    cw_lpf_hz: float = 240.0
    cw_lpf_order: int = 6
    cw_decim: int = 48  # 48000 / 48 = 1000 Hz -> 40 complex samples per 40 ms frame
    cw_fft_len: int = 256  # 256 ms window -> 3.91 Hz/bin (~3.7 cm/s resolution)
    cw_carrier_hz: float = 12.0
    cw_doppler_min_hz: float = 18.0
    cw_doppler_max_hz: float = 220.0
    cw_spec_bins: int = 32  # Compact -160..+160 Hz slice saved on SonarFrame for Phase 3
    cw_spec_max_hz: float = 160.0

    # Continuous stateful Butterworth SOS bandpass pre-filters
    bandpass_low_hz: float = 18_800.0
    bandpass_high_hz: float = 20_300.0
    bandpass_order: int = 8

    # Guard-band acoustic ambient noise monitor (speech/room energy below CW tones)
    guard_low_hz: float = 13_500.0
    guard_high_hz: float = 15_800.0
    guard_order: int = 8
    ambient_window_sec: float = 2.5
    env_switch_hysteresis_sec: float = 2.0

    # Ambient guard_rms thresholds (linear float32 RMS in 13.5–15.8 kHz band)
    loud_guard_rms_thresh: float = 0.012
    quiet_guard_rms_thresh: float = 0.0022
    loud_sigma_thresh: float = 0.045
    quiet_sigma_thresh: float = 0.014

    fast_bg_alpha: float = 0.06  # Moving hand FMCW echoes (MTI)
    slow_bg_alpha: float = 0.004  # Slow 0.1–0.5 Hz chest displacement

    warmup_frames: int = 20
    lock_frames: int = 10
    startup_calibration_sec: float = 2.0
    sonar_bins: int = 64

    # Chest zone for contactless respiration selection
    chest_min_cm: float = 25.0
    chest_max_cm: float = 75.0
    breath_window_sec: float = 12.0
    breath_update_every_n: int = 12  # ~2 Hz NeuroKit2 refresh at 25 FPS

    # Stream & server controls
    queue_maxsize: int = 64
    default_calibration_sec: float = 5.0
    environment_mode: EnvironmentMode = "auto"
    mock_audio: bool = False
    device_in: int | str | None = None
    device_out: int | str | None = None

    # Phase 4 live ONNX Runtime PingNet classifier & Option B prototype bundle
    classifier_mode: ClassifierMode | None = None
    model_path: str = field(default_factory=lambda: DEFAULT_MODEL_PATH)
    proto_path: str = field(default_factory=lambda: DEFAULT_PROTO_PATH)

    def __post_init__(self) -> None:
        self.tx_gain = max(0.05, min(0.85, float(self.tx_gain)))
        if self.mock_audio is False and os.environ.get("PING_MOCK_AUDIO", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            self.mock_audio = True
        if self.classifier_mode is None:
            env_clf = os.environ.get("PING_CLASSIFIER", "").strip().lower()
            if env_clf in ("onnx", "dsp"):
                self.classifier_mode = env_clf  # type: ignore[assignment]
            else:
                self.classifier_mode = "onnx" if Path(self.model_path).is_file() else "dsp"

    @property
    def n_samples(self) -> int:
        return int(round(self.fs * self.chirp_dur))

    @property
    def fps(self) -> float:
        return 1.0 / self.chirp_dur

    @property
    def baseband_fs(self) -> float:
        return self.fs / float(self.cw_decim)

    @property
    def bandwidth_hz(self) -> float:
        return self.f_end - self.f_start

    @property
    def center_freq_hz(self) -> float:
        return 0.5 * (self.f_start + self.f_end)

    @property
    def cm_per_sample(self) -> float:
        return SPEED_OF_SOUND_CM_S / (2.0 * self.fs)

    @property
    def min_bin(self) -> int:
        return max(1, int(round(self.min_cm / self.cm_per_sample)))

    @property
    def max_bin(self) -> int:
        return min(self.n_samples // 2, int(round(self.max_cm / self.cm_per_sample)))

    @property
    def chest_min_bin(self) -> int:
        return max(self.min_bin, int(round(self.chest_min_cm / self.cm_per_sample)))

    @property
    def chest_max_bin(self) -> int:
        return min(self.max_bin, int(round(self.chest_max_cm / self.cm_per_sample)))
