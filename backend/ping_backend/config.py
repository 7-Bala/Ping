"""Configuration parameters and adaptive environment profiles for Ping FMCW sonar."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

SPEED_OF_SOUND_CM_S = 34300.0

EnvironmentName = Literal["quiet", "balanced", "loud"]
EnvironmentMode = Literal["auto", "quiet", "balanced", "loud"]

ENV_NAMES: tuple[EnvironmentName, ...] = ("quiet", "balanced", "loud")
ENV_MODES: tuple[EnvironmentMode, ...] = ("auto", "quiet", "balanced", "loud")


@dataclass(frozen=True, slots=True)
class EnvironmentProfile:
    """Detection thresholds, latching, and gain tuning per acoustic environment."""

    name: EnvironmentName
    peak_z_thresh: float
    prominence_thresh: float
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
    """Verified hardware sweet-spot parameters measured on MacBook Air M4."""

    fs: int = 48_000
    f_start: float = 18_000.0
    f_end: float = 20_000.0
    chirp_dur: float = 0.04  # 40 ms chirp -> 25 FPS
    min_cm: float = 10.0
    max_cm: float = 90.0
    tx_gain: float = 0.72  # capped <= 0.85 to avoid speaker harmonics
    tukey_alpha: float = 0.10

    # Continuous stateful Butterworth SOS bandpass pre-filters
    bandpass_low_hz: float = 17_700.0
    bandpass_high_hz: float = 20_300.0
    bandpass_order: int = 8

    # Guard-band acoustic ambient noise monitor (speech/room energy below chirp)
    guard_low_hz: float = 13_500.0
    guard_high_hz: float = 16_000.0
    guard_order: int = 6
    ambient_window_sec: float = 2.5
    env_switch_hysteresis_sec: float = 2.0

    # Ambient guard_rms thresholds (linear float32 RMS in 13.5–16 kHz band)
    loud_guard_rms_thresh: float = 0.012
    quiet_guard_rms_thresh: float = 0.0022
    loud_sigma_thresh: float = 0.045
    quiet_sigma_thresh: float = 0.014

    fast_bg_alpha: float = 0.06  # Moving hand echoes (MTI)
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

    def __post_init__(self) -> None:
        self.tx_gain = max(0.05, min(0.85, float(self.tx_gain)))
        if self.mock_audio is False and os.environ.get("PING_MOCK_AUDIO", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            self.mock_audio = True

    @property
    def n_samples(self) -> int:
        return int(round(self.fs * self.chirp_dur))

    @property
    def fps(self) -> float:
        return 1.0 / self.chirp_dur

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
