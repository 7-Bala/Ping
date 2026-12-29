"""Configuration parameters for Ping's 18–20 kHz FMCW sonar pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass

SPEED_OF_SOUND_CM_S = 34300.0


@dataclass(slots=True)
class SonarConfig:
    """Verified hardware sweet-spot parameters measured on MacBook Air M4."""

    fs: int = 48_000
    f_start: float = 18_000.0
    f_end: float = 20_000.0
    chirp_dur: float = 0.04  # 40 ms chirp -> 25 FPS
    min_cm: float = 10.0
    max_cm: float = 90.0
    tx_gain: float = 0.65
    tukey_alpha: float = 0.10

    fast_bg_alpha: float = 0.06  # Moving hand echoes (MTI)
    slow_bg_alpha: float = 0.004  # Slow 0.1–0.5 Hz chest displacement

    warmup_frames: int = 20
    lock_frames: int = 10
    sonar_bins: int = 64

    # Chest zone for contactless respiration selection
    chest_min_cm: float = 25.0
    chest_max_cm: float = 75.0
    breath_window_sec: float = 12.0
    breath_update_every_n: int = 12  # ~2 Hz NeuroKit2 refresh at 25 FPS

    # Stream & server controls
    queue_maxsize: int = 64
    default_calibration_sec: float = 5.0
    mock_audio: bool = False
    device_in: int | str | None = None
    device_out: int | str | None = None

    def __post_init__(self) -> None:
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
