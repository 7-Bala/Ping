"""Target depth tracker (sub-bin parabolic + 1-Euro filter) and presence hysteresis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import SonarConfig
from .schemas import PresenceState


class OneEuroFilter:
    """Casiez et al. (2012) adaptive low-pass filter: steady at rest, crisp during fast motion."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    def filter(self, x: float, dt: float) -> float:
        if not math.isfinite(x):
            return self._x_prev if self._x_prev is not None else 0.0
        safe_dt = max(1e-4, min(0.2, dt))
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x
        dx = (x - self._x_prev) / safe_dt
        a_d = self._alpha(self.d_cutoff, safe_dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(cutoff, safe_dt)
        x_hat = a_x * x + (1.0 - a_x) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


def parabolic_peak_bin(energy: np.ndarray) -> tuple[float, float]:
    """Returns sub-bin peak index and peak value using 3-point parabolic interpolation."""
    if energy.size == 0:
        return 0.0, 0.0
    idx = int(np.argmax(energy))
    peak = float(energy[idx])
    if idx <= 0 or idx >= energy.size - 1:
        return float(idx), peak
    y0 = float(energy[idx - 1])
    y1 = peak
    y2 = float(energy[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return float(idx), peak
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return float(idx) + delta, peak


@dataclass(slots=True)
class TrackState:
    hand_cm: float | None
    hand_vel_cms: float  # + approaching, - receding
    peak_z: float
    spectral_spread: float
    presence_state: PresenceState


class HandAndPresenceTracker:
    """Tracks continuous hand depth/velocity and hysteresis-debounced room presence."""

    def __init__(self, cfg: SonarConfig) -> None:
        self.cfg = cfg
        self._cm_filter = OneEuroFilter(min_cutoff=1.4, beta=0.06, d_cutoff=1.2)
        self._vel_filter = OneEuroFilter(min_cutoff=1.8, beta=0.08, d_cutoff=1.5)
        self._prev_cm: float | None = None

        # Hysteresis presence state machine
        self._presence: PresenceState = "seated"
        self._active_time = 0.0
        self._quiet_time = 0.0

        self.hand_detect_z: float = 3.2
        self.presence_detect_z: float = 1.8

    def reset(self) -> None:
        self._cm_filter.reset()
        self._vel_filter.reset()
        self._prev_cm = None
        self._presence = "absent"
        self._active_time = 0.0
        self._quiet_time = 0.0

    def update_presence_only(self, energy_20_85_z: float, dt: float) -> PresenceState:
        """Pure hysteresis presence state machine (used directly by unit tests too)."""
        safe_dt = max(0.0, min(0.2, dt))
        present_signal = energy_20_85_z >= self.presence_detect_z

        if present_signal:
            self._quiet_time = 0.0
            self._active_time += safe_dt
            if self._presence == "absent" and self._active_time >= 0.20:
                self._presence = "approaching"
                self._active_time = 0.0
            elif self._presence == "approaching" and self._active_time >= 0.50:
                self._presence = "seated"
                self._active_time = 0.0
            elif self._presence == "leaving":
                self._presence = "seated"
                self._active_time = 0.0
        else:
            self._active_time = 0.0
            self._quiet_time += safe_dt
            if self._presence == "seated" and self._quiet_time >= 2.0:
                self._presence = "leaving"
                self._quiet_time = 0.0
            elif self._presence == "leaving" and self._quiet_time >= 1.2:
                self._presence = "absent"
                self._quiet_time = 0.0
            elif self._presence == "approaching" and self._quiet_time >= 0.6:
                self._presence = "absent"
                self._quiet_time = 0.0

        return self._presence

    def update(
        self,
        fast_energy_z: np.ndarray,
        slow_mag: np.ndarray,
        dt: float,
    ) -> TrackState:
        """Updates hand depth, signed velocity, spectral spread, and presence state."""
        safe_dt = max(1e-3, min(0.2, dt))

        # Presence signal combines sustained slow-MTI chest energy + moving fast energy
        fast_peak_bin, peak_z = parabolic_peak_bin(fast_energy_z)
        slow_score = float(np.percentile(slow_mag, 90)) if slow_mag.size else 0.0
        presence_energy = max(peak_z, slow_score * 25.0)
        presence = self.update_presence_only(presence_energy, safe_dt)

        # Energy spread (how many bins sit above half-peak) helps separate orbit/wave/swipe
        if peak_z >= self.hand_detect_z:
            above_half = float(np.sum(fast_energy_z >= (0.5 * peak_z)))
            spread = above_half / max(1.0, float(fast_energy_z.size))
            raw_cm = (self.cfg.min_bin + fast_peak_bin) * self.cfg.cm_per_sample
            raw_cm = max(self.cfg.min_cm, min(self.cfg.max_cm, raw_cm))
            filt_cm = max(self.cfg.min_cm, min(self.cfg.max_cm, self._cm_filter.filter(raw_cm, safe_dt)))
            if self._prev_cm is None:
                raw_vel = 0.0
            else:
                # Positive = approaching (depth decreasing), Negative = receding
                raw_vel = max(-180.0, min(180.0, (self._prev_cm - filt_cm) / safe_dt))
            self._prev_cm = filt_cm
            filt_vel = self._vel_filter.filter(raw_vel, safe_dt)
            hand_cm: float | None = round(filt_cm, 2)
            hand_vel = round(filt_vel, 2)
        else:
            self._prev_cm = None
            self._cm_filter.reset()
            self._vel_filter.reset()
            hand_cm = None
            hand_vel = 0.0
            spread = 0.0

        return TrackState(
            hand_cm=hand_cm,
            hand_vel_cms=hand_vel,
            peak_z=peak_z,
            spectral_spread=spread,
            presence_state=presence,
        )
