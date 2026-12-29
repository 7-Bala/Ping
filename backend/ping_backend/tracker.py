"""Coherent hand depth tracker (prominence, track-before-detect, jump gate) and calm presence."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ENVIRONMENT_PROFILES, EnvironmentProfile, SonarConfig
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
    peak_prominence: float
    active_bin_ratio: float
    hand_locked: bool
    spectral_spread: float
    presence_state: PresenceState


class HandAndPresenceTracker:
    """Noise-immune hand tracker with track-before-detect, max-jump gate & calm presence."""

    def __init__(self, cfg: SonarConfig) -> None:
        self.cfg = cfg
        self._cm_filter = OneEuroFilter(min_cutoff=1.4, beta=0.06, d_cutoff=1.2)
        self._vel_filter = OneEuroFilter(min_cutoff=1.8, beta=0.08, d_cutoff=1.5)

        # Track-before-detect & jump-association state
        self._locked = False
        self._prev_cm: float | None = None
        self._last_vel: float = 0.0
        self._cand_cms: list[float] = []
        self._jump_cands: list[float] = []
        self._miss_count = 0

        self.acquire_frames: int = 3
        self.max_jump_cm: float = 22.0
        self.local_search_cm: float = 18.0
        self.max_hold_misses: int = 2

        # Calm presence hysteresis (>= 6.0 s quiet before leaving -> absent)
        self._presence: PresenceState = "seated"
        self._active_time = 0.0
        self._quiet_time = 0.0
        self.presence_detect_z: float = 2.0

    def reset(self, start_absent: bool = False) -> None:
        self._cm_filter.reset()
        self._vel_filter.reset()
        self._locked = False
        self._prev_cm = None
        self._last_vel = 0.0
        self._cand_cms.clear()
        self._jump_cands.clear()
        self._miss_count = 0
        self._presence = "absent" if start_absent else "seated"
        self._active_time = 0.0
        self._quiet_time = 0.0

    def update_presence_only(self, energy_20_85_z: float, dt: float) -> PresenceState:
        """Calm hysteresis presence state machine (6.0 s quiet before leaving)."""
        safe_dt = max(0.0, min(0.2, dt))
        present_signal = energy_20_85_z >= self.presence_detect_z

        if present_signal:
            self._quiet_time = 0.0
            self._active_time += safe_dt
            if self._presence == "absent" and self._active_time >= 0.25:
                self._presence = "approaching"
                self._active_time = 0.0
            elif self._presence == "approaching" and self._active_time >= 0.60:
                self._presence = "seated"
                self._active_time = 0.0
            elif self._presence == "leaving":
                self._presence = "seated"
                self._active_time = 0.0
        else:
            self._active_time = 0.0
            self._quiet_time += safe_dt
            if self._presence == "seated" and self._quiet_time >= 6.0:
                self._presence = "leaving"
                self._quiet_time = 0.0
            elif self._presence == "leaving" and self._quiet_time >= 1.5:
                self._presence = "absent"
                self._quiet_time = 0.0
            elif self._presence == "approaching" and self._quiet_time >= 0.8:
                self._presence = "absent"
                self._quiet_time = 0.0

        return self._presence

    def _bin_to_cm(self, sub_bin: float) -> float:
        cm = (self.cfg.min_bin + sub_bin) * self.cfg.cm_per_sample
        return max(self.cfg.min_cm, min(self.cfg.max_cm, cm))

    def _find_local_peak(
        self,
        fast_energy_z: np.ndarray,
        center_cm: float,
        half_width_cm: float,
    ) -> tuple[float, float] | None:
        lo_cm = max(self.cfg.min_cm, center_cm - half_width_cm)
        hi_cm = min(self.cfg.max_cm, center_cm + half_width_cm)
        lo_b = max(0, int(round(lo_cm / self.cfg.cm_per_sample)) - self.cfg.min_bin)
        hi_b = min(
            fast_energy_z.size,
            int(round(hi_cm / self.cfg.cm_per_sample)) - self.cfg.min_bin + 1,
        )
        if hi_b <= lo_b:
            return None
        sub_slice = fast_energy_z[lo_b:hi_b]
        local_idx, local_peak = parabolic_peak_bin(sub_slice)
        return self._bin_to_cm(lo_b + local_idx), local_peak

    def _release_track(self) -> None:
        self._locked = False
        self._prev_cm = None
        self._last_vel = 0.0
        self._cand_cms.clear()
        self._jump_cands.clear()
        self._miss_count = 0
        self._cm_filter.reset()
        self._vel_filter.reset()

    def _commit_measurement(self, raw_cm: float, dt: float) -> tuple[float, float]:
        filt_cm = max(self.cfg.min_cm, min(self.cfg.max_cm, self._cm_filter.filter(raw_cm, dt)))
        if self._prev_cm is None:
            raw_vel = 0.0
        else:
            raw_vel = max(-180.0, min(180.0, (self._prev_cm - filt_cm) / dt))
        self._prev_cm = filt_cm
        filt_vel = self._vel_filter.filter(raw_vel, dt)
        self._last_vel = filt_vel
        return round(filt_cm, 2), round(filt_vel, 2)

    def update(
        self,
        fast_energy_z: np.ndarray,
        slow_mag: np.ndarray,
        dt: float,
        fast_mag: np.ndarray | None = None,
        profile: EnvironmentProfile | None = None,
        noise_gated: bool = False,
    ) -> TrackState:
        """Updates coherent hand track and presence state under active `EnvironmentProfile`."""
        safe_dt = max(1e-3, min(0.2, dt))
        prof = profile or ENVIRONMENT_PROFILES["balanced"]

        # Peak energy & localized prominence
        fast_peak_bin, peak_z = parabolic_peak_bin(fast_energy_z)
        mag_arr = fast_mag if fast_mag is not None and fast_mag.size == fast_energy_z.size else fast_energy_z
        med_mag = float(np.median(mag_arr)) if mag_arr.size else 0.0
        peak_mag = float(np.max(mag_arr)) if mag_arr.size else 0.0
        prominence = peak_mag / (med_mag + 1e-9) if peak_mag > 0.0 else 0.0

        active_bin_ratio = (
            float(np.mean(fast_energy_z >= max(2.0, prof.peak_z_thresh * 0.55)))
            if fast_energy_z.size
            else 0.0
        )

        # Presence signal ignores noise-gated clap spikes
        slow_score = float(np.percentile(slow_mag, 90)) if slow_mag.size else 0.0
        presence_energy = slow_score * 25.0 if noise_gated else max(peak_z * (0.0 if active_bin_ratio > 0.55 else 1.0), slow_score * 25.0)
        presence = self.update_presence_only(presence_energy, safe_dt)

        is_valid = (
            (not noise_gated)
            and peak_z >= prof.peak_z_thresh
            and prominence >= prof.prominence_thresh
            and active_bin_ratio <= prof.active_bin_ratio_max
        )

        spread = (
            float(np.sum(fast_energy_z >= (0.5 * peak_z))) / max(1.0, float(fast_energy_z.size))
            if is_valid
            else 0.0
        )

        # If noise-gated while locked, hold track briefly without poisoning filters
        if noise_gated:
            if self._locked and self._prev_cm is not None:
                self._miss_count += 1
                if self._miss_count <= self.max_hold_misses:
                    return TrackState(
                        hand_cm=round(self._prev_cm, 2),
                        hand_vel_cms=round(self._last_vel * 0.5, 2),
                        peak_z=round(peak_z, 2),
                        peak_prominence=round(prominence, 2),
                        active_bin_ratio=round(active_bin_ratio, 3),
                        hand_locked=True,
                        spectral_spread=0.0,
                        presence_state=presence,
                    )
                self._release_track()
            return TrackState(
                hand_cm=None,
                hand_vel_cms=0.0,
                peak_z=round(peak_z, 2),
                peak_prominence=round(prominence, 2),
                active_bin_ratio=round(active_bin_ratio, 3),
                hand_locked=False,
                spectral_spread=0.0,
                presence_state=presence,
            )

        if not self._locked:
            # Track-before-detect: require `acquire_frames` consecutive coherent peaks
            if is_valid:
                raw_cm = self._bin_to_cm(fast_peak_bin)
                if not self._cand_cms or abs(raw_cm - self._cand_cms[-1]) <= self.max_jump_cm:
                    self._cand_cms.append(raw_cm)
                else:
                    self._cand_cms = [raw_cm]
                if len(self._cand_cms) >= self.acquire_frames:
                    self._locked = True
                    # Seed filter smoothly with median of acquisition cluster
                    seed_cm = float(np.median(self._cand_cms))
                    self._cand_cms.clear()
                    self._jump_cands.clear()
                    self._miss_count = 0
                    cm, vel = self._commit_measurement(seed_cm, safe_dt)
                    return TrackState(
                        hand_cm=cm,
                        hand_vel_cms=vel,
                        peak_z=round(peak_z, 2),
                        peak_prominence=round(prominence, 2),
                        active_bin_ratio=round(active_bin_ratio, 3),
                        hand_locked=True,
                        spectral_spread=spread,
                        presence_state=presence,
                    )
            else:
                self._cand_cms.clear()

            return TrackState(
                hand_cm=None,
                hand_vel_cms=0.0,
                peak_z=round(peak_z, 2),
                peak_prominence=round(prominence, 2),
                active_bin_ratio=round(active_bin_ratio, 3),
                hand_locked=False,
                spectral_spread=0.0,
                presence_state=presence,
            )

        # Already locked: associate measurement with max-jump gate
        prev_cm = self._prev_cm if self._prev_cm is not None else 40.0
        if is_valid:
            raw_cm = self._bin_to_cm(fast_peak_bin)
            if abs(raw_cm - prev_cm) <= self.max_jump_cm:
                self._jump_cands.clear()
                self._miss_count = 0
                cm, vel = self._commit_measurement(raw_cm, safe_dt)
                return TrackState(
                    hand_cm=cm,
                    hand_vel_cms=vel,
                    peak_z=round(peak_z, 2),
                    peak_prominence=round(prominence, 2),
                    active_bin_ratio=round(active_bin_ratio, 3),
                    hand_locked=True,
                    spectral_spread=spread,
                    presence_state=presence,
                )

            # Reject sudden >22 cm teleport: try local +/-18 cm search around previous track
            local = self._find_local_peak(fast_energy_z, prev_cm, self.local_search_cm)
            if local is not None and local[1] >= prof.peak_z_thresh:
                self._jump_cands.clear()
                self._miss_count = 0
                cm, vel = self._commit_measurement(local[0], safe_dt)
                return TrackState(
                    hand_cm=cm,
                    hand_vel_cms=vel,
                    peak_z=round(local[1], 2),
                    peak_prominence=round(prominence, 2),
                    active_bin_ratio=round(active_bin_ratio, 3),
                    hand_locked=True,
                    spectral_spread=spread,
                    presence_state=presence,
                )

            # Require 3 consecutive agreeing frames before jumping to a new location
            if not self._jump_cands or abs(raw_cm - self._jump_cands[-1]) <= self.max_jump_cm:
                self._jump_cands.append(raw_cm)
            else:
                self._jump_cands = [raw_cm]
            if len(self._jump_cands) >= self.acquire_frames:
                seed_cm = float(np.median(self._jump_cands))
                self._jump_cands.clear()
                self._miss_count = 0
                self._cm_filter.reset()
                self._vel_filter.reset()
                self._prev_cm = None
                cm, vel = self._commit_measurement(seed_cm, safe_dt)
                return TrackState(
                    hand_cm=cm,
                    hand_vel_cms=vel,
                    peak_z=round(peak_z, 2),
                    peak_prominence=round(prominence, 2),
                    active_bin_ratio=round(active_bin_ratio, 3),
                    hand_locked=True,
                    spectral_spread=spread,
                    presence_state=presence,
                )

        # Hold track briefly through up to `max_hold_misses` missed frames
        self._miss_count += 1
        if self._miss_count <= self.max_hold_misses:
            return TrackState(
                hand_cm=round(prev_cm, 2),
                hand_vel_cms=round(self._last_vel * 0.6, 2),
                peak_z=round(peak_z, 2),
                peak_prominence=round(prominence, 2),
                active_bin_ratio=round(active_bin_ratio, 3),
                hand_locked=True,
                spectral_spread=0.0,
                presence_state=presence,
            )

        self._release_track()
        return TrackState(
            hand_cm=None,
            hand_vel_cms=0.0,
            peak_z=round(peak_z, 2),
            peak_prominence=round(prominence, 2),
            active_bin_ratio=round(active_bin_ratio, 3),
            hand_locked=False,
            spectral_spread=0.0,
            presence_state=presence,
        )
