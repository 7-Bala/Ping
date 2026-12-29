"""Tests for NeuroKit2-backed contactless `RespirationEstimator`."""

from __future__ import annotations

import math

import numpy as np

from ping_backend.config import SonarConfig
from ping_backend.respiration import RespirationEstimator


def _make_chest_slice(cfg: SonarConfig, t: float, bpm: float = 15.0, target_bin: int = 45) -> np.ndarray:
    """Synthesizes complex slow-MTI chest-zone array with sinusoidal phase modulation."""
    n_bins = cfg.chest_max_bin - cfg.chest_min_bin
    z = np.full(n_bins, 1e-4 + 0j, dtype=np.complex128)
    # 19 kHz carrier phase excursion for +/- 0.25 cm chest motion (~1.74 rad)
    freq_hz = bpm / 60.0
    phi = 1.75 * math.sin(2.0 * math.pi * freq_hz * t)
    # Spread slightly across 3 neighboring bins just like a Hann-windowed FMCW main lobe
    for offset, amp in ((-1, 0.14), (0, 0.28), (1, 0.14)):
        idx = target_bin + offset
        if 0 <= idx < n_bins:
            z[idx] = amp * np.exp(1j * phi)
    return z


def test_neurokit2_recovers_15_bpm_and_valid_phase() -> None:
    cfg = SonarConfig(breath_window_sec=12.0, breath_update_every_n=12)
    est = RespirationEstimator(cfg)

    n_frames = int(12.0 * cfg.fps)
    last = None
    for i in range(n_frames):
        t = i * cfg.chirp_dur
        z_slow = _make_chest_slice(cfg, t, bpm=15.0, target_bin=48)
        last = est.update(z_slow, dt=cfg.chirp_dur, present=True, gross_motion_z=0.8)

    assert last is not None
    assert math.isfinite(last.bpm)
    assert math.isfinite(last.phase)
    assert 0.0 <= last.phase <= 2.0 * math.pi + 1e-6
    assert last.valid, f"expected valid respiration estimate, got valid={last.valid}, bpm={last.bpm}"
    assert abs(last.bpm - 15.0) <= 1.5, f"expected ~15.0 BPM, got {last.bpm:.2f} BPM"


def test_gross_motion_and_absence_gate_valid_flag_without_nan() -> None:
    cfg = SonarConfig(breath_window_sec=12.0, breath_update_every_n=10)
    est = RespirationEstimator(cfg)

    for i in range(250):
        z_slow = _make_chest_slice(cfg, i * cfg.chirp_dur, bpm=14.0)
        res = est.update(z_slow, dt=cfg.chirp_dur, present=True, gross_motion_z=0.5)

    prev_bpm = res.bpm

    # Inject strong gross motion burst
    for i in range(25):
        noisy = np.full(cfg.chest_max_bin - cfg.chest_min_bin, 5.0 + 3.0j, dtype=np.complex128)
        res_motion = est.update(noisy, dt=cfg.chirp_dur, present=True, gross_motion_z=18.0)
        assert math.isfinite(res_motion.bpm)
        assert math.isfinite(res_motion.phase)
        assert not res_motion.valid
        assert abs(res_motion.bpm - prev_bpm) < 1.5

    # Absent state gates valid=False cleanly
    res_abs = est.update(noisy, dt=cfg.chirp_dur, present=False, gross_motion_z=0.0)
    assert not res_abs.valid
    assert math.isfinite(res_abs.bpm)
    assert 6.0 <= res_abs.bpm <= 30.0
