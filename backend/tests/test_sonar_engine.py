"""Physics tests for `SonarEngine` FMCW matched filtering, phase lock, and calibration."""

from __future__ import annotations

import numpy as np

from ping_backend.config import SonarConfig
from ping_backend.sonar_engine import MockSonarSource, SonarEngine
from ping_backend.tracker import parabolic_peak_bin


def _run_warmup_and_lock(engine: SonarEngine, src: MockSonarSource) -> None:
    total = engine.cfg.warmup_frames + engine.cfg.lock_frames + 4
    for _ in range(total):
        engine.process_frame(src.next_frame())


def test_direct_path_lock_and_range_recovery() -> None:
    for target_cm in (30.0, 55.0):
        cfg = SonarConfig(
            warmup_frames=6,
            lock_frames=6,
            startup_calibration_sec=0.0,
            mock_audio=True,
        )
        engine = SonarEngine(cfg)
        src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=7)
        src.present = False

        _run_warmup_and_lock(engine, src)
        # 8th-order SOS bandpass shifts direct path and echoes equally by filter group delay
        assert engine.direct_bin is not None
        assert engine.direct_bin > 0

        for _ in range(5):
            engine.process_frame(src.next_frame())
        src.present = True
        src.chest_amp_cm = 0.0
        src.set_target(target_cm, gain=0.45)

        frame = engine.process_frame(src.next_frame())
        assert frame.locked
        sub_bin, _ = parabolic_peak_bin(frame.fast_mag)
        est_cm = (cfg.min_bin + sub_bin) * cfg.cm_per_sample
        # 1.0 kHz lightweight FMCW assist (19.35–20.35 kHz) with simultaneous 48 cm torso echo
        assert abs(est_cm - target_cm) <= 5.0, f"expected ~{target_cm} cm, got {est_cm:.2f} cm"
        assert len(frame.sonar_row) == 64
        assert all(0.0 <= v <= 1.0 for v in frame.sonar_row)


def test_room_calibration_computes_mu_sigma_and_completes() -> None:
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
    )
    engine = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=99)
    src.set_target(None)

    _run_warmup_and_lock(engine, src)
    engine.start_calibration(duration_sec=0.6)
    assert engine.calibrating

    saw_calibrating = False
    completed = False
    progresses: list[float] = []
    for _ in range(40):
        frame = engine.process_frame(src.next_frame())
        if frame.calibrating:
            saw_calibrating = True
            progresses.append(frame.calibration_progress)
        elif saw_calibrating and frame.calibration_progress == 1.0:
            completed = True
            break

    assert saw_calibrating
    assert completed
    assert engine.calibrated
    assert progresses[-1] > progresses[0]
    assert np.all(np.isfinite(engine.room_mu))
    assert np.all(engine.room_sigma > 0.0)
    assert np.all(np.isfinite(engine.room_sigma))
