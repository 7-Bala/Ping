"""Phase 2.6 tests for Hybrid Stereo CW-Doppler (17.6/18.4 kHz) + FMCW acoustic engine."""

from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.classifier import DSPKinematicClassifier, KinematicSample
from ping_backend.config import ENVIRONMENT_PROFILES, SonarConfig
from ping_backend.server import PingPipelineRuntime, create_app
from ping_backend.sonar_engine import MockSonarSource, SonarEngine


def test_cw_tones_exact_integer_cycle_continuity() -> None:
    cfg = SonarConfig(mock_audio=True)
    # Exact integer cycles per 40 ms block guarantee zero boundary click & zero 25 Hz AM sideband
    assert abs((cfg.f_left * cfg.chirp_dur) - round(cfg.f_left * cfg.chirp_dur)) < 1e-9
    assert abs((cfg.f_right * cfg.chirp_dur) - round(cfg.f_right * cfg.chirp_dur)) < 1e-9

    t = np.arange(cfg.n_samples, dtype=np.float64) / cfg.fs
    cw_l = cfg.cw_amp * np.sin(2.0 * np.pi * cfg.f_left * t)
    cw_r = cfg.cw_amp * np.sin(2.0 * np.pi * cfg.f_right * t)
    # Check boundary derivative continuity between last sample and wrapped sample 0
    step_l = abs(cw_l[1] - cw_l[0])
    wrap_l = abs(cw_l[0] - cw_l[-1])
    assert abs(wrap_l - step_l) < 1e-6

    step_r = abs(cw_r[1] - cw_r[0])
    wrap_r = abs(cw_r[0] - cw_r[-1])
    assert abs(wrap_r - step_r) < 1e-6

    eng = SonarEngine(cfg)
    assert float(np.max(np.abs(eng.tx_left))) <= 0.90
    assert float(np.max(np.abs(eng.tx_right))) <= 0.90


def test_directional_doppler_velocity_and_sidebands() -> None:
    cfg = SonarConfig(warmup_frames=6, lock_frames=6, startup_calibration_sec=0.0, mock_audio=True)

    # Approaching hand -> +vel > +20 cm/s, e_pos >> e_neg
    eng_app = SonarEngine(cfg)
    src_app = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=11)
    src_app.chest_amp_cm = 0.0
    src_app.set_trajectory(
        lambda t_abs: (
            np.zeros_like(t_abs),
            np.maximum(15.0, 62.0 - 45.0 * np.maximum(0.0, t_abs - 0.6)),
            np.where(t_abs >= 0.6, 0.45, 0.0),
        )
    )
    vels_app = []
    pos_e, neg_e = 0.0, 0.0
    for i in range(32):
        fr = eng_app.process_frame(src_app.next_frame(), timestamp=i * 0.04)
        if i >= 20:
            vels_app.append(0.5 * (fr.vel_l_cms + fr.vel_r_cms))
            pos_e += fr.e_l_pos + fr.e_r_pos
            neg_e += fr.e_l_neg + fr.e_r_neg
    assert float(np.mean(vels_app)) > 20.0, f"expected > +20 cm/s approaching, got {np.mean(vels_app):.1f}"
    assert pos_e > 4.0 * neg_e

    # Receding hand -> -vel < -20 cm/s, e_neg >> e_pos
    eng_rec = SonarEngine(cfg)
    src_rec = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=12)
    src_rec.chest_amp_cm = 0.0
    src_rec.set_trajectory(
        lambda t_abs: (
            np.zeros_like(t_abs),
            np.minimum(78.0, 20.0 + 45.0 * np.maximum(0.0, t_abs - 0.6)),
            np.where(t_abs >= 0.6, 0.45, 0.0),
        )
    )
    vels_rec = []
    pos_e, neg_e = 0.0, 0.0
    for i in range(32):
        fr = eng_rec.process_frame(src_rec.next_frame(), timestamp=i * 0.04)
        if i >= 20:
            vels_rec.append(0.5 * (fr.vel_l_cms + fr.vel_r_cms))
            pos_e += fr.e_l_pos + fr.e_r_pos
            neg_e += fr.e_l_neg + fr.e_r_neg
    assert float(np.mean(vels_rec)) < -20.0, f"expected < -20 cm/s receding, got {np.mean(vels_rec):.1f}"
    assert neg_e > 4.0 * pos_e


def test_stereo_lateral_swipe_triggers_swipe_via_lr_balance_shift() -> None:
    cfg = SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=1.2,
        environment_mode="quiet",
        mock_audio=True,
        classifier_mode="dsp",
    )
    rt = PingPipelineRuntime(cfg)
    src = rt.engine.mock_source
    assert src is not None
    src.set_noise_profile("quiet")
    src.chest_amp_cm = 0.0
    src.set_target(None)
    rt.engine.start()

    # Lock + startup cal
    for i in range(52):
        rt._step_once(src.next_frame(), timestamp=i * 0.04)

    # Inject Left -> Right swipe pass across stereo speakers (duration 0.65 s)
    t_start = 52 * 0.04
    src.set_trajectory(
        lambda t_abs: (
            -34.0 + 104.0 * np.clip((t_abs - t_start) / 0.65, 0.0, 1.0),
            np.full_like(t_abs, 22.0),
            np.where((t_abs >= t_start) & (t_abs <= t_start + 0.65), 0.50, 0.0),
        )
    )
    lr_vals = []
    seen = set()
    for j in range(36):
        t = (52 + j) * 0.04
        fr = rt.engine.process_frame(src.next_frame(), timestamp=t)
        if fr.doppler_ratio > 3.2:
            lr_vals.append(fr.lr_balance)
        # Step tracker + classifier directly from same frame
        el = fr.e_l_pos + fr.e_l_neg
        er = fr.e_r_pos + fr.e_r_neg
        vel = (el * fr.vel_l_cms + er * fr.vel_r_cms) / (el + er + 1e-12)
        tr = rt.tracker.update(
            fr.fast_energy_z, abs(fr.z_slow), 0.04,
            fast_mag=fr.fast_mag, profile=fr.profile, noise_gated=fr.noise_gated,
            doppler_ratio=fr.doppler_ratio, doppler_vel_cms=vel,
        )
        cls = rt.classifier.update(
            KinematicSample(
                t, tr.hand_cm, tr.hand_vel_cms, tr.peak_z, tr.spectral_spread,
                True, fr.calibrating, tr.hand_locked, fr.noise_gated,
                fr.e_l_pos, fr.e_l_neg, fr.e_r_pos, fr.e_r_neg,
                fr.vel_l_cms, fr.vel_r_cms, fr.lr_balance,
                fr.doppler_ratio_l, fr.doppler_ratio_r, fr.doppler_ratio, tr.fmcw_locked,
            ),
            profile=fr.profile,
        )
        seen.add(cls.gesture)

    assert len(lr_vals) >= 4
    assert min(lr_vals) < 0.0 and max(lr_vals) > 0.0, f"expected L->R balance flip, got {lr_vals}"
    assert "swipe" in seen, f"expected swipe, saw {seen}"
    assert "push" not in seen and "wave" not in seen, f"confused swipe with {seen}"


def test_stereo_classifier_all_8_gestures_across_all_environments() -> None:
    dt = 0.04
    for env in ("quiet", "balanced", "loud"):
        prof = ENVIRONMENT_PROFILES[env]  # type: ignore[index]
        hi = prof.doppler_ratio_thresh + 4.0
        clf = DSPKinematicClassifier()

        # 1. Idle
        assert clf.update(KinematicSample(0.0, None, 0.0, 0.5, 0.0, hand_locked=False), prof).gesture == "idle"

        # 2. Push
        clf.reset(); seen = set()
        for i in range(18):
            seen.add(clf.update(KinematicSample(
                i * dt, 50.0 - i * 1.1, 28.0, 7.0, 0.06, True, False, True, False,
                0.08, 0.01, 0.08, 0.01, 28.0, 28.0, 0.0, hi, hi, hi, False,
            ), prof).gesture)
        assert "push" in seen, f"{env}: push missing ({seen})"

        # 3. Pull
        clf.reset(); seen = set()
        for i in range(18):
            seen.add(clf.update(KinematicSample(
                i * dt, 24.0 + i * 1.1, -28.0, 7.0, 0.06, True, False, True, False,
                0.01, 0.08, 0.01, 0.08, -28.0, -28.0, 0.0, hi, hi, hi, False,
            ), prof).gesture)
        assert "pull" in seen, f"{env}: pull missing ({seen})"

        # 4. Wave (balanced oscillating radial Doppler)
        clf.reset(); seen = set()
        for i in range(36):
            t = i * dt
            v = 34.0 * math.sin(2.0 * math.pi * 2.1 * t)
            ep, en = (0.08, 0.01) if v > 0 else (0.01, 0.08)
            seen.add(clf.update(KinematicSample(
                t, 34.0, v, 7.0, 0.08, True, False, True, False,
                ep, en, ep, en, v, v, 0.0, hi, hi, hi, False,
            ), prof).gesture)
        assert "wave" in seen, f"{env}: wave missing ({seen})"

        # 5. Double tap (two crisp short bursts separated by 300 ms valley)
        clf.reset(); seen = set()
        for i in range(30):
            t = i * dt
            hit = (0.16 <= t <= 0.30) or (0.60 <= t <= 0.74)
            r = hi if hit else 0.8
            ep = 0.07 if hit else 0.002
            seen.add(clf.update(KinematicSample(
                t, 28.0 if hit else None, 22.0 if hit else 0.0, 7.0 if hit else 0.5,
                0.05, True, False, hit, False,
                ep, 0.005, ep, 0.005, 22.0 if hit else 0.0, 22.0 if hit else 0.0,
                0.0, r, r, r, False,
            ), prof).gesture)
        assert "double_tap" in seen, f"{env}: double_tap missing ({seen})"

        # 6. Swipe (Left->Right handoff)
        clf.reset(); seen = set()
        for i in range(18):
            t = i * dt
            dl = hi if t <= 0.32 else 1.0
            dr = hi if t >= 0.20 else 1.0
            lr = -0.65 if t < 0.20 else (0.0 if t <= 0.32 else 0.65)
            seen.add(clf.update(KinematicSample(
                t, 26.0, 8.0, 7.0, 0.06, True, False, True, False,
                0.04, 0.03, 0.04, 0.03, 8.0, 8.0, lr, dl, dr, max(dl, dr), False,
            ), prof).gesture)
        assert "swipe" in seen, f"{env}: swipe missing ({seen})"

        # 7. Orbit (lr_balance & radial velocity in quadrature)
        clf.reset(); seen = set()
        for i in range(36):
            t = i * dt
            ang = 2.0 * math.pi * 0.72 * t
            v = 28.0 * math.sin(ang)
            lr = 0.65 * math.cos(ang)
            ep, en = (0.06, 0.02) if v > 0 else (0.02, 0.06)
            seen.add(clf.update(KinematicSample(
                t, 34.0, v, 6.5, 0.08, True, False, True, False,
                ep, en, ep, en, v, v, lr, hi, hi, hi, False,
            ), prof).gesture)
        assert "orbit" in seen, f"{env}: orbit missing ({seen})"

        # 8. Hold (calm FMCW lock in 15..55 cm with quiet Doppler)
        clf.reset(); seen = set()
        for i in range(24):
            t = i * dt
            seen.add(clf.update(KinematicSample(
                t, 30.0, 0.5, 7.5, 0.06, True, False, True, False,
                0.002, 0.002, 0.002, 0.002, 0.5, 0.5, 0.0, 1.0, 1.0, 1.0, True,
            ), prof).gesture)
        assert "hold" in seen, f"{env}: hold missing ({seen})"


def test_health_exposes_stereo_snr_and_mode() -> None:
    cfg = SonarConfig(warmup_frames=2, lock_frames=3, startup_calibration_sec=0.0, mock_audio=True)
    app = create_app(cfg)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/ping") as ws:
            for _ in range(8):
                ws.receive_text()
            health = client.get("/health").json()
            assert health["stereoMode"] is True
            assert isinstance(health["leftSnrDb"], (int, float))
            assert isinstance(health["rightSnrDb"], (int, float))
            assert health["leftSnrDb"] > 20.0
            assert health["rightSnrDb"] > 20.0


def test_cw_plus_fmcw_recovers_15_bpm_breathing() -> None:
    cfg = SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=0.0,
        mock_audio=True,
    )
    rt = PingPipelineRuntime(cfg)
    src = rt.engine.mock_source
    assert src is not None
    src.set_noise_profile("quiet")
    src.breathing_bpm = 15.0
    src.set_target(None)
    rt.engine.start()

    bpms = []
    for i in range(420):
        tel = rt._step_once(src.next_frame(), timestamp=i * 0.04)
        if tel.breathingValid and i >= 260:
            bpms.append(tel.breathingBpm)

    assert len(bpms) >= 30
    med_bpm = float(np.median(bpms))
    assert abs(med_bpm - 15.0) <= 1.5, f"expected ~15.0 BPM, got {med_bpm:.2f}"
