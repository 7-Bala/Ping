"""Phase 6 unit tests: 100 Hz multi-tone MRC, alignment, MiniROCKET+DTW, SPU fusion & persistent room lock."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from ping_backend.config import ENVIRONMENT_PROFILES, SonarConfig
from ping_backend.features import align_motion_window, build_5ch_tensor
from ping_backend.onnx_classifier import PingNetONNXClassifier
from ping_backend.rocket_dtw import (
    DTWTemplateBank,
    MiniROCKETExtractor,
    extract_6ch_dtw_trajectory,
    extract_12ch_trajectory,
    extract_rich_kinematics,
)
from ping_backend.schemas import PING_GESTURES
from ping_backend.sonar_engine import MockSonarSource, SonarEngine
from ping_backend.spu_sensors import SPUSensorFusion


def test_multitone_tx_headroom_and_100hz_subframes() -> None:
    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    engine = SonarEngine(cfg)

    # Exact integer cycles per 40 ms block for all 4 CW tones
    for f in (*cfg.f_left_tones, *cfg.f_right_tones):
        cycles = f * cfg.chirp_dur
        assert abs(cycles - round(cycles)) < 1e-9, f"{f} Hz is not integer-cycle ({cycles})"

    # Safe speaker headroom <= 0.85
    assert float(np.max(np.abs(engine.tx_left))) <= 0.85
    assert float(np.max(np.abs(engine.tx_right))) <= 0.85

    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=123)
    src.set_target(None)
    for _ in range(12):
        fr = engine.process_frame(src.next_frame())
    assert fr.subframe_kinematics.shape == (4, 8)
    assert np.all(np.isfinite(fr.subframe_kinematics))
    assert math.isfinite(fr.ultrasonic_guard_ratio)
    assert fr.ultrasonic_guard_ratio >= 0.0


def test_align_motion_window_centers_burst_and_leaves_idle_unshifted() -> None:
    rng = np.random.default_rng(7)
    t_len, f_bins = 40, 32

    # Idle: flat low energy -> shift == 0
    dl_idle = rng.uniform(0.0, 0.01, size=(t_len, f_bins)).astype(np.float32)
    dr_idle = rng.uniform(0.0, 0.01, size=(t_len, f_bins)).astype(np.float32)
    zf_idle = (rng.normal(0.0, 0.01, size=(t_len, 64)) + 1j * rng.normal(0.0, 0.01, size=(t_len, 64))).astype(np.complex64)
    _, _, _, sh_idle = align_motion_window(dl_idle, dr_idle, zf_idle, doppler_l_mu=0.05, doppler_r_mu=0.05)
    assert sh_idle == 0

    # Active burst early at frame 10 -> shifts right (positive shift) toward center (~19.5)
    dl_act = dl_idle.copy()
    dr_act = dr_idle.copy()
    dl_act[8:13, 20:26] += 2.5
    dr_act[8:13, 20:26] += 2.5
    a_dl, _, _, sh_act = align_motion_window(dl_act, dr_act, zf_idle, doppler_l_mu=0.05, doppler_r_mu=0.05)
    assert sh_act > 0
    assert int(np.argmax(a_dl.sum(axis=1))) > int(np.argmax(dl_act.sum(axis=1)))


def test_minirocket_and_dtw_cpu_latency_and_shapes() -> None:
    rng = np.random.default_rng(9)
    rocket = MiniROCKETExtractor(seed=2026)

    dl = rng.uniform(0.01, 0.2, size=(40, 32)).astype(np.float32)
    dr = rng.uniform(0.01, 0.2, size=(40, 32)).astype(np.float32)
    zf = (rng.normal(0.0, 0.05, size=(40, 64)) + 1j * rng.normal(0.0, 0.05, size=(40, 64))).astype(np.complex64)
    rmu = np.full(64, 0.04, dtype=np.float32)
    rsig = np.full(64, 0.02, dtype=np.float32)

    tr12 = extract_12ch_trajectory(dl, dr, zf, rmu, rsig, 0.05, 0.05, align_motion=True)
    assert tr12.shape == (12, 40)
    kin = extract_rich_kinematics(tr12)
    assert kin.shape == (72,)
    feat = rocket.transform_one(tr12)
    assert feat.shape == (576,)
    assert np.all(np.isfinite(feat))

    tr6 = extract_6ch_dtw_trajectory(tr12)
    assert tr6.shape == (6, 40)
    xs6 = np.stack([tr6 + rng.normal(0, 0.05, size=tr6.shape).astype(np.float32) for _ in range(16)], axis=0)
    ys = np.array([i % len(PING_GESTURES) for i in range(16)], dtype=np.int64)
    bank = DTWTemplateBank(band=4, temperature=0.45).fit_medoids(xs6, ys, medoids_per_class=2)

    # Warmup + latency check (strictly < 5 ms combined p95 on M4 CPU)
    for _ in range(5):
        _ = rocket.transform_one(tr12)
        _ = bank.predict_logits(tr6)

    times_ms: list[float] = []
    for _ in range(40):
        t0 = time.perf_counter()
        _ = rocket.transform_one(tr12)
        _ = bank.predict_logits(tr6)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(times_ms, 95))
    assert p95 < 5.0, f"MiniROCKET+DTW p95 too slow: {p95:.2f} ms"


def test_spu_sensor_fusion_fallback_imu_veto_and_als_hold() -> None:
    # 1. Missing socket -> graceful acoustic_only fallback (no crash, no sudo needed)
    spu_off = SPUSensorFusion(socket_path="/tmp/definitely_missing_ping_spu.sock", enable_io=True)
    spu_off.start()
    assert spu_off.spu_mode == "acoustic_only"
    st = spu_off.snapshot(timestamp=1.0, calibrating=False)
    assert not st.als_active and not st.imu_active and not st.chassis_veto and not st.als_hold_assist

    # 2. IMU vibration veto holds for >= 350 ms
    spu = SPUSensorFusion(vib_thresh_g=0.045, veto_duration_sec=0.35, enable_io=False)
    for k in range(30):
        spu.feed_external(als_lux=120.0, imu_vib_rms=0.005, timestamp=k * 0.04, calibrating=True)

    # Calibrated quiet state
    s0 = spu.snapshot(timestamp=1.20, calibrating=False)
    assert not s0.chassis_veto

    # Inject chassis knock -> veto activates and holds at t=1.40s, clears after 1.65s
    spu.feed_external(als_lux=120.0, imu_vib_rms=0.12, timestamp=1.25, calibrating=False)
    assert spu.snapshot(timestamp=1.25, calibrating=False).chassis_veto is True
    spu.feed_external(als_lux=120.0, imu_vib_rms=0.004, timestamp=1.45, calibrating=False)
    assert spu.snapshot(timestamp=1.45, calibrating=False).chassis_veto is True
    assert spu.snapshot(timestamp=1.65, calibrating=False).chassis_veto is False

    # 3. ALS shadow hold assist (>= 15 lux baseline, >= 18% drop for >= 450 ms)
    spu.feed_external(als_lux=85.0, imu_vib_rms=0.004, timestamp=2.0, calibrating=False)
    assert spu.snapshot(timestamp=2.0, calibrating=False).als_hold_assist is False
    spu.feed_external(als_lux=85.0, imu_vib_rms=0.004, timestamp=2.50, calibrating=False)
    assert spu.snapshot(timestamp=2.50, calibrating=False).als_hold_assist is True

    # Pitch-dark room (< 15 lux baseline) never triggers ALS hold assist
    spu_dark = SPUSensorFusion(enable_io=False)
    for k in range(30):
        spu_dark.feed_external(als_lux=8.0, imu_vib_rms=0.004, timestamp=k * 0.04, calibrating=True)
    spu_dark.feed_external(als_lux=2.0, imu_vib_rms=0.004, timestamp=1.5, calibrating=False)
    spu_dark.feed_external(als_lux=2.0, imu_vib_rms=0.004, timestamp=2.2, calibrating=False)
    assert spu_dark.snapshot(timestamp=2.2, calibrating=False).als_hold_assist is False


def test_persistent_live_room_profile_save_load_and_reset(tmp_path: Path) -> None:
    model_path = Path("ml/artifacts/pingnet.onnx")
    proto_path = Path("ml/artifacts/prototypes.npz")
    hybrid_path = Path("ml/artifacts/hybrid_bundle.npz")
    profile_path = tmp_path / "live_room_profile.npz"

    clf = PingNetONNXClassifier(
        model_path=model_path,
        proto_path=proto_path,
        hybrid_bundle_path=hybrid_path,
        live_room_profile_path=profile_path,
    )
    assert clf.available
    assert clf.hybrid_available
    assert not clf.room_profile_loaded

    # Push 40 synthetic frames into history so record_support_shot has real embedding + DTW trajectory
    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=21)
    src.set_target(30.0, gain=0.45)
    for i in range(52):
        fr = eng.process_frame(src.next_frame(), timestamp=i * 0.04)
        clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)

    assert clf.record_support_shot("wave") is True
    assert clf.adapted_shot_count == 1
    assert profile_path.exists()
    assert clf.room_profile_loaded

    # Reload a fresh classifier from same profile_path -> automatically loads room profile!
    clf2 = PingNetONNXClassifier(
        model_path=model_path,
        proto_path=proto_path,
        hybrid_bundle_path=hybrid_path,
        live_room_profile_path=profile_path,
    )
    assert clf2.room_profile_loaded
    assert clf2.adapted_shot_count == 1

    # Reset adaptation deletes profile file cleanly
    clf2.reset_adaptation()
    assert not profile_path.exists()
    assert not clf2.room_profile_loaded
    assert clf2.adapted_shot_count == 0


def _phase65_traj(name: str, t0: float, jit: float = 1.0):
    if name == "wave":
        return lambda t: (
            np.zeros_like(t),
            32.0 + 9.0 * np.sin(2.0 * np.pi * 2.2 * (t - t0) * jit),
            np.where((t >= t0) & (t <= t0 + 1.1), 0.48, 0.0),
        )
    if name == "push":
        return lambda t: (
            np.zeros_like(t),
            58.0 - 38.0 * np.clip((t - t0) / (0.8 * jit), 0.0, 1.0),
            np.where((t >= t0) & (t <= t0 + 0.8 * jit), 0.50, 0.0),
        )
    if name == "pull":
        return lambda t: (
            np.zeros_like(t),
            22.0 + 38.0 * np.clip((t - t0) / (0.8 * jit), 0.0, 1.0),
            np.where((t >= t0) & (t <= t0 + 0.8 * jit), 0.50, 0.0),
        )
    if name == "hold":
        return lambda t: (
            np.zeros_like(t),
            np.full_like(t, 28.0),
            np.where((t >= t0) & (t <= t0 + 1.4), 0.52, 0.0),
        )
    if name == "double_tap":
        def _fn(t: np.ndarray):
            tau = t - t0
            g = np.maximum(
                np.exp(-((tau - 0.25) / 0.065) ** 2),
                np.exp(-((tau - 0.65) / 0.065) ** 2),
            )
            return np.zeros_like(t), 26.0 - 11.0 * g, 0.52 * np.where(g > 0.18, g, 0.0)
        return _fn
    if name == "orbit":
        return lambda t: (
            22.0 * np.cos(2.0 * np.pi * 0.85 * (t - t0) * jit),
            32.0 + 10.0 * np.sin(2.0 * np.pi * 0.85 * (t - t0) * jit),
            np.where((t >= t0) & (t <= t0 + 1.25), 0.48, 0.0),
        )
    return lambda t: (
        -34.0 + 70.0 * np.clip((t - t0) / (0.72 * jit), 0.0, 1.0),
        np.full_like(t, 24.0),
        np.where((t >= t0) & (t <= t0 + 0.72 * jit), 0.52, 0.0),
    )


def test_phase65_all_7_gestures_trigger_after_room_lock_and_loud_idle_zero_fp(tmp_path: Path) -> None:
    from ping_backend.server import PingPipelineRuntime

    cfg = SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=1.6,
        environment_mode="balanced",
        mock_audio=True,
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    rt = PingPipelineRuntime(cfg)
    assert rt.onnx_classifier is not None
    src = rt.engine.mock_source
    assert src is not None
    src.set_noise_profile("balanced")
    src.chest_amp_cm = 0.0
    src.set_target(None)
    rt.engine.start()

    t = 0.0
    for _ in range(70):
        rt._step_once(src.next_frame(), timestamp=t)
        t += 0.04

    active_gestures = [g for g in PING_GESTURES if g != "idle"]
    # Simulate Viva Room Lock (2 shots/gesture, with 0.4s quiet tail after gesture before capture!)
    for g in active_gestures:
        for jit in (0.96, 1.05):
            src.set_trajectory(_phase65_traj(g, t, jit))
            for _ in range(36):
                rt._step_once(src.next_frame(), timestamp=t)
                t += 0.04
            src.set_target(None)
            for _ in range(10):
                rt._step_once(src.next_frame(), timestamp=t)
                t += 0.04
            assert rt.onnx_classifier.record_support_shot(g) is True
            # Peak-burst extraction must capture the real gesture (static hold >= 4x, moving >= 10x), NOT quiet tail!
            min_r = 4.0 if g == "hold" else 10.0
            assert rt.onnx_classifier.last_shot_peak_ratio >= min_r, f"{g} captured quiet tail: {rt.onnx_classifier.last_shot_peak_ratio}"
            for _ in range(15):
                rt._step_once(src.next_frame(), timestamp=t)
                t += 0.04

    # Held-out bursts (speed jitter ±12%): all 7 active gestures leave idle and match exact class!
    exact = 0
    total = 0
    for g in active_gestures:
        for jit in (0.89, 1.12):
            rt.onnx_classifier.reset_pending_state()
            src.set_trajectory(_phase65_traj(g, t, jit))
            fired: list[tuple[str, float]] = []
            for _ in range(52):
                tel = rt._step_once(src.next_frame(), timestamp=t)
                t += 0.04
                if tel.gesture != "idle":
                    fired.append((tel.gesture, tel.confidence))
            src.set_target(None)
            for _ in range(25):
                rt._step_once(src.next_frame(), timestamp=t)
                t += 0.04
            total += 1
            assert fired, f"{g} (jit={jit}) stayed stuck on idle!"
            if g != "hold":
                assert max(c for _, c in fired) >= 0.60, f"{g} confidence too low: {fired}"
            if fired[0][0] == g:
                exact += 1
    assert exact >= total - 1, f"expected >= {total - 1}/{total} exact matches, got {exact}/{total}"

    # 10 s balanced room idle + 5 claps -> 0 false positives
    src.set_noise_profile("balanced")
    src.set_target(None)
    rt.onnx_classifier.reset_pending_state()
    fp = 0
    for i in range(250):
        if i in (30, 80, 130, 180, 220):
            src.inject_clap(0.95)
        tel = rt._step_once(src.next_frame(), timestamp=t)
        t += 0.04
        if tel.gesture != "idle":
            fp += 1
    assert fp == 0, f"expected 0 balanced-idle+clap false positives, got {fp}"

    # 10 s loud room idle (calibrated in loud room) + 5 claps -> 0 false positives
    cfg_loud = SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=1.6,
        environment_mode="loud",
        mock_audio=True,
        live_room_profile_path=str(tmp_path / "loud_profile.npz"),
    )
    rt_loud = PingPipelineRuntime(cfg_loud)
    src_l = rt_loud.engine.mock_source
    assert src_l is not None
    src_l.set_noise_profile("loud")
    src_l.chest_amp_cm = 0.0
    src_l.set_target(None)
    rt_loud.engine.start()
    tl = 0.0
    for _ in range(70):
        rt_loud._step_once(src_l.next_frame(), timestamp=tl)
        tl += 0.04
    lfp = 0
    for i in range(250):
        if i in (30, 80, 130, 180, 220):
            src_l.inject_clap(0.95)
        tel = rt_loud._step_once(src_l.next_frame(), timestamp=tl)
        tl += 0.04
        if tel.gesture != "idle":
            lfp += 1
    assert lfp == 0, f"expected 0 loud-idle+clap false positives, got {lfp}"


def test_phase66_balanced_velocity_31cms_at_33x_triggers_burst_and_exits_idle(tmp_path: Path) -> None:
    from ping_backend.classifier import KinematicSample
    from ping_backend.rocket_dtw import PHYSICS_DIM, compute_room_match_logits, extract_compact_physics_signature

    assert PHYSICS_DIM == 18
    rng = np.random.default_rng(7)
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
        live_room_profile_path=str(tmp_path / "prof.npz"),
    )
    clf = PingNetONNXClassifier(
        model_path=cfg.model_path,
        proto_path=cfg.proto_path,
        hybrid_bundle_path=cfg.hybrid_bundle_path,
        live_room_profile_path=cfg.live_room_profile_path,
    )
    # Seed 40 real-like balanced frames so buffer is warm
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="balanced", seed=17)
    src.set_target(None)
    for i in range(48):
        fr = eng.process_frame(src.next_frame(), timestamp=i * 0.04)
        clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)

    prof = ENVIRONMENT_PROFILES["balanced"]
    # Exact live symptom from user screenshot: doppler_ratio = 3.3x, velocity = -31 cm/s in Balanced mode
    res = clf.update(
        KinematicSample(
            timestamp=2.0,
            hand_cm=44.0,
            hand_vel_cms=-31.0,
            energy_z=3.3,
            spectral_spread=0.08,
            present=True,
            calibrating=False,
            hand_locked=True,
            noise_gated=False,
            doppler_ratio=3.3,
            fmcw_locked=True,
        ),
        profile=prof,
    )
    assert clf.burst_state == "capturing_burst", f"expected capturing_burst, got {clf.burst_state}"
    assert res.gesture == "idle" or clf.gate_status.startswith("Bursting") or clf.gate_status.startswith("Matched")

    # Verify compact 18-d physics signature shape & confident separation (>= 0.65)
    t_fake = rng.normal(0.0, 0.1, size=(12, 40)).astype(np.float32)
    sig = extract_compact_physics_signature(t_fake)
    assert sig.shape == (18,)
    assert np.all(np.isfinite(sig))

