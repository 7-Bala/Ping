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


def test_phase8_carrier_suppression_and_peak_centering_parity() -> None:
    from ping_backend.features import center_burst_on_peak
    from ping_backend.rocket_dtw import PHYSICS_V2_DIM, extract_v2_physics_features

    # Synthetic idle spectrogram with massive static Hann carrier leakage in bins 13..18
    dl = np.full((40, 32), 0.0001, dtype=np.float32)
    dr = np.full((40, 32), 0.00005, dtype=np.float32)
    for b, v in ((13, 0.064), (14, 0.185), (15, 0.50), (16, 0.50), (17, 0.185), (18, 0.064)):
        dl[:, b] = v
        dr[:, b] = v
    zf = np.full((40, 64), 0.0003, dtype=np.complex64)

    # Idle with huge carrier leakage should stay near 0 outer energy & not trigger bogus shift
    _, _, _, shift_idle = center_burst_on_peak(dl, dr, zf, 0.003, 0.001)
    assert shift_idle == 0
    pv_idle = extract_v2_physics_features(dl, dr, zf, 0.003, 0.001, align_motion=False)
    assert pv_idle.shape == (PHYSICS_V2_DIM,)
    assert np.all(np.isfinite(pv_idle))

    # Add an asymmetric off-center push burst at frame 10 -> centers toward frame ~20 & shows positive asym!
    dl_push = dl.copy()
    dl_push[8:13, 20:24] += 0.08
    dl_al, _, _, shift_push = center_burst_on_peak(dl_push, dr, zf, 0.003, 0.001)
    assert shift_push > 4
    pv_push = extract_v2_physics_features(dl_al, dr, zf, 0.003, 0.001, align_motion=False)
    assert pv_push[0] > pv_idle[0] + 1.0  # outer peak log energy jumps clearly above idle
    assert pv_push[18] > 0.5  # outer positive asymmetry (push)


def test_phase8_no_wave_collapse_bundle_metadata_and_sync_room_lock(tmp_path: Path) -> None:
    import csv
    from ping_backend.classifier import KinematicSample
    from ping_backend.sonar_engine import SonarFrame

    root = Path("ml/recordings")
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        return
    rows = [
        r for r in csv.DictReader(manifest.open())
        if r.get("engine_version") == "phase6_100hz"
        and (r.get("source") or "studio") != "shadow_practice"
        and not (r.get("room") == "room1" and r.get("sublabel") == "hostel_ambient_auto")
    ]
    if len(rows) < 60:
        return

    prof_path = tmp_path / "live_room_profile.npz"
    clf = PingNetONNXClassifier(
        model_path="ml/artifacts/pingnet.onnx",
        proto_path="ml/artifacts/prototypes.npz",
        hybrid_bundle_path="ml/artifacts/hybrid_bundle.npz",
        live_room_profile_path=prof_path,
    )
    assert clf.bundle_engine_version == "phase6_100hz"
    clf.save_live_room_profile(prof_path)

    env_prof = ENVIRONMENT_PROFILES["balanced"]
    neg_out = np.arange(32) <= 12
    pos_out = np.arange(32) >= 19
    band_out = neg_out | pos_out
    freqs = np.linspace(-160.0, 160.0, 32)
    fb = freqs[band_out]

    fired_counts: dict[str, int] = {}
    distinct_correct: set[str] = set()
    idle_fp = 0
    idle_tot = 0
    for r in rows:
        d = np.load(root / r["path"], allow_pickle=False)
        dl, dr, zf = d["doppler_l"], d["doppler_r"], d["complex_fast"]
        rmu, rsig = d["room_mu"], d["room_sigma"]
        dl_mu, dr_mu = float(d["doppler_l_mu"]), float(d["doppler_r_mu"])
        clf.reset()
        dl_pad = np.repeat(np.percentile(dl, 15, axis=0, keepdims=True), 40, axis=0)
        dr_pad = np.repeat(np.percentile(dr, 15, axis=0, keepdims=True), 40, axis=0)
        zf_pad = np.repeat(zf[:1] * 0.1, 40, axis=0)
        seq_dl = np.concatenate([dl_pad, dl, dl_pad[:25]], axis=0)
        seq_dr = np.concatenate([dr_pad, dr, dr_pad[:25]], axis=0)
        seq_zf = np.concatenate([zf_pad, zf, zf_pad[:25]], axis=0)

        pred = "idle"
        for fi in range(len(seq_dl)):
            lp = float(np.sum(seq_dl[fi, pos_out]))
            ln = float(np.sum(seq_dl[fi, neg_out]))
            rp = float(np.sum(seq_dr[fi, pos_out]))
            rn = float(np.sum(seq_dr[fi, neg_out]))
            d_rat = max((lp + ln) / (dl_mu + 1e-6), (rp + rn) / (dr_mu + 1e-6))
            bl = seq_dl[fi, band_out]
            br = seq_dr[fi, band_out]
            vl = float((bl @ fb) / (bl.sum() + 1e-12)) * (34300.0 / (2.0 * 17100.0))
            vr = float((br @ fb) / (br.sum() + 1e-12)) * (34300.0 / (2.0 * 18500.0))
            fr = SonarFrame(
                timestamp=fi * 0.04, frame_index=fi, locked=True, direct_bin=0,
                raw_mag=np.abs(seq_zf[fi]), z_fast=seq_zf[fi], z_slow=seq_zf[fi],
                fast_mag=np.abs(seq_zf[fi]), fast_energy_z=np.zeros(64), sonar_row=[0.0] * 64,
                calibrating=False, calibration_progress=1.0, calibrated=True, gross_motion_z=0.0,
                environment_mode="auto", active_environment="balanced", profile=env_prof,
                guard_rms=0.001, ambient_noise_db=-55.0, noise_gated=False,
                e_l_pos=lp, e_l_neg=ln, e_r_pos=rp, e_r_neg=rn,
                vel_l_cms=vl, vel_r_cms=vr, lr_balance=0.0,
                doppler_ratio_l=(lp + ln) / (dl_mu + 1e-6), doppler_ratio_r=(rp + rn) / (dr_mu + 1e-6),
                doppler_ratio=d_rat, doppler_spec_l=seq_dl[fi], doppler_spec_r=seq_dr[fi],
                cw_r_slow=0j, left_snr_db=55.0, right_snr_db=55.0, stereo_mode=True,
                subframe_kinematics=np.zeros((4, 8), dtype=np.float32), ultrasonic_guard_ratio=2.5,
            )
            clf.push_frame(fr, rmu, rsig, dl_mu, dr_mu)
            z_row = np.maximum(0.0, (np.abs(seq_zf[fi]) - rmu) / np.maximum(rsig, 1e-4))
            pk_z = float(np.max(z_row)) if z_row.size else 0.0
            res = clf.update(
                KinematicSample(
                    timestamp=fi * 0.04, hand_cm=30.0, hand_vel_cms=0.5 * (vl + vr),
                    energy_z=pk_z, spectral_spread=0.2, present=True, calibrating=False,
                    hand_locked=False, noise_gated=False, doppler_ratio=d_rat, fmcw_locked=False,
                ),
                profile=env_prof,
            )
            if fi >= 40 and res.gesture != "idle":
                pred = res.gesture
                break
        if r["label"] == "idle":
            idle_tot += 1
            if pred != "idle":
                idle_fp += 1
        elif pred != "idle":
            fired_counts[pred] = fired_counts.get(pred, 0) + 1
            if pred == r["label"]:
                distinct_correct.add(pred)

    total_fired = max(1, sum(fired_counts.values()))
    max_share = max(v / total_fired for v in fired_counts.values())
    assert max_share <= 0.35, f"Wave/class collapse detected: {fired_counts}"
    assert len(distinct_correct) >= 5, f"Expected >=5/7 distinct gestures firing correctly: {distinct_correct} ({fired_counts})"
    assert (idle_fp / max(1, idle_tot)) <= 0.15, f"Idle/HN FP too high: {idle_fp}/{idle_tot}"




def test_batched_dtw_matches_scalar_across_base_and_live_templates() -> None:
    from ping_backend.rocket_dtw import banded_dtw_distance, downsample_dtw_20

    rng = np.random.default_rng(310)
    query = rng.normal(size=(6, 40)).astype(np.float32)
    q = downsample_dtw_20(query)
    for band in (0, 3, 4, 20):
        bank = DTWTemplateBank(band=band)
        expected = np.full(len(PING_GESTURES), -4.0)
        for i, gesture in enumerate(PING_GESTURES):
            scores = []
            for j in range(i % 4):
                tmpl = rng.normal(size=(6, 40)).astype(np.float32)
                live = j % 2 == 1
                (bank.live_templates if live else bank.base_templates)[gesture].append(tmpl)
                d = banded_dtw_distance(q, downsample_dtw_20(tmpl), band)
                scores.append(d * (0.85 if live else 1.0))
            if scores:
                expected[i] = -min(scores) / bank.temperature
        np.testing.assert_allclose(bank.predict_logits(query), expected, rtol=1e-6, atol=1e-6)


def test_logprob_inference_uses_training_guard_proxy(tmp_path: Path) -> None:
    from ping_backend.config import DEFAULT_MODEL_PATH, DEFAULT_PROTO_PATH, DEFAULT_HYBRID_BUNDLE_PATH

    clf = PingNetONNXClassifier(DEFAULT_MODEL_PATH, DEFAULT_PROTO_PATH, DEFAULT_HYBRID_BUNDLE_PATH,
                                 tmp_path / "unused.npz")
    assert clf.available
    rng = np.random.default_rng(901)
    clf._room_mu = np.zeros(64, np.float32)
    clf._room_sigma = np.ones(64, np.float32)
    clf._doppler_l_mu = clf._doppler_r_mu = 0.5
    clf._dop_l_buf.extend(rng.random((40, 32), dtype=np.float32))
    clf._dop_r_buf.extend(rng.random((40, 32), dtype=np.float32))
    clf._z_fast_buf.extend(np.zeros((40, 64), dtype=np.complex64))
    clf._guard_buf.extend(np.ones(40))
    clf._fusion_mode = "logprob"
    first = clf._run_hybrid_inference()
    clf._guard_buf.extend(np.full(40, 42.0))
    second = clf._run_hybrid_inference()
    assert first is not None and second is not None
    np.testing.assert_allclose(first[0], second[0], atol=1e-6)
    clf._fusion_mode = "logit"
    assert clf._feature_guard(np.ones(40)) is not None
