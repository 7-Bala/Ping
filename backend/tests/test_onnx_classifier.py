"""Phase 4 verification: feature parity, real PingNet ONNX inference, adaptation, and WS switching."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.classifier import KinematicSample
from ping_backend.config import DEFAULT_MODEL_PATH, DEFAULT_PROTO_PATH, ENVIRONMENT_PROFILES, SonarConfig
from ping_backend.features import build_5ch_tensor
from ping_backend.onnx_classifier import PingNetONNXClassifier
from ping_backend.schemas import PING_GESTURES, PingTelemetry
from ping_backend.server import create_app
from ping_backend.sonar_engine import MockSonarSource, SonarEngine
from ping_backend.tracker import HandAndPresenceTracker

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_feature_builder_zero_skew_parity_with_ml() -> None:
    ml_dir = str(_REPO_ROOT / "ml")
    if ml_dir not in sys.path:
        sys.path.insert(0, ml_dir)
    from ping_ml.features import build_tensor_from_arrays  # type: ignore[import-not-found]

    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="balanced", seed=7)
    frames = []
    for i in range(52):
        fr = eng.process_frame(src.next_frame(), timestamp=i * cfg.chirp_dur)
        if fr.locked:
            frames.append(fr)
    assert len(frames) >= 40
    use = frames[-40:]
    dop_l = np.stack([f.doppler_spec_l for f in use], axis=0)
    dop_r = np.stack([f.doppler_spec_r for f in use], axis=0)
    z_fast = np.stack([f.z_fast for f in use], axis=0)

    t_backend = build_5ch_tensor(
        dop_l, dop_r, z_fast, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu
    )
    t_ml = build_tensor_from_arrays(
        dop_l, dop_r, z_fast, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu
    )
    assert t_backend.shape == (5, 40, 32)
    assert t_backend.dtype == np.float32
    max_diff = float(np.max(np.abs(t_backend - t_ml)))
    assert max_diff < 1e-5, f"Expected parity < 1e-5, got {max_diff}"


def test_real_onnx_inference_latency_and_loud_idle_stability() -> None:
    model_path = Path(DEFAULT_MODEL_PATH)
    proto_path = Path(DEFAULT_PROTO_PATH)
    assert model_path.is_file(), f"Missing ONNX model: {model_path}"
    assert proto_path.is_file(), f"Missing prototypes bundle: {proto_path}"

    clf = PingNetONNXClassifier(model_path, proto_path)
    assert clf.available

    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        environment_mode="loud",
        mock_audio=True,
    )
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="loud", seed=99)
    tracker = HandAndPresenceTracker(cfg)

    # Calibrate on loud idle first (1.0 s = 25 frames)
    eng.start_calibration(1.0)
    ts = 0.0
    for _ in range(45):
        fr = eng.process_frame(src.next_frame(), timestamp=ts)
        if fr.locked:
            clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)
        ts += cfg.chirp_dur
    assert eng.calibrated

    # 10 full seconds (250 frames) of loud noise + 5 sharp claps, NO hand present
    false_positives = 0
    infer_times_ms: list[float] = []
    clap_frames = {30, 80, 130, 180, 220}

    for i in range(250):
        if i in clap_frames:
            src.inject_clap(amplitude=1.05)
        fr = eng.process_frame(src.next_frame(), timestamp=ts)
        ts += cfg.chirp_dur
        if not fr.locked:
            continue

        clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)
        el_tot = fr.e_l_pos + fr.e_l_neg
        er_tot = fr.e_r_pos + fr.e_r_neg
        dop_vel = ((el_tot * fr.vel_l_cms + er_tot * fr.vel_r_cms) / (el_tot + er_tot)) if (el_tot + er_tot) > 1e-9 else 0.0
        track = tracker.update(
            fr.fast_energy_z,
            np.abs(fr.z_slow),
            cfg.chirp_dur,
            fast_mag=fr.fast_mag,
            profile=fr.profile,
            noise_gated=fr.noise_gated,
            doppler_ratio=fr.doppler_ratio,
            doppler_vel_cms=dop_vel,
        )

        res = clf.update(
            KinematicSample(
                timestamp=ts,
                hand_cm=track.hand_cm,
                hand_vel_cms=track.hand_vel_cms,
                energy_z=track.peak_z,
                spectral_spread=track.spectral_spread,
                present=True,
                calibrating=fr.calibrating,
                hand_locked=track.hand_locked,
                noise_gated=fr.noise_gated,
                e_l_pos=fr.e_l_pos,
                e_l_neg=fr.e_l_neg,
                e_r_pos=fr.e_r_pos,
                e_r_neg=fr.e_r_neg,
                vel_l_cms=fr.vel_l_cms,
                vel_r_cms=fr.vel_r_cms,
                lr_balance=fr.lr_balance,
                doppler_ratio_l=fr.doppler_ratio_l,
                doppler_ratio_r=fr.doppler_ratio_r,
                doppler_ratio=fr.doppler_ratio,
                fmcw_locked=track.fmcw_locked,
            ),
            profile=ENVIRONMENT_PROFILES["loud"],
        )
        prob_sum = sum(res.class_probabilities[g] for g in PING_GESTURES)
        assert abs(prob_sum - 1.0) < 1e-3
        assert all(np.isfinite(res.class_probabilities[g]) for g in PING_GESTURES)
        if clf.last_inference_ms > 0.0:
            infer_times_ms.append(clf.last_inference_ms)
        if res.gesture != "idle":
            false_positives += 1

    assert false_positives == 0, f"Expected 0 false positives in 10s loud idle + 5 claps, got {false_positives}"
    assert infer_times_ms, "Expected ONNX inference to run"
    p95_infer = float(np.percentile(infer_times_ms, 95))
    assert p95_infer < 5.0, f"Expected ONNX CPU p95 < 5 ms, got {p95_infer:.2f} ms"


def test_stage1_idle_and_stage2_shot_adaptation_and_reset() -> None:
    clf = PingNetONNXClassifier(DEFAULT_MODEL_PATH, DEFAULT_PROTO_PATH)
    assert clf.available
    base_protos = clf.prototypes.copy()

    cfg = SonarConfig(warmup_frames=2, lock_frames=3, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=21)

    # Trigger calibration and push through progress >= 0.70 -> False (Stage 1)
    eng.start_calibration(1.0)
    ts = 0.0
    for _ in range(45):
        fr = eng.process_frame(src.next_frame(), timestamp=ts)
        if fr.locked:
            clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)
        ts += cfg.chirp_dur

    idle_idx = PING_GESTURES.index("idle")
    wave_idx = PING_GESTURES.index("wave")
    after_s1 = clf.prototypes.copy()
    assert not np.allclose(after_s1[idle_idx], base_protos[idle_idx]), "Expected Stage-1 idle prototype shift"

    # Inject synthetic wave motion frames, run inference, then record a Stage-2 wave shot
    src.set_trajectory(
        lambda t_abs: (
            np.zeros_like(t_abs),
            34.0 + 8.0 * np.sin(2.0 * np.pi * 2.0 * t_abs),
            np.full_like(t_abs, 0.42),
        )
    )
    for _ in range(42):
        fr = eng.process_frame(src.next_frame(), timestamp=ts)
        ts += cfg.chirp_dur
        if fr.locked:
            clf.push_frame(fr, eng.room_mu, eng.room_sigma, eng.doppler_l_mu, eng.doppler_r_mu)
            clf.update(
                KinematicSample(
                    timestamp=ts,
                    hand_cm=34.0,
                    hand_vel_cms=20.0,
                    energy_z=8.0,
                    spectral_spread=0.1,
                    present=True,
                    hand_locked=True,
                    doppler_ratio=fr.doppler_ratio,
                )
            )

    emb = clf.last_embedding
    assert emb is not None
    sim_before = float(np.dot(emb, clf.prototypes[wave_idx]))

    t0 = time.perf_counter()
    ok = clf.record_support_shot("wave", now=ts)
    shot_ms = (time.perf_counter() - t0) * 1000.0
    assert ok is True
    assert shot_ms < 10.0, f"Expected Stage-2 shot update < 10 ms, got {shot_ms:.2f} ms"
    assert clf.adapted_shot_count == 1
    sim_after = float(np.dot(emb, clf.prototypes[wave_idx]))
    assert sim_after > sim_before, f"Expected cosine sim shift up: {sim_before:.4f} -> {sim_after:.4f}"

    t1 = time.perf_counter()
    clf.reset_adaptation()
    reset_ms = (time.perf_counter() - t1) * 1000.0
    assert reset_ms < 10.0
    assert clf.adapted_shot_count == 0
    assert np.allclose(clf.prototypes, base_protos, atol=1e-6)


def test_missing_model_falls_back_gracefully_to_dsp() -> None:
    cfg = SonarConfig(
        warmup_frames=2,
        lock_frames=3,
        startup_calibration_sec=0.0,
        mock_audio=True,
        classifier_mode="onnx",
        model_path="/nonexistent/pingnet_missing.onnx",
        proto_path="/nonexistent/prototypes_missing.npz",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["onnxAvailable"] is False
        assert h["classifierMode"] == "dsp"


def test_websocket_onnx_health_live_switch_and_adaptation(tmp_path: Path) -> None:
    cfg = SonarConfig(
        warmup_frames=2,
        lock_frames=3,
        startup_calibration_sec=0.0,
        mock_audio=True,
        classifier_mode="onnx",
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        h0 = client.get("/health").json()
        assert h0["onnxAvailable"] is True
        assert h0["classifierMode"] == "onnx"
        assert h0["adaptedShotCount"] == 0

        with client.websocket_connect("/ws/ping") as ws:
            msg = PingTelemetry.model_validate(json.loads(ws.receive_text()))
            assert msg.onnxAvailable is True
            assert msg.classifierMode == "onnx"

            # Switch ONNX -> DSP live
            ws.send_text(json.dumps({"type": "set_classifier", "mode": "dsp"}))
            saw_dsp = False
            for _ in range(15):
                m = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if m.classifierMode == "dsp":
                    saw_dsp = True
                    break
            assert saw_dsp
            assert client.get("/health").json()["classifierMode"] == "dsp"

            # Switch DSP -> ONNX live
            ws.send_text(json.dumps({"type": "set_classifier", "mode": "onnx"}))
            saw_onnx = False
            for _ in range(15):
                m = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if m.classifierMode == "onnx":
                    saw_onnx = True
                    break
            assert saw_onnx
            assert client.get("/health").json()["classifierMode"] == "onnx"

            # Trigger calibrate_room (1.0 s) and verify Stage-1 completes cleanly
            ws.send_text(json.dumps({"type": "calibrate_room", "durationSec": 1.0}))
            saw_cal = False
            saw_done = False
            for _ in range(60):
                m = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if m.calibrating:
                    saw_cal = True
                elif saw_cal and m.calibrationProgress == 1.0:
                    saw_done = True
                    break
            assert saw_cal and saw_done

            # Trigger Stage-2 live shot + reset_adaptation round-trip
            ws.send_text(json.dumps({"type": "adapt_gesture_shot", "gesture": "wave"}))
            saw_shot = False
            for _ in range(20):
                m = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if m.adaptedShotCount >= 1:
                    saw_shot = True
                    break
            assert saw_shot

            ws.send_text(json.dumps({"type": "reset_adaptation"}))
            saw_reset = False
            for _ in range(20):
                m = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if m.adaptedShotCount == 0:
                    saw_reset = True
                    break
            assert saw_reset
            assert client.get("/health").json()["adaptedShotCount"] == 0
