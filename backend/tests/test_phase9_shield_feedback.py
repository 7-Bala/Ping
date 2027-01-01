"""Phase 9 backend tests: >16 kHz high-pass, fan notch/SVD shield, txHealth, feedback, clutter & conformal."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.config import DEFAULT_MODEL_PATH, DEFAULT_PROTO_PATH, SonarConfig
from ping_backend.onnx_classifier import PingNetONNXClassifier
from ping_backend.server import create_app
from ping_backend.sonar_engine import MockSonarSource, SonarEngine


def test_16khz_highpass_attenuates_rumble_and_preserves_carriers() -> None:
    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)
    n = cfg.fs  # 1 second steady-state
    t = np.arange(n, dtype=np.float64) / cfg.fs

    def _gain_db(freq_hz: float) -> float:
        x = np.sin(2.0 * np.pi * freq_hz * t)
        y = eng.apply_ultrasonic_highpass(x, stateful=False)
        # Skip initial 200-sample transient
        rms_in = float(np.sqrt(np.mean(x[400:] ** 2)))
        rms_out = float(np.sqrt(np.mean(y[400:] ** 2)))
        return 20.0 * float(np.log10((rms_out + 1e-12) / (rms_in + 1e-12)))

    g_200 = _gain_db(200.0)
    g_1k = _gain_db(1000.0)
    assert g_200 < -40.0, f"Expected >40 dB attenuation at 200 Hz, got {g_200:.1f} dB"
    assert g_1k < -40.0, f"Expected >40 dB attenuation at 1 kHz, got {g_1k:.1f} dB"

    for f_ok in (16_800.0, 17_400.0, 18_200.0, 18_800.0, 19_350.0, 20_350.0):
        loss = _gain_db(f_ok)
        assert loss > -1.0, f"Expected <1 dB loss at {f_ok:.0f} Hz, got {loss:.2f} dB"


def test_fan_detector_and_rank2_svd_clutter_projection() -> None:
    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)

    # 5 seconds of 100 Hz Doppler envelope containing an 8.0 Hz ceiling-fan blade-pass tone
    env_fs = 100.0
    t_env = np.arange(500, dtype=np.float64) / env_fs
    rng = np.random.default_rng(7)
    fan_env = 0.05 + 0.025 * np.sin(2.0 * np.pi * 8.0 * t_env) + rng.normal(0.0, 0.002, size=500)

    # Idle clutter vectors concentrated in a rank-2 subspace (bins 4..8 and 40..44)
    u1 = np.zeros(64, dtype=np.float64)
    u1[4:9] = 1.0 / np.sqrt(5.0)
    u2 = np.zeros(64, dtype=np.float64)
    u2[40:45] = 1.0 / np.sqrt(5.0)
    base_mean = np.full(64, 0.02, dtype=np.float64)
    a = rng.normal(0.0, 0.012, size=(120, 1))
    b = rng.normal(0.0, 0.010, size=(120, 1))
    clutter_vecs = base_mean[None, :] + a * u1[None, :] + b * u2[None, :]

    fan_hz, clutter_u = eng.fit_clutter_model(fan_env, clutter_vecs, env_fs=env_fs)
    assert fan_hz is not None and abs(fan_hz - 8.0) <= 0.6, f"Expected ~8 Hz fan detection, got {fan_hz}"
    assert clutter_u is not None and clutter_u.shape == (2, 64)

    # Phase 9.2: 3.0 Hz human gesture frequency MUST NOT be detected/notched as a ceiling fan
    human_env = 0.05 + 0.03 * np.sin(2.0 * np.pi * 3.0 * t_env) + rng.normal(0.0, 0.002, size=500)
    low_fan_hz, _ = eng.fit_clutter_model(human_env, clutter_vecs, env_fs=env_fs)
    assert low_fan_hz is None, f"3.0 Hz hand motion must not trigger fan notch, got {low_fan_hz}"
    # Re-fit 8.0 Hz model for SVD tests below
    fan_hz, clutter_u = eng.fit_clutter_model(fan_env, clutter_vecs, env_fs=env_fs)
    assert fan_hz is not None and abs(fan_hz - 8.0) <= 0.6

    # Fan-only perturbation aligned with clutter subspace is strongly suppressed on calm air
    fan_sample = np.maximum(0.0, base_mean + 0.018 * u1 + 0.015 * u2).astype(np.float32)
    cl_l, cl_r, supp_fan_db = eng.apply_clutter_projection(
        fan_sample[:32], fan_sample[32:], dop_ratio_raw=1.0
    )
    assert supp_fan_db >= 6.0, f"Expected >=6 dB fan clutter suppression, got {supp_fan_db:.2f} dB"
    assert np.all(np.isfinite(cl_l)) and np.all(np.isfinite(cl_r))

    # During a strong hand burst (dop_ratio_raw=3.2), dynamic SVD tapers sharply down (< 1.2 dB loss)
    _, _, supp_burst_db = eng.apply_clutter_projection(
        fan_sample[:32], fan_sample[32:], dop_ratio_raw=3.2
    )
    assert supp_burst_db < 1.5, f"Dynamic SVD should fade down during active burst, got {supp_burst_db:.2f} dB"
    assert supp_burst_db < supp_fan_db - 4.0

    # Orthogonal hand push/wave burst in bins 20..25 is preserved!
    hand_vec = base_mean.copy()
    hand_vec[20:26] += 0.06
    hl, hr, supp_hand_db = eng.apply_clutter_projection(
        hand_vec[:32].astype(np.float32), hand_vec[32:].astype(np.float32)
    )
    in_hand_e = float(np.sum((hand_vec[20:26] - base_mean[20:26]) ** 2))
    out_hand_e = float(np.sum((hl[20:26] - base_mean[20:26]) ** 2))
    assert out_hand_e >= 0.90 * in_hand_e, f"Orthogonal hand burst attenuated too much: {out_hand_e} vs {in_hand_e}"
    assert supp_hand_db < 1.0


def test_tx_health_detects_clipping_and_imd_vs_clean_signal() -> None:
    cfg = SonarConfig(warmup_frames=4, lock_frames=4, startup_calibration_sec=0.0, mock_audio=True)
    eng = SonarEngine(cfg)
    clean_health = eng._compute_tx_health(peak_abs=0.52, imd_db=-42.0, l_snr=49.0, r_snr=48.0)
    assert clean_health["status"] == "optimal"

    clip_health = eng._compute_tx_health(peak_abs=0.96, imd_db=-35.0, l_snr=52.0, r_snr=51.0)
    assert clip_health["status"] == "clipping_or_limiter"

    imd_health = eng._compute_tx_health(peak_abs=0.68, imd_db=-14.0, l_snr=52.0, r_snr=51.0)
    assert imd_health["status"] == "clipping_or_limiter"

    quiet_health = eng._compute_tx_health(peak_abs=0.12, imd_db=-48.0, l_snr=29.0, r_snr=30.0)
    assert quiet_health["status"] == "too_quiet"
    assert "tilt screen" in str(quiet_health["recommendation"]).lower()


def test_feedback_clutter_volume_endpoints_and_conformal_bundle(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    rep_dir = tmp_path / "reports"
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
        recordings_dir=str(rec_dir),
        readiness_path=str(rep_dir / "studio_readiness.json"),
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    app = create_app(cfg)
    rt = app.state.runtime
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=21)
    ts = 0.0
    for _ in range(52):
        rt._step_once(src.next_frame(), timestamp=ts)
        ts += cfg.chirp_dur

    with TestClient(app) as client:
        # 1. Volume check & enriched room-noise-status
        vol = client.post("/api/studio/volume-check")
        assert vol.status_code == 200
        assert "txHealth" in vol.json()
        assert vol.json()["txHealth"]["status"] in ("optimal", "too_quiet", "clipping_or_limiter")

        ns = client.get("/api/studio/room-noise-status")
        assert ns.status_code == 200
        for key in ("fanDetectedHz", "clutterSuppressionDb", "nearFieldRatio", "farFieldClutterDb", "txHealth"):
            assert key in ns.json()

        # 2. Save live feedback burst (exact live window -> source=live_feedback)
        fb = client.post(
            "/api/feedback/save-live-burst",
            json={
                "burstId": None,
                "isCorrect": False,
                "trueLabel": "push",
                "room": "room_qa",
                "user": "tester",
                "missed": True,
            },
        )
        assert fb.status_code == 200, fb.text
        fb_data = fb.json()
        assert fb_data["saved"] is True
        assert fb_data["trueLabel"] == "push"
        assert fb_data["liveFeedbackCount"] == 1
        saved_npz = rec_dir / fb_data["path"]
        assert saved_npz.is_file()
        loaded = np.load(saved_npz, allow_pickle=False)
        assert str(np.asarray(loaded["source"]).reshape(-1)[0]) == "live_feedback"
        assert loaded["doppler_l"].shape == (40, 32)

        with (rec_dir / "manifest.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows[-1]["source"] == "live_feedback"
        assert rows[-1]["was_correct"] == "0"

        # 3. Capture clutter bank into isolated temp room
        cl = client.post("/api/studio/capture-clutter", json={"room": "room_qa", "durationSec": 2.0})
        assert cl.status_code == 200, cl.text
        cl_data = cl.json()
        assert cl_data["saved"] is True
        assert cl_data["clutterClips"] == 1
        assert (rec_dir / cl_data["path"]).is_file()

        st = client.get("/api/studio/dataset-stats?room=room_qa&user=tester&engine=phase6_100hz")
        assert st.status_code == 200
        assert st.json()["clutterClips"] == 1
        assert st.json()["clutterCount"] == 1
        assert "kinematicsCount" in st.json()
        assert st.json()["liveFeedbackCount"] == 1

        # 3b. In-Studio Adapt Room calibration trigger
        cal = client.post("/api/studio/calibrate?durationSec=1.0")
        assert cal.status_code == 200
        assert cal.json()["ok"] is True
        assert cal.json()["calibrating"] is True

    # 4. Conformal thresholds load cleanly in PingNetONNXClassifier
    fake_hb = tmp_path / "hb.npz"
    ct = np.array([0.0, 0.55, 0.58, 0.52, 0.60, 0.57, 0.61, 0.56], dtype=np.float32)
    np.savez_compressed(fake_hb, conformal_thresholds=ct, temperature=np.asarray([1.1], dtype=np.float32))
    clf = PingNetONNXClassifier(
        DEFAULT_MODEL_PATH,
        DEFAULT_PROTO_PATH,
        hybrid_bundle_path=fake_hb,
        live_room_profile_path=tmp_path / "unused_live.npz",
    )
    assert clf.conformal_thresholds is not None
    assert np.allclose(clf.conformal_thresholds, ct, atol=1e-5)


def test_baseline_relative_far_field_gate_allows_static_nf_room() -> None:
    """Room with static NF=0.9x & idle FF=-32 dB must NOT be blocked by `Gated: far-field`."""
    from ping_backend.classifier import KinematicSample
    from ping_backend.config import ENVIRONMENT_PROFILES

    clf = PingNetONNXClassifier(
        DEFAULT_MODEL_PATH,
        DEFAULT_PROTO_PATH,
        live_room_profile_path=Path("/tmp/ping_nonexistent_profile.npz"),
    )
    # Fill 40 calm frames so update runs full gating logic
    rng = np.random.default_rng(1)
    dl = rng.uniform(0.0, 0.02, size=(32,)).astype(np.float32)
    dr = rng.uniform(0.0, 0.02, size=(32,)).astype(np.float32)
    zf = np.zeros(32, dtype=np.complex64)
    clf._room_mu = np.zeros(32, dtype=np.float32)
    clf._room_sigma = np.ones(32, dtype=np.float32)
    for _ in range(40):
        clf._dop_l_buf.append(dl)
        clf._dop_r_buf.append(dr)
        clf._z_fast_buf.append(zf)
        clf._guard_buf.append(1.0)

    # Normal burst in static NF=0.9 / FF=-32 dB hostel room -> NOT far-field gated
    sample_ok = KinematicSample(
        timestamp=2.0,
        hand_cm=None,
        hand_vel_cms=18.0,
        energy_z=3.0,
        spectral_spread=0.2,
        present=True,
        hand_locked=True,
        doppler_ratio=2.4,
        near_field_ratio=0.9,
        far_field_clutter_db=-32.0,
        idle_near_field_ratio=0.9,
        idle_far_field_db=-32.0,
    )
    clf.update(sample_ok, profile=ENVIRONMENT_PROFILES["balanced"])
    assert clf.gate_status != "Gated: far-field"

    # Genuine far-field spike (+10 dB over baseline, NF collapsed < 0.5 * idle_nf) -> gated!
    sample_ff = KinematicSample(
        timestamp=2.1,
        hand_cm=None,
        hand_vel_cms=18.0,
        energy_z=3.0,
        spectral_spread=0.2,
        present=True,
        hand_locked=True,
        doppler_ratio=2.4,
        near_field_ratio=0.2,
        far_field_clutter_db=-22.0,
        idle_near_field_ratio=0.9,
        idle_far_field_db=-32.0,
    )
    clf.update(sample_ff, profile=ENVIRONMENT_PROFILES["balanced"])
    assert clf.gate_status == "Gated: far-field"

    # A real hand can arrive with a far-field spike. Remember its evidence
    # until classification, even when the last frame is quiet.
    from dataclasses import replace

    for evidence in ({"doppler_ratio": 4.0}, {"fmcw_locked": True}, {"energy_z": 4.0}):
        clf.reset_pending_state()
        clf.update(replace(sample_ff, timestamp=3.0, **evidence), profile=ENVIRONMENT_PROFILES["balanced"])
        assert clf.gate_status != "Gated: far-field"
        clf.update(replace(sample_ff, timestamp=3.1), profile=ENVIRONMENT_PROFILES["balanced"])
        assert clf.gate_status != "Gated: far-field"
    clf.reset_pending_state()
    clf.update(replace(sample_ok, timestamp=4.0, near_field_ratio=0.5, idle_near_field_ratio=12.1))
    assert clf.gate_status != "Gated: far-field"
