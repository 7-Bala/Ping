"""Phase 7.5 tests: hostel disturbance guard, env-tier tagging, settle timer, legacy manifest & per-user resume."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.config import SonarConfig
from ping_backend.server import create_app
from ping_backend.sonar_engine import MockSonarSource, SonarEngine
from ping_backend.studio import ENGINE_VERSION, StudioManager, classify_env_tier


def _make_manager(tmp_path: Path, mock_audio: bool = True) -> StudioManager:
    return StudioManager(
        recordings_dir=tmp_path / "recordings",
        readiness_path=tmp_path / "readiness.json",
        ml_python_path=tmp_path / "missing_python",
        mock_audio=mock_audio,
    )


def _push_synthetic_frames(
    mgr: StudioManager,
    count: int = 45,
    ambient_db: float = -58.0,
    noise_gated_idxs: set[int] | None = None,
    active_env: str = "quiet",
    t0_ms: float = 1_000_000.0,
) -> None:
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
    )
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=13)
    src.set_target(None)
    for _ in range(10):
        fr = eng.process_frame(src.next_frame())
        assert fr is not None
    src.set_target(28.0, gain=0.55)
    gated = noise_gated_idxs or set()
    for i in range(count):
        fr = eng.process_frame(src.next_frame(), timestamp=i * 0.04)
        # A stationary mock target alone is a dead active clip.
        if 16 <= i < 21:
            fr.doppler_spec_l[6:9] += 0.1
        fr.ambient_noise_db = ambient_db
        fr.active_environment = active_env  # type: ignore[assignment]
        fr.noise_gated = i in gated
        fr.ultrasonic_guard_ratio = 2.5
        mgr.push_frame(
            fr,
            eng.room_mu,
            eng.room_sigma,
            eng.doppler_l_mu,
            eng.doppler_r_mu,
            wall_time_ms=t0_ms + i * 40.0,
        )


def test_classify_env_tier_thresholds() -> None:
    assert classify_env_tier(-72.0) == "quiet"
    assert classify_env_tier(-53.2) == "quiet"
    assert classify_env_tier(-48.0) == "balanced"
    assert classify_env_tier(-38.4) == "loud"
    assert classify_env_tier(-28.0) == "loud"


def test_disturbance_guard_delta_db_across_all_tiers_and_zero_loss(tmp_path: Path) -> None:
    for tier, baseline, spike_delta in (
        ("quiet", -60.0, 6.5),
        ("balanced", -46.0, 8.5),
        ("loud", -34.0, 10.5),
    ):
        tier_dir = tmp_path / tier
        mgr = _make_manager(tier_dir)
        mgr.set_calibration_baseline(baseline, env_tier=tier)  # type: ignore[arg-type]

        # 1. Save one valid clip cleanly first
        _push_synthetic_frames(mgr, count=42, ambient_db=baseline, active_env=tier, t0_ms=1000.0)
        from ping_backend.studio import SaveClipRequest

        c1, d1 = mgr.save_clip(SaveClipRequest(room="r1", user="bala", label="wave"))
        assert c1 == 200 and d1["saved"] is True
        assert d1["envTier"] == tier
        assert d1["counts"]["wave"] == 1

        # 2. Inject a spike exceeding tier threshold (+6/+8/+10 dB)
        _push_synthetic_frames(
            mgr,
            count=42,
            ambient_db=baseline + spike_delta,
            active_env=tier,
            t0_ms=5000.0,
        )
        c2, d2 = mgr.save_clip(SaveClipRequest(room="r1", user="bala", label="wave"))
        assert c2 == 200
        assert d2["saved"] is False
        assert d2["reason"] == "disturbance"
        assert d2["envTier"] == tier
        assert d2["noiseDeltaDb"] >= spike_delta - 0.1

        # Prior saved clip is untouched (zero loss)
        st = mgr.get_dataset_stats(room="r1", user="bala", engine=ENGINE_VERSION)
        assert st["counts"]["wave"] == 1
        assert st["totalClips"] == 1


def test_disturbance_guard_noise_gated_ratio_and_auto_salvage(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    mgr.set_calibration_baseline(-48.0, env_tier="balanced")
    # 8 out of 40 frames noise-gated => 20% > 15%
    _push_synthetic_frames(
        mgr,
        count=40,
        ambient_db=-47.0,
        noise_gated_idxs=set(range(32, 40)),
        active_env="balanced",
        t0_ms=10_000.0,
    )
    from ping_backend.studio import SaveClipRequest

    code, rej = mgr.save_clip(SaveClipRequest(room="hostel", user="bala", label="push"))
    assert code == 200
    assert rej["saved"] is False
    assert rej["reason"] == "disturbance"
    assert rej["noiseGatedRatio"] == 0.2

    # Auto-salvage hostel noise into hard_negative bypasses guard cleanly
    s_code, s_data = mgr.save_clip(
        SaveClipRequest(
            room="hostel",
            user="bala",
            label="hard_negative",
            sublabel="hard_negative",
            isAutoHardNeg=True,
        )
    )
    assert s_code == 200
    assert s_data["saved"] is True
    assert s_data["disturbanceAuto"] == 1
    assert s_data["counts"]["hard_negative"] == 1

    with (mgr.recordings_dir / "manifest.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["label"] == "idle"
    assert rows[0]["sublabel"] == "hostel_ambient_auto"
    assert rows[0]["disturbance_auto"] == "1"
    assert rows[0]["env_tier"] == "balanced"


def test_room_noise_status_settle_timer_and_api_endpoints(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
        recordings_dir=str(rec_dir),
        readiness_path=str(tmp_path / "readiness.json"),
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    app = create_app(cfg)
    rt = app.state.runtime
    rt.studio.set_calibration_baseline(-50.0, env_tier="balanced")
    _push_synthetic_frames(rt.studio, count=42, ambient_db=-50.0, active_env="balanced", t0_ms=20_000.0)

    # Simulate disturbance at t=21_640 ms and verify 1.5s settle timer
    rt.studio.mark_disturbance(delta_db=14.0, wall_time_ms=21_640.0)
    assert rt.studio.get_room_noise_status(now_ms=22_000.0)["settled"] is False

    # Push calm frames before 1.5s elapses => still unsettled
    _push_synthetic_frames(rt.studio, count=10, ambient_db=-50.0, active_env="balanced", t0_ms=22_000.0)
    assert rt.studio.get_room_noise_status(now_ms=22_500.0)["settled"] is False
    # After >= 1500 ms calm air => settled!
    assert rt.studio.get_room_noise_status(now_ms=23_200.0)["settled"] is True

    with TestClient(app) as client:
        ns = client.get("/api/studio/room-noise-status")
        assert ns.status_code == 200
        ns_json = ns.json()
        assert ns_json["envTier"] == "balanced"
        assert "settled" in ns_json and "thresholdDb" in ns_json

        # Multi-user isolation & undo scoping
        r_bala = client.post(
            "/api/studio/save-clip",
            json={"room": "r_shared", "user": "bala", "label": "wave"},
        )
        r_friend = client.post(
            "/api/studio/save-clip",
            json={"room": "r_shared", "user": "friend", "label": "push"},
        )
        assert r_bala.status_code == 200 and r_bala.json()["saved"] is True
        assert r_friend.status_code == 200 and r_friend.json()["saved"] is True

        st_bala = client.get("/api/studio/dataset-stats", params={"room": "r_shared", "user": "bala"}).json()
        st_friend = client.get("/api/studio/dataset-stats", params={"room": "r_shared", "user": "friend"}).json()
        assert st_bala["counts"]["wave"] == 1 and st_bala["counts"]["push"] == 0
        assert st_friend["counts"]["push"] == 1 and st_friend["counts"]["wave"] == 0
        assert st_bala["userCounts"] == {"bala": 1, "friend": 1}
        assert st_bala["envTierCounts"]["balanced"] == 1

        # Undo strictly for friend does not remove bala's clip
        u = client.delete("/api/studio/last-clip", params={"room": "r_shared", "user": "friend"})
        assert u.status_code == 200
        st_bala_after = client.get("/api/studio/dataset-stats", params={"room": "r_shared", "user": "bala"}).json()
        st_friend_after = client.get("/api/studio/dataset-stats", params={"room": "r_shared", "user": "friend"}).json()
        assert st_bala_after["counts"]["wave"] == 1
        assert st_friend_after["counts"]["push"] == 0


def test_legacy_11_column_manifest_backward_compatible(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    mgr.recordings_dir.mkdir(parents=True, exist_ok=True)
    m_path = mgr.recordings_dir / "manifest.csv"
    with m_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "path", "label", "sublabel", "room", "user",
            "active_environment", "ambient_noise_db", "hand_cm",
            "rep", "left_snr_db", "right_snr_db",
        ])
        w.writerow([
            "old_room/wave/w0.npz", "wave", "wave", "old_room", "bala",
            "loud", "-33.2", "30.0", "0", "48.0", "46.0",
        ])
    rows = mgr._read_manifest_rows()
    assert len(rows) == 1
    assert rows[0]["env_tier"] == "loud"
    assert rows[0]["disturbance_auto"] == "0"

    # Appending a new Phase 7.5 row auto-migrates header cleanly
    mgr.set_calibration_baseline(-60.0, env_tier="quiet")
    _push_synthetic_frames(mgr, count=42, ambient_db=-60.0, active_env="quiet", t0_ms=30_000.0)
    from ping_backend.studio import SaveClipRequest

    code, data = mgr.save_clip(SaveClipRequest(room="new_room", user="bala", label="wave"))
    assert code == 200 and data["saved"] is True

    with m_path.open("r", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    assert len(all_rows) == 2
    assert all_rows[0]["env_tier"] == "loud" and all_rows[0]["disturbance_auto"] == "0"
    assert all_rows[1]["env_tier"] == "quiet" and all_rows[1]["disturbance_auto"] == "0"
    assert all_rows[1]["engine_version"] == ENGINE_VERSION


def test_dataset_stats_gold_only_excludes_shadow_and_low_snr(tmp_path: Path) -> None:
    from ping_backend.studio import MANIFEST_FIELDS

    mgr = _make_manager(tmp_path)
    mgr.recordings_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("rm/orbit/g0.npz", "rm/orbit/sh0.npz", "rm/wave/low0.npz"):
        fp = mgr.recordings_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fp, doppler_l=np.ones((40, 32)), doppler_r=np.ones((40, 32)), doppler_l_mu=1.0, doppler_r_mu=1.0)

    m_path = mgr.recordings_dir / "manifest.csv"
    with m_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(MANIFEST_FIELDS))
        w.writeheader()
        w.writerow({
            "path": "rm/orbit/g0.npz", "label": "orbit", "sublabel": "orbit", "room": "rm", "user": "bala",
            "active_environment": "quiet", "ambient_noise_db": -60.0, "hand_cm": -1.0, "rep": 0,
            "left_snr_db": 52.0, "right_snr_db": 50.0, "engine_version": ENGINE_VERSION,
            "vision_verified": "1", "vision_score": 0.88, "env_tier": "quiet", "disturbance_auto": "0",
            "source": "studio", "predicted_before": "", "was_correct": "",
        })
        w.writerow({
            "path": "rm/orbit/sh0.npz", "label": "orbit", "sublabel": "orbit", "room": "rm", "user": "bala",
            "active_environment": "quiet", "ambient_noise_db": -60.0, "hand_cm": -1.0, "rep": 1,
            "left_snr_db": 55.0, "right_snr_db": 55.0, "engine_version": ENGINE_VERSION,
            "vision_verified": "1", "vision_score": 0.82, "env_tier": "quiet", "disturbance_auto": "0",
            "source": "shadow_practice", "predicted_before": "idle", "was_correct": "0",
        })
        w.writerow({
            "path": "rm/wave/low0.npz", "label": "wave", "sublabel": "wave", "room": "rm", "user": "bala",
            "active_environment": "quiet", "ambient_noise_db": -60.0, "hand_cm": -1.0, "rep": 0,
            "left_snr_db": 29.0, "right_snr_db": 45.0, "engine_version": ENGINE_VERSION,
            "vision_verified": "1", "vision_score": 0.90, "env_tier": "quiet", "disturbance_auto": "0",
            "source": "studio", "predicted_before": "", "was_correct": "",
        })

    gold_stats = mgr.get_dataset_stats(room="rm", user="bala", engine=ENGINE_VERSION, gold_only=True)
    assert gold_stats["counts"]["orbit"] == 1
    assert gold_stats["counts"]["wave"] == 0
    assert gold_stats["totalClips"] == 1
    assert gold_stats["excludedShadowCount"] == 1
    assert gold_stats["excludedLowQualityCount"] == 1

    all_stats = mgr.get_dataset_stats(room="rm", user="bala", engine=ENGINE_VERSION, gold_only=False)
    assert all_stats["counts"]["orbit"] == 2
    assert all_stats["counts"]["wave"] == 1
    assert all_stats["totalClips"] == 3
    # Files remain untouched on disk
    assert (mgr.recordings_dir / "rm/orbit/sh0.npz").is_file()
    assert (mgr.recordings_dir / "rm/wave/low0.npz").is_file()


def test_save_live_directed_gold_gates_and_real_feedback_snr(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
        recordings_dir=str(rec_dir),
        readiness_path=str(tmp_path / "readiness.json"),
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    app = create_app(cfg)
    rt = app.state.runtime
    rt.studio.set_calibration_baseline(-60.0, env_tier="quiet")
    _push_synthetic_frames(rt.studio, count=45, ambient_db=-60.0, active_env="quiet", t0_ms=40_000.0)
    # Seed non-zero live SNR values on engine/ring
    rt.engine._last_left_snr_db = 54.2
    rt.engine._last_right_snr_db = 58.6

    vk = [[0.1, -0.05, 0.02, 0.21]] * 40
    # Do not run the background producer over these manually seeded frames.
    from contextlib import closing
    with closing(TestClient(app)) as client:
        # 1. Rejects < 90% in directed_live_90
        r_low = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.85, "minConfidence": 0.90, "visionKinematics": vk,
                "source": "directed_live_90", "predictedBefore": "orbit", "wasCorrect": 0,
            },
        )
        assert r_low.status_code == 200 and r_low.json()["saved"] is False
        assert r_low.json()["reason"] == "low_vision_confidence"

        # 2. Rejects low SNR (< 38 dB)
        rt.engine._last_left_snr_db = 31.0
        r_snr = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.96, "minConfidence": 0.90, "minSnrDb": 38.0,
                "visionKinematics": vk, "source": "directed_live_90",
            },
        )
        assert r_snr.status_code == 200 and r_snr.json()["saved"] is False
        assert r_snr.json()["reason"] == "low_snr"

        # 3. Clean >= 90% directed clip saves as Gold with real SNR + 3D kinematics
        rt.engine._last_left_snr_db = 54.2
        r_ok = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.96, "minConfidence": 0.90, "minSnrDb": 38.0,
                "visionKinematics": vk, "source": "directed_live_90",
                "predictedBefore": "orbit", "wasCorrect": 0,
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        d_ok = r_ok.json()
        assert d_ok["saved"] is True
        assert d_ok["source"] == "directed_live_90"
        assert d_ok["leftSnrDb"] >= 38.0 and d_ok["rightSnrDb"] >= 38.0
        assert d_ok["directedGoldCount"] == 1
        assert d_ok["counts"]["wave"] == 1

        saved_npz = np.load(rec_dir / d_ok["path"], allow_pickle=False)
        assert str(np.asarray(saved_npz["source"]).reshape(-1)[0]) == "directed_live_90"
        assert bool(np.asarray(saved_npz["has_vision_kinematics"]).reshape(-1)[0]) is True

        # 4. Also verify live_feedback stores real non-zero SNR
        if rt.onnx_classifier is not None:
            src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=9)
            for i in range(54):
                rt._step_once(src.next_frame(), timestamp=i * cfg.chirp_dur)
        fb = client.post(
            "/api/feedback/save-live-burst",
            json={"burstId": None, "isCorrect": False, "trueLabel": "push", "room": "rm_dir", "user": "bala", "missed": True},
        )
        assert fb.status_code == 200 and fb.json()["saved"] is True
        assert fb.json()["leftSnrDb"] > 0.0 and fb.json()["rightSnrDb"] > 0.0

        # Feedback playback just changed the noise floor. Restore the quiet
        # fixture for the independent dual-trigger assertions.
        rt.studio.set_calibration_baseline(-60.0, env_tier="quiet")
        _push_synthetic_frames(rt.studio, count=45, ambient_db=-60.0, active_env="quiet", t0_ms=50_000.0)
        rt.engine._last_left_snr_db = 54.2
        rt.engine._last_right_snr_db = 58.6
        # 5. Phase 10.1 dual-trigger sonar_match validation
        r_sm_no_hand = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.60, "triggerSource": "sonar_match",
                "sonarLabel": "wave", "sonarConfidence": 0.58, "handDetected": False,
                "minSnrDb": 38.0, "visionKinematics": vk,
            },
        )
        assert r_sm_no_hand.status_code == 200 and r_sm_no_hand.json()["saved"] is False
        assert r_sm_no_hand.json()["reason"] == "no_hand_detected"

        r_sm_low = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.60, "triggerSource": "sonar_match",
                "sonarLabel": "wave", "sonarConfidence": 0.40, "handDetected": True, "sweetSpotFrames": 5,
                "minSnrDb": 38.0, "visionKinematics": vk,
            },
        )
        assert r_sm_low.status_code == 200 and r_sm_low.json()["saved"] is False

        rt.engine._last_left_snr_db = 54.2
        rt.engine._last_right_snr_db = 58.6
        r_sm_ok = client.post(
            "/api/studio/save-live-directed",
            json={
                "room": "rm_dir", "user": "bala", "label": "wave",
                "visionScore": 0.60, "triggerSource": "sonar_match",
                "sonarLabel": "wave", "sonarConfidence": 0.58, "handDetected": True, "sweetSpotFrames": 5,
                "minSnrDb": 38.0, "visionKinematics": vk,
            },
        )
        assert r_sm_ok.status_code == 200 and r_sm_ok.json()["saved"] is True, r_sm_ok.text
        assert r_sm_ok.json()["source"] == "directed_sonar_match"
        assert r_sm_ok.json()["counts"]["wave"] == 2


def test_directed_sonar_requires_fresh_matching_burst_and_hand(tmp_path: Path) -> None:
    from ping_backend.studio import SaveLiveDirectedRequest

    manager = _make_manager(tmp_path, mock_audio=False)
    request = SaveLiveDirectedRequest(
        room="test", label="wave", visionScore=0.4, triggerSource="sonar_match",
        sonarLabel="wave", sonarConfidence=0.65, handDetected=True, sweetSpotFrames=5, burstId="b1",
    )
    burst = {"burstId": "b1", "predictedLabel": "wave", "confidence": 0.65}
    for changes, candidate in [
        ({"sweetSpotFrames": 4}, burst), ({"minConfidence": 0.70}, burst),
        ({"sonarLabel": ""}, burst), ({}, None), ({}, dict(burst, abstained=True)),
        ({}, dict(burst, burstId="stale")), ({}, dict(burst, predictedLabel="push")),
    ]:
        _, response = manager.save_live_directed(request.model_copy(update=changes), candidate, 55, 48)
        assert not response["saved"]
    assert not (manager.recordings_dir / "manifest.csv").exists()


def test_failed_manifest_write_preserves_clip_and_undo(tmp_path, monkeypatch):
    import pytest
    from ping_backend import recording_store

    mgr = _make_manager(tmp_path)
    root = mgr.recordings_dir
    root.mkdir(exist_ok=True)
    clip = root / "example.npz"
    clip.write_bytes(b"original")
    mgr._append_manifest_row({"path": clip.name, "label": "idle", "extra": "keep"})
    mgr._saved_stack.append((clip, clip.name, "room", "user"))
    manifest = root / "manifest.csv"
    before = manifest.read_bytes()
    with monkeypatch.context() as patch:
        def fail_sync(fd):
            raise OSError("disk full")
        patch.setattr(recording_store.os, "fsync", fail_sync)
        with pytest.raises(OSError, match="disk full"):
            mgr.delete_last_clip()
    assert manifest.read_bytes() == before and clip.read_bytes() == b"original"
    assert mgr._saved_stack and mgr._read_manifest_rows()[0]["extra"] == "keep"
    assert mgr.delete_last_clip()[0] == 200
    assert next((root / ".undone").iterdir()).read_bytes() == b"original"
    assert not mgr._read_manifest_rows()


def test_concurrent_quarantine_updates(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from ping_backend.studio import QuarantineRequest

    mgr = _make_manager(tmp_path)
    requests = [QuarantineRequest(clipIds=[str(i)]) for i in range(10)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(mgr.update_quarantine, requests))
    assert mgr.load_quarantine_ids() == {str(i) for i in range(10)}


def test_clipping_blocks_directed_and_idle(tmp_path):
    from ping_backend.studio import SaveClipRequest, SaveLiveDirectedRequest

    mgr = _make_manager(tmp_path)
    _push_synthetic_frames(mgr)
    mgr._ring[-1].clipped = True
    _, idle = mgr.save_clip(SaveClipRequest(room="test", label="idle"))
    _, directed = mgr.save_live_directed(
        SaveLiveDirectedRequest(room="test", label="wave", visionScore=.95), None, 55, 55
    )
    assert idle["reason"] == directed["reason"] == "clipping"
    assert not (mgr.recordings_dir / "manifest.csv").exists()
