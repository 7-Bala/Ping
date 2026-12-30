"""Phase 7 Studio API & ring-buffer peak-offset slicing tests (fully isolated in tmp_path)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.config import SonarConfig
from ping_backend.schemas import PING_GESTURES
from ping_backend.server import create_app
from ping_backend.sonar_engine import MockSonarSource, SonarEngine
from ping_backend.studio import ENGINE_VERSION


def test_studio_ring_buffer_peak_slice_save_stats_and_undo(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    readiness_path = tmp_path / "studio_readiness.json"
    readiness_path.write_text(
        json.dumps(
            {
                "overallMacroF1": 0.88,
                "loroMacroF1": None,
                "hardNegIdleFpr": 0.0,
                "clipCount": 120,
                "rooms": ["room_qa"],
                "engineVersion": ENGINE_VERSION,
                "timestamp": "2026-12-30T00:00:00Z",
                "perClass": [
                    {"gesture": g, "f1": 0.88, "count": 15, "status": "ready", "topConfusion": "none"}
                    for g in PING_GESTURES
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        mock_audio=True,
        recordings_dir=str(rec_dir),
        readiness_path=str(readiness_path),
        live_room_profile_path=str(tmp_path / "live_room_profile.npz"),
    )
    app = create_app(cfg)
    rt = app.state.runtime

    # Populate 80 locked mock frames (~3.2 s) directly into ring buffer with a distinct peak at frame 30
    eng = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=77)
    src.set_target(None)
    t_ms = 1_000_000.0
    for i in range(80):
        if i == 30:
            src.set_target(28.0, gain=0.55)
        elif i == 38:
            src.set_target(None)
        fr = eng.process_frame(src.next_frame(), timestamp=i * 0.04)
        rt.studio.push_frame(
            fr,
            eng.room_mu,
            eng.room_sigma,
            eng.doppler_l_mu,
            eng.doppler_r_mu,
            wall_time_ms=t_ms + i * 40.0,
        )
    assert rt.studio.ring_len >= 60

    with TestClient(app) as client:
        # 1. Save clip centered near frame 30 (~2000 ms before tail)
        resp = client.post(
            "/api/studio/save-clip",
            json={
                "room": "room_qa",
                "user": "tester",
                "label": "wave",
                "sublabel": "wave",
                "peakOffsetMs": 1960.0,
                "durationMs": 1600.0,
                "visionScore": 0.91,
                "visionHandScale": 0.21,
                "visionVerified": True,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["saved"] is True
        assert data["counts"]["wave"] == 1
        assert data["totalClips"] == 1
        sc = data["savedClip"]
        assert sc["clipId"] == data["clipId"]
        assert sc["label"] == "wave"
        assert sc["visionScore"] == 0.91
        assert sc["envTier"] in ("quiet", "balanced", "loud")
        assert sc["timestamp"] > 0
        assert "leftSnrDb" in sc and "rightSnrDb" in sc and "peakRatio" in sc
        assert len(data["recentClips"]) == 1
        assert data["recentClips"][0]["clipId"] == data["clipId"]

        saved_npz = rec_dir / data["path"]
        assert saved_npz.is_file()
        arr = np.load(saved_npz, allow_pickle=False)
        assert arr["doppler_l"].shape == (40, 32)
        assert arr["complex_fast"].shape[0] == 40
        assert str(arr["engine_version"]) == ENGINE_VERSION
        assert bool(arr["vision_verified"]) is True
        assert np.all(np.isfinite(arr["doppler_l"]))

        # Verify manifest columns & engine_version tag
        with (rec_dir / "manifest.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert rows[0]["engine_version"] == ENGINE_VERSION
        assert rows[0]["vision_verified"] == "1"
        assert float(rows[0]["vision_score"]) == 0.91

        # 2. Save hard_negative clip under idle
        r2 = client.post(
            "/api/studio/save-clip",
            json={
                "room": "room_qa",
                "user": "tester",
                "label": "idle",
                "sublabel": "hard_negative",
                "peakOffsetMs": 0.0,
                "visionScore": 1.0,
                "visionVerified": True,
            },
        )
        assert r2.status_code == 200
        stats = client.get("/api/studio/dataset-stats", params={"room": "room_qa", "user": "tester"}).json()
        assert stats["counts"]["wave"] == 1
        assert stats["counts"]["hard_negative"] == 1
        assert stats["totalClips"] == 2
        assert len(stats["recentClips"]) == 2
        assert stats["recentClips"][0]["label"] == "hard_negative"
        assert stats["recentClips"][1]["label"] == "wave"
        stats_other = client.get("/api/studio/dataset-stats", params={"room": "room_qa", "user": "other"}).json()
        assert stats_other["recentClips"] == []
        assert stats["readiness"]["overallMacroF1"] == 0.88

        # 3. 1-click Undo removes hard_negative clip from disk + manifest
        undo = client.delete("/api/studio/last-clip", params={"room": "room_qa", "user": "tester"})
        assert undo.status_code == 200
        assert undo.json()["counts"]["hard_negative"] == 0
        assert undo.json()["counts"]["wave"] == 1
        assert len(undo.json()["recentClips"]) == 1
        assert undo.json()["recentClips"][0]["label"] == "wave"
        assert not (rec_dir / r2.json()["path"]).exists()

        # 4. Retrain status endpoint healthy
        rs = client.get("/api/studio/retrain-status").json()
        assert rs["status"] == "idle"
