"""Phase 10 backend Studio tests: non-destructive quarantine endpoints & quick-refresh trigger."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.config import SonarConfig
from ping_backend.server import create_app


def _make_fake_clip(fp: Path) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fp,
        doppler_l=np.zeros((40, 32), dtype=np.float32),
        doppler_r=np.zeros((40, 32), dtype=np.float32),
        complex_fast=np.zeros((40, 64), dtype=np.complex64),
        room_mu=np.zeros(64, dtype=np.float32),
        room_sigma=np.ones(64, dtype=np.float32),
        doppler_l_mu=np.asarray(0.5, dtype=np.float32),
        doppler_r_mu=np.asarray(0.5, dtype=np.float32),
    )


def test_quarantine_endpoints_non_destructive_and_stats(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"
    rec_dir.mkdir(parents=True)
    art_dir.mkdir(parents=True)
    rep_dir.mkdir(parents=True)

    c1 = rec_dir / "room_t" / "wave" / "wave_001.npz"
    c2 = rec_dir / "room_t" / "wave" / "wave_002.npz"
    _make_fake_clip(c1)
    _make_fake_clip(c2)

    manifest = rec_dir / "manifest.csv"
    manifest.write_text(
        "path,room,user,label,sublabel,engine_version,source,vision_score\n"
        "room_t/wave/wave_001.npz,room_t,bala,wave,wave,phase6_100hz,studio,0.95\n"
        "room_t/wave/wave_002.npz,room_t,bala,wave,wave,phase6_100hz,studio,0.96\n",
        encoding="utf-8",
    )

    cfg = SonarConfig(
        mock_audio=True,
        recordings_dir=str(rec_dir),
        readiness_path=str(rep_dir / "studio_readiness.json"),
        live_room_profile_path=str(art_dir / "live_room_profile.npz"),
    )
    app = create_app(cfg)
    app.state.runtime.studio.artifacts_dir = art_dir
    app.state.runtime.studio.reports_dir = rep_dir

    client = TestClient(app)

    # Initially empty
    r0 = client.get("/api/studio/quarantine")
    assert r0.status_code == 200
    assert r0.json()["quarantinedCount"] == 0

    # Add clip to quarantine
    r1 = client.post(
        "/api/studio/quarantine",
        json={"action": "quarantine", "clipIds": ["wave_001"]},
    )
    assert r1.status_code == 200
    assert r1.json()["quarantinedCount"] == 1
    assert "wave_001" in r1.json()["clipIds"]
    # File MUST remain untouched on disk
    assert c1.is_file()

    # dataset-stats reports quarantinedCount == 1 and excludes it from active count
    st = client.get("/api/studio/dataset-stats?room=room_t&engine=phase6_100hz")
    assert st.status_code == 200
    sd = st.json()
    assert sd["quarantinedCount"] == 1
    assert sd["counts"]["wave"] == 1

    # Restore all
    r2 = client.post("/api/studio/quarantine", json={"action": "restore", "clipIds": []})
    assert r2.status_code == 200
    assert r2.json()["quarantinedCount"] == 0
    assert c1.is_file()

    st2 = client.get("/api/studio/dataset-stats?room=room_t&engine=phase6_100hz")
    assert st2.json()["quarantinedCount"] == 0
    assert st2.json()["counts"]["wave"] == 2


def test_quick_refresh_endpoint_dispatches_flag(tmp_path: Path) -> None:
    cfg = SonarConfig(mock_audio=True)
    app = create_app(cfg)
    studio = app.state.runtime.studio
    captured: list[list[str]] = []

    def _fake_start(req):
        captured.append([str(req.quickRefresh), str(req.deepOptimize), str(req.engineVersion)])
        return 200, {"started": True, "quickRefresh": bool(req.quickRefresh), "status": "running"}

    with patch.object(studio, "start_retrain", side_effect=_fake_start):
        client = TestClient(app)
        resp = client.post("/api/studio/quick-refresh")
        assert resp.status_code == 200
        assert resp.json()["quickRefresh"] is True
        assert captured == [["True", "False", "phase6_100hz"]]
