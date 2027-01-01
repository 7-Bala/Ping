"""End-to-end FastAPI + WebSocket tests in mock sonar mode (Phase 2.5 contract)."""

from __future__ import annotations

import json

import numpy as np
from fastapi.testclient import TestClient

from ping_backend.config import SonarConfig
from ping_backend.schemas import PING_GESTURES, PingTelemetry
from ping_backend.server import create_app


def test_health_and_websocket_stream_and_calibration() -> None:
    cfg = SonarConfig(
        warmup_frames=2,
        lock_frames=3,
        startup_calibration_sec=0.0,
        mock_audio=True,
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert health["mode"] == "mock"
        assert health["sampleRate"] == 48_000
        assert health["environmentMode"] == "auto"
        assert health["activeEnvironment"] in ("quiet", "balanced", "loud")

        latencies: list[float] = []
        with client.websocket_connect("/ws/ping") as ws:
            for _ in range(16):
                parsed = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                assert len(parsed.sonarRow) == 64
                assert all(0.0 <= v <= 1.0 for v in parsed.sonarRow)
                prob_sum = sum(parsed.classProbabilities[g] for g in PING_GESTURES)
                assert abs(prob_sum - 1.0) < 1e-2
                latencies.append(parsed.latencyMs)

            p95 = float(np.percentile(latencies, 95))
            assert p95 < 15.0, f"expected p95 latency < 15 ms, got {p95:.2f} ms"

            # Verify live `set_environment` command updates both WS telemetry and /health
            ws.send_text(json.dumps({"type": "set_environment", "mode": "loud"}))
            saw_loud = False
            for _ in range(12):
                parsed = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if parsed.environmentMode == "loud" and parsed.activeEnvironment == "loud":
                    saw_loud = True
                    break
            assert saw_loud, "expected set_environment=loud to reflect in WS stream"
            h2 = client.get("/health").json()
            assert h2["environmentMode"] == "loud"
            assert h2["activeEnvironment"] == "loud"

            # Trigger live 1.0s room calibration over WebSocket
            ws.send_text(json.dumps({"type": "calibrate_room", "durationSec": 1.0}))
            saw_calibrating = False
            saw_complete = False
            for _ in range(60):
                parsed = PingTelemetry.model_validate(json.loads(ws.receive_text()))
                if parsed.calibrating:
                    saw_calibrating = True
                elif saw_calibrating and parsed.calibrationProgress == 1.0:
                    saw_complete = True
                    break

            assert saw_calibrating
            assert saw_complete


def test_slow_client_does_not_block_or_accumulate_audio_frames():
    import asyncio
    from ping_backend.server import PingPipelineRuntime

    async def check():
        runtime = PingPipelineRuntime(SonarConfig(mock_audio=True))
        slow, fast = asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1)
        runtime._clients = {object(): slow, object(): fast}
        for i in range(50):
            await runtime._broadcast(str(i))
            assert fast.get_nowait() == str(i)
        assert slow.qsize() == 1 and slow.get_nowait() == "49"

    asyncio.run(check())
