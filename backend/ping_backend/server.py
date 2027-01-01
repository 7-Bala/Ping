"""FastAPI + WebSocket streaming server for Ping Hybrid Stereo CW-Doppler + FMCW sonar."""

from __future__ import annotations

import asyncio
import anyio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .classifier import BaseGestureClassifier, DSPKinematicClassifier, KinematicSample
from .config import CLASSIFIER_MODES, ENV_MODES, ClassifierMode, SonarConfig
from .onnx_classifier import PingNetONNXClassifier
from .respiration import RespirationEstimator
from .schemas import PING_GESTURES, HealthResponse, PingTelemetry, TxHealth
from .sonar_engine import SonarEngine
from .spu_sensors import SPUSensorFusion
from .studio import (
    ENGINE_VERSION,
    ClutterCaptureRequest,
    LiveFeedbackRequest,
    QuarantineRequest,
    RetrainRequest,
    SaveClipRequest,
    SaveLiveDirectedRequest,
    StudioManager,
)
from .tracker import HandAndPresenceTracker

logger = logging.getLogger(__name__)


class PingPipelineRuntime:
    """Owns the single shared 25 Hz DSP loop and broadcasts telemetry to all WS clients."""

    def __init__(
        self,
        cfg: SonarConfig | None = None,
        classifier: BaseGestureClassifier | None = None,
    ) -> None:
        self.cfg = cfg or SonarConfig()
        self.engine = SonarEngine(self.cfg)
        self.respiration = RespirationEstimator(self.cfg)
        self.tracker = HandAndPresenceTracker(self.cfg)
        self.spu = SPUSensorFusion(enable_io=self.cfg.enable_spu)
        self.dsp_classifier = DSPKinematicClassifier()
        if classifier is not None:
            self.onnx_classifier: PingNetONNXClassifier | None = (
                classifier if isinstance(classifier, PingNetONNXClassifier) else None
            )
            self.classifier: BaseGestureClassifier = classifier
            self._classifier_mode: ClassifierMode = (
                "onnx" if isinstance(classifier, PingNetONNXClassifier) and classifier.available else "dsp"
            )
        else:
            self.onnx_classifier = self._load_model()
            want_onnx = (self.cfg.classifier_mode or "onnx") == "onnx"
            if want_onnx and self.onnx_classifier.available:
                self._classifier_mode = "onnx"
                self.classifier = self.onnx_classifier
            else:
                self._classifier_mode = "dsp"
                self.classifier = self.dsp_classifier

        self._clients: dict[WebSocket, asyncio.Queue[str]] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._latest_json: str | None = None
        self._last_frame_ts: float | None = None
        self.studio = StudioManager(
            recordings_dir=self.cfg.recordings_dir,
            readiness_path=self.cfg.readiness_path,
            ml_python_path=self.cfg.ml_python_path,
            mock_audio=self.cfg.mock_audio,
            on_retrain_complete=self.reload_artifacts,
        )

    def _load_model(self, run=None):
        from pathlib import Path
        from .model_registry import active, FILES
        paths = (self.cfg.model_path, self.cfg.proto_path, self.cfg.hybrid_bundle_path)
        profile = self.cfg.live_room_profile_path
        root = Path(self.cfg.readiness_path).resolve().parent.parent
        if paths == tuple(str(root / "artifacts" / name) for name in FILES):
            version = run or active(root)
            paths = tuple(str(version / "artifacts" / name) for name in FILES)
            # Room profiles include prototypes in a specific model's embedding space.
            if profile == str(root / "artifacts/live_room_profile.npz"):
                profile = str(version / "artifacts/live_room_profile.npz")
        elif run is not None:
            raise ValueError("Custom model paths prevent Studio deployment")
        return PingNetONNXClassifier(
            model_path=paths[0], proto_path=paths[1], hybrid_bundle_path=paths[2],
            live_room_profile_path=profile,
        )

    def reload_artifacts(self, run=None, validate_only=False) -> bool:
        fresh = self._load_model(run)
        if not fresh.available or not fresh.hybrid_available or not fresh._has_bundle:
            return False
        if validate_only:
            return True
        self.onnx_classifier = fresh
        if self._classifier_mode == "onnx":
            self.classifier = fresh
        logger.info("Hot-reloaded PingNetONNXClassifier artifacts cleanly.")
        return True

    def sync_medoids_to_room_lock(self) -> dict[str, object]:
        """Copies freshly trained DTW medoids from hybrid_bundle into live_room_profile cleanly."""
        if self.onnx_classifier is None or not self.onnx_classifier.available:
            return {"synced": False, "error": "ONNX classifier unavailable"}
        clf = self.onnx_classifier
        clf.reset_adaptation()
        clf.save_live_room_profile()
        return {
            "synced": True,
            "roomProfileLoaded": clf.room_profile_loaded,
            "bundleEngineVersion": clf.bundle_engine_version,
        }

    @property
    def classifier_mode(self) -> ClassifierMode:
        return self._classifier_mode

    @property
    def onnx_available(self) -> bool:
        return bool(self.onnx_classifier is not None and self.onnx_classifier.available)

    @property
    def adapted_shot_count(self) -> int:
        if self.onnx_classifier is None:
            return 0
        return self.onnx_classifier.adapted_shot_count

    def set_classifier_mode(self, mode: ClassifierMode) -> bool:
        if mode not in CLASSIFIER_MODES:
            return False
        if mode == "onnx":
            if self.onnx_classifier is None or not self.onnx_classifier.available:
                return False
            self._classifier_mode = "onnx"
            self.classifier = self.onnx_classifier
            self.onnx_classifier.reset_pending_state()
        else:
            self._classifier_mode = "dsp"
            self.classifier = self.dsp_classifier
            self.dsp_classifier.reset()
        return True

    @property
    def active_clients(self) -> int:
        return len(self._clients)

    @property
    def latest_json(self) -> str | None:
        return self._latest_json

    async def start(self) -> None:
        self._stop_event.clear()
        self.spu.start()
        self.engine.start()
        self._task = asyncio.create_task(self._run_loop(), name="ping-dsp-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.engine.stop()
        self.spu.stop()

    async def register_client(self, ws: WebSocket) -> None:
        await ws.accept()
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        self._clients[ws] = queue
        if self._latest_json is not None:
            queue.put_nowait(self._latest_json)

    async def send_frames(self, ws: WebSocket) -> None:
        queue = self._clients[ws]
        while True:
            await ws.send_text(await queue.get())

    def unregister_client(self, ws: WebSocket) -> None:
        self._clients.pop(ws, None)

    def handle_command(self, raw_text: str) -> None:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        cmd_type = payload.get("type")
        if cmd_type == "calibrate_room":
            dur = payload.get("durationSec", self.cfg.default_calibration_sec)
            try:
                dur_f = float(dur)
            except (TypeError, ValueError):
                dur_f = self.cfg.default_calibration_sec
            self.engine.start_calibration(dur_f)
            self.spu.reset_calibration()
            self.dsp_classifier.reset()
            if self.onnx_classifier is not None:
                self.onnx_classifier.reset_pending_state()
        elif cmd_type == "reset_background":
            self.engine.reset_background()
            self.respiration.reset()
            self.tracker.reset()
            self.dsp_classifier.reset()
            if self.onnx_classifier is not None:
                self.onnx_classifier.reset()
        elif cmd_type == "set_environment":
            mode = payload.get("mode")
            if isinstance(mode, str) and mode in ENV_MODES:
                self.engine.set_environment_mode(mode)  # type: ignore[arg-type]
        elif cmd_type == "set_classifier":
            mode = payload.get("mode")
            if isinstance(mode, str) and mode in CLASSIFIER_MODES:
                self.set_classifier_mode(mode)  # type: ignore[arg-type]
        elif cmd_type == "adapt_gesture_shot":
            gesture = payload.get("gesture")
            if isinstance(gesture, str) and gesture in PING_GESTURES and self.onnx_classifier is not None:
                self.onnx_classifier.record_support_shot(gesture)
        elif cmd_type == "reset_adaptation":
            if self.onnx_classifier is not None:
                self.onnx_classifier.reset_adaptation()

    def _step_once(self, rx: object, timestamp: float | None = None) -> PingTelemetry:
        t0 = time.perf_counter()
        eff_ts = t0 if timestamp is None else timestamp
        dt = self.cfg.chirp_dur if self._last_frame_ts is None else max(
            0.005, min(0.15, eff_ts - self._last_frame_ts)
        )
        self._last_frame_ts = eff_ts

        frame = self.engine.process_frame(rx, timestamp=eff_ts)  # type: ignore[arg-type]

        if not frame.locked:
            probs = {g: (1.0 if g == "idle" else 0.0) for g in PING_GESTURES}
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return PingTelemetry(
                gesture="idle",
                confidence=1.0,
                classProbabilities=probs,
                presenceState="seated",
                handCm=None,
                handVelCms=0.0,
                breathingBpm=14.5,
                breathingPhase=0.0,
                breathingValid=False,
                calibrating=frame.calibrating,
                calibrationProgress=round(frame.calibration_progress, 4),
                latencyMs=latency_ms,
                sonarRow=frame.sonar_row,
                environmentMode=frame.environment_mode,
                activeEnvironment=frame.active_environment,
                ambientNoiseDb=frame.ambient_noise_db,
                peakProminence=0.0,
                handLocked=False,
                noiseGated=frame.noise_gated,
                classifierMode=self._classifier_mode,
                onnxAvailable=self.onnx_available,
                adaptedShotCount=self.adapted_shot_count,
                alsActive=False,
                imuActive=False,
                chassisVeto=False,
                roomProfileLoaded=bool(self.onnx_classifier and self.onnx_classifier.room_profile_loaded),
            )

        # Feed 4.0 s Studio full-fidelity sonar ring buffer (< 0.1 ms overhead)
        self.studio.push_frame(
            frame=frame,
            room_mu=self.engine.room_mu,
            room_sigma=self.engine.room_sigma,
            doppler_l_mu=self.engine.doppler_l_mu,
            doppler_r_mu=self.engine.doppler_r_mu,
        )

        # Keep ONNX rolling 40-frame window warm in all modes for zero-downtime live switching
        if self.onnx_classifier is not None and self.onnx_classifier.available:
            self.onnx_classifier.push_frame(
                frame=frame,
                room_mu=self.engine.room_mu,
                room_sigma=self.engine.room_sigma,
                doppler_l_mu=self.engine.doppler_l_mu,
                doppler_r_mu=self.engine.doppler_r_mu,
            )

        # Energy-weighted stereo signed Doppler velocity
        el_tot = frame.e_l_pos + frame.e_l_neg
        er_tot = frame.e_r_pos + frame.e_r_neg
        if el_tot + er_tot > 1e-9:
            dop_vel = (el_tot * frame.vel_l_cms + er_tot * frame.vel_r_cms) / (el_tot + er_tot)
        else:
            dop_vel = 0.0

        slow_mag = abs(frame.z_slow)
        track = self.tracker.update(
            frame.fast_energy_z,
            slow_mag,
            dt,
            fast_mag=frame.fast_mag,
            profile=frame.profile,
            noise_gated=frame.noise_gated,
            doppler_ratio=frame.doppler_ratio,
            doppler_vel_cms=dop_vel,
        )
        present = track.presence_state in ("approaching", "seated")

        resp_t0 = time.perf_counter()
        resp = self.respiration.update(
            frame.z_slow,
            dt=dt,
            present=present,
            gross_motion_z=99.0 if frame.noise_gated else frame.gross_motion_z,
            calibrating=frame.calibrating,
            cw_slow=frame.cw_r_slow,
        )
        # Stagger idle ONNX heartbeat away from NeuroKit2 refreshes so p95 stays < 10 ms
        resp_heavy = (time.perf_counter() - resp_t0) > 0.0015

        spu_snap = self.spu.snapshot(calibrating=frame.calibrating)
        sample = KinematicSample(
            timestamp=eff_ts,
            hand_cm=track.hand_cm,
            hand_vel_cms=track.hand_vel_cms,
            energy_z=track.peak_z,
            spectral_spread=track.spectral_spread,
            present=present,
            calibrating=frame.calibrating,
            hand_locked=track.hand_locked,
            noise_gated=frame.noise_gated,
            e_l_pos=frame.e_l_pos,
            e_l_neg=frame.e_l_neg,
            e_r_pos=frame.e_r_pos,
            e_r_neg=frame.e_r_neg,
            vel_l_cms=frame.vel_l_cms,
            vel_r_cms=frame.vel_r_cms,
            lr_balance=frame.lr_balance,
            doppler_ratio_l=frame.doppler_ratio_l,
            doppler_ratio_r=frame.doppler_ratio_r,
            doppler_ratio=frame.doppler_ratio,
            fmcw_locked=track.fmcw_locked,
            near_field_ratio=frame.near_field_ratio,
            far_field_clutter_db=frame.far_field_clutter_db,
            idle_near_field_ratio=self.engine.idle_near_field_ratio,
            idle_far_field_db=self.engine.idle_far_field_db,
        )
        if isinstance(self.classifier, PingNetONNXClassifier):
            cls = self.classifier.update(
                sample,
                profile=frame.profile,
                chassis_veto=spu_snap.chassis_veto,
                als_hold_assist=spu_snap.als_hold_assist,
                allow_idle_infer=not resp_heavy,
            )
        else:
            cls = self.classifier.update(sample, profile=frame.profile)

        # Fuse ONNX auxiliary depth estimate when hand is locked and FMCW range peak is weak
        hand_cm = track.hand_cm
        if (
            self._classifier_mode == "onnx"
            and self.onnx_classifier is not None
            and track.hand_locked
            and not track.fmcw_locked
            and self.onnx_classifier.last_depth_cm is not None
        ):
            onnx_cm = max(self.cfg.min_cm, min(self.cfg.max_cm, self.onnx_classifier.last_depth_cm))
            hand_cm = round(onnx_cm if hand_cm is None else (0.55 * hand_cm + 0.45 * onnx_cm), 2)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PingTelemetry(
            gesture=cls.gesture,
            confidence=round(cls.confidence, 4),
            classProbabilities={g: round(cls.class_probabilities[g], 5) for g in PING_GESTURES},
            presenceState=track.presence_state,
            handCm=hand_cm,
            handVelCms=track.hand_vel_cms,
            breathingBpm=max(6.0, min(30.0, resp.bpm)),
            breathingPhase=resp.phase,
            breathingValid=resp.valid,
            calibrating=frame.calibrating,
            calibrationProgress=round(frame.calibration_progress, 4),
            latencyMs=latency_ms,
            sonarRow=frame.sonar_row,
            environmentMode=frame.environment_mode,
            activeEnvironment=frame.active_environment,
            ambientNoiseDb=frame.ambient_noise_db,
            peakProminence=track.peak_prominence,
            handLocked=track.hand_locked,
            noiseGated=frame.noise_gated,
            classifierMode=self._classifier_mode,
            onnxAvailable=self.onnx_available,
            adaptedShotCount=self.adapted_shot_count,
            alsActive=spu_snap.als_active,
            imuActive=spu_snap.imu_active,
            chassisVeto=spu_snap.chassis_veto,
            roomProfileLoaded=bool(self.onnx_classifier and self.onnx_classifier.room_profile_loaded),
            gateStatus=(
                self.onnx_classifier.gate_status
                if isinstance(self.classifier, PingNetONNXClassifier)
                else ("Calibrating" if frame.calibrating else (f"Matched: {cls.gesture.replace('_', ' ').title()}" if cls.gesture != "idle" else "Ready"))
            ),
            lastShotPeakRatio=(
                self.onnx_classifier.last_shot_peak_ratio if self.onnx_classifier is not None else 0.0
            ),
            calibratedEnvTier=self.studio.calibrated_env_tier,
            calibratedNoiseDb=self.studio.calibrated_noise_db,
            nearFieldRatio=frame.near_field_ratio,
            farFieldClutterDb=frame.far_field_clutter_db,
            fanDetectedHz=frame.fan_detected_hz,
            clutterSuppressionDb=frame.clutter_suppression_db,
            txHealth=TxHealth(**frame.tx_health),  # type: ignore[arg-type]
            lastBurstId=(
                self.onnx_classifier.last_burst_id
                if self.onnx_classifier is not None
                else None
            ),
            lastBurstConfidence=(
                self.onnx_classifier.last_burst_confidence
                if self.onnx_classifier is not None
                else 0.0
            ),
        )

    async def _broadcast(self, text: str) -> None:
        # A stalled browser must never block audio processing or build up stale frames.
        for queue in self._clients.values():
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(text)

    async def _run_loop(self) -> None:
        interval = self.cfg.chirp_dur
        next_tick = time.perf_counter()
        while not self._stop_event.is_set():
            if self.cfg.mock_audio:
                raw = self.engine.read_next_raw()
            else:
                raw = await asyncio.to_thread(self.engine.read_next_raw, 0.15)
            if raw is None:
                await asyncio.sleep(0.005)
                continue

            telemetry = self._step_once(raw)
            encoded = telemetry.model_dump_json()
            self._latest_json = encoded
            await self._broadcast(encoded)

            if self.cfg.mock_audio:
                next_tick += interval
                sleep_for = next_tick - time.perf_counter()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                else:
                    next_tick = time.perf_counter()
                    await asyncio.sleep(0)
            else:
                await asyncio.sleep(0)


def create_app(
    cfg: SonarConfig | None = None,
    classifier: BaseGestureClassifier | None = None,
) -> FastAPI:
    config = cfg or SonarConfig()
    runtime = PingPipelineRuntime(config, classifier=classifier)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(
        title="Ping Hybrid Stereo CW-Doppler + FMCW Backend",
        version="0.4.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        spu_snap = runtime.spu.snapshot()
        return HealthResponse(
            status="ok",
            mode="mock" if config.mock_audio else "live",
            sampleRate=config.fs,
            fStart=config.f_start,
            fEnd=config.f_end,
            calibrated=runtime.engine.calibrated,
            activeClients=runtime.active_clients,
            environmentMode=runtime.engine.environment_mode,
            activeEnvironment=runtime.engine.active_environment,
            leftSnrDb=runtime.engine.left_snr_db,
            rightSnrDb=runtime.engine.right_snr_db,
            stereoMode=runtime.engine.stereo_mode,
            classifierMode=runtime.classifier_mode,
            onnxAvailable=runtime.onnx_available,
            modelPath=config.model_path if runtime.onnx_available else None,
            adaptedShotCount=runtime.adapted_shot_count,
            alsActive=spu_snap.als_active,
            imuActive=spu_snap.imu_active,
            chassisVeto=spu_snap.chassis_veto,
            roomProfileLoaded=bool(runtime.onnx_classifier and runtime.onnx_classifier.room_profile_loaded),
            hybridAvailable=bool(runtime.onnx_classifier and runtime.onnx_classifier.hybrid_available),
            spuMode=spu_snap.spu_mode,
            leftFreqs=list(config.f_left_tones),
            rightFreqs=list(config.f_right_tones),
            calibratedEnvTier=runtime.studio.calibrated_env_tier,
            calibratedNoiseDb=runtime.studio.calibrated_noise_db,
            fanDetectedHz=runtime.engine.fan_detected_hz,
            clutterSuppressionDb=runtime.engine.clutter_suppression_db,
            txHealth=TxHealth(**runtime.engine.tx_health),  # type: ignore[arg-type]
        )

    @app.get("/api/studio/room-noise-status")
    async def studio_room_noise_status() -> dict[str, object]:
        payload = runtime.studio.get_room_noise_status()
        payload["fanDetectedHz"] = runtime.engine.fan_detected_hz
        payload["clutterSuppressionDb"] = runtime.engine.clutter_suppression_db
        payload["nearFieldRatio"] = runtime.engine.near_field_ratio
        payload["farFieldClutterDb"] = runtime.engine.far_field_clutter_db
        payload["txHealth"] = runtime.engine.tx_health
        payload["calibrating"] = runtime.engine.calibrating
        payload["calibrated"] = runtime.engine.calibrated
        return payload

    @app.post("/api/studio/calibrate")
    async def studio_calibrate(durationSec: float = 5.0) -> dict[str, object]:
        dur_f = max(0.5, min(15.0, float(durationSec)))
        runtime.engine.start_calibration(dur_f)
        runtime.spu.reset_calibration()
        runtime.dsp_classifier.reset()
        if runtime.onnx_classifier is not None:
            runtime.onnx_classifier.reset_pending_state()
        return {"ok": True, "calibrating": True, "durationSec": dur_f}

    @app.post("/api/studio/volume-check")
    async def studio_volume_check() -> dict[str, object]:
        return {
            "ok": True,
            "txHealth": runtime.engine.tx_health,
            "fanDetectedHz": runtime.engine.fan_detected_hz,
            "clutterSuppressionDb": runtime.engine.clutter_suppression_db,
        }

    @app.post("/api/feedback/save-live-burst")
    async def feedback_save_live_burst(req: LiveFeedbackRequest) -> JSONResponse:
        burst = None
        if runtime.onnx_classifier is not None:
            if req.missed:
                burst = runtime.onnx_classifier.snapshot_latest_window(
                    env_tier=runtime.studio.calibrated_env_tier
                )
            else:
                burst = runtime.onnx_classifier.get_burst(req.burstId)
                if burst is None:
                    burst = runtime.onnx_classifier.snapshot_latest_window(
                        env_tier=runtime.studio.calibrated_env_tier
                    )
        code, payload = runtime.studio.save_live_burst(
            req,
            burst,
            left_snr_db=runtime.engine.left_snr_db,
            right_snr_db=runtime.engine.right_snr_db,
        )
        return JSONResponse(status_code=code, content=payload)

    @app.post("/api/studio/save-live-directed")
    async def studio_save_live_directed(req: SaveLiveDirectedRequest) -> JSONResponse:
        # A missed vision-confirmed rep may use the ring. Never substitute a
        # previous cached gesture for an unknown or expired burst identifier.
        burst = None
        if runtime.onnx_classifier is not None and req.burstId:
            candidate = runtime.onnx_classifier.get_burst(req.burstId)
            if candidate is not None and candidate.get("burstId") == req.burstId:
                age_ms = time.time() * 1000.0 - float(candidate.get("timestampMs", 0))
                if 0 <= age_ms <= 2000:
                    burst = candidate
        code, payload = runtime.studio.save_live_directed(
            req,
            burst,
            left_snr_db=runtime.engine.left_snr_db,
            right_snr_db=runtime.engine.right_snr_db,
        )
        return JSONResponse(status_code=code, content=payload)

    @app.post("/api/studio/capture-clutter")
    async def studio_capture_clutter(req: ClutterCaptureRequest) -> JSONResponse:
        code, payload = runtime.studio.capture_clutter(req)
        return JSONResponse(status_code=code, content=payload)

    @app.post("/api/studio/simulate-disturbance")
    async def studio_simulate_disturbance() -> JSONResponse:
        if not config.mock_audio:
            return JSONResponse(status_code=403, content={"ok": False, "error": "Mock mode only"})
        runtime.studio.mark_disturbance(delta_db=14.0)
        if runtime.engine.mock_source is not None:
            for _ in range(10):
                runtime.engine.mock_source.inject_clap(1.2)
        return JSONResponse(status_code=200, content={"ok": True})

    @app.post("/api/studio/save-clip")
    async def studio_save_clip(req: SaveClipRequest) -> JSONResponse:
        code, payload = runtime.studio.save_clip(req)
        return JSONResponse(status_code=code, content=payload)

    @app.delete("/api/studio/last-clip")
    async def studio_delete_last_clip(
        room: str | None = None,
        user: str | None = None,
    ) -> JSONResponse:
        code, payload = runtime.studio.delete_last_clip(room=room, user=user)
        return JSONResponse(status_code=code, content=payload)

    @app.get("/api/studio/dataset-stats")
    async def studio_dataset_stats(
        room: str | None = None,
        user: str | None = None,
        engine: str = ENGINE_VERSION,
        gold_only: bool = True,
    ) -> dict[str, object]:
        return runtime.studio.get_dataset_stats(room=room, user=user, engine=engine, gold_only=gold_only)

    @app.get("/api/studio/quarantine")
    async def studio_get_quarantine() -> dict[str, object]:
        ids = sorted(runtime.studio.load_quarantine_ids())
        return {"clipIds": ids, "quarantinedCount": len(ids)}

    @app.post("/api/studio/quarantine")
    async def studio_update_quarantine(req: QuarantineRequest) -> dict[str, object]:
        return runtime.studio.update_quarantine(req)

    @app.post("/api/studio/quick-refresh")
    async def studio_quick_refresh() -> JSONResponse:
        code, payload = runtime.studio.start_retrain(
            RetrainRequest(engineVersion=ENGINE_VERSION, quickRefresh=True, deepOptimize=False)
        )
        return JSONResponse(status_code=code, content=payload)

    @app.post("/api/studio/retrain")
    async def studio_retrain(req: RetrainRequest) -> JSONResponse:
        code, payload = runtime.studio.start_retrain(req)
        return JSONResponse(status_code=code, content=payload)

    @app.get("/api/studio/retrain-status")
    async def studio_retrain_status() -> dict[str, object]:
        return runtime.studio.get_retrain_status()

    @app.post("/api/studio/sync-room-lock")
    async def studio_sync_room_lock() -> dict[str, object]:
        return runtime.sync_medoids_to_room_lock()

    @app.websocket("/ws/ping")
    async def ws_ping(websocket: WebSocket) -> None:
        await runtime.register_client(websocket)

        async def receive_commands() -> None:
            while True:
                runtime.handle_command(await websocket.receive_text())

        # Tie both workers to the ASGI connection, including cancellation on disconnect.
        try:
            async with anyio.create_task_group() as group:
                async def send() -> None:
                    try:
                        await runtime.send_frames(websocket)
                    except (WebSocketDisconnect, OSError):
                        group.cancel_scope.cancel()

                group.start_soon(send)
                try:
                    await receive_commands()
                except WebSocketDisconnect:
                    pass
                finally:
                    group.cancel_scope.cancel()
        finally:
            runtime.unregister_client(websocket)

    return app


app = create_app()
