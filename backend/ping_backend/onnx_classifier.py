"""Live pure-NumPy ONNX Runtime PingNet classifier with Option B room adaptation."""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path

import numpy as np

from .classifier import (
    SUSTAINED_GESTURES,
    TRANSIENT_GESTURES,
    BaseGestureClassifier,
    ClassificationResult,
    KinematicSample,
    _softmax,
)
from .config import ENVIRONMENT_PROFILES, EnvironmentProfile
from .features import WINDOW_FRAMES, build_5ch_tensor
from .schemas import PING_GESTURES, PingGesture
from .sonar_engine import SonarFrame

logger = logging.getLogger(__name__)

_GESTURE_TO_IDX: dict[PingGesture, int] = {g: i for i, g in enumerate(PING_GESTURES)}
_IDLE_IDX: int = _GESTURE_TO_IDX["idle"]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec)) + 1e-8
    return (vec / norm).astype(np.float32)


def _np_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return (exps / (float(np.sum(exps)) + 1e-12)).astype(np.float32)


class PingNetONNXClassifier(BaseGestureClassifier):
    """Rolling 40-frame ONNX Runtime classifier with sliding-window fusion and Option B adaptation.

    Runs strictly on CPU via `onnxruntime` + pure `numpy` (zero PyTorch dependency in `backend/`).
    """

    def __init__(
        self,
        model_path: str | Path,
        proto_path: str | Path,
        infer_every_n: int = 2,
        fusion_alpha: float = 0.45,
        proto_scale: float = 8.0,
        base_weight: float = 0.40,
        proto_weight: float = 0.35,
        ridge_weight: float = 0.25,
        sustained_release_sec: float = 0.40,
        idle_stage1_blend: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.proto_path = Path(proto_path)
        self.infer_every_n = max(1, int(infer_every_n))
        self.fusion_alpha = float(max(0.05, min(1.0, fusion_alpha)))
        self.proto_scale = float(proto_scale)
        self.base_weight = float(base_weight)
        self.proto_weight = float(proto_weight)
        self.ridge_weight = float(ridge_weight)
        self.sustained_release_sec = float(sustained_release_sec)
        self.idle_stage1_blend = float(max(0.0, min(1.0, idle_stage1_blend)))

        self._session: object | None = None
        self._input_name: str = "sonar_tensor"
        self._output_names: list[str] = ["logits", "embedding", "depth_cm"]
        self._available = False
        self._temperature: float = 1.0
        self._base_prototypes: np.ndarray = np.zeros((len(PING_GESTURES), 128), dtype=np.float32)
        self._prototypes: np.ndarray = np.zeros((len(PING_GESTURES), 128), dtype=np.float32)
        self._ridge_coef: np.ndarray | None = None
        self._ridge_intercept: np.ndarray | None = None
        self._has_bundle = False

        # Rolling 40-frame SonarFrame buffer + latest calibration floor stats
        self._dop_l_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._dop_r_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._z_fast_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._room_mu: np.ndarray | None = None
        self._room_sigma: np.ndarray | None = None
        self._doppler_l_mu: float = 0.004
        self._doppler_r_mu: float = 0.004
        self._frame_tick: int = 0

        # Inference cache & sliding-window probability fusion
        self._fused_probs: np.ndarray = self._idle_vec()
        self._last_probs: dict[PingGesture, float] = _softmax(
            {g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES}
        )
        self._last_depth_cm: float | None = None
        self._last_embedding: np.ndarray | None = None
        self._last_infer_ms: float = 0.0
        self._motion_embeddings: deque[tuple[float, float, np.ndarray]] = deque(maxlen=40)

        # Live Option B Stage-1 (idle calibration) + Stage-2 (few-shot) adaptation state
        self._was_calibrating: bool = False
        self._cal_idle_embeddings: list[np.ndarray] = []
        self._adapted_shots: dict[PingGesture, int] = {g: 0 for g in PING_GESTURES}
        self._shot_sums: np.ndarray = np.zeros((len(PING_GESTURES), 128), dtype=np.float32)

        # Zero-flicker latch, confirmation & refractory cooldown state
        self._active_gesture: PingGesture = "idle"
        self._latch_until: float = -10.0
        self._cooldown_until: float = -10.0
        self._pending_gesture: PingGesture = "idle"
        self._pending_count: int = 0
        self._sustained_missing_since: float | None = None

        self._load_artifacts()

    @staticmethod
    def _idle_vec() -> np.ndarray:
        vec = np.zeros(len(PING_GESTURES), dtype=np.float32)
        vec[_IDLE_IDX] = 1.0
        return vec

    def _load_artifacts(self) -> None:
        if not self.model_path.is_file():
            logger.warning("PingNet ONNX model not found at %s; falling back to DSP", self.model_path)
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if not inputs:
                raise ValueError("ONNX model exposes zero inputs")
            self._input_name = inputs[0].name
            self._output_names = [o.name for o in outputs]
            self._session = session
        except Exception as exc:
            logger.warning("Failed to load PingNet ONNX model (%s): %s", self.model_path, exc)
            self._session = None
            return

        if self.proto_path.is_file():
            try:
                data = np.load(self.proto_path, allow_pickle=False)
                protos = np.asarray(data["prototypes"], dtype=np.float32)
                if protos.ndim != 2 or protos.shape[0] != len(PING_GESTURES):
                    raise ValueError(f"Unexpected prototypes shape: {protos.shape}")
                emb_dim = protos.shape[1]
                norms = np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
                self._base_prototypes = (protos / norms).astype(np.float32)
                self._prototypes = self._base_prototypes.copy()
                self._shot_sums = np.zeros((len(PING_GESTURES), emb_dim), dtype=np.float32)

                raw_temp = float(np.asarray(data["temperature"]).reshape(-1)[0])
                self._temperature = max(0.25, min(10.0, raw_temp))

                if "ridge_coef" in data.files and "ridge_intercept" in data.files:
                    rc = np.asarray(data["ridge_coef"], dtype=np.float32)
                    ri = np.asarray(data["ridge_intercept"], dtype=np.float32).reshape(-1)
                    if rc.shape == (len(PING_GESTURES), emb_dim) and ri.shape == (len(PING_GESTURES),):
                        self._ridge_coef = rc
                        self._ridge_intercept = ri
                self._has_bundle = True
            except Exception as exc:
                logger.warning("Failed to load prototypes bundle (%s): %s", self.proto_path, exc)
                self._has_bundle = False
        else:
            logger.warning("Prototypes bundle not found at %s; using raw ONNX logits", self.proto_path)

        self._available = True
        logger.info(
            "Loaded PingNet ONNX (%s) | bundle=%s | temp=%.4f | ridge=%s",
            self.model_path,
            self._has_bundle,
            self._temperature,
            self._ridge_coef is not None,
        )

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_depth_cm(self) -> float | None:
        return self._last_depth_cm

    @property
    def last_inference_ms(self) -> float:
        return self._last_infer_ms

    @property
    def last_embedding(self) -> np.ndarray | None:
        return None if self._last_embedding is None else self._last_embedding.copy()

    @property
    def prototypes(self) -> np.ndarray:
        return self._prototypes.copy()

    @property
    def adapted_shot_count(self) -> int:
        return int(sum(self._adapted_shots.values()))

    @property
    def adapted_shots(self) -> dict[PingGesture, int]:
        return dict(self._adapted_shots)

    def reset_pending_state(self) -> None:
        """Clears gesture latches and cooldowns without discarding rolling window or adapted prototypes."""
        self._active_gesture = "idle"
        self._latch_until = -10.0
        self._cooldown_until = -10.0
        self._pending_gesture = "idle"
        self._pending_count = 0
        self._sustained_missing_since = None
        self._fused_probs = self._idle_vec()
        self._last_probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})

    def reset(self) -> None:
        """Clears rolling frame buffers, latches, cooldowns, and motion cache (preserves room prototypes)."""
        self._dop_l_buf.clear()
        self._dop_r_buf.clear()
        self._z_fast_buf.clear()
        self._motion_embeddings.clear()
        self._cal_idle_embeddings.clear()
        self._was_calibrating = False
        self._last_depth_cm = None
        self._last_embedding = None
        self._frame_tick = 0
        self.reset_pending_state()

    def reset_adaptation(self) -> None:
        """Restores base class prototypes from `prototypes.npz` and clears Stage-1/Stage-2 shifts."""
        self._prototypes = self._base_prototypes.copy()
        self._shot_sums.fill(0.0)
        self._adapted_shots = {g: 0 for g in PING_GESTURES}
        self._cal_idle_embeddings.clear()

    def _idle_result(self) -> ClassificationResult:
        probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})
        self._last_probs = probs
        return ClassificationResult("idle", 1.0, probs)

    def _build_current_tensor(self) -> np.ndarray | None:
        if len(self._dop_l_buf) == 0 or self._room_mu is None or self._room_sigma is None:
            return None
        dop_l = np.stack(list(self._dop_l_buf), axis=0)
        dop_r = np.stack(list(self._dop_r_buf), axis=0)
        z_fast = np.stack(list(self._z_fast_buf), axis=0)
        return build_5ch_tensor(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
        )

    def _run_onnx_raw(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
        if not self._available or self._session is None:
            return None
        t0 = time.perf_counter()
        batch = tensor[None, :, :, :].astype(np.float32, copy=False)
        outputs = self._session.run(self._output_names, {self._input_name: batch})  # type: ignore[attr-defined]
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        emb = _l2_normalize(np.asarray(outputs[1], dtype=np.float32).reshape(-1))
        depth_cm = float(np.clip(np.asarray(outputs[2], dtype=np.float32).reshape(-1)[0], 10.0, 90.0))
        if not (np.all(np.isfinite(logits)) and np.all(np.isfinite(emb)) and np.isfinite(depth_cm)):
            return None
        return logits, emb, depth_cm

    def _blend_logits_to_probs(self, raw_logits: np.ndarray, emb: np.ndarray) -> np.ndarray:
        scaled_base = raw_logits / self._temperature
        if not self._has_bundle:
            return _np_softmax(scaled_base)

        proto_logits = (emb @ self._prototypes.T) * self.proto_scale
        if self._ridge_coef is not None and self._ridge_intercept is not None:
            ridge_logits = (emb @ self._ridge_coef.T + self._ridge_intercept) * 2.5
            blended = (
                self.base_weight * scaled_base
                + self.proto_weight * proto_logits
                + self.ridge_weight * ridge_logits
            )
        else:
            blended = 0.55 * scaled_base + 0.45 * proto_logits
        return _np_softmax(blended.astype(np.float32))

    def _finalize_stage1_idle_adaptation(self) -> None:
        if not self._has_bundle or not self._cal_idle_embeddings:
            self._cal_idle_embeddings.clear()
            return
        centroid = _l2_normalize(np.mean(np.stack(self._cal_idle_embeddings, axis=0), axis=0))
        base_idle = self._base_prototypes[_IDLE_IDX]
        updated = _l2_normalize((1.0 - self.idle_stage1_blend) * base_idle + self.idle_stage1_blend * centroid)
        self._prototypes[_IDLE_IDX] = updated
        self._cal_idle_embeddings.clear()
        logger.debug("Stage-1 live idle prototype adapted toward room centroid")

    def push_frame(
        self,
        frame: SonarFrame,
        room_mu: np.ndarray,
        room_sigma: np.ndarray,
        doppler_l_mu: float,
        doppler_r_mu: float,
    ) -> None:
        """Appends a locked Phase 2.6 `SonarFrame` into the 40-frame rolling buffer.

        Freezes window updates on `noise_gated` frames so loud claps never corrupt the window.
        """
        if not frame.locked:
            return
        self._room_mu = np.asarray(room_mu, dtype=np.float32)
        self._room_sigma = np.asarray(room_sigma, dtype=np.float32)
        self._doppler_l_mu = float(doppler_l_mu)
        self._doppler_r_mu = float(doppler_r_mu)

        if frame.noise_gated:
            return

        self._dop_l_buf.append(np.asarray(frame.doppler_spec_l, dtype=np.float32))
        self._dop_r_buf.append(np.asarray(frame.doppler_spec_r, dtype=np.float32))
        self._z_fast_buf.append(np.asarray(frame.z_fast, dtype=np.complex64))
        self._frame_tick += 1

        # Stage 1 live idle embedding collection during final 1.5 s (progress >= 0.70) of calibration
        if frame.calibrating:
            self._was_calibrating = True
            if (
                self._available
                and frame.calibration_progress >= 0.70
                and len(self._dop_l_buf) >= 10
                and (self._frame_tick % self.infer_every_n == 0)
            ):
                tensor = self._build_current_tensor()
                if tensor is not None:
                    out = self._run_onnx_raw(tensor)
                    if out is not None:
                        _, emb, _ = out
                        self._cal_idle_embeddings.append(emb)
                        self._last_embedding = emb
        elif self._was_calibrating:
            self._was_calibrating = False
            self._finalize_stage1_idle_adaptation()
            self.reset_pending_state()

    def record_support_shot(self, gesture: str, now: float | None = None) -> bool:
        """Stage-2 instant live 1-shot / few-shot prototype update (< 5 ms pure NumPy)."""
        if not self._available or not self._has_bundle:
            return False
        if gesture not in _GESTURE_TO_IDX:
            return False
        g: PingGesture = gesture  # type: ignore[assignment]
        idx = _GESTURE_TO_IDX[g]

        emb: np.ndarray | None = None
        if g != "idle" and self._motion_embeddings:
            ref_ts = now if now is not None else self._motion_embeddings[-1][0]
            recent = [item for item in self._motion_embeddings if ref_ts - item[0] <= 1.6]
            if recent:
                _, _, emb = max(recent, key=lambda item: item[1])
        if emb is None:
            emb = self._last_embedding
        if emb is None:
            tensor = self._build_current_tensor()
            if tensor is not None:
                out = self._run_onnx_raw(tensor)
                if out is not None:
                    _, emb, _ = out
                    self._last_embedding = emb
        if emb is None:
            return False

        emb = _l2_normalize(emb)
        self._shot_sums[idx] += emb
        n_new = self._adapted_shots[g] + 1
        self._adapted_shots[g] = n_new
        shot_mean = _l2_normalize(self._shot_sums[idx] / float(n_new))
        shot_weight = min(0.88, 0.65 + 0.08 * float(n_new - 1))
        self._prototypes[idx] = _l2_normalize(
            (1.0 - shot_weight) * self._base_prototypes[idx] + shot_weight * shot_mean
        )
        return True

    def update(
        self,
        sample: KinematicSample,
        profile: EnvironmentProfile | None = None,
    ) -> ClassificationResult:
        prof = profile or ENVIRONMENT_PROFILES["balanced"]
        now = sample.timestamp

        if sample.calibrating or not sample.present:
            self.reset_pending_state()
            return self._idle_result()

        if sample.noise_gated:
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(self._last_probs[self._active_gesture]),
                class_probabilities=dict(self._last_probs),
            )

        if not self._available or len(self._dop_l_buf) < WINDOW_FRAMES:
            return self._idle_result()

        # Run ONNX Runtime every `infer_every_n` frames (12.5 Hz) once 40-frame window is filled
        if self._frame_tick % self.infer_every_n == 0:
            tensor = self._build_current_tensor()
            if tensor is not None:
                out = self._run_onnx_raw(tensor)
                if out is not None:
                    raw_logits, emb, depth_cm = out
                    self._last_embedding = emb
                    self._last_depth_cm = depth_cm
                    motion_score = max(sample.doppler_ratio, sample.energy_z)
                    self._motion_embeddings.append((now, motion_score, emb))

                    inst_probs = self._blend_logits_to_probs(raw_logits, emb)
                    fused = self.fusion_alpha * inst_probs + (1.0 - self.fusion_alpha) * self._fused_probs
                    fused_sum = float(np.sum(fused))
                    self._fused_probs = (fused / (fused_sum if fused_sum > 1e-12 else 1.0)).astype(np.float32)

        probs: dict[PingGesture, float] = {
            g: float(self._fused_probs[i]) for i, g in enumerate(PING_GESTURES)
        }
        self._last_probs = probs

        best_gesture: PingGesture = max(PING_GESTURES, key=lambda g: probs[g])
        best_conf = float(probs[best_gesture])

        # 1. Visual gesture latch holds active emoji smoothly without twitching
        if self._active_gesture != "idle" and now < self._latch_until:
            if best_gesture == self._active_gesture:
                self._sustained_missing_since = None
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=max(float(probs[self._active_gesture]), prof.min_confidence),
                class_probabilities=probs,
            )

        # 2. Transient gesture latch ended -> refractory cooldown back to idle
        if self._active_gesture in TRANSIENT_GESTURES and now >= self._latch_until:
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            self._cooldown_until = now + (prof.cooldown_ms / 1000.0)
            self._fused_probs = 0.70 * self._idle_vec() + 0.30 * self._fused_probs
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 3. Sustained gesture stays active while prediction continues (~400 ms release)
        if self._active_gesture in SUSTAINED_GESTURES:
            if best_gesture == self._active_gesture and sample.hand_locked:
                self._sustained_missing_since = None
                return ClassificationResult(
                    gesture=self._active_gesture,
                    confidence=float(probs[self._active_gesture]),
                    class_probabilities=probs,
                )
            if self._sustained_missing_since is None:
                self._sustained_missing_since = now
            elif now - self._sustained_missing_since >= self.sustained_release_sec:
                self._active_gesture = "idle"
                self._sustained_missing_since = None
                self._pending_gesture = "idle"
                self._pending_count = 0
                self._cooldown_until = now + 0.20
                return ClassificationResult("idle", float(probs["idle"]), probs)
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(probs[self._active_gesture]),
                class_probabilities=probs,
            )

        # 4. Refractory cooldown window
        if now < self._cooldown_until:
            self._pending_gesture = "idle"
            self._pending_count = 0
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 5. Require hand lock OR strong stereo/FMCW energy + env confidence + confirmation
        energy_ok = sample.hand_locked or (sample.doppler_ratio >= prof.doppler_ratio_thresh * 0.85)
        if best_gesture != "idle" and energy_ok and best_conf >= prof.min_confidence:
            if best_gesture == self._pending_gesture:
                self._pending_count += 1
            else:
                self._pending_gesture = best_gesture
                self._pending_count = 1
            if self._pending_count >= prof.min_confirm_frames:
                self._active_gesture = best_gesture
                self._latch_until = now + (prof.latch_ms / 1000.0)
                self._sustained_missing_since = None
                self._pending_count = 0
                self._pending_gesture = "idle"
        else:
            self._pending_gesture = "idle"
            self._pending_count = 0

        return ClassificationResult(
            gesture=self._active_gesture,
            confidence=float(probs[self._active_gesture]),
            class_probabilities=probs,
        )
