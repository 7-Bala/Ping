"""Phase 6 Motion-Burst Hybrid Classifier: MiniROCKET/Ridge + PingNet ONNX + DTW + Prototypes.

Runs strictly on CPU via pure `numpy` + `onnxruntime` (zero PyTorch in `backend/`).
Includes Stage-1 live idle centroid adaptation, persistent Stage-2 Viva Room Lock
(`live_room_profile.npz`), IMU hard-negative veto, and ALS shadow `hold` assist.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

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
from .rocket_dtw import (
    DTWTemplateBank,
    MiniROCKETExtractor,
    extract_6ch_dtw_trajectory,
    extract_12ch_trajectory,
)
from .schemas import PING_GESTURES, PingGesture
from .sonar_engine import SonarFrame

logger = logging.getLogger(__name__)

_GESTURE_TO_IDX: dict[PingGesture, int] = {g: i for i, g in enumerate(PING_GESTURES)}
_IDLE_IDX: int = _GESTURE_TO_IDX["idle"]
_HOLD_IDX: int = _GESTURE_TO_IDX["hold"]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec)) + 1e-8
    return (vec / norm).astype(np.float32)


def _np_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    return (exps / (float(np.sum(exps)) + 1e-12)).astype(np.float32)


class PingNetONNXClassifier(BaseGestureClassifier):
    """Hybrid MiniROCKET/Ridge + PingNet ONNX + Banded DTW + Live Prototype classifier."""

    def __init__(
        self,
        model_path: str | Path,
        proto_path: str | Path,
        hybrid_bundle_path: str | Path | None = None,
        live_room_profile_path: str | Path | None = None,
        infer_every_n: int = 2,
        fusion_alpha: float = 0.45,
        proto_scale: float = 8.0,
        base_weight: float = 0.40,
        proto_weight: float = 0.35,
        ridge_weight: float = 0.25,
        sustained_release_sec: float = 0.40,
        idle_stage1_blend: float = 0.45,
        persist_live_profile: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.proto_path = Path(proto_path)
        self.hybrid_bundle_path = Path(hybrid_bundle_path) if hybrid_bundle_path else None
        self.live_room_profile_path = Path(live_room_profile_path) if live_room_profile_path else None
        self.infer_every_n = max(1, int(infer_every_n))
        self.fusion_alpha = float(max(0.05, min(1.0, fusion_alpha)))
        self.proto_scale = float(proto_scale)
        self.base_weight = float(base_weight)
        self.proto_weight = float(proto_weight)
        self.ridge_weight = float(ridge_weight)
        self.sustained_release_sec = float(sustained_release_sec)
        self.idle_stage1_blend = float(max(0.0, min(1.0, idle_stage1_blend)))
        self.persist_live_profile = bool(persist_live_profile)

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

        # Phase 6 MiniROCKET + DTW hybrid components
        self._rocket = MiniROCKETExtractor()
        self._rocket_mean: np.ndarray | None = None
        self._rocket_std: np.ndarray | None = None
        self._rocket_coef: np.ndarray | None = None
        self._rocket_intercept: np.ndarray | None = None
        self._dtw_bank = DTWTemplateBank(band=4, temperature=0.45)
        self._hybrid_available: bool = False
        # Fusion weights: [w_onnx, w_rocket, w_dtw, w_proto]
        self._fusion_weights: tuple[float, float, float, float] = (0.30, 0.38, 0.14, 0.18)
        self._room_profile_loaded: bool = False

        # Rolling 40-frame buffers + calibration stats
        self._dop_l_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._dop_r_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._z_fast_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._guard_buf: deque[float] = deque(maxlen=WINDOW_FRAMES)
        self._room_mu: np.ndarray | None = None
        self._room_sigma: np.ndarray | None = None
        self._doppler_l_mu: float = 0.004
        self._doppler_r_mu: float = 0.004
        self._frame_tick: int = 0

        # Motion-burst event segmentation state machine
        self._burst_state: str = "idle_watch"  # "idle_watch" | "capturing_burst"
        self._burst_start_ts: float = 0.0
        self._burst_quiet_since: float | None = None
        self._hold_since: float | None = None
        self.min_burst_sec: float = 0.36
        self.quiet_tail_sec: float = 0.16
        self.max_burst_sec: float = 0.95
        self.static_hold_sec: float = 0.55

        # Inference caches
        self._fused_probs: np.ndarray = self._idle_vec()
        self._last_probs: dict[PingGesture, float] = _softmax(
            {g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES}
        )
        self._last_depth_cm: float | None = None
        self._last_embedding: np.ndarray | None = None
        self._last_traj6: np.ndarray | None = None
        self._last_infer_ms: float = 0.0
        self._motion_embeddings: deque[tuple[float, float, np.ndarray, np.ndarray | None]] = deque(maxlen=40)

        # Live Option B Stage-1 + Stage-2 adaptation state
        self._was_calibrating: bool = False
        self._cal_idle_embeddings: list[np.ndarray] = []
        self._adapted_shots: dict[PingGesture, int] = {g: 0 for g in PING_GESTURES}
        self._shot_sums: np.ndarray = np.zeros((len(PING_GESTURES), 128), dtype=np.float32)

        # Zero-flicker latch, confirmation & cooldown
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
                self._temperature = max(0.35, min(10.0, raw_temp))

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

        if self.hybrid_bundle_path is not None and self.hybrid_bundle_path.is_file():
            try:
                hb = np.load(self.hybrid_bundle_path, allow_pickle=False)
                if "rocket_seed" in hb.files:
                    r_seed = int(np.asarray(hb["rocket_seed"]).reshape(-1)[0])
                    self._rocket = MiniROCKETExtractor(seed=r_seed)
                if all(k in hb.files for k in ("rocket_mean", "rocket_std", "rocket_coef", "rocket_intercept")):
                    self._rocket_mean = np.asarray(hb["rocket_mean"], dtype=np.float32).reshape(-1)
                    self._rocket_std = np.maximum(
                        np.asarray(hb["rocket_std"], dtype=np.float32).reshape(-1), 1e-4
                    )
                    self._rocket_coef = np.asarray(hb["rocket_coef"], dtype=np.float32)
                    self._rocket_intercept = np.asarray(hb["rocket_intercept"], dtype=np.float32).reshape(-1)
                self._dtw_bank.load_arrays(hb, prefix="dtw", load_base=True, load_live=False)
                if "fusion_weights" in hb.files:
                    fw = np.asarray(hb["fusion_weights"], dtype=np.float32).reshape(-1)
                    if fw.size == 4:
                        self._fusion_weights = (float(fw[0]), float(fw[1]), float(fw[2]), float(fw[3]))
                if "temperature" in hb.files:
                    self._temperature = max(0.35, min(10.0, float(np.asarray(hb["temperature"]).reshape(-1)[0])))
                self._hybrid_available = self._rocket_coef is not None or self._dtw_bank.has_templates
                logger.info(
                    "Loaded Phase 6 hybrid bundle (%s) | rocket=%s | dtw=%s | weights=%s",
                    self.hybrid_bundle_path,
                    self._rocket_coef is not None,
                    self._dtw_bank.has_templates,
                    self._fusion_weights,
                )
            except Exception as exc:
                logger.warning("Failed to load hybrid bundle (%s): %s", self.hybrid_bundle_path, exc)
                self._hybrid_available = False

        self._available = True
        if self.live_room_profile_path is not None and self.live_room_profile_path.is_file():
            self.load_live_room_profile(self.live_room_profile_path)

    @property
    def available(self) -> bool:
        return self._available

    @property
    def hybrid_available(self) -> bool:
        return self._hybrid_available

    @property
    def room_profile_loaded(self) -> bool:
        return self._room_profile_loaded

    @property
    def burst_state(self) -> str:
        return self._burst_state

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

    def save_live_room_profile(self, path: str | Path | None = None) -> Path | None:
        dst = Path(path) if path is not None else self.live_room_profile_path
        if dst is None:
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "live_prototypes": self._prototypes.astype(np.float32),
            "shot_sums": self._shot_sums.astype(np.float32),
            "adapted_counts": np.asarray(
                [self._adapted_shots[g] for g in PING_GESTURES], dtype=np.int32
            ),
        }
        payload.update(self._dtw_bank.to_arrays(prefix="dtw"))
        np.savez_compressed(dst, **payload)
        self._room_profile_loaded = True
        return dst

    def load_live_room_profile(self, path: str | Path | None = None) -> bool:
        src = Path(path) if path is not None else self.live_room_profile_path
        if src is None or not src.is_file():
            return False
        try:
            data = np.load(src, allow_pickle=False)
            if "live_prototypes" in data.files:
                lp = np.asarray(data["live_prototypes"], dtype=np.float32)
                if lp.shape == self._prototypes.shape:
                    self._prototypes = lp
            if "shot_sums" in data.files:
                ss = np.asarray(data["shot_sums"], dtype=np.float32)
                if ss.shape == self._shot_sums.shape:
                    self._shot_sums = ss
            if "adapted_counts" in data.files:
                ac = np.asarray(data["adapted_counts"], dtype=np.int32).reshape(-1)
                if ac.size == len(PING_GESTURES):
                    self._adapted_shots = {g: int(ac[i]) for i, g in enumerate(PING_GESTURES)}
            self._dtw_bank.load_arrays(data, prefix="dtw", load_base=False, load_live=True)
            self._room_profile_loaded = self.adapted_shot_count > 0 or self._dtw_bank.live_count > 0
            return self._room_profile_loaded
        except Exception as exc:
            logger.warning("Failed to load live room profile (%s): %s", src, exc)
            return False

    def reset_pending_state(self) -> None:
        self._active_gesture = "idle"
        self._latch_until = -10.0
        self._cooldown_until = -10.0
        self._pending_gesture = "idle"
        self._pending_count = 0
        self._sustained_missing_since = None
        self._burst_state = "idle_watch"
        self._burst_quiet_since = None
        self._hold_since = None
        self._fused_probs = self._idle_vec()
        self._last_probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})

    def reset(self) -> None:
        self._dop_l_buf.clear()
        self._dop_r_buf.clear()
        self._z_fast_buf.clear()
        self._guard_buf.clear()
        self._motion_embeddings.clear()
        self._cal_idle_embeddings.clear()
        self._was_calibrating = False
        self._last_depth_cm = None
        self._last_embedding = None
        self._last_traj6 = None
        self._frame_tick = 0
        self.reset_pending_state()

    def reset_adaptation(self) -> None:
        self._prototypes = self._base_prototypes.copy()
        self._shot_sums.fill(0.0)
        self._adapted_shots = {g: 0 for g in PING_GESTURES}
        self._dtw_bank.reset_live()
        self._cal_idle_embeddings.clear()
        self._room_profile_loaded = False
        if self.live_room_profile_path is not None and self.live_room_profile_path.is_file():
            try:
                self.live_room_profile_path.unlink()
            except OSError:
                pass

    def _idle_result(self) -> ClassificationResult:
        probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})
        self._last_probs = probs
        return ClassificationResult("idle", 1.0, probs)

    def _build_window_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if len(self._dop_l_buf) == 0 or self._room_mu is None or self._room_sigma is None:
            return None
        dop_l = np.stack(list(self._dop_l_buf), axis=0)
        dop_r = np.stack(list(self._dop_r_buf), axis=0)
        z_fast = np.stack(list(self._z_fast_buf), axis=0)
        guard_arr = np.asarray(list(self._guard_buf), dtype=np.float32)
        return dop_l, dop_r, z_fast, guard_arr

    def _build_current_tensor(self) -> np.ndarray | None:
        arrays = self._build_window_arrays()
        if arrays is None or self._room_mu is None or self._room_sigma is None:
            return None
        dop_l, dop_r, z_fast, _ = arrays
        return build_5ch_tensor(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
            align_motion=True,
        )

    def _run_hybrid_inference(
        self, include_dtw: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float] | None:
        if not self._available or self._session is None:
            return None
        arrays = self._build_window_arrays()
        if arrays is None or self._room_mu is None or self._room_sigma is None:
            return None
        dop_l, dop_r, z_fast, guard_arr = arrays

        t0 = time.perf_counter()
        tensor = build_5ch_tensor(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
            align_motion=True,
        )
        batch = tensor[None, :, :, :].astype(np.float32, copy=False)
        outputs = self._session.run(self._output_names, {self._input_name: batch})  # type: ignore[attr-defined]
        raw_logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        emb = _l2_normalize(np.asarray(outputs[1], dtype=np.float32).reshape(-1))
        depth_cm = float(np.clip(np.asarray(outputs[2], dtype=np.float32).reshape(-1)[0], 10.0, 90.0))

        # MiniROCKET + DTW branch (runs in pure NumPy < 2 ms)
        traj_12 = extract_12ch_trajectory(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
            guard_ratio=guard_arr,
            align_motion=True,
        )
        traj_6 = extract_6ch_dtw_trajectory(traj_12)

        scaled_onnx = raw_logits / self._temperature
        proto_logits = (emb @ self._prototypes.T) * self.proto_scale if self._has_bundle else scaled_onnx

        if self._hybrid_available:
            w_o, w_r, w_d, w_p = self._fusion_weights
            # When live Viva Room Lock shots are present, give DTW + Prototypes extra priority
            if self._dtw_bank.live_count > 0 or self.adapted_shot_count > 0:
                w_o, w_r, w_d, w_p = (0.18, 0.24, 0.30, 0.28)
            blended = w_o * scaled_onnx + w_p * proto_logits
            if (
                self._rocket_coef is not None
                and self._rocket_intercept is not None
                and self._rocket_mean is not None
                and self._rocket_std is not None
            ):
                rf = self._rocket.transform_one(traj_12)
                if rf.size == self._rocket_mean.size:
                    rf_n = (rf - self._rocket_mean) / self._rocket_std
                    r_logits = (rf_n @ self._rocket_coef.T + self._rocket_intercept).astype(np.float32)
                    blended = blended + w_r * r_logits
            if include_dtw and self._dtw_bank.has_templates:
                d_logits = self._dtw_bank.predict_logits(traj_6)
                blended = blended + w_d * d_logits
            elif not include_dtw and self._dtw_bank.has_templates:
                # Re-normalize remaining weights cleanly when skipping DTW during calm idle
                rem = max(1e-6, w_o + w_r + w_p)
                blended = blended / rem
            probs = _np_softmax(blended.astype(np.float32))
        else:
            if not self._has_bundle:
                probs = _np_softmax(scaled_onnx)
            elif self._ridge_coef is not None and self._ridge_intercept is not None:
                ridge_logits = (emb @ self._ridge_coef.T + self._ridge_intercept) * 2.5
                blended = (
                    self.base_weight * scaled_onnx
                    + self.proto_weight * proto_logits
                    + self.ridge_weight * ridge_logits
                )
                probs = _np_softmax(blended.astype(np.float32))
            else:
                probs = _np_softmax((0.55 * scaled_onnx + 0.45 * proto_logits).astype(np.float32))

        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(emb)) and np.isfinite(depth_cm)):
            return None
        return probs, emb, traj_6, depth_cm

    def _finalize_stage1_idle_adaptation(self) -> None:
        if not self._has_bundle or not self._cal_idle_embeddings:
            self._cal_idle_embeddings.clear()
            return
        centroid = _l2_normalize(np.mean(np.stack(self._cal_idle_embeddings, axis=0), axis=0))
        base_idle = self._base_prototypes[_IDLE_IDX]
        self._prototypes[_IDLE_IDX] = _l2_normalize(
            (1.0 - self.idle_stage1_blend) * base_idle + self.idle_stage1_blend * centroid
        )
        self._cal_idle_embeddings.clear()

    def push_frame(
        self,
        frame: SonarFrame,
        room_mu: np.ndarray,
        room_sigma: np.ndarray,
        doppler_l_mu: float,
        doppler_r_mu: float,
    ) -> None:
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
        self._guard_buf.append(float(frame.ultrasonic_guard_ratio))
        self._frame_tick += 1

        if frame.calibrating:
            self._was_calibrating = True
            if (
                self._available
                and frame.calibration_progress >= 0.70
                and len(self._dop_l_buf) >= 10
                and (self._frame_tick % self.infer_every_n == 0)
            ):
                out = self._run_hybrid_inference(include_dtw=False)
                if out is not None:
                    _, emb, _, _ = out
                    self._cal_idle_embeddings.append(emb)
                    self._last_embedding = emb
        elif self._was_calibrating:
            self._was_calibrating = False
            self._finalize_stage1_idle_adaptation()
            self.reset_pending_state()

    def record_support_shot(self, gesture: str, now: float | None = None) -> bool:
        """Stage-2 live 1-shot prototype + DTW trajectory update (auto-persists to disk)."""
        if not self._available or not self._has_bundle:
            return False
        if gesture not in _GESTURE_TO_IDX:
            return False
        g: PingGesture = gesture  # type: ignore[assignment]
        idx = _GESTURE_TO_IDX[g]

        emb: np.ndarray | None = None
        traj6: np.ndarray | None = None
        if g != "idle" and self._motion_embeddings:
            ref_ts = now if now is not None else self._motion_embeddings[-1][0]
            recent = [item for item in self._motion_embeddings if ref_ts - item[0] <= 1.6]
            if recent:
                _, _, emb, traj6 = max(recent, key=lambda item: item[1])
        if emb is None:
            emb = self._last_embedding
            traj6 = self._last_traj6
        if emb is None:
            out = self._run_hybrid_inference()
            if out is not None:
                _, emb, traj6, _ = out
                self._last_embedding = emb
                self._last_traj6 = traj6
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
        if traj6 is not None:
            self._dtw_bank.add_live_template(g, traj6)
        if self.persist_live_profile and self.live_room_profile_path is not None:
            self.save_live_room_profile(self.live_room_profile_path)
        return True

    def update(
        self,
        sample: KinematicSample,
        profile: EnvironmentProfile | None = None,
        chassis_veto: bool = False,
        als_hold_assist: bool = False,
    ) -> ClassificationResult:
        prof = profile or ENVIRONMENT_PROFILES["balanced"]
        now = sample.timestamp

        if sample.calibrating or not sample.present:
            self.reset_pending_state()
            return self._idle_result()

        # Optional MacBook IMU Hard-Negative Veto (crushes typing/desk-knock false positives)
        if chassis_veto:
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            self._burst_state = "idle_watch"
            self._burst_quiet_since = None
            self._hold_since = None
            return self._idle_result()

        if sample.noise_gated:
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(self._last_probs[self._active_gesture]),
                class_probabilities=dict(self._last_probs),
            )

        if not self._available or len(self._dop_l_buf) < WINDOW_FRAMES:
            return self._idle_result()

        # Motion-burst event segmentation (prevents wave / double_tap from cutting off early as push)
        motion_active = sample.doppler_ratio >= prof.doppler_ratio_thresh * 0.85
        classify_now = False
        if self._burst_state == "idle_watch":
            if motion_active:
                self._burst_state = "capturing_burst"
                self._burst_start_ts = now
                self._burst_quiet_since = None
                self._hold_since = None
        else:
            elapsed = now - self._burst_start_ts
            if motion_active:
                self._burst_quiet_since = None
                if elapsed >= self.max_burst_sec:
                    classify_now = True
                    self._burst_state = "idle_watch"
            else:
                if self._burst_quiet_since is None:
                    self._burst_quiet_since = now
                if elapsed >= self.min_burst_sec and (now - self._burst_quiet_since) >= self.quiet_tail_sec:
                    classify_now = True
                    self._burst_state = "idle_watch"
                    self._burst_quiet_since = None

        # Run full hybrid (ONNX + MiniROCKET + DTW) on active motion / burst end;
        # throttle idle heartbeat to 6.25 Hz without DTW so live CoreAudio p95 stays << 10 ms.
        need_full = classify_now or motion_active
        should_infer = classify_now or (
            (self._frame_tick % self.infer_every_n == 0)
            if motion_active
            else (self._frame_tick % max(8, self.infer_every_n * 4) == 0)
        )
        if should_infer:
            out = self._run_hybrid_inference(include_dtw=need_full)
            if out is not None:
                inst_probs, emb, traj6, depth_cm = out
                self._last_embedding = emb
                self._last_traj6 = traj6
                self._last_depth_cm = depth_cm
                motion_score = max(sample.doppler_ratio, sample.energy_z)
                self._motion_embeddings.append((now, motion_score, emb, traj6))

                alpha = 0.72 if classify_now else self.fusion_alpha
                fused = alpha * inst_probs + (1.0 - alpha) * self._fused_probs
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

        # 3. Sustained gesture stays active while evidence continues (~400 ms release)
        if self._active_gesture in SUSTAINED_GESTURES:
            keep_hold = self._active_gesture == "hold" and (als_hold_assist or sample.fmcw_locked)
            if (best_gesture == self._active_gesture and sample.hand_locked) or keep_hold:
                self._sustained_missing_since = None
                return ClassificationResult(
                    gesture=self._active_gesture,
                    confidence=max(float(probs[self._active_gesture]), 0.78 if keep_hold else 0.0),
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

        # 5. Static HOLD path (ALS shadow >= 450 ms OR calm FMCW hand prominence >= 550 ms)
        if not motion_active:
            if als_hold_assist:
                self._active_gesture = "hold"
                self._latch_until = now + (prof.latch_ms / 1000.0)
                hold_probs = dict(probs)
                hold_probs["hold"] = max(hold_probs["hold"], 0.85)
                s = sum(hold_probs.values()) or 1.0
                hold_probs = {g: v / s for g, v in hold_probs.items()}
                return ClassificationResult("hold", hold_probs["hold"], hold_probs)
            if sample.fmcw_locked and sample.hand_cm is not None and 15.0 <= sample.hand_cm <= 55.0:
                if self._hold_since is None:
                    self._hold_since = now
                elif now - self._hold_since >= self.static_hold_sec:
                    self._active_gesture = "hold"
                    self._latch_until = now + (prof.latch_ms / 1000.0)
                    self._hold_since = None
                    return ClassificationResult("hold", max(best_conf, 0.78), probs)
            else:
                self._hold_since = None
        else:
            self._hold_since = None

        # 6. Burst-gated hybrid gesture trigger
        energy_ok = sample.hand_locked or motion_active
        if best_gesture != "idle" and energy_ok and best_conf >= prof.min_confidence:
            if best_gesture == self._pending_gesture:
                self._pending_count += 1
            else:
                self._pending_gesture = best_gesture
                self._pending_count = 1
            needed = 1 if classify_now else prof.min_confirm_frames
            if self._pending_count >= needed:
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
