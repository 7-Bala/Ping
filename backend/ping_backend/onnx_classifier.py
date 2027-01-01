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
from .features import WINDOW_FRAMES, build_5ch_tensor, center_burst_on_peak
from .rocket_dtw import (
    PHYSICS_FEATURE_VERSION,
    DTWTemplateBank,
    MiniROCKETExtractor,
    compute_room_match_logits,
    extract_6ch_dtw_trajectory,
    extract_12ch_trajectory,
    extract_room_signature,
    extract_v2_physics_features,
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

        # Phase 6 / 8 MiniROCKET + DTW + v2 Physics + Stage-1 Active gate hybrid components
        self._rocket = MiniROCKETExtractor()
        self._rocket_mean: np.ndarray | None = None
        self._rocket_std: np.ndarray | None = None
        self._rocket_coef: np.ndarray | None = None
        self._rocket_intercept: np.ndarray | None = None
        self._phys_mean: np.ndarray | None = None
        self._phys_std: np.ndarray | None = None
        self._phys_coef: np.ndarray | None = None
        self._phys_intercept: np.ndarray | None = None
        self._gate_mean: np.ndarray | None = None
        self._gate_std: np.ndarray | None = None
        self._gate_coef: np.ndarray | None = None
        self._gate_intercept: float = 0.0
        self._bundle_engine_version: str = "phase5_legacy"
        self._dtw_bank = DTWTemplateBank(band=4, temperature=0.45)
        self._hybrid_available: bool = False
        # Phase 9 OOF conformal abstention cutoffs per class (None when bundle lacks them)
        self._conformal_thresholds: np.ndarray | None = None
        # Phase 9 in-memory ring of last 5 classified / near-miss live bursts for `✓/✕` feedback
        self._recent_bursts: deque[dict[str, Any]] = deque(maxlen=5)
        self._burst_seq: int = 0
        self._last_burst_id: str | None = None
        self._last_burst_confidence: float = 0.0
        # Fusion weights: [w_onnx, w_rocket, w_dtw, w_proto, w_phys]
        self._fusion_weights: tuple[float, float, float, float, float] = (0.18, 0.24, 0.08, 0.10, 0.40)
        self._fusion_mode: str = "logit"  # "logprob" (Phase 10.1+) | "logit" (legacy)
        self._fusion_temp: float = 1.0
        self._preserve_idle = False
        self._room_profile_loaded: bool = False
        self._hold_phys_streak: int = 0

        # Rolling 40-frame buffers + calibration stats
        self._dop_l_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._dop_r_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._z_fast_buf: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
        self._guard_buf: deque[float] = deque(maxlen=WINDOW_FRAMES)
        self._room_mu: np.ndarray | None = None
        self._room_sigma: np.ndarray | None = None
        self._doppler_l_mu: float = 0.004
        self._doppler_r_mu: float = 0.004
        self._shoulder_hist: deque[np.ndarray] = deque(maxlen=150)
        self._last_shoulder_ratio: float = 1.0
        self._frame_tick: int = 0

        # Phase 6.5 rolling 2.5 s (100-frame) history for peak-burst Viva Room Lock extraction
        self._hist_len: int = 100
        self._hist_dop_l: deque[np.ndarray] = deque(maxlen=self._hist_len)
        self._hist_dop_r: deque[np.ndarray] = deque(maxlen=self._hist_len)
        self._hist_z_fast: deque[np.ndarray] = deque(maxlen=self._hist_len)
        self._hist_guard: deque[float] = deque(maxlen=self._hist_len)
        self._hist_dop_ratio: deque[float] = deque(maxlen=self._hist_len)
        self._hist_ts: deque[float] = deque(maxlen=self._hist_len)

        # Phase 6.5 live room-first 72-d kinematic templates & idle baseline
        self._live_kin_templates: dict[PingGesture, list[np.ndarray]] = {g: [] for g in PING_GESTURES}
        self._idle_kin_baseline: np.ndarray | None = None
        self._cal_idle_kins: list[np.ndarray] = []
        self._last_kin_72: np.ndarray | None = None
        self._last_shot_peak_ratio: float = 0.0
        self._live_domain_shift: float = 0.0
        self._gate_status: str = "Ready"
        self._last_motion_active: bool = False
        self._burst_near_evidence = False

        # Motion-burst event segmentation state machine
        self._burst_state: str = "idle_watch"  # "idle_watch" | "capturing_burst"
        self._burst_start_ts: float = 0.0
        self._burst_quiet_since: float | None = None
        self._hold_since: float | None = None
        self.min_burst_sec: float = 0.28
        self.quiet_tail_sec: float = 0.16
        self.max_burst_sec: float = 1.15
        self.static_hold_sec: float = 0.65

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
                if "engine_version" in hb.files:
                    self._bundle_engine_version = str(np.asarray(hb["engine_version"]).reshape(-1)[0])
                if "physics_feature_version" in hb.files:
                    bv = str(np.asarray(hb["physics_feature_version"]).reshape(-1)[0])
                    if bv != PHYSICS_FEATURE_VERSION:
                        logger.warning(
                            "Physics feature version mismatch: bundle=%s runtime=%s (disabling old phys head)",
                            bv,
                            PHYSICS_FEATURE_VERSION,
                        )
                        self._phys_coef = None
                if all(k in hb.files for k in ("rocket_mean", "rocket_std", "rocket_coef", "rocket_intercept")):
                    self._rocket_mean = np.asarray(hb["rocket_mean"], dtype=np.float32).reshape(-1)
                    self._rocket_std = np.maximum(
                        np.asarray(hb["rocket_std"], dtype=np.float32).reshape(-1), 1e-4
                    )
                    self._rocket_coef = np.asarray(hb["rocket_coef"], dtype=np.float32)
                    self._rocket_intercept = np.asarray(hb["rocket_intercept"], dtype=np.float32).reshape(-1)
                if all(k in hb.files for k in ("phys_mean", "phys_std", "phys_coef", "phys_intercept")):
                    self._phys_mean = np.asarray(hb["phys_mean"], dtype=np.float32).reshape(-1)
                    self._phys_std = np.maximum(
                        np.asarray(hb["phys_std"], dtype=np.float32).reshape(-1), 1e-4
                    )
                    self._phys_coef = np.asarray(hb["phys_coef"], dtype=np.float32)
                    self._phys_intercept = np.asarray(hb["phys_intercept"], dtype=np.float32).reshape(-1)
                if all(k in hb.files for k in ("gate_mean", "gate_std", "gate_coef", "gate_intercept")):
                    self._gate_mean = np.asarray(hb["gate_mean"], dtype=np.float32).reshape(-1)
                    self._gate_std = np.maximum(
                        np.asarray(hb["gate_std"], dtype=np.float32).reshape(-1), 1e-4
                    )
                    self._gate_coef = np.asarray(hb["gate_coef"], dtype=np.float32).reshape(-1)
                    self._gate_intercept = float(np.asarray(hb["gate_intercept"]).reshape(-1)[0])
                self._dtw_bank.load_arrays(hb, prefix="dtw", load_base=True, load_live=False)
                if "fusion_weights" in hb.files:
                    fw = np.asarray(hb["fusion_weights"], dtype=np.float32).reshape(-1)
                    if fw.size == 5:
                        self._fusion_weights = tuple(float(v) for v in fw)  # type: ignore[assignment]
                    elif fw.size == 4:
                        self._fusion_weights = (float(fw[0]), float(fw[1]), float(fw[2]), float(fw[3]), 0.0)
                if "fusion_mode" in hb.files:
                    fm_raw = str(np.asarray(hb["fusion_mode"]).reshape(-1)[0]).strip().lower()
                    if fm_raw in ("logprob", "logit"):
                        self._fusion_mode = fm_raw
                self._preserve_idle = "preserve_idle" in hb.files and bool(hb["preserve_idle"].item())
                if "fusion_temp" in hb.files:
                    self._fusion_temp = max(0.35, min(2.5, float(np.asarray(hb["fusion_temp"]).reshape(-1)[0])))
                if "temperature" in hb.files:
                    self._temperature = max(0.35, min(10.0, float(np.asarray(hb["temperature"]).reshape(-1)[0])))
                if "conformal_thresholds" in hb.files:
                    ct = np.asarray(hb["conformal_thresholds"], dtype=np.float32).reshape(-1)
                    if ct.size == len(PING_GESTURES) and np.all(np.isfinite(ct)):
                        self._conformal_thresholds = np.clip(ct, 0.0, 0.99).astype(np.float32)
                self._hybrid_available = (
                    self._rocket_coef is not None
                    or self._phys_coef is not None
                    or self._dtw_bank.has_templates
                )
                logger.info(
                    "Loaded Phase 6/8 hybrid bundle (%s) | eng=%s | rocket=%s | phys=%s | dtw=%s | weights=%s",
                    self.hybrid_bundle_path,
                    self._bundle_engine_version,
                    self._rocket_coef is not None,
                    self._phys_coef is not None,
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
    def bundle_engine_version(self) -> str:
        return self._bundle_engine_version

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

    @property
    def gate_status(self) -> str:
        return self._gate_status

    @property
    def last_shot_peak_ratio(self) -> float:
        return round(float(self._last_shot_peak_ratio), 2)

    @property
    def conformal_thresholds(self) -> np.ndarray | None:
        return None if self._conformal_thresholds is None else self._conformal_thresholds.copy()

    @property
    def last_burst_id(self) -> str | None:
        return self._last_burst_id

    @property
    def last_burst_confidence(self) -> float:
        return round(float(self._last_burst_confidence), 4)

    def _record_live_burst(
        self,
        predicted_label: PingGesture,
        confidence: float,
        probabilities: dict[PingGesture, float],
        env_tier: str,
        abstained: bool = False,
        use_tail: bool = False,
    ) -> str | None:
        if len(self._dop_l_buf) < WINDOW_FRAMES or self._room_mu is None or self._room_sigma is None:
            return None
        dop_l = np.stack(list(self._dop_l_buf), axis=0).astype(np.float32)
        dop_r = np.stack(list(self._dop_r_buf), axis=0).astype(np.float32)
        z_fast = np.stack(list(self._z_fast_buf), axis=0).astype(np.complex64)
        guard_arr = np.asarray(list(self._guard_buf), dtype=np.float32)
        if not use_tail and predicted_label != "hold":
            dop_l, dop_r, z_fast, _ = center_burst_on_peak(
                dop_l, dop_r, z_fast, self._doppler_l_mu, self._doppler_r_mu
            )
        self._burst_seq += 1
        burst_id = f"b{int(time.time() * 1000)}_{self._burst_seq}"
        entry: dict[str, Any] = {
            "burstId": burst_id,
            "timestampMs": int(time.time() * 1000),
            "predictedLabel": str(predicted_label),
            "confidence": float(confidence),
            "probabilities": {g: float(probabilities[g]) for g in PING_GESTURES},
            "envTier": str(env_tier),
            "abstained": bool(abstained),
            "doppler_l": dop_l.copy(),
            "doppler_r": dop_r.copy(),
            "complex_fast": z_fast.copy(),
            "guard_ratio": guard_arr.copy(),
            "room_mu": self._room_mu.copy(),
            "room_sigma": self._room_sigma.copy(),
            "doppler_l_mu": float(self._doppler_l_mu),
            "doppler_r_mu": float(self._doppler_r_mu),
        }
        self._recent_bursts.append(entry)
        self._last_burst_id = burst_id
        self._last_burst_confidence = float(confidence)
        return burst_id

    def get_burst(self, burst_id: str | None = None) -> dict[str, Any] | None:
        if not self._recent_bursts:
            return None
        if burst_id:
            for item in reversed(self._recent_bursts):
                if item["burstId"] == burst_id:
                    return item
        return self._recent_bursts[-1]

    def snapshot_latest_window(self, env_tier: str = "balanced") -> dict[str, Any] | None:
        """Captures the latest 40-frame rolling window for `Missed Gesture` feedback."""
        if len(self._dop_l_buf) < WINDOW_FRAMES or self._room_mu is None or self._room_sigma is None:
            return None
        self._burst_seq += 1
        burst_id = f"m{int(time.time() * 1000)}_{self._burst_seq}"
        return {
            "burstId": burst_id,
            "timestampMs": int(time.time() * 1000),
            "predictedLabel": str(self._active_gesture),
            "confidence": float(self._last_probs.get(self._active_gesture, 0.0)),
            "probabilities": {g: float(self._last_probs.get(g, 0.0)) for g in PING_GESTURES},
            "envTier": str(env_tier),
            "abstained": False,
            "doppler_l": np.stack(list(self._dop_l_buf), axis=0).astype(np.float32),
            "doppler_r": np.stack(list(self._dop_r_buf), axis=0).astype(np.float32),
            "complex_fast": np.stack(list(self._z_fast_buf), axis=0).astype(np.complex64),
            "guard_ratio": np.asarray(list(self._guard_buf), dtype=np.float32),
            "room_mu": self._room_mu.copy(),
            "room_sigma": self._room_sigma.copy(),
            "doppler_l_mu": float(self._doppler_l_mu),
            "doppler_r_mu": float(self._doppler_r_mu),
        }

    @property
    def locked_gesture_count(self) -> int:
        return sum(
            1
            for g in PING_GESTURES
            if g != "idle"
            and (self._dtw_bank.live_templates.get(g) or self._live_kin_templates.get(g))
        )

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
            "domain_shift": np.asarray([self._live_domain_shift], dtype=np.float32),
        }
        if self._idle_kin_baseline is not None:
            payload["idle_kin_baseline"] = self._idle_kin_baseline.astype(np.float32)
        for ci, g in enumerate(PING_GESTURES):
            k_list = self._live_kin_templates.get(g, [])
            if k_list:
                payload[f"kin_live_{ci}"] = np.stack(k_list, axis=0).astype(np.float32)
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
            if "domain_shift" in data.files:
                self._live_domain_shift = float(np.asarray(data["domain_shift"]).reshape(-1)[0])
            if "idle_kin_baseline" in data.files:
                ik = np.asarray(data["idle_kin_baseline"], dtype=np.float32).reshape(-1)
                if ik.size in (18, 72, 168):
                    self._idle_kin_baseline = ik
            self._live_kin_templates = {g: [] for g in PING_GESTURES}
            for ci, g in enumerate(PING_GESTURES):
                kk = f"kin_live_{ci}"
                if kk in data.files:
                    arr = np.asarray(data[kk], dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] in (18, 72, 168):
                        self._live_kin_templates[g] = [arr[r].copy() for r in range(arr.shape[0])]
            self._dtw_bank.load_arrays(data, prefix="dtw", load_base=False, load_live=True)
            self._room_profile_loaded = (
                self.adapted_shot_count > 0
                or self._dtw_bank.live_count > 0
                or any(self._live_kin_templates.values())
            )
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
        self._hold_phys_streak = 0
        self._fused_probs = self._idle_vec()
        self._last_probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})

    def reset(self) -> None:
        self._dop_l_buf.clear()
        self._dop_r_buf.clear()
        self._z_fast_buf.clear()
        self._guard_buf.clear()
        self._hist_dop_l.clear()
        self._hist_dop_r.clear()
        self._hist_z_fast.clear()
        self._hist_guard.clear()
        self._hist_dop_ratio.clear()
        self._hist_ts.clear()
        self._motion_embeddings.clear()
        self._cal_idle_embeddings.clear()
        self._cal_idle_kins.clear()
        self._was_calibrating = False
        self._last_depth_cm = None
        self._last_embedding = None
        self._last_traj6 = None
        self._last_kin_72 = None
        self._frame_tick = 0
        self._gate_status = "Ready"
        self.reset_pending_state()

    def reset_adaptation(self) -> None:
        self._prototypes = self._base_prototypes.copy()
        self._shot_sums.fill(0.0)
        self._adapted_shots = {g: 0 for g in PING_GESTURES}
        self._dtw_bank.reset_live()
        self._live_kin_templates = {g: [] for g in PING_GESTURES}
        self._idle_kin_baseline = None
        self._cal_idle_embeddings.clear()
        self._cal_idle_kins.clear()
        self._last_shot_peak_ratio = 0.0
        self._live_domain_shift = 0.0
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

    def _feature_guard(self, raw: np.ndarray) -> np.ndarray | None:
        # Log-probability bundles were trained using the Doppler proxy
        # (None). Keep the raw guard for noise gating and burst telemetry.
        return None if self._fusion_mode == "logprob" else raw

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
        # Unified peak-centering framing matching offline training (`phase6_eval.py`) & `sync-room-lock`
        dl_al, dr_al, zf_al, _ = center_burst_on_peak(
            dop_l, dop_r, z_fast, self._doppler_l_mu, self._doppler_r_mu
        )
        tensor = build_5ch_tensor(
            doppler_l=dl_al,
            doppler_r=dr_al,
            complex_fast=zf_al,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
            align_motion=False,
        )
        batch = tensor[None, :, :, :].astype(np.float32, copy=False)
        outputs = self._session.run(self._output_names, {self._input_name: batch})  # type: ignore[attr-defined]
        raw_logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        emb = _l2_normalize(np.asarray(outputs[1], dtype=np.float32).reshape(-1))
        depth_cm = float(np.clip(np.asarray(outputs[2], dtype=np.float32).reshape(-1)[0], 10.0, 90.0))

        # MiniROCKET + DTW + v2 Physics branch (runs identically to `phase6_eval.py` in pure NumPy)
        traj_12 = extract_12ch_trajectory(
            doppler_l=dl_al,
            doppler_r=dr_al,
            complex_fast=zf_al,
            room_mu=self._room_mu,
            room_sigma=self._room_sigma,
            doppler_l_mu=self._doppler_l_mu,
            doppler_r_mu=self._doppler_r_mu,
            guard_ratio=self._feature_guard(guard_arr),
            align_motion=False,
        )
        traj_6 = extract_6ch_dtw_trajectory(traj_12)
        kin_sig = extract_room_signature(traj_12)
        self._last_kin_72 = kin_sig

        scaled_onnx = raw_logits / self._temperature
        proto_logits = (emb @ self._prototypes.T) * self.proto_scale if self._has_bundle else scaled_onnx

        if self._hybrid_available:
            w_o, w_r, w_d, w_p, w_ph = self._fusion_weights

            def _unit_scale(z: np.ndarray) -> np.ndarray:
                return (z / (float(np.std(z)) + 1e-6)).astype(np.float32)

            def _log_prob(z: np.ndarray) -> np.ndarray:
                p = _np_softmax(z.astype(np.float32))
                return np.log(np.maximum(p, 1e-6)).astype(np.float32)

            use_lp = self._fusion_mode == "logprob"
            _enc = _log_prob if use_lp else _unit_scale
            w_sum = w_o + w_p
            base_blended = w_o * _enc(scaled_onnx) + w_p * _enc(proto_logits)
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
                    base_blended = base_blended + w_r * _enc(r_logits)
                    w_sum += w_r

            p_active_gate = 1.0
            if (
                w_ph > 0.0
                and self._phys_coef is not None
                and self._phys_intercept is not None
                and self._phys_mean is not None
                and self._phys_std is not None
            ):
                pv = extract_v2_physics_features(
                    dl_al, dr_al, zf_al, self._doppler_l_mu, self._doppler_r_mu,
                    guard_ratio=self._feature_guard(guard_arr), align_motion=False,
                )
                if pv.size == self._phys_mean.size:
                    pv_n = np.clip((pv - self._phys_mean) / self._phys_std, -5.0, 5.0)
                    ph_logits = (pv_n @ self._phys_coef.T + self._phys_intercept).astype(np.float32)
                    base_blended = base_blended + w_ph * _enc(ph_logits)
                    w_sum += w_ph
                if (
                    self._gate_coef is not None
                    and self._gate_mean is not None
                    and self._gate_std is not None
                    and pv.size == self._gate_mean.size
                ):
                    gv_n = (pv - self._gate_mean) / self._gate_std
                    g_logit = float(np.dot(gv_n, self._gate_coef) + self._gate_intercept)
                    g_logit = max(-18.0, min(18.0, g_logit))
                    p_active_gate = 1.0 / (1.0 + float(np.exp(-g_logit)))

            if include_dtw and self._dtw_bank.has_templates:
                d_logits = self._dtw_bank.predict_logits(traj_6)
                base_blended = base_blended + w_d * _enc(d_logits)
                w_sum += w_d
            elif use_lp and w_sum > 1e-6:
                base_blended = base_blended / w_sum
            elif not include_dtw and self._dtw_bank.has_templates:
                rem = max(1e-6, w_o + w_r + w_p + w_ph)
                base_blended = base_blended / rem

            # Scale fused log-probs / logits cleanly to calibrated probability sharpness
            if use_lp:
                if w_sum > 1e-6 and include_dtw and self._dtw_bank.has_templates:
                    base_blended = base_blended / w_sum
                base_scaled = (base_blended / max(0.35, self._fusion_temp)).astype(np.float32)
            else:
                base_scaled = (base_blended * 2.4).astype(np.float32)

            # Phase 8 balanced room-lock weighting:
            # When the base bundle is already a trained `phase6_100hz` model, cap live room-lock
            # fusion at 0.35 so 2-shot room profiles refine (never clobber!) the trained ensemble.
            has_live_shots = (
                self._dtw_bank.live_count > 0 or any(self._live_kin_templates.values())
            )
            if has_live_shots and include_dtw:
                room_logits, locked_n = compute_room_match_logits(
                    traj_6=traj_6,
                    kin_vec=kin_sig,
                    dtw_bank=self._dtw_bank,
                    live_kin_templates=self._live_kin_templates,
                    idle_kin_baseline=self._idle_kin_baseline,
                    motion_active=self._last_motion_active,
                )
                if self._bundle_engine_version == "phase6_100hz" and self._live_domain_shift <= 2.2:
                    room_w = min(0.35, 0.12 + 0.23 * (float(locked_n) / 7.0))
                else:
                    room_w = min(0.88, 0.35 + 0.53 * (float(locked_n) / 7.0))
                blended = room_w * room_logits + (1.0 - room_w) * base_scaled
            else:
                blended = base_scaled

            # Stage-1 Active-vs-Idle/Hard-Neg gate boost (suppresses chatter/idle false flips)
            if self._gate_coef is not None and not has_live_shots:
                probs_raw = _np_softmax(blended.astype(np.float32))
                act_sum = float(np.sum(probs_raw[1:]))
                if act_sum > 1e-6:
                    if self._preserve_idle:
                        p_active_gate = min(p_active_gate, act_sum)
                    # Clean Stage-1 posterior: P(idle)=1-P(act), P(g|act)=P_raw(g)/act_sum
                    probs = np.empty_like(probs_raw)
                    probs[_IDLE_IDX] = 1.0 - p_active_gate
                    probs[1:] = p_active_gate * (probs_raw[1:] / act_sum)
                else:
                    probs = probs_raw
            else:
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

    def _run_idle_physics_heartbeat(self) -> np.ndarray | None:
        """Ultra-light (< 0.4 ms) calm-air heartbeat using Physics v2 + Stage-1 Active Gate.

        Avoids waking full 3-seed ONNX + MiniROCKET on empty room frames so live CoreAudio
        stays cleanly `< 10 ms` p95 even when macOS schedules the loop onto an E-core.
        """
        if (
            self._phys_coef is None
            or self._phys_intercept is None
            or self._phys_mean is None
            or self._phys_std is None
            or self._room_mu is None
            or self._room_sigma is None
            or len(self._dop_l_buf) < WINDOW_FRAMES
        ):
            return None
        dop_l = np.stack(list(self._dop_l_buf), axis=0)
        dop_r = np.stack(list(self._dop_r_buf), axis=0)
        z_fast = np.stack(list(self._z_fast_buf), axis=0)
        guard_arr = np.asarray(list(self._guard_buf), dtype=np.float32)
        pv = extract_v2_physics_features(
            dop_l, dop_r, z_fast, self._doppler_l_mu, self._doppler_r_mu,
            guard_ratio=self._feature_guard(guard_arr), align_motion=False,
        )
        if pv.size != self._phys_mean.size:
            return None
        pv_n = np.clip((pv - self._phys_mean) / self._phys_std, -5.0, 5.0)
        ph_logits = (pv_n @ self._phys_coef.T + self._phys_intercept).astype(np.float32)
        ph_scaled = (ph_logits / (float(np.std(ph_logits)) + 1e-6)) * 2.4
        probs = _np_softmax(ph_scaled.astype(np.float32))
        if (
            self._gate_coef is not None
            and self._gate_mean is not None
            and self._gate_std is not None
            and pv.size == self._gate_mean.size
        ):
            gv_n = (pv - self._gate_mean) / self._gate_std
            g_logit = max(-18.0, min(18.0, float(np.dot(gv_n, self._gate_coef) + self._gate_intercept)))
            p_act = 1.0 / (1.0 + float(np.exp(-g_logit)))
            act_sum = float(np.sum(probs[1:]))
            if act_sum > 1e-6:
                gated = np.empty_like(probs)
                gated[_IDLE_IDX] = 1.0 - p_act
                gated[1:] = p_act * (probs[1:] / act_sum)
                probs = gated
        return probs if np.all(np.isfinite(probs)) else None

    def _finalize_stage1_idle_adaptation(self) -> None:
        if self._cal_idle_kins:
            self._idle_kin_baseline = np.mean(
                np.stack(self._cal_idle_kins, axis=0), axis=0
            ).astype(np.float32)
            self._cal_idle_kins.clear()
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

        dl_f = np.asarray(frame.doppler_spec_l, dtype=np.float32)
        dr_f = np.asarray(frame.doppler_spec_r, dtype=np.float32)
        zf_f = np.asarray(frame.z_fast, dtype=np.complex64)
        gr_f = float(frame.ultrasonic_guard_ratio)
        self._dop_l_buf.append(dl_f)
        self._dop_r_buf.append(dr_f)
        self._z_fast_buf.append(zf_f)
        self._guard_buf.append(gr_f)

        # Phase 9.2 carrier-skirt-subtracted shoulder energy (bins 13..14, 17..18 — zero extra FFT!)
        # Subtracts static speaker leak per bin so smooth Orbit/Wave motion rises clearly above idle.
        if dl_f.size >= 19 and dr_f.size >= 19:
            sh_idx = [13, 14, 17, 18]
            sh_vec = np.concatenate([dl_f[sh_idx], dr_f[sh_idx]]).astype(np.float32)
            if len(self._shoulder_hist) >= 20:
                hist_arr = np.stack(list(self._shoulder_hist), axis=0)
                sh_med = np.median(hist_arr, axis=0)
                sh_mad = 1.4826 * np.median(np.abs(hist_arr - sh_med), axis=0)
                sh_dev = np.maximum(0.0, sh_vec - sh_med)
                sh_floor = np.maximum(sh_mad * 3.0, 2.5e-4)
                self._last_shoulder_ratio = float(np.mean(sh_dev / sh_floor))
            else:
                self._last_shoulder_ratio = 1.0
            if frame.calibrating or not self._last_motion_active:
                self._shoulder_hist.append(sh_vec)
        # Keep 2.5 s (100-frame) history for accurate peak-burst Viva Room Lock shot capture
        self._hist_dop_l.append(dl_f)
        self._hist_dop_r.append(dr_f)
        self._hist_z_fast.append(zf_f)
        self._hist_guard.append(gr_f)
        self._hist_dop_ratio.append(float(frame.doppler_ratio))
        self._hist_ts.append(float(frame.timestamp))
        self._frame_tick += 1

        if frame.calibrating:
            self._was_calibrating = True
            self._gate_status = "Calibrating"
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
                    if self._last_kin_72 is not None:
                        self._cal_idle_kins.append(self._last_kin_72.copy())
        elif self._was_calibrating:
            self._was_calibrating = False
            self._finalize_stage1_idle_adaptation()
            self.reset_pending_state()
            self._gate_status = "Ready"

    def _extract_peak_shot_window(
        self, gesture: PingGesture
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
        """Selects the highest-motion 40-frame window from the last 2.5 s (latest steady window for `hold`)."""
        n_hist = len(self._hist_dop_l)
        if n_hist == 0 or self._room_mu is None or self._room_sigma is None:
            return None
        dl_all = np.stack(list(self._hist_dop_l), axis=0)
        dr_all = np.stack(list(self._hist_dop_r), axis=0)
        zf_all = np.stack(list(self._hist_z_fast), axis=0)
        gr_all = np.asarray(list(self._hist_guard), dtype=np.float32)
        dr_ratio = np.asarray(list(self._hist_dop_ratio), dtype=np.float32)

        if n_hist <= WINDOW_FRAMES:
            peak_r = float(np.max(dr_ratio)) if dr_ratio.size else 0.0
            return dl_all, dr_all, zf_all, gr_all, peak_r

        if gesture == "hold":
            s0 = n_hist - WINDOW_FRAMES
            return dl_all[s0:], dr_all[s0:], zf_all[s0:], gr_all[s0:], float(np.max(dr_ratio[s0:]))

        # Moving gesture: pick the 40-frame slice centered around the highest smoothed Doppler burst
        cs = np.concatenate([[0.0], np.cumsum(dr_ratio, dtype=np.float64)])
        win_sums = cs[WINDOW_FRAMES:] - cs[:-WINDOW_FRAMES]
        best_start = int(np.argmax(win_sums))
        s1 = best_start + WINDOW_FRAMES
        peak_r = float(np.max(dr_ratio[best_start:s1]))
        return dl_all[best_start:s1], dr_all[best_start:s1], zf_all[best_start:s1], gr_all[best_start:s1], peak_r

    def record_support_shot(self, gesture: str, now: float | None = None) -> bool:
        """Stage-2 peak-motion live shot capture (DTW + 72-d kinematics + embedding, persisted to disk)."""
        if not self._available or not self._has_bundle:
            return False
        if gesture not in _GESTURE_TO_IDX:
            return False
        g: PingGesture = gesture  # type: ignore[assignment]
        idx = _GESTURE_TO_IDX[g]

        emb: np.ndarray | None = None
        traj6: np.ndarray | None = None
        kin72: np.ndarray | None = None
        peak_r = 0.0

        # Extract highest-motion 40-frame peak-centered burst from last 2.5 s
        win = self._extract_peak_shot_window(g)
        if win is not None and self._room_mu is not None and self._room_sigma is not None and self._session is not None:
            dl_w, dr_w, zf_w, gr_w, peak_r = win
            tensor = build_5ch_tensor(
                doppler_l=dl_w,
                doppler_r=dr_w,
                complex_fast=zf_w,
                room_mu=self._room_mu,
                room_sigma=self._room_sigma,
                doppler_l_mu=self._doppler_l_mu,
                doppler_r_mu=self._doppler_r_mu,
                align_motion=(g != "hold"),
            )
            outputs = self._session.run(self._output_names, {self._input_name: tensor[None]})  # type: ignore[attr-defined]
            emb = _l2_normalize(np.asarray(outputs[1], dtype=np.float32).reshape(-1))
            traj12 = extract_12ch_trajectory(
                doppler_l=dl_w,
                doppler_r=dr_w,
                complex_fast=zf_w,
                room_mu=self._room_mu,
                room_sigma=self._room_sigma,
                doppler_l_mu=self._doppler_l_mu,
                doppler_r_mu=self._doppler_r_mu,
                guard_ratio=self._feature_guard(gr_w),
                align_motion=(g != "hold"),
            )
            traj6 = extract_6ch_dtw_trajectory(traj12)
            kin72 = extract_room_signature(traj12)
            if self._phys_mean is not None and self._phys_std is not None:
                pv = extract_v2_physics_features(
                    dl_w, dr_w, zf_w, self._doppler_l_mu, self._doppler_r_mu,
                    guard_ratio=self._feature_guard(gr_w), align_motion=(g != "hold"),
                )
                if pv.size == self._phys_mean.size:
                    z_rms = float(np.sqrt(np.mean(((pv - self._phys_mean) / self._phys_std) ** 2)))
                    prev_n = self.adapted_shot_count
                    self._live_domain_shift = (
                        z_rms if prev_n == 0 else ((self._live_domain_shift * prev_n + z_rms) / (prev_n + 1))
                    )

        if emb is None:
            return False

        self._last_shot_peak_ratio = peak_r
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
        if kin72 is not None:
            bucket = self._live_kin_templates[g]
            bucket.append(kin72.astype(np.float32).copy())
            if len(bucket) > self._dtw_bank.max_live_per_class:
                bucket.pop(0)
        if self.persist_live_profile and self.live_room_profile_path is not None:
            self.save_live_room_profile(self.live_room_profile_path)
        # Clear peak history after capture so back-to-back shots never steal the previous peak
        self._hist_dop_l.clear()
        self._hist_dop_r.clear()
        self._hist_z_fast.clear()
        self._hist_guard.clear()
        self._hist_dop_ratio.clear()
        self._hist_ts.clear()
        self._gate_status = f"Shot {g.replace('_', ' ').title()} ({peak_r:.1f}×)"
        return True

    def update(
        self,
        sample: KinematicSample,
        profile: EnvironmentProfile | None = None,
        chassis_veto: bool = False,
        als_hold_assist: bool = False,
        allow_idle_infer: bool = True,
    ) -> ClassificationResult:
        prof = profile or ENVIRONMENT_PROFILES["balanced"]
        now = sample.timestamp

        if sample.calibrating or not sample.present:
            self.reset_pending_state()
            self._gate_status = "Calibrating" if sample.calibrating else "Ready"
            return self._idle_result()

        # Optional MacBook IMU Hard-Negative Veto (crushes typing/desk-knock false positives)
        if chassis_veto:
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            self._burst_state = "idle_watch"
            self._burst_quiet_since = None
            self._hold_since = None
            self._gate_status = "Gated: veto"
            return self._idle_result()

        if sample.noise_gated:
            self._gate_status = "Gated: noise"
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(self._last_probs[self._active_gesture]),
                class_probabilities=dict(self._last_probs),
            )

        if not self._available or len(self._dop_l_buf) < WINDOW_FRAMES:
            self._gate_status = "Warming up"
            return self._idle_result()

        # Motion-burst event segmentation (triggers on combined outer+shoulder Doppler ratio OR velocity >= 14 cm/s!)
        has_live_room = self._dtw_bank.live_count > 0 or any(self._live_kin_templates.values())
        eff_dop_thresh = (
            prof.doppler_ratio_thresh
            if (has_live_room or self._bundle_engine_version == "phase6_100hz")
            else prof.doppler_ratio_thresh * 1.35
        )
        eff_motion_ratio = (
            sample.doppler_ratio
            if prof.name == "loud"
            else max(sample.doppler_ratio, self._last_shoulder_ratio)
        )
        motion_active = (
            eff_motion_ratio >= eff_dop_thresh
            or (abs(sample.hand_vel_cms) >= 14.0 and eff_motion_ratio >= eff_dop_thresh * 0.78)
        )
        self._last_motion_active = motion_active
        # A strong hand onset still counts when the quiet tail closes the burst.
        if self._burst_state == "idle_watch":
            self._burst_near_evidence = False
        self._burst_near_evidence |= bool(sample.fmcw_locked or eff_motion_ratio >= 3.0 or sample.energy_z >= 3.5)
        classify_now = False
        if self._burst_state == "idle_watch":
            if motion_active:
                self._burst_state = "capturing_burst"
                self._burst_start_ts = now
                self._burst_quiet_since = None
                self._hold_since = None
                self._gate_status = "Bursting"
        else:
            elapsed = now - self._burst_start_ts
            if motion_active:
                self._burst_quiet_since = None
                self._gate_status = "Bursting"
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

        # Run full hybrid (ONNX + MiniROCKET + DTW + Room Matcher) ONCE on complete burst
        # (classify_now) so partial onset frames NEVER prematurely latch `hold`/`wave`.
        # Keep a light 3.1 Hz idle heartbeat (without DTW) purely for Stage-1 / live telemetry bars.
        has_live_room = self._dtw_bank.live_count > 0 or any(self._live_kin_templates.values())
        if classify_now:
            out = self._run_hybrid_inference(include_dtw=True)
            if out is not None:
                inst_probs, emb, traj6, depth_cm = out
                self._last_embedding = emb
                self._last_traj6 = traj6
                self._last_depth_cm = depth_cm
                motion_score = max(sample.doppler_ratio, sample.energy_z)
                self._motion_embeddings.append((now, motion_score, emb, traj6))
                # Full-burst snapshot replaces stale idle probabilities cleanly
                self._fused_probs = inst_probs.astype(np.float32)
        elif allow_idle_infer and (not motion_active) and (self._frame_tick % max(8, self.infer_every_n * 4) == 0):
            # Only refresh calm idle bars using lightweight Physics v2 (< 0.4 ms) when NOT capturing a burst
            if self._burst_state == "idle_watch" and not has_live_room:
                inst_probs = (
                    self._run_idle_physics_heartbeat()
                    if (self._hybrid_available and self._phys_coef is not None)
                    else None
                )
                if inst_probs is None:
                    out = self._run_hybrid_inference(include_dtw=False)
                    if out is not None:
                        inst_probs, emb, traj6, depth_cm = out
                        self._last_embedding = emb
                        self._last_traj6 = traj6
                        self._last_depth_cm = depth_cm
                if inst_probs is not None:
                    fused = 0.25 * inst_probs + 0.75 * self._fused_probs
                    s_f = float(np.sum(fused))
                    self._fused_probs = (fused / (s_f if s_f > 1e-12 else 1.0)).astype(np.float32)
            elif self._burst_state == "idle_watch" and has_live_room:
                # Calm room-locked idle slowly relaxes bars back to idle (0 false flips!)
                self._fused_probs = (0.35 * self._idle_vec() + 0.65 * self._fused_probs).astype(np.float32)

        probs: dict[PingGesture, float] = {
            g: float(self._fused_probs[i]) for i, g in enumerate(PING_GESTURES)
        }
        self._last_probs = probs

        ranked = sorted(PING_GESTURES, key=lambda g: probs[g], reverse=True)
        best_gesture: PingGesture = ranked[0]
        best_conf = float(probs[best_gesture])
        runner_up_conf = float(probs[ranked[1]]) if len(ranked) > 1 else 0.0
        # Margin + Confidence gate: fire cleanly on strong conf OR clear winner ratio >= 1.65x
        conf_ok = (best_conf >= prof.min_confidence) or (
            best_conf >= max(0.32, prof.min_confidence - 0.12)
            and (best_conf / max(runner_up_conf, 1e-3)) >= 1.65
        )
        margin_ok = conf_ok

        # 1. Visual gesture latch holds active emoji smoothly without twitching
        if self._active_gesture != "idle" and now < self._latch_until:
            if best_gesture == self._active_gesture:
                self._sustained_missing_since = None
            self._gate_status = f"Matched: {self._active_gesture.replace('_', ' ').title()}"
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=max(float(probs[self._active_gesture]), prof.min_confidence),
                class_probabilities=probs,
            )

        # 2. Transient gesture latch ended -> refractory cooldown back to idle
        # Directional gestures (`push`/`pull`/`swipe`) get extra refractory guard (0.78s)
        # so the user's arm-return stroke never double-triggers or morphs into `wave`.
        if self._active_gesture in TRANSIENT_GESTURES and now >= self._latch_until:
            prev_g = self._active_gesture
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            cd_s = max(prof.cooldown_ms / 1000.0, 0.78 if prev_g in ("push", "pull", "swipe") else 0.0)
            self._cooldown_until = now + cd_s
            self._fused_probs = 0.70 * self._idle_vec() + 0.30 * self._fused_probs
            self._gate_status = "Ready"
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 3. Sustained gesture stays active while evidence continues (~400 ms release)
        if self._active_gesture in SUSTAINED_GESTURES:
            keep_hold = self._active_gesture == "hold" and (als_hold_assist or sample.fmcw_locked)
            if (best_gesture == self._active_gesture and (sample.hand_locked or motion_active)) or keep_hold:
                self._sustained_missing_since = None
                self._gate_status = f"Matched: {self._active_gesture.replace('_', ' ').title()}"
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
                self._gate_status = "Ready"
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
            self._gate_status = "Cooldown"
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 5. Static HOLD path (ALS shadow >= 450 ms, calm FMCW >= 700 ms, OR sustained calm hold head)
        if not motion_active:
            if als_hold_assist:
                self._active_gesture = "hold"
                self._latch_until = now + (prof.latch_ms / 1000.0)
                hold_probs = dict(probs)
                hold_probs["hold"] = max(hold_probs["hold"], 0.85)
                s = sum(hold_probs.values()) or 1.0
                hold_probs = {g: v / s for g, v in hold_probs.items()}
                self._gate_status = "Matched: Hold"
                self._record_live_burst("hold", hold_probs["hold"], hold_probs, prof.name)
                return ClassificationResult("hold", hold_probs["hold"], hold_probs)
            if sample.fmcw_locked and sample.hand_cm is not None and 15.0 <= sample.hand_cm <= 55.0:
                if self._hold_since is None:
                    self._hold_since = now
                elif now - self._hold_since >= max(0.65, self.static_hold_sec):
                    self._active_gesture = "hold"
                    self._latch_until = now + (prof.latch_ms / 1000.0)
                    self._hold_since = None
                    self._gate_status = "Matched: Hold"
                    self._record_live_burst("hold", max(best_conf, 0.78), probs, prof.name, abstained=False)
                    return ClassificationResult("hold", max(best_conf, 0.78), probs)
            else:
                self._hold_since = None
            hold_conf_cut = (
                float(self._conformal_thresholds[_HOLD_IDX])
                if self._conformal_thresholds is not None
                else 0.72
            )
            eff_hold_cut = max(0.68, min(0.82, hold_conf_cut)) if prof.name == "loud" else max(0.68, min(0.78, hold_conf_cut))
            if (
                self._burst_state == "idle_watch"
                and self._bundle_engine_version == "phase6_100hz"
                and (sample.fmcw_locked or sample.energy_z >= 3.5)
                and (prof.name != "loud" or sample.fmcw_locked)
                and probs["hold"] >= eff_hold_cut
                and probs["hold"] > probs["idle"] * 1.45
                and (self._frame_tick % max(8, self.infer_every_n * 4) == 0)
            ):
                self._hold_phys_streak += 1
                if self._hold_phys_streak >= 2:
                    self._active_gesture = "hold"
                    self._latch_until = now + (prof.latch_ms / 1000.0)
                    self._hold_phys_streak = 0
                    self._gate_status = f"Matched: Hold ({int(round(probs['hold'] * 100))}%)"
                    self._record_live_burst("hold", float(probs["hold"]), probs, prof.name, abstained=False)
                    return ClassificationResult("hold", float(probs["hold"]), probs)
            elif probs["hold"] < 0.45:
                self._hold_phys_streak = 0
        else:
            self._hold_since = None
            self._hold_phys_streak = 0

        # 6. Burst-gated hybrid gesture trigger (Phase 9/10.1 conformal abstention & dynamic far-field shield)
        ff_spike_db = sample.far_field_clutter_db - sample.idle_far_field_db
        far_field_clutter = (
            ff_spike_db >= 6.0
            and sample.far_field_clutter_db > -55.0
            and sample.near_field_ratio < 0.5 * max(sample.idle_near_field_ratio, 0.25)
            and not self._burst_near_evidence
        )
        raw_conf_cut = (
            float(self._conformal_thresholds[_GESTURE_TO_IDX[best_gesture]])
            if (self._conformal_thresholds is not None and best_gesture != "idle")
            else 0.0
        )
        conf_cap = 0.78 if (best_gesture == "hold" or prof.name == "loud") else 0.62
        conformal_cutoff = raw_conf_cut if self._fusion_mode == "logprob" else min(conf_cap, raw_conf_cut)
        # Apply conformal cutoff only when base phase6_100hz model is governing (never clobber unseen-room lock)
        apply_conformal = (
            self._conformal_thresholds is not None
            and best_gesture != "idle"
            and (not has_live_room or (self._bundle_engine_version == "phase6_100hz" and self._live_domain_shift <= 2.2))
        )
        conformal_ok = (not apply_conformal) or (best_conf >= conformal_cutoff)

        energy_ok = (
            (classify_now or sample.hand_locked or motion_active or sample.doppler_ratio >= prof.doppler_ratio_thresh * 0.75)
            and (not far_field_clutter)
        )
        # Never fire `hold` on empty calm room air (no FMCW palm presence and weak Doppler)
        if best_gesture == "hold" and not (sample.fmcw_locked or sample.energy_z >= 3.5 or sample.doppler_ratio >= 1.5):
            energy_ok = False
        if best_gesture != "idle" and energy_ok and margin_ok and conformal_ok:
            if classify_now:
                self._active_gesture = best_gesture
                self._latch_until = now + (prof.latch_ms / 1000.0)
                self._sustained_missing_since = None
                self._pending_count = 0
                self._pending_gesture = "idle"
                self._gate_status = f"Matched: {best_gesture.replace('_', ' ').title()} ({int(round(best_conf * 100))}%)"
                self._record_live_burst(best_gesture, best_conf, probs, prof.name, abstained=False)
            elif not has_live_room:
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
                    self._gate_status = f"Matched: {best_gesture.replace('_', ' ').title()} ({int(round(best_conf * 100))}%)"
                    self._record_live_burst(best_gesture, best_conf, probs, prof.name, abstained=False)
        else:
            self._pending_gesture = "idle"
            self._pending_count = 0
            if far_field_clutter and (motion_active or classify_now):
                self._gate_status = "Gated: far-field"
                if classify_now:
                    self._record_live_burst(best_gesture, best_conf, probs, prof.name, abstained=True)
            elif classify_now and best_gesture != "idle" and margin_ok and (not conformal_ok):
                self._gate_status = "Abstained (uncertain)"
                self._record_live_burst(best_gesture, best_conf, probs, prof.name, abstained=True)
            elif classify_now and best_gesture != "idle":
                self._gate_status = f"Gated: low conf ({int(round(best_conf * 100))}%)"
                self._record_live_burst(best_gesture, best_conf, probs, prof.name, abstained=True)
            elif not motion_active and self._burst_state == "idle_watch":
                self._gate_status = "Ready"

        return ClassificationResult(
            gesture=self._active_gesture,
            confidence=float(probs[self._active_gesture]),
            class_probabilities=probs,
        )
