"""Phase 7 / 7.5 Teacher-Student Studio: 4.0s ring buffer, disturbance guard, env-tier & auto-retrain."""

from __future__ import annotations

import csv
from functools import wraps
import json
import logging
import os
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from . import model_registry
from .recording_store import (
    ENGINE_VERSION, MANIFEST_FIELDS, append_locked, atomic_text,
    read_quarantine, recording_lock, write_manifest, recover_locked, save_locked,
)
from .config import EnvironmentName
from .features import WINDOW_FRAMES, clip_acoustic_quality
from .schemas import PING_GESTURES
from .sonar_engine import SonarFrame

logger = logging.getLogger(__name__)



DISTURBANCE_DELTA_DB: dict[str, float] = {
    "quiet": 6.0,
    "balanced": 8.0,
    "loud": 10.0,
}
NOISE_GATED_RATIO_MAX = 0.15
SETTLE_CALM_MS = 1500.0

ALL_STUDIO_KEYS: tuple[str, ...] = (
    "idle",
    "hard_negative",
    "wave",
    "push",
    "pull",
    "hold",
    "double_tap",
    "orbit",
    "swipe",
)

HARD_NEG_SUBLABELS: frozenset[str] = frozenset({"hard_negative", "hostel_ambient_auto"})


def classify_env_tier(ambient_db: float) -> EnvironmentName:
    """Maps guard-band RMS dB (`15.0–16.3 kHz`) to `quiet` / `balanced` / `loud`."""
    if ambient_db <= -53.2:
        return "quiet"
    if ambient_db >= -38.4:
        return "loud"
    return "balanced"


@dataclass(slots=True)
class BufferedSonarFrame:
    """Compact full-fidelity acoustic snapshot kept in the 4.0s (100-frame) Studio ring buffer."""

    wall_time_ms: float
    doppler_l: np.ndarray
    doppler_r: np.ndarray
    z_fast: np.ndarray
    z_slow: np.ndarray
    subframe_kinematics: np.ndarray
    ultrasonic_guard_ratio: float
    left_snr_db: float
    right_snr_db: float
    ambient_noise_db: float
    doppler_ratio: float
    active_environment: str
    noise_gated: bool
    room_mu: np.ndarray
    room_sigma: np.ndarray
    doppler_l_mu: float
    doppler_r_mu: float
    clipped: bool = False


class SaveClipRequest(BaseModel):
    room: str = Field(min_length=1, max_length=64)
    user: str = Field(default="bala", min_length=1, max_length=64)
    label: str
    sublabel: str | None = None
    peakOffsetMs: float = Field(default=0.0, ge=0.0, le=3800.0)
    durationMs: float = Field(default=1600.0, ge=200.0, le=4000.0)
    visionScore: float = Field(default=1.0, ge=0.0, le=1.0)
    visionHandScale: float = Field(default=0.0, ge=0.0, le=2.0)
    visionVerified: bool = True
    isAutoHardNeg: bool = False
    dryRun: bool = False
    visionKinematics: list[list[float]] | None = None
    source: str = "studio"
    predictedBefore: str = ""
    wasCorrect: int | None = None


class SaveLiveDirectedRequest(BaseModel):
    room: str = Field(min_length=1, max_length=64)
    user: str = Field(default="bala", min_length=1, max_length=64)
    label: str
    predictedBefore: str = ""
    wasCorrect: int | None = None
    visionScore: float = Field(ge=0.0, le=1.0)
    visionHandScale: float = Field(default=0.0, ge=0.0, le=2.0)
    visionVerified: bool = True
    visionKinematics: list[list[float]] | None = None
    source: str = "directed_live_90"
    triggerSource: Literal["vision_90", "sonar_match"] = "vision_90"
    sonarLabel: str = ""
    sonarConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    handDetected: bool = False
    sweetSpotFrames: int = Field(default=0, ge=0)
    repsPerClass: int | None = Field(default=None, ge=1)
    minConfidence: float = Field(default=0.90, ge=0.45, le=0.99)
    minSnrDb: float = Field(default=38.0, ge=38.0, le=80.0)
    burstId: str | None = None
    peakOffsetMs: float = Field(default=0.0, ge=0.0, le=3800.0)


class LiveFeedbackRequest(BaseModel):
    burstId: str | None = None
    isCorrect: bool = True
    trueLabel: str
    room: str = Field(default="room_viva", min_length=1, max_length=64)
    user: str = Field(default="bala", min_length=1, max_length=64)
    missed: bool = False


class ClutterCaptureRequest(BaseModel):
    room: str = Field(default="room_viva", min_length=1, max_length=64)
    durationSec: float = Field(default=12.0, ge=0.4, le=30.0)


class QuarantineRequest(BaseModel):
    clipIds: list[str] = Field(default_factory=list)
    action: str = Field(default="quarantine")  # "quarantine" | "restore"


class RetrainRequest(BaseModel):
    engineVersion: str = ENGINE_VERSION
    roomFilter: str | None = None
    envTierFilter: str | None = None
    augFactor: int = Field(default=12, ge=1, le=24)
    ftEpochs: int = Field(default=26, ge=4, le=80)
    deepOptimize: bool = False
    quickRefresh: bool = False


def _sanitize_token(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw.strip())
    return cleaned.strip("_") or "default"


def _row_env_tier(row: dict[str, str]) -> str:
    raw = (row.get("env_tier") or row.get("active_environment") or "balanced").strip().lower()
    if raw in ("quiet", "balanced", "loud"):
        return raw
    return "balanced"


def _serialized(method):
    # Keep cap checks, save and undo in one transaction without locking the audio ring.
    @wraps(method)
    def call(self, *args, **kwargs):
        request = args[0] if args else kwargs.get("req")
        if isinstance(request, SaveClipRequest) and request.dryRun:
            return method(self, *args, **kwargs)
        with recording_lock(self.recordings_dir):
            recover_locked(self.recordings_dir)
            return method(self, *args, **kwargs)
    return call


class StudioManager:
    """Owns the 4.0s acoustic ring buffer, disturbance guard, env-tier, undo stack & async retrain."""

    def __init__(
        self,
        recordings_dir: str | Path,
        readiness_path: str | Path,
        ml_python_path: str | Path,
        mock_audio: bool = False,
        on_retrain_complete: Any | None = None,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        if (self.recordings_dir / ".pending-save.json").exists():
            with recording_lock(self.recordings_dir):
                recover_locked(self.recordings_dir)
        self._base_readiness = Path(readiness_path).resolve()
        self.ml_python_path = Path(ml_python_path)
        self.mock_audio = bool(mock_audio)
        self._on_retrain_complete = on_retrain_complete

        self._ring: deque[BufferedSonarFrame] = deque(maxlen=100)  # 4.0 s @ 25 Hz
        self._clutter_ring: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=300
        )  # 12.0 s @ 25 Hz lightweight clutter bank buffer
        self._lock = threading.Lock()
        self._saved_stack: list[tuple[Path, str, str, str]] = []  # (abs, rel, room, user)
        self._clip_meta_by_path: dict[str, dict[str, Any]] = {}
        self._directed_bursts: deque[str] = deque(maxlen=64)
        self._dead_clip_cache: dict[str, bool] = {}
        self._vk_flag_cache: dict[str, bool] = {}

        # Phase 7.5 calibrated room acoustic baseline & disturbance settle tracking
        self._was_calibrating: bool = False
        self._cal_db_samples: list[float] = []
        self._has_baseline: bool = False
        self._calibrated_noise_db: float = -60.0
        self._calibrated_env_tier: EnvironmentName = "balanced"
        self._current_noise_db: float = -60.0
        self._current_noise_gated: bool = False
        self._last_disturbed_ms: float | None = None
        self._last_wall_ms: float = time.time() * 1000.0

        # Async retrain subprocess state
        self._retrain_lock = threading.Lock()
        self._retrain_status: str = "idle"  # idle | running | done | error
        self._retrain_stage: str = "Idle"
        self._retrain_started_at: float | None = None
        self._retrain_finished_at: float | None = None
        self._retrain_logs: deque[str] = deque(maxlen=40)
        self._retrain_error: str | None = None
        self._retrain_thread: threading.Thread | None = None
        self.artifacts_dir = self._base_readiness.parent.parent / "artifacts"
        self.reports_dir = self._base_readiness.parent

    @property
    def ring_len(self) -> int:
        with self._lock:
            return len(self._ring)

    @property
    def calibrated_env_tier(self) -> EnvironmentName:
        with self._lock:
            return self._calibrated_env_tier

    @property
    def calibrated_noise_db(self) -> float:
        with self._lock:
            return round(self._calibrated_noise_db, 1)

    def set_calibration_baseline(
        self,
        baseline_db: float,
        env_tier: EnvironmentName | None = None,
    ) -> None:
        """Explicitly locks room noise baseline & tier (used on calibration completion and tests)."""
        tier = env_tier if env_tier in ("quiet", "balanced", "loud") else classify_env_tier(baseline_db)
        with self._lock:
            self._calibrated_noise_db = float(baseline_db)
            self._calibrated_env_tier = tier  # type: ignore[assignment]
            self._has_baseline = True
            self._last_disturbed_ms = None

    def mark_disturbance(self, delta_db: float = 14.0, wall_time_ms: float | None = None) -> None:
        """Flags an active noise spike immediately (used by mock disturbance QA endpoint & tests)."""
        ts_ms = time.time() * 1000.0 if wall_time_ms is None else float(wall_time_ms)
        with self._lock:
            self._last_disturbed_ms = ts_ms
            self._current_noise_gated = True
            self._current_noise_db = self._calibrated_noise_db + max(0.0, float(delta_db))
            self._last_wall_ms = ts_ms

    def push_frame(
        self,
        frame: SonarFrame,
        room_mu: np.ndarray,
        room_sigma: np.ndarray,
        doppler_l_mu: float,
        doppler_r_mu: float,
        wall_time_ms: float | None = None,
    ) -> None:
        if not frame.locked:
            return
        ts_ms = time.time() * 1000.0 if wall_time_ms is None else float(wall_time_ms)
        amb_db = float(frame.ambient_noise_db)
        snap = BufferedSonarFrame(
            wall_time_ms=ts_ms,
            clipped=not self.mock_audio and frame.tx_health.get("status") == "clipping_or_limiter",
            doppler_l=np.asarray(frame.doppler_spec_l, dtype=np.float32).copy(),
            doppler_r=np.asarray(frame.doppler_spec_r, dtype=np.float32).copy(),
            z_fast=np.asarray(frame.z_fast, dtype=np.complex64).copy(),
            z_slow=np.asarray(frame.z_slow, dtype=np.complex64).copy(),
            subframe_kinematics=np.asarray(frame.subframe_kinematics, dtype=np.float32).copy(),
            ultrasonic_guard_ratio=float(frame.ultrasonic_guard_ratio),
            left_snr_db=float(frame.left_snr_db),
            right_snr_db=float(frame.right_snr_db),
            ambient_noise_db=amb_db,
            doppler_ratio=float(frame.doppler_ratio),
            active_environment=str(frame.active_environment),
            noise_gated=bool(frame.noise_gated),
            room_mu=np.asarray(room_mu, dtype=np.float32).copy(),
            room_sigma=np.asarray(room_sigma, dtype=np.float32).copy(),
            doppler_l_mu=float(doppler_l_mu),
            doppler_r_mu=float(doppler_r_mu),
        )
        with self._lock:
            self._ring.append(snap)
            self._clutter_ring.append((snap.doppler_l, snap.doppler_r, snap.z_fast))
            self._current_noise_db = amb_db
            self._current_noise_gated = bool(frame.noise_gated)
            self._last_wall_ms = ts_ms

            if frame.calibrating:
                self._was_calibrating = True
                if not frame.noise_gated:
                    self._cal_db_samples.append(amb_db)
            elif self._was_calibrating:
                self._was_calibrating = False
                if self._cal_db_samples:
                    med_db = float(np.median(self._cal_db_samples))
                    self._calibrated_noise_db = med_db
                    self._cal_db_samples.clear()
                else:
                    self._calibrated_noise_db = amb_db
                self._calibrated_env_tier = classify_env_tier(self._calibrated_noise_db)
                self._has_baseline = True
                self._last_disturbed_ms = None
            elif not self._has_baseline and len(self._ring) >= WINDOW_FRAMES:
                clean_dbs = [f.ambient_noise_db for f in self._ring if not f.noise_gated]
                if clean_dbs:
                    self._calibrated_noise_db = float(np.median(clean_dbs))
                    self._calibrated_env_tier = classify_env_tier(self._calibrated_noise_db)
                    self._has_baseline = True

            if self._has_baseline:
                thresh_db = DISTURBANCE_DELTA_DB.get(self._calibrated_env_tier, 8.0)
                if frame.noise_gated or (amb_db - self._calibrated_noise_db) > thresh_db:
                    self._last_disturbed_ms = ts_ms

    def get_room_noise_status(self, now_ms: float | None = None) -> dict[str, Any]:
        with self._lock:
            eff_now = self._last_wall_ms if now_ms is None else float(now_ms)
            if now_ms is None:
                eff_now = max(eff_now, time.time() * 1000.0)
            delta_db = self._current_noise_db - self._calibrated_noise_db
            thresh_db = DISTURBANCE_DELTA_DB.get(self._calibrated_env_tier, 8.0)
            settled = (
                self._last_disturbed_ms is None
                or (eff_now - self._last_disturbed_ms) >= SETTLE_CALM_MS
            ) and (delta_db <= thresh_db) and (not self._current_noise_gated)
            return {
                "envTier": self._calibrated_env_tier,
                "baselineDb": round(self._calibrated_noise_db, 1),
                "currentDb": round(self._current_noise_db, 1),
                "deltaDb": round(delta_db, 1),
                "thresholdDb": thresh_db,
                "settled": bool(settled),
                "noiseGated": bool(self._current_noise_gated),
            }

    def _slice_window(
        self,
        peak_offset_ms: float,
        use_latest_tail: bool,
    ) -> list[BufferedSonarFrame]:
        with self._lock:
            buf = list(self._ring)
        if len(buf) < WINDOW_FRAMES:
            return []
        if use_latest_tail:
            return buf[-WINDOW_FRAMES:]

        now_ms = buf[-1].wall_time_ms
        target_ms = now_ms - max(0.0, float(peak_offset_ms))
        center_idx = int(np.argmin([abs(fr.wall_time_ms - target_ms) for fr in buf]))
        half = WINDOW_FRAMES // 2
        start = max(0, min(len(buf) - WINDOW_FRAMES, center_idx - half))
        return buf[start : start + WINDOW_FRAMES]

    def _read_manifest_rows(self) -> list[dict[str, str]]:
        m_path = self.recordings_dir / "manifest.csv"
        if not m_path.is_file():
            return []
        with m_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows: list[dict[str, str]] = []
            for raw in reader:
                row = dict(raw)
                if not row.get("env_tier"):
                    row["env_tier"] = _row_env_tier(row)
                if not row.get("disturbance_auto"):
                    row["disturbance_auto"] = "0"
                if not row.get("source"):
                    row["source"] = "studio"
                if row.get("predicted_before") is None:
                    row["predicted_before"] = ""
                if row.get("was_correct") is None:
                    row["was_correct"] = ""
                rows.append(row)
            return rows

    def _write_manifest_rows(self, rows: list[dict[str, Any]]) -> None:
        write_manifest(self.recordings_dir / "manifest.csv", rows)

    def _append_manifest_row(self, row: dict[str, Any]) -> None:
        append_locked(self.recordings_dir / "manifest.csv", row)

    def _build_recent_clip_summary(self, row: dict[str, str]) -> dict[str, Any]:
        rel_path = (row.get("path") or "").strip()
        clip_id = Path(rel_path).stem if rel_path else "clip"
        lbl = (row.get("label") or "").strip()
        sub = (row.get("sublabel") or lbl).strip()
        display_label = "hard_negative" if sub in HARD_NEG_SUBLABELS else lbl
        cached = self._clip_meta_by_path.get(rel_path, {})
        ts_ms = int(cached.get("timestamp", 0) or 0)
        if ts_ms <= 0:
            tail = clip_id.rsplit("_", 1)[-1]
            if tail.isdigit() and len(tail) >= 12:
                ts_ms = int(tail)
            elif rel_path:
                fp = self.recordings_dir / rel_path
                try:
                    ts_ms = int(fp.stat().st_mtime * 1000)
                except OSError:
                    ts_ms = 0
        try:
            v_score = round(float(row.get("vision_score") or 1.0), 3)
        except ValueError:
            v_score = 1.0
        try:
            l_snr = round(float(row.get("left_snr_db") or 0.0), 1)
        except ValueError:
            l_snr = 0.0
        try:
            r_snr = round(float(row.get("right_snr_db") or 0.0), 1)
        except ValueError:
            r_snr = 0.0
        return {
            "clipId": clip_id,
            "label": display_label,
            "sublabel": sub,
            "visionScore": v_score,
            "envTier": _row_env_tier(row),
            "leftSnrDb": l_snr,
            "rightSnrDb": r_snr,
            "peakRatio": round(float(cached.get("peakRatio", 0.0) or 0.0), 2),
            "timestamp": ts_ms,
            "source": (row.get("source") or "studio").strip() or "studio",
            "disturbanceAuto": 1 if (row.get("disturbance_auto") or "0").strip() == "1" else 0,
        }

    @property
    def quarantine_path(self) -> Path:
        return self.recordings_dir / "quarantine.json"

    def load_quarantine_ids(self) -> set[str]:
        return read_quarantine(self.quarantine_path)

    def save_quarantine_ids(self, ids: set[str]) -> list[str]:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(ids)
        with atomic_text(self.quarantine_path) as out:
            json.dump({"clipIds": ordered}, out, indent=2)
        return ordered

    @_serialized
    def update_quarantine(self, req: QuarantineRequest) -> dict[str, Any]:
        action = req.action.strip().lower()
        current = self.load_quarantine_ids()
        incoming = {str(x).strip() for x in req.clipIds if str(x).strip()}
        if action == "restore":
            if not incoming:
                current.clear()
            else:
                current -= incoming
        else:
            current |= incoming
        ordered = self.save_quarantine_ids(current)
        return {"ok": True, "action": action, "clipIds": ordered, "quarantinedCount": len(ordered)}

    def get_dataset_stats(
        self,
        room: str | None = None,
        user: str | None = None,
        engine: str | None = ENGINE_VERSION,
        gold_only: bool = True,
    ) -> dict[str, Any]:
        rows = self._read_manifest_rows()
        quarantined_ids = self.load_quarantine_ids()
        counts: dict[str, int] = {k: 0 for k in ALL_STUDIO_KEYS}
        env_tier_counts: dict[str, int] = {"quiet": 0, "balanced": 0, "loud": 0}
        user_counts: dict[str, int] = {}
        rooms_present: set[str] = set()
        matching_rows: list[dict[str, str]] = []
        total_engine = 0
        raw_total = 0
        excluded_shadow = 0
        excluded_low_q = 0
        quarantined_in_scope = 0
        live_feedback_count = 0
        directed_gold_count = 0

        room_f = _sanitize_token(room) if (room and room != "all") else None
        user_f = _sanitize_token(user) if (user and user != "all") else None

        for r in rows:
            r_eng = (r.get("engine_version") or "phase5_legacy").strip()
            r_room = (r.get("room") or "").strip()
            r_user = (r.get("user") or "").strip()
            if engine and engine != "all" and r_eng != engine:
                continue
            if r_room:
                rooms_present.add(r_room)
            if room_f and r_room != room_f:
                continue
            if r_user:
                user_counts[r_user] = user_counts.get(r_user, 0) + 1
            if user_f and r_user != user_f:
                continue
            raw_total += 1

            rel_p_chk = (r.get("path") or "").strip()
            clip_id_chk = Path(rel_p_chk).stem if rel_p_chk else ""
            if gold_only and clip_id_chk and clip_id_chk in quarantined_ids:
                quarantined_in_scope += 1
                continue

            src = (r.get("source") or "studio").strip() or "studio"
            lbl = (r.get("label") or "").strip()
            sub = (r.get("sublabel") or lbl).strip()
            is_shadow = src == "shadow_practice"
            if gold_only and is_shadow:
                excluded_shadow += 1
                continue
            if gold_only and src == "shadow_gold_90":
                try:
                    vs_chk = float(r.get("vision_score") or 0.0)
                except ValueError:
                    vs_chk = 0.0
                if vs_chk < 0.90:
                    excluded_shadow += 1
                    continue

            # Exclude low-SNR or low-vision-score active clips in Gold mode (never touch idle/HN/live_feedback/directed)
            if gold_only and lbl != "idle" and sub not in HARD_NEG_SUBLABELS and src not in ("live_feedback", "directed_live_90", "directed_sonar_match", "shadow_gold_90"):
                low_q = False
                l_s = r.get("left_snr_db")
                r_s = r.get("right_snr_db")
                if l_s not in (None, "") and r_s not in (None, ""):
                    try:
                        min_snr = min(float(l_s), float(r_s))
                        if 0.0 < min_snr < 35.0:
                            low_q = True
                    except ValueError:
                        pass
                vv = str(r.get("vision_verified", "")).strip() in ("1", "true", "True")
                if not low_q and vv:
                    try:
                        vs = float(r.get("vision_score") or 1.0)
                        if 0.0 < vs < 0.70:
                            low_q = True
                    except ValueError:
                        pass
                # Match the training filter before deciding a room is full.
                if not low_q and lbl != "hold":
                    if rel_p_chk not in self._dead_clip_cache:
                        try:
                            peak, shoulder, contrast = clip_acoustic_quality(self.recordings_dir / rel_p_chk)
                            self._dead_clip_cache[rel_p_chk] = peak < 0.80 and shoulder < 1.8 and contrast < 3.0
                        except (OSError, ValueError, KeyError):
                            self._dead_clip_cache[rel_p_chk] = True
                    low_q = self._dead_clip_cache[rel_p_chk]
                if low_q:
                    excluded_low_q += 1
                    continue

            if src == "live_feedback":
                live_feedback_count += 1
            elif src in ("directed_live_90", "directed_sonar_match", "shadow_gold_90"):
                directed_gold_count += 1

            tier = _row_env_tier(r)
            env_tier_counts[tier] = env_tier_counts.get(tier, 0) + 1

            key = "hard_negative" if sub in HARD_NEG_SUBLABELS else lbl
            if key in counts:
                counts[key] += 1
            total_engine += 1
            matching_rows.append(r)

        recent_clips = [self._build_recent_clip_summary(r) for r in reversed(matching_rows[-5:])]
        clutter_clips = self.count_clutter_clips(room=room_f)
        kinematics_count = 0
        for r in matching_rows:
            rel_p = (r.get("path") or "").strip()
            if not rel_p:
                continue
            if rel_p in self._vk_flag_cache:
                has_vk = self._vk_flag_cache[rel_p]
            else:
                has_vk = False
                fp = self.recordings_dir / rel_p
                if fp.is_file():
                    try:
                        with np.load(fp, allow_pickle=False) as d:
                            if "has_vision_kinematics" in d.files:
                                has_vk = bool(np.asarray(d["has_vision_kinematics"]).reshape(-1)[0])
                    except Exception:
                        has_vk = False
                self._vk_flag_cache[rel_p] = has_vk
            if has_vk:
                kinematics_count += 1

        min_per_class = 6
        recommended_per_class = 15
        ready_to_train = all(counts[g] >= min_per_class for g in PING_GESTURES)
        readiness: dict[str, Any] | None = None
        if self.readiness_path.is_file():
            try:
                readiness = json.loads(self.readiness_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                readiness = None

        with self._lock:
            can_undo = any(
                (room_f is None or rm == room_f) and (user_f is None or us == user_f)
                for _, _, rm, us in self._saved_stack
            )
            cal_tier = self._calibrated_env_tier
            cal_db = round(self._calibrated_noise_db, 1)

        return {
            "room": room_f or "all",
            "user": user_f or "all",
            "engineVersion": engine or "all",
            "counts": counts,
            "totalClips": total_engine,
            "rawTotalClips": raw_total,
            "goldOnly": bool(gold_only),
            "excludedShadowCount": excluded_shadow,
            "excludedLowQualityCount": excluded_low_q,
            "quarantinedCount": quarantined_in_scope,
            "recentClips": recent_clips,
            "envTierCounts": env_tier_counts,
            "userCounts": user_counts,
            "calibratedEnvTier": cal_tier,
            "calibratedNoiseDb": cal_db,
            "roomsPresent": sorted(rooms_present),
            "minPerClass": min_per_class,
            "recommendedPerClass": recommended_per_class,
            "readyToTrain": ready_to_train,
            "canUndo": can_undo,
            "readiness": readiness,
            "clutterClips": clutter_clips,
            "clutterCount": clutter_clips,
            "kinematicsCount": kinematics_count,
            "liveFeedbackCount": live_feedback_count,
            "directedGoldCount": directed_gold_count,
        }

    def count_clutter_clips(self, room: str | None = None) -> int:
        if not self.recordings_dir.is_dir():
            return 0
        if room:
            cdir = self.recordings_dir / _sanitize_token(room) / "clutter_bank"
            return sum(1 for p in cdir.glob("clutter_*.npz")) if cdir.is_dir() else 0
        return sum(1 for _ in self.recordings_dir.glob("*/clutter_bank/clutter_*.npz"))

    def capture_clutter(self, req: ClutterCaptureRequest) -> tuple[int, dict[str, Any]]:
        """Saves buffered background fan/hostel clutter into `clutter_bank/clutter_<ts>.npz`."""
        room = _sanitize_token(req.room)
        target_frames = max(WINDOW_FRAMES, min(100, int(round(req.durationSec * 25.0))))
        with self._lock:
            buf = list(self._ring)
            cbuf = list(self._clutter_ring)
        if len(buf) < WINDOW_FRAMES:
            return 409, {
                "saved": False,
                "error": f"Ring buffer warming up ({len(buf)}/{WINDOW_FRAMES} frames). Wait ~2s and retry.",
            }
        last = buf[-1]
        use_c = cbuf[-target_frames:] if len(cbuf) >= target_frames else cbuf
        dop_l = np.stack([x[0] for x in use_c], axis=0).astype(np.float32)
        dop_r = np.stack([x[1] for x in use_c], axis=0).astype(np.float32)
        z_fast = np.stack([x[2] for x in use_c], axis=0).astype(np.complex64)
        ts = int(time.time() * 1000)
        cdir = self.recordings_dir / room / "clutter_bank"
        cdir.mkdir(parents=True, exist_ok=True)
        dst = cdir / f"clutter_{ts}.npz"
        np.savez_compressed(
            dst,
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            room_mu=last.room_mu,
            room_sigma=last.room_sigma,
            doppler_l_mu=np.float32(last.doppler_l_mu),
            doppler_r_mu=np.float32(last.doppler_r_mu),
            env_tier=np.asarray(self._calibrated_env_tier),
            engine_version=np.asarray(ENGINE_VERSION),
        )
        return 200, {
            "saved": True,
            "path": str(dst.relative_to(self.recordings_dir)),
            "frames": int(dop_l.shape[0]),
            "clutterClips": self.count_clutter_clips(room=room),
        }

    @_serialized
    def save_live_burst(
        self,
        req: LiveFeedbackRequest,
        burst: dict[str, Any] | None,
        left_snr_db: float | None = None,
        right_snr_db: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Persists an exact live-framed 40-frame burst from `/` `✓/✕` or Shadow Live Practice."""
        is_hn = req.trueLabel == "hard_negative"
        eff_label = "idle" if is_hn else req.trueLabel
        if eff_label not in PING_GESTURES:
            return 400, {"saved": False, "error": f"Invalid trueLabel '{req.trueLabel}'"}
        if burst is None:
            return 409, {"saved": False, "error": "No live burst available yet — perform a gesture first."}

        dop_l = np.asarray(burst["doppler_l"], dtype=np.float32)
        dop_r = np.asarray(burst["doppler_r"], dtype=np.float32)
        z_fast = np.asarray(burst["complex_fast"], dtype=np.complex64)
        if dop_l.shape[0] != WINDOW_FRAMES or dop_r.shape[0] != WINDOW_FRAMES:
            return 409, {"saved": False, "error": f"Incomplete burst window ({dop_l.shape[0]}/{WINDOW_FRAMES})."}

        room = _sanitize_token(req.room)
        user = _sanitize_token(req.user)
        sublabel = "hard_negative" if is_hn else eff_label
        predicted_before = str(burst.get("predictedLabel", "idle"))
        was_correct = 1 if req.isCorrect else 0
        env_tier = str(burst.get("envTier", self._calibrated_env_tier))
        ts = int(time.time() * 1000)
        stats_before = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        bucket_key = "hard_negative" if is_hn else eff_label
        rep_idx = int(stats_before["counts"].get(bucket_key, 0))
        clip_id = f"{room}_{user}_fb_{sublabel}_{rep_idx:03d}_{ts}"
        rel_path = f"{room}/{eff_label}/{clip_id}.npz"
        abs_path = self.recordings_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            last_ring = self._ring[-1] if self._ring else None
        l_snr = round(float(left_snr_db if left_snr_db is not None else (last_ring.left_snr_db if last_ring else 0.0)), 1)
        r_snr = round(float(right_snr_db if right_snr_db is not None else (last_ring.right_snr_db if last_ring else 0.0)), 1)
        arrays = dict(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            complex_slow=np.zeros((WINDOW_FRAMES, max(1, z_fast.shape[1] // 2)), dtype=np.complex64),
            subframe_kinematics=np.zeros((WINDOW_FRAMES, 4, 8), dtype=np.float32),
            room_mu=np.asarray(burst["room_mu"], dtype=np.float32),
            room_sigma=np.asarray(burst["room_sigma"], dtype=np.float32),
            doppler_l_mu=np.float32(burst["doppler_l_mu"]),
            doppler_r_mu=np.float32(burst["doppler_r_mu"]),
            hand_cm_est=np.float32(-1.0),
            active_environment=np.asarray(env_tier),
            env_tier=np.asarray(env_tier),
            disturbance_auto=np.asarray(0),
            ambient_noise_db=np.float32(self._current_noise_db),
            engine_version=np.asarray(ENGINE_VERSION),
            vision_verified=np.asarray(False),
            vision_score=np.float32(0.0),
            has_vision_kinematics=np.asarray(False),
            source=np.asarray("live_feedback"),
            predicted_before=np.asarray(predicted_before),
            was_correct=np.asarray(was_correct),
        )
        save_locked(self.recordings_dir, arrays,
            {
                "path": rel_path,
                "label": eff_label,
                "sublabel": sublabel,
                "room": room,
                "user": user,
                "active_environment": env_tier,
                "ambient_noise_db": round(self._current_noise_db, 2),
                "hand_cm": -1.0,
                "rep": rep_idx,
                "left_snr_db": l_snr,
                "right_snr_db": r_snr,
                "engine_version": ENGINE_VERSION,
                "vision_verified": "0",
                "vision_score": 0.0,
                "env_tier": env_tier,
                "disturbance_auto": "0",
                "source": "live_feedback",
                "predicted_before": predicted_before,
                "was_correct": str(was_correct),
            }
        )
        with self._lock:
            self._saved_stack.append((abs_path, rel_path, room, user))
            self._clip_meta_by_path[rel_path] = {"peakRatio": 0.0, "timestamp": ts}
            self._vk_flag_cache[rel_path] = False
        stats_after = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        return 200, {
            "saved": True,
            "clipId": clip_id,
            "path": rel_path,
            "trueLabel": bucket_key,
            "predictedBefore": predicted_before,
            "wasCorrect": was_correct,
            "leftSnrDb": l_snr,
            "rightSnrDb": r_snr,
            "liveFeedbackCount": stats_after["liveFeedbackCount"],
            "counts": stats_after["counts"],
            "totalClips": stats_after["totalClips"],
        }

    @_serialized
    def save_live_directed(
        self,
        req: SaveLiveDirectedRequest,
        burst: dict[str, Any] | None,
        left_snr_db: float | None = None,
        right_snr_db: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Saves an exact peak-centered live burst from hands-free Directed >=90% Vision trainer."""
        from .features import center_burst_on_peak

        is_hn = req.label == "hard_negative"
        eff_label = "idle" if is_hn else req.label
        if eff_label not in PING_GESTURES:
            return 400, {"saved": False, "error": f"Invalid label '{req.label}'"}

        if req.burstId and req.burstId in self._directed_bursts:
            return 200, {"saved": False, "detail": "Burst already saved"}
        if req.triggerSource == "sonar_match":
            if not req.handDetected or req.sweetSpotFrames < 5:
                return 200, {
                    "saved": False,
                    "reason": "no_hand_detected",
                    "detail": "Sonar match requires an active hand in the sweet spot",
                }
            # Older clients omit minConfidence on sonar requests.
            threshold = min(0.80, req.minConfidence) if "minConfidence" in req.model_fields_set else 0.50
            if req.sonarConfidence < threshold:
                return 200, {
                    "saved": False,
                    "reason": "low_sonar_confidence",
                    "detail": f"Sonar {req.sonarConfidence*100:.0f}% < {threshold*100:.0f}% minimum",
                }
            sonar_lbl = (req.sonarLabel or "").strip()
            if sonar_lbl != eff_label or eff_label == "idle":
                return 200, {
                    "saved": False,
                    "reason": "sonar_label_mismatch",
                    "detail": f"Sonar saw {sonar_lbl}, expected {eff_label}",
                }
            if not self.mock_audio and (
                burst is None or burst.get("abstained") or burst.get("predictedLabel") != eff_label
                or float(burst.get("confidence", 0)) < threshold
                or (req.burstId and burst.get("burstId") != req.burstId)
            ):
                return 200, {"saved": False, "detail": "No fresh matching sonar burst"}
            source = "directed_sonar_match"
        else:
            source = req.source if req.source in ("directed_live_90", "shadow_gold_90") else "directed_live_90"
            min_conf = max(0.90, req.minConfidence)
            if float(req.visionScore) < min_conf:
                return 200, {
                    "saved": False,
                    "reason": "low_vision_confidence",
                    "detail": f"Vision {req.visionScore*100:.0f}% < {min_conf*100:.0f}% threshold",
                }

        with self._lock:
            last_ring = self._ring[-1] if self._ring else None
            ring_len = len(self._ring)
            cal_db = self._calibrated_noise_db
            cal_tier = self._calibrated_env_tier
            cur_db = self._current_noise_db
            cur_gated = self._current_noise_gated
            clipped = any(f.clipped for f in list(self._ring)[-WINDOW_FRAMES:])

        if clipped:
            return 200, {"saved": False, "reason": "clipping", "detail": "Lower speaker volume and repeat."}
        l_snr = float(left_snr_db if left_snr_db is not None else (last_ring.left_snr_db if last_ring else 0.0))
        r_snr = float(right_snr_db if right_snr_db is not None else (last_ring.right_snr_db if last_ring else 0.0))
        if not np.isfinite([l_snr, r_snr]).all() or min(l_snr, r_snr) < float(req.minSnrDb):
            return 200, {
                "saved": False,
                "reason": "low_snr",
                "detail": f"SNR too low (L {l_snr:.0f} / R {r_snr:.0f} dB < {req.minSnrDb:.0f} dB)",
                "leftSnrDb": round(l_snr, 1),
                "rightSnrDb": round(r_snr, 1),
            }

        thresh_db = DISTURBANCE_DELTA_DB.get(cal_tier, 8.0)
        if not is_hn and eff_label != "idle" and (cur_gated or (cur_db - cal_db) > thresh_db):
            return 200, {
                "saved": False,
                "reason": "disturbance",
                "detail": f"Ambient noise spike (+{cur_db - cal_db:.1f} dB)",
                "noiseDeltaDb": round(cur_db - cal_db, 1),
            }

        used_live_burst = False
        if burst is not None and np.asarray(burst["doppler_l"]).shape[0] == WINDOW_FRAMES:
            dop_l = np.asarray(burst["doppler_l"], dtype=np.float32)
            dop_r = np.asarray(burst["doppler_r"], dtype=np.float32)
            z_fast = np.asarray(burst["complex_fast"], dtype=np.complex64)
            room_mu = np.asarray(burst["room_mu"], dtype=np.float32)
            room_sigma = np.asarray(burst["room_sigma"], dtype=np.float32)
            dl_mu = float(burst["doppler_l_mu"])
            dr_mu = float(burst["doppler_r_mu"])
            env_tier = str(burst.get("envTier", cal_tier))
            used_live_burst = True
        elif ring_len >= WINDOW_FRAMES:
            frames = self._slice_window(req.peakOffsetMs, use_latest_tail=(eff_label in ("hold", "idle") or is_hn))
            if len(frames) < WINDOW_FRAMES:
                return 409, {"saved": False, "error": "Ring buffer warming up"}
            dop_l = np.stack([f.doppler_l for f in frames], axis=0).astype(np.float32)
            dop_r = np.stack([f.doppler_r for f in frames], axis=0).astype(np.float32)
            z_fast = np.stack([f.z_fast for f in frames], axis=0).astype(np.complex64)
            last_f = frames[-1]
            room_mu = last_f.room_mu
            room_sigma = last_f.room_sigma
            dl_mu = float(last_f.doppler_l_mu)
            dr_mu = float(last_f.doppler_r_mu)
            env_tier = str(cal_tier)
            if eff_label != "hold" and eff_label != "idle" and not is_hn:
                dop_l, dop_r, z_fast, _ = center_burst_on_peak(dop_l, dop_r, z_fast, dl_mu, dr_mu)
        else:
            return 409, {"saved": False, "error": "No live burst or ring buffer available"}

        dl_o = np.sum(dop_l[:, :12], axis=1) + np.sum(dop_l[:, 20:], axis=1)
        dr_o = np.sum(dop_r[:, :12], axis=1) + np.sum(dop_r[:, 20:], axis=1)
        peak_ratio = round(float(np.max(np.maximum(dl_o / max(dl_mu, 1e-6), dr_o / max(dr_mu, 1e-6)))), 2)

        has_vk = False
        vk_arr = np.zeros((WINDOW_FRAMES, 4), dtype=np.float32)
        if req.visionKinematics is not None:
            cand = np.asarray(req.visionKinematics, dtype=np.float32)
            if cand.shape == (WINDOW_FRAMES, 4) and np.all(np.isfinite(cand)):
                vk_arr = cand
                has_vk = True

        if not self.mock_audio and eff_label != "idle":
            if not (req.visionVerified and req.handDetected and req.sweetSpotFrames >= 5 and has_vk):
                return 200, {"saved": False, "detail": "Keep the whole hand in the camera guide."}
            if eff_label != "hold" and np.ptp(vk_arr, axis=0).max() < 1e-5:
                return 200, {"saved": False, "detail": "No visible motion. Repeat the full gesture."}
            if not all(np.isfinite(a).all() for a in (dop_l, dop_r, z_fast)):
                return 200, {"saved": False, "detail": "Invalid signal. Calibrate and retry."}

        room = _sanitize_token(req.room)
        user = _sanitize_token(req.user)
        sublabel = "hard_negative" if is_hn else eff_label
        bucket_key = "hard_negative" if is_hn else eff_label
        stats_before = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        rep_idx = int(stats_before["counts"].get(bucket_key, 0))
        ts = int(time.time() * 1000)
        if req.repsPerClass is not None and rep_idx >= req.repsPerClass:
            return 200, {"saved": False, "reason": "cap_reached", "detail": "Cap reached"}
        tag = "dirsn" if source == "directed_sonar_match" else ("dir90" if source == "directed_live_90" else "shg90")
        clip_id = f"{room}_{user}_{tag}_{sublabel}_{rep_idx:03d}_{ts}"
        rel_path = f"{room}/{eff_label}/{clip_id}.npz"
        abs_path = self.recordings_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)

        predicted_before = (req.predictedBefore or "").strip() or (
            str(burst.get("predictedLabel", "idle")) if burst is not None else "idle"
        )
        was_correct = int(req.wasCorrect) if req.wasCorrect is not None else (1 if predicted_before == eff_label else 0)

        arrays = dict(
            doppler_l=dop_l,
            doppler_r=dop_r,
            complex_fast=z_fast,
            complex_slow=np.zeros((WINDOW_FRAMES, max(1, z_fast.shape[1] // 2)), dtype=np.complex64),
            subframe_kinematics=np.zeros((WINDOW_FRAMES, 4, 8), dtype=np.float32),
            room_mu=room_mu,
            room_sigma=room_sigma,
            doppler_l_mu=np.float32(dl_mu),
            doppler_r_mu=np.float32(dr_mu),
            hand_cm_est=np.float32(-1.0),
            active_environment=np.asarray(env_tier),
            env_tier=np.asarray(env_tier),
            disturbance_auto=np.asarray(0),
            ambient_noise_db=np.float32(round(cur_db, 2)),
            engine_version=np.asarray(ENGINE_VERSION),
            vision_verified=np.asarray(bool(req.visionVerified)),
            vision_score=np.float32(req.visionScore),
            vision_hand_scale=np.float32(req.visionHandScale),
            peak_offset_ms=np.float32(req.peakOffsetMs),
            vision_kinematics=vk_arr,
            has_vision_kinematics=np.asarray(has_vk),
            source=np.asarray(source),
            predicted_before=np.asarray(predicted_before),
            was_correct=np.asarray(was_correct),
        )
        save_locked(self.recordings_dir, arrays,
            {
                "path": rel_path,
                "label": eff_label,
                "sublabel": sublabel,
                "room": room,
                "user": user,
                "active_environment": env_tier,
                "ambient_noise_db": round(cur_db, 2),
                "hand_cm": -1.0,
                "rep": rep_idx,
                "left_snr_db": round(l_snr, 1),
                "right_snr_db": round(r_snr, 1),
                "engine_version": ENGINE_VERSION,
                "vision_verified": "1" if req.visionVerified else "0",
                "vision_score": round(float(req.visionScore), 3),
                "env_tier": env_tier,
                "disturbance_auto": "0",
                "source": source,
                "predicted_before": predicted_before,
                "was_correct": str(was_correct),
            }
        )
        with self._lock:
            self._saved_stack.append((abs_path, rel_path, room, user))
            self._clip_meta_by_path[rel_path] = {"peakRatio": peak_ratio, "timestamp": ts}
            self._vk_flag_cache[rel_path] = has_vk
            if used_live_burst and req.burstId:
                self._directed_bursts.append(req.burstId)

        saved_clip = {
            "clipId": clip_id,
            "label": bucket_key,
            "sublabel": sublabel,
            "visionScore": round(float(req.visionScore), 3),
            "envTier": env_tier,
            "leftSnrDb": round(l_snr, 1),
            "rightSnrDb": round(r_snr, 1),
            "peakRatio": peak_ratio,
            "timestamp": ts,
            "source": source,
            "disturbanceAuto": 0,
        }
        stats_after = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        return 200, {
            "saved": True,
            "usedLiveBurst": used_live_burst,
            "clipId": clip_id,
            "path": rel_path,
            "envTier": env_tier,
            "peakRatio": peak_ratio,
            "leftSnrDb": round(l_snr, 1),
            "rightSnrDb": round(r_snr, 1),
            "source": source,
            "predictedBefore": predicted_before,
            "wasCorrect": was_correct,
            "savedClip": saved_clip,
            "counts": stats_after["counts"],
            "totalClips": stats_after["totalClips"],
            "directedGoldCount": stats_after["directedGoldCount"],
            "recentClips": stats_after["recentClips"],
        }

    @_serialized
    def save_clip(self, req: SaveClipRequest) -> tuple[int, dict[str, Any]]:
        is_hard_neg_alias = req.label == "hard_negative"
        eff_label = "idle" if is_hard_neg_alias else req.label
        if eff_label not in PING_GESTURES:
            return 400, {"saved": False, "error": f"Invalid label '{req.label}'"}

        room = _sanitize_token(req.room)
        user = _sanitize_token(req.user)
        is_auto_hn = bool(req.isAutoHardNeg and (is_hard_neg_alias or req.sublabel == "hard_negative"))
        if is_auto_hn:
            sublabel = "hostel_ambient_auto"
            disturbance_auto = "1"
        elif is_hard_neg_alias or (req.sublabel or "") == "hard_negative":
            sublabel = "hard_negative"
            disturbance_auto = "0"
        else:
            sublabel = eff_label
            disturbance_auto = "0"

        is_any_hn = sublabel in HARD_NEG_SUBLABELS
        use_tail = eff_label in ("hold", "idle") or is_any_hn
        frames = self._slice_window(req.peakOffsetMs, use_latest_tail=use_tail)
        if len(frames) != WINDOW_FRAMES:
            return 409, {
                "saved": False,
                "error": f"Ring buffer warming up ({len(frames)}/{WINDOW_FRAMES} frames). Wait ~2s and retry.",
            }

        if any(f.clipped for f in frames):
            return 200, {"saved": False, "reason": "clipping", "detail": "Lower speaker volume and retry."}

        dop_l = np.stack([f.doppler_l for f in frames], axis=0).astype(np.float32)
        dop_r = np.stack([f.doppler_r for f in frames], axis=0).astype(np.float32)
        z_fast = np.stack([f.z_fast for f in frames], axis=0).astype(np.complex64)
        z_slow = np.stack([f.z_slow for f in frames], axis=0).astype(np.complex64)
        sub_kin = np.stack([f.subframe_kinematics for f in frames], axis=0).astype(np.float32)

        if not (
            np.all(np.isfinite(dop_l))
            and np.all(np.isfinite(dop_r))
            and np.all(np.isfinite(z_fast))
            and np.all(np.isfinite(z_slow))
        ):
            return 422, {"saved": False, "error": "Acoustic frame contains non-finite values."}

        last = frames[-1]
        if (not self.mock_audio) and last.right_snr_db < 12.0:
            return 422, {
                "saved": False,
                "error": f"Low ultrasonic SNR ({last.right_snr_db:.1f} dB < 12 dB). Raise volume & set Mic Mode to Standard.",
            }
        energy_std = float(np.std(dop_l) + np.std(dop_r) + np.std(np.abs(z_fast)))
        if energy_std <= 1e-8:
            return 422, {"saved": False, "error": "Silent or dead audio stream detected."}

        amb_vals = np.asarray([f.ambient_noise_db for f in frames], dtype=np.float64)
        amb_db = float(np.median(amb_vals))
        mean_db = float(np.mean(amb_vals))
        p90_db = float(np.percentile(amb_vals, 90))
        noise_gated_ratio = float(np.mean([1.0 if f.noise_gated else 0.0 for f in frames]))
        med_guard_ratio = float(np.median([f.ultrasonic_guard_ratio for f in frames]))

        with self._lock:
            env_tier = self._calibrated_env_tier if self._has_baseline else classify_env_tier(amb_db)
            baseline_db = self._calibrated_noise_db if self._has_baseline else amb_db

        delta_db = max(mean_db - baseline_db, p90_db - baseline_db)
        delta_thresh = DISTURBANCE_DELTA_DB.get(env_tier, 8.0)

        # Hostel Disturbance Guard (bypassed cleanly for hard_negative / auto-salvage)
        if not is_any_hn:
            swamped = (
                eff_label not in ("idle", "hold")
                and med_guard_ratio < 0.85
                and delta_db > 3.0
            )
            if noise_gated_ratio > NOISE_GATED_RATIO_MAX or delta_db > delta_thresh or swamped:
                reasons: list[str] = []
                if noise_gated_ratio > NOISE_GATED_RATIO_MAX:
                    reasons.append(f"noise-gated {int(round(noise_gated_ratio * 100))}% > 15%")
                if delta_db > delta_thresh:
                    reasons.append(f"noise spike +{delta_db:.1f} dB > +{delta_thresh:.0f} dB ({env_tier})")
                if swamped:
                    reasons.append(f"broadband swamp (guard {med_guard_ratio:.2f}×)")
                with self._lock:
                    self._last_disturbed_ms = time.time() * 1000.0
                return 200, {
                    "saved": False,
                    "reason": "disturbance",
                    "detail": "; ".join(reasons),
                    "noiseDeltaDb": round(delta_db, 1),
                    "noiseGatedRatio": round(noise_gated_ratio, 3),
                    "envTier": env_tier,
                }

        peak_ratio = round(float(max(f.doppler_ratio for f in frames)), 2)
        ts = int(time.time() * 1000)
        stats_before = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        bucket_key = "hard_negative" if is_any_hn else eff_label
        rep_idx = int(stats_before["counts"].get(bucket_key, 0))
        clip_id = f"{room}_{user}_{sublabel}_{rep_idx:03d}_{ts}"
        rel_path = f"{room}/{eff_label}/{clip_id}.npz"
        abs_path = self.recordings_dir / rel_path

        has_vk = False
        vk_arr = np.zeros((WINDOW_FRAMES, 4), dtype=np.float32)
        if req.visionKinematics is not None:
            cand = np.asarray(req.visionKinematics, dtype=np.float32)
            if cand.shape == (WINDOW_FRAMES, 4) and np.all(np.isfinite(cand)):
                vk_arr = cand
                has_vk = True

        if not req.dryRun:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            arrays = dict(
                doppler_l=dop_l,
                doppler_r=dop_r,
                complex_fast=z_fast,
                complex_slow=z_slow,
                subframe_kinematics=sub_kin,
                room_mu=last.room_mu,
                room_sigma=last.room_sigma,
                doppler_l_mu=np.float32(last.doppler_l_mu),
                doppler_r_mu=np.float32(last.doppler_r_mu),
                hand_cm_est=np.float32(-1.0),
                active_environment=np.asarray(last.active_environment),
                env_tier=np.asarray(env_tier),
                disturbance_auto=np.asarray(int(disturbance_auto)),
                ambient_noise_db=np.float32(round(amb_db, 2)),
                engine_version=np.asarray(ENGINE_VERSION),
                vision_verified=np.asarray(bool(req.visionVerified)),
                vision_score=np.float32(req.visionScore),
                vision_hand_scale=np.float32(req.visionHandScale),
                peak_offset_ms=np.float32(req.peakOffsetMs),
                vision_kinematics=vk_arr,
                has_vision_kinematics=np.asarray(has_vk),
            )
            save_locked(self.recordings_dir, arrays,
                {
                    "path": rel_path,
                    "label": eff_label,
                    "sublabel": sublabel,
                    "room": room,
                    "user": user,
                    "active_environment": last.active_environment,
                    "ambient_noise_db": round(amb_db, 2),
                    "hand_cm": -1.0,
                    "rep": rep_idx,
                    "left_snr_db": round(last.left_snr_db, 1),
                    "right_snr_db": round(last.right_snr_db, 1),
                    "engine_version": ENGINE_VERSION,
                    "vision_verified": "1" if req.visionVerified else "0",
                    "vision_score": round(float(req.visionScore), 3),
                    "env_tier": env_tier,
                    "disturbance_auto": disturbance_auto,
                    "source": req.source or "studio",
                    "predicted_before": req.predictedBefore or "",
                    "was_correct": "" if req.wasCorrect is None else str(int(req.wasCorrect)),
                }
            )
            with self._lock:
                self._saved_stack.append((abs_path, rel_path, room, user))
                self._clip_meta_by_path[rel_path] = {"peakRatio": peak_ratio, "timestamp": ts}
                self._vk_flag_cache[rel_path] = has_vk

        saved_clip = {
            "clipId": clip_id,
            "label": bucket_key,
            "sublabel": sublabel,
            "visionScore": round(float(req.visionScore), 3),
            "envTier": env_tier,
            "leftSnrDb": round(last.left_snr_db, 1),
            "rightSnrDb": round(last.right_snr_db, 1),
            "peakRatio": peak_ratio,
            "timestamp": ts,
            "disturbanceAuto": int(disturbance_auto),
        }
        stats_after = self.get_dataset_stats(room=room, user=user, engine=ENGINE_VERSION)
        return 200, {
            "saved": True,
            "dryRun": req.dryRun,
            "clipId": clip_id,
            "path": rel_path,
            "envTier": env_tier,
            "disturbanceAuto": int(disturbance_auto),
            "peakRatio": peak_ratio,
            "leftSnrDb": round(last.left_snr_db, 1),
            "rightSnrDb": round(last.right_snr_db, 1),
            "savedClip": saved_clip,
            "counts": stats_after["counts"],
            "totalClips": stats_after["totalClips"],
            "recentClips": stats_after["recentClips"],
        }

    @_serialized
    def delete_last_clip(
        self,
        room: str | None = None,
        user: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        room_f = _sanitize_token(room) if (room and room != "all") else None
        user_f = _sanitize_token(user) if (user and user != "all") else None

        target: tuple[Path, str, str, str] | None = None
        with self._lock:
            for idx in range(len(self._saved_stack) - 1, -1, -1):
                item = self._saved_stack[idx]
                if (room_f is None or item[2] == room_f) and (user_f is None or item[3] == user_f):
                    target = self._saved_stack[idx]
                    break

        rows = self._read_manifest_rows()
        if target is None:
            match_idx = -1
            for idx in range(len(rows) - 1, -1, -1):
                r = rows[idx]
                if (room_f is None or r.get("room") == room_f) and (user_f is None or r.get("user") == user_f):
                    match_idx = idx
                    break
            if match_idx < 0:
                return 404, {"deleted": False, "error": "No saved clip to undo."}
            last_row = rows.pop(match_idx)
            rel_path = str(last_row.get("path", ""))
            abs_path = self.recordings_dir / rel_path
        else:
            abs_path, rel_path, _, _ = target
            rows = [r for r in rows if r.get("path") != rel_path]

        # Commit metadata first. A failed rewrite must leave the original clip usable.
        self._write_manifest_rows(rows)
        if abs_path.is_file():
            try:
                archive = self.recordings_dir / ".undone"
                archive.mkdir(exist_ok=True)
                abs_path.replace(archive / f"{time.time_ns()}_{abs_path.name}")
            except OSError:
                logger.warning("Undo kept unindexed clip %s", abs_path, exc_info=True)

        with self._lock:
            if target is not None:
                self._saved_stack.remove(target)
            self._clip_meta_by_path.pop(rel_path, None)
        stats = self.get_dataset_stats(room=room_f, user=user_f, engine=ENGINE_VERSION)
        return 200, {
            "deleted": True,
            "path": rel_path,
            "counts": stats["counts"],
            "totalClips": stats["totalClips"],
            "recentClips": stats["recentClips"],
            "canUndo": stats["canUndo"],
        }

    def get_retrain_status(self) -> dict[str, Any]:
        with self._retrain_lock:
            elapsed = 0.0
            if self._retrain_started_at is not None:
                end = self._retrain_finished_at or time.time()
                elapsed = max(0.0, end - self._retrain_started_at)
            readiness: dict[str, Any] | None = None
            if self.readiness_path.is_file():
                try:
                    readiness = json.loads(self.readiness_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    readiness = None
            return {
                "status": self._retrain_status,
                "stage": self._retrain_stage,
                "elapsedSec": round(elapsed, 1),
                "logs": list(self._retrain_logs),
                "error": self._retrain_error,
                "readiness": readiness,
            }

    @property
    def readiness_path(self) -> Path:
        if self._base_readiness.parent.name != "reports":
            return self._base_readiness
        version = model_registry.active(self._base_readiness.parent.parent)
        return version / "reports" / self._base_readiness.name

    def start_retrain(self, req: RetrainRequest) -> tuple[int, dict[str, Any]]:
        with self._retrain_lock:
            if self._retrain_status == "running":
                return 409, {"started": False, "error": "Retrain job already running."}
            if not self.ml_python_path.is_file():
                return 500, {
                    "started": False,
                    "error": f"ML venv python not found at {self.ml_python_path}",
                }
            self._retrain_status = "running"
            self._retrain_stage = "Starting M4 MPS training..."
            self._retrain_started_at = time.time()
            self._retrain_finished_at = None
            self._retrain_error = None
            self._retrain_logs.clear()

        def _worker() -> None:
            root = self.reports_dir.parent
            try:
                run = model_registry.stage(root, self.recordings_dir, req.quickRefresh)
            except Exception as exc:
                with self._retrain_lock:
                    self._retrain_status = "error"
                    self._retrain_error = str(exc)
                    self._retrain_finished_at = time.time()
                return
            cmd = [
                str(self.ml_python_path),
                "-m",
                "ping_ml.phase6_eval",
                "--data-dir",
                str(self.recordings_dir.resolve()),
                "--artifacts-dir",
                str(run / "artifacts"),
                "--reports-dir",
                str(run / "reports"),
                "--engine-version",
                req.engineVersion,
                "--aug-factor",
                str(req.augFactor),
                "--ft-epochs",
                str(req.ftEpochs),
                "--device",
                "auto",
                "--exclude-shadow",
            ]
            if req.roomFilter:
                cmd.extend(["--room-filter", req.roomFilter])
            if req.envTierFilter and req.envTierFilter != "all":
                cmd.extend(["--env-tier-filter", req.envTierFilter])
            if req.quickRefresh:
                cmd.append("--quick-refresh")
            elif req.deepOptimize:
                cmd.append("--deep-optimize")
            env_map = dict(os.environ)
            env_map.setdefault("OMP_NUM_THREADS", "1")
            env_map.setdefault("OPENBLAS_NUM_THREADS", "1")
            env_map.setdefault("MKL_NUM_THREADS", "1")
            env_map.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env_map,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    with self._retrain_lock:
                        self._retrain_logs.append(line)
                        if line.startswith("[") and "]" in line:
                            self._retrain_stage = line
                rc = proc.wait()
                if rc == 0:
                    model_registry.promote(root, run, self.recordings_dir, self._on_retrain_complete)
                    with self._retrain_lock:
                        self._retrain_status = "done"
                        self._retrain_stage = "Done · Model hot-reloaded"
                        self._retrain_finished_at = time.time()
                else:
                    with self._retrain_lock:
                        self._retrain_status = "error"
                        self._retrain_stage = f"Failed (exit {rc})"
                        self._retrain_error = f"Training subprocess exited with code {rc}"
                        self._retrain_finished_at = time.time()
            except model_registry.Retained as exc:
                with self._retrain_lock:
                    self._retrain_status = "retained"
                    self._retrain_stage = str(exc)
                    self._retrain_finished_at = time.time()
            except Exception as exc:
                with self._retrain_lock:
                    self._retrain_status = "error"
                    self._retrain_stage = "Error"
                    self._retrain_error = str(exc)
                    self._retrain_finished_at = time.time()

        th = threading.Thread(target=_worker, name="ping-studio-retrain", daemon=True)
        self._retrain_thread = th
        th.start()
        return 202, {"started": True, "status": "running"}
