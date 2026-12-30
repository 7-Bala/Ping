"""Phase 7 Cross-Modal Teacher-Student Studio: 4.0s sonar ring buffer, peak slicing & async retrain."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .features import WINDOW_FRAMES
from .schemas import PING_GESTURES
from .sonar_engine import SonarFrame

logger = logging.getLogger(__name__)

ENGINE_VERSION = "phase6_100hz"

MANIFEST_FIELDS: tuple[str, ...] = (
    "path",
    "label",
    "sublabel",
    "room",
    "user",
    "active_environment",
    "ambient_noise_db",
    "hand_cm",
    "rep",
    "left_snr_db",
    "right_snr_db",
    "engine_version",
    "vision_verified",
    "vision_score",
)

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
    room_mu: np.ndarray
    room_sigma: np.ndarray
    doppler_l_mu: float
    doppler_r_mu: float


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
    dryRun: bool = False


class RetrainRequest(BaseModel):
    engineVersion: str = ENGINE_VERSION
    roomFilter: str | None = None
    augFactor: int = Field(default=12, ge=1, le=24)
    ftEpochs: int = Field(default=26, ge=4, le=80)


def _sanitize_token(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw.strip())
    return cleaned.strip("_") or "default"


class StudioManager:
    """Owns the 4.0s acoustic ring buffer, manifest persistence, undo stack & async M4 retraining."""

    def __init__(
        self,
        recordings_dir: str | Path,
        readiness_path: str | Path,
        ml_python_path: str | Path,
        mock_audio: bool = False,
        on_retrain_complete: Any | None = None,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self.readiness_path = Path(readiness_path)
        self.ml_python_path = Path(ml_python_path)
        self.mock_audio = bool(mock_audio)
        self._on_retrain_complete = on_retrain_complete

        self._ring: deque[BufferedSonarFrame] = deque(maxlen=100)  # 4.0 s @ 25 Hz
        self._lock = threading.Lock()
        self._saved_stack: list[tuple[Path, str]] = []  # (abs_path, rel_path)

        # Async retrain subprocess state
        self._retrain_lock = threading.Lock()
        self._retrain_status: str = "idle"  # idle | running | done | error
        self._retrain_stage: str = "Idle"
        self._retrain_started_at: float | None = None
        self._retrain_finished_at: float | None = None
        self._retrain_logs: deque[str] = deque(maxlen=40)
        self._retrain_error: str | None = None
        self._retrain_thread: threading.Thread | None = None

    @property
    def ring_len(self) -> int:
        with self._lock:
            return len(self._ring)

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
        snap = BufferedSonarFrame(
            wall_time_ms=ts_ms,
            doppler_l=np.asarray(frame.doppler_spec_l, dtype=np.float32).copy(),
            doppler_r=np.asarray(frame.doppler_spec_r, dtype=np.float32).copy(),
            z_fast=np.asarray(frame.z_fast, dtype=np.complex64).copy(),
            z_slow=np.asarray(frame.z_slow, dtype=np.complex64).copy(),
            subframe_kinematics=np.asarray(frame.subframe_kinematics, dtype=np.float32).copy(),
            ultrasonic_guard_ratio=float(frame.ultrasonic_guard_ratio),
            left_snr_db=float(frame.left_snr_db),
            right_snr_db=float(frame.right_snr_db),
            ambient_noise_db=float(frame.ambient_noise_db),
            doppler_ratio=float(frame.doppler_ratio),
            active_environment=str(frame.active_environment),
            room_mu=np.asarray(room_mu, dtype=np.float32).copy(),
            room_sigma=np.asarray(room_sigma, dtype=np.float32).copy(),
            doppler_l_mu=float(doppler_l_mu),
            doppler_r_mu=float(doppler_r_mu),
        )
        with self._lock:
            self._ring.append(snap)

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
            return [dict(r) for r in reader]

    def _write_manifest_rows(self, rows: list[dict[str, Any]]) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        m_path = self.recordings_dir / "manifest.csv"
        with m_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_FIELDS))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})

    def _append_manifest_row(self, row: dict[str, Any]) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        m_path = self.recordings_dir / "manifest.csv"
        if not m_path.exists():
            self._write_manifest_rows([row])
            return
        with m_path.open("r", newline="", encoding="utf-8") as fh:
            first_line = fh.readline().strip()
        existing_cols = [c.strip() for c in first_line.split(",")] if first_line else []
        if existing_cols != list(MANIFEST_FIELDS):
            rows = self._read_manifest_rows()
            rows.append({k: str(row.get(k, "")) for k in MANIFEST_FIELDS})
            self._write_manifest_rows(rows)
            return
        with m_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_FIELDS))
            writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})

    def get_dataset_stats(
        self,
        room: str | None = None,
        engine: str | None = ENGINE_VERSION,
    ) -> dict[str, Any]:
        rows = self._read_manifest_rows()
        counts: dict[str, int] = {k: 0 for k in ALL_STUDIO_KEYS}
        total_engine = 0
        rooms_present: set[str] = set()
        for r in rows:
            r_eng = (r.get("engine_version") or "phase5_legacy").strip()
            r_room = (r.get("room") or "").strip()
            if engine and engine != "all" and r_eng != engine:
                continue
            if r_room:
                rooms_present.add(r_room)
            if room and room != "all" and r_room != room:
                continue
            lbl = (r.get("label") or "").strip()
            sub = (r.get("sublabel") or lbl).strip()
            key = "hard_negative" if sub == "hard_negative" else lbl
            if key in counts:
                counts[key] += 1
            total_engine += 1

        min_per_class = 6
        recommended_per_class = 15
        ready_to_train = all(counts[g] >= min_per_class for g in PING_GESTURES)
        readiness: dict[str, Any] | None = None
        if self.readiness_path.is_file():
            try:
                readiness = json.loads(self.readiness_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                readiness = None

        return {
            "room": room or "all",
            "engineVersion": engine or "all",
            "counts": counts,
            "totalClips": total_engine,
            "roomsPresent": sorted(rooms_present),
            "minPerClass": min_per_class,
            "recommendedPerClass": recommended_per_class,
            "readyToTrain": ready_to_train,
            "canUndo": bool(self._saved_stack),
            "readiness": readiness,
        }

    def save_clip(self, req: SaveClipRequest) -> tuple[int, dict[str, Any]]:
        if req.label not in PING_GESTURES:
            return 400, {"saved": False, "error": f"Invalid label '{req.label}'"}
        room = _sanitize_token(req.room)
        user = _sanitize_token(req.user)
        sublabel = _sanitize_token(req.sublabel or req.label)
        if sublabel != "hard_negative" and sublabel != req.label:
            sublabel = req.label

        use_tail = req.label in ("hold", "idle") or sublabel == "hard_negative"
        frames = self._slice_window(req.peakOffsetMs, use_latest_tail=use_tail)
        if len(frames) != WINDOW_FRAMES:
            return 409, {
                "saved": False,
                "error": f"Ring buffer warming up ({len(frames)}/{WINDOW_FRAMES} frames). Wait ~2s and retry.",
            }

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

        peak_ratio = round(float(max(f.doppler_ratio for f in frames)), 2)
        amb_db = round(float(np.median([f.ambient_noise_db for f in frames])), 2)
        ts = int(time.time() * 1000)
        stats_before = self.get_dataset_stats(room=room, engine=ENGINE_VERSION)
        rep_idx = int(stats_before["counts"].get("hard_negative" if sublabel == "hard_negative" else req.label, 0))
        clip_id = f"{room}_{user}_{sublabel}_{rep_idx:03d}_{ts}"
        rel_path = f"{room}/{req.label}/{clip_id}.npz"
        abs_path = self.recordings_dir / rel_path

        if not req.dryRun:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                abs_path,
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
                ambient_noise_db=np.float32(amb_db),
                engine_version=np.asarray(ENGINE_VERSION),
                vision_verified=np.asarray(bool(req.visionVerified)),
                vision_score=np.float32(req.visionScore),
                vision_hand_scale=np.float32(req.visionHandScale),
                peak_offset_ms=np.float32(req.peakOffsetMs),
            )
            self._append_manifest_row(
                {
                    "path": rel_path,
                    "label": req.label,
                    "sublabel": sublabel,
                    "room": room,
                    "user": user,
                    "active_environment": last.active_environment,
                    "ambient_noise_db": amb_db,
                    "hand_cm": -1.0,
                    "rep": rep_idx,
                    "left_snr_db": round(last.left_snr_db, 1),
                    "right_snr_db": round(last.right_snr_db, 1),
                    "engine_version": ENGINE_VERSION,
                    "vision_verified": "1" if req.visionVerified else "0",
                    "vision_score": round(float(req.visionScore), 3),
                }
            )
            with self._lock:
                self._saved_stack.append((abs_path, rel_path))

        stats_after = self.get_dataset_stats(room=room, engine=ENGINE_VERSION)
        return 200, {
            "saved": True,
            "dryRun": req.dryRun,
            "clipId": clip_id,
            "path": rel_path,
            "peakRatio": peak_ratio,
            "leftSnrDb": round(last.left_snr_db, 1),
            "rightSnrDb": round(last.right_snr_db, 1),
            "counts": stats_after["counts"],
            "totalClips": stats_after["totalClips"],
        }

    def delete_last_clip(self, room: str | None = None) -> tuple[int, dict[str, Any]]:
        with self._lock:
            target = self._saved_stack.pop() if self._saved_stack else None

        rows = self._read_manifest_rows()
        if target is None:
            if not rows:
                return 404, {"deleted": False, "error": "No saved clip to undo."}
            last_row = rows.pop()
            rel_path = str(last_row.get("path", ""))
            abs_path = self.recordings_dir / rel_path
            if abs_path.is_file():
                try:
                    abs_path.unlink()
                except OSError:
                    pass
            self._write_manifest_rows(rows)
        else:
            abs_path, rel_path = target
            if abs_path.is_file():
                try:
                    abs_path.unlink()
                except OSError:
                    pass
            new_rows = [r for r in rows if r.get("path") != rel_path]
            self._write_manifest_rows(new_rows)

        stats = self.get_dataset_stats(room=room, engine=ENGINE_VERSION)
        return 200, {
            "deleted": True,
            "path": rel_path,
            "counts": stats["counts"],
            "totalClips": stats["totalClips"],
            "canUndo": bool(self._saved_stack),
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
            cmd = [
                str(self.ml_python_path),
                "-m",
                "ping_ml.phase6_eval",
                "--data-dir",
                str(self.recordings_dir),
                "--engine-version",
                req.engineVersion,
                "--aug-factor",
                str(req.augFactor),
                "--ft-epochs",
                str(req.ftEpochs),
                "--device",
                "auto",
            ]
            if req.roomFilter:
                cmd.extend(["--room-filter", req.roomFilter])
            env_map = dict(__import__("os").environ)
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
                    if self._on_retrain_complete is not None:
                        try:
                            self._on_retrain_complete()
                        except Exception as exc:
                            logger.warning("Hot-reload callback failed: %s", exc)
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
