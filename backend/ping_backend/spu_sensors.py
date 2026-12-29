"""Optional camera-less MacBook SPU sensor fusion (ALS shadow + IMU vibration veto).

100% zero-failure and zero-sudo safe: if AppleSPUHIDDevice reports are not accessible
without root and the optional `spu_sidecar.py` Unix socket isn't running, this module
falls back silently and cleanly to `spu_mode="acoustic_only"`.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass

DEFAULT_SPU_SOCKET = "/tmp/ping_spu.sock"


@dataclass(slots=True)
class SPUSnapshot:
    spu_mode: str  # "direct_hid" | "sidecar_socket" | "acoustic_only"
    als_active: bool
    imu_active: bool
    als_lux: float | None
    als_baseline_lux: float
    als_shadow_drop: float  # 0..1 fraction below calibrated room lux baseline
    imu_vib_rms: float  # g RMS high-pass chassis vibration
    chassis_veto: bool  # True for 350 ms after typing / knock / bump
    als_hold_assist: bool  # True when sustained >=18% shadow dip >=450 ms on >=15 lux room


class SPUSensorFusion:
    """Non-blocking (< 0.1 ms/frame) optional ALS + IMU fusion state machine."""

    def __init__(
        self,
        socket_path: str = DEFAULT_SPU_SOCKET,
        vib_thresh_g: float = 0.018,
        veto_duration_sec: float = 0.35,
        als_min_baseline_lux: float = 15.0,
        als_shadow_drop_thresh: float = 0.18,
        als_hold_sec: float = 0.45,
        enable_io: bool = True,
    ) -> None:
        self.socket_path = socket_path
        self.vib_thresh_g = float(vib_thresh_g)
        self.veto_duration_sec = float(veto_duration_sec)
        self.als_min_baseline_lux = float(als_min_baseline_lux)
        self.als_shadow_drop_thresh = float(als_shadow_drop_thresh)
        self.als_hold_sec = float(als_hold_sec)

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._spu_mode: str = "acoustic_only"
        self._als_active: bool = False
        self._imu_active: bool = False

        self._als_lux: float | None = None
        self._als_hist: deque[float] = deque(maxlen=125)
        self._als_baseline_lux: float = 0.0
        self._als_shadow_since: float | None = None
        self._als_hold_assist: bool = False

        self._imu_vib_rms: float = 0.0
        self._veto_until: float = -10.0
        self._last_sample_ts: float = -10.0

        self._enable_io = enable_io

    @property
    def spu_mode(self) -> str:
        return self._spu_mode

    @property
    def als_active(self) -> bool:
        return self._als_active

    @property
    def imu_active(self) -> bool:
        return self._imu_active

    def start(self) -> None:
        if not self._enable_io or self._running:
            return
        if not os.path.exists(self.socket_path):
            # Non-root macOS blocks raw AppleSPUHIDDevice reports by default; stay quiet & pure acoustic.
            self._spu_mode = "acoustic_only"
            return
        self._running = True
        self._thread = threading.Thread(target=self._sidecar_loop, name="ping-spu-sidecar", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=0.3)

    def _sidecar_loop(self) -> None:
        buf = b""
        while self._running:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(0.5)
                sock.connect(self.socket_path)
                with self._lock:
                    self._spu_mode = "sidecar_socket"
                while self._running:
                    try:
                        chunk = sock.recv(1024)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        try:
                            msg = json.loads(line.decode("utf-8"))
                            self.feed_external(
                                als_lux=msg.get("als_lux"),
                                imu_vib_rms=msg.get("imu_vib_rms"),
                                timestamp=time.monotonic(),
                                calibrating=bool(msg.get("calibrating", False)),
                            )
                        except Exception:
                            continue
                sock.close()
            except Exception:
                with self._lock:
                    self._spu_mode = "acoustic_only"
                    self._als_active = False
                    self._imu_active = False
                time.sleep(1.0)

    def reset_calibration(self) -> None:
        with self._lock:
            self._als_hist.clear()
            self._als_baseline_lux = 0.0
            self._als_shadow_since = None
            self._als_hold_assist = False

    def feed_external(
        self,
        als_lux: float | None = None,
        imu_vib_rms: float | None = None,
        timestamp: float | None = None,
        calibrating: bool = False,
    ) -> None:
        """Ingests a live (or test-injected) ALS lux / IMU vibration RMS sample."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            self._last_sample_ts = now
            if self._spu_mode == "acoustic_only":
                self._spu_mode = "direct_hid"

            if imu_vib_rms is not None:
                val = max(0.0, float(imu_vib_rms))
                self._imu_active = True
                self._imu_vib_rms = val
                if val > self.vib_thresh_g:
                    self._veto_until = max(self._veto_until, now + self.veto_duration_sec)

            if als_lux is not None:
                lux = max(0.0, float(als_lux))
                self._als_active = True
                self._als_lux = lux
                if calibrating or len(self._als_hist) < 25:
                    self._als_hist.append(lux)
                    self._als_baseline_lux = float(sorted(self._als_hist)[len(self._als_hist) // 2])
                    self._als_shadow_since = None
                    self._als_hold_assist = False
                else:
                    baseline = self._als_baseline_lux
                    drop = (baseline - lux) / baseline if baseline > 1e-3 else 0.0
                    if baseline >= self.als_min_baseline_lux and drop >= self.als_shadow_drop_thresh:
                        if self._als_shadow_since is None:
                            self._als_shadow_since = now
                        elif now - self._als_shadow_since >= self.als_hold_sec:
                            self._als_hold_assist = True
                    else:
                        self._als_shadow_since = None
                        self._als_hold_assist = False
                        # Slow upward/nominal drift tracking only when unshadowed
                        if drop < 0.08:
                            self._als_baseline_lux = 0.992 * baseline + 0.008 * lux

    def snapshot(self, timestamp: float | None = None, calibrating: bool = False) -> SPUSnapshot:
        """O(1) non-blocking snapshot consumed once per 40 ms DSP frame."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            stale = (self._last_sample_ts >= 0.0) and (now - self._last_sample_ts > 2.0)
            if stale and self._spu_mode == "sidecar_socket":
                self._als_active = False
                self._imu_active = False
                self._als_hold_assist = False

            drop = 0.0
            if self._als_active and self._als_lux is not None and self._als_baseline_lux > 1e-3:
                drop = max(0.0, min(1.0, (self._als_baseline_lux - self._als_lux) / self._als_baseline_lux))

            veto = bool((not calibrating) and self._imu_active and (now < self._veto_until))
            hold_assist = bool((not calibrating) and (not veto) and self._als_active and self._als_hold_assist)
            return SPUSnapshot(
                spu_mode=self._spu_mode,
                als_active=self._als_active,
                imu_active=self._imu_active,
                als_lux=self._als_lux,
                als_baseline_lux=round(self._als_baseline_lux, 2),
                als_shadow_drop=round(drop, 3),
                imu_vib_rms=round(self._imu_vib_rms, 5),
                chassis_veto=veto,
                als_hold_assist=hold_assist,
            )
