"""Optional privileged macOS AppleSPUHIDDevice sidecar for Ping (run manually with sudo).

Streams JSON lines (`{"als_lux": ..., "imu_vib_rms": ...}`) over `/tmp/ping_spu.sock`
so the non-root Ping backend stays 100% unprivileged and crash-proof.
NOTE: Ping works cleanly in pure acoustic mode when this sidecar is not running.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time

SOCK_PATH = "/tmp/ping_spu.sock"


def main() -> None:
    if sys.platform != "darwin":
        print("spu_sidecar.py is macOS-only; exiting cleanly.")
        return

    print(
        f"Starting optional Ping SPU sidecar placeholder on {SOCK_PATH}.\n"
        "On Apple Silicon macOS, raw AppleSPUHIDDevice report parsing requires root + "
        "model-specific HID report descriptors.\n"
        "Press Ctrl+C to stop. Ping backend falls back to pure acoustic mode automatically."
    )
    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK_PATH)
    os.chmod(SOCK_PATH, 0o666)
    srv.listen(2)
    srv.settimeout(0.5)

    stop = False

    def _sig(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while not stop:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            try:
                conn.sendall((json.dumps({"status": "connected"}) + "\n").encode("utf-8"))
                while not stop:
                    time.sleep(0.1)
            except OSError:
                pass
            finally:
                conn.close()
    finally:
        srv.close()
        if os.path.exists(SOCK_PATH):
            os.unlink(SOCK_PATH)


if __name__ == "__main__":
    main()
