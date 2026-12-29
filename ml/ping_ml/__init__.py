"""Ping Phase 3 ML package built directly on Phase 2.6 `ping_backend`."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if _BACKEND_DIR.is_dir() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from ping_backend.schemas import PING_GESTURES, PingGesture  # noqa: E402

__all__ = ["PING_GESTURES", "PingGesture"]
