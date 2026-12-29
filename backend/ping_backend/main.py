"""CLI entry point for Ping's Phase 4 FastAPI ultrasonic sonar backend."""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from .config import (
    CLASSIFIER_MODES,
    DEFAULT_HYBRID_BUNDLE_PATH,
    DEFAULT_LIVE_ROOM_PROFILE_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PROTO_PATH,
    ENV_MODES,
    SonarConfig,
)
from .server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Ping ultrasonic sonar WebSocket server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic 48 kHz stereo CW+FMCW waveforms instead of live CoreAudio hardware",
    )
    parser.add_argument(
        "--env",
        choices=ENV_MODES,
        default="auto",
        help="Acoustic environment mode (default: auto)",
    )
    parser.add_argument(
        "--classifier",
        choices=CLASSIFIER_MODES,
        default=None,
        help="Gesture classifier engine: onnx or dsp (default: onnx when model exists)",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to PingNet ONNX model artifact",
    )
    parser.add_argument(
        "--proto-path",
        default=DEFAULT_PROTO_PATH,
        help="Path to Option B prototypes.npz adaptation bundle",
    )
    parser.add_argument(
        "--hybrid-bundle",
        default=DEFAULT_HYBRID_BUNDLE_PATH,
        help="Path to Phase 6 hybrid_bundle.npz (MiniROCKET + DTW + fusion weights)",
    )
    parser.add_argument(
        "--room-profile",
        default=DEFAULT_LIVE_ROOM_PROFILE_PATH,
        help="Path to persistent live_room_profile.npz (Viva Room Lock)",
    )
    parser.add_argument(
        "--no-spu",
        action="store_true",
        help="Disable optional MacBook SPU (ALS/IMU) sidecar listener",
    )
    parser.add_argument(
        "--tx-gain",
        type=float,
        default=0.72,
        help="Ultrasonic chirp transmit gain (0.05..0.85, default: 0.72)",
    )
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.mock:
        os.environ["PING_MOCK_AUDIO"] = "1"
    cfg = SonarConfig(
        tx_gain=max(0.05, min(0.85, args.tx_gain)),
        environment_mode=args.env,
        mock_audio=bool(args.mock),
        classifier_mode=args.classifier,
        model_path=args.model_path,
        proto_path=args.proto_path,
        hybrid_bundle_path=args.hybrid_bundle,
        live_room_profile_path=args.room_profile,
        enable_spu=not args.no_spu,
    )
    application = create_app(cfg)
    uvicorn.run(application, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
