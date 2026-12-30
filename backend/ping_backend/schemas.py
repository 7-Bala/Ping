"""Strict Pydantic telemetry schema matching `web/src/types/telemetry.ts`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import ClassifierMode, EnvironmentMode, EnvironmentName

PingGesture = Literal[
    "idle",
    "wave",
    "push",
    "pull",
    "hold",
    "double_tap",
    "orbit",
    "swipe",
]

PresenceState = Literal["absent", "approaching", "seated", "leaving"]
TxHealthStatus = Literal["optimal", "too_quiet", "clipping_or_limiter"]


class TxHealth(BaseModel):
    """Live speaker volume, clipping, and nonlinear IMD/DRC diagnostic."""

    status: TxHealthStatus = "optimal"
    peakAbs: float = 0.0
    imdDb: float = -45.0
    lSnrDb: float = 0.0
    rSnrDb: float = 0.0
    recommendation: str = "Signal clean — keep speaker volume near 70–80%."

PING_GESTURES: tuple[PingGesture, ...] = (
    "idle",
    "wave",
    "push",
    "pull",
    "hold",
    "double_tap",
    "orbit",
    "swipe",
)


class PingTelemetry(BaseModel):
    """Exact camelCase payload streamed to the Phase 1 frontend over `/ws/ping`."""

    model_config = ConfigDict(populate_by_name=True)

    gesture: PingGesture
    confidence: float = Field(ge=0.0, le=1.0)
    classProbabilities: dict[PingGesture, float]
    presenceState: PresenceState
    handCm: float | None = Field(default=None, ge=10.0, le=90.0)
    handVelCms: float = 0.0
    breathingBpm: float = Field(ge=6.0, le=30.0)
    breathingPhase: float = Field(ge=0.0, le=6.283185307179586 + 1e-6)
    breathingValid: bool
    calibrating: bool
    calibrationProgress: float = Field(ge=0.0, le=1.0)
    latencyMs: float = Field(ge=0.0)
    sonarRow: list[float] = Field(min_length=64, max_length=64)

    # Phase 2.5 noise-immunity & adaptive environment diagnostics (backward compatible)
    environmentMode: EnvironmentMode = "auto"
    activeEnvironment: EnvironmentName = "balanced"
    ambientNoiseDb: float = -60.0
    peakProminence: float = 0.0
    handLocked: bool = False
    noiseGated: bool = False

    # Phase 4 live ONNX Runtime classifier & Option B adaptation diagnostics
    classifierMode: ClassifierMode = "dsp"
    onnxAvailable: bool = False
    adaptedShotCount: int = 0

    # Phase 6 optional MacBook SPU sensor fusion & persistent Viva Room Lock status
    alsActive: bool = False
    imuActive: bool = False
    chassisVeto: bool = False
    roomProfileLoaded: bool = False

    # Phase 6.5 live gate & shot capture diagnostics
    gateStatus: str = "Ready"
    lastShotPeakRatio: float = 0.0

    # Phase 7.5 calibrated room acoustic tier & noise baseline
    calibratedEnvTier: EnvironmentName = "balanced"
    calibratedNoiseDb: float = -60.0

    # Phase 9 Fan/Clutter DSP Shield, txHealth & Live Feedback burst pointer
    nearFieldRatio: float = 1.0
    farFieldClutterDb: float = -60.0
    fanDetectedHz: float | None = None
    clutterSuppressionDb: float = 0.0
    txHealth: TxHealth = Field(default_factory=TxHealth)
    lastBurstId: str | None = None
    lastBurstConfidence: float = 0.0

    @model_validator(mode="after")
    def _validate_probabilities(self) -> PingTelemetry:
        for g in PING_GESTURES:
            val = self.classProbabilities.get(g)
            if val is None or val < 0.0 or val > 1.0:
                raise ValueError(f"Invalid probability for gesture '{g}': {val}")
        total = sum(self.classProbabilities[g] for g in PING_GESTURES)
        if abs(total - 1.0) > 1e-2:
            raise ValueError(f"classProbabilities must sum to 1.0, got {total:.4f}")
        return self


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: Literal["live", "mock"]
    sampleRate: int
    fStart: float
    fEnd: float
    calibrated: bool
    activeClients: int
    environmentMode: EnvironmentMode = "auto"
    activeEnvironment: EnvironmentName = "balanced"
    leftSnrDb: float = 0.0
    rightSnrDb: float = 0.0
    stereoMode: bool = False
    classifierMode: ClassifierMode = "dsp"
    onnxAvailable: bool = False
    modelPath: str | None = None
    adaptedShotCount: int = 0
    alsActive: bool = False
    imuActive: bool = False
    chassisVeto: bool = False
    roomProfileLoaded: bool = False
    hybridAvailable: bool = False
    spuMode: str = "acoustic_only"
    leftFreqs: list[float] = Field(default_factory=list)
    rightFreqs: list[float] = Field(default_factory=list)
    calibratedEnvTier: EnvironmentName = "balanced"
    calibratedNoiseDb: float = -60.0
    fanDetectedHz: float | None = None
    clutterSuppressionDb: float = 0.0
    txHealth: TxHealth = Field(default_factory=TxHealth)
