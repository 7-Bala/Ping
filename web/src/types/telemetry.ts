export type PingGesture =
  | 'idle'
  | 'wave'
  | 'push'
  | 'pull'
  | 'hold'
  | 'double_tap'
  | 'orbit'
  | 'swipe';

export type PresenceState = 'absent' | 'approaching' | 'seated' | 'leaving';

export type EnvironmentName = 'quiet' | 'balanced' | 'loud';
export type EnvironmentMode = 'auto' | EnvironmentName;
export type ClassifierMode = 'onnx' | 'dsp';
export type TxHealthStatus = 'optimal' | 'too_quiet' | 'clipping_or_limiter';

export interface TxHealth {
  status: TxHealthStatus;
  peakAbs: number;
  imdDb: number;
  lSnrDb: number;
  rSnrDb: number;
  recommendation: string;
}

export const CLASSIFIER_MODES: readonly ClassifierMode[] = ['onnx', 'dsp'] as const;

export const ENV_MODES: readonly EnvironmentMode[] = [
  'auto',
  'quiet',
  'balanced',
  'loud',
] as const;

export const PROMINENCE_THRESHOLDS: Record<EnvironmentName, number> = {
  quiet: 2.4,
  balanced: 3.0,
  loud: 3.8,
};

export const PING_GESTURES: readonly PingGesture[] = [
  'idle',
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
] as const;

export const ADAPTABLE_GESTURES: readonly PingGesture[] = [
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
] as const;

export const PRESENCE_STATES: readonly PresenceState[] = [
  'absent',
  'approaching',
  'seated',
  'leaving',
] as const;

export const GESTURE_LABELS: Record<PingGesture, string> = {
  idle: 'Idle',
  wave: 'Wave',
  push: 'Push',
  pull: 'Pull',
  hold: 'Hold',
  double_tap: 'Double Tap',
  orbit: 'Orbit',
  swipe: 'Swipe',
};

export interface PingTelemetry {
  gesture: PingGesture;
  confidence: number; // 0..1
  classProbabilities: Record<PingGesture, number>;
  presenceState: PresenceState;
  handCm: number | null; // 10..90 or null
  handVelCms: number; // signed cm/s (+ approaching, - receding)
  breathingBpm: number; // 6..30
  breathingPhase: number; // 0..2*PI continuous phase
  breathingValid: boolean;
  calibrating: boolean;
  calibrationProgress: number; // 0..1
  latencyMs: number;
  sonarRow?: number[]; // optional 64-bin live MTI slice for proof drawer
  connected: boolean;

  // Phase 2.5 noise-immunity & adaptive environment diagnostics
  environmentMode: EnvironmentMode;
  activeEnvironment: EnvironmentName;
  ambientNoiseDb: number;
  peakProminence: number;
  handLocked: boolean;
  noiseGated: boolean;

  // Phase 4 live ONNX Runtime classifier & Option B adaptation diagnostics
  classifierMode: ClassifierMode;
  onnxAvailable: boolean;
  adaptedShotCount: number;

  // Phase 6 optional MacBook SPU fusion & persistent Viva Room Lock status
  alsActive: boolean;
  imuActive: boolean;
  chassisVeto: boolean;
  roomProfileLoaded: boolean;

  // Phase 6.5 live gate & shot capture diagnostics
  gateStatus?: string;
  lastShotPeakRatio?: number;

  // Phase 7.5 calibrated room acoustic tier & noise baseline
  calibratedEnvTier?: EnvironmentName;
  calibratedNoiseDb?: number;

  // Phase 9 Fan/Clutter DSP Shield, txHealth & Live Feedback burst pointer
  nearFieldRatio?: number;
  farFieldClutterDb?: number;
  fanDetectedHz?: number | null;
  clutterSuppressionDb?: number;
  txHealth?: TxHealth;
  lastBurstId?: string | null;
  lastBurstConfidence?: number;
}

export type PingCommand =
  | { type: 'calibrate_room'; durationSec: number }
  | { type: 'set_environment'; mode: EnvironmentMode }
  | { type: 'set_classifier'; mode: ClassifierMode }
  | { type: 'adapt_gesture_shot'; gesture: PingGesture }
  | { type: 'reset_adaptation' }
  | { type: 'reset_background' }
  | { type: 'ping' };

export type StageVisualState =
  | PingGesture
  | 'absent'
  | 'calibrating';

export function createUniformProbabilities(
  active: PingGesture,
  confidence: number,
): Record<PingGesture, number> {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(confidence) ? confidence : 0));
  const remainder = 1 - clamped;
  const share = remainder / (PING_GESTURES.length - 1);
  return {
    idle: active === 'idle' ? clamped : share,
    wave: active === 'wave' ? clamped : share,
    push: active === 'push' ? clamped : share,
    pull: active === 'pull' ? clamped : share,
    hold: active === 'hold' ? clamped : share,
    double_tap: active === 'double_tap' ? clamped : share,
    orbit: active === 'orbit' ? clamped : share,
    swipe: active === 'swipe' ? clamped : share,
  };
}
