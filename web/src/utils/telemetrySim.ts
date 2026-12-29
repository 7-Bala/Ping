import {
  PING_GESTURES,
  createUniformProbabilities,
  type ClassifierMode,
  type EnvironmentMode,
  type EnvironmentName,
  type PingGesture,
  type PingTelemetry,
  type PresenceState,
} from '../types/telemetry';
import { advanceBreathingPhase, clamp } from './springs';

export const SONAR_BINS = 64;
export const CALIBRATION_DURATION_SEC = 5.0;

const TRANSIENT_DURATIONS: Partial<Record<PingGesture, number>> = {
  wave: 2.8,
  push: 1.4,
  pull: 1.55,
  double_tap: 1.2,
  orbit: 3.0,
  swipe: 1.25,
};

export interface SimulatorSnapshot {
  telemetry: PingTelemetry;
  p95LatencyMs: number;
  calibrationJustCompleted: boolean;
}

export class PingSimulator {
  private gesture: PingGesture = 'idle';
  private gestureElapsed = 0;
  private presenceState: PresenceState = 'seated';
  private presenceTimer = 0;
  private manualHandCm: number | null = 46;
  private currentHandCm: number | null = 46;
  private handVelCms = 0;
  private breathingBpm = 14.2;
  private breathingPhase = 0;
  private calibrating = false;
  private calibrationElapsed = 0;
  private calibrationProgress = 0;
  private calibrationJustCompleted = false;
  private simTime = 0;
  private probs: Record<PingGesture, number> = createUniformProbabilities('idle', 0.94);
  private latencySamples: number[] = [18, 19, 17, 21, 18, 20, 19, 22];
  private currentLatency = 19;
  private autoHoldHand = false;
  private environmentMode: EnvironmentMode = 'auto';
  private activeEnvironment: EnvironmentName = 'balanced';
  private classifierMode: ClassifierMode = 'dsp';
  private adaptedShotCount = 0;

  getState(): PingTelemetry {
    return this.buildTelemetry();
  }

  setClassifierMode(mode: ClassifierMode): void {
    if (mode === 'dsp') {
      this.classifierMode = 'dsp';
    }
  }

  resetAdaptation(): void {
    this.adaptedShotCount = 0;
  }

  adaptGestureShot(): void {
    this.adaptedShotCount += 1;
  }

  setEnvironmentMode(mode: EnvironmentMode): void {
    this.environmentMode = mode;
    if (mode !== 'auto') {
      this.activeEnvironment = mode;
    } else {
      this.activeEnvironment = 'balanced';
    }
  }

  setGesture(gesture: PingGesture): void {
    this.gesture = gesture;
    this.gestureElapsed = 0;
    if (gesture !== 'idle' && (this.presenceState === 'absent' || this.presenceState === 'leaving')) {
      this.presenceState = 'seated';
      this.presenceTimer = 0;
    }
    if (gesture === 'push') {
      this.handVelCms = -52;
      this.autoHoldHand = false;
    } else if (gesture === 'pull') {
      this.handVelCms = 38;
      this.autoHoldHand = false;
    } else if (gesture === 'hold') {
      this.handVelCms = 0;
      this.autoHoldHand = true;
      if (this.currentHandCm === null) {
        this.currentHandCm = 32;
      }
    } else {
      this.autoHoldHand = false;
    }
  }

  setPresence(next: PresenceState): void {
    this.presenceState = next;
    this.presenceTimer = 0;
    if (next === 'absent' || next === 'leaving') {
      this.gesture = 'idle';
      this.gestureElapsed = 0;
      this.handVelCms = 0;
    }
  }

  toggleAbsentSeated(): PresenceState {
    if (this.presenceState === 'absent' || this.presenceState === 'leaving') {
      this.setPresence('approaching');
    } else {
      this.setPresence('absent');
    }
    return this.presenceState;
  }

  setHandDepth(cm: number | null): void {
    if (cm === null) {
      this.manualHandCm = null;
      this.currentHandCm = null;
      this.handVelCms = 0;
      return;
    }
    const clamped = clamp(cm, 10, 90);
    if (this.currentHandCm !== null) {
      this.handVelCms = clamp((this.currentHandCm - clamped) * 8, -90, 90);
    }
    this.manualHandCm = clamped;
    this.currentHandCm = clamped;
  }

  setBreathingBpm(bpm: number): void {
    this.breathingBpm = clamp(bpm, 6, 30);
  }

  startCalibration(): void {
    this.calibrating = true;
    this.calibrationElapsed = 0;
    this.calibrationProgress = 0;
    this.calibrationJustCompleted = false;
    this.gesture = 'idle';
    this.gestureElapsed = 0;
    if (this.presenceState === 'absent') {
      this.presenceState = 'seated';
    }
  }

  cancelCalibration(): void {
    this.calibrating = false;
    this.calibrationElapsed = 0;
    this.calibrationProgress = 0;
  }

  step(rawDt: number): SimulatorSnapshot {
    const dt = Math.max(0, Math.min(0.05, Number.isFinite(rawDt) ? rawDt : 0));
    this.simTime += dt;
    this.calibrationJustCompleted = false;

    const effectiveBpm =
      this.presenceState === 'absent'
        ? Math.max(8, this.breathingBpm * 0.78)
        : this.calibrating
          ? Math.max(10, this.breathingBpm * 0.88)
          : this.breathingBpm;

    this.breathingPhase = advanceBreathingPhase(this.breathingPhase, effectiveBpm, dt);

    // Handle approaching -> seated wake transition naturally
    if (this.presenceState === 'approaching') {
      this.presenceTimer += dt;
      if (this.presenceTimer >= 0.85) {
        this.presenceState = 'seated';
        this.presenceTimer = 0;
      }
    } else if (this.presenceState === 'leaving') {
      this.presenceTimer += dt;
      if (this.presenceTimer >= 0.8) {
        this.presenceState = 'absent';
        this.presenceTimer = 0;
      }
    }

    // Handle 5s room calibration timer
    if (this.calibrating) {
      this.calibrationElapsed += dt;
      this.calibrationProgress = clamp(this.calibrationElapsed / CALIBRATION_DURATION_SEC, 0, 1);
      if (this.calibrationElapsed >= CALIBRATION_DURATION_SEC) {
        this.calibrating = false;
        this.calibrationProgress = 1;
        this.calibrationJustCompleted = true;
      }
    } else if (this.calibrationProgress === 1) {
      // keep briefly for readout consumers until next tick resets
      this.calibrationProgress = 0;
    }

    // Auto-expire transient gestures back to idle smoothly
    if (!this.calibrating && this.gesture !== 'idle') {
      this.gestureElapsed += dt;
      const dur = TRANSIENT_DURATIONS[this.gesture];
      if (dur !== undefined && this.gestureElapsed >= dur) {
        this.gesture = 'idle';
        this.gestureElapsed = 0;
      }
    }

    // Dynamic hand kinematics for realism
    if (this.manualHandCm !== null) {
      let targetHand = this.manualHandCm;
      if (this.gesture === 'push') {
        targetHand = clamp(24 - Math.sin(Math.min(1, this.gestureElapsed / 0.45) * Math.PI) * 12, 10, 90);
      } else if (this.gesture === 'pull') {
        targetHand = clamp(22 + Math.sin(Math.min(1, this.gestureElapsed / 0.7) * Math.PI * 0.5) * 44, 10, 90);
      } else if (this.autoHoldHand && this.gesture === 'hold') {
        targetHand = clamp(this.manualHandCm + Math.sin(this.simTime * 1.4) * 1.2, 10, 90);
      } else if (this.gesture === 'wave') {
        targetHand = clamp(34 + Math.sin(this.gestureElapsed * 8.2) * 3.5, 10, 90);
      }
      const prev = this.currentHandCm ?? targetHand;
      const next = prev + (targetHand - prev) * Math.min(1, dt * 7);
      if (dt > 0.0001) {
        const instVel = (prev - next) / dt; // + approaching, - receding
        this.handVelCms += (clamp(instVel, -95, 95) - this.handVelCms) * Math.min(1, dt * 9);
      }
      this.currentHandCm = next;
    } else {
      this.handVelCms *= Math.max(0, 1 - dt * 8);
    }

    // Smooth class probability distribution
    const targetConf =
      this.presenceState === 'absent'
        ? 0.96
        : this.gesture === 'idle'
          ? 0.92 + Math.sin(this.simTime * 0.9) * 0.03
          : 0.87 + Math.sin(this.gestureElapsed * 3.1) * 0.05;
    const rem = 1 - clamp(targetConf, 0.5, 0.99);
    const otherShare = rem / (PING_GESTURES.length - 1);

    for (const g of PING_GESTURES) {
      let target = g === this.gesture ? targetConf : otherShare;
      if (g !== this.gesture) {
        // tiny organic harmonic shimmer in runner-up probabilities
        const jitter =
          0.006 *
          (0.5 + 0.5 * Math.sin(this.simTime * 2.1 + PING_GESTURES.indexOf(g) * 1.7));
        target = Math.max(0.002, otherShare + (jitter - 0.003));
      }
      this.probs[g] += (target - this.probs[g]) * Math.min(1, dt * 9);
    }

    // Normalize probabilities so sum === 1
    let sum = 0;
    for (const g of PING_GESTURES) sum += this.probs[g];
    if (sum > 0) {
      for (const g of PING_GESTURES) this.probs[g] = this.probs[g] / sum;
    }

    // Rolling latency readout (15..26 ms realistic local DSP inference)
    const rawLat =
      18.5 +
      Math.sin(this.simTime * 1.3) * 2.4 +
      Math.cos(this.simTime * 3.7) * 1.6 +
      (this.calibrating ? 2.5 : 0);
    this.currentLatency = clamp(Math.round(rawLat * 10) / 10, 11, 38);
    if (Math.floor(this.simTime * 10) !== Math.floor((this.simTime - dt) * 10)) {
      this.latencySamples.push(this.currentLatency);
      if (this.latencySamples.length > 60) {
        this.latencySamples.shift();
      }
    }

    return {
      telemetry: this.buildTelemetry(),
      p95LatencyMs: computeP95(this.latencySamples),
      calibrationJustCompleted: this.calibrationJustCompleted,
    };
  }

  private buildSonarRow(): number[] {
    const row = new Array<number>(SONAR_BINS);
    const presenceEnergy =
      this.presenceState === 'absent'
        ? 0.08
        : this.presenceState === 'leaving'
          ? 0.25
          : this.presenceState === 'approaching'
            ? 0.65
            : 0.55;
    const breathMod = 0.5 + 0.5 * Math.sin(this.breathingPhase);
    const chestBin = 30 + breathMod * 2.8;
    const handBin =
      this.currentHandCm !== null && this.presenceState !== 'absent'
        ? ((this.currentHandCm - 10) / 80) * (SONAR_BINS - 12) + 4
        : null;

    for (let i = 0; i < SONAR_BINS; i++) {
      // Quiet floor + tiny deterministic ripple
      let val =
        0.03 +
        0.025 * Math.sin(this.simTime * 4.3 + i * 0.77) +
        0.015 * Math.cos(this.simTime * 2.9 - i * 1.13);

      // Direct speaker-mic leak edge in first 2 bins
      if (i < 3) {
        val += (3 - i) * 0.06;
      }

      // Chest / breathing reflection around ~48 cm
      const dChest = i - chestBin;
      val += presenceEnergy * (0.28 + breathMod * 0.24) * Math.exp(-(dChest * dChest) / 14);

      // Hand echo peak
      if (handBin !== null) {
        const dHand = i - handBin;
        const motionBoost =
          this.gesture === 'idle'
            ? 0.28
            : this.gesture === 'wave'
              ? 0.72 + 0.22 * Math.sin(this.gestureElapsed * 9.5)
              : this.gesture === 'orbit'
                ? 0.64 + 0.16 * Math.cos(this.gestureElapsed * 4.2)
                : 0.68;
        val += motionBoost * Math.exp(-(dHand * dHand) / 6.5);
      }

      if (this.calibrating) {
        // Gentle chirp sweep shimmer during room adaptation
        const sweepBin = (this.calibrationProgress * 2.5 * SONAR_BINS) % SONAR_BINS;
        const dSweep = i - sweepBin;
        val += 0.22 * Math.exp(-(dSweep * dSweep) / 9.0);
      }

      row[i] = clamp(val, 0, 1);
    }

    return row;
  }

  private buildTelemetry(): PingTelemetry {
    const valid = this.presenceState !== 'leaving' && !this.calibrating;
    const confidence = this.probs[this.gesture];
    return {
      gesture: this.gesture,
      confidence: clamp(confidence, 0, 1),
      classProbabilities: { ...this.probs },
      presenceState: this.presenceState,
      handCm:
        this.presenceState === 'absent' || this.currentHandCm === null
          ? null
          : Math.round(this.currentHandCm * 10) / 10,
      handVelCms: Math.round(this.handVelCms * 10) / 10,
      breathingBpm: Math.round(this.breathingBpm * 10) / 10,
      breathingPhase: this.breathingPhase,
      breathingValid: valid,
      calibrating: this.calibrating,
      calibrationProgress: this.calibrationProgress,
      latencyMs: this.currentLatency,
      sonarRow: this.buildSonarRow(),
      connected: false,
      environmentMode: this.environmentMode,
      activeEnvironment: this.activeEnvironment,
      ambientNoiseDb:
        this.activeEnvironment === 'quiet'
          ? -64.5
          : this.activeEnvironment === 'loud'
            ? -34.2
            : -48.6,
      peakProminence:
        this.gesture !== 'idle' && this.presenceState !== 'absent'
          ? 5.2 + Math.sin(this.simTime * 2.4) * 0.6
          : 1.5 + Math.sin(this.simTime * 1.1) * 0.2,
      handLocked: this.gesture !== 'idle' && this.presenceState !== 'absent',
      noiseGated: false,
      classifierMode: this.classifierMode,
      onnxAvailable: false,
      adaptedShotCount: this.adaptedShotCount,
      alsActive: false,
      imuActive: false,
      chassisVeto: false,
      roomProfileLoaded: false,
    };
  }
}

export function computeP95(samples: readonly number[]): number {
  if (samples.length === 0) return 0;
  const sorted = [...samples].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
  return Math.round((sorted[idx] ?? 0) * 10) / 10;
}
