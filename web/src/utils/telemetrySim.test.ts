import { describe, expect, it } from 'vitest';
import { PING_GESTURES } from '../types/telemetry';
import {
  CALIBRATION_DURATION_SEC,
  PingSimulator,
  SONAR_BINS,
  computeP95,
} from './telemetrySim';

describe('PingSimulator', () => {
  it('starts seated idle with normalized probabilities and 64-bin sonar row', () => {
    const sim = new PingSimulator();
    const state = sim.getState();
    expect(state.presenceState).toBe('seated');
    expect(state.gesture).toBe('idle');
    expect(state.sonarRow?.length).toBe(SONAR_BINS);
    const sum = PING_GESTURES.reduce((acc, g) => acc + state.classProbabilities[g], 0);
    expect(sum).toBeCloseTo(1, 5);
  });

  it('auto-expires transient wave back to idle smoothly', () => {
    const sim = new PingSimulator();
    sim.setGesture('wave');
    expect(sim.getState().gesture).toBe('wave');
    for (let i = 0; i < 80; i++) {
      sim.step(0.04); // 3.2s total
    }
    expect(sim.getState().gesture).toBe('idle');
  });

  it('handles absent -> approaching -> seated wake transition', () => {
    const sim = new PingSimulator();
    expect(sim.toggleAbsentSeated()).toBe('absent');
    expect(sim.getState().handCm).toBeNull();

    expect(sim.toggleAbsentSeated()).toBe('approaching');
    for (let i = 0; i < 30; i++) {
      sim.step(0.04); // 1.2s
    }
    expect(sim.getState().presenceState).toBe('seated');
  });

  it('runs 5s room calibration and emits completion pulse at 1.0', () => {
    const sim = new PingSimulator();
    sim.startCalibration();
    expect(sim.getState().calibrating).toBe(true);

    let completed = false;
    const steps = Math.ceil((CALIBRATION_DURATION_SEC + 0.2) / 0.04);
    for (let i = 0; i < steps; i++) {
      const snap = sim.step(0.04);
      if (snap.calibrationJustCompleted) {
        completed = true;
        expect(snap.telemetry.calibrating).toBe(false);
        expect(snap.telemetry.calibrationProgress).toBe(1);
        break;
      }
    }
    expect(completed).toBe(true);
  });

  it('clamps hand depth and breathing BPM safely', () => {
    const sim = new PingSimulator();
    sim.setHandDepth(3);
    expect(sim.getState().handCm).toBe(10);
    sim.setHandDepth(200);
    expect(sim.getState().handCm).toBe(90);

    sim.setBreathingBpm(2);
    expect(sim.getState().breathingBpm).toBe(6);
    sim.setBreathingBpm(80);
    expect(sim.getState().breathingBpm).toBe(30);
  });

  it('keeps sonar echo slices normalized within [0, 1] and computes p95 accurately', () => {
    const sim = new PingSimulator();
    sim.setGesture('wave');
    const snap = sim.step(0.03);
    for (const v of snap.telemetry.sonarRow ?? []) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(computeP95([10, 12, 14, 15, 16, 17, 18, 19, 20, 40])).toBe(40);
    expect(computeP95([])).toBe(0);
  });
});
