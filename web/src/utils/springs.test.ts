import { describe, expect, it } from 'vitest';
import {
  MAX_DT,
  SPRING_PRESETS,
  TWO_PI,
  advanceBreathingPhase,
  clampDt,
  createBlinkController,
  createSpring,
  createSpringRGB,
  stepBlinkController,
  stepSpring,
  stepSpringRGB,
} from './springs';

describe('springs solver', () => {
  it('converges smoothly toward target without NaN', () => {
    const s = createSpring(0);
    for (let i = 0; i < 120; i++) {
      const val = stepSpring(s, 1, 1 / 60, SPRING_PRESETS.bg);
      expect(Number.isFinite(val)).toBe(true);
      expect(Number.isFinite(s.velocity)).toBe(true);
    }
    expect(Math.abs(s.value - 1)).toBeLessThan(0.002);
    expect(Math.abs(s.velocity)).toBeLessThan(0.01);
  });

  it('critically damped bg spring does not significantly overshoot', () => {
    const s = createSpring(0);
    let maxVal = 0;
    for (let i = 0; i < 120; i++) {
      const val = stepSpring(s, 1, 1 / 60, SPRING_PRESETS.bg);
      if (val > maxVal) maxVal = val;
    }
    expect(maxVal).toBeLessThanOrEqual(1.005);
  });

  it('clamps extreme, negative, and non-finite dt values safely', () => {
    expect(clampDt(0.5)).toBe(MAX_DT);
    expect(clampDt(100)).toBe(MAX_DT);
    expect(clampDt(-1)).toBe(0);
    expect(clampDt(Number.NaN)).toBe(0);
    expect(clampDt(Number.POSITIVE_INFINITY)).toBe(0);

    const a = createSpring(0);
    const b = createSpring(0);
    stepSpring(a, 10, 5.0, SPRING_PRESETS.eyelidClose);
    stepSpring(b, 10, MAX_DT, SPRING_PRESETS.eyelidClose);
    expect(a.value).toBeCloseTo(b.value, 10);
    expect(Number.isFinite(a.value)).toBe(true);
    expect(Number.isFinite(a.velocity)).toBe(true);
  });

  it('recovers cleanly if fed NaN state or target', () => {
    const s = { value: Number.NaN, velocity: Number.POSITIVE_INFINITY };
    const next = stepSpring(s, 2.5, 1 / 60, SPRING_PRESETS.head);
    expect(next).toBe(2.5);
    expect(s.velocity).toBe(0);

    const s2 = createSpring(1);
    const next2 = stepSpring(s2, Number.NaN, 1 / 60, SPRING_PRESETS.head);
    expect(Number.isFinite(next2)).toBe(true);
  });

  it('converges RGB spring within 0..255 bounds', () => {
    const rgb = createSpringRGB(245, 245, 247);
    for (let i = 0; i < 120; i++) {
      const next = stepSpringRGB(rgb, 22, 22, 24, 1 / 60, SPRING_PRESETS.bg);
      expect(next.r).toBeGreaterThanOrEqual(0);
      expect(next.r).toBeLessThanOrEqual(255);
      expect(next.g).toBeGreaterThanOrEqual(0);
      expect(next.b).toBeGreaterThanOrEqual(0);
    }
    expect(Math.round(rgb.r.value)).toBe(22);
    expect(Math.round(rgb.g.value)).toBe(22);
    expect(Math.round(rgb.b.value)).toBe(24);
  });

  it('advances breathing phase continuously across BPM changes', () => {
    let phase = 1.2;
    const p1 = advanceBreathingPhase(phase, 12, 0.016);
    const p2 = advanceBreathingPhase(p1, 24, 0.016);
    expect(p1).toBeGreaterThan(phase);
    expect(p2).toBeGreaterThan(p1);
    // Double BPM advances at double rate without resetting phase
    expect(p2 - p1).toBeCloseTo((p1 - phase) * 2, 5);
    for (let i = 0; i < 1000; i++) {
      phase = advanceBreathingPhase(phase, 18, 0.02);
      expect(phase).toBeGreaterThanOrEqual(0);
      expect(phase).toBeLessThan(TWO_PI);
    }
  });

  it('triggers blink close and reopen smoothly and disables cleanly when asleep', () => {
    const ctrl = createBlinkController(() => 0.0); // min interval 2.8 s
    expect(stepBlinkController(ctrl, 0.016, true, () => 0.5)).toBe(1);
    let minOpen = 1;
    for (let i = 0; i < 240; i++) {
      const open = stepBlinkController(ctrl, 0.016, true, () => 0.5);
      if (open < minOpen) minOpen = open;
    }
    expect(minOpen).toBeLessThan(0.1);
    expect(stepBlinkController(ctrl, 0.016, false, () => 0.5)).toBe(1);
  });
});
