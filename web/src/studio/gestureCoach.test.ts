import { describe, expect, it } from 'vitest';
import { computeFrameMetrics, evaluateRep, type StudioTargetKey } from './gestureCoach';
import { buildHandLandmarks, generateSyntheticRep } from './mockLandmarks';

const ACTIVE: StudioTargetKey[] = [
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
];

describe('gestureCoach (Phase 7 Teacher-Student verifier)', () => {
  it('computes palm scale and sweet-spot distance zones', () => {
    expect(computeFrameMetrics(null).zone).toBe('none');
    expect(computeFrameMetrics(buildHandLandmarks(0.5, 0.5, 0.21)).zone).toBe('sweet_spot');
    expect(computeFrameMetrics(buildHandLandmarks(0.5, 0.5, 0.42)).zone).toBe('too_close');
    expect(computeFrameMetrics(buildHandLandmarks(0.5, 0.5, 0.07)).zone).toBe('too_far');
  });

  it('accepts valid trajectories for all 7 active gestures with bounded peakOffsetMs', () => {
    for (const g of ACTIVE) {
      const frames = generateSyntheticRep(g, 1500, 32, false);
      const res = evaluateRep(g, frames);
      expect(res.valid, `${g} should be valid: ${res.cue} ${JSON.stringify(res.metrics)}`).toBe(true);
      expect(res.score).toBeGreaterThanOrEqual(0.55);
      expect(res.peakOffsetMs).toBeGreaterThanOrEqual(0);
      expect(res.peakOffsetMs).toBeLessThanOrEqual(1500);
    }
  });

  it('rejects sloppy / wrong gestures with clear coaching cues', () => {
    // Single push performed during wave must be rejected
    const pushAsWave = evaluateRep('wave', generateSyntheticRep('push', 1500, 32, false));
    expect(pushAsWave.valid).toBe(false);
    expect(pushAsWave.cue.toLowerCase()).toContain('wave');

    // Hand moving during hard_negative must be rejected
    const handInHardNeg = evaluateRep('hard_negative', generateSyntheticRep('hard_negative', 1500, 32, true));
    expect(handInHardNeg.valid).toBe(false);
    expect(handInHardNeg.cue.toLowerCase()).toContain('hands out');

    // Empty frame passes idle & hard_negative cleanly
    expect(evaluateRep('idle', generateSyntheticRep('idle', 1500, 32, false)).valid).toBe(true);
    expect(evaluateRep('hard_negative', generateSyntheticRep('hard_negative', 1500, 32, false)).valid).toBe(true);
  });
});
