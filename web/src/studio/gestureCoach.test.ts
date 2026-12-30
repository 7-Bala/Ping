import { describe, expect, it } from 'vitest';
import {
  classifyVisionGesture,
  computeFrameMetrics,
  evaluateLiveProgress,
  evaluateRep,
  extractVisionKinematics,
  getGestureGuideSpec,
  type StudioTargetKey,
} from './gestureCoach';
import { buildHandLandmarks, generateSyntheticRep } from './mockLandmarks';

const ALL_KEYS: StudioTargetKey[] = [
  'idle',
  'hard_negative',
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
];

const ACTIVE: StudioTargetKey[] = [
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
];

describe('gestureCoach (Phase 7 / 7.6 Teacher-Student verifier & live coach)', () => {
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
      expect(res.failCode).toBe('');
      expect(res.score).toBeGreaterThanOrEqual(0.55);
      expect(res.peakOffsetMs).toBeGreaterThanOrEqual(0);
      expect(res.peakOffsetMs).toBeLessThanOrEqual(1500);
    }
  });

  it('rejects sloppy / wrong gestures with clear coaching cues and failCode', () => {
    const pushAsWave = evaluateRep('wave', generateSyntheticRep('push', 1500, 32, false));
    expect(pushAsWave.valid).toBe(false);
    expect(pushAsWave.failCode).toBe('too_few_swings');
    expect(pushAsWave.cue.toLowerCase()).toContain('wave');

    const handInHardNeg = evaluateRep('hard_negative', generateSyntheticRep('hard_negative', 1500, 32, true));
    expect(handInHardNeg.valid).toBe(false);
    expect(handInHardNeg.failCode).toBe('hand_in_frame');
    expect(handInHardNeg.cue.toLowerCase()).toContain('hands out');

    expect(evaluateRep('idle', generateSyntheticRep('idle', 1500, 32, false)).valid).toBe(true);
    expect(evaluateRep('hard_negative', generateSyntheticRep('hard_negative', 1500, 32, false)).valid).toBe(true);
  });

  it('provides guide specs for all 9 Studio target keys', () => {
    for (const k of ALL_KEYS) {
      const spec = getGestureGuideSpec(k);
      expect(spec.title.length).toBeGreaterThan(0);
      expect(spec.shortStep.length).toBeGreaterThan(0);
      expect(spec.checklistLabels.length).toBeGreaterThanOrEqual(1);
      expect(spec.guideArchetype.length).toBeGreaterThan(0);
    }
    expect(getGestureGuideSpec('idle').guideArchetype).toBe('clear_frame');
    expect(getGestureGuideSpec('hard_negative').guideArchetype).toBe('clear_frame');
    expect(getGestureGuideSpec('wave').checklistLabels).toEqual(['Sweet spot', '2+ swings', 'Clear travel']);
    expect(getGestureGuideSpec('double_tap').checklistLabels).toEqual(['Jab 1', 'Brief pause', 'Jab 2']);
  });

  it('tracks live progressive 0 -> 1 completion and checklist flips across gestures', () => {
    for (const g of ['wave', 'push', 'hold', 'double_tap', 'orbit', 'swipe'] as StudioTargetKey[]) {
      const full = generateSyntheticRep(g, 1500, 32, false);
      const start = evaluateLiveProgress(g, []);
      const early = evaluateLiveProgress(g, full.slice(0, 6));
      const end = evaluateLiveProgress(g, full);

      expect(start.progress).toBe(0);
      expect(end.progress, `${g} end progress`).toBeGreaterThan(early.progress);
      expect(end.progress, `${g} should reach >= 0.9`).toBeGreaterThanOrEqual(0.9);
      expect(end.checklist.every((item) => item.state === 'ok'), `${g} checklist: ${JSON.stringify(end.checklist)}`).toBe(true);
      expect(end.flagSeverity).toBe('ok');
    }
  });

  it('flags out-of-zone hands and hands visible during idle immediately', () => {
    const farWave = evaluateLiveProgress('wave', [
      { tsMs: 0, landmarks: buildHandLandmarks(0.5, 0.5, 0.06) },
      { tsMs: 50, landmarks: buildHandLandmarks(0.5, 0.5, 0.06) },
    ]);
    expect(farWave.zone).toBe('too_far');
    expect(farWave.flagSeverity).toBe('warn');
    expect(farWave.checklist[0]?.state).toBe('warn');
    expect(farWave.liveCue.toLowerCase()).toContain('closer');

    const handInIdle = evaluateLiveProgress('idle', [
      { tsMs: 0, landmarks: buildHandLandmarks(0.5, 0.5, 0.21) },
    ]);
    expect(handInIdle.flagSeverity).toBe('fail');
    expect(handInIdle.checklist[0]?.state).toBe('fail');
    expect(handInIdle.liveCue.toLowerCase()).toContain('clear');
  });

  it('extracts finite (40, 4) vision kinematics aligned to peakOffsetMs', () => {
    const waveFrames = generateSyntheticRep('wave', 1500, 32, false);
    const kin = extractVisionKinematics(waveFrames, 200, 40);
    expect(kin).toHaveLength(40);
    for (const row of kin) {
      expect(row).toHaveLength(4);
      for (const v of row) {
        expect(Number.isFinite(v)).toBe(true);
      }
    }
    const maxVx = Math.max(...kin.map((r) => Math.abs(r[0]!)));
    expect(maxVx).toBeGreaterThan(0.2);

    const emptyKin = extractVisionKinematics([], 0, 40);
    expect(emptyKin).toHaveLength(40);
    expect(emptyKin[0]).toEqual([0, 0, 0, 0]);
  });

  it('distinguishes all 7 active gestures cleanly via classifyVisionGesture', () => {
    for (const g of ACTIVE) {
      const frames = generateSyntheticRep(g, 1500, 32, false);
      const pred = classifyVisionGesture(frames);
      expect(pred, `${g} should be detected`).not.toBeNull();
      expect(pred?.gesture, `${g} misclassified as ${pred?.gesture}`).toBe(g);
      expect(pred?.confidence).toBeGreaterThanOrEqual(0.6);
    }
    expect(classifyVisionGesture(generateSyntheticRep('idle', 1500, 32, false))).toBeNull();
  });
});
