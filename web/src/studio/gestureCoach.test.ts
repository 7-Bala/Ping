import { describe, expect, it } from 'vitest';
import {
  assessForm,
  classifyVisionGesture,
  computeFrameMetrics,
  countSweetSpotFrames,
  evaluateDirectedAutoSaveGate,
  evaluateLiveProgress,
  evaluateRep,
  extractVisionKinematics,
  getGestureGuideSpec,
  selectNextConfusionQueueTarget,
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

  it('never misclassifies push, pull, wave, swipe, orbit, or hand-entry/exit as double_tap', () => {
    for (const g of ['push', 'pull', 'wave', 'swipe', 'orbit', 'hold'] as StudioTargetKey[]) {
      const pred = classifyVisionGesture(generateSyntheticRep(g, 1500, 32, false));
      expect(pred?.gesture, `${g} must never classify as double_tap`).not.toBe('double_tap');
    }

    // Hand enters frame briefly at t=0..180ms, sits steady, then exits at t=1380..1500ms
    const entryExit = Array.from({ length: 32 }, (_, i) => {
      const tsMs = (i / 31) * 1500;
      let scale = 0.21;
      if (tsMs < 180) scale = 0.08 + (tsMs / 180) * 0.19; // entry spike
      else if (tsMs > 1360) scale = 0.27 - ((tsMs - 1360) / 140) * 0.18; // exit drop
      else scale = 0.21 + 0.006 * Math.sin(i * 0.5);
      return { tsMs, landmarks: buildHandLandmarks(0.5, 0.5, scale) };
    });
    const entryPred = classifyVisionGesture(entryExit);
    expect(entryPred?.gesture).not.toBe('double_tap');

    // Hand-entry + exit with brief disappearance mid-window
    const entryDrop = Array.from({ length: 32 }, (_, i) => {
      const tsMs = (i / 31) * 1500;
      if (tsMs < 160 || tsMs > 1350) {
        return { tsMs, landmarks: buildHandLandmarks(0.5, 0.5, 0.28) };
      }
      if (tsMs >= 650 && tsMs <= 820) {
        return { tsMs, landmarks: null };
      }
      return { tsMs, landmarks: buildHandLandmarks(0.5, 0.5, 0.19) };
    });
    expect(classifyVisionGesture(entryDrop)?.gesture).not.toBe('double_tap');

    // Two jabs separated too widely (> 480 ms) must not falsely fire double_tap
    const slowTwoJabs = Array.from({ length: 32 }, (_, i) => {
      const u = i / 31;
      const g1 = Math.exp(-Math.pow((u - 0.20) / 0.06, 2));
      const g2 = Math.exp(-Math.pow((u - 0.78) / 0.06, 2));
      return { tsMs: u * 1500, landmarks: buildHandLandmarks(0.5, 0.5, 0.16 + 0.11 * Math.max(g1, g2)) };
    });
    expect(classifyVisionGesture(slowTwoJabs)?.gesture).not.toBe('double_tap');
  });

  it('rejects skinny vertical ellipses, back-and-forth arcs, and jitter from classifying as orbit', () => {
    // Skinny vertical motion (spanX ~0.04, spanY ~0.26)
    const skinny = Array.from({ length: 32 }, (_, i) => {
      const u = i / 31;
      const ang = u * Math.PI * 2.2;
      return {
        tsMs: u * 1500,
        landmarks: buildHandLandmarks(0.5 + 0.02 * Math.cos(ang), 0.5 + 0.13 * Math.sin(ang), 0.21),
      };
    });
    expect(classifyVisionGesture(skinny)?.gesture).not.toBe('orbit');

    // Back-and-forth pendulum arc (inconsistent winding direction)
    const pendulum = Array.from({ length: 32 }, (_, i) => {
      const u = i / 31;
      const ang = Math.sin(u * Math.PI * 2) * 1.4;
      return {
        tsMs: u * 1500,
        landmarks: buildHandLandmarks(0.5 + 0.12 * Math.sin(ang), 0.5 + 0.12 * Math.cos(ang), 0.21),
      };
    });
    expect(classifyVisionGesture(pendulum)?.gesture).not.toBe('orbit');

    // Noisy non-circular jitter
    const jitter = Array.from({ length: 32 }, (_, i) => {
      const u = i / 31;
      const dx = 0.06 * Math.sin(i * 2.7) * Math.cos(i * 0.9);
      const dy = 0.06 * Math.cos(i * 3.1) * Math.sin(i * 1.3);
      return {
        tsMs: u * 1500,
        landmarks: buildHandLandmarks(0.5 + dx, 0.5 + dy, 0.21),
      };
    });
    expect(classifyVisionGesture(jitter)?.gesture).not.toBe('orbit');
  });

  it('enforces strict >=90% double-lock gate in evaluateDirectedAutoSaveGate', () => {
    // 96% matching wave -> SAVE
    const ok = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'wave', visionConfidence: 0.96,
      currentCount: 4, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(ok.shouldSave).toBe(true);
    expect(ok.reason).toBe('ok');

    // 89% matching wave -> REJECT
    const lowConf = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'wave', visionConfidence: 0.89,
      currentCount: 4, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(lowConf.shouldSave).toBe(false);
    expect(lowConf.reason).toBe('low_confidence');

    // Wrong gesture at 98% -> REJECT
    const wrong = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'push', visionConfidence: 0.98,
      currentCount: 4, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(wrong.shouldSave).toBe(false);
    expect(wrong.reason).toBe('wrong_label');

    // Cap reached -> REJECT
    const cap = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'wave', visionConfidence: 0.97,
      currentCount: 15, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(cap.shouldSave).toBe(false);
    expect(cap.reason).toBe('cap_reached');

    // Low SNR -> REJECT
    const lowSnr = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'wave', visionConfidence: 0.97,
      currentCount: 4, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 32,
    });
    expect(lowSnr.shouldSave).toBe(false);
    expect(lowSnr.reason).toBe('low_snr');

    // Targeted evaluateRep fallback works for hold/pull/double_tap >= 90%
    const holdFallback = evaluateDirectedAutoSaveGate({
      directedTarget: 'hold', visionGesture: 'idle', visionConfidence: 0.2,
      currentCount: 2, repsPerClass: 15, minConfidence: 0.90, minSnrDb: 50,
      targetedEvalValid: true, targetedEvalScore: 0.92,
    });
    expect(holdFallback.shouldSave).toBe(true);
    expect(holdFallback.effectiveScore).toBeCloseTo(0.92, 4);
  });

  it('selects weak classes and interleaves top confused pairs in selectNextConfusionQueueTarget', () => {
    const readiness = [
      { gesture: 'push', f1: 0.94, topConfusion: 'double_tap' },
      { gesture: 'double_tap', f1: 0.92, topConfusion: 'push' },
      { gesture: 'wave', f1: 0.72, topConfusion: 'swipe' },
      { gesture: 'swipe', f1: 0.74, topConfusion: 'wave' },
      { gesture: 'orbit', f1: 0.78, topConfusion: 'wave' },
      { gesture: 'pull', f1: 0.86, topConfusion: 'idle' },
      { gesture: 'hold', f1: 0.88, topConfusion: 'idle' },
    ];
    const counts = {
      push: 20,
      double_tap: 20,
      wave: 20,
      swipe: 12,
      orbit: 18,
      pull: 19,
      hold: 20,
    };

    // From wave, interleaves its confused partner swipe directly
    const d1 = selectNextConfusionQueueTarget({
      currentTarget: 'wave',
      counts,
      repsPerClass: 20,
      perClassReadiness: readiness,
      liveHistory: [],
    });
    expect(d1.target).toBe('swipe');
    expect(d1.reason).toContain('Wave');
    expect(d1.reason).toContain('Swipe');

    // Skips mastered classes (push >= 90% F1 & 20/20 reps)
    const d2 = selectNextConfusionQueueTarget({
      currentTarget: 'orbit',
      counts,
      repsPerClass: 20,
      perClassReadiness: readiness,
      liveHistory: [],
    });
    expect(d2.target).not.toBe('push');
    expect(d2.target).not.toBe('double_tap');
    // Phase 10.1: strictly skips any target already at >= repsPerClass when un-filled classes remain
    expect(d2.target).not.toBe('wave');
    expect(d2.target).not.toBe('hold');
  });

  it('triggers Phase 10.1 dual-trigger gate on Camera>=90% OR Sonar-Match+hand', () => {
    // (a) Camera >= 90% passes even if Sonar is wrong
    const camOk = evaluateDirectedAutoSaveGate({
      directedTarget: 'wave', visionGesture: 'wave', visionConfidence: 0.94,
      sonarGesture: 'orbit', sonarConfidence: 0.72, handDetected: true,
      currentCount: 2, repsPerClass: 20, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(camOk.shouldSave).toBe(true);
    expect(camOk.triggerSource).toBe('vision_90');

    // (b) Sonar == target (58%) + active hand passes even if Camera is only 72%
    const snOk = evaluateDirectedAutoSaveGate({
      directedTarget: 'swipe', visionGesture: 'wave', visionConfidence: 0.72,
      sonarGesture: 'swipe', sonarConfidence: 0.58, sonarMinConfidence: 0.50,
      handDetected: true, currentCount: 0, repsPerClass: 20, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(snOk.shouldSave).toBe(true);
    expect(snOk.triggerSource).toBe('sonar_match');
    expect(snOk.reason).toBe('ok_sonar_match');

    // (c) Sonar == target (68%) WITHOUT active hand -> REJECT
    const snNoHand = evaluateDirectedAutoSaveGate({
      directedTarget: 'swipe', visionGesture: 'idle', visionConfidence: 0.1,
      sonarGesture: 'swipe', sonarConfidence: 0.68, sonarMinConfidence: 0.50,
      handDetected: false, currentCount: 0, repsPerClass: 20, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(snNoHand.shouldSave).toBe(false);
    expect(snNoHand.triggerSource).toBe('none');

    // (d) Neither passes -> REJECT
    const neither = evaluateDirectedAutoSaveGate({
      directedTarget: 'swipe', visionGesture: 'wave', visionConfidence: 0.70,
      sonarGesture: 'orbit', sonarConfidence: 0.55, sonarMinConfidence: 0.50,
      handDetected: true, currentCount: 0, repsPerClass: 20, minConfidence: 0.90, minSnrDb: 54,
    });
    expect(neither.shouldSave).toBe(false);
    expect(neither.triggerSource).toBe('none');
  });
});

it('counts only hands within the sweet spot for sonar confirmation', () => {
  const frames = [0.04, 0.65, 0.15, 0.2, 0.16, 0.17, 0.18].map((scale, tsMs) =>
    ({ tsMs, landmarks: buildHandLandmarks(0.5, 0.5, scale) }));
  expect(countSweetSpotFrames(frames.slice(0, 6))).toBe(4);
  expect(countSweetSpotFrames(frames)).toBe(5);
});

it('accepts targeted swipe evaluation and never lowers the 90% camera floor', () => {
  const input = { directedTarget: 'swipe', visionGesture: 'swipe', visionConfidence: 0.89,
    currentCount: 0, repsPerClass: 20, minConfidence: 0.85 } as const;
  expect(evaluateDirectedAutoSaveGate(input).shouldSave).toBe(false);
  expect(evaluateDirectedAutoSaveGate({ ...input, targetedEvalValid: true,
    targetedEvalScore: 0.92 }).triggerSource).toBe('vision_90');
});

it('ends the queue when every active label has reached its cap', () => {
  expect(selectNextConfusionQueueTarget({ currentTarget: 'wave', repsPerClass: 20,
    counts: Object.fromEntries(ALL_KEYS.map(k => [k, 25])) }).target).toBeNull();
});

it('keeps practice within the selected gestures even when the model confuses excluded ones', () => {
  const input = {
    allowed: ['push', 'double_tap', 'wave', 'pull'] as const,
    currentTarget: 'push' as const, repsPerClass: 10,
    perClassReadiness: [{gesture: 'push', f1: 0.5, topConfusion: 'orbit'}],
    counts: {push: 10, wave: 12, double_tap: 10, pull: 9},
  };
  expect(selectNextConfusionQueueTarget(input).target).toBe('pull');
  input.counts.pull++;
  expect(selectNextConfusionQueueTarget(input).target).toBeNull();
});

it('preserves late motion instead of extending the last pose into the future', () => {
  const motion = extractVisionKinematics(generateSyntheticRep('push', 1600, 40), 0, 40);
  expect(motion.slice(-10).every(row => row[2]! > 0)).toBe(true);
});

it('coaches all seven gestures, rejects a reversed push and verifies clear Idle', () => {
  for (const key of ALL_KEYS.filter(k=>k!=='hard_negative')) {
    const frames = generateSyntheticRep(key, 1600, 40);
    expect(assessForm(key, frames).valid, key).toBe(true);
  }
  expect(assessForm('push', generateSyntheticRep('pull')).valid).toBe(false);
  expect(assessForm('idle', generateSyntheticRep('wave')).valid).toBe(false);
});

it('recognizes a full double tap at low and high frame rates', () => {
  for (const fps of [20, 30, 60, 90]) {
    const frames = generateSyntheticRep('double_tap', 1400, Math.round(1.4 * fps));
    expect(assessForm('double_tap', frames).valid).toBe(true);
  }
});
