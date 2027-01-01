/**
 * Pure TypeScript 21-landmark 3D hand physics verifier & live in-flight coach
 * for the Phase 7 / 7.6 Training Studio. Zero browser/DOM dependencies.
 */

export interface HandLandmark {
  x: number; // normalized [0..1]
  y: number; // normalized [0..1]
  z: number; // relative depth
}

export interface LandmarkFrame {
  tsMs: number;
  landmarks: HandLandmark[] | null;
}

export type StudioTargetKey =
  | 'idle'
  | 'hard_negative'
  | 'wave'
  | 'push'
  | 'pull'
  | 'hold'
  | 'double_tap'
  | 'orbit'
  | 'swipe';

export type DistanceZone = 'none' | 'too_close' | 'sweet_spot' | 'too_far';

export type GuideArchetype =
  | 'wave'
  | 'push'
  | 'pull'
  | 'hold'
  | 'double_tap'
  | 'orbit'
  | 'swipe'
  | 'clear_frame';

export interface GestureGuideSpec {
  title: string;
  shortStep: string;
  checklistLabels: string[];
  guideArchetype: GuideArchetype;
}

export type ChecklistState = 'pending' | 'ok' | 'warn' | 'fail';
export type FlagSeverity = 'neutral' | 'ok' | 'warn' | 'fail';

export interface ChecklistItem {
  label: string;
  state: ChecklistState;
}

export interface LiveProgress {
  zone: DistanceZone;
  progress: number; // 0..1
  checklist: ChecklistItem[];
  liveCue: string;
  flagSeverity: FlagSeverity;
}

export interface FrameMetrics {
  handPresent: boolean;
  palmX: number;
  palmY: number;
  palmZ: number;
  handScale: number; // wrist(0) -> middle MCP(9) distance
  zone: DistanceZone;
}

export interface RepEvaluation {
  valid: boolean;
  score: number; // 0..1
  peakOffsetMs: number; // ms from peak motion back to end of capture
  cue: string;
  failCode: string;
  metrics: {
    activeHandRatio: number;
    reversals: number;
    deltaX: number;
    deltaScale: number;
    drift: number;
    angularSweepDeg: number;
    pulseCount: number;
    holdSec: number;
    maxHandScale: number;
  };
}

export const SWEET_SPOT_MIN_SCALE = 0.11;
export const SWEET_SPOT_MAX_SCALE = 0.34;

export const STUDIO_TARGET_CUES: Record<StudioTargetKey, string> = {
  idle: 'Keep hands out of frame during idle/hard-negative',
  hard_negative: 'Keep hands out of frame during idle/hard-negative',
  wave: 'Wave briskly back & forth (2–3 swings)',
  push: 'Push cleanly toward screen, then stop',
  pull: 'Start close (~15 cm), pull briskly back',
  hold: 'Hold flat palm still in the sweet spot',
  double_tap: 'Do two short forward jabs (knock… knock)',
  orbit: 'Draw 1–2 smooth circles in front of screen',
  swipe: 'One straight brisk pass left → right',
};

const GESTURE_GUIDE_SPECS: Record<StudioTargetKey, GestureGuideSpec> = {
  idle: {
    title: 'Idle',
    shortStep: 'Keep both hands out of frame',
    checklistLabels: ['Hands out of frame'],
    guideArchetype: 'clear_frame',
  },
  hard_negative: {
    title: 'Hard Neg',
    shortStep: 'Room noise only — hands out of frame',
    checklistLabels: ['Hands out of frame'],
    guideArchetype: 'clear_frame',
  },
  wave: {
    title: 'Wave',
    shortStep: '2–3 brisk side-to-side swings',
    checklistLabels: ['Sweet spot', '2+ swings', 'Clear travel'],
    guideArchetype: 'wave',
  },
  push: {
    title: 'Push',
    shortStep: 'Push straight forward toward screen',
    checklistLabels: ['Sweet spot', 'Move forward', 'Straight path'],
    guideArchetype: 'push',
  },
  pull: {
    title: 'Pull',
    shortStep: 'Start close, pull briskly back',
    checklistLabels: ['Start close', 'Pull back', 'Clean stop'],
    guideArchetype: 'pull',
  },
  hold: {
    title: 'Hold',
    shortStep: 'Hold flat palm steady for ~0.9s',
    checklistLabels: ['Sweet spot', 'Hold still 0.9s'],
    guideArchetype: 'hold',
  },
  double_tap: {
    title: 'Double Tap',
    shortStep: 'Two short forward jabs (knock… knock)',
    checklistLabels: ['Jab 1', 'Brief pause', 'Jab 2'],
    guideArchetype: 'double_tap',
  },
  orbit: {
    title: 'Orbit',
    shortStep: 'Trace 1 smooth circle in front of screen',
    checklistLabels: ['Sweet spot', 'Circle >= 220°'],
    guideArchetype: 'orbit',
  },
  swipe: {
    title: 'Swipe',
    shortStep: 'One straight brisk pass left → right',
    checklistLabels: ['Start left/right', 'Brisk full pass'],
    guideArchetype: 'swipe',
  },
};

export function getGestureGuideSpec(targetGesture: StudioTargetKey): GestureGuideSpec {
  return GESTURE_GUIDE_SPECS[targetGesture];
}

export function classifyDistanceZone(handScale: number, present: boolean): DistanceZone {
  if (!present || handScale <= 0) return 'none';
  if (handScale > SWEET_SPOT_MAX_SCALE) return 'too_close';
  if (handScale < SWEET_SPOT_MIN_SCALE) return 'too_far';
  return 'sweet_spot';
}

export function computeFrameMetrics(landmarks: HandLandmark[] | null): FrameMetrics {
  if (!landmarks || landmarks.length < 18) {
    return { handPresent: false, palmX: 0.5, palmY: 0.5, palmZ: 0, handScale: 0, zone: 'none' };
  }
  const wrist = landmarks[0]!;
  const indexMcp = landmarks[5]!;
  const middleMcp = landmarks[9]!;
  const ringMcp = landmarks[13]!;
  const pinkyMcp = landmarks[17]!;

  const palmX = (wrist.x + indexMcp.x + middleMcp.x + ringMcp.x + pinkyMcp.x) / 5;
  const palmY = (wrist.y + indexMcp.y + middleMcp.y + ringMcp.y + pinkyMcp.y) / 5;
  const palmZ = (wrist.z + indexMcp.z + middleMcp.z + ringMcp.z + pinkyMcp.z) / 5;
  const dx = middleMcp.x - wrist.x;
  const dy = middleMcp.y - wrist.y;
  const handScale = Math.hypot(dx, dy);

  return {
    handPresent: true,
    palmX,
    palmY,
    palmZ,
    handScale,
    zone: classifyDistanceZone(handScale, true),
  };
}

function countSignReversals(values: number[], deadband: number): number {
  let revs = 0;
  let lastSign = 0;
  for (const v of values) {
    if (Math.abs(v) < deadband) continue;
    const s = v > 0 ? 1 : -1;
    if (lastSign !== 0 && s !== lastSign) revs += 1;
    lastSign = s;
  }
  return revs;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

interface ExtractedKinematics {
  endTs: number;
  activeHandRatio: number;
  maxHandScale: number;
  presentCount: number;
  lastZone: DistanceZone;
  firstScale: number;
  firstPalmX: number;
  peakOffsetMs: number;
  deltaX: number;
  spanX: number;
  spanY: number;
  deltaScale: number;
  drift: number;
  holdSec: number;
  revsX: number;
  revsScale: number;
  reversals: number;
  angularSweepDeg: number;
  pulseCount: number;
  sawPauseAfterFirstPulse: boolean;
  scaleSpan: number;
}

function extractKinematics(frames: LandmarkFrame[]): ExtractedKinematics {
  const endTs = frames[frames.length - 1]!.tsMs;
  const parsed = frames.map((f) => ({ tsMs: f.tsMs, m: computeFrameMetrics(f.landmarks) }));
  const present = parsed.filter((p) => p.m.handPresent);
  const activeHandRatio = present.length / parsed.length;
  const maxHandScale = present.reduce((acc, p) => Math.max(acc, p.m.handScale), 0);
  const lastZone = parsed[parsed.length - 1]!.m.zone;

  if (present.length === 0) {
    return {
      endTs,
      activeHandRatio,
      maxHandScale,
      presentCount: 0,
      lastZone,
      firstScale: 0,
      firstPalmX: 0.5,
      peakOffsetMs: 0,
      deltaX: 0,
      spanX: 0,
      spanY: 0,
      deltaScale: 0,
      drift: 0,
      holdSec: 0,
      revsX: 0,
      revsScale: 0,
      reversals: 0,
      angularSweepDeg: 0,
      pulseCount: 0,
      sawPauseAfterFirstPulse: false,
      scaleSpan: 0,
    };
  }

  const vxs: number[] = [];
  const vScales: number[] = [];
  let peakSpeed = -1;
  let peakTs = present[Math.floor(present.length / 2)]!.tsMs;

  for (let i = 1; i < present.length; i++) {
    const dt = Math.max(0.016, (present[i]!.tsMs - present[i - 1]!.tsMs) / 1000);
    const vx = (present[i]!.m.palmX - present[i - 1]!.m.palmX) / dt;
    const vy = (present[i]!.m.palmY - present[i - 1]!.m.palmY) / dt;
    const vs = (present[i]!.m.handScale - present[i - 1]!.m.handScale) / dt;
    vxs.push(vx);
    vScales.push(vs);
    const spd = Math.hypot(vx, vy) + Math.abs(vs) * 2.2;
    if (spd > peakSpeed) {
      peakSpeed = spd;
      peakTs = present[i]!.tsMs;
    }
  }

  const peakOffsetMs = Math.max(0, endTs - peakTs);
  const first = present[0]!.m;
  const last = present[present.length - 1]!.m;
  const xs = present.map((p) => p.m.palmX);
  const ys = present.map((p) => p.m.palmY);
  const scales = present.map((p) => p.m.handScale);

  const deltaX = last.palmX - first.palmX;
  const spanX = Math.max(...xs) - Math.min(...xs);
  const spanY = Math.max(...ys) - Math.min(...ys);
  const deltaScale = last.handScale - first.handScale;
  const cx = mean(xs);
  const cy = mean(ys);
  const drift = mean(present.map((p) => Math.hypot(p.m.palmX - cx, p.m.palmY - cy)));
  const holdSec = (present[present.length - 1]!.tsMs - present[0]!.tsMs) / 1000;

  const revsX = countSignReversals(vxs, 0.16);
  const revsScale = countSignReversals(vScales, 0.08);
  const reversals = Math.max(revsX, revsScale);

  let angularSweepRad = 0;
  let prevAng: number | null = null;
  for (const p of present) {
    const r = Math.hypot(p.m.palmX - cx, p.m.palmY - cy);
    if (r < 0.03) continue;
    const ang = Math.atan2(p.m.palmY - cy, p.m.palmX - cx);
    if (prevAng !== null) {
      let d = ang - prevAng;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      angularSweepRad += Math.abs(d);
    }
    prevAng = ang;
  }
  const angularSweepDeg = (angularSweepRad * 180) / Math.PI;

  const sMin = Math.min(...scales);
  const sMax = Math.max(...scales);
  const scaleSpan = sMax - sMin;
  const pulseThresh = sMin + 0.45 * Math.max(0.02, scaleSpan);
  let pulseCount = 0;
  let inPulse = false;
  let sawPauseAfterFirstPulse = false;
  let lastPulseEndMs = -1e9;
  for (const p of present) {
    const hi = scaleSpan >= 0.035 && p.m.handScale >= pulseThresh;
    if (hi && !inPulse) {
      if (p.tsMs - lastPulseEndMs >= 120) {
        pulseCount += 1;
      }
      inPulse = true;
    } else if (!hi && inPulse) {
      inPulse = false;
      lastPulseEndMs = p.tsMs;
      if (pulseCount === 1) sawPauseAfterFirstPulse = true;
    }
  }

  return {
    endTs,
    activeHandRatio,
    maxHandScale,
    presentCount: present.length,
    lastZone,
    firstScale: first.handScale,
    firstPalmX: first.palmX,
    peakOffsetMs,
    deltaX,
    spanX,
    spanY,
    deltaScale,
    drift,
    holdSec,
    revsX,
    revsScale,
    reversals,
    angularSweepDeg,
    pulseCount,
    sawPauseAfterFirstPulse,
    scaleSpan,
  };
}

export function evaluateLiveProgress(
  targetGesture: StudioTargetKey,
  frames: LandmarkFrame[],
): LiveProgress {
  const spec = getGestureGuideSpec(targetGesture);
  const baseChecklist = (state: ChecklistState = 'pending'): ChecklistItem[] =>
    spec.checklistLabels.map((label) => ({ label, state }));

  if (frames.length === 0) {
    if (targetGesture === 'idle' || targetGesture === 'hard_negative') {
      return {
        zone: 'none',
        progress: 0,
        checklist: baseChecklist('ok'),
        liveCue: 'Keep hands clear of frame',
        flagSeverity: 'neutral',
      };
    }
    return {
      zone: 'none',
      progress: 0,
      checklist: baseChecklist('pending'),
      liveCue:
        targetGesture === 'pull'
          ? 'Start close to screen, then pull back'
          : 'Raise palm into sweet-spot box',
      flagSeverity: 'neutral',
    };
  }

  const k = extractKinematics(frames);
  if (targetGesture === 'idle' || targetGesture === 'hard_negative') {
    const handSeen = k.lastZone !== 'none' || k.activeHandRatio >= 0.15;
    if (handSeen) {
      return {
        zone: k.lastZone,
        progress: 0,
        checklist: [{ label: spec.checklistLabels[0]!, state: 'fail' }],
        liveCue: 'Keep hands clear of frame',
        flagSeverity: 'fail',
      };
    }
    return {
      zone: 'none',
      progress: clamp01(frames.length / 24),
      checklist: [{ label: spec.checklistLabels[0]!, state: 'ok' }],
      liveCue: 'Frame clear — stay still',
      flagSeverity: 'ok',
    };
  }

  if (k.presentCount === 0) {
    return {
      zone: 'none',
      progress: 0,
      checklist: baseChecklist('pending'),
      liveCue: 'Raise palm into sweet-spot box',
      flagSeverity: 'neutral',
    };
  }

  const zone = k.lastZone;
  const allowCloseStart = targetGesture === 'pull';
  const outOfZone =
    zone === 'too_far' || (zone === 'too_close' && !allowCloseStart);

  if (targetGesture === 'wave') {
    const swingRatio = clamp01(k.revsX / 2);
    const travelRatio = clamp01(k.spanX / 0.16);
    const progress = clamp01(0.6 * swingRatio + 0.4 * travelRatio);
    const zoneState: ChecklistState = outOfZone ? 'warn' : 'ok';
    const swingState: ChecklistState = k.revsX >= 2 ? 'ok' : k.revsX >= 1 ? 'pending' : 'pending';
    const travelState: ChecklistState = k.spanX >= 0.16 ? 'ok' : 'pending';
    let liveCue = 'Wave briskly side-to-side';
    let sev: FlagSeverity = 'neutral';
    if (outOfZone) {
      liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
      sev = 'warn';
    } else if (k.revsX >= 2 && k.spanX >= 0.16) {
      liveCue = 'Great wave — finish cleanly ✓';
      sev = 'ok';
    } else if (k.revsX === 1) {
      liveCue = 'Swing 1/2 done — reverse back';
      sev = 'ok';
    } else if (k.spanX > 0.08) {
      liveCue = 'Swing wider across the box';
    }
    return {
      zone,
      progress,
      checklist: [
        { label: spec.checklistLabels[0]!, state: zoneState },
        { label: spec.checklistLabels[1]!, state: swingState },
        { label: spec.checklistLabels[2]!, state: travelState },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  if (targetGesture === 'push') {
    const fwd = clamp01(k.deltaScale / 0.055);
    const straight = k.revsScale <= 1;
    const wrongDir = k.deltaScale < -0.025;
    let liveCue = 'Push palm toward screen';
    let sev: FlagSeverity = outOfZone ? 'warn' : 'neutral';
    if (wrongDir) {
      liveCue = 'Push forward — not back';
      sev = 'fail';
    } else if (outOfZone) {
      liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
    } else if (fwd >= 1 && straight) {
      liveCue = 'Clean push reached — stop steady ✓';
      sev = 'ok';
    } else if (fwd >= 0.45) {
      liveCue = `Keep pushing forward (${Math.round(fwd * 100)}%)`;
      sev = 'ok';
    }
    return {
      zone,
      progress: wrongDir ? 0 : fwd,
      checklist: [
        { label: spec.checklistLabels[0]!, state: outOfZone ? 'warn' : 'ok' },
        { label: spec.checklistLabels[1]!, state: wrongDir ? 'fail' : fwd >= 1 ? 'ok' : 'pending' },
        { label: spec.checklistLabels[2]!, state: straight ? (fwd >= 0.5 ? 'ok' : 'pending') : 'warn' },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  if (targetGesture === 'pull') {
    const startedClose = k.firstScale >= 0.18;
    const back = clamp01(-k.deltaScale / 0.055);
    const clean = k.revsScale <= 1;
    const wrongDir = k.deltaScale > 0.025;
    let liveCue = startedClose ? 'Pull briskly back' : 'Start slightly closer, then pull back';
    let sev: FlagSeverity = !startedClose ? 'warn' : 'neutral';
    if (wrongDir) {
      liveCue = 'Pull back — not toward screen';
      sev = 'fail';
    } else if (back >= 1 && clean) {
      liveCue = 'Clean pull reached — stop steady ✓';
      sev = 'ok';
    } else if (back >= 0.45) {
      liveCue = `Keep pulling back (${Math.round(back * 100)}%)`;
      sev = 'ok';
    }
    return {
      zone,
      progress: wrongDir ? 0 : back,
      checklist: [
        { label: spec.checklistLabels[0]!, state: startedClose ? 'ok' : 'warn' },
        { label: spec.checklistLabels[1]!, state: wrongDir ? 'fail' : back >= 1 ? 'ok' : 'pending' },
        { label: spec.checklistLabels[2]!, state: clean ? (back >= 0.5 ? 'ok' : 'pending') : 'warn' },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  if (targetGesture === 'hold') {
    const holdRatio = clamp01(k.holdSec / 0.85);
    const steady = k.drift <= 0.055;
    let liveCue = `Hold steady (${Math.min(0.9, k.holdSec).toFixed(1)}/0.9 s)`;
    let sev: FlagSeverity = 'neutral';
    if (outOfZone) {
      liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
      sev = 'warn';
    } else if (!steady) {
      liveCue = 'Hold steadier — reduce hand drift';
      sev = 'warn';
    } else if (holdRatio >= 1) {
      liveCue = 'Steady hold complete ✓';
      sev = 'ok';
    } else {
      sev = 'ok';
    }
    return {
      zone,
      progress: holdRatio,
      checklist: [
        { label: spec.checklistLabels[0]!, state: outOfZone ? 'warn' : 'ok' },
        { label: spec.checklistLabels[1]!, state: !steady ? 'warn' : holdRatio >= 1 ? 'ok' : 'pending' },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  if (targetGesture === 'double_tap') {
    const jab1 = k.pulseCount >= 1;
    const pauseOk = k.sawPauseAfterFirstPulse || k.pulseCount >= 2;
    const jab2 = k.pulseCount >= 2;
    const progress = clamp01(k.pulseCount / 2);
    let liveCue = 'Jab 1 forward toward screen';
    let sev: FlagSeverity = outOfZone ? 'warn' : 'neutral';
    if (outOfZone) {
      liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
    } else if (jab2) {
      liveCue = 'Double tap complete ✓';
      sev = 'ok';
    } else if (jab1 && pauseOk) {
      liveCue = 'Now perform Jab 2';
      sev = 'ok';
    } else if (jab1) {
      liveCue = 'Pause briefly then jab again';
      sev = 'ok';
    }
    return {
      zone,
      progress,
      checklist: [
        { label: spec.checklistLabels[0]!, state: jab1 ? 'ok' : 'pending' },
        { label: spec.checklistLabels[1]!, state: pauseOk ? 'ok' : 'pending' },
        { label: spec.checklistLabels[2]!, state: jab2 ? 'ok' : 'pending' },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  if (targetGesture === 'orbit') {
    const sweepRatio = clamp01(k.angularSweepDeg / 220);
    const bigEnough = k.drift >= 0.055;
    let liveCue = `Circle ${Math.min(220, Math.round(k.angularSweepDeg))}/220°`;
    let sev: FlagSeverity = outOfZone ? 'warn' : 'neutral';
    if (outOfZone) {
      liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
    } else if (sweepRatio >= 1 && bigEnough) {
      liveCue = 'Smooth orbit complete ✓';
      sev = 'ok';
    } else if (k.angularSweepDeg >= 60 && !bigEnough) {
      liveCue = 'Draw a wider circle in front of screen';
      sev = 'warn';
    } else if (k.angularSweepDeg >= 45) {
      sev = 'ok';
    }
    return {
      zone,
      progress: sweepRatio,
      checklist: [
        { label: spec.checklistLabels[0]!, state: outOfZone ? 'warn' : 'ok' },
        { label: spec.checklistLabels[1]!, state: sweepRatio >= 1 && bigEnough ? 'ok' : 'pending' },
      ],
      liveCue,
      flagSeverity: sev,
    };
  }

  // swipe
  const startedEdge = k.firstPalmX <= 0.42 || k.firstPalmX >= 0.58;
  const passRatio = clamp01(Math.abs(k.deltaX) / 0.30);
  const straight = k.revsX <= 1;
  let liveCue = startedEdge ? 'Sweep straight across frame' : 'Start near left or right edge';
  let sev: FlagSeverity = !startedEdge && k.presentCount < 4 ? 'warn' : 'neutral';
  if (outOfZone) {
    liveCue = zone === 'too_close' ? 'Step back slightly into box' : 'Move closer into box';
    sev = 'warn';
  } else if (!straight) {
    liveCue = 'One straight pass — avoid waving back';
    sev = 'warn';
  } else if (passRatio >= 1) {
    liveCue = 'Clean swipe complete ✓';
    sev = 'ok';
  } else if (passRatio >= 0.4) {
    liveCue = `Keep sweeping (${Math.round(passRatio * 100)}%)`;
    sev = 'ok';
  }
  return {
    zone,
    progress: passRatio,
    checklist: [
      { label: spec.checklistLabels[0]!, state: startedEdge ? 'ok' : 'warn' },
      { label: spec.checklistLabels[1]!, state: passRatio >= 1 && straight ? 'ok' : !straight ? 'warn' : 'pending' },
    ],
    liveCue,
    flagSeverity: sev,
  };
}

export function evaluateRep(target: StudioTargetKey, frames: LandmarkFrame[]): RepEvaluation {
  const emptyMetrics = {
    activeHandRatio: 0,
    reversals: 0,
    deltaX: 0,
    deltaScale: 0,
    drift: 0,
    angularSweepDeg: 0,
    pulseCount: 0,
    holdSec: 0,
    maxHandScale: 0,
  };

  if (frames.length === 0) {
    const isClear = target === 'idle' || target === 'hard_negative';
    return {
      valid: isClear,
      score: isClear ? 1.0 : 0.0,
      peakOffsetMs: 0,
      cue: STUDIO_TARGET_CUES[target],
      failCode: isClear ? '' : 'hand_missing',
      metrics: emptyMetrics,
    };
  }

  const k = extractKinematics(frames);

  if (target === 'idle' || target === 'hard_negative') {
    const valid = k.activeHandRatio < 0.15;
    return {
      valid,
      score: valid ? clamp01(1 - k.activeHandRatio * 2) : 0.1,
      peakOffsetMs: 0,
      cue: valid ? 'Clean idle / hard-negative capture' : STUDIO_TARGET_CUES[target],
      failCode: valid ? '' : 'hand_in_frame',
      metrics: { ...emptyMetrics, activeHandRatio: k.activeHandRatio, maxHandScale: k.maxHandScale },
    };
  }

  if (k.presentCount < 6) {
    return {
      valid: false,
      score: 0.05,
      peakOffsetMs: 0,
      cue: 'Hand not clearly visible — center your palm in frame',
      failCode: 'hand_missing',
      metrics: { ...emptyMetrics, activeHandRatio: k.activeHandRatio, maxHandScale: k.maxHandScale },
    };
  }

  const metrics = {
    activeHandRatio: k.activeHandRatio,
    reversals: k.reversals,
    deltaX: k.deltaX,
    deltaScale: k.deltaScale,
    drift: k.drift,
    angularSweepDeg: k.angularSweepDeg,
    pulseCount: k.pulseCount,
    holdSec: k.holdSec,
    maxHandScale: k.maxHandScale,
  };

  let valid = false;
  let score = 0.2;
  let cue = STUDIO_TARGET_CUES[target];
  let failCode = 'invalid_form';

  if (target === 'wave') {
    valid = k.revsX >= 2 && k.spanX >= 0.16;
    score = valid ? clamp01(0.55 + 0.12 * k.revsX + 0.6 * k.spanX) : 0.22;
    if (valid) {
      cue = 'Clean wave verified';
      failCode = '';
    } else if (k.revsX < 2) {
      cue = `Only ${k.revsX} swing${k.revsX === 1 ? '' : 's'} — wave 2+ times side-to-side`;
      failCode = 'too_few_swings';
    } else {
      cue = 'Wave wider across the sweet spot';
      failCode = 'small_travel';
    }
  } else if (target === 'push') {
    valid = k.deltaScale >= 0.055 && k.revsScale <= 1;
    score = valid ? clamp01(0.55 + k.deltaScale * 2.5) : 0.2;
    if (valid) {
      cue = 'Clean push verified';
      failCode = '';
    } else {
      cue = k.deltaScale < 0 ? 'Push toward screen, not away' : 'Push further forward cleanly';
      failCode = 'wrong_direction';
    }
  } else if (target === 'pull') {
    valid = k.deltaScale <= -0.055 && k.revsScale <= 1;
    score = valid ? clamp01(0.55 + Math.abs(k.deltaScale) * 2.5) : 0.2;
    if (valid) {
      cue = 'Clean pull verified';
      failCode = '';
    } else {
      cue = k.deltaScale > 0 ? 'Pull away from screen, not closer' : 'Start closer and pull further back';
      failCode = 'wrong_direction';
    }
  } else if (target === 'hold') {
    const inZone = k.maxHandScale >= SWEET_SPOT_MIN_SCALE && k.maxHandScale <= SWEET_SPOT_MAX_SCALE + 0.04;
    valid = k.holdSec >= 0.85 && k.drift <= 0.055 && inZone;
    score = valid ? clamp01(0.95 - k.drift * 6) : 0.25;
    if (valid) {
      cue = 'Steady hold verified';
      failCode = '';
    } else if (!inZone) {
      cue = 'Hold palm inside sweet-spot distance box';
      failCode = 'out_of_zone';
    } else if (k.holdSec < 0.85) {
      cue = `Hold longer (${k.holdSec.toFixed(1)}s / 0.9s)`;
      failCode = 'too_short_hold';
    } else {
      cue = 'Keep palm steadier (less drift)';
      failCode = 'hold_drift';
    }
  } else if (target === 'double_tap') {
    valid = k.pulseCount >= 2 && k.scaleSpan >= 0.035;
    score = valid ? clamp01(0.65 + k.scaleSpan * 2.5) : 0.22;
    if (valid) {
      cue = 'Double tap verified';
      failCode = '';
    } else {
      cue = k.pulseCount === 1 ? 'Add second jab after brief pause' : 'Perform two crisp forward jabs';
      failCode = 'missing_second_jab';
    }
  } else if (target === 'orbit') {
    valid = k.angularSweepDeg >= 220 && k.drift >= 0.055;
    score = valid ? clamp01(0.5 + (k.angularSweepDeg / 540) * 0.5) : 0.2;
    if (valid) {
      cue = 'Smooth orbit verified';
      failCode = '';
    } else {
      cue = 'Trace a wider smooth circle (>= 220°)';
      failCode = 'small_orbit';
    }
  } else if (target === 'swipe') {
    valid = Math.abs(k.deltaX) >= 0.30 && k.revsX <= 1;
    score = valid ? clamp01(0.55 + Math.abs(k.deltaX) * 0.7) : 0.2;
    if (valid) {
      cue = 'Clean swipe verified';
      failCode = '';
    } else {
      cue = k.revsX > 1 ? 'Use one straight pass — no reversal' : 'Swipe further across frame';
      failCode = 'incomplete_swipe';
    }
  }

  return { valid, score, peakOffsetMs: k.peakOffsetMs, cue, failCode, metrics };
}

/**
 * Resamples MediaPipe's observed 21-landmark palm trajectory over a 1.6 s window
 * centered/aligned to `peakOffsetMs` into a clean finite `(40, 4)` float32 array:
 * `[vx, vy, vz_scale_vel, hand_scale]` for Phase 9 multi-task kinematic distillation.
 */
export function extractVisionKinematics(
  frames: LandmarkFrame[],
  peakOffsetMs = 0,
  targetFrames = 40,
): number[][] {
  const out: number[][] = Array.from({ length: targetFrames }, () => [0, 0, 0, 0]);
  const present = frames
    .map((f) => ({ tsMs: f.tsMs, m: computeFrameMetrics(f.landmarks) }))
    .filter((p) => p.m.handPresent);
  if (present.length < 2) {
    return out;
  }

  const endTs = frames[frames.length - 1]!.tsMs;
  const peakTs = endTs - Math.max(0, peakOffsetMs);
  const windowMs = 1600;
  // Match the sonar ring's latest-tail clamp. Never extrapolate future frames.
  const tStart = Math.min(peakTs - windowMs * 0.5, endTs - windowMs);
  const srcTs = present.map((p) => p.tsMs);
  const srcX = present.map((p) => p.m.palmX);
  const srcY = present.map((p) => p.m.palmY);
  const srcS = present.map((p) => p.m.handScale);

  const interp = (vals: number[], t: number): number => {
    if (t <= srcTs[0]!) return vals[0]!;
    if (t >= srcTs[srcTs.length - 1]!) return vals[vals.length - 1]!;
    let hi = 1;
    while (hi < srcTs.length - 1 && srcTs[hi]! < t) hi += 1;
    const lo = hi - 1;
    const span = Math.max(1e-3, srcTs[hi]! - srcTs[lo]!);
    const alpha = (t - srcTs[lo]!) / span;
    return vals[lo]! + alpha * (vals[hi]! - vals[lo]!);
  };

  const dtSec = windowMs / Math.max(1, targetFrames - 1) / 1000;
  const xs: number[] = [];
  const ys: number[] = [];
  const ss: number[] = [];
  for (let i = 0; i < targetFrames; i++) {
    const t = tStart + (i / Math.max(1, targetFrames - 1)) * windowMs;
    xs.push(interp(srcX, t));
    ys.push(interp(srcY, t));
    ss.push(interp(srcS, t));
  }

  for (let i = 0; i < targetFrames; i++) {
    const prev = Math.max(0, i - 1);
    const vx = Math.max(-5, Math.min(5, (xs[i]! - xs[prev]!) / dtSec));
    const vy = Math.max(-5, Math.min(5, (ys[i]! - ys[prev]!) / dtSec));
    const vz = Math.max(-5, Math.min(5, (ss[i]! - ss[prev]!) / dtSec));
    const sc = Math.max(0, Math.min(2, ss[i]!));
    out[i] = [
      Number.isFinite(vx) ? Number(vx.toFixed(5)) : 0,
      Number.isFinite(vy) ? Number(vy.toFixed(5)) : 0,
      Number.isFinite(vz) ? Number(vz.toFixed(5)) : 0,
      Number.isFinite(sc) ? Number(sc.toFixed(5)) : 0,
    ];
  }
  return out;
}

function detectDistinctDoubleTapPeaks(frames: LandmarkFrame[]): {
  isDoubleTap: boolean;
  scaleProminence: number;
} {
  if (frames.length < 10) return { isDoubleTap: false, scaleProminence: 0 };
  const startTs = frames[0]!.tsMs;
  const endTs = frames[frames.length - 1]!.tsMs;
  // Ignore first 200 ms entry and last 150 ms drop/exit transients
  const interior = frames
    .filter((f) => f.tsMs >= startTs + 200 && f.tsMs <= endTs - 150)
    .map((f) => ({ tsMs: f.tsMs, m: computeFrameMetrics(f.landmarks) }))
    .filter((p) => p.m.handPresent);

  if (interior.length < 8) return { isDoubleTap: false, scaleProminence: 0 };

  const scales = interior.map((p) => p.m.handScale);
  const sMin = Math.min(...scales);
  const sMax = Math.max(...scales);
  const span = sMax - sMin;
  if (span < 0.04) return { isDoubleTap: false, scaleProminence: 0 };

  // Find local maxima where scale rises >= 0.028 above valley and retracts >= 0.022 afterward
  const peaks: { tsMs: number; val: number; idx: number }[] = [];
  for (let i = 1; i < interior.length - 1; i++) {
    const prev = scales[i - 1]!;
    const cur = scales[i]!;
    const next = scales[i + 1]!;
    if (cur >= prev && cur >= next && cur >= sMin + 0.55 * span) {
      if (peaks.length === 0 || interior[i]!.tsMs - peaks[peaks.length - 1]!.tsMs >= 100) {
        peaks.push({ tsMs: interior[i]!.tsMs, val: cur, idx: i });
      } else if (cur > peaks[peaks.length - 1]!.val) {
        peaks[peaks.length - 1] = { tsMs: interior[i]!.tsMs, val: cur, idx: i };
      }
    }
  }
  if (peaks.length !== 2) return { isDoubleTap: false, scaleProminence: 0 };

  const p1 = peaks[0]!;
  const p2 = peaks[1]!;
  const sepMs = p2.tsMs - p1.tsMs;
  if (sepMs < 150 || sepMs > 480) return { isDoubleTap: false, scaleProminence: 0 };

  // Must actually retract between the two jabs AND drop after peak 2
  const valleySlice = scales.slice(p1.idx, p2.idx + 1);
  const valley = Math.min(...valleySlice);
  const retractBetween = Math.min(p1.val, p2.val) - valley;
  const tailMin = Math.min(...scales.slice(p2.idx));
  const retractAfter = p2.val - tailMin;
  if (retractBetween < 0.022 || retractAfter < 0.015) {
    return { isDoubleTap: false, scaleProminence: 0 };
  }
  return { isDoubleTap: true, scaleProminence: span };
}

function computeOrbitWindingConsistency(frames: LandmarkFrame[]): number {
  const pts = frames
    .map((f) => computeFrameMetrics(f.landmarks))
    .filter((m) => m.handPresent);
  if (pts.length < 6) return 0;
  const cx = mean(pts.map((p) => p.palmX));
  const cy = mean(pts.map((p) => p.palmY));
  let posSteps = 0;
  let negSteps = 0;
  let prevAng = Math.atan2(pts[0]!.palmY - cy, pts[0]!.palmX - cx);
  for (let i = 1; i < pts.length; i++) {
    const ang = Math.atan2(pts[i]!.palmY - cy, pts[i]!.palmX - cx);
    let d = ang - prevAng;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    prevAng = ang;
    if (Math.abs(d) >= 0.025) {
      if (d > 0) posSteps += 1;
      else negSteps += 1;
    }
  }
  const total = posSteps + negSteps;
  if (total < 4) return 0;
  return Math.max(posSteps, negSteps) / total;
}

/**
 * Pure TS 3D-landmark gesture auto-detector for **Shadow Live Practice** inside `/?studio=1`.
 * Evaluates a completed hand-motion window and returns the best-matching gesture + confidence,
 * or `null` when motion is ambiguous / absent.
 */
export function classifyVisionGesture(
  frames: LandmarkFrame[],
): { gesture: StudioTargetKey; confidence: number } | null {
  if (frames.length < 6) return null;
  const k = extractKinematics(frames);
  if (k.presentCount < 6 || k.activeHandRatio < 0.25) return null;

  // Strict Phase 9.1 double-tap guard: 2 distinct forward-then-retract interior peaks
  // separated by 150–480 ms, low lateral displacement (< 0.16), low angular sweep (< 120°).
  if (k.spanX < 0.16 && k.angularSweepDeg < 120 && k.revsX <= 1) {
    const dt = detectDistinctDoubleTapPeaks(frames);
    if (dt.isDoubleTap) {
      return { gesture: 'double_tap', confidence: clamp01(0.70 + dt.scaleProminence * 2.0) };
    }
  }
  // Strict Phase 9.2 orbit guard: >= 250° sweep, balanced ellipse aspect [0.35, 2.8],
  // both spans >= 0.10, and >= 72% consistent winding direction (rejects vertical jitter / arcs).
  const orbitAspect = k.spanX / Math.max(k.spanY, 1e-4);
  if (
    k.angularSweepDeg >= 250 &&
    k.drift >= 0.055 &&
    k.spanX >= 0.10 &&
    k.spanY >= 0.10 &&
    orbitAspect >= 0.35 &&
    orbitAspect <= 2.8 &&
    computeOrbitWindingConsistency(frames) >= 0.72
  ) {
    return { gesture: 'orbit', confidence: clamp01(0.62 + (k.angularSweepDeg / 540) * 0.35) };
  }
  if (k.revsX >= 2 && k.spanX >= 0.16) {
    return { gesture: 'wave', confidence: clamp01(0.64 + 0.09 * k.revsX + 0.5 * k.spanX) };
  }
  if (Math.abs(k.deltaX) >= 0.30 && k.revsX <= 1) {
    return { gesture: 'swipe', confidence: clamp01(0.62 + Math.abs(k.deltaX) * 0.55) };
  }
  if (k.deltaScale >= 0.055 && k.revsScale <= 1) {
    return { gesture: 'push', confidence: clamp01(0.64 + k.deltaScale * 2.2) };
  }
  if (k.deltaScale <= -0.055 && k.revsScale <= 1) {
    return { gesture: 'pull', confidence: clamp01(0.64 + Math.abs(k.deltaScale) * 2.2) };
  }
  if (
    k.holdSec >= 0.85 &&
    k.drift <= 0.055 &&
    k.maxHandScale >= SWEET_SPOT_MIN_SCALE &&
    k.maxHandScale <= SWEET_SPOT_MAX_SCALE + 0.04
  ) {
    return { gesture: 'hold', confidence: clamp01(0.92 - k.drift * 5.0) };
  }
  return null;
}

export function countSweetSpotFrames(frames: LandmarkFrame[]): number {
  return frames.filter((f) => computeFrameMetrics(f.landmarks).zone === 'sweet_spot').length;
}

export interface DirectedGateInput {
  directedTarget: StudioTargetKey;
  visionGesture: StudioTargetKey;
  visionConfidence: number;
  currentCount: number;
  repsPerClass: number;
  minConfidence?: number; // default 0.90 (Camera threshold)
  minSnrDb?: number | null; // optional acoustic SNR check (>= 38 dB)
  snrFloorDb?: number; // default 38 dB
  targetedEvalValid?: boolean; // targeted evaluateRep result for any gesture
  targetedEvalScore?: number;
  // Phase 10.1 dual-trigger Sonar-Match path
  sonarGesture?: StudioTargetKey;
  sonarConfidence?: number;
  sonarMinConfidence?: number; // default 0.50 (configurable 0.45..0.80)
  handDetected?: boolean; // active hand present in sweet spot (>= 5 frames)
}

export interface DirectedGateResult {
  shouldSave: boolean;
  matchedDirected: boolean;
  effectiveScore: number;
  triggerSource: 'vision_90' | 'sonar_match' | 'none';
  reason:
    | 'ok'
    | 'ok_sonar_match'
    | 'wrong_label'
    | 'low_confidence'
    | 'cap_reached'
    | 'low_snr';
}

/**
 * Pure dual-trigger Gold auto-save gate for Phase 10.1 Directed Live Trainer.
 * Auto-saves when:
 *   - Path A (Camera >= 90%): Vision matches directed target at >= minConfidence, OR
 *   - Path B (Sonar-Confirmed Target): Sonar matches directed target at >= sonarMinConfidence
 *     (default 50%) while MediaPipe confirms an active hand in the sweet spot.
 */
export function evaluateDirectedAutoSaveGate(input: DirectedGateInput): DirectedGateResult {
  const minConf = Math.max(0.90, input.minConfidence ?? 0.90);
  const sonarMin = Math.max(0.45, Math.min(0.80, input.sonarMinConfidence ?? 0.50));
  const snrFloor = input.snrFloorDb ?? 38.0;
  const directMatch = input.visionGesture === input.directedTarget;
  const targeted = input.targetedEvalValid ? (input.targetedEvalScore ?? 0) : 0;
  const visionMatched = directMatch || targeted >= minConf;
  const visionEffScore = Math.max(directMatch ? input.visionConfidence : 0, targeted);

  const sonarMatched =
    input.sonarGesture === input.directedTarget &&
    (input.sonarConfidence ?? 0) >= sonarMin &&
    Boolean(input.handDetected);

  const visionPasses = visionMatched && visionEffScore >= minConf;

  if (!visionPasses && !sonarMatched) {
    if (!visionMatched) {
      return {
        shouldSave: false,
        matchedDirected: false,
        effectiveScore: visionEffScore,
        triggerSource: 'none',
        reason: 'wrong_label',
      };
    }
    return {
      shouldSave: false,
      matchedDirected: true,
      effectiveScore: visionEffScore,
      triggerSource: 'none',
      reason: 'low_confidence',
    };
  }

  const triggerSource: 'vision_90' | 'sonar_match' = visionPasses ? 'vision_90' : 'sonar_match';
  const effectiveScore = visionPasses ? visionEffScore : (input.sonarConfidence ?? 0);

  if (input.currentCount >= input.repsPerClass) {
    return {
      shouldSave: false,
      matchedDirected: true,
      effectiveScore,
      triggerSource,
      reason: 'cap_reached',
    };
  }
  if (typeof input.minSnrDb === 'number' && input.minSnrDb > 0 && input.minSnrDb < snrFloor) {
    return {
      shouldSave: false,
      matchedDirected: true,
      effectiveScore,
      triggerSource,
      reason: 'low_snr',
    };
  }
  return {
    shouldSave: true,
    matchedDirected: true,
    effectiveScore,
    triggerSource,
    reason: visionPasses ? 'ok' : 'ok_sonar_match',
  };
}

export interface ConfusionQueueReadinessItem {
  gesture: string;
  f1: number;
  topConfusion?: string;
}

export interface ConfusionQueueInput {
  allowed?: readonly StudioTargetKey[];
  currentTarget: StudioTargetKey;
  counts?: Partial<Record<StudioTargetKey, number>>;
  repsPerClass: number;
  perClassReadiness?: ConfusionQueueReadinessItem[];
  liveHistory?: { visionGesture: StudioTargetKey; matched: boolean }[];
}

export interface ConfusionQueueDecision {
  target: StudioTargetKey | null;
  reason: string;
}

const ACTIVE_QUEUE_GESTURES: StudioTargetKey[] = [
  'wave',
  'swipe',
  'orbit',
  'pull',
  'hold',
  'push',
  'double_tap',
];

function prettyQueueLabel(g: StudioTargetKey): string {
  if (g === 'double_tap') return 'Double Tap';
  return g.charAt(0).toUpperCase() + g.slice(1);
}

/**
 * Pure Phase 10 confusion-driven active queue selector for Directed Auto-Save.
 * Skips mastered gestures (F1 >= 90% and count >= repsPerClass), prioritizes weak
 * classes (< 85% F1 or recent agreement), and interleaves top confused pairs.
 */
export function selectNextConfusionQueueTarget(
  input: ConfusionQueueInput,
): ConfusionQueueDecision {
  const { currentTarget, counts, repsPerClass, perClassReadiness = [], liveHistory = [] } = input;
  const rMap = new Map<string, ConfusionQueueReadinessItem>();
  for (const r of perClassReadiness) rMap.set(r.gesture, r);

  const agreementFor = (g: StudioTargetKey): number | null => {
    const rows = liveHistory.filter((h) => h.visionGesture === g).slice(0, 6);
    if (rows.length === 0) return null;
    return rows.filter((h) => h.matched).length / rows.length;
  };

  const countFor = (g: StudioTargetKey): number => counts?.[g] ?? 0;

  const pool = ACTIVE_QUEUE_GESTURES.filter((g) => (!input.allowed || input.allowed.includes(g)) && countFor(g) < repsPerClass);
  if (!pool.length) return { target: null, reason: 'All gesture caps reached' };

  // 1. Interleave confused partner directly if current class has a non-idle topConfusion
  const curRow = rMap.get(currentTarget);
  const partner = curRow?.topConfusion as StudioTargetKey | undefined;
  if (
    partner &&
    partner !== currentTarget &&
    ACTIVE_QUEUE_GESTURES.includes(partner) &&
    pool.includes(partner) &&
    ((curRow?.f1 ?? 1) < 0.88 || (rMap.get(partner)?.f1 ?? 1) < 0.88)
  ) {
    return {
      target: partner,
      reason: `Weak + Confused Pair (${prettyQueueLabel(currentTarget)} ↔ ${prettyQueueLabel(partner)})`,
    };
  }

  // 2. Score remaining candidates (prefer lower F1, lower live agreement, fewer reps)
  const candidates = pool.filter((g) => g !== currentTarget);
  const searchPool = candidates.length > 0 ? candidates : pool;
  const scored = searchPool.map((g) => {
    const r = rMap.get(g);
    const f1 = r ? r.f1 : 0.72;
    const ag = agreementFor(g);
    const agVal = ag === null ? f1 : ag;
    const cnt = countFor(g);
    const needRepBonus = cnt < repsPerClass ? -0.12 : 0.0;
    const score = f1 * 0.65 + agVal * 0.35 + needRepBonus + (cnt / Math.max(1, repsPerClass)) * 0.08;
    const p = r?.topConfusion as StudioTargetKey | undefined;
    const hasPair = Boolean(
      p && p !== g && pool.includes(p) && f1 < 0.85,
    );
    return { g, f1, ag, cnt, score, pair: hasPair ? p : undefined };
  });
  scored.sort((a, b) => a.score - b.score);
  const pick = scored[0]!;
  if (pick.pair) {
    return {
      target: pick.g,
      reason: `Weak + Confused Pair (${prettyQueueLabel(pick.g)} ↔ ${prettyQueueLabel(pick.pair)})`,
    };
  }
  if (pick.f1 < 0.85 || (pick.ag !== null && pick.ag < 0.85)) {
    return { target: pick.g, reason: `Weak Class (${Math.round(pick.f1 * 100)}% F1)` };
  }
  if (pick.cnt < repsPerClass) {
    return { target: pick.g, reason: `Needs Reps (${pick.cnt}/${repsPerClass})` };
  }
  return { target: pick.g, reason: 'Balanced Rotation' };
}

// A valid movement and a high-confidence acoustic match are separate checks.
// Do not let a stale movement count after the hand has left the frame.
export function assessForm(target: StudioTargetKey, frames: LandmarkFrame[]) {
  const live = evaluateLiveProgress(target, frames);
  const rep = evaluateRep(target, frames);
  const idle = target === 'idle';
  const present = computeFrameMetrics(frames.at(-1)?.landmarks ?? null).handPresent;
  const valid = idle
    ? frames.length >= 24 && frames.every(f => !computeFrameMetrics(f.landmarks).handPresent)
    : present && rep.valid && countSweetSpotFrames(frames) >= 5 && live.flagSeverity !== 'fail';
  if (valid) return { valid, live: { ...live, progress: 1, flagSeverity: 'ok' as const,
    liveCue: idle ? 'Frame clear · Stay still' : 'Correct · ' + rep.cue } };
  const cue = idle ? (frames.some(f => f.landmarks) ? 'Keep both hands out of view' : 'Stay still')
    : !present ? 'Raise your palm inside the guide'
    : live.flagSeverity === 'warn' || live.flagSeverity === 'fail' ? live.liveCue
    : rep.valid ? 'Keep your palm in range' : rep.cue;
  return { valid, live: { ...live, liveCue: cue, progress: Math.min(.99, live.progress),
    flagSeverity: live.flagSeverity === 'ok' ? 'neutral' as const : live.flagSeverity } };
}
