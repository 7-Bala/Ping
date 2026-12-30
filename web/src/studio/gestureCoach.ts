/**
 * Pure TypeScript 21-landmark 3D hand physics verifier for the Phase 7 Training Studio.
 * Zero browser/DOM dependencies so it is 100% unit-testable in Node/Vitest.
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
    return {
      valid: target === 'idle' || target === 'hard_negative',
      score: target === 'idle' || target === 'hard_negative' ? 1.0 : 0.0,
      peakOffsetMs: 0,
      cue: STUDIO_TARGET_CUES[target],
      metrics: emptyMetrics,
    };
  }

  const endTs = frames[frames.length - 1]!.tsMs;
  const parsed = frames.map((f) => ({ tsMs: f.tsMs, m: computeFrameMetrics(f.landmarks) }));
  const present = parsed.filter((p) => p.m.handPresent);
  const activeHandRatio = present.length / parsed.length;
  const maxHandScale = present.reduce((acc, p) => Math.max(acc, p.m.handScale), 0);

  if (target === 'idle' || target === 'hard_negative') {
    const valid = activeHandRatio < 0.15;
    return {
      valid,
      score: valid ? clamp01(1 - activeHandRatio * 2) : 0.1,
      peakOffsetMs: 0,
      cue: valid ? 'Clean idle / hard-negative capture' : STUDIO_TARGET_CUES[target],
      metrics: { ...emptyMetrics, activeHandRatio, maxHandScale },
    };
  }

  if (present.length < 6) {
    return {
      valid: false,
      score: 0.05,
      peakOffsetMs: 0,
      cue: 'Hand not clearly visible — center your palm in frame',
      metrics: { ...emptyMetrics, activeHandRatio, maxHandScale },
    };
  }

  // Build instantaneous velocities & locate peak motion timestamp
  const vxs: number[] = [];
  const vys: number[] = [];
  const vScales: number[] = [];
  let peakSpeed = -1;
  let peakTs = present[Math.floor(present.length / 2)]!.tsMs;

  for (let i = 1; i < present.length; i++) {
    const dt = Math.max(0.016, (present[i]!.tsMs - present[i - 1]!.tsMs) / 1000);
    const vx = (present[i]!.m.palmX - present[i - 1]!.m.palmX) / dt;
    const vy = (present[i]!.m.palmY - present[i - 1]!.m.palmY) / dt;
    const vs = (present[i]!.m.handScale - present[i - 1]!.m.handScale) / dt;
    vxs.push(vx);
    vys.push(vy);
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
  const deltaScale = last.handScale - first.handScale;
  const cx = mean(xs);
  const cy = mean(ys);
  const drift = mean(present.map((p) => Math.hypot(p.m.palmX - cx, p.m.palmY - cy)));
  const holdSec = (present[present.length - 1]!.tsMs - present[0]!.tsMs) / 1000;

  const revsX = countSignReversals(vxs, 0.16);
  const revsScale = countSignReversals(vScales, 0.08);
  const reversals = Math.max(revsX, revsScale);

  // Angular sweep around centroid for `orbit`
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

  // Forward pulse counter for `double_tap`
  const sMin = Math.min(...scales);
  const sMax = Math.max(...scales);
  const pulseThresh = sMin + 0.45 * Math.max(0.02, sMax - sMin);
  let pulseCount = 0;
  let inPulse = false;
  let lastPulseEndMs = -1e9;
  for (const p of present) {
    const hi = sMax - sMin >= 0.035 && p.m.handScale >= pulseThresh;
    if (hi && !inPulse) {
      if (p.tsMs - lastPulseEndMs >= 120) {
        pulseCount += 1;
      }
      inPulse = true;
    } else if (!hi && inPulse) {
      inPulse = false;
      lastPulseEndMs = p.tsMs;
    }
  }

  const metrics = {
    activeHandRatio,
    reversals,
    deltaX,
    deltaScale,
    drift,
    angularSweepDeg,
    pulseCount,
    holdSec,
    maxHandScale,
  };

  let valid = false;
  let score = 0.2;
  let cue = STUDIO_TARGET_CUES[target];

  if (target === 'wave') {
    valid = revsX >= 2 && spanX >= 0.16;
    score = valid ? clamp01(0.55 + 0.12 * revsX + 0.6 * spanX) : 0.22;
    if (valid) cue = 'Clean wave verified';
  } else if (target === 'push') {
    valid = deltaScale >= 0.055 && revsScale <= 1;
    score = valid ? clamp01(0.55 + deltaScale * 2.5) : 0.2;
    if (valid) cue = 'Clean push verified';
  } else if (target === 'pull') {
    valid = deltaScale <= -0.055 && revsScale <= 1;
    score = valid ? clamp01(0.55 + Math.abs(deltaScale) * 2.5) : 0.2;
    if (valid) cue = 'Clean pull verified';
  } else if (target === 'hold') {
    const inZone = maxHandScale >= SWEET_SPOT_MIN_SCALE && maxHandScale <= SWEET_SPOT_MAX_SCALE + 0.04;
    valid = holdSec >= 0.85 && drift <= 0.055 && inZone;
    score = valid ? clamp01(0.95 - drift * 6) : 0.25;
    if (valid) cue = 'Steady hold verified';
  } else if (target === 'double_tap') {
    valid = pulseCount >= 2 && (sMax - sMin) >= 0.035;
    score = valid ? clamp01(0.65 + (sMax - sMin) * 2.5) : 0.22;
    if (valid) cue = 'Double tap verified';
  } else if (target === 'orbit') {
    valid = angularSweepDeg >= 220 && drift >= 0.055;
    score = valid ? clamp01(0.5 + (angularSweepDeg / 540) * 0.5) : 0.2;
    if (valid) cue = 'Smooth orbit verified';
  } else if (target === 'swipe') {
    valid = Math.abs(deltaX) >= 0.30 && revsX <= 1;
    score = valid ? clamp01(0.55 + Math.abs(deltaX) * 0.7) : 0.2;
    if (valid) cue = 'Clean swipe verified';
  }

  return { valid, score, peakOffsetMs, cue, metrics };
}
