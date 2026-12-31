/**
 * Deterministic synthetic 21-landmark generator for `?studio=1&studio_mock=1` QA and tests.
 */

import type { HandLandmark, LandmarkFrame, StudioTargetKey } from './gestureCoach';

export function buildHandLandmarks(
  palmX: number,
  palmY: number,
  handScale: number,
  palmZ = 0,
): HandLandmark[] {
  const wrist = { x: palmX, y: palmY + handScale * 0.55, z: palmZ };
  const middleMcp = { x: palmX, y: wrist.y - handScale, z: palmZ };
  const pts: HandLandmark[] = [];
  for (let i = 0; i < 21; i++) {
    if (i === 0) {
      pts.push(wrist);
    } else if (i === 9) {
      pts.push(middleMcp);
    } else if (i === 5) {
      pts.push({ x: palmX - handScale * 0.28, y: middleMcp.y + handScale * 0.08, z: palmZ });
    } else if (i === 13) {
      pts.push({ x: palmX + handScale * 0.26, y: middleMcp.y + handScale * 0.08, z: palmZ });
    } else if (i === 17) {
      pts.push({ x: palmX + handScale * 0.46, y: middleMcp.y + handScale * 0.22, z: palmZ });
    } else {
      const fIdx = Math.floor((i - 1) / 4);
      const jIdx = ((i - 1) % 4) + 1;
      const spread = (fIdx - 2) * handScale * 0.22;
      pts.push({
        x: palmX + spread,
        y: wrist.y - handScale * (0.45 + jIdx * 0.24),
        z: palmZ - jIdx * 0.01,
      });
    }
  }
  return pts;
}

export function generateSyntheticRep(
  target: StudioTargetKey,
  durationMs = 1500,
  steps = 32,
  sloppy = false,
): LandmarkFrame[] {
  const frames: LandmarkFrame[] = [];
  for (let i = 0; i < steps; i++) {
    const u = i / Math.max(1, steps - 1);
    const tsMs = u * durationMs;

    if (target === 'idle' || target === 'hard_negative') {
      frames.push({
        tsMs,
        landmarks: sloppy ? buildHandLandmarks(0.5 + 0.12 * Math.sin(u * 8), 0.5, 0.22) : null,
      });
      continue;
    }

    if (sloppy) {
      // Sloppy single tiny drift — should fail every active gesture verifier!
      frames.push({ tsMs, landmarks: buildHandLandmarks(0.5 + 0.04 * u, 0.5, 0.20 + 0.01 * u) });
      continue;
    }

    let x = 0.5;
    let y = 0.48;
    let s = 0.20;
    let z = 0;

    if (target === 'wave') {
      x = 0.5 + 0.16 * Math.sin(2 * Math.PI * 2.2 * u);
      s = 0.20;
    } else if (target === 'push') {
      s = 0.14 + 0.14 * u;
      z = -0.12 * u;
    } else if (target === 'pull') {
      s = 0.28 - 0.14 * u;
      z = 0.12 * u;
    } else if (target === 'hold') {
      x = 0.5 + 0.008 * Math.sin(u * 6);
      y = 0.48 + 0.006 * Math.cos(u * 5);
      s = 0.21;
    } else if (target === 'double_tap') {
      const g1 = Math.exp(-Math.pow((u - 0.34) / 0.068, 2));
      const g2 = Math.exp(-Math.pow((u - 0.62) / 0.068, 2));
      s = 0.16 + 0.11 * Math.max(g1, g2);
      z = -0.1 * Math.max(g1, g2);
    } else if (target === 'orbit') {
      const ang = 2 * Math.PI * 1.15 * u;
      x = 0.5 + 0.15 * Math.cos(ang);
      y = 0.48 + 0.15 * Math.sin(ang);
      s = 0.20;
    } else if (target === 'swipe') {
      x = 0.24 + 0.52 * u;
      s = 0.20;
    }

    frames.push({ tsMs, landmarks: buildHandLandmarks(x, y, s, z) });
  }
  return frames;
}
