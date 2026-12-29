export const MAX_DT = 0.05;
export const TWO_PI = Math.PI * 2;

export interface SpringState {
  value: number;
  velocity: number;
}

export interface SpringConfig {
  /** Angular frequency in rad/s (higher = snappier). Typical 6..28. */
  omega: number;
  /** Damping ratio: 1 = critically damped, <1 subtle overshoot, >1 overdamped. */
  zeta: number;
}

export const SPRING_PRESETS = {
  bg: { omega: 9.8, zeta: 1.0 } satisfies SpringConfig, // ~450 ms critically damped
  head: { omega: 8.5, zeta: 0.78 } satisfies SpringConfig,
  headSnappy: { omega: 13.5, zeta: 0.72 } satisfies SpringConfig,
  torso: { omega: 6.2, zeta: 0.88 } satisfies SpringConfig,
  arm: { omega: 10.5, zeta: 0.72 } satisfies SpringConfig,
  wrist: { omega: 14.0, zeta: 0.62 } satisfies SpringConfig,
  finger: { omega: 15.0, zeta: 0.78 } satisfies SpringConfig,
  gaze: { omega: 20.0, zeta: 0.86 } satisfies SpringConfig,
  eyelidClose: { omega: 42.0, zeta: 0.92 } satisfies SpringConfig,
  eyelidOpen: { omega: 22.0, zeta: 0.85 } satisfies SpringConfig,
  face: { omega: 12.0, zeta: 0.82 } satisfies SpringConfig,
  darkMix: { omega: 10.0, zeta: 1.0 } satisfies SpringConfig,
} as const;

export function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

export function clampDt(dt: number): number {
  if (!Number.isFinite(dt) || dt <= 0) return 0;
  return dt > MAX_DT ? MAX_DT : dt;
}

export function createSpring(initialValue = 0): SpringState {
  const safe = Number.isFinite(initialValue) ? initialValue : 0;
  return { value: safe, velocity: 0 };
}

export function snapSpring(state: SpringState, value: number): number {
  const safe = Number.isFinite(value) ? value : 0;
  state.value = safe;
  state.velocity = 0;
  return safe;
}

/**
 * Explicit second-order damped spring solver with clamped `dt <= 0.05` and
 * stability sub-stepping for stiff springs (e.g. fast eyelid closes).
 */
export function stepSpring(
  state: SpringState,
  target: number,
  rawDt: number,
  config: SpringConfig,
): number {
  const dt = clampDt(rawDt);
  const safeTarget = Number.isFinite(target) ? target : 0;
  if (!Number.isFinite(state.value) || !Number.isFinite(state.velocity)) {
    state.value = safeTarget;
    state.velocity = 0;
    return state.value;
  }
  if (dt === 0) return state.value;

  const omega = Math.max(0.1, Number.isFinite(config.omega) ? config.omega : 10);
  const zeta = Math.max(0.05, Number.isFinite(config.zeta) ? config.zeta : 1);

  // Sub-step so omega * h remains safely in the stability region for symplectic Euler
  const maxStep = 0.25 / omega;
  const substeps = Math.max(1, Math.min(16, Math.ceil(dt / maxStep)));
  const h = dt / substeps;

  let x = state.value;
  let v = state.velocity;

  for (let i = 0; i < substeps; i++) {
    const accel = omega * omega * (safeTarget - x) - 2 * zeta * omega * v;
    v += accel * h;
    x += v * h;
  }

  if (!Number.isFinite(x) || !Number.isFinite(v)) {
    x = safeTarget;
    v = 0;
  }

  state.value = x;
  state.velocity = v;
  return x;
}

export interface SpringRGB {
  r: SpringState;
  g: SpringState;
  b: SpringState;
}

export function createSpringRGB(r: number, g: number, b: number): SpringRGB {
  return {
    r: createSpring(r),
    g: createSpring(g),
    b: createSpring(b),
  };
}

export function stepSpringRGB(
  state: SpringRGB,
  targetR: number,
  targetG: number,
  targetB: number,
  dt: number,
  config: SpringConfig = SPRING_PRESETS.bg,
): { r: number; g: number; b: number } {
  const r = clamp(stepSpring(state.r, targetR, dt, config), 0, 255);
  const g = clamp(stepSpring(state.g, targetG, dt, config), 0, 255);
  const b = clamp(stepSpring(state.b, targetB, dt, config), 0, 255);
  return { r, g, b };
}

/**
 * Continuous breathing phase accumulator so BPM changes never introduce jumps.
 */
export function advanceBreathingPhase(phase: number, bpm: number, rawDt: number): number {
  const dt = clampDt(rawDt);
  const safePhase = Number.isFinite(phase) ? phase : 0;
  const safeBpm = clamp(bpm, 4, 40);
  const next = (safePhase + (safeBpm / 60) * TWO_PI * dt) % TWO_PI;
  return next < 0 ? next + TWO_PI : next;
}

/**
 * Randomized natural blink scheduler:
 * - Interval: 2.8..5.5 s
 * - Close: ~75 ms
 * - Hold: ~25 ms
 * - Soft open: ~130 ms
 * - Occasional double-blink (~18%)
 */
export interface BlinkController {
  cooldown: number;
  timer: number;
  blinking: boolean;
  doublePending: boolean;
}

export function createBlinkController(rng: () => number = Math.random): BlinkController {
  return {
    cooldown: 2.8 + rng() * 2.7,
    timer: 0,
    blinking: false,
    doublePending: false,
  };
}

export function stepBlinkController(
  ctrl: BlinkController,
  rawDt: number,
  enabled: boolean,
  rng: () => number = Math.random,
): number {
  const dt = clampDt(rawDt);
  if (!enabled) {
    ctrl.blinking = false;
    ctrl.doublePending = false;
    ctrl.timer = 0;
    return 1;
  }

  const CLOSE_S = 0.075;
  const HOLD_S = 0.025;
  const OPEN_S = 0.13;
  const TOTAL_S = CLOSE_S + HOLD_S + OPEN_S;

  if (!ctrl.blinking) {
    ctrl.cooldown -= dt;
    if (ctrl.cooldown <= 0) {
      ctrl.blinking = true;
      ctrl.timer = 0;
      if (!ctrl.doublePending && rng() < 0.18) {
        ctrl.doublePending = true;
      }
    }
    return 1;
  }

  ctrl.timer += dt;
  const t = ctrl.timer;

  if (t >= TOTAL_S) {
    ctrl.blinking = false;
    ctrl.timer = 0;
    if (ctrl.doublePending) {
      ctrl.doublePending = false;
      ctrl.cooldown = 0.095;
    } else {
      ctrl.cooldown = 2.8 + rng() * 2.7;
    }
    return 1;
  }

  if (t < CLOSE_S) {
    const p = t / CLOSE_S;
    return 1 - p * p; // crisp accelerating close
  }
  if (t < CLOSE_S + HOLD_S) {
    return 0;
  }
  const p = (t - CLOSE_S - HOLD_S) / OPEN_S;
  // softer decelerating open
  return 1 - (1 - p) * (1 - p);
}

/**
 * Multi-frequency organic micro-sway so seated idle never feels like a sine loop.
 */
export function organicSway(elapsed: number, seed = 0): { x: number; y: number; roll: number } {
  const t = elapsed;
  const x =
    Math.sin(t * 0.43 + seed) * 0.55 +
    Math.sin(t * 0.91 + 1.3 + seed) * 0.3 +
    Math.sin(t * 1.67 + 2.7 + seed) * 0.15;
  const y =
    Math.sin(t * 0.37 + 0.8 + seed) * 0.5 +
    Math.sin(t * 0.79 + 2.1 + seed) * 0.35 +
    Math.cos(t * 1.41 + 0.4 + seed) * 0.15;
  const roll =
    Math.sin(t * 0.31 + 1.9 + seed) * 0.6 +
    Math.sin(t * 0.73 + 0.5 + seed) * 0.4;
  return { x, y, roll };
}
