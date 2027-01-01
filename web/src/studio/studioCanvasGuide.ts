/**
 * Pure Canvas 2D overlay renderer for the Phase 7.6 Training Studio.
 * Renders the dynamic sweet-spot box, animated ghost gesture guide,
 * severity-colored 21-point hand skeleton + trail, live HUD strip,
 * checklist pills, progress bar, and instant saved/flagged/noise flash badge.
 */

import {
  getGestureGuideSpec,
  type ChecklistState,
  type FlagSeverity,
  type GuideArchetype,
  type HandLandmark,
  type LiveProgress,
  type StudioTargetKey,
} from './gestureCoach';

export type StudioPhase = 'idle' | 'ready' | 'capture' | 'saved' | 'rejected' | 'waiting';

export interface StudioFlash {
  kind: 'saved' | 'flagged' | 'noise';
  text: string;
  sub: string;
  startedAtMs: number;
  durationMs: number;
}

export interface StudioCanvasOverlayState {
  nowMs: number;
  phase: StudioPhase;
  target: StudioTargetKey;
  targetLabel: string;
  repIndex: number;
  repsTotal: number;
  landmarks: HandLandmark[] | null;
  trail: { x: number; y: number }[];
  live: LiveProgress;
  flash: StudioFlash | null;
  shadowMode?: boolean;
  shadowActive?: boolean;
}

const HAND_CONNECTIONS: readonly [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function severityStroke(sev: FlagSeverity, alpha = 0.9): string {
  if (sev === 'ok') return `rgba(74, 222, 128, ${alpha})`;
  if (sev === 'warn') return `rgba(251, 191, 36, ${alpha})`;
  if (sev === 'fail') return `rgba(248, 113, 113, ${alpha})`;
  return `rgba(96, 165, 250, ${alpha})`;
}

function roundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  angle: number,
  size: number,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-size, -size * 0.56);
  ctx.moveTo(0, 0);
  ctx.lineTo(-size, size * 0.56);
  ctx.stroke();
  ctx.restore();
}

function drawGhostGuide(
  ctx: CanvasRenderingContext2D,
  archetype: GuideArchetype,
  w: number,
  h: number,
  nowMs: number,
  alpha: number,
  progress: number,
): void {
  const cx = w * 0.5;
  const cy = h * 0.47;
  const t = (nowMs % 2000) / 2000;

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = '#ffffff';
  ctx.fillStyle = '#ffffff';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (archetype === 'wave') {
    const ampX = w * 0.14;
    const baseY = cy;
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(cx - ampX, baseY + 12);
    ctx.quadraticCurveTo(cx, baseY - 26, cx + ampX, baseY + 12);
    ctx.stroke();
    ctx.setLineDash([]);
    drawArrowHead(ctx, cx + ampX, baseY + 12, 0.45, 11);
    drawArrowHead(ctx, cx - ampX, baseY + 12, Math.PI - 0.45, 11);

    const s = Math.sin(t * Math.PI * 2);
    const dx = cx + s * ampX;
    const dy = baseY + 12 - (1 - s * s) * 19;
    ctx.beginPath();
    ctx.arc(dx, dy, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#60a5fa';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  } else if (archetype === 'push') {
    for (let i = 0; i < 3; i++) {
      const p = (t + i / 3) % 1;
      const r = 22 + p * 68;
      ctx.globalAlpha = alpha * (1 - p) * 0.9;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 3;
    // Forward chevrons upward toward camera
    for (let i = 0; i < 2; i++) {
      const oy = 18 - ((t * 34 + i * 16) % 34);
      ctx.beginPath();
      ctx.moveTo(cx - 14, cy + oy + 8);
      ctx.lineTo(cx, cy + oy - 4);
      ctx.lineTo(cx + 14, cy + oy + 8);
      ctx.stroke();
    }
  } else if (archetype === 'pull') {
    for (let i = 0; i < 3; i++) {
      const p = (t + i / 3) % 1;
      const r = 90 - p * 66;
      ctx.globalAlpha = alpha * (1 - Math.abs(p - 0.5) * 1.4);
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 3;
    for (let i = 0; i < 2; i++) {
      const oy = -18 + ((t * 34 + i * 16) % 34);
      ctx.beginPath();
      ctx.moveTo(cx - 14, cy + oy - 6);
      ctx.lineTo(cx, cy + oy + 6);
      ctx.lineTo(cx + 14, cy + oy - 6);
      ctx.stroke();
    }
  } else if (archetype === 'hold') {
    const pulse = 1 + 0.06 * Math.sin(t * Math.PI * 2);
    const r = 52 * pulse;
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    // Radial hold progress arc
    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.max(0.06, progress));
    ctx.stroke();

    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('HOLD', cx, cy);
  } else if (archetype === 'double_tap') {
    const p1 = Math.max(0, 1 - Math.abs(t - 0.25) / 0.18);
    const p2 = Math.max(0, 1 - Math.abs(t - 0.72) / 0.18);
    const pairs = [
      { x: cx - 50, pulse: p1, label: '1' },
      { x: cx + 50, pulse: p2, label: '2' },
    ];
    for (const pair of pairs) {
      const r = 24 + pair.pulse * 22;
      ctx.globalAlpha = alpha * (0.45 + 0.55 * pair.pulse);
      ctx.lineWidth = 2.5 + pair.pulse * 1.5;
      ctx.strokeStyle = pair.pulse > 0.2 ? '#4ade80' : '#ffffff';
      ctx.beginPath();
      ctx.arc(pair.x, cy, r, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.font = '700 16px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(pair.label, pair.x, cy);
    }
  } else if (archetype === 'orbit') {
    const r = 58;
    ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    const ang = t * Math.PI * 2 - Math.PI / 2;
    const dx = cx + Math.cos(ang) * r;
    const dy = cy + Math.sin(ang) * r;
    drawArrowHead(ctx, dx, dy, ang + Math.PI / 2, 11);
    ctx.beginPath();
    ctx.arc(dx, dy, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#60a5fa';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  } else if (archetype === 'swipe') {
    const x0 = cx - w * 0.16;
    const x1 = cx + w * 0.16;
    ctx.lineWidth = 3;
    ctx.setLineDash([7, 6]);
    ctx.beginPath();
    ctx.moveTo(x0, cy);
    ctx.lineTo(x1, cy);
    ctx.stroke();
    ctx.setLineDash([]);
    drawArrowHead(ctx, x1, cy, 0, 13);

    const dx = x0 + (x1 - x0) * t;
    ctx.beginPath();
    ctx.arc(dx, cy, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#60a5fa';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  } else {
    // clear_frame
    const pulse = 0.4 + 0.35 * Math.sin(t * Math.PI * 2);
    ctx.globalAlpha = alpha * pulse;
    ctx.strokeStyle = 'rgba(255,255,255,0.75)';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 8]);
    roundedRect(ctx, cx - 86, cy - 30, 172, 60, 14);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(255,255,255,0.92)';
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('KEEP FRAME CLEAR', cx, cy);
  }

  ctx.restore();
}

function drawChecklistPill(
  ctx: CanvasRenderingContext2D,
  label: string,
  state: ChecklistState,
  x: number,
  y: number,
): number {
  const icon = state === 'ok' ? '✓' : state === 'fail' ? '✕' : state === 'warn' ? '!' : '○';
  const text = `${label} ${icon}`;
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
  const tw = ctx.measureText(text).width;
  const pw = tw + 16;
  const ph = 22;

  let bg = 'rgba(255,255,255,0.14)';
  let fg = '#e5e7eb';
  if (state === 'ok') {
    bg = 'rgba(22, 101, 52, 0.85)';
    fg = '#bbf7d0';
  } else if (state === 'warn') {
    bg = 'rgba(146, 64, 14, 0.88)';
    fg = '#fde68a';
  } else if (state === 'fail') {
    bg = 'rgba(153, 27, 27, 0.88)';
    fg = '#fecaca';
  }

  ctx.fillStyle = bg;
  roundedRect(ctx, x, y, pw, ph, 999);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + pw / 2, y + ph / 2 + 0.5);
  return pw;
}

export function drawStudioCanvasOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  state: StudioCanvasOverlayState,
): void {
  ctx.clearRect(0, 0, w, h);

  const spec = getGestureGuideSpec(state.target);
  const flashActive =
    state.flash !== null && state.nowMs - state.flash.startedAtMs < state.flash.durationMs;
  const flashAge = flashActive && state.flash
    ? (state.nowMs - state.flash.startedAtMs) / state.flash.durationMs
    : 1;

  // 1. Dynamic sweet-spot guide box (20–40 cm)
  const bx = w * 0.26;
  const by = h * 0.14;
  const bw = w * 0.48;
  const bh = h * 0.64;

  let boxStroke = 'rgba(255, 255, 255, 0.34)';
  let boxLineW = 1.75;
  if (flashActive && state.flash) {
    const glowAlpha = Math.max(0.25, 1 - flashAge * 0.65);
    if (state.flash.kind === 'saved') {
      boxStroke = `rgba(74, 222, 128, ${glowAlpha})`;
      boxLineW = 3.5;
    } else if (state.flash.kind === 'noise') {
      boxStroke = `rgba(251, 191, 36, ${glowAlpha})`;
      boxLineW = 3.5;
    } else {
      boxStroke = `rgba(248, 113, 113, ${glowAlpha})`;
      boxLineW = 3.5;
    }
  } else if (state.live.zone === 'sweet_spot') {
    boxStroke = 'rgba(74, 222, 128, 0.85)';
    boxLineW = 2.5;
  } else if (state.live.zone === 'too_close' || state.live.zone === 'too_far') {
    boxStroke = 'rgba(251, 191, 36, 0.88)';
    boxLineW = 2.5;
  } else if (state.live.flagSeverity === 'fail') {
    boxStroke = 'rgba(248, 113, 113, 0.9)';
    boxLineW = 2.5;
  }

  ctx.save();
  ctx.strokeStyle = boxStroke;
  ctx.lineWidth = boxLineW;
  ctx.setLineDash([7, 7]);
  roundedRect(ctx, bx, by, bw, bh, 12);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  // 2. Animated Ghost Gesture Guide (hidden cleanly in Shadow Live Practice!)
  if (!state.shadowMode) {
    const guideAlpha = state.phase === 'capture' ? 0.30 : state.phase === 'ready' ? 0.90 : 0.62;
    drawGhostGuide(ctx, spec.guideArchetype, w, h, state.nowMs, guideAlpha, state.live.progress);
  }

  // 3. Fading palm motion trail colored by severity
  if (state.trail.length > 1) {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let i = 1; i < state.trail.length; i++) {
      const a = state.trail[i - 1]!;
      const b = state.trail[i]!;
      const frac = i / state.trail.length;
      ctx.strokeStyle = severityStroke(state.live.flagSeverity, frac * 0.9);
      ctx.lineWidth = 1.5 + frac * 3.0;
      ctx.beginPath();
      ctx.moveTo(a.x * w, a.y * h);
      ctx.lineTo(b.x * w, b.y * h);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 4. 21-point hand skeleton (mirrored to match webcam preview)
  if (state.landmarks && state.landmarks.length >= 21) {
    ctx.save();
    ctx.strokeStyle =
      state.live.flagSeverity === 'fail'
        ? '#fca5a5'
        : state.live.flagSeverity === 'warn'
          ? '#fde68a'
          : state.live.flagSeverity === 'ok'
            ? '#bbf7d0'
            : 'rgba(255, 255, 255, 0.92)';
    ctx.lineWidth = 2.2;
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = state.landmarks[a];
      const pb = state.landmarks[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo((1 - pa.x) * w, pa.y * h);
      ctx.lineTo((1 - pb.x) * w, pb.y * h);
      ctx.stroke();
    }
    ctx.fillStyle =
      state.live.flagSeverity === 'fail'
        ? '#ef4444'
        : state.live.flagSeverity === 'ok'
          ? '#4ade80'
          : '#FFD23F';
    for (const pt of state.landmarks) {
      ctx.beginPath();
      ctx.arc((1 - pt.x) * w, pt.y * h, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Directed practice already shows status and rep count outside the canvas.
  if (!state.shadowMode) {
    // 5. Top-left phase/target chip (sits cleanly beneath top pill bar)
    const phaseLabel =
      state.phase === 'capture'
        ? 'Perform now'
        : state.phase === 'ready'
          ? 'Get ready'
          : state.phase === 'waiting'
            ? 'Noise paused'
            : state.phase === 'saved'
              ? 'Saved'
              : state.phase === 'rejected'
                ? 'Flagged'
                : 'Guide';
    const hudText = state.shadowMode
      ? `SHADOW PRACTICE · ${state.shadowActive ? 'Active' : 'Paused'}`
      : `${state.targetLabel.toUpperCase()} · Rep ${state.repIndex}/${state.repsTotal} · ${phaseLabel}`;
    ctx.save();
    ctx.font = '600 11.5px -apple-system, BlinkMacSystemFont, sans-serif';
    const hudW = ctx.measureText(hudText).width + 20;
    ctx.fillStyle = state.shadowMode && state.shadowActive
      ? 'rgba(22, 101, 52, 0.85)'
      : 'rgba(17, 19, 24, 0.78)';
    roundedRect(ctx, 12, 42, hudW, 24, 999);
    ctx.fill();
    ctx.fillStyle = '#f5f5f7';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(hudText, 22, 54.5);
    ctx.restore();

  }
  // 6. Full border glow + Instant Flag / Verified / Noise Flash Badge (~1.1 s)
  if (flashActive && state.flash) {
    const fade = Math.max(0.25, 1 - Math.max(0, flashAge - 0.55) / 0.45);
    ctx.save();
    ctx.globalAlpha = fade;
    const borderCol =
      state.flash.kind === 'saved'
        ? '#22c55e'
        : state.flash.kind === 'noise'
          ? '#f59e0b'
          : '#ef4444';
    const badgeBg =
      state.flash.kind === 'saved'
        ? 'rgba(20, 83, 45, 0.92)'
        : state.flash.kind === 'noise'
          ? 'rgba(120, 53, 15, 0.93)'
          : 'rgba(127, 29, 29, 0.93)';
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 5;
    ctx.strokeRect(2.5, 2.5, w - 5, h - 5);

    const badgeW = Math.min(w - 40, 390);
    const badgeH = 54;
    const bx2 = (w - badgeW) / 2;
    const by2 = h * 0.42 - badgeH / 2;
    ctx.fillStyle = badgeBg;
    roundedRect(ctx, bx2, by2, badgeW, badgeH, 12);
    ctx.fill();
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = '700 13.5px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(state.flash.text, w / 2, by2 + 20);
    ctx.fillStyle = 'rgba(255,255,255,0.88)';
    ctx.font = '500 11.5px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillText(state.flash.sub, w / 2, by2 + 39);
    ctx.restore();
  }

  // 7. Bottom-center compact coaching strip + live progress bar + checklist pills (Guided mode only!)
  if (state.shadowMode) {
    return;
  }
  const stripW = Math.min(w - 28, 470);
  const stripH = 66;
  const sx = (w - stripW) / 2;
  const sy = h - stripH - 12;
  ctx.save();
  ctx.fillStyle = 'rgba(17, 19, 24, 0.80)';
  roundedRect(ctx, sx, sy, stripW, stripH, 12);
  ctx.fill();

  ctx.fillStyle =
    state.live.flagSeverity === 'fail'
      ? '#fca5a5'
      : state.live.flagSeverity === 'warn'
        ? '#fde68a'
        : state.live.flagSeverity === 'ok'
          ? '#bbf7d0'
          : '#f5f5f7';
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(state.live.liveCue, w / 2, sy + 14);

  // Live progress bar (0..100%)
  const barW = stripW - 36;
  const barX = sx + 18;
  const barY = sy + 27;
  ctx.fillStyle = 'rgba(255,255,255,0.16)';
  roundedRect(ctx, barX, barY, barW, 5, 999);
  ctx.fill();
  const fillW = Math.max(0, Math.min(1, state.live.progress)) * barW;
  if (fillW > 1) {
    ctx.fillStyle =
      state.live.flagSeverity === 'fail'
        ? '#ef4444'
        : state.live.flagSeverity === 'warn'
          ? '#f59e0b'
          : '#4ade80';
    roundedRect(ctx, barX, barY, fillW, 5, 999);
    ctx.fill();
  }

  // Checklist pills centered along bottom row of strip
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
  const pillWidths = state.live.checklist.map((item) => {
    const icon = item.state === 'ok' ? '✓' : item.state === 'fail' ? '✕' : item.state === 'warn' ? '!' : '○';
    return ctx.measureText(`${item.label} ${icon}`).width + 16;
  });
  const totalPillsW = pillWidths.reduce((a, b) => a + b, 0) + Math.max(0, pillWidths.length - 1) * 6;
  let px = (w - totalPillsW) / 2;
  const py = sy + 38;
  state.live.checklist.forEach((item) => {
    px += drawChecklistPill(ctx, item.label, item.state, px, py) + 6;
  });
  ctx.restore();
}
