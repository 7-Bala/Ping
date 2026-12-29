import { describe, expect, it } from 'vitest';
import {
  MANUAL_SWATCHES,
  ON_LIGHT_TOKENS,
  ON_RICH_TOKENS,
  STATE_GRADIENTS,
  THEME_CYCLE_ORDER,
  formatStudioGradient,
  getContrastRatio,
  getThemeTokens,
  nextThemeId,
  resolveStageGradient,
} from './palettes';

describe('Apple Memoji studio gradients & contrast', () => {
  it('defines exact three-stop radial studio gradients for every Auto state', () => {
    expect(STATE_GRADIENTS.idle).toEqual({ top: '#A6B0B9', mid: '#7A8590', bottom: '#59636D' });
    expect(STATE_GRADIENTS.absent).toEqual({ top: '#4C515E', mid: '#323640', bottom: '#1E2027' });
    expect(STATE_GRADIENTS.wave).toEqual({ top: '#5CB2F8', mid: '#2F86E0', bottom: '#185BB5' });
    expect(STATE_GRADIENTS.push).toEqual({ top: '#FA7E5E', mid: '#E25034', bottom: '#B92D1A' });
    expect(STATE_GRADIENTS.pull).toEqual({ top: '#6BC97A', mid: '#3E9E52', bottom: '#227335' });
    expect(STATE_GRADIENTS.hold).toEqual({ top: '#B684EB', mid: '#8554C4', bottom: '#573094' });
    expect(STATE_GRADIENTS.double_tap).toEqual({ top: '#6780ED', mid: '#4056C6', bottom: '#25348E' });
    expect(STATE_GRADIENTS.orbit).toEqual({ top: '#E676C6', mid: '#C24A9E', bottom: '#8E2971' });
    expect(STATE_GRADIENTS.swipe).toEqual({ top: '#63C4B8', mid: '#35968E', bottom: '#1D6B67' });
    expect(STATE_GRADIENTS.calibrating).toEqual({ top: '#A47F57', mid: '#775432', bottom: '#4D331B' });
  });

  it('formats radial-gradient centered at 50% 34%', () => {
    const css = formatStudioGradient(STATE_GRADIENTS.wave);
    expect(css).toBe(
      'radial-gradient(circle at 50% 34%, #5CB2F8 0%, #2F86E0 54%, #185BB5 100%)',
    );
  });

  it('provides 12 manual swatches for the 4x3 picker and cycles back to auto', () => {
    expect(MANUAL_SWATCHES.length).toBe(12);
    let cur = THEME_CYCLE_ORDER[0]!;
    const visited = [cur];
    for (let i = 0; i < THEME_CYCLE_ORDER.length; i++) {
      cur = nextThemeId(cur);
      visited.push(cur);
    }
    expect(visited.at(-1)).toBe('auto');
    expect(new Set(visited).size).toBe(13);
  });

  it('prioritizes calibrating and absent in auto mode and honors locked swatches', () => {
    expect(
      resolveStageGradient('auto', { calibrating: true, presenceState: 'seated', gesture: 'wave' }),
    ).toEqual(STATE_GRADIENTS.calibrating);
    expect(
      resolveStageGradient('auto', { calibrating: false, presenceState: 'absent', gesture: 'wave' }),
    ).toEqual(STATE_GRADIENTS.absent);
    expect(
      resolveStageGradient('auto', { calibrating: false, presenceState: 'seated', gesture: 'wave' }),
    ).toEqual(STATE_GRADIENTS.wave);
    expect(
      resolveStageGradient('emerald', { calibrating: false, presenceState: 'seated', gesture: 'push' }),
    ).toEqual(STATE_GRADIENTS.pull);
  });

  it('maintains WCAG AA+ contrast for primary ink on every gradient bottom stop and light swatch', () => {
    // Rich Auto gradients use white ink on outer/bottom corners (all >= 4.5:1)
    for (const [state, grad] of Object.entries(STATE_GRADIENTS)) {
      const ratio = getContrastRatio(ON_RICH_TOKENS.ink, grad.bottom);
      expect(ratio, `state=${state} bottom=${grad.bottom}`).toBeGreaterThanOrEqual(4.5);
    }

    for (const swatch of MANUAL_SWATCHES) {
      const tokens = getThemeTokens(swatch.id);
      if (swatch.isLight) {
        expect(getContrastRatio(ON_LIGHT_TOKENS.ink, swatch.gradient.top)).toBeGreaterThanOrEqual(7);
        expect(getContrastRatio(ON_LIGHT_TOKENS.ink, swatch.gradient.mid)).toBeGreaterThanOrEqual(7);
        expect(getContrastRatio(ON_LIGHT_TOKENS.inkMuted, swatch.gradient.mid)).toBeGreaterThanOrEqual(4.5);
      } else {
        expect(getContrastRatio(tokens.ink, swatch.gradient.bottom)).toBeGreaterThanOrEqual(4.5);
      }
    }
  });
});
