import type { PingTelemetry, StageVisualState } from '../types/telemetry';

export interface StudioGradient {
  top: string;
  mid: string;
  bottom: string;
}

export type ThemeId =
  | 'auto'
  | 'studio'
  | 'royal'
  | 'teal'
  | 'emerald'
  | 'purple'
  | 'magenta'
  | 'coral'
  | 'cobalt'
  | 'sky'
  | 'warm_sand'
  | 'espresso'
  | 'charcoal';

export interface SwatchOption {
  id: Exclude<ThemeId, 'auto'>;
  label: string;
  gradient: StudioGradient;
  isLight: boolean;
}

/**
 * Auto state-reactive Apple Memoji studio gradients chosen so warm golden-yellow
 * Animated Fluent Emojis (#FFD23F) pop with crisp contrast and color harmony.
 */
export const STATE_GRADIENTS: Record<StageVisualState, StudioGradient> = {
  idle: { top: '#A6B0B9', mid: '#7A8590', bottom: '#59636D' }, // Apple Studio Slate
  absent: { top: '#4C515E', mid: '#323640', bottom: '#1E2027' }, // Apple Night Charcoal
  wave: { top: '#5CB2F8', mid: '#2F86E0', bottom: '#185BB5' }, // Apple Royal Blue
  push: { top: '#FA7E5E', mid: '#E25034', bottom: '#B92D1A' }, // Apple Coral Red
  pull: { top: '#6BC97A', mid: '#3E9E52', bottom: '#227335' }, // Apple Emerald Green
  hold: { top: '#B684EB', mid: '#8554C4', bottom: '#573094' }, // Apple Rich Purple
  double_tap: { top: '#6780ED', mid: '#4056C6', bottom: '#25348E' }, // Apple Deep Cobalt
  orbit: { top: '#E676C6', mid: '#C24A9E', bottom: '#8E2971' }, // Apple Magenta Rose
  swipe: { top: '#63C4B8', mid: '#35968E', bottom: '#1D6B67' }, // Apple Crisp Teal
  calibrating: { top: '#A47F57', mid: '#775432', bottom: '#4D331B' }, // Apple Warm Espresso
};

/** 4×3 grid of manual Apple Memoji background colour swatches. */
export const MANUAL_SWATCHES: readonly SwatchOption[] = [
  { id: 'studio', label: 'Studio', gradient: STATE_GRADIENTS.idle, isLight: false },
  { id: 'royal', label: 'Royal', gradient: STATE_GRADIENTS.wave, isLight: false },
  { id: 'teal', label: 'Teal', gradient: STATE_GRADIENTS.swipe, isLight: false },
  { id: 'emerald', label: 'Emerald', gradient: STATE_GRADIENTS.pull, isLight: false },
  { id: 'purple', label: 'Purple', gradient: STATE_GRADIENTS.hold, isLight: false },
  { id: 'magenta', label: 'Magenta', gradient: STATE_GRADIENTS.orbit, isLight: false },
  { id: 'coral', label: 'Coral', gradient: STATE_GRADIENTS.push, isLight: false },
  { id: 'cobalt', label: 'Cobalt', gradient: STATE_GRADIENTS.double_tap, isLight: false },
  {
    id: 'sky',
    label: 'Sky',
    gradient: { top: '#DCECF9', mid: '#B0D2EE', bottom: '#86B4DD' },
    isLight: true,
  },
  {
    id: 'warm_sand',
    label: 'Warm Sand',
    gradient: { top: '#F2E7D8', mid: '#DFCBB2', bottom: '#C8B093' },
    isLight: true,
  },
  { id: 'espresso', label: 'Espresso', gradient: STATE_GRADIENTS.calibrating, isLight: false },
  { id: 'charcoal', label: 'Charcoal', gradient: STATE_GRADIENTS.absent, isLight: false },
] as const;

export const THEME_CYCLE_ORDER: readonly ThemeId[] = [
  'auto',
  ...MANUAL_SWATCHES.map((s) => s.id),
] as const;

export interface ThemeTokens {
  isLight: boolean;
  ink: string;
  inkMuted: string;
  inkSubtle: string;
  hairline: string;
  hoverBg: string;
  activeBg: string;
  popoverBg: string;
  popoverBorder: string;
  drawerBg: string;
  ringTrack: string;
  ringStroke: string;
  statusSim: string;
  statusLive: string;
  statusCalibrating: string;
}

export const ON_RICH_TOKENS: ThemeTokens = {
  isLight: false,
  ink: '#FFFFFF',
  inkMuted: 'rgba(255, 255, 255, 0.84)',
  inkSubtle: 'rgba(255, 255, 255, 0.66)',
  hairline: 'rgba(255, 255, 255, 0.18)',
  hoverBg: 'rgba(255, 255, 255, 0.12)',
  activeBg: 'rgba(255, 255, 255, 0.22)',
  popoverBg: 'rgba(28, 30, 36, 0.76)',
  popoverBorder: 'rgba(255, 255, 255, 0.18)',
  drawerBg: '#181A20',
  ringTrack: 'rgba(255, 255, 255, 0.24)',
  ringStroke: 'rgba(255, 255, 255, 0.94)',
  statusSim: 'rgba(255, 255, 255, 0.62)',
  statusLive: '#34D399',
  statusCalibrating: '#FBBF24',
};

export const ON_LIGHT_TOKENS: ThemeTokens = {
  isLight: true,
  ink: '#1D1D1F',
  inkMuted: '#3E3E44',
  inkSubtle: '#55555C',
  hairline: 'rgba(29, 29, 31, 0.15)',
  hoverBg: 'rgba(29, 29, 31, 0.08)',
  activeBg: 'rgba(29, 29, 31, 0.14)',
  popoverBg: 'rgba(250, 248, 245, 0.86)',
  popoverBorder: 'rgba(29, 29, 31, 0.12)',
  drawerBg: '#F8F7F4',
  ringTrack: 'rgba(29, 29, 31, 0.18)',
  ringStroke: 'rgba(29, 29, 31, 0.88)',
  statusSim: 'rgba(29, 29, 31, 0.45)',
  statusLive: '#15803D',
  statusCalibrating: '#B45309',
};

export function formatStudioGradient(g: StudioGradient): string {
  return `radial-gradient(circle at 50% 34%, ${g.top} 0%, ${g.mid} 54%, ${g.bottom} 100%)`;
}

export function resolveVisualState(
  telemetry: Pick<PingTelemetry, 'calibrating' | 'presenceState' | 'gesture'>,
): StageVisualState {
  if (telemetry.calibrating) return 'calibrating';
  if (telemetry.presenceState === 'absent' || telemetry.presenceState === 'leaving') {
    return 'absent';
  }
  return telemetry.gesture;
}

export function resolveStageGradient(
  themeId: ThemeId,
  telemetry: Pick<PingTelemetry, 'calibrating' | 'presenceState' | 'gesture'>,
): StudioGradient {
  if (themeId !== 'auto') {
    const swatch = MANUAL_SWATCHES.find((s) => s.id === themeId);
    if (swatch) return swatch.gradient;
  }
  return STATE_GRADIENTS[resolveVisualState(telemetry)];
}

export function isLightTheme(themeId: ThemeId): boolean {
  if (themeId === 'auto') return false;
  return MANUAL_SWATCHES.find((s) => s.id === themeId)?.isLight ?? false;
}

export function getThemeTokens(themeId: ThemeId): ThemeTokens {
  return isLightTheme(themeId) ? ON_LIGHT_TOKENS : ON_RICH_TOKENS;
}

export function nextThemeId(current: ThemeId): ThemeId {
  const idx = THEME_CYCLE_ORDER.indexOf(current);
  return THEME_CYCLE_ORDER[(idx + 1) % THEME_CYCLE_ORDER.length] ?? 'auto';
}

export function getThemeLabel(themeId: ThemeId): string {
  if (themeId === 'auto') return 'Auto';
  return MANUAL_SWATCHES.find((s) => s.id === themeId)?.label ?? 'Auto';
}

export function getThemeSwatchPreview(
  themeId: ThemeId,
  telemetry: Pick<PingTelemetry, 'calibrating' | 'presenceState' | 'gesture'>,
): string {
  return formatStudioGradient(resolveStageGradient(themeId, telemetry));
}

export interface RGB {
  r: number;
  g: number;
  b: number;
}

export function hexToRgb(hex: string): RGB {
  const cleaned = hex.replace('#', '').trim();
  const num = Number.parseInt(cleaned, 16);
  if (!Number.isFinite(num)) return { r: 122, g: 133, b: 144 };
  return {
    r: (num >> 16) & 0xff,
    g: (num >> 8) & 0xff,
    b: num & 0xff,
  };
}

function srgbToLinear(channel: number): number {
  const c = Math.max(0, Math.min(1, channel / 255));
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function getRelativeLuminance(hex: string): number {
  const { r, g, b } = hexToRgb(hex);
  return 0.2126 * srgbToLinear(r) + 0.7152 * srgbToLinear(g) + 0.0722 * srgbToLinear(b);
}

export function getContrastRatio(hexA: string, hexB: string): number {
  const a = getRelativeLuminance(hexA);
  const b = getRelativeLuminance(hexB);
  const lighter = Math.max(a, b);
  const darker = Math.min(a, b);
  return (lighter + 0.05) / (darker + 0.05);
}
