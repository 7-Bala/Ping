import { useCallback, useEffect, useRef, useState } from 'react';
import { ColourPickerPopover } from './components/ColourPickerPopover';
import { DevSimulatorBar } from './components/DevSimulatorBar';
import { EmojiStage } from './components/EmojiStage';
import { SonarProofDrawer } from './components/SonarProofDrawer';
import { usePingStream } from './hooks/usePingStream';
import {
  formatStudioGradient,
  getThemeLabel,
  getThemeTokens,
  nextThemeId,
  resolveStageGradient,
  resolveVisualState,
  type ThemeId,
} from './theme/palettes';
import type { PingGesture } from './types/telemetry';

const GESTURE_HOTKEYS: Record<string, PingGesture> = {
  '1': 'idle',
  '2': 'wave',
  '3': 'push',
  '4': 'pull',
  '5': 'hold',
  '6': 'double_tap',
  '7': 'orbit',
  '8': 'swipe',
};

const FULLSCREEN_IDLE_MS = 2000;

export function App() {
  const ping = usePingStream();
  const [themeId, setThemeId] = useState<ThemeId>('auto');
  const [pickerOpen, setPickerOpen] = useState(false);
  const [sonarOpen, setSonarOpen] = useState(false);
  const [devOpen, setDevOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [chromeIdleHidden, setChromeIdleHidden] = useState(false);
  const idleTimerRef = useRef<number | null>(null);
  const colourBtnRef = useRef<HTMLButtonElement>(null);

  const tokens = getThemeTokens(themeId);
  const { telemetry } = ping;
  const visualState = resolveVisualState(telemetry);
  const activeGradientCss = formatStudioGradient(resolveStageGradient(themeId, telemetry));

  // Dual stacked gradient layers for silky cross-fade without snapping
  const [bgLayers, setBgLayers] = useState<[string, string]>([
    activeGradientCss,
    activeGradientCss,
  ]);
  const [activeLayer, setActiveLayer] = useState<0 | 1>(0);
  const lastGradientRef = useRef<string>(activeGradientCss);

  useEffect(() => {
    if (activeGradientCss === lastGradientRef.current) return;
    lastGradientRef.current = activeGradientCss;
    setActiveLayer((prev) => {
      const next: 0 | 1 = prev === 0 ? 1 : 0;
      setBgLayers((curr) =>
        next === 0 ? [activeGradientCss, curr[1]] : [curr[0], activeGradientCss],
      );
      return next;
    });
  }, [activeGradientCss]);

  // Apply adaptive ink/contrast CSS tokens cleanly
  useEffect(() => {
    const root = document.documentElement;
    root.style.setProperty('--ink', tokens.ink);
    root.style.setProperty('--ink-muted', tokens.inkMuted);
    root.style.setProperty('--ink-subtle', tokens.inkSubtle);
    root.style.setProperty('--hairline', tokens.hairline);
    root.style.setProperty('--hover-bg', tokens.hoverBg);
    root.style.setProperty('--active-bg', tokens.activeBg);
    root.style.setProperty('--popover-bg', tokens.popoverBg);
    root.style.setProperty('--popover-border', tokens.popoverBorder);
    root.style.setProperty('--drawer-bg', tokens.drawerBg);
    root.style.setProperty('--ring-track', tokens.ringTrack);
    root.style.setProperty('--ring-stroke', tokens.ringStroke);
    root.style.setProperty('--stage-fallback', resolveStageGradient(themeId, telemetry).bottom);
  }, [telemetry, themeId, tokens]);

  const cycleTheme = useCallback(() => {
    setThemeId((prev) => nextThemeId(prev));
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }, []);

  // Track native Fullscreen state and fade ALL chrome after 2s idle
  useEffect(() => {
    const resetIdleTimer = () => {
      setChromeIdleHidden(false);
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
      if (document.fullscreenElement) {
        idleTimerRef.current = window.setTimeout(() => {
          setChromeIdleHidden(true);
        }, FULLSCREEN_IDLE_MS);
      }
    };

    const handleFullscreenChange = () => {
      const fs = Boolean(document.fullscreenElement);
      setIsFullscreen(fs);
      resetIdleTimer();
    };

    const handlePointerMove = () => {
      if (document.fullscreenElement) {
        resetIdleTimer();
      }
    };

    document.addEventListener('fullscreenchange', handleFullscreenChange);
    window.addEventListener('mousemove', handlePointerMove, { passive: true });
    window.addEventListener('mousedown', handlePointerMove, { passive: true });
    window.addEventListener('touchstart', handlePointerMove, { passive: true });

    return () => {
      document.removeEventListener('fullscreenchange', handleFullscreenChange);
      window.removeEventListener('mousemove', handlePointerMove);
      window.removeEventListener('mousedown', handlePointerMove);
      window.removeEventListener('touchstart', handlePointerMove);
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
      }
    };
  }, []);

  // Global keyboard shortcuts (disabled while typing inside form inputs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) {
        return;
      }

      const key = e.key;
      const mappedGesture = GESTURE_HOTKEYS[key];
      if (mappedGesture) {
        e.preventDefault();
        ping.setGesture(mappedGesture);
        return;
      }

      const lower = key.toLowerCase();
      if (key === '0') {
        e.preventDefault();
        ping.toggleAbsentSeated();
      } else if (lower === 'c') {
        e.preventDefault();
        ping.startCalibration();
      } else if (lower === 'd') {
        e.preventDefault();
        setSonarOpen((prev) => !prev);
      } else if (lower === 't') {
        e.preventDefault();
        cycleTheme();
      } else if (lower === 'f') {
        e.preventDefault();
        toggleFullscreen();
      } else if (lower === 'h') {
        e.preventDefault();
        setDevOpen((prev) => !prev);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cycleTheme, ping, toggleFullscreen]);

  const statusColor = telemetry.calibrating
    ? tokens.statusCalibrating
    : telemetry.connected
      ? tokens.statusLive
      : tokens.statusSim;
  const statusLabel = telemetry.calibrating
    ? 'Calibrating'
    : telemetry.connected
      ? 'Live WebSocket'
      : 'Simulator';

  const hudHidden = isFullscreen && chromeIdleHidden;

  return (
    <main
      className="ping-stage"
      data-theme={themeId}
      data-state={visualState}
      data-polarity={tokens.isLight ? 'light' : 'rich'}
    >
      {/* Dual stacked Apple Memoji radial-studio gradient cross-fade layers */}
      <div
        className={`stage-bg-layer ${activeLayer === 0 ? 'is-visible' : ''}`}
        style={{ backgroundImage: bgLayers[0] }}
        aria-hidden="true"
      />
      <div
        className={`stage-bg-layer ${activeLayer === 1 ? 'is-visible' : ''}`}
        style={{ backgroundImage: bgLayers[1] }}
        aria-hidden="true"
      />

      {/* Full-bleed hero Animated Fluent Emoji stage */}
      <EmojiStage
        visualState={visualState}
        calibrating={telemetry.calibrating}
        calibrationProgress={telemetry.calibrationProgress}
        telemetryRef={ping.telemetryRef}
        calibrationDonePulseRef={ping.calibrationDonePulseRef}
        hudHidden={hudHidden}
      />

      {/* Minimal Top-Left Wordmark + Live Status Dot */}
      <header className={`chrome-top-left ${hudHidden ? 'is-hidden' : ''}`}>
        <span className="wordmark">Ping</span>
        <span
          className="status-dot"
          style={{ backgroundColor: statusColor }}
          title={statusLabel}
          aria-label={statusLabel}
        />
      </header>

      {/* Minimal Top-Right Triggers (fade cleanly when Sonar drawer covers right edge) */}
      <nav
        className={`chrome-top-right ${hudHidden || sonarOpen ? 'is-hidden' : ''}`}
        aria-label="Stage controls"
      >
        <div className="colour-trigger-wrap">
          <button
            ref={colourBtnRef}
            type="button"
            className={`flat-text-trigger ${pickerOpen ? 'is-active' : ''}`}
            onClick={() => setPickerOpen((prev) => !prev)}
            title={`Colour: ${getThemeLabel(themeId)} (T cycles)`}
            aria-haspopup="dialog"
            aria-expanded={pickerOpen}
          >
            <span
              className="colour-swatch-dot"
              style={{ backgroundImage: activeGradientCss }}
              aria-hidden="true"
            />
            <span>Colour</span>
          </button>

          <ColourPickerPopover
            open={pickerOpen && !hudHidden}
            themeId={themeId}
            onSelectTheme={(id) => {
              setThemeId(id);
              setPickerOpen(false);
            }}
            onClose={() => setPickerOpen(false)}
            anchorRef={colourBtnRef}
          />
        </div>

        <button
          type="button"
          className={`flat-text-trigger ${telemetry.calibrating ? 'is-active' : ''}`}
          onClick={ping.startCalibration}
          title="Adapt Room 5s calibration (C)"
        >
          <span>Adapt Room</span>
        </button>

        <button
          type="button"
          className={`flat-icon-btn ${sonarOpen ? 'is-active' : ''}`}
          onClick={() => setSonarOpen((prev) => !prev)}
          title="Raw Sonar Proof Drawer (D)"
          aria-label="Toggle Raw Sonar Proof Drawer"
          aria-pressed={sonarOpen}
        >
          <svg width="15" height="15" viewBox="0 0 15 15" fill="none">
            <path
              d="M2 10.5c1.6-2 3.2-2 4.8 0s3.2 2 4.8 0M2 7c1.6-2 3.2-2 4.8 0s3.2 2 4.8 0M4.5 3.6h6"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </svg>
        </button>

        <button
          type="button"
          className="flat-icon-btn"
          onClick={toggleFullscreen}
          title={isFullscreen ? 'Exit Fullscreen (F / Esc)' : 'Fullscreen (F)'}
          aria-label={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
        >
          {isFullscreen ? (
            <svg width="15" height="15" viewBox="0 0 15 15" fill="none">
              <path
                d="M5.5 2.5v3h-3M9.5 2.5v3h3M5.5 12.5v-3h-3M9.5 12.5v-3h3"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          ) : (
            <svg width="15" height="15" viewBox="0 0 15 15" fill="none">
              <path
                d="M2.5 5.5v-3h3M12.5 5.5v-3h-3M2.5 9.5v3h3M12.5 9.5v3h-3"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          )}
        </button>
      </nav>

      {/* Bottom-Left Ultra-Quiet Tabular Readout */}
      <footer
        className={`chrome-bottom-left tabular-nums ${hudHidden ? 'is-hidden' : ''}`}
        aria-live="polite"
      >
        <span>{telemetry.handCm === null ? '— cm' : `${Math.round(telemetry.handCm)} cm`}</span>
        <span className="sep">·</span>
        <span>{telemetry.breathingBpm.toFixed(1)} BPM</span>
        <span className="sep">·</span>
        <span>{Math.round(telemetry.latencyMs)} ms</span>
        <span className="sep">·</span>
        <span>{telemetry.activeEnvironment.toUpperCase()}</span>
      </footer>

      {/* Hidden Raw Sonar Proof Drawer (D) */}
      <SonarProofDrawer
        open={sonarOpen}
        onClose={() => setSonarOpen(false)}
        telemetry={telemetry}
        proofRef={ping.proofRef}
        tokens={tokens}
        wsUrl={ping.wsUrl}
        onReconnect={ping.reconnect}
        onSetEnvironmentMode={ping.setEnvironmentMode}
        onSetClassifierMode={ping.setClassifierMode}
        onResetAdaptation={ping.resetAdaptation}
      />

      {/* Hidden Dev Simulator Bar (H) */}
      <DevSimulatorBar
        open={devOpen && !hudHidden}
        onClose={() => setDevOpen(false)}
        telemetry={telemetry}
        onSelectGesture={ping.setGesture}
        onSelectPresence={ping.setPresence}
        onChangeHandDepth={ping.setHandDepth}
        onChangeBreathingBpm={ping.setBreathingBpm}
        onCalibrate={ping.startCalibration}
      />
    </main>
  );
}

export default App;
