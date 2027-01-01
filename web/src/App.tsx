import { useCallback, useEffect, useRef, useState } from 'react';
import { ColourPickerPopover } from './components/ColourPickerPopover';
import { DevSimulatorBar } from './components/DevSimulatorBar';
import { EmojiStage } from './components/EmojiStage';
import { LiveFeedbackBar } from './components/LiveFeedbackBar';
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

interface FullscreenDocument extends Document {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
}

interface FullscreenElement extends HTMLElement {
  webkitRequestFullscreen?: () => Promise<void> | void;
}

function getFullscreenElement(): Element | null {
  const doc = document as FullscreenDocument;
  return doc.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
}

function isTextEntryElement(el: EventTarget | Element | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName.toUpperCase();
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    const type = ((el as HTMLInputElement).type || 'text').toLowerCase();
    return ['text', 'search', 'number', 'email', 'password', 'url', 'tel'].includes(type);
  }
  return false;
}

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

const DIGIT_CODE_TO_GESTURE: Record<string, PingGesture> = {
  Digit1: 'idle',
  Numpad1: 'idle',
  Digit2: 'wave',
  Numpad2: 'wave',
  Digit3: 'push',
  Numpad3: 'push',
  Digit4: 'pull',
  Numpad4: 'pull',
  Digit5: 'hold',
  Numpad5: 'hold',
  Digit6: 'double_tap',
  Numpad6: 'double_tap',
  Digit7: 'orbit',
  Numpad7: 'orbit',
  Digit8: 'swipe',
  Numpad8: 'swipe',
};

const FULLSCREEN_IDLE_MS = 2000;

export function App() {
  const ping = usePingStream();
  const [themeId, setThemeId] = useState<ThemeId>('auto');
  const [pickerOpen, setPickerOpen] = useState(false);
  const [sonarOpen, setSonarOpen] = useState(false);
  const [devOpen, setDevOpen] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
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
    const doc = document as FullscreenDocument;
    const el = document.documentElement as FullscreenElement;
    try {
      if (getFullscreenElement()) {
        if (typeof doc.exitFullscreen === 'function') {
          Promise.resolve(doc.exitFullscreen()).catch(() => {});
        } else if (typeof doc.webkitExitFullscreen === 'function') {
          Promise.resolve(doc.webkitExitFullscreen()).catch(() => {});
        }
      } else if (typeof el.requestFullscreen === 'function') {
        Promise.resolve(el.requestFullscreen()).catch(() => {});
      } else if (typeof el.webkitRequestFullscreen === 'function') {
        Promise.resolve(el.webkitRequestFullscreen()).catch(() => {});
      }
    } catch {
      // Ignore fullscreen denial on restricted browser contexts
    }
  }, []);

  // Track native Fullscreen state (standard + WebKit Safari) and fade ALL chrome after 2s idle
  useEffect(() => {
    const resetIdleTimer = () => {
      setChromeIdleHidden(false);
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
      if (getFullscreenElement()) {
        idleTimerRef.current = window.setTimeout(() => {
          setChromeIdleHidden(true);
        }, FULLSCREEN_IDLE_MS);
      }
    };

    const handleFullscreenChange = () => {
      const fs = Boolean(getFullscreenElement());
      setIsFullscreen(fs);
      resetIdleTimer();
    };

    const handlePointerMove = () => {
      if (getFullscreenElement()) {
        resetIdleTimer();
      }
    };

    document.addEventListener('fullscreenchange', handleFullscreenChange);
    document.addEventListener('webkitfullscreenchange', handleFullscreenChange);
    window.addEventListener('mousemove', handlePointerMove, { passive: true });
    window.addEventListener('mousedown', handlePointerMove, { passive: true });
    window.addEventListener('touchstart', handlePointerMove, { passive: true });

    return () => {
      document.removeEventListener('fullscreenchange', handleFullscreenChange);
      document.removeEventListener('webkitfullscreenchange', handleFullscreenChange);
      window.removeEventListener('mousemove', handlePointerMove);
      window.removeEventListener('mousedown', handlePointerMove);
      window.removeEventListener('touchstart', handlePointerMove);
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
      }
    };
  }, []);

  // Unified global keyboard shortcuts (Safari + Chrome safe: matches e.key AND e.code, never blocked by buttons)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isTextEntryElement(document.activeElement) || isTextEntryElement(e.target)) {
        return;
      }

      const key = e.key;
      const lower = key.toLowerCase();
      const code = e.code;

      if (key === 'Escape' || code === 'Escape') {
        if (pickerOpen) {
          setPickerOpen(false);
        } else if (sonarOpen) {
          setSonarOpen(false);
        } else if (feedbackOpen) {
          setFeedbackOpen(false);
        } else if (devOpen) {
          setDevOpen(false);
        }
        return;
      }

      const mappedGesture = GESTURE_HOTKEYS[key] ?? DIGIT_CODE_TO_GESTURE[code];
      if (mappedGesture) {
        e.preventDefault();
        ping.setGesture(mappedGesture);
        return;
      }

      if (key === '0' || code === 'Digit0' || code === 'Numpad0') {
        e.preventDefault();
        ping.toggleAbsentSeated();
      } else if (lower === 'c' || code === 'KeyC') {
        e.preventDefault();
        ping.startCalibration();
      } else if (lower === 'd' || code === 'KeyD') {
        e.preventDefault();
        setSonarOpen((prev) => !prev);
      } else if (lower === 't' || code === 'KeyT') {
        e.preventDefault();
        cycleTheme();
      } else if (lower === 'f' || code === 'KeyF') {
        e.preventDefault();
        if (e.shiftKey) {
          toggleFullscreen();
        } else {
          setFeedbackOpen((prev) => !prev);
        }
      } else if (lower === 'h' || code === 'KeyH') {
        e.preventDefault();
        setDevOpen((prev) => !prev);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cycleTheme, devOpen, feedbackOpen, pickerOpen, ping, sonarOpen, toggleFullscreen]);

  const statusColor = telemetry.calibrating
    ? tokens.statusCalibrating
    : ping.simOverride
      ? tokens.statusSim
      : telemetry.connected
        ? tokens.statusLive
        : tokens.statusSim;
  const statusLabel = telemetry.calibrating
    ? 'Calibrating'
    : ping.simOverride
      ? 'Sim Override'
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
        <a className="flat-text-trigger studio-link" href="/?studio=1">
          Training Studio <span aria-hidden="true">→</span>
        </a>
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
          title={isFullscreen ? 'Exit Fullscreen (Shift+F / Esc)' : 'Fullscreen (Shift+F)'}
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
        onAdaptGestureShot={ping.adaptGestureShot}
        onResetAdaptation={ping.resetAdaptation}
        feedbackOpen={feedbackOpen}
        onToggleFeedback={() => setFeedbackOpen((prev) => !prev)}
      />

      {/* Minimal Toggleable Live Acoustic Feedback Bar (F, hidden by default, 100% camera-free) */}
      <LiveFeedbackBar
        open={feedbackOpen && !hudHidden}
        telemetry={telemetry}
        wsUrl={ping.wsUrl}
        onClose={() => setFeedbackOpen(false)}
      />

      {/* Hidden Dev Simulator Bar (H) */}
      <DevSimulatorBar
        open={devOpen && !hudHidden}
        onClose={() => setDevOpen(false)}
        telemetry={telemetry}
        wsConnected={ping.wsConnected}
        simOverride={ping.simOverride}
        onToggleSimOverride={() => ping.setSimOverride(!ping.simOverride)}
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
