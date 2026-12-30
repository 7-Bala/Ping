import { useEffect, useRef, useState } from 'react';
import type { ProofBuffers } from '../hooks/usePingStream';
import type { ThemeTokens } from '../theme/palettes';
import {
  ADAPTABLE_GESTURES,
  CLASSIFIER_MODES,
  ENV_MODES,
  GESTURE_LABELS,
  PING_GESTURES,
  PROMINENCE_THRESHOLDS,
  type ClassifierMode,
  type EnvironmentMode,
  type PingGesture,
  type PingTelemetry,
} from '../types/telemetry';
import { SONAR_BINS } from '../utils/telemetrySim';

interface SonarProofDrawerProps {
  open: boolean;
  onClose: () => void;
  telemetry: PingTelemetry;
  proofRef: React.MutableRefObject<ProofBuffers>;
  tokens: ThemeTokens;
  wsUrl: string | null;
  onReconnect: () => void;
  onSetEnvironmentMode: (mode: EnvironmentMode) => void;
  onSetClassifierMode: (mode: ClassifierMode) => void;
  onAdaptGestureShot: (gesture: PingGesture) => void;
  onResetAdaptation: () => void;
  feedbackOpen?: boolean;
  onToggleFeedback?: () => void;
}

const ENV_LABELS: Record<EnvironmentMode, string> = {
  auto: 'Auto',
  quiet: 'Quiet',
  balanced: 'Balanced',
  loud: 'Loud',
};

const CLASSIFIER_LABELS: Record<ClassifierMode, string> = {
  onnx: 'PingNet Hybrid',
  dsp: 'DSP Rules',
};

const VIVA_SHOTS_PER_GESTURE = 2;

/**
 * Hidden Raw Sonar Proof Drawer (toggled via `D`, closed by default).
 * Renders a 25 FPS monochromatic Range-Time heatmap, environment selector,
 * hand-lock prominence meter, breathing trace, 8-class confidence bars, and latency.
 */
export function SonarProofDrawer({
  open,
  onClose,
  telemetry,
  proofRef,
  tokens,
  wsUrl,
  onReconnect,
  onSetEnvironmentMode,
  onSetClassifierMode,
  onAdaptGestureShot,
  onResetAdaptation,
  feedbackOpen = false,
  onToggleFeedback,
}: SonarProofDrawerProps) {
  const [adaptGesture, setAdaptGesture] = useState<PingGesture>('wave');
  const [vivaStep, setVivaStep] = useState<number | null>(null);
  const [vivaPhase, setVivaPhase] = useState<'ready' | 'capture'>('ready');
  const [vivaDone, setVivaDone] = useState(false);
  const heatmapRef = useRef<HTMLCanvasElement>(null);
  const breathCanvasRef = useRef<HTMLCanvasElement>(null);
  const isLightRef = useRef(tokens.isLight);
  isLightRef.current = tokens.isLight;

  const vivaQueue: readonly { gesture: PingGesture; shot: number }[] = ADAPTABLE_GESTURES.flatMap(
    (gesture) => Array.from({ length: VIVA_SHOTS_PER_GESTURE }, (_, k) => ({ gesture, shot: k + 1 })),
  );

  // Guided 30-second Viva Room Lock wizard timer (2s ready -> 1.2s burst -> auto-capture)
  useEffect(() => {
    if (vivaStep === null) return;
    const item = vivaQueue[vivaStep];
    if (!item) {
      setVivaStep(null);
      setVivaDone(true);
      return;
    }
    // Guided Viva Room Lock wizard timer (1.6s ready -> 2.0s live capture window -> peak-burst extract)
    if (vivaPhase === 'ready') {
      const t = window.setTimeout(() => setVivaPhase('capture'), 1600);
      return () => window.clearTimeout(t);
    }
    const t = window.setTimeout(() => {
      onAdaptGestureShot(item.gesture);
      if (vivaStep + 1 >= vivaQueue.length) {
        setVivaStep(null);
        setVivaDone(true);
      } else {
        setVivaPhase('ready');
        setVivaStep(vivaStep + 1);
      }
    }, 2000);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vivaStep, vivaPhase]);

  useEffect(() => {
    if (!open) return;

    let rafId = 0;
    let lastDraw = 0;

    const render = (now: number) => {
      if (now - lastDraw >= 40) {
        lastDraw = now;
        const light = isLightRef.current;

        const hCanvas = heatmapRef.current;
        if (hCanvas) {
          const ctx = hCanvas.getContext('2d');
          if (ctx) {
            const w = hCanvas.width;
            const h = hCanvas.height;
            ctx.fillStyle = light ? '#F0EEE9' : '#14161B';
            ctx.fillRect(0, 0, w, h);

            const rows = proofRef.current.sonarRows;
            if (rows.length > 0) {
              const colW = w / Math.max(1, rows.length);
              const binH = h / SONAR_BINS;
              for (let c = 0; c < rows.length; c++) {
                const row = rows[c];
                if (!row) continue;
                const x = Math.floor(c * colW);
                const cw = Math.ceil(colW) + 0.5;
                for (let b = 0; b < SONAR_BINS; b++) {
                  const v = Math.max(0, Math.min(1, row[b] ?? 0));
                  if (v < 0.04) continue;
                  const y = Math.floor(b * binH);
                  const bh = Math.ceil(binH) + 0.5;
                  if (light) {
                    const shade = Math.round(238 - v * 210);
                    ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 2)})`;
                  } else {
                    const shade = Math.round(30 + v * 214);
                    ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 4)})`;
                  }
                  ctx.fillRect(x, y, cw, bh);
                }
              }
            }

            ctx.strokeStyle = light ? 'rgba(29,29,31,0.10)' : 'rgba(255,255,255,0.12)';
            ctx.lineWidth = 1;
            for (const frac of [0.25, 0.5, 0.75]) {
              const y = Math.round(h * frac) + 0.5;
              ctx.beginPath();
              ctx.moveTo(0, y);
              ctx.lineTo(w, y);
              ctx.stroke();
            }
          }
        }

        const bCanvas = breathCanvasRef.current;
        if (bCanvas) {
          const ctx = bCanvas.getContext('2d');
          if (ctx) {
            const w = bCanvas.width;
            const h = bCanvas.height;
            ctx.clearRect(0, 0, w, h);
            ctx.fillStyle = light ? '#F0EEE9' : '#14161B';
            ctx.fillRect(0, 0, w, h);

            ctx.strokeStyle = light ? 'rgba(29,29,31,0.12)' : 'rgba(255,255,255,0.14)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, Math.round(h / 2) + 0.5);
            ctx.lineTo(w, Math.round(h / 2) + 0.5);
            ctx.stroke();

            const samples = proofRef.current.breathSamples;
            if (samples.length > 1) {
              ctx.strokeStyle = light ? '#1D1D1F' : '#FFFFFF';
              ctx.lineWidth = 1.5;
              ctx.lineJoin = 'round';
              ctx.beginPath();
              for (let i = 0; i < samples.length; i++) {
                const x = (i / (samples.length - 1)) * w;
                const y = h / 2 - (samples[i] ?? 0) * (h * 0.36);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              ctx.stroke();
            }
          }
        }
      }

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, [open, proofRef]);

  const activeEnvLabel =
    telemetry.environmentMode === 'auto'
      ? `Auto → ${ENV_LABELS[telemetry.activeEnvironment]}`
      : ENV_LABELS[telemetry.activeEnvironment];

  const promMax = 8.0;
  const promThresh = PROMINENCE_THRESHOLDS[telemetry.activeEnvironment];
  const promPct = Math.max(0, Math.min(100, (telemetry.peakProminence / promMax) * 100));
  const threshPct = Math.max(0, Math.min(100, (promThresh / promMax) * 100));

  const lockStateLabel = telemetry.noiseGated
    ? 'Noise Gated'
    : telemetry.handLocked
      ? 'Hand Locked'
      : 'Noise Floor';
  const lockStateClass = telemetry.noiseGated
    ? 'is-gated'
    : telemetry.handLocked
      ? 'is-locked'
      : '';

  return (
    <aside
      className={`sonar-drawer ${open ? 'is-open' : ''}`}
      aria-label="Raw Sonar Proof Drawer"
      aria-hidden={!open}
    >
      <div className="drawer-header">
        <div className="drawer-title-group">
          <span className="drawer-title">Sonar Proof</span>
          <span className="drawer-meta tabular-nums">
            {telemetry.connected ? 'Live WS' : 'Simulator'}
          </span>
        </div>
        <button
          type="button"
          className="flat-icon-btn"
          onClick={onClose}
          title="Close Sonar Proof (D)"
          aria-label="Close Sonar Proof"
        >
          <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
            <path
              d="M3 3l8 8M11 3l-8 8"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
        </button>
      </div>

      {/* Phase 2.5 Adaptive Environment Selector */}
      <section className="drawer-section">
        <div className="section-label-row">
          <span>Environment</span>
          <span className="tabular-nums">
            {activeEnvLabel} · {telemetry.ambientNoiseDb.toFixed(0)} dB
          </span>
        </div>
        <div className="env-segmented" role="radiogroup" aria-label="Environment mode">
          {ENV_MODES.map((mode) => {
            const active = telemetry.environmentMode === mode;
            return (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={active}
                className={`env-seg-btn ${active ? 'is-active' : ''}`}
                onClick={() => onSetEnvironmentMode(mode)}
              >
                {ENV_LABELS[mode]}
              </button>
            );
          })}
        </div>
      </section>

      {/* Phase 4 Live Classifier Engine Switcher & Option B Adaptation Status */}
      <section className="drawer-section">
        <div className="section-label-row">
          <span>Classifier</span>
          <span className="tabular-nums">
            {telemetry.classifierMode === 'onnx' ? 'Hybrid ONNX' : 'Kinematic'}
          </span>
        </div>
        <div className="clf-segmented" role="radiogroup" aria-label="Classifier engine">
          {CLASSIFIER_MODES.map((mode) => {
            const active = telemetry.classifierMode === mode;
            const disabled = mode === 'onnx' && !telemetry.onnxAvailable;
            return (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={disabled}
                title={
                  disabled
                    ? 'PingNet ONNX artifact unavailable (connect live backend)'
                    : `Switch classifier to ${CLASSIFIER_LABELS[mode]}`
                }
                className={`env-seg-btn ${active ? 'is-active' : ''}`}
                onClick={() => onSetClassifierMode(mode)}
              >
                {CLASSIFIER_LABELS[mode]}
              </button>
            );
          })}
        </div>
        <div className="adapt-status-row tabular-nums">
          <span>
            {telemetry.roomProfileLoaded ? 'Room Locked' : 'Room Norm + Prototypes'}
            {telemetry.adaptedShotCount > 0 ? ` · ${telemetry.adaptedShotCount} live shots` : ''}
          </span>
          {(telemetry.adaptedShotCount > 0 || telemetry.roomProfileLoaded) && (
            <button
              type="button"
              className="adapt-reset-link"
              onClick={() => {
                setVivaDone(false);
                setVivaStep(null);
                onResetAdaptation();
              }}
            >
              Reset
            </button>
          )}
        </div>
        <div className="adapt-shot-row">
          <select
            className="adapt-select"
            aria-label="Adapt gesture"
            value={adaptGesture}
            onChange={(e) => setAdaptGesture(e.target.value as PingGesture)}
          >
            {ADAPTABLE_GESTURES.map((g) => (
              <option key={g} value={g}>
                {GESTURE_LABELS[g]}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="adapt-shot-btn"
            disabled={telemetry.connected && (telemetry.classifierMode !== 'onnx' || !telemetry.onnxAvailable)}
            title={
              telemetry.connected && telemetry.classifierMode !== 'onnx'
                ? 'Switch to PingNet Hybrid to capture a live Stage-2 shot'
                : `Capture 1-shot prototype + DTW trajectory for ${GESTURE_LABELS[adaptGesture]}`
            }
            onClick={() => onAdaptGestureShot(adaptGesture)}
          >
            Capture Shot
          </button>
        </div>
        <div className="viva-wizard-box">
          {vivaStep === null ? (
            <button
              type="button"
              className="viva-lock-btn"
              disabled={telemetry.connected && (telemetry.classifierMode !== 'onnx' || !telemetry.onnxAvailable)}
              onClick={() => {
                // Auto-reset prior shots so Viva Room Lock always captures a clean 14-shot profile
                onResetAdaptation();
                setVivaDone(false);
                setVivaPhase('ready');
                setVivaStep(0);
              }}
            >
              {vivaDone ? 'Room locked ✓ · Re-run Viva Lock' : 'Viva Room Lock (2 shots/gesture)'}
            </button>
          ) : (
            <div className="viva-active-row tabular-nums">
              <span className={`viva-prompt ${vivaPhase === 'capture' ? 'is-live' : ''}`}>
                Step {vivaStep + 1}/{vivaQueue.length} ·{' '}
                {vivaPhase === 'ready' ? 'Ready' : 'Perform'}{' '}
                {GESTURE_LABELS[vivaQueue[vivaStep]!.gesture].toUpperCase()}
                {vivaPhase === 'capture' ? ' now' : ''}
              </span>
              <button
                type="button"
                className="adapt-reset-link"
                onClick={() => setVivaStep(null)}
              >
                Stop
              </button>
            </div>
          )}
        </div>
        <div className="sensor-status-line tabular-nums" aria-label="Live classifier gate status">
          <span>Gate: {telemetry.gateStatus || 'Ready'}</span>
          <span className="sep">·</span>
          <span>
            Doppler: {telemetry.peakProminence.toFixed(1)}× /{' '}
            {telemetry.activeEnvironment === 'quiet'
              ? '1.8'
              : telemetry.activeEnvironment === 'loud'
                ? '2.9'
                : '2.1'}
            ×
          </span>
        </div>
      </section>

      {/* Hand Lock / Prominence Meter */}
      <section className="drawer-section">
        <div className="section-label-row">
          <span className={`lock-badge ${lockStateClass}`}>
            <span className="lock-dot" aria-hidden="true" />
            {lockStateLabel}
          </span>
          <span className="tabular-nums">
            {telemetry.peakProminence.toFixed(1)}× / {promThresh.toFixed(1)}×
          </span>
        </div>
        <div className="prom-track" aria-label="Peak prominence meter">
          <div
            className={`prom-fill ${lockStateClass}`}
            style={{ width: `${promPct.toFixed(1)}%` }}
          />
          <div
            className="prom-thresh-line"
            style={{ left: `${threshPct.toFixed(1)}%` }}
            title={`Threshold: ${promThresh.toFixed(1)}×`}
          />
        </div>
      </section>

      <section className="drawer-section">
        <div className="section-label-row">
          <span>Range-Time MTI</span>
          <span className="tabular-nums">10–90 cm · 25 fps</span>
        </div>
        <canvas
          ref={heatmapRef}
          width={296}
          height={138}
          className="proof-canvas"
          aria-label="Range-Time ultrasonic heatmap"
        />
        <div className="range-axis tabular-nums">
          <span>10 cm</span>
          <span>50 cm</span>
          <span>90 cm</span>
        </div>
      </section>

      <section className="drawer-section">
        <div className="section-label-row">
          <span>Breathing Phase</span>
          <span className="tabular-nums">
            {telemetry.breathingBpm.toFixed(1)} BPM · {telemetry.breathingValid ? 'Lock' : 'Hold'}
          </span>
        </div>
        <canvas
          ref={breathCanvasRef}
          width={296}
          height={58}
          className="proof-canvas"
          aria-label="Contactless breathing waveform trace"
        />
      </section>

      <section className="drawer-section">
        <div className="section-label-row">
          <span>8-Class Confidence</span>
          <span className="tabular-nums">{Math.round(telemetry.confidence * 100)}%</span>
        </div>
        <div className="prob-list">
          {PING_GESTURES.map((g) => {
            const p = Math.max(0, Math.min(1, telemetry.classProbabilities[g] ?? 0));
            const active = telemetry.gesture === g;
            return (
              <div key={g} className={`prob-row ${active ? 'is-active' : ''}`}>
                <span className="prob-name">{GESTURE_LABELS[g]}</span>
                <div className="prob-track">
                  <div className="prob-fill" style={{ width: `${(p * 100).toFixed(1)}%` }} />
                </div>
                <span className="prob-val tabular-nums">{Math.round(p * 100)}%</span>
              </div>
            );
          })}
        </div>
      </section>

      <section className="drawer-section drawer-metrics">
        <div className="metric-item">
          <span className="metric-label">Latency</span>
          <span className="metric-value tabular-nums">{telemetry.latencyMs.toFixed(1)} ms</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">p95</span>
          <span className="metric-value tabular-nums">{proofRef.current.p95LatencyMs.toFixed(1)} ms</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">Velocity</span>
          <span className="metric-value tabular-nums">
            {telemetry.handVelCms >= 0 ? '+' : ''}
            {telemetry.handVelCms.toFixed(0)} cm/s
          </span>
        </div>
      </section>

      <div className="sensor-status-line tabular-nums">
        <span>100Hz Multi-Tone</span>
        <span className="sep">·</span>
        <span className={telemetry.alsActive ? 'sensor-on' : ''}>
          ALS: {telemetry.alsActive ? 'On' : 'Off'}
        </span>
        <span className="sep">·</span>
        <span className={telemetry.chassisVeto ? 'sensor-veto' : telemetry.imuActive ? 'sensor-on' : ''}>
          IMU Veto: {telemetry.chassisVeto ? 'Hold' : telemetry.imuActive ? 'On' : 'Off'}
        </span>
      </div>

      {/* Phase 9 Fan/Clutter DSP Shield & Volume/Clipping Health */}
      <section className="drawer-section" aria-label="Fan shield and speaker health">
        <div className="section-label-row">
          <span>Fan Shield &amp; TX Health</span>
          <span
            className={`tabular-nums ${
              telemetry.txHealth?.status === 'clipping_or_limiter'
                ? 'sensor-veto'
                : telemetry.txHealth?.status === 'too_quiet'
                  ? 'sensor-veto'
                  : 'sensor-on'
            }`}
          >
            {telemetry.txHealth?.status === 'clipping_or_limiter'
              ? 'Clipping'
              : telemetry.txHealth?.status === 'too_quiet'
                ? 'Too Quiet'
                : 'Optimal'}
          </span>
        </div>
        <div className="sensor-status-line tabular-nums" style={{ borderTop: 'none', paddingTop: 0 }}>
          <span>
            Fan: {telemetry.fanDetectedHz ? `${telemetry.fanDetectedHz.toFixed(1)} Hz` : 'None'}
          </span>
          <span className="sep">·</span>
          <span>SVD: {(telemetry.clutterSuppressionDb ?? 0).toFixed(1)} dB</span>
          <span className="sep">·</span>
          <span>NF: {(telemetry.nearFieldRatio ?? 1).toFixed(1)}×</span>
        </div>
        {telemetry.txHealth && (
          <div className="adapt-status-row tabular-nums">
            <span>
              Peak {telemetry.txHealth.peakAbs.toFixed(2)} · IMD {telemetry.txHealth.imdDb.toFixed(0)} dB
            </span>
          </div>
        )}
        {onToggleFeedback && (
          <button
            type="button"
            className={`viva-lock-btn ${feedbackOpen ? 'is-active' : ''}`}
            onClick={onToggleFeedback}
          >
            {feedbackOpen ? 'Hide Live Feedback Mode (F)' : 'Live Feedback Mode (F)'}
          </button>
        )}
      </section>

      {wsUrl && !telemetry.connected && (
        <div className="drawer-footer">
          <span className="drawer-foot-note tabular-nums">Offline · {wsUrl}</span>
          <button type="button" className="flat-text-btn" onClick={onReconnect}>
            Reconnect
          </button>
        </div>
      )}
      <div className="drawer-footer">
        <a href="/?studio=1" className="flat-text-btn" style={{ textDecoration: 'none' }}>
          Open Training Studio ↗
        </a>
      </div>
    </aside>
  );
}
