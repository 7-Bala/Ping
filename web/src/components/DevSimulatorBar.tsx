import {
  GESTURE_LABELS,
  PING_GESTURES,
  PRESENCE_STATES,
  type PingGesture,
  type PingTelemetry,
  type PresenceState,
} from '../types/telemetry';

interface DevSimulatorBarProps {
  open: boolean;
  onClose: () => void;
  telemetry: PingTelemetry;
  wsConnected: boolean;
  simOverride: boolean;
  onToggleSimOverride: () => void;
  onSelectGesture: (gesture: PingGesture) => void;
  onSelectPresence: (presence: PresenceState) => void;
  onChangeHandDepth: (cm: number | null) => void;
  onChangeBreathingBpm: (bpm: number) => void;
  onCalibrate: () => void;
}

/**
 * Compact hidden Dev Simulator Bar (toggled via `H`, closed by default).
 * Clean flat surface, single hairline edge, zero shadows/blur.
 */
export function DevSimulatorBar({
  open,
  onClose,
  telemetry,
  wsConnected,
  simOverride,
  onToggleSimOverride,
  onSelectGesture,
  onSelectPresence,
  onChangeHandDepth,
  onChangeBreathingBpm,
  onCalibrate,
}: DevSimulatorBarProps) {
  if (!open) return null;

  const handValue = telemetry.handCm ?? 46;

  return (
    <section className="dev-sim-bar" aria-label="Developer Simulator Controls">
      <div className="dev-sim-head">
        <span className="dev-sim-title">Simulator</span>
        {wsConnected && (
          <button
            type="button"
            className={`dev-chip sim-mode-btn ${simOverride ? 'is-active' : ''}`}
            onClick={onToggleSimOverride}
            title={
              simOverride
                ? 'Resume live ultrasonic sonar stream'
                : 'Pause live WebSocket frames to test keyboard gestures locally'
            }
            aria-pressed={simOverride}
          >
            {simOverride ? 'Sim Override' : 'Live Sonar'}
          </button>
        )}
        <span className="dev-sim-hint">1–8 Gestures · 0 Sleep · C Calibrate · Esc Close</span>
        <button
          type="button"
          className="flat-icon-btn"
          onClick={onClose}
          aria-label="Close Simulator"
          title="Close Simulator (H)"
        >
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
            <path
              d="M2.5 2.5l7 7M9.5 2.5l-7 7"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
        </button>
      </div>

      <div className="dev-sim-row">
        <span className="dev-row-label">Gesture</span>
        <div className="dev-chip-group">
          {PING_GESTURES.map((g, idx) => (
            <button
              key={g}
              type="button"
              className={`dev-chip ${telemetry.gesture === g ? 'is-active' : ''}`}
              onClick={() => onSelectGesture(g)}
            >
              <span className="dev-chip-key">{idx + 1}</span>
              {GESTURE_LABELS[g]}
            </button>
          ))}
        </div>
      </div>

      <div className="dev-sim-row">
        <span className="dev-row-label">Presence</span>
        <div className="dev-chip-group">
          {PRESENCE_STATES.map((p) => (
            <button
              key={p}
              type="button"
              className={`dev-chip ${telemetry.presenceState === p ? 'is-active' : ''}`}
              onClick={() => onSelectPresence(p)}
            >
              {p.charAt(0).toUpperCase() + p.slice(1)}
            </button>
          ))}
          <button
            type="button"
            className={`dev-chip ${telemetry.calibrating ? 'is-active' : ''}`}
            onClick={onCalibrate}
          >
            <span className="dev-chip-key">C</span>
            Adapt Room (5s)
          </button>
        </div>
      </div>

      <div className="dev-sim-sliders">
        <label className="dev-slider">
          <span className="dev-slider-head">
            <span>Hand Depth</span>
            <span className="tabular-nums">
              {telemetry.handCm === null ? 'None' : `${Math.round(telemetry.handCm)} cm`}
            </span>
          </span>
          <input
            type="range"
            min={10}
            max={90}
            step={1}
            value={Math.round(handValue)}
            onChange={(e) => onChangeHandDepth(Number(e.target.value))}
          />
        </label>

        <label className="dev-slider">
          <span className="dev-slider-head">
            <span>Breathing</span>
            <span className="tabular-nums">{telemetry.breathingBpm.toFixed(1)} BPM</span>
          </span>
          <input
            type="range"
            min={8}
            max={26}
            step={0.2}
            value={telemetry.breathingBpm}
            onChange={(e) => onChangeBreathingBpm(Number(e.target.value))}
          />
        </label>

        <button
          type="button"
          className="dev-chip"
          onClick={() => onChangeHandDepth(telemetry.handCm === null ? 46 : null)}
        >
          {telemetry.handCm === null ? 'Show Hand' : 'Hide Hand'}
        </button>
      </div>
    </section>
  );
}
