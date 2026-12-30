import { useCallback, useEffect, useState } from 'react';
import {
  ADAPTABLE_GESTURES,
  GESTURE_LABELS,
  type PingGesture,
  type PingTelemetry,
} from '../types/telemetry';

interface LiveFeedbackBarProps {
  open: boolean;
  telemetry: PingTelemetry;
  wsUrl: string | null;
  onClose: () => void;
}

const FEEDBACK_CHIPS: readonly { key: string; label: string }[] = [
  ...ADAPTABLE_GESTURES.map((g) => ({ key: g, label: GESTURE_LABELS[g] })),
  { key: 'hard_negative', label: 'Idle / Fan Noise' },
];

function resolveHttpBase(wsUrl: string | null): string {
  if (wsUrl) {
    try {
      const u = new URL(wsUrl);
      const proto = u.protocol === 'wss:' ? 'https:' : 'http:';
      return `${proto}//${u.host}`;
    } catch {
      // fall back to localhost
    }
  }
  return 'http://127.0.0.1:8000';
}

/**
 * Minimal toggleable primary-screen live active-feedback bar (`F` key on `/`).
 * Strictly 100% camera-free — saves exact live acoustic bursts to disk for batch retraining
 * (never performs online per-click gradient updates). Hidden by default.
 */
export function LiveFeedbackBar({ open, telemetry, wsUrl, onClose }: LiveFeedbackBarProps) {
  const [wrongExpanded, setWrongExpanded] = useState(false);
  const [missedExpanded, setMissedExpanded] = useState(false);
  const [savedCount, setSavedCount] = useState(0);
  const [flash, setFlash] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const apiBase = resolveHttpBase(wsUrl);
  const lastGesture: PingGesture = telemetry.gesture;
  const confPct = Math.round(
    (telemetry.lastBurstConfidence || telemetry.confidence || 0) * 100,
  );
  const detectedLabel = GESTURE_LABELS[lastGesture] ?? lastGesture;

  const submitFeedback = useCallback(
    async (opts: { isCorrect: boolean; trueLabel: string; missed?: boolean }) => {
      if (busy) return;
      setBusy(true);
      try {
        const res = await fetch(`${apiBase}/api/feedback/save-live-burst`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            burstId: telemetry.lastBurstId ?? null,
            isCorrect: opts.isCorrect,
            trueLabel: opts.trueLabel,
            room: 'room_viva',
            user: 'bala',
            missed: Boolean(opts.missed),
          }),
        });
        const data = (await res.json().catch(() => ({}))) as {
          saved?: boolean;
          liveFeedbackCount?: number;
          error?: string;
        };
        if (res.ok && data.saved) {
          setSavedCount((prev) =>
            typeof data.liveFeedbackCount === 'number' ? data.liveFeedbackCount : prev + 1,
          );
          const nice =
            opts.trueLabel === 'hard_negative'
              ? 'Idle / Fan Noise'
              : GESTURE_LABELS[opts.trueLabel as PingGesture] ?? opts.trueLabel;
          setFlash(`Saved as ${nice} ✓`);
          setWrongExpanded(false);
          setMissedExpanded(false);
          window.setTimeout(() => setFlash(null), 1800);
        } else {
          setFlash(data.error || 'No live burst yet');
          window.setTimeout(() => setFlash(null), 2000);
        }
      } catch {
        setFlash('Backend offline');
        window.setTimeout(() => setFlash(null), 1800);
      } finally {
        setBusy(false);
      }
    },
    [apiBase, busy, telemetry.lastBurstId],
  );

  // One-key `Y` confirms the active prediction while the feedback bar is visible
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key.toLowerCase() === 'y' || e.code === 'KeyY') {
        e.preventDefault();
        void submitFeedback({ isCorrect: true, trueLabel: lastGesture });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lastGesture, open, submitFeedback]);

  if (!open) return null;

  return (
    <section
      className="live-feedback-bar"
      aria-label="Live acoustic feedback bar"
      data-testid="live-feedback-bar"
    >
      <div className="live-fb-main">
        <span className="live-fb-detected tabular-nums">
          Detected: <strong>{detectedLabel}</strong> ({confPct}%)
        </span>

        <div className="live-fb-actions">
          <button
            type="button"
            className="live-fb-btn is-right"
            disabled={busy}
            onClick={() => void submitFeedback({ isCorrect: true, trueLabel: lastGesture })}
            title="Confirm prediction (Y)"
          >
            ✓ Right
          </button>
          <button
            type="button"
            className={`live-fb-btn is-wrong ${wrongExpanded ? 'is-active' : ''}`}
            disabled={busy}
            onClick={() => {
              setWrongExpanded((v) => !v);
              setMissedExpanded(false);
            }}
          >
            ✕ Wrong
          </button>
          <button
            type="button"
            className={`live-fb-btn ${missedExpanded ? 'is-active' : ''}`}
            disabled={busy}
            onClick={() => {
              setMissedExpanded((v) => !v);
              setWrongExpanded(false);
            }}
          >
            Missed Gesture
          </button>
          <button
            type="button"
            className="flat-icon-btn"
            onClick={onClose}
            aria-label="Hide Live Feedback Bar"
            title="Hide Live Feedback (F)"
          >
            ×
          </button>
        </div>
      </div>

      {(wrongExpanded || missedExpanded) && (
        <div className="live-fb-chips" role="group" aria-label="Select true gesture label">
          {FEEDBACK_CHIPS.map((chip) => (
            <button
              key={chip.key}
              type="button"
              className="live-fb-chip"
              disabled={busy}
              onClick={() =>
                void submitFeedback({
                  isCorrect: false,
                  trueLabel: chip.key,
                  missed: missedExpanded,
                })
              }
            >
              {chip.label}
            </button>
          ))}
        </div>
      )}

      <div className="live-fb-meta tabular-nums">
        <span data-testid="live-fb-flash">
          {flash ? flash : `Live corrections saved: ${savedCount}`}
        </span>
        <span className="sep">·</span>
        <a href="/?studio=1" className="live-fb-link">
          Retrain in Studio ↗
        </a>
      </div>
    </section>
  );
}
