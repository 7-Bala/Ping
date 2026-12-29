import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CLASSIFIER_MODES,
  ENV_MODES,
  PING_GESTURES,
  createUniformProbabilities,
  type ClassifierMode,
  type EnvironmentMode,
  type EnvironmentName,
  type PingCommand,
  type PingGesture,
  type PingTelemetry,
  type PresenceState,
} from '../types/telemetry';
import { CALIBRATION_DURATION_SEC, PingSimulator, SONAR_BINS, computeP95 } from '../utils/telemetrySim';

const DEFAULT_WS_URL = 'ws://localhost:8000/ws/ping';
const MAX_RECONNECT_ATTEMPTS = 4;
const SONAR_HISTORY_LEN = 96;
const BREATH_HISTORY_LEN = 120;
const UI_PUBLISH_INTERVAL_MS = 66; // ~15 Hz React state sync; 3D uses telemetryRef at 60 FPS

function resolveWsUrl(): { url: string | null; simOnly: boolean } {
  if (typeof window === 'undefined') {
    return { url: null, simOnly: true };
  }
  const params = new URLSearchParams(window.location.search);
  if (params.get('sim') === '1' || params.get('sim') === 'true') {
    return { url: null, simOnly: true };
  }
  const queryUrl = params.get('ws');
  if (queryUrl) {
    return { url: queryUrl, simOnly: false };
  }
  const envUrl = import.meta.env.VITE_PING_WS_URL as string | undefined;
  if (envUrl === 'off' || envUrl === 'false') {
    return { url: null, simOnly: true };
  }
  return { url: envUrl || DEFAULT_WS_URL, simOnly: false };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isPingGesture(value: unknown): value is PingGesture {
  return typeof value === 'string' && (PING_GESTURES as readonly string[]).includes(value);
}

function isPresenceState(value: unknown): value is PresenceState {
  return (
    value === 'absent' ||
    value === 'approaching' ||
    value === 'seated' ||
    value === 'leaving'
  );
}

function isEnvironmentMode(value: unknown): value is EnvironmentMode {
  return typeof value === 'string' && (ENV_MODES as readonly string[]).includes(value);
}

function isEnvironmentName(value: unknown): value is EnvironmentName {
  return value === 'quiet' || value === 'balanced' || value === 'loud';
}

function isClassifierMode(value: unknown): value is ClassifierMode {
  return typeof value === 'string' && (CLASSIFIER_MODES as readonly string[]).includes(value);
}

function parseIncomingTelemetry(raw: string, fallback: PingTelemetry): PingTelemetry | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) return null;

  const gesture: PingGesture = isPingGesture(parsed.gesture) ? parsed.gesture : fallback.gesture;
  const confidence =
    typeof parsed.confidence === 'number' && Number.isFinite(parsed.confidence)
      ? Math.max(0, Math.min(1, parsed.confidence))
      : fallback.confidence;

  let probs = fallback.classProbabilities;
  if (isRecord(parsed.classProbabilities)) {
    const next = createUniformProbabilities(gesture, confidence);
    for (const g of PING_GESTURES) {
      const v = parsed.classProbabilities[g];
      if (typeof v === 'number' && Number.isFinite(v)) {
        next[g] = Math.max(0, Math.min(1, v));
      }
    }
    probs = next;
  }

  const sonarRow = Array.isArray(parsed.sonarRow)
    ? parsed.sonarRow
        .slice(0, SONAR_BINS)
        .map((n) => (typeof n === 'number' && Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0))
    : undefined;

  return {
    gesture,
    confidence,
    classProbabilities: probs,
    presenceState: isPresenceState(parsed.presenceState)
      ? parsed.presenceState
      : fallback.presenceState,
    handCm:
      parsed.handCm === null
        ? null
        : typeof parsed.handCm === 'number' && Number.isFinite(parsed.handCm)
          ? Math.max(10, Math.min(90, parsed.handCm))
          : fallback.handCm,
    handVelCms:
      typeof parsed.handVelCms === 'number' && Number.isFinite(parsed.handVelCms)
        ? parsed.handVelCms
        : fallback.handVelCms,
    breathingBpm:
      typeof parsed.breathingBpm === 'number' && Number.isFinite(parsed.breathingBpm)
        ? Math.max(6, Math.min(30, parsed.breathingBpm))
        : fallback.breathingBpm,
    breathingPhase:
      typeof parsed.breathingPhase === 'number' && Number.isFinite(parsed.breathingPhase)
        ? parsed.breathingPhase
        : fallback.breathingPhase,
    breathingValid:
      typeof parsed.breathingValid === 'boolean' ? parsed.breathingValid : fallback.breathingValid,
    calibrating:
      typeof parsed.calibrating === 'boolean' ? parsed.calibrating : fallback.calibrating,
    calibrationProgress:
      typeof parsed.calibrationProgress === 'number' && Number.isFinite(parsed.calibrationProgress)
        ? Math.max(0, Math.min(1, parsed.calibrationProgress))
        : fallback.calibrationProgress,
    latencyMs:
      typeof parsed.latencyMs === 'number' && Number.isFinite(parsed.latencyMs)
        ? Math.max(0, parsed.latencyMs)
        : fallback.latencyMs,
    sonarRow: sonarRow && sonarRow.length > 0 ? sonarRow : fallback.sonarRow,
    connected: true,
    environmentMode: isEnvironmentMode(parsed.environmentMode)
      ? parsed.environmentMode
      : fallback.environmentMode,
    activeEnvironment: isEnvironmentName(parsed.activeEnvironment)
      ? parsed.activeEnvironment
      : fallback.activeEnvironment,
    ambientNoiseDb:
      typeof parsed.ambientNoiseDb === 'number' && Number.isFinite(parsed.ambientNoiseDb)
        ? parsed.ambientNoiseDb
        : fallback.ambientNoiseDb,
    peakProminence:
      typeof parsed.peakProminence === 'number' && Number.isFinite(parsed.peakProminence)
        ? Math.max(0, parsed.peakProminence)
        : fallback.peakProminence,
    handLocked:
      typeof parsed.handLocked === 'boolean' ? parsed.handLocked : fallback.handLocked,
    noiseGated:
      typeof parsed.noiseGated === 'boolean' ? parsed.noiseGated : fallback.noiseGated,
    classifierMode: isClassifierMode(parsed.classifierMode)
      ? parsed.classifierMode
      : fallback.classifierMode,
    onnxAvailable:
      typeof parsed.onnxAvailable === 'boolean' ? parsed.onnxAvailable : fallback.onnxAvailable,
    adaptedShotCount:
      typeof parsed.adaptedShotCount === 'number' && Number.isFinite(parsed.adaptedShotCount)
        ? Math.max(0, Math.round(parsed.adaptedShotCount))
        : fallback.adaptedShotCount,
  };
}

export interface ProofBuffers {
  sonarRows: number[][];
  breathSamples: number[];
  p95LatencyMs: number;
}

export interface PingStreamController {
  telemetry: PingTelemetry;
  telemetryRef: React.MutableRefObject<PingTelemetry>;
  proofRef: React.MutableRefObject<ProofBuffers>;
  calibrationDonePulseRef: React.MutableRefObject<number>;
  wsUrl: string | null;
  connected: boolean;
  setGesture: (gesture: PingGesture) => void;
  setPresence: (presence: PresenceState) => void;
  toggleAbsentSeated: () => void;
  setHandDepth: (cm: number | null) => void;
  setBreathingBpm: (bpm: number) => void;
  setEnvironmentMode: (mode: EnvironmentMode) => void;
  setClassifierMode: (mode: ClassifierMode) => void;
  resetAdaptation: () => void;
  startCalibration: () => void;
  reconnect: () => void;
}

export function usePingStream(): PingStreamController {
  const simRef = useRef<PingSimulator>(new PingSimulator());
  const wsRef = useRef<WebSocket | null>(null);
  const wsConfigRef = useRef(resolveWsUrl());
  const connectedRef = useRef(false);
  const reconnectAttemptsRef = useRef(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const liveLatencySamplesRef = useRef<number[]>([]);
  const lastProofSampleMsRef = useRef(0);
  const calibrationDonePulseRef = useRef(0);
  const prevCalibratingRef = useRef(false);

  const initial = simRef.current.getState();
  const telemetryRef = useRef<PingTelemetry>(initial);
  const [telemetry, setTelemetry] = useState<PingTelemetry>(initial);

  const proofRef = useRef<ProofBuffers>({
    sonarRows: [],
    breathSamples: [],
    p95LatencyMs: 21,
  });

  const pushProofSample = useCallback((t: PingTelemetry, p95Override?: number) => {
    const proof = proofRef.current;
    if (t.sonarRow && t.sonarRow.length > 0) {
      proof.sonarRows.push(t.sonarRow);
      if (proof.sonarRows.length > SONAR_HISTORY_LEN) {
        proof.sonarRows.shift();
      }
    }
    const targetAmp = t.breathingValid ? 1 : 0.35;
    const prevBreath = proof.breathSamples[proof.breathSamples.length - 1] ?? 0;
    const rawBreath = Math.sin(t.breathingPhase) * targetAmp;
    const breathVal = prevBreath + (rawBreath - prevBreath) * 0.38;
    proof.breathSamples.push(breathVal);
    if (proof.breathSamples.length > BREATH_HISTORY_LEN) {
      proof.breathSamples.shift();
    }
    if (p95Override !== undefined) {
      proof.p95LatencyMs = p95Override;
    } else {
      liveLatencySamplesRef.current.push(t.latencyMs);
      if (liveLatencySamplesRef.current.length > 60) {
        liveLatencySamplesRef.current.shift();
      }
      proof.p95LatencyMs = computeP95(liveLatencySamplesRef.current);
    }
  }, []);

  const connectWebSocket = useCallback(() => {
    const { url, simOnly } = wsConfigRef.current;
    if (simOnly || !url || typeof WebSocket === 'undefined') return;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.onmessage = null;
      wsRef.current.onopen = null;
      wsRef.current.close();
      wsRef.current = null;
    }

    let socket: WebSocket;
    try {
      socket = new WebSocket(url);
    } catch {
      return;
    }
    wsRef.current = socket;

    socket.onopen = () => {
      connectedRef.current = true;
      reconnectAttemptsRef.current = 0;
      telemetryRef.current = { ...telemetryRef.current, connected: true };
      setTelemetry(telemetryRef.current);
    };

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return;
      const next = parseIncomingTelemetry(event.data, telemetryRef.current);
      if (!next) return;
      if (prevCalibratingRef.current && !next.calibrating && next.calibrationProgress >= 0.99) {
        calibrationDonePulseRef.current += 1;
      }
      prevCalibratingRef.current = next.calibrating;
      telemetryRef.current = next;

      const now = performance.now();
      if (now - lastProofSampleMsRef.current >= 40) {
        lastProofSampleMsRef.current = now;
        pushProofSample(next);
      }
    };

    socket.onerror = () => {
      // Quietly fall back to local simulator without console error spam.
    };

    socket.onclose = () => {
      connectedRef.current = false;
      wsRef.current = null;
      if (telemetryRef.current.connected) {
        telemetryRef.current = { ...telemetryRef.current, connected: false };
        setTelemetry(telemetryRef.current);
      }
      if (reconnectAttemptsRef.current < MAX_RECONNECT_ATTEMPTS) {
        const delayMs = Math.min(30000, 5000 * Math.pow(2, reconnectAttemptsRef.current));
        reconnectAttemptsRef.current += 1;
        if (reconnectTimerRef.current !== null) {
          window.clearTimeout(reconnectTimerRef.current);
        }
        reconnectTimerRef.current = window.setTimeout(() => {
          reconnectTimerRef.current = null;
          connectWebSocket();
        }, delayMs);
      }
    };
  }, [pushProofSample]);

  useEffect(() => {
    connectWebSocket();
    return () => {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        wsRef.current.onclose = null;
        wsRef.current.onerror = null;
        wsRef.current.onmessage = null;
        wsRef.current.onopen = null;
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [connectWebSocket]);

  // Pre-seed proof drawer history so opening it immediately looks alive
  useEffect(() => {
    if (proofRef.current.sonarRows.length > 0) return;
    const warmSim = new PingSimulator();
    for (let i = 0; i < 48; i++) {
      const snap = warmSim.step(0.04);
      if (snap.telemetry.sonarRow) {
        proofRef.current.sonarRows.push(snap.telemetry.sonarRow);
      }
      proofRef.current.breathSamples.push(Math.sin(snap.telemetry.breathingPhase));
      proofRef.current.p95LatencyMs = snap.p95LatencyMs;
    }
  }, []);

  // Main animation/simulator driver loop
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let lastPublish = lastTime;

    const tick = (now: number) => {
      const dt = Math.max(0, Math.min(0.05, (now - lastTime) / 1000));
      lastTime = now;

      if (!connectedRef.current) {
        const snap = simRef.current.step(dt);
        if (snap.calibrationJustCompleted) {
          calibrationDonePulseRef.current += 1;
          telemetryRef.current = snap.telemetry;
          setTelemetry(snap.telemetry);
        }
        prevCalibratingRef.current = snap.telemetry.calibrating;
        telemetryRef.current = snap.telemetry;

        if (now - lastProofSampleMsRef.current >= 40) {
          lastProofSampleMsRef.current = now;
          pushProofSample(snap.telemetry, snap.p95LatencyMs);
        }
      }

      if (now - lastPublish >= UI_PUBLISH_INTERVAL_MS) {
        lastPublish = now;
        setTelemetry(telemetryRef.current);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [pushProofSample]);

  const sendCommand = useCallback((cmd: PingCommand): boolean => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify(cmd));
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }, []);

  const publishNow = useCallback(() => {
    const next = simRef.current.getState();
    telemetryRef.current = next;
    setTelemetry(next);
  }, []);

  const setGesture = useCallback(
    (gesture: PingGesture) => {
      simRef.current.setGesture(gesture);
      if (!connectedRef.current) publishNow();
    },
    [publishNow],
  );

  const setPresence = useCallback(
    (presence: PresenceState) => {
      simRef.current.setPresence(presence);
      if (!connectedRef.current) publishNow();
    },
    [publishNow],
  );

  const toggleAbsentSeated = useCallback(() => {
    simRef.current.toggleAbsentSeated();
    if (!connectedRef.current) publishNow();
  }, [publishNow]);

  const setHandDepth = useCallback(
    (cm: number | null) => {
      simRef.current.setHandDepth(cm);
      if (!connectedRef.current) publishNow();
    },
    [publishNow],
  );

  const setBreathingBpm = useCallback(
    (bpm: number) => {
      simRef.current.setBreathingBpm(bpm);
      if (!connectedRef.current) publishNow();
    },
    [publishNow],
  );

  const startCalibration = useCallback(() => {
    const sent = sendCommand({
      type: 'calibrate_room',
      durationSec: CALIBRATION_DURATION_SEC,
    });
    if (!sent) {
      simRef.current.startCalibration();
      publishNow();
    }
  }, [publishNow, sendCommand]);

  const setEnvironmentMode = useCallback(
    (mode: EnvironmentMode) => {
      simRef.current.setEnvironmentMode(mode);
      const sent = sendCommand({ type: 'set_environment', mode });
      if (!sent) {
        publishNow();
      } else {
        telemetryRef.current = { ...telemetryRef.current, environmentMode: mode };
        setTelemetry(telemetryRef.current);
      }
    },
    [publishNow, sendCommand],
  );

  const setClassifierMode = useCallback(
    (mode: ClassifierMode) => {
      if (mode === 'onnx' && !telemetryRef.current.onnxAvailable) return;
      simRef.current.setClassifierMode(mode);
      const sent = sendCommand({ type: 'set_classifier', mode });
      if (!sent) {
        publishNow();
      } else {
        telemetryRef.current = { ...telemetryRef.current, classifierMode: mode };
        setTelemetry(telemetryRef.current);
      }
    },
    [publishNow, sendCommand],
  );

  const resetAdaptation = useCallback(() => {
    simRef.current.resetAdaptation();
    const sent = sendCommand({ type: 'reset_adaptation' });
    if (!sent) {
      publishNow();
    } else {
      telemetryRef.current = { ...telemetryRef.current, adaptedShotCount: 0 };
      setTelemetry(telemetryRef.current);
    }
  }, [publishNow, sendCommand]);

  const reconnect = useCallback(() => {
    reconnectAttemptsRef.current = 0;
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    connectWebSocket();
  }, [connectWebSocket]);

  return {
    telemetry,
    telemetryRef,
    proofRef,
    calibrationDonePulseRef,
    wsUrl: wsConfigRef.current.url,
    connected: telemetry.connected,
    setGesture,
    setPresence,
    toggleAbsentSeated,
    setHandDepth,
    setBreathingBpm,
    setEnvironmentMode,
    setClassifierMode,
    resetAdaptation,
    startCalibration,
    reconnect,
  };
}
