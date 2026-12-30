import { useCallback, useEffect, useRef, useState } from 'react';
import {
  STUDIO_TARGET_CUES,
  computeFrameMetrics,
  evaluateRep,
  type DistanceZone,
  type HandLandmark,
  type LandmarkFrame,
  type StudioTargetKey,
} from './gestureCoach';
import { generateSyntheticRep } from './mockLandmarks';
import './studio.css';

interface HealthInfo {
  status: string;
  mode: string;
  calibrated: boolean;
  activeEnvironment: string;
  leftSnrDb: number;
  rightSnrDb: number;
}

interface ReadinessRow {
  gesture: string;
  f1: number;
  count: number;
  status: 'ready' | 'amber' | 'needs_more';
  topConfusion: string;
}

interface ReadinessReport {
  overallMacroF1: number;
  loroMacroF1: number | null;
  hardNegIdleFpr: number;
  clipCount: number;
  rooms: string[];
  engineVersion: string;
  timestamp: string;
  perClass: ReadinessRow[];
}

interface DatasetStats {
  room: string;
  engineVersion: string;
  counts: Record<StudioTargetKey, number>;
  totalClips: number;
  roomsPresent: string[];
  minPerClass: number;
  recommendedPerClass: number;
  readyToTrain: boolean;
  canUndo: boolean;
  readiness: ReadinessReport | null;
}

interface RetrainStatus {
  status: 'idle' | 'running' | 'done' | 'error';
  stage: string;
  elapsedSec: number;
  logs: string[];
  error: string | null;
  readiness: ReadinessReport | null;
}

const STUDIO_KEYS: readonly StudioTargetKey[] = [
  'idle',
  'hard_negative',
  'wave',
  'push',
  'pull',
  'hold',
  'double_tap',
  'orbit',
  'swipe',
];

const STUDIO_LABELS: Record<StudioTargetKey, string> = {
  idle: 'Idle',
  hard_negative: 'Hard Neg',
  wave: 'Wave',
  push: 'Push',
  pull: 'Pull',
  hold: 'Hold',
  double_tap: 'Double Tap',
  orbit: 'Orbit',
  swipe: 'Swipe',
};

const HARD_NEG_PROMPTS = [
  'talking loudly',
  'clapping hands',
  'desk knocks',
  'keyboard typing',
  'chair shifting',
];

const HAND_CONNECTIONS: readonly [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function resolveBackendBase(): string {
  const params = new URLSearchParams(window.location.search);
  const wsParam = params.get('ws');
  if (wsParam) {
    try {
      const u = new URL(wsParam);
      const proto = u.protocol === 'wss:' ? 'https:' : 'http:';
      return `${proto}//${u.host}`;
    } catch {
      // fall through
    }
  }
  return 'http://127.0.0.1:8000';
}

function keyToLabelAndSub(key: StudioTargetKey): { label: string; sublabel: string } {
  if (key === 'hard_negative') return { label: 'idle', sublabel: 'hard_negative' };
  return { label: key, sublabel: key };
}

function zoneLabel(z: DistanceZone): string {
  if (z === 'sweet_spot') return 'Sweet Spot ✓';
  if (z === 'too_close') return 'Too Close';
  if (z === 'too_far') return 'Too Far';
  return 'No Hand';
}

export default function TrainingStudio() {
  const params = new URLSearchParams(window.location.search);
  const mockMode = params.get('studio_mock') === '1';
  const apiBase = useRef<string>(resolveBackendBase()).current;

  const [room, setRoom] = useState('room_viva');
  const [user, setUser] = useState('bala');
  const [repsPerClass, setRepsPerClass] = useState(15);
  const [sessionMode, setSessionMode] = useState<'all' | 'single' | 'weak'>('all');
  const [singleTarget, setSingleTarget] = useState<StudioTargetKey>('wave');
  const [cameraOff, setCameraOff] = useState(mockMode);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [modelReady, setModelReady] = useState(mockMode);

  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [retrain, setRetrain] = useState<RetrainStatus>({
    status: 'idle',
    stage: 'Idle',
    elapsedSec: 0,
    logs: [],
    error: null,
    readiness: null,
  });

  const [sessionRunning, setSessionRunning] = useState(false);
  const [currentTarget, setCurrentTarget] = useState<StudioTargetKey>('wave');
  const [phase, setPhase] = useState<'idle' | 'ready' | 'capture' | 'saved' | 'rejected'>('idle');
  const [bannerText, setBannerText] = useState('Ready to record verified ultrasonic clips.');
  const [bannerSub, setBannerSub] = useState('Select room & reps, then click Start Session.');
  const [liveZone, setLiveZone] = useState<DistanceZone>('none');
  const [syncMessage, setSyncMessage] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<{
    detectForVideo: (video: HTMLVideoElement, tsMs: number) => { landmarks: HandLandmark[][] };
    close?: () => void;
  } | null>(null);
  const trailRef = useRef<{ x: number; y: number }[]>([]);
  const repFramesRef = useRef<LandmarkFrame[]>([]);
  const capturingRef = useRef(false);
  const lastLandmarksRef = useRef<HandLandmark[] | null>(null);

  const stopCamera = useCallback(() => {
    const s = streamRef.current;
    if (s) {
      s.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshHealthAndStats = useCallback(async () => {
    try {
      const [hRes, sRes, rRes] = await Promise.all([
        fetch(`${apiBase}/health`),
        fetch(`${apiBase}/api/studio/dataset-stats?room=${encodeURIComponent(room)}&engine=phase6_100hz`),
        fetch(`${apiBase}/api/studio/retrain-status`),
      ]);
      if (hRes.ok) setHealth((await hRes.json()) as HealthInfo);
      if (sRes.ok) setStats((await sRes.json()) as DatasetStats);
      if (rRes.ok) setRetrain((await rRes.json()) as RetrainStatus);
    } catch {
      // Backend may be starting up
    }
  }, [apiBase, room]);

  useEffect(() => {
    void refreshHealthAndStats();
    const id = window.setInterval(() => {
      void refreshHealthAndStats();
    }, 1500);
    return () => window.clearInterval(id);
  }, [refreshHealthAndStats]);

  // Camera + MediaPipe HandLandmarker lifecycle (STRICTLY inside TrainingStudio, never mounted at /)
  useEffect(() => {
    if (mockMode || cameraOff) {
      stopCamera();
      setLiveZone('none');
      return;
    }
    let cancelled = false;
    let rafId = 0;

    const boot = async () => {
      try {
        setCameraError(null);
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: 'user' },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        const mp = await import('@mediapipe/tasks-vision');
        const vision = await mp.FilesetResolver.forVisionTasks('/mediapipe/wasm');
        const hl = await mp.HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 1,
        });
        if (cancelled) {
          hl.close();
          return;
        }
        landmarkerRef.current = hl;
        setModelReady(true);

        const drawLoop = () => {
          if (cancelled) return;
          const v = videoRef.current;
          const c = canvasRef.current;
          if (v && c && v.readyState >= 2) {
            const nowMs = performance.now();
            const res = hl.detectForVideo(v, nowMs);
            const lm = res.landmarks?.[0] ?? null;
            lastLandmarksRef.current = lm;
            const metrics = computeFrameMetrics(lm);
            setLiveZone(metrics.zone);
            if (capturingRef.current) {
              repFramesRef.current.push({ tsMs: nowMs, landmarks: lm });
            }

            if (metrics.handPresent) {
              trailRef.current.push({ x: 1 - metrics.palmX, y: metrics.palmY });
              if (trailRef.current.length > 26) trailRef.current.shift();
            } else if (trailRef.current.length > 0) {
              trailRef.current.shift();
            }

            const ctx = c.getContext('2d');
            if (ctx) {
              const w = c.width;
              const h = c.height;
              ctx.clearRect(0, 0, w, h);

              // Subtle sweet-spot guide frame (20–40 cm)
              ctx.strokeStyle =
                metrics.zone === 'sweet_spot'
                  ? 'rgba(74, 222, 128, 0.72)'
                  : 'rgba(255, 255, 255, 0.28)';
              ctx.lineWidth = 1.5;
              ctx.setLineDash([6, 6]);
              ctx.strokeRect(w * 0.28, h * 0.16, w * 0.44, h * 0.68);
              ctx.setLineDash([]);

              // Motion trail
              if (trailRef.current.length > 1) {
                ctx.beginPath();
                ctx.strokeStyle = 'rgba(96, 165, 250, 0.85)';
                ctx.lineWidth = 2.5;
                trailRef.current.forEach((p, idx) => {
                  if (idx === 0) ctx.moveTo(p.x * w, p.y * h);
                  else ctx.lineTo(p.x * w, p.y * h);
                });
                ctx.stroke();
              }

              // 21-point hand skeleton (mirrored to match video)
              if (lm) {
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.90)';
                ctx.lineWidth = 2;
                for (const [a, b] of HAND_CONNECTIONS) {
                  const pa = lm[a];
                  const pb = lm[b];
                  if (!pa || !pb) continue;
                  ctx.beginPath();
                  ctx.moveTo((1 - pa.x) * w, pa.y * h);
                  ctx.lineTo((1 - pb.x) * w, pb.y * h);
                  ctx.stroke();
                }
                ctx.fillStyle = '#FFD23F';
                for (const pt of lm) {
                  ctx.beginPath();
                  ctx.arc((1 - pt.x) * w, pt.y * h, 3.2, 0, Math.PI * 2);
                  ctx.fill();
                }
              }
            }
          }
          rafId = window.requestAnimationFrame(drawLoop);
        };
        rafId = window.requestAnimationFrame(drawLoop);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Webcam or MediaPipe unavailable';
        setCameraError(`${msg} — use Camera Off (Manual Pace) to continue.`);
        setModelReady(false);
      }
    };

    void boot();
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
      landmarkerRef.current?.close?.();
      landmarkerRef.current = null;
      stopCamera();
    };
  }, [cameraOff, mockMode, stopCamera]);

  const saveVerifiedClip = useCallback(
    async (
      target: StudioTargetKey,
      peakOffsetMs: number,
      visionScore: number,
      handScale: number,
      visionVerified: boolean,
    ) => {
      const { label, sublabel } = keyToLabelAndSub(target);
      const res = await fetch(`${apiBase}/api/studio/save-clip`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room,
          user,
          label,
          sublabel,
          peakOffsetMs,
          durationMs: 1600,
          visionScore,
          visionHandScale: handScale,
          visionVerified,
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.saved) {
        setPhase('rejected');
        setBannerText(`Acoustic check rejected · ${STUDIO_LABELS[target]}`);
        setBannerSub(String(data.error || 'Try again'));
        return false;
      }
      setPhase('saved');
      setBannerText(`Verified & Saved ✓ · ${STUDIO_LABELS[target]}`);
      setBannerSub(
        `Peak ${Number(data.peakRatio || 0).toFixed(1)}× · L ${data.leftSnrDb} dB / R ${data.rightSnrDb} dB`,
      );
      await refreshHealthAndStats();
      return true;
    },
    [apiBase, refreshHealthAndStats, room, user],
  );

  // Trigger a single rep evaluation (used by Auto-Session and deterministic mock QA buttons)
  const runSingleCapture = useCallback(
    async (target: StudioTargetKey, forcedFrames?: LandmarkFrame[]) => {
      setCurrentTarget(target);
      setPhase('capture');
      const hnTip =
        target === 'hard_negative'
          ? ` (${HARD_NEG_PROMPTS[Math.floor(Math.random() * HARD_NEG_PROMPTS.length)]})`
          : '';
      setBannerText(`Perform ${STUDIO_LABELS[target].toUpperCase()}${hnTip}`);
      setBannerSub(STUDIO_TARGET_CUES[target]);

      let frames: LandmarkFrame[];
      if (forcedFrames) {
        frames = forcedFrames;
      } else if (cameraOff || mockMode) {
        await new Promise((r) => setTimeout(r, 1500));
        frames = mockMode ? generateSyntheticRep(target, 1500, 32, false) : [];
      } else {
        repFramesRef.current = [];
        capturingRef.current = true;
        await new Promise((r) => setTimeout(r, 1600));
        capturingRef.current = false;
        frames = repFramesRef.current.slice();
      }

      if (cameraOff && !mockMode && !forcedFrames) {
        await saveVerifiedClip(target, 0, 1.0, 0.2, false);
        return;
      }
      const verdict = evaluateRep(target, frames);
      if (!verdict.valid) {
        setPhase('rejected');
        setBannerText(`Rejected: ${STUDIO_LABELS[target]}`);
        setBannerSub(verdict.cue);
        return;
      }
      await saveVerifiedClip(
        target,
        verdict.peakOffsetMs,
        verdict.score,
        verdict.metrics.maxHandScale,
        true,
      );
    },
    [cameraOff, mockMode, saveVerifiedClip],
  );

  // Simple guided Auto-Session loop
  useEffect(() => {
    if (!sessionRunning) return;
    let active = true;
    const runLoop = async () => {
      let targets: StudioTargetKey[] = [];
      if (sessionMode === 'single') {
        targets = [singleTarget];
      } else if (sessionMode === 'weak' && stats?.readiness) {
        targets = stats.readiness.perClass
          .filter((r) => r.status !== 'ready')
          .map((r) => r.gesture as StudioTargetKey);
      } else {
        targets = [...STUDIO_KEYS];
      }
      if (targets.length === 0) targets = [...STUDIO_KEYS];

      for (const tgt of targets) {
        if (!active) break;
        const needed = repsPerClass;
        for (let r = 0; r < needed; r++) {
          if (!active) break;
          setCurrentTarget(tgt);
          setPhase('ready');
          setBannerText(`${STUDIO_LABELS[tgt]} · Rep ${r + 1}/${needed} — Get Ready`);
          setBannerSub(STUDIO_TARGET_CUES[tgt]);
          await new Promise((res) => setTimeout(res, 950));
          if (!active) break;
          await runSingleCapture(tgt);
          await new Promise((res) => setTimeout(res, 750));
        }
      }
      if (active) setSessionRunning(false);
    };
    void runLoop();
    return () => {
      active = false;
      capturingRef.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionRunning]);

  const handleUndo = useCallback(async () => {
    const res = await fetch(
      `${apiBase}/api/studio/last-clip?room=${encodeURIComponent(room)}`,
      { method: 'DELETE' },
    );
    if (res.ok) {
      setBannerText('Undid last saved clip.');
      setBannerSub('Counts updated.');
      setPhase('idle');
      await refreshHealthAndStats();
    }
  }, [apiBase, refreshHealthAndStats, room]);

  const handleRetrain = useCallback(async () => {
    const res = await fetch(`${apiBase}/api/studio/retrain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ engineVersion: 'phase6_100hz', roomFilter: null }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setBannerText('Retrain could not start');
      setBannerSub(String(err.error || 'Need >= 6 clips/class first'));
    }
    await refreshHealthAndStats();
  }, [apiBase, refreshHealthAndStats]);

  const handleSyncRoomLock = useCallback(async () => {
    const res = await fetch(`${apiBase}/api/studio/sync-room-lock`, { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    setSyncMessage(data.synced ? 'Synced to Live Viva Lock ✓' : 'Sync failed');
    window.setTimeout(() => setSyncMessage(null), 2600);
  }, [apiBase]);

  const handleExitToDemo = useCallback(() => {
    stopCamera();
    window.location.href = '/';
  }, [stopCamera]);

  const readinessMap = new Map<string, ReadinessRow>();
  const activeReadiness = retrain.readiness || stats?.readiness || null;
  if (activeReadiness) {
    for (const row of activeReadiness.perClass) {
      readinessMap.set(row.gesture, row);
    }
  }

  return (
    <div className="studio-shell">
      <header className="studio-header">
        <div className="studio-brand">
          <span className="studio-title">Ping · Training Studio</span>
          <span className="studio-badge">Teacher-Student (Offline)</span>
        </div>
        <div className="studio-header-right">
          <div className="studio-health-pill" aria-label="Live sonar health">
            <span
              className={`studio-dot ${health ? (health.calibrated ? 'is-live' : 'is-cal') : ''}`}
            />
            <span>
              {health
                ? `L ${health.leftSnrDb.toFixed(0)} dB / R ${health.rightSnrDb.toFixed(0)} dB · ${health.activeEnvironment.toUpperCase()}`
                : 'Backend Offline'}
            </span>
          </div>
          <button
            type="button"
            className="studio-btn studio-btn-primary"
            onClick={handleExitToDemo}
          >
            Open Camera-Free Demo →
          </button>
        </div>
      </header>

      <main className="studio-grid">
        {/* Left Column: Live Vision Coach Stage */}
        <section className="studio-card" aria-label="Vision Coach Stage">
          <div className="coach-stage">
            {!cameraOff && !mockMode && (
              <video ref={videoRef} className="coach-video" playsInline muted />
            )}
            <canvas ref={canvasRef} width={640} height={400} className="coach-canvas" />
            <div className="coach-overlay-top">
              <span className="coach-pill">
                {mockMode
                  ? 'Synthetic Landmark Feed (QA)'
                  : cameraOff
                    ? 'Camera Off · Manual Pace'
                    : modelReady
                      ? '21-pt Hand Coach Active'
                      : 'Loading Vision Coach…'}
              </span>
              <span
                className={`coach-pill ${
                  liveZone === 'sweet_spot'
                    ? 'is-sweet'
                    : liveZone === 'too_close' || liveZone === 'too_far'
                      ? 'is-warn'
                      : ''
                }`}
              >
                {mockMode ? 'Sweet Spot ✓' : zoneLabel(liveZone)}
              </span>
            </div>
          </div>

          <div
            className={`coach-banner ${
              phase === 'saved' ? 'is-ok' : phase === 'rejected' ? 'is-err' : ''
            }`}
            aria-label="Coaching feedback banner"
          >
            <div>
              <div className="coach-banner-main">{bannerText}</div>
              <div className="coach-banner-sub">{bannerSub}</div>
            </div>
            <button
              type="button"
              className="studio-btn"
              onClick={() => setCameraOff((v) => !v)}
              disabled={mockMode}
            >
              {cameraOff ? 'Enable Camera' : 'Camera Off (Manual Pace)'}
            </button>
          </div>

          {cameraError && <div className="studio-muted">{cameraError}</div>}

          <div className="studio-controls-row">
            <button
              type="button"
              className="studio-btn studio-btn-primary"
              onClick={() => setSessionRunning((r) => !r)}
            >
              {sessionRunning ? 'Pause Session' : 'Start Session'}
            </button>
            <button
              type="button"
              className="studio-btn"
              onClick={() => void runSingleCapture(singleTarget)}
              disabled={sessionRunning}
            >
              Capture 1 {STUDIO_LABELS[singleTarget]}
            </button>
            {mockMode && (
              <>
                <button
                  type="button"
                  className="studio-btn"
                  onClick={() =>
                    void runSingleCapture('wave', generateSyntheticRep('wave', 1500, 32, false))
                  }
                >
                  Sim Valid Wave
                </button>
                <button
                  type="button"
                  className="studio-btn"
                  onClick={() =>
                    void runSingleCapture('wave', generateSyntheticRep('wave', 1500, 32, true))
                  }
                >
                  Sim Bad Wave
                </button>
              </>
            )}
            <button
              type="button"
              className="studio-btn"
              onClick={() => void handleUndo()}
              disabled={!stats?.canUndo && (stats?.totalClips ?? 0) === 0}
            >
              Undo Last
            </button>
          </div>
        </section>

        {/* Right Column: Dataset Progress, Retrain & Readiness Scorecard */}
        <section className="studio-card" aria-label="Dataset and Retrain Controls">
          <div className="studio-controls-row">
            <label className="studio-field" style={{ flex: 1 }}>
              Room
              <input
                type="text"
                className="studio-input"
                value={room}
                onChange={(e) => setRoom(e.target.value)}
              />
            </label>
            <label className="studio-field" style={{ width: 92 }}>
              User
              <input
                type="text"
                className="studio-input"
                value={user}
                onChange={(e) => setUser(e.target.value)}
              />
            </label>
            <label className="studio-field" style={{ width: 76 }}>
              Reps
              <select
                className="studio-select"
                value={repsPerClass}
                onChange={(e) => setRepsPerClass(Number(e.target.value))}
              >
                <option value={10}>10</option>
                <option value={15}>15</option>
                <option value={20}>20</option>
              </select>
            </label>
          </div>

          <div className="studio-controls-row">
            <label className="studio-field" style={{ flex: 1 }}>
              Mode
              <select
                className="studio-select"
                value={sessionMode}
                onChange={(e) => setSessionMode(e.target.value as 'all' | 'single' | 'weak')}
              >
                <option value="all">All 8 + Hard Negatives</option>
                <option value="single">Single Gesture</option>
                <option value="weak">Top Up Weak Only</option>
              </select>
            </label>
            <label className="studio-field" style={{ flex: 1 }}>
              Single Target
              <select
                className="studio-select"
                value={singleTarget}
                onChange={(e) => setSingleTarget(e.target.value as StudioTargetKey)}
              >
                {STUDIO_KEYS.map((k) => (
                  <option key={k} value={k}>
                    {STUDIO_LABELS[k]}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="studio-section-title">
            <span>Phase 6.7 Clips (phase6_100hz)</span>
            <span>{stats?.totalClips ?? 0} verified</span>
          </div>

          <div className="progress-grid" aria-label="Per-class clip progress">
            {STUDIO_KEYS.map((k) => {
              const count = stats?.counts[k] ?? 0;
              const pct = Math.min(100, (count / repsPerClass) * 100);
              const rRow = readinessMap.get(k === 'hard_negative' ? 'idle' : k);
              return (
                <div
                  key={k}
                  className={`progress-cell ${currentTarget === k && sessionRunning ? 'is-target' : ''}`}
                >
                  <div className="progress-cell-top">
                    <span>{STUDIO_LABELS[k]}</span>
                    {rRow && (
                      <span className={`readiness-chip ${rRow.status}`}>
                        {Math.round(rRow.f1 * 100)}%
                      </span>
                    )}
                  </div>
                  <div className="progress-cell-count">
                    {count}/{repsPerClass}
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className={`progress-bar-fill ${count >= repsPerClass ? 'is-ready' : ''}`}
                      style={{ width: `${pct.toFixed(0)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="retrain-box" aria-label="Retrain and Readiness Scorecard">
            <div className="studio-section-title">
              <span>M4 MPS Retrain · Readiness Scorecard</span>
              <span>{retrain.status === 'running' ? `${retrain.elapsedSec.toFixed(0)}s` : retrain.stage}</span>
            </div>
            <div className="studio-controls-row">
              <button
                type="button"
                className="studio-btn studio-btn-accent"
                disabled={retrain.status === 'running'}
                onClick={() => void handleRetrain()}
              >
                {retrain.status === 'running' ? 'Training…' : 'Train Model (M4 MPS)'}
              </button>
              <button
                type="button"
                className="studio-btn"
                onClick={() => void handleSyncRoomLock()}
              >
                {syncMessage || 'Sync to Live Viva Lock'}
              </button>
            </div>

            {activeReadiness ? (
              <div className="scorecard-kpis">
                <div className="scorecard-kpi">
                  <div className="scorecard-kpi-label">5-Fold F1</div>
                  <div className="scorecard-kpi-val">
                    {(activeReadiness.overallMacroF1 * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="scorecard-kpi">
                  <div className="scorecard-kpi-label">HN Idle FPR</div>
                  <div className="scorecard-kpi-val">
                    {activeReadiness.hardNegIdleFpr.toFixed(1)}%
                  </div>
                </div>
                <div className="scorecard-kpi">
                  <div className="scorecard-kpi-label">Clips</div>
                  <div className="scorecard-kpi-val">{activeReadiness.clipCount}</div>
                </div>
              </div>
            ) : (
              <div className="studio-muted">
                Record ≥ 6 reps/class (15 recommended), then run M4 MPS Retrain to populate the scorecard.
              </div>
            )}

            {retrain.logs.length > 0 && (
              <div className="retrain-log">{retrain.logs.slice(-6).join('\n')}</div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
