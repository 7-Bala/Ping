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
  calibratedEnvTier?: 'quiet' | 'balanced' | 'loud';
  calibratedNoiseDb?: number;
}

interface RoomNoiseStatus {
  envTier: 'quiet' | 'balanced' | 'loud';
  baselineDb: number;
  currentDb: number;
  deltaDb: number;
  thresholdDb: number;
  settled: boolean;
  noiseGated: boolean;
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
  envTierCounts?: Record<string, number>;
  userCounts?: Record<string, number>;
  perTierIdleFpr?: Record<string, number>;
  perClass: ReadinessRow[];
}

interface DatasetStats {
  room: string;
  user?: string;
  engineVersion: string;
  counts: Record<StudioTargetKey, number>;
  totalClips: number;
  envTierCounts?: Record<string, number>;
  userCounts?: Record<string, number>;
  calibratedEnvTier?: 'quiet' | 'balanced' | 'loud';
  calibratedNoiseDb?: number;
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

interface StudioPrefs {
  room: string;
  user: string;
  repsPerClass: number;
  sessionMode: 'all' | 'single' | 'weak';
  autoSalvage: boolean;
}

interface SaveOutcome {
  ok: boolean;
  disturbance?: boolean;
  deltaDb?: number;
  detail?: string;
}

const PREFS_KEY = 'ping.studio.prefs.v1';
const AUTO_SALVAGE_COOLDOWN_MS = 4000;
const SETTLE_POLL_MS = 400;
const MAX_DISTURBANCE_RETRIES = 4;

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

function loadStudioPrefs(): StudioPrefs {
  const defaults: StudioPrefs = {
    room: 'room_viva',
    user: 'bala',
    repsPerClass: 15,
    sessionMode: 'all',
    autoSalvage: true,
  };
  if (typeof window === 'undefined') return defaults;
  try {
    const raw = window.localStorage.getItem(PREFS_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<StudioPrefs>;
    const reps = parsed.repsPerClass === 10 || parsed.repsPerClass === 15 || parsed.repsPerClass === 20
      ? parsed.repsPerClass
      : defaults.repsPerClass;
    const mode = parsed.sessionMode === 'all' || parsed.sessionMode === 'single' || parsed.sessionMode === 'weak'
      ? parsed.sessionMode
      : defaults.sessionMode;
    return {
      room: typeof parsed.room === 'string' && parsed.room.trim() ? parsed.room : defaults.room,
      user: typeof parsed.user === 'string' && parsed.user.trim() ? parsed.user : defaults.user,
      repsPerClass: reps,
      sessionMode: mode,
      autoSalvage: typeof parsed.autoSalvage === 'boolean' ? parsed.autoSalvage : defaults.autoSalvage,
    };
  } catch {
    return defaults;
  }
}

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

function formatTierName(tier: 'quiet' | 'balanced' | 'loud'): string {
  if (tier === 'quiet') return 'Quiet';
  if (tier === 'loud') return 'Loud';
  return 'Balanced';
}

function formatDeltaDb(delta: number): string {
  const rounded = delta.toFixed(1);
  return delta >= 0 ? `+${rounded}` : rounded;
}

export default function TrainingStudio() {
  const params = new URLSearchParams(window.location.search);
  const mockMode = params.get('studio_mock') === '1';
  const apiBase = useRef<string>(resolveBackendBase()).current;
  const initialPrefs = useRef<StudioPrefs>(loadStudioPrefs()).current;

  const [room, setRoom] = useState(initialPrefs.room);
  const [user, setUser] = useState(initialPrefs.user);
  const [repsPerClass, setRepsPerClass] = useState(initialPrefs.repsPerClass);
  const [sessionMode, setSessionMode] = useState<'all' | 'single' | 'weak'>(initialPrefs.sessionMode);
  const [autoSalvage, setAutoSalvage] = useState(initialPrefs.autoSalvage);
  const [singleTarget, setSingleTarget] = useState<StudioTargetKey>('wave');
  const [cameraOff, setCameraOff] = useState(mockMode);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [modelReady, setModelReady] = useState(mockMode);

  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [roomNoise, setRoomNoise] = useState<RoomNoiseStatus | null>(null);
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
  const [phase, setPhase] = useState<'idle' | 'ready' | 'capture' | 'saved' | 'rejected' | 'waiting'>('idle');
  const [bannerText, setBannerText] = useState('Ready to record verified ultrasonic clips.');
  const [bannerSub, setBannerSub] = useState('Select room, user & reps, then click Start Session.');
  const [liveZone, setLiveZone] = useState<DistanceZone>('none');
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [salvageNote, setSalvageNote] = useState<string | null>(null);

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
  const mountedRef = useRef(true);
  const sessionActiveRef = useRef(false);
  const liveZoneRef = useRef<DistanceZone>('none');
  const phaseRef = useRef(phase);
  const statsRef = useRef<DatasetStats | null>(null);
  const lastAutoSalvageMsRef = useRef(0);
  const mountedAtRef = useRef(Date.now());

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    liveZoneRef.current = liveZone;
  }, [liveZone]);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    statsRef.current = stats;
  }, [stats]);

  useEffect(() => {
    try {
      const payload: StudioPrefs = { room, user, repsPerClass, sessionMode, autoSalvage };
      window.localStorage.setItem(PREFS_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }, [room, user, repsPerClass, sessionMode, autoSalvage]);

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

  const fetchDatasetStats = useCallback(async (): Promise<DatasetStats | null> => {
    try {
      const sRes = await fetch(
        `${apiBase}/api/studio/dataset-stats?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}&engine=phase6_100hz`,
      );
      if (!sRes.ok) return null;
      const data = (await sRes.json()) as DatasetStats;
      if (mountedRef.current) setStats(data);
      return data;
    } catch {
      return null;
    }
  }, [apiBase, room, user]);

  const refreshHealthAndStats = useCallback(async () => {
    try {
      const [hRes, sRes, rRes, nRes] = await Promise.all([
        fetch(`${apiBase}/health`),
        fetch(
          `${apiBase}/api/studio/dataset-stats?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}&engine=phase6_100hz`,
        ),
        fetch(`${apiBase}/api/studio/retrain-status`),
        fetch(`${apiBase}/api/studio/room-noise-status`),
      ]);
      if (!mountedRef.current) return;
      if (hRes.ok) setHealth((await hRes.json()) as HealthInfo);
      if (sRes.ok) setStats((await sRes.json()) as DatasetStats);
      if (rRes.ok) setRetrain((await rRes.json()) as RetrainStatus);
      if (nRes.ok) setRoomNoise((await nRes.json()) as RoomNoiseStatus);
    } catch {
      // Backend may be starting up
    }
  }, [apiBase, room, user]);

  useEffect(() => {
    void refreshHealthAndStats();
    const id = window.setInterval(() => {
      void refreshHealthAndStats();
    }, 1500);
    return () => window.clearInterval(id);
  }, [refreshHealthAndStats]);

  // Auto-salvage genuine hostel noise spikes into hard_negative during idle gaps (no hand, 4s cooldown)
  useEffect(() => {
    if (!autoSalvage || !roomNoise || !health?.calibrated) return;
    const isDisturbed = roomNoise.noiseGated || roomNoise.deltaDb > roomNoise.thresholdDb;
    if (!isDisturbed) return;
    if (capturingRef.current || phaseRef.current === 'capture') return;
    if (!cameraOff && !mockMode && liveZoneRef.current !== 'none') return;
    const currentHn = statsRef.current?.counts.hard_negative ?? 0;
    if (currentHn >= repsPerClass) return;
    const nowMs = Date.now();
    if (nowMs - mountedAtRef.current < 2500) return;
    if (nowMs - lastAutoSalvageMsRef.current < AUTO_SALVAGE_COOLDOWN_MS) return;
    lastAutoSalvageMsRef.current = nowMs;

    void (async () => {
      try {
        const res = await fetch(`${apiBase}/api/studio/save-clip`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            room,
            user,
            label: 'idle',
            sublabel: 'hard_negative',
            isAutoHardNeg: true,
            peakOffsetMs: 0,
            durationMs: 1600,
            visionScore: 1.0,
            visionHandScale: 0,
            visionVerified: !cameraOff,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.saved && mountedRef.current) {
          setSalvageNote(`Salvaged hostel noise → hard_negative (${data.counts?.hard_negative ?? currentHn + 1}/${repsPerClass})`);
          window.setTimeout(() => {
            if (mountedRef.current) setSalvageNote(null);
          }, 3000);
          await refreshHealthAndStats();
        }
      } catch {
        // Ignore transient network errors
      }
    })();
  }, [apiBase, autoSalvage, cameraOff, health?.calibrated, mockMode, refreshHealthAndStats, repsPerClass, room, roomNoise, user]);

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

              ctx.strokeStyle =
                metrics.zone === 'sweet_spot'
                  ? 'rgba(74, 222, 128, 0.72)'
                  : 'rgba(255, 255, 255, 0.28)';
              ctx.lineWidth = 1.5;
              ctx.setLineDash([6, 6]);
              ctx.strokeRect(w * 0.28, h * 0.16, w * 0.44, h * 0.68);
              ctx.setLineDash([]);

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

  const waitForRoomSettle = useCallback(async (maxWaitMs = 15000): Promise<boolean> => {
    const start = Date.now();
    while (mountedRef.current && Date.now() - start < maxWaitMs) {
      try {
        const res = await fetch(`${apiBase}/api/studio/room-noise-status`);
        if (res.ok) {
          const st = (await res.json()) as RoomNoiseStatus;
          if (mountedRef.current) setRoomNoise(st);
          if (st.settled) {
            return true;
          }
        }
      } catch {
        // Retry poll
      }
      await new Promise((r) => setTimeout(r, SETTLE_POLL_MS));
    }
    return false;
  }, [apiBase]);

  const saveVerifiedClip = useCallback(
    async (
      target: StudioTargetKey,
      peakOffsetMs: number,
      visionScore: number,
      handScale: number,
      visionVerified: boolean,
    ): Promise<SaveOutcome> => {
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
      if (res.ok && data.saved === false && data.reason === 'disturbance') {
        const deltaDb = Number(data.noiseDeltaDb ?? 0);
        return {
          ok: false,
          disturbance: true,
          deltaDb,
          detail: String(data.detail || 'Background noise spike'),
        };
      }
      if (!res.ok || !data.saved) {
        setPhase('rejected');
        setBannerText(`Acoustic check rejected · ${STUDIO_LABELS[target]}`);
        setBannerSub(String(data.error || 'Try again'));
        return { ok: false, disturbance: false };
      }
      setPhase('saved');
      setBannerText(`Verified & Saved ✓ · ${STUDIO_LABELS[target]}`);
      setBannerSub(
        `Tier ${formatTierName(data.envTier || 'balanced')} · Peak ${Number(data.peakRatio || 0).toFixed(1)}× · L ${data.leftSnrDb} / R ${data.rightSnrDb} dB`,
      );
      await refreshHealthAndStats();
      return { ok: true };
    },
    [apiBase, refreshHealthAndStats, room, user],
  );

  // Trigger a single rep evaluation with zero-loss disturbance pause + settle poll + single-rep retry
  const runSingleCapture = useCallback(
    async (target: StudioTargetKey, forcedFrames?: LandmarkFrame[]): Promise<boolean> => {
      for (let attempt = 0; attempt <= MAX_DISTURBANCE_RETRIES; attempt++) {
        if (!mountedRef.current) return false;
        setCurrentTarget(target);

        let frames: LandmarkFrame[];
        if (forcedFrames) {
          frames = forcedFrames;
        } else if (cameraOff || mockMode) {
          setPhase('capture');
          const hnTip =
            target === 'hard_negative'
              ? ` (${HARD_NEG_PROMPTS[Math.floor(Math.random() * HARD_NEG_PROMPTS.length)]})`
              : '';
          setBannerText(`Perform ${STUDIO_LABELS[target].toUpperCase()}${hnTip}`);
          setBannerSub(STUDIO_TARGET_CUES[target]);
          await new Promise((r) => setTimeout(r, 1500));
          frames = mockMode ? generateSyntheticRep(target, 1500, 32, false) : [];
        } else {
          setPhase('capture');
          const hnTip =
            target === 'hard_negative'
              ? ` (${HARD_NEG_PROMPTS[Math.floor(Math.random() * HARD_NEG_PROMPTS.length)]})`
              : '';
          setBannerText(`Perform ${STUDIO_LABELS[target].toUpperCase()}${hnTip}`);
          setBannerSub(STUDIO_TARGET_CUES[target]);
          repFramesRef.current = [];
          capturingRef.current = true;
          await new Promise((r) => setTimeout(r, 1600));
          capturingRef.current = false;
          frames = repFramesRef.current.slice();
        }

        let outcome: SaveOutcome;
        if (cameraOff && !mockMode && !forcedFrames) {
          outcome = await saveVerifiedClip(target, 0, 1.0, 0.2, false);
        } else {
          const verdict = evaluateRep(target, frames);
          if (!verdict.valid) {
            setPhase('rejected');
            setBannerText(`Rejected: ${STUDIO_LABELS[target]}`);
            setBannerSub(verdict.cue);
            return false;
          }
          outcome = await saveVerifiedClip(
            target,
            verdict.peakOffsetMs,
            verdict.score,
            verdict.metrics.maxHandScale,
            true,
          );
        }

        if (outcome.ok) return true;
        if (!outcome.disturbance) return false;

        // Zero-loss single-rep pause: never touch prior saved reps, wait for 1.5s calm air, retry only this rep
        const deltaLabel = formatDeltaDb(outcome.deltaDb ?? 0);
        setPhase('waiting');
        setBannerText(`Noise spike (${deltaLabel} dB) — waiting for room to settle...`);
        setBannerSub(outcome.detail || 'Prior reps kept safe. Auto-retrying this rep when calm.');
        const settled = await waitForRoomSettle(15000);
        if (!settled || !mountedRef.current) return false;
        if (forcedFrames) {
          // Allow ring buffer to flush the burst frames before re-saving this single rep in QA/mock mode
          await new Promise((r) => setTimeout(r, 450));
        }
        setBannerText(`Room calm ✓ — retrying ${STUDIO_LABELS[target]}`);
        setBannerSub('Re-recording only this affected rep.');
      }
      return false;
    },
    [cameraOff, mockMode, saveVerifiedClip, waitForRoomSettle],
  );

  // Per-user Auto-Resume Guided Session loop
  useEffect(() => {
    if (!sessionRunning) {
      sessionActiveRef.current = false;
      return;
    }
    sessionActiveRef.current = true;
    let active = true;
    const runLoop = async () => {
      const freshStats = (await fetchDatasetStats()) || statsRef.current;
      let targets: StudioTargetKey[] = [];
      if (sessionMode === 'single') {
        targets = [singleTarget];
      } else if (sessionMode === 'weak' && freshStats?.readiness) {
        targets = freshStats.readiness.perClass
          .filter((r) => r.status !== 'ready')
          .map((r) => r.gesture as StudioTargetKey);
      } else {
        targets = [...STUDIO_KEYS];
      }
      if (targets.length === 0) targets = [...STUDIO_KEYS];

      for (const tgt of targets) {
        if (!active) break;
        const needed = repsPerClass;
        const alreadySaved = freshStats?.counts[tgt] ?? 0;
        if (alreadySaved >= needed) continue;
        for (let r = alreadySaved; r < needed; r++) {
          if (!active) break;
          setCurrentTarget(tgt);
          setPhase('ready');
          const resumeTag = alreadySaved > 0 && r === alreadySaved ? 'Resuming' : 'Get Ready';
          setBannerText(`${STUDIO_LABELS[tgt]} · Rep ${r + 1}/${needed} — ${resumeTag}`);
          setBannerSub(STUDIO_TARGET_CUES[tgt]);
          await new Promise((res) => setTimeout(res, 950));
          if (!active) break;
          const ok = await runSingleCapture(tgt);
          if (!ok && active) {
            // Brief pause before retrying the same rep slot
            await new Promise((res) => setTimeout(res, 650));
            r -= 1;
          } else {
            await new Promise((res) => setTimeout(res, 750));
          }
        }
      }
      if (active) setSessionRunning(false);
    };
    void runLoop();
    return () => {
      active = false;
      sessionActiveRef.current = false;
      capturingRef.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionRunning]);

  const handleSimNoiseSpike = useCallback(async () => {
    await fetch(`${apiBase}/api/studio/simulate-disturbance`, { method: 'POST' });
    setPhase('waiting');
    setBannerText('Injected simulated noise spike');
    setBannerSub('Click Sim Valid Wave to verify disturbance pause & single-rep retry.');
    await refreshHealthAndStats();
  }, [apiBase, refreshHealthAndStats]);

  const handleUndo = useCallback(async () => {
    const res = await fetch(
      `${apiBase}/api/studio/last-clip?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}`,
      { method: 'DELETE' },
    );
    if (res.ok) {
      setBannerText('Undid last saved clip.');
      setBannerSub(`Updated counts for ${user} in ${room}.`);
      setPhase('idle');
      await refreshHealthAndStats();
    }
  }, [apiBase, refreshHealthAndStats, room, user]);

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

  const envTier = roomNoise?.envTier ?? stats?.calibratedEnvTier ?? health?.calibratedEnvTier ?? 'balanced';
  const envDisturbed = Boolean(roomNoise && (!roomNoise.settled || roomNoise.noiseGated));
  const envPillClass = envDisturbed ? 'is-disturbed' : `is-${envTier}`;
  const envSummary = roomNoise
    ? `${formatTierName(roomNoise.envTier)} · ${roomNoise.currentDb.toFixed(0)} dB (Δ${formatDeltaDb(roomNoise.deltaDb)} dB)`
    : health
      ? `${formatTierName(envTier)} · ${(health.calibratedNoiseDb ?? -60).toFixed(0)} dB`
      : 'Env --';

  const tierCountEntries = stats?.envTierCounts
    ? Object.entries(stats.envTierCounts).filter(([, v]) => v > 0)
    : [];
  const userCountEntries = stats?.userCounts
    ? Object.entries(stats.userCounts).filter(([, v]) => v > 0)
    : [];
  const perTierFprEntries = activeReadiness?.perTierIdleFpr
    ? Object.entries(activeReadiness.perTierIdleFpr)
    : [];

  return (
    <div className="studio-shell">
      <header className="studio-header">
        <div className="studio-brand">
          <span className="studio-title">Ping · Training Studio</span>
          <span className="studio-badge">Teacher-Student (Offline)</span>
        </div>
        <div className="studio-header-right">
          <div className={`studio-env-pill ${envPillClass}`} aria-label="Room acoustic tier">
            <span
              className={`studio-dot ${envDisturbed ? 'is-err' : health ? (health.calibrated ? 'is-live' : 'is-cal') : ''}`}
            />
            <span>{envSummary}</span>
          </div>
          <div className="studio-health-pill" aria-label="Live sonar health">
            <span>
              {health
                ? `L ${health.leftSnrDb.toFixed(0)} / R ${health.rightSnrDb.toFixed(0)} dB`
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
              phase === 'saved'
                ? 'is-ok'
                : phase === 'rejected'
                  ? 'is-err'
                  : phase === 'waiting'
                    ? 'is-wait'
                    : ''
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

          <div className="studio-toggle-row">
            <label className="studio-toggle-label">
              <input
                type="checkbox"
                checked={autoSalvage}
                onChange={(e) => setAutoSalvage(e.target.checked)}
              />
              <span>Auto-salvage hostel noise → hard_negative</span>
            </label>
            <span className="studio-muted">{salvageNote || '4s cooldown · capped at reps'}</span>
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
                <button
                  type="button"
                  className="studio-btn"
                  onClick={() => void handleSimNoiseSpike()}
                >
                  Sim Noise Spike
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
            <label className="studio-field" style={{ width: 98 }}>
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
            <span>Phase 6.7 Clips ({user})</span>
            <span>{stats?.totalClips ?? 0} verified</span>
          </div>

          {(tierCountEntries.length > 0 || userCountEntries.length > 0) && (
            <div className="studio-meta-chips" aria-label="Dataset tier and user breakdown">
              {tierCountEntries.map(([t, c]) => (
                <span key={`tier-${t}`} className="studio-meta-chip">
                  {formatTierName(t as 'quiet' | 'balanced' | 'loud')}: {c}
                </span>
              ))}
              {userCountEntries.map(([u, c]) => (
                <span key={`usr-${u}`} className="studio-meta-chip">
                  @{u}: {c}
                </span>
              ))}
            </div>
          )}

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
              <>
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
                {perTierFprEntries.length > 0 && (
                  <div className="studio-meta-chips">
                    {perTierFprEntries.map(([t, fpr]) => (
                      <span key={`fpr-${t}`} className="studio-meta-chip">
                        {formatTierName(t as 'quiet' | 'balanced' | 'loud')} FPR: {fpr.toFixed(1)}%
                      </span>
                    ))}
                  </div>
                )}
              </>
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
