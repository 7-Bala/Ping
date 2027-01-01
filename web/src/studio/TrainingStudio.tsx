import { useCallback, useEffect, useRef, useState } from 'react';
import {
  STUDIO_TARGET_CUES,
  classifyVisionGesture,
  computeFrameMetrics,
  countSweetSpotFrames,
  evaluateDirectedAutoSaveGate,
  evaluateLiveProgress,
  evaluateRep,
  extractVisionKinematics,
  selectNextConfusionQueueTarget,
  type DistanceZone,
  type HandLandmark,
  type LandmarkFrame,
  type LiveProgress,
  type StudioTargetKey,
} from './gestureCoach';
import { EMOJI_ASSETS } from '../constants/emojis';
import {
  drawStudioCanvasOverlay,
  type StudioFlash,
  type StudioPhase,
} from './studioCanvasGuide';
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

interface SonarPredEvent {
  tsMs: number;
  gesture: StudioTargetKey;
  confidence: number;
  gateStatus?: string;
  lastBurstId?: string | null;
}

function formatCompactGateReason(gateStatus?: string): string {
  if (!gateStatus) return 'Ready';
  if (gateStatus === 'Ready') return 'Waiting for motion';
  return gateStatus.replace(/^Gated:\s*/i, '');
}

interface ShadowRecord {
  visionGesture: StudioTargetKey;
  sonarGesture: StudioTargetKey;
  matched: boolean;
  tsMs: number;
}

interface SavedClipSummary {
  clipId: string;
  label: string;
  sublabel?: string;
  visionScore: number;
  envTier: string;
  leftSnrDb: number;
  rightSnrDb: number;
  peakRatio: number;
  timestamp: number;
  source?: string;
  disturbanceAuto?: number;
}

interface ReadinessRow {
  gesture: string;
  f1: number;
  count: number;
  status: 'ready' | 'amber' | 'needs_more';
  topConfusion: string;
}

interface FlaggedBadClip {
  clipId: string;
  path: string;
  trueLabel: string;
  predLabel: string;
  trueProb: number;
  predProb: number;
  headVotes: number;
  source?: string;
}

interface ReadinessReport {
  overallMacroF1: number;
  loroMacroF1: number | null;
  hardNegIdleFpr: number;
  clipCount: number;
  totalClips?: number;
  clutterCount?: number;
  kinematicsCount?: number;
  excludedShadowCount?: number;
  excludedLowQualityCount?: number;
  quarantinedCount?: number;
  flaggedBadClips?: FlaggedBadClip[];
  physicsFeatureVersion?: string;
  quickRefreshed?: boolean;
  evaluationHeads?: string[];
  totalGoldClips?: number;
  goldByRoomUser?: Record<string, Record<string, number>>;
  goldClipCounts?: Record<string, number>;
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
  excludedShadowCount?: number;
  excludedLowQualityCount?: number;
  quarantinedCount?: number;
  rawTotalClips?: number;
  goldOnly?: boolean;
  directedGoldCount?: number;
  recentClips?: SavedClipSummary[];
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
  clutterClips?: number;
  clutterCount?: number;
  kinematicsCount?: number;
  liveFeedbackCount?: number;
}

interface RetrainStatus {
  status: 'idle' | 'running' | 'done' | 'error';
  stage: string;
  elapsedSec: number;
  logs: string[];
  error: string | null;
  readiness: ReadinessReport | null;
  clutterClips?: number;
  liveFeedbackCount?: number;
}

interface StudioPrefs {
  room: string;
  user: string;
  repsPerClass: number;
  sessionMode: 'all' | 'single' | 'weak';
  autoSalvage: boolean;
  deepOptimize: boolean;
}

interface RepLogEntry {
  id: string;
  kind: 'ok' | 'fail' | 'noise';
  text: string;
  clipId?: string;
}

const PREFS_KEY = 'ping.studio.prefs.v1';
const FLASH_DURATION_MS = 1150;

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

function loadStudioPrefs(): StudioPrefs {
  const defaults: StudioPrefs = {
    room: 'room_viva',
    user: 'bala',
    repsPerClass: 15,
    sessionMode: 'all',
    autoSalvage: true,
    deepOptimize: false,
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
      deepOptimize: typeof parsed.deepOptimize === 'boolean' ? parsed.deepOptimize : defaults.deepOptimize,
    };
  } catch {
    return defaults;
  }
}

function resolveWsUrl(): string {
  const params = new URLSearchParams(window.location.search);
  const wsParam = params.get('ws');
  if (wsParam) return wsParam;
  return 'ws://127.0.0.1:8000/ws/ping';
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

const CORE = ['push', 'double_tap', 'wave', 'pull'] as const;
export default function TrainingStudio() {
  const params = new URLSearchParams(window.location.search);
  const mockMode = params.get('studio_mock') === '1';
  const apiBase = useRef<string>(resolveBackendBase()).current;
  const initialPrefs = useRef<StudioPrefs>(loadStudioPrefs()).current;

  const [room, setRoom] = useState(initialPrefs.room);
  const [user, setUser] = useState(initialPrefs.user);
  const [repsPerClass, setRepsPerClass] = useState(initialPrefs.repsPerClass);
  const [sessionMode] = useState<'all' | 'single' | 'weak'>(initialPrefs.sessionMode);
  const [autoSalvage] = useState(false);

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
  const [phase, setPhase] = useState<StudioPhase>('idle');
  const [bannerText, setBannerText] = useState('');
  const [liveZone, setLiveZone] = useState<DistanceZone>('none');

  const [] = useState<StudioTargetKey | null>(null);
  const [] = useState<RepLogEntry[]>([]);

  const [studioMode] = useState<'guided' | 'shadow'>('shadow');
  const [deepOptimize] = useState(true);
  const [adaptCountdown, setAdaptCountdown] = useState<number>(0);
  const [shadowActive, setShadowActive] = useState(false);
  const cameraOff = !shadowActive;
  const [shadowSubMode] = useState<'directed' | 'freeform'>('directed');
  const [directedThreshold] = useState<number>(0.90);
  const [directedTarget, setDirectedTarget] = useState<StudioTargetKey>('push');
  const [directedBlockReason, setDirectedBlockReason] = useState<string | null>(null);
  const [sonarMinConf] = useState<number>(0.50);
  const [] = useState<number>(0);
  const [quickRefreshBusy, setQuickRefreshBusy] = useState<boolean>(false);
  const [quickRefreshNote, setQuickRefreshNote] = useState<string | null>(null);
  const directedTargetRef = useRef<StudioTargetKey>('push');
  const directedThresholdRef = useRef<number>(0.90);
  const sonarMinConfRef = useRef<number>(0.50);
  const shadowSubModeRef = useRef<'directed' | 'freeform'>('directed');
  const readinessRef = useRef<ReadinessReport | null>(null);
  const healthRef = useRef<HealthInfo | null>(null);
  const [shadowSonar, setShadowSonar] = useState<SonarPredEvent>({
    tsMs: 0,
    gesture: 'idle',
    confidence: 1,
    gateStatus: 'Ready',
    lastBurstId: null,
  });
  const [shadowHistory, setShadowHistory] = useState<ShadowRecord[]>([]);
  const shadowRecentSonarRef = useRef<SonarPredEvent[]>([]);
  const shadowLatestSonarRef = useRef<SonarPredEvent>({
    tsMs: 0,
    gesture: 'idle',
    confidence: 1,
    gateStatus: 'Ready',
    lastBurstId: null,
  });
  const shadowHoldRef = useRef<{ ev: SonarPredEvent; untilMs: number } | null>(null);
  const shadowFramesRef = useRef<LandmarkFrame[]>([]);
  const lastGradedBurst = useRef<string | null>(null);
  const grading = useRef(false);
  const shadowCooldownRef = useRef(0);
  const studioModeRef = useRef<'guided' | 'shadow'>(studioMode);
  const shadowActiveRef = useRef(false);
  const adaptTimerRef = useRef<number | null>(null);
  const gradeShadowTrialRef = useRef<
    ((g: StudioTargetKey, c: number, f: LandmarkFrame[]) => Promise<void>) | null
  >(null);
  const wsUrl = useRef<string>(resolveWsUrl()).current;

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<{
    detectForVideo: (video: HTMLVideoElement, tsMs: number) => { landmarks: HandLandmark[][] };
    close?: () => void;
  } | null>(null);

  const trailRef = useRef<{ x: number; y: number }[]>([]);
  const currentLandmarksRef = useRef<HandLandmark[] | null>(null);
  const liveProgressRef = useRef<LiveProgress>(evaluateLiveProgress('wave', []));
  const flashRef = useRef<StudioFlash | null>(null);
  const flashTimerRef = useRef<number | null>(null);
  const mockStreamingRef = useRef(false);
  const mountedRef = useRef(true);
  const liveZoneRef = useRef<DistanceZone>('none');
  const phaseRef = useRef<StudioPhase>(phase);
  const repsPerClassRef = useRef(repsPerClass);
  const statsRef = useRef<DatasetStats | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    document.documentElement.classList.add('studio-mode');
    document.body.classList.add('studio-mode');
    return () => {
      mountedRef.current = false;
      document.documentElement.classList.remove('studio-mode');
      document.body.classList.remove('studio-mode');
      if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
      if (adaptTimerRef.current !== null) window.clearInterval(adaptTimerRef.current);
    };
  }, []);

  useEffect(() => {
    liveZoneRef.current = liveZone;
  }, [liveZone]);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    studioModeRef.current = studioMode;
    if (studioMode !== 'shadow') {
      setShadowActive(false);
    }
  }, [studioMode]);

  useEffect(() => {
    shadowActiveRef.current = shadowActive;
    shadowFramesRef.current = [];
    shadowRecentSonarRef.current = [];
    lastGradedBurst.current = shadowLatestSonarRef.current.lastBurstId ?? null;
  }, [shadowActive, room, user, shadowSubMode]);

  // Lightweight live sonar prediction socket strictly while Shadow Live Practice is active
  useEffect(() => {
    if (studioMode !== 'shadow') return;
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(wsUrl);
      ws.onmessage = (ev) => {
        if (typeof ev.data !== 'string') return;
        try {
          const parsed = JSON.parse(ev.data) as {
            gesture?: string;
            confidence?: number;
            lastBurstConfidence?: number;
            gateStatus?: string;
            lastBurstId?: string | null;
          };
          const nowWall = Date.now();
          const g = (parsed.gesture || 'idle') as StudioTargetKey;
          const evObj: SonarPredEvent = {
            tsMs: nowWall,
            gesture: STUDIO_KEYS.includes(g) ? g : 'idle',
            confidence: g !== 'idle' && parsed.lastBurstId
              ? (parsed.lastBurstConfidence ?? parsed.confidence ?? 0)
              : (parsed.confidence ?? 0),
            gateStatus: typeof parsed.gateStatus === 'string' ? parsed.gateStatus : 'Ready',
            lastBurstId: typeof parsed.lastBurstId === 'string' ? parsed.lastBurstId : null,
          };
          shadowLatestSonarRef.current = evObj;
          shadowRecentSonarRef.current.push(evObj);
          if (shadowRecentSonarRef.current.length > 160) {
            shadowRecentSonarRef.current.shift();
          }
          // Hold non-idle fired gestures visibly for 1.2 s so fast bursts never vanish instantly
          if (evObj.gesture !== 'idle') {
            shadowHoldRef.current = { ev: evObj, untilMs: nowWall + 1200 };
            if (mountedRef.current) setShadowSonar(evObj);
          } else {
            const held = shadowHoldRef.current;
            if (held && nowWall < held.untilMs) {
              if (mountedRef.current) setShadowSonar(held.ev);
            } else {
              shadowHoldRef.current = null;
              if (mountedRef.current) setShadowSonar(evObj);
            }
          }
        } catch {
          // ignore malformed frame
        }
      };
    } catch {
      // backend offline
    }
    return () => {
      try {
        ws?.close();
      } catch {
        // ignore
      }
    };
  }, [studioMode, wsUrl]);

  useEffect(() => {
    repsPerClassRef.current = repsPerClass;
  }, [repsPerClass]);

  useEffect(() => {
    statsRef.current = stats;
  }, [stats]);

  useEffect(() => {
    directedTargetRef.current = directedTarget;
  }, [directedTarget]);

  useEffect(() => {
    directedThresholdRef.current = directedThreshold;
  }, [directedThreshold]);

  useEffect(() => {
    shadowSubModeRef.current = shadowSubMode;
  }, [shadowSubMode]);

  useEffect(() => {
    sonarMinConfRef.current = sonarMinConf;
  }, [sonarMinConf]);

  useEffect(() => {
    readinessRef.current = retrain.readiness || stats?.readiness || null;
  }, [retrain.readiness, stats?.readiness]);

  useEffect(() => {
    healthRef.current = health;
  }, [health]);

  useEffect(() => {
    try {
      const payload: StudioPrefs = { room, user, repsPerClass, sessionMode, autoSalvage, deepOptimize };
      window.localStorage.setItem(PREFS_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }, [room, user, repsPerClass, sessionMode, autoSalvage, deepOptimize]);

  const triggerFlash = useCallback((kind: StudioFlash['kind'], text: string, sub: string) => {
    flashRef.current = {
      kind,
      text,
      sub,
      startedAtMs: performance.now(),
      durationMs: FLASH_DURATION_MS,
    };
    if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
    flashTimerRef.current = window.setTimeout(() => {
      flashRef.current = null;
    }, FLASH_DURATION_MS + 60);
  }, []);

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

  const activeScope = useRef(`${room}::${user}`);
  useEffect(() => {
    activeScope.current = `${room}::${user}`;
    setStats(null);
    setShadowActive(false);
    setDirectedBlockReason(null);
  }, [room, user]);

  const applyHydratedStats = useCallback((data: DatasetStats, scopeKey: string) => {
    if (scopeKey !== activeScope.current) return;
    setStats(data);
  }, []);

  const fetchDatasetStats = useCallback(async (): Promise<DatasetStats | null> => {
    const scopeKey = `${room}::${user}`;
    try {
      const sRes = await fetch(
        `${apiBase}/api/studio/dataset-stats?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}&engine=phase6_100hz`,
      );
      if (!sRes.ok) return null;
      const data = (await sRes.json()) as DatasetStats;
      if (mountedRef.current) applyHydratedStats(data, scopeKey);
      return data;
    } catch {
      return null;
    }
  }, [apiBase, applyHydratedStats, room, user]);

  const prevRetrainStatusRef = useRef<string>('idle');

  const refreshHealthAndStats = useCallback(async () => {
    const scopeKey = `${room}::${user}`;
    try {
      const [hRes, sRes, rRes] = await Promise.all([
        fetch(`${apiBase}/health`),
        fetch(
          `${apiBase}/api/studio/dataset-stats?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}&engine=phase6_100hz`,
        ),
        fetch(`${apiBase}/api/studio/retrain-status`),
      ]);
      if (!mountedRef.current) return;
      if (!hRes.ok || !sRes.ok) throw Error();
      setHealth((await hRes.json()) as HealthInfo);
      if (sRes.ok) applyHydratedStats((await sRes.json()) as DatasetStats, scopeKey);
      if (rRes.ok) {
        const rs = (await rRes.json()) as RetrainStatus;
        setRetrain(rs);
        if (prevRetrainStatusRef.current === 'running' && rs.status === 'done') {
          void fetchDatasetStats();
        }
        prevRetrainStatusRef.current = rs.status;
      }
    } catch {
      setHealth(null);
      setShadowActive(false);
    }
  }, [apiBase, applyHydratedStats, fetchDatasetStats, room, user]);

  useEffect(() => {
    void refreshHealthAndStats();
    const id = window.setInterval(() => {
      void refreshHealthAndStats();
    }, 1500);
    return () => window.clearInterval(id);
  }, [refreshHealthAndStats]);

  useEffect(() => {
    if (mockMode || cameraOff) {
      stopCamera();
      setModelReady(mockMode);
      if (!mockStreamingRef.current) {
        currentLandmarksRef.current = null;
        setLiveZone('none');
      }
      return;
    }
    let cancelled = false;
    let rafId = 0;

    const failCamera = (err: unknown) => {
      // A stale startup must never close the next session's camera.
      if (cancelled) return;
      stopCamera();
      currentLandmarksRef.current = null;
      setLiveZone('none');
      setModelReady(false);
      const msg = err instanceof Error ? err.message : 'Webcam or MediaPipe unavailable';
      setCameraError(msg);
      setShadowActive(false);
      landmarkerRef.current?.close?.();
      landmarkerRef.current = null;
    };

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

        const detectLoop = () => {
          if (cancelled) return;
          const v = videoRef.current;
          if (v && v.readyState >= 2) {
            const nowMs = performance.now();
            let res;
            try {
              res = hl.detectForVideo(v, nowMs);
            } catch (err) {
              failCamera(err);
              return;
            }
            const lm = res.landmarks?.[0] ?? null;
            currentLandmarksRef.current = lm;
            const metrics = computeFrameMetrics(lm);
            setLiveZone(metrics.zone);

            if (studioModeRef.current === 'shadow' && shadowActiveRef.current) {
              shadowFramesRef.current.push({ tsMs: nowMs, landmarks: lm });
              if (shadowFramesRef.current.length > 42) shadowFramesRef.current.shift();
              const frames = shadowFramesRef.current;
              const directed = shadowSubModeRef.current === 'directed';
              const target = directedTargetRef.current;
              liveProgressRef.current = evaluateLiveProgress(target, frames);
              const sonar = shadowLatestSonarRef.current;
              // A fresh acoustic hit can arrive before the vision classifier
              // has enough frames to identify a full gesture.
              const sonarReady = directed && sonar.gesture === target &&
                !!sonar.lastBurstId && sonar.lastBurstId !== lastGradedBurst.current &&
                Date.now() - sonar.tsMs < 500 && sonar.confidence >= sonarMinConfRef.current &&
                countSweetSpotFrames(frames) >= 5;
              const readyForVision = frames.length >= 24 && Date.now() - shadowCooldownRef.current > 1300;
              if (lm && !grading.current && (sonarReady || readyForVision)) {
                const det = classifyVisionGesture(frames);
                const targeted = directed ? evaluateRep(target, frames) : null;
                const cameraReady = targeted?.valid && targeted.score >= directedThresholdRef.current;
                const recognized = det && det.confidence >= 0.62;
                if (sonarReady || cameraReady || recognized) {
                  // Keep weak or mismatched guesses available for a later sonar hit.
                  const complete = sonarReady || cameraReady || !directed ||
                    (det?.gesture === target && det.confidence >= directedThresholdRef.current);
                  shadowCooldownRef.current = Date.now();
                  grading.current = true;
                  const trial = gradeShadowTrialRef.current?.(
                    det?.gesture ?? 'idle', det?.confidence ?? 0, frames.slice(),
                  );
                  void Promise.resolve(trial).catch(() => {
                    setDirectedBlockReason('Save failed · check backend connection');
                  }).finally(() => { grading.current = false; });
                  if (complete) shadowFramesRef.current = [];
                }
              }
            }

            if (metrics.handPresent) {
              trailRef.current.push({ x: 1 - metrics.palmX, y: metrics.palmY });
              if (trailRef.current.length > 26) trailRef.current.shift();
            } else if (trailRef.current.length > 0) {
              trailRef.current.shift();
            }
          }
          rafId = window.requestAnimationFrame(detectLoop);
        };
        rafId = window.requestAnimationFrame(detectLoop);
      } catch (err) {
        failCamera(err);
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

  // Continuous 60 FPS Canvas 2D ghost guide + live skeleton + checklist + flash renderer
  useEffect(() => {
    let rafId = 0;
    const render = () => {
      const c = canvasRef.current;
      if (c) {
        const ctx = c.getContext('2d');
        if (ctx) {
          const tgt = directedTargetRef.current;
          const video = videoRef.current;
          if (video?.videoWidth && video.videoHeight) {
            const height = Math.round(c.width * video.videoHeight / video.videoWidth);
            if (height !== c.height) c.height = height;
          }
          drawStudioCanvasOverlay(ctx, c.width, c.height, {
            nowMs: performance.now(),
            phase: phaseRef.current,
            target: tgt,
            targetLabel: STUDIO_LABELS[tgt],
            repIndex: (statsRef.current?.counts[tgt] ?? 0) + 1,
            repsTotal: repsPerClassRef.current,
            landmarks: currentLandmarksRef.current,
            trail: trailRef.current,
            live: liveProgressRef.current,
            flash: flashRef.current,
            shadowMode: studioModeRef.current === 'shadow',
            shadowActive: shadowActiveRef.current,
          });
        }
      }
      rafId = window.requestAnimationFrame(render);
    };
    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const pickNextDirectedTarget = useCallback(
    (countsMap: Record<StudioTargetKey, number> | undefined, history: ShadowRecord[], current: StudioTargetKey): StudioTargetKey => {
      const decision = selectNextConfusionQueueTarget({
        allowed: CORE,
        currentTarget: current,
        counts: countsMap,
        repsPerClass: repsPerClassRef.current,
        perClassReadiness: readinessRef.current?.perClass,
        liveHistory: history,
      });
      return decision.target ?? current;
    },
    [],
  );

  // Re-evaluate on room changes and initial hydration, before the first rep.
  const queueFull = !!stats &&
    CORE.every((g) => stats.counts[g] >= repsPerClass);
  useEffect(() => {
    if (studioMode !== 'shadow' || shadowSubMode !== 'directed' || !stats) return;
    if (queueFull) {
      setShadowActive(false);
    } else if (stats.counts[directedTarget] >= repsPerClass) {
      setDirectedTarget(pickNextDirectedTarget(stats.counts, shadowHistory, directedTarget));
    }
  }, [studioMode, shadowSubMode, stats, queueFull,
      directedTarget, repsPerClass, pickNextDirectedTarget, shadowHistory]);

  const handleQuickRefresh = useCallback(
    async (tag?: string) => {
      if (quickRefreshBusy || retrain.status === 'running') return;
      setQuickRefreshBusy(true);
      setQuickRefreshNote(tag ? `Refreshing live model (${tag})…` : 'Refreshing live model (~12 s)…');
      try {
        const res = await fetch(`${apiBase}/api/studio/quick-refresh`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            room,
            engineVersion: 'phase6_100hz',
            excludeShadow: true,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          setQuickRefreshNote(String(data.error || data.detail || 'Quick refresh failed'));
        } else {
          setQuickRefreshNote(tag ? `Live model refreshed (${tag}) ✓` : 'Quick Refresh started ✓');
          await refreshHealthAndStats();
        }
      } catch {
        setQuickRefreshNote('Quick refresh request failed');
      } finally {
        if (mountedRef.current) {
          setQuickRefreshBusy(false);
          window.setTimeout(() => {
            if (mountedRef.current) setQuickRefreshNote(null);
          }, 4200);
        }
      }
    },
    [apiBase, quickRefreshBusy, refreshHealthAndStats, retrain.status, room],
  );

  const saveDirectedGoldClip = useCallback(
    async (
      target: StudioTargetKey,
      visionScore: number,
      sonarPick: SonarPredEvent,
      matched: boolean,
      frames: LandmarkFrame[],
      source: 'directed_live_90' | 'directed_sonar_match' | 'shadow_gold_90',
      triggerSource: 'vision_90' | 'sonar_match' = 'vision_90',
      handDetected: boolean = true,
      nextTargetPreview?: StudioTargetKey,
    ): Promise<boolean> => {
      const vk = extractVisionKinematics(frames, 0, 40);
      const res = await fetch(`${apiBase}/api/studio/save-live-directed`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room,
          user,
          label: target,
          predictedBefore: sonarPick.gesture,
          wasCorrect: matched ? 1 : 0,
          visionScore,
          visionHandScale: 0.20,
          visionVerified: true,
          visionKinematics: vk,
          source,
          triggerSource,
          sonarLabel: sonarPick.gesture,
          sonarConfidence: sonarPick.confidence,
          handDetected,
          sweetSpotFrames: countSweetSpotFrames(frames),
          repsPerClass: repsPerClassRef.current,
          minConfidence:
            triggerSource === 'sonar_match'
              ? sonarMinConfRef.current
              : source === 'shadow_gold_90'
                ? Math.max(0.90, directedThresholdRef.current)
                : directedThresholdRef.current,
          minSnrDb: 38.0,
          burstId: triggerSource === 'sonar_match' ||
            (sonarPick.gesture !== 'idle' && sonarPick.lastBurstId !== lastGradedBurst.current)
            ? sonarPick.lastBurstId ?? null : null,
          peakOffsetMs: 0,
        }),
      });
      const data = await res.json();
      if (activeScope.current !== `${room}::${user}`) return false;
      if (!res.ok || !data.saved) {
        if (mountedRef.current) {
          const reasonMsg = String(data.detail || data.error || data.reason || 'Acoustic gate');
          setDirectedBlockReason(reasonMsg);
          setBannerText(`Skipped auto-save · ${STUDIO_LABELS[target]}`);
        }
        return false;
      }
      if (mountedRef.current) setDirectedBlockReason(null);

      setStats((prev) => ({
        room: prev?.room ?? room,
        user: prev?.user ?? user,
        engineVersion: prev?.engineVersion ?? 'phase6_100hz',
        counts: (data.counts as Record<StudioTargetKey, number> | undefined) ?? prev?.counts ?? {
          idle: 0, hard_negative: 0, wave: 0, push: 0, pull: 0, hold: 0, double_tap: 0, orbit: 0, swipe: 0,
        },
        totalClips: typeof data.totalClips === 'number' ? data.totalClips : (prev?.totalClips ?? 0) + 1,
        directedGoldCount: typeof data.directedGoldCount === 'number' ? data.directedGoldCount : prev?.directedGoldCount,
        excludedShadowCount: prev?.excludedShadowCount,
        excludedLowQualityCount: prev?.excludedLowQualityCount,
        recentClips: data.recentClips ?? prev?.recentClips,
        envTierCounts: prev?.envTierCounts,
        userCounts: prev?.userCounts,
        calibratedEnvTier: prev?.calibratedEnvTier,
        calibratedNoiseDb: prev?.calibratedNoiseDb,
        roomsPresent: prev?.roomsPresent ?? [room],
        minPerClass: prev?.minPerClass ?? 6,
        recommendedPerClass: prev?.recommendedPerClass ?? 15,
        readyToTrain: prev?.readyToTrain ?? false,
        canUndo: true,
        readiness: prev?.readiness ?? null,
      }));
      const pct = Math.round((triggerSource === 'sonar_match' ? sonarPick.confidence : visionScore) * 100);
      const nextHint = nextTargetPreview ? ` → Next: ${STUDIO_LABELS[nextTargetPreview]}` : '';
      const badge =
        triggerSource === 'sonar_match'
          ? `Sonar Match ${pct}%`
          : `Camera ${pct}%`;
      const fixLabel = matched
        ? `Confirmed Sonar (${STUDIO_LABELS[target]})`
        : `Fixed Sonar Miss (${STUDIO_LABELS[sonarPick.gesture]} → ${STUDIO_LABELS[target]})`;
      setPhase('saved');
      setBannerText(`✓ Auto-Saved Gold (${badge})${nextHint}`);
      triggerFlash('saved', `✓ Auto-Saved Gold (${badge})`, nextTargetPreview ? `Next: ${STUDIO_LABELS[nextTargetPreview]}` : fixLabel);
      return true;
    },
    [apiBase, room, triggerFlash, user],
  );

  const gradeShadowTrial = useCallback(
    async (
      visionGesture: StudioTargetKey,
      visionConfidence: number,
      frames: LandmarkFrame[],
      forcedSonarPick?: SonarPredEvent,
    ) => {
      const nowWall = Date.now();
      const firstTs = frames[0]?.tsMs ?? 0;
      const lastTs = frames[frames.length - 1]?.tsMs ?? firstTs;
      const spanMs = Math.max(0, Math.min(3000, lastTs - firstTs));
      const winStart = nowWall - spanMs - 300;
      const winEnd = nowWall + 700;
      const recent = shadowRecentSonarRef.current.filter(
        (e) => e.tsMs >= winStart && e.tsMs <= winEnd,
      );
      let bestActive: SonarPredEvent | null = null;
      for (const e of recent) {
        if (e.gesture !== 'idle') {
          if (!bestActive || e.confidence >= bestActive.confidence) {
            bestActive = e;
          }
        }
      }
      const heldActive =
        shadowHoldRef.current && shadowHoldRef.current.untilMs >= nowWall - 300
          ? shadowHoldRef.current.ev
          : null;
      const targetHit = shadowSubModeRef.current === 'directed' ? recent.slice().reverse().find((e) =>
        e.gesture === directedTargetRef.current && e.lastBurstId && e.lastBurstId !== lastGradedBurst.current &&
        e.confidence >= sonarMinConfRef.current && e.tsMs >= nowWall - 700) : undefined;
      const sonarPick =
        forcedSonarPick ?? targetHit ?? bestActive ?? heldActive ?? recent[recent.length - 1] ?? shadowLatestSonarRef.current;
      const matched = sonarPick.gesture === visionGesture;

      if (mountedRef.current) {
        if (sonarPick.gesture !== 'idle') {
          shadowHoldRef.current = { ev: sonarPick, untilMs: nowWall + 1200 };
          setShadowSonar(sonarPick);
        }
      }

      const nextHistory: ShadowRecord[] = [
        { visionGesture, sonarGesture: sonarPick.gesture, matched, tsMs: nowWall },
        ...shadowHistory,
      ].slice(0, 40);
      if (mountedRef.current) setShadowHistory(nextHistory);

      const h = healthRef.current;
      const minSnr = h ? Math.min(h.leftSnrDb, h.rightSnrDb) : null;
      const cap = repsPerClassRef.current;

      // Sub-Mode A: Dual-Trigger Hands-Free Directed Auto-Save (Camera >=90% OR Sonar-Confirmed Target)
      if (shadowSubModeRef.current === 'directed') {
        const tgt = directedTargetRef.current;
        const evalFallback = evaluateRep(tgt, frames);
        const handDetected = countSweetSpotFrames(frames) >= 5;
        const curCount = statsRef.current?.counts[tgt] ?? 0;
        const gate = evaluateDirectedAutoSaveGate({
          directedTarget: tgt,
          visionGesture,
          visionConfidence,
          currentCount: curCount,
          repsPerClass: cap,
          minConfidence: directedThresholdRef.current,
          minSnrDb: minSnr,
          snrFloorDb: 38.0,
          targetedEvalValid: evalFallback?.valid,
          targetedEvalScore: evalFallback?.score,
          sonarGesture: forcedSonarPick?.gesture ?? targetHit?.gesture,
          sonarConfidence: sonarPick.confidence,
          sonarMinConfidence: sonarMinConfRef.current,
          handDetected,
        });
        if (gate.shouldSave && gate.triggerSource !== 'none') {
          const nextCounts = {
            ...(statsRef.current?.counts ?? {
              idle: 0, hard_negative: 0, wave: 0, push: 0, pull: 0, hold: 0, double_tap: 0, orbit: 0, swipe: 0,
            }),
            [tgt]: curCount + 1,
          };
          const nextTgt = CORE.every(g => nextCounts[g] >= cap) ? undefined : pickNextDirectedTarget(nextCounts, nextHistory, tgt);
          const saveSource =
            gate.triggerSource === 'sonar_match' ? 'directed_sonar_match' : 'directed_live_90';
          setDirectedBlockReason('Saving Gold…');
          if (gate.triggerSource === 'sonar_match') lastGradedBurst.current = sonarPick.lastBurstId ?? null;
          const savedOk = await saveDirectedGoldClip(
            tgt,
            gate.triggerSource === 'sonar_match' ? visionConfidence : gate.effectiveScore,
            sonarPick,
            sonarPick.gesture === tgt,
            frames,
            saveSource,
            gate.triggerSource,
            handDetected,
            nextTgt,
          );
          if (savedOk && mountedRef.current) {
            lastGradedBurst.current = sonarPick.lastBurstId ?? null;
            shadowFramesRef.current = [];
            if (nextTgt) setDirectedTarget(nextTgt);
          }
        } else if (mountedRef.current) {
          const thPct = Math.round(directedThresholdRef.current * 100);
          let reasonLine = '';
          if (gate.reason === 'wrong_label') {
            reasonLine = `Vision saw ${STUDIO_LABELS[visionGesture]} (${Math.round(visionConfidence * 100)}%) instead of ${STUDIO_LABELS[tgt]}`;
            setBannerText(`Target ${STUDIO_LABELS[tgt]} — saw ${STUDIO_LABELS[visionGesture]} (${Math.round(visionConfidence * 100)}%)`);
          } else if (gate.reason === 'low_confidence') {
            const sonarReason = sonarPick.gesture === 'idle'
              ? formatCompactGateReason(sonarPick.gateStatus)
              : `${STUDIO_LABELS[sonarPick.gesture]} ${Math.round(sonarPick.confidence * 100)}%`;
            reasonLine = `Camera ${Math.round(gate.effectiveScore * 100)}% < ${thPct}% · ${sonarReason}`;
            setBannerText(`${STUDIO_LABELS[tgt]} ${Math.round(gate.effectiveScore * 100)}% < ${thPct}% threshold`);
          } else if (gate.reason === 'cap_reached') {
            reasonLine = `${STUDIO_LABELS[tgt]} full (${curCount}/${cap}) — advancing`;
            setBannerText(`${STUDIO_LABELS[tgt]} full (${curCount}/${cap}) — skipped auto-save`);
            setDirectedTarget(pickNextDirectedTarget(statsRef.current?.counts, nextHistory, tgt));
          } else if (gate.reason === 'low_snr') {
            reasonLine = `SNR too low (${Math.round(minSnr ?? 0)} dB < 38 dB) — raise speaker volume`;
            setBannerText(`Low SNR (${Math.round(minSnr ?? 0)} dB < 38 dB) — skipped auto-save`);
          }
          setDirectedBlockReason(reasonLine || null);
        }
        return;
      }

    }, [pickNextDirectedTarget, saveDirectedGoldClip, shadowHistory],
  );

  useEffect(() => {
    gradeShadowTrialRef.current = gradeShadowTrial;
  }, [gradeShadowTrial]);

  const handleUndo = useCallback(async () => {
    const res = await fetch(
      `${apiBase}/api/studio/last-clip?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}`,
      { method: 'DELETE' },
    );
    if (!res.ok) { setBannerText('Unable to undo this clip.'); return; }
    if (res.ok) {
      const data = await res.json().catch(() => null);
      if (data && data.counts) {
        setStats((prev) =>
          prev
            ? {
                ...prev,
                counts: data.counts,
                totalClips: data.totalClips,
                recentClips: data.recentClips ?? prev.recentClips,
                canUndo: Boolean(data.canUndo),
              }
            : prev,
        );
      }
      setBannerText('Undid last saved clip.');
      setPhase('idle');
      void refreshHealthAndStats();
    }
  }, [apiBase, refreshHealthAndStats, room, user]);

  const handleRetrain = useCallback(async () => {
    const res = await fetch(`${apiBase}/api/studio/retrain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        engineVersion: 'phase6_100hz',
        roomFilter: null,
        deepOptimize,
        ftEpochs: deepOptimize ? 60 : 26,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      setBannerText(String(err.error || err.detail || 'Retrain could not start'));
    }
    await refreshHealthAndStats();
  }, [apiBase, deepOptimize, refreshHealthAndStats]);

  const handleAdaptRoom = useCallback(async () => {
    if (adaptCountdown > 0) return;
    try {
      const res = await fetch(`${apiBase}/api/studio/calibrate?durationSec=5.0`, {
        method: 'POST',
      });
      if (!res.ok) throw Error();
      setAdaptCountdown(5);
      setBannerText('Adapting room noise floor & fan shield…');
      if (adaptTimerRef.current !== null) window.clearInterval(adaptTimerRef.current);
      adaptTimerRef.current = window.setInterval(() => {
        setAdaptCountdown((prev) => {
          if (prev <= 1) {
            if (adaptTimerRef.current !== null) {
              window.clearInterval(adaptTimerRef.current);
              adaptTimerRef.current = null;
            }
            if (mountedRef.current) {
              setBannerText('Room adapted ✓');
              void refreshHealthAndStats();
            }
            return 0;
          }
          return prev - 1;
        });
      }, 1000);
    } catch {
      setBannerText('Adapt Room failed');
    }
  }, [adaptCountdown, apiBase, refreshHealthAndStats]);

  const handleExitToDemo = useCallback(() => {
    stopCamera();
    window.location.href = '/';
  }, [stopCamera]);

  const [editing, setEditing] = useState(false);
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState('');
  const count = (g: StudioTargetKey) => stats?.counts[g] ?? 0;
  const done = CORE.reduce((n, g) => n + Math.min(count(g), repsPerClass), 0);
  const total = CORE.length * repsPerClass;
  const training = retrain.status === 'running';
  const busy = pending || training || quickRefreshBusy || adaptCountdown > 0;
  const locked = busy || shadowActive || directedBlockReason === 'Saving Gold…';
  const run = async (action: () => Promise<void>) => {
    setPending(true);
    setNotice('');
    try { await action(); } catch { setNotice('Request failed. Check the backend connection.'); }
    finally { setPending(false); }
  };
  const status = !health ? 'Offline' : !health.calibrated ? 'Calibrating' : 'Connected';
  const active = shadowActive && modelReady;
  const prompt = queueFull ? 'Session complete' : STUDIO_LABELS[directedTarget];
  const hint = queueFull ? 'Change the room or increase your goal to continue.' : STUDIO_TARGET_CUES[directedTarget];
  const last = stats?.recentClips?.[0];
  const signal = health ? Math.min(health.leftSnrDb, health.rightSnrDb) : 0;

  return <div className="lab">
    <header><nav>
      <strong><svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true">
        <g stroke="currentColor" strokeWidth="3.5" strokeLinecap="round">
          <path d="M4 14v4M10 8v16M16 3v26M22 10v12M28 14v4"/>
        </g></svg>Ping</strong><span>Training studio</span>
      <button onClick={handleExitToDemo}>← Back to demo</button>
    </nav></header>
    <main>
      <div className="setup">
        <div><h1>Gesture training</h1>
        <p><i className={health?.calibrated ? 'on' : ''}/>{status}　·　{user} / {room}</p></div>
        <button disabled={locked} onClick={()=>setEditing(!editing)}>{editing ? 'Cancel' : 'Session settings'}</button>
      </div>
      {editing && <form onSubmit={e=>{
        e.preventDefault();
        const data = new FormData(e.currentTarget);
        setRoom(String(data.get('room'))); setUser(String(data.get('user')));
        setRepsPerClass(Number(data.get('reps'))); setEditing(false);
        setShadowHistory([]); setCameraError(null); setNotice(''); setBannerText('');
      }}>
        <label>Room<input name="room" defaultValue={room} required pattern="[a-zA-Z0-9_\-]+" maxLength={48}/></label>
        <label>User<input name="user" defaultValue={user} required pattern="[a-zA-Z0-9_\-]+" maxLength={48}/></label>
        <label>Goal per gesture<select name="reps" defaultValue={repsPerClass}>{[10,15,20].map(n=><option key={n}>{n}</option>)}</select></label>
        <button className="primary">Apply settings</button>
      </form>}
      <div className="work">
        <section className="stage">
          <div className="view">
            {!cameraOff && !mockMode && <video ref={videoRef} playsInline muted/>}
            {active && <canvas ref={canvasRef} width={640} height={400} aria-label="Hand position guide"/>}
            {!active && <div className="radar" key={directedTarget}>
              <img className={directedTarget} src={EMOJI_ASSETS[queueFull?'idle':directedTarget === 'hard_negative'?'idle':directedTarget].src} alt=""/>
            </div>}
            <span className="badge"><i className={active?'on':''}/>{active?'Recording':shadowActive?'Starting camera':'Camera off'}</span>
            <span className="rep">{queueFull?'Done':`Rep ${Math.min(count(directedTarget)+1,repsPerClass)} / ${repsPerClass}`}</span>
          </div>
          <div className="prompt">
            <div><h2>{prompt}</h2><p>{hint}</p></div>
            <button className="primary" disabled={!shadowActive && (editing || busy || queueFull || !health?.calibrated || !stats)}
              onClick={()=>{setCameraError(null);setNotice('');setDirectedBlockReason(null);setBannerText('');setShadowActive(!shadowActive);}}>
              {shadowActive?'Ⅱ  Pause':queueFull?'Complete':'▶  Start practice'}
            </button>
          </div>
          <div className="message" role="status">{cameraError || notice || directedBlockReason ||
            (adaptCountdown ? `Stay still for ${adaptCountdown}s` : bannerText ||
            (active ? (liveZone==='sweet_spot'?'Hand in range · Perform the gesture':'Center your hand in the guide') : 'Starting practice turns on the camera for verification.'))}</div>
        </section>
        <section className="queue">
          <div className="title"><h3>Session progress</h3><b>{stats ? `${done} / ${total}` : '—'}</b></div>
          <div className="meter"><div style={{width:`${done/total*100}%`}}/></div>
          <small>Practice queue</small>
          {CORE.map(g=><button key={g} aria-pressed={!queueFull && directedTarget===g} disabled={locked || count(g)>=repsPerClass}
            onClick={()=>{setDirectedTarget(g);setDirectedBlockReason(null);setBannerText('');}}>
            <img src={EMOJI_ASSETS[g].src} alt=""/><strong>{STUDIO_LABELS[g]}</strong>
            <span>{count(g)>=repsPerClass?'✓ Done':stats?`${count(g)} / ${repsPerClass}`:'—'}</span>
          </button>)}
          <div className="undo"><p>{last && CORE.some(g=>g===last.label)?`Last saved · ${last.label.replace('_',' ')}`:'No recent practice clip'}</p>
          <button disabled={locked || !last || !CORE.some(g=>g===last.label)} onClick={()=>{if(window.confirm(`Undo last ${last?.label} in ${room}?`)) void run(handleUndo);}}>Undo</button></div>
        </section>
      </div>
      <div className="tools">
        <section><div><small>Sonar</small><h3>{!health?'No signal':shadowSonar.gesture==='idle'?'Waiting for motion':`${STUDIO_LABELS[shadowSonar.gesture]} · ${Math.round(shadowSonar.confidence*100)}%`}</h3>
          <p>{health?`L ${health.leftSnrDb.toFixed(0)} / R ${health.rightSnrDb.toFixed(0)} dB${signal<38?' · Need 38 dB':''}`:'Start the Ping backend'}</p></div>
          <button disabled={locked || !health} onClick={()=>void run(handleAdaptRoom)}>Calibrate</button></section>
        <section><div><small>Model</small><h3>{training?'Training…':'Full dataset'}</h3>
          <p>{quickRefreshNote || retrain.error || (training?retrain.stage:retrain.status==='done'?'Training complete':'All rooms and gestures')}</p></div>
          <button disabled={locked || !health} onClick={()=>void run(()=>handleQuickRefresh())}>Refresh</button>
          <button disabled={locked || !health} onClick={()=>void run(handleRetrain)}>Deep train</button></section>
      </div>
    </main>
  </div>;
}
