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
import { generateSyntheticRep } from './mockLandmarks';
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

interface TxHealthInfo {
  status: 'optimal' | 'too_quiet' | 'clipping_or_limiter';
  peakAbs: number;
  imdDb: number;
  lSnrDb: number;
  rSnrDb: number;
  recommendation: string;
}

interface RoomNoiseStatus {
  envTier: 'quiet' | 'balanced' | 'loud';
  baselineDb: number;
  currentDb: number;
  deltaDb: number;
  thresholdDb: number;
  settled: boolean;
  noiseGated: boolean;
  fanDetectedHz?: number | null;
  clutterSuppressionDb?: number;
  nearFieldRatio?: number;
  txHealth?: TxHealthInfo;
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

interface SaveOutcome {
  ok: boolean;
  disturbance?: boolean;
  deltaDb?: number;
  detail?: string;
}

interface RepLogEntry {
  id: string;
  kind: 'ok' | 'fail' | 'noise';
  text: string;
  clipId?: string;
}

const PREFS_KEY = 'ping.studio.prefs.v1';
const AUTO_SALVAGE_COOLDOWN_MS = 4000;
const SETTLE_POLL_MS = 400;
const MAX_DISTURBANCE_RETRIES = 4;
const FLASH_DURATION_MS = 1150;
const MAX_REP_LOG = 5;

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

function formatTierName(tier: string): string {
  if (tier === 'quiet') return 'Quiet';
  if (tier === 'loud') return 'Loud';
  return 'Balanced';
}

function formatDeltaDb(delta: number): string {
  const rounded = delta.toFixed(1);
  return delta >= 0 ? `+${rounded}` : rounded;
}

function formatClipLabel(rawLabel: string): string {
  if (rawLabel in STUDIO_LABELS) {
    return STUDIO_LABELS[rawLabel as StudioTargetKey];
  }
  return rawLabel;
}

function clipToLogEntry(clip: SavedClipSummary): RepLogEntry {
  const isManual = clip.source === 'live_feedback' && (clip.visionScore ?? 0) === 0;
  const scorePart = isManual ? 'Manual' : `${Math.round((clip.visionScore ?? 1) * 100)}%`;
  const hasSnr = (clip.leftSnrDb ?? 0) > 0 || (clip.rightSnrDb ?? 0) > 0;
  const snrPart = hasSnr ? ` · ${Math.round(clip.rightSnrDb || clip.leftSnrDb || 0)} dB` : '';
  const srcTag =
    clip.source === 'directed_live_90'
      ? ' · dir90'
      : clip.source === 'shadow_gold_90'
        ? ' · shg90'
        : clip.disturbanceAuto
          ? ' · auto'
          : '';
  return {
    id: `clip-${clip.clipId}`,
    clipId: clip.clipId,
    kind: 'ok',
    text: `${formatClipLabel(clip.label)} · ${scorePart}${snrPart} · ${clip.envTier}${srcTag}`,
  };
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
  const [activeRepIndex, setActiveRepIndex] = useState(1);
  const [phase, setPhase] = useState<StudioPhase>('idle');
  const [bannerText, setBannerText] = useState('Ready to record verified ultrasonic clips.');
  const [bannerSub, setBannerSub] = useState('Select room, user & reps, then click Start Session.');
  const [liveZone, setLiveZone] = useState<DistanceZone>('none');
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [salvageNote, setSalvageNote] = useState<string | null>(null);

  // Phase 7.6 live right-panel state
  const [savedCounter, setSavedCounter] = useState(0);
  const [flaggedCounter, setFlaggedCounter] = useState(0);
  const [noisePausedCounter, setNoisePausedCounter] = useState(0);
  const [flashedRowKey, setFlashedRowKey] = useState<StudioTargetKey | null>(null);
  const [repLog, setRepLog] = useState<RepLogEntry[]>([]);

  // Phase 9 / 9.1 modes: Guided Recording | Shadow Live Practice, Clutter Bank, Adapt Room & Deep Optimize
  const [studioMode, setStudioMode] = useState<'guided' | 'shadow'>('guided');
  const [deepOptimize, setDeepOptimize] = useState(initialPrefs.deepOptimize);
  const [adaptCountdown, setAdaptCountdown] = useState<number>(0);
  const [clutterBusy, setClutterBusy] = useState(false);
  const [clutterNote, setClutterNote] = useState<string | null>(null);
  const [volumeNote, setVolumeNote] = useState<string | null>(null);
  const [shadowActive, setShadowActive] = useState(false);
  // Phase 9.4: Hands-free Directed >=90% trainer (default) + Freeform Shadow opt-in (default OFF)
  const [shadowSubMode, setShadowSubMode] = useState<'directed' | 'freeform'>('directed');
  const [directedQueueMode, setDirectedQueueMode] = useState<'smart' | 'single'>('smart');
  const [directedThreshold, setDirectedThreshold] = useState<number>(0.90);
  const [directedTarget, setDirectedTarget] = useState<StudioTargetKey>('wave');
  const [directedQueueReason, setDirectedQueueReason] = useState<string>('Smart Active Queue');
  const [directedBlockReason, setDirectedBlockReason] = useState<string | null>(null);
  const [sonarMinConf, setSonarMinConf] = useState<number>(0.50);
  const [directedSavedCount, setDirectedSavedCount] = useState<number>(0);
  const [autoRefreshEnabled, setAutoRefreshEnabled] = useState<boolean>(true);
  const [quickRefreshBusy, setQuickRefreshBusy] = useState<boolean>(false);
  const [quickRefreshNote, setQuickRefreshNote] = useState<string | null>(null);
  const [quarantineBusy, setQuarantineBusy] = useState<boolean>(false);
  const [lastVisionConf, setLastVisionConf] = useState<number>(0);
  const [freeformSaveGold90, setFreeformSaveGold90] = useState(false);
  const [shadowSaveMismatches, setShadowSaveMismatches] = useState(false);
  const [shadowSaveMatches, setShadowSaveMatches] = useState(false);
  const directedTargetRef = useRef<StudioTargetKey>('wave');
  const directedThresholdRef = useRef<number>(0.90);
  const sonarMinConfRef = useRef<number>(0.50);
  const shadowSubModeRef = useRef<'directed' | 'freeform'>('directed');
  const directedQueueModeRef = useRef<'smart' | 'single'>('smart');
  const autoRefreshEnabledRef = useRef<boolean>(true);
  const directedSinceRefreshRef = useRef<number>(0);
  const readinessRef = useRef<ReadinessReport | null>(null);
  const singleTargetRef = useRef<StudioTargetKey>('wave');
  const healthRef = useRef<HealthInfo | null>(null);
  const [lastShadowVerdict, setLastShadowVerdict] = useState<{
    visionGesture: StudioTargetKey;
    visionScore: number;
    sonarGesture: StudioTargetKey;
    sonarConf: number;
    matched: boolean;
  } | null>(null);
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
  const shadowAutoMatchesSavedRef = useRef(0);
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
  const rowRefs = useRef<Partial<Record<StudioTargetKey, HTMLDivElement | null>>>({});

  const trailRef = useRef<{ x: number; y: number }[]>([]);
  const repFramesRef = useRef<LandmarkFrame[]>([]);
  const currentLandmarksRef = useRef<HandLandmark[] | null>(null);
  const liveProgressRef = useRef<LiveProgress>(evaluateLiveProgress('wave', []));
  const flashRef = useRef<StudioFlash | null>(null);
  const flashTimerRef = useRef<number | null>(null);
  const rowFlashTimerRef = useRef<number | null>(null);

  const capturingRef = useRef(false);
  const mockStreamingRef = useRef(false);
  const mountedRef = useRef(true);
  const mountedAtRef = useRef(Date.now());
  const sessionActiveRef = useRef(false);
  const liveZoneRef = useRef<DistanceZone>('none');
  const phaseRef = useRef<StudioPhase>(phase);
  const currentTargetRef = useRef<StudioTargetKey>(currentTarget);
  const activeRepIndexRef = useRef(activeRepIndex);
  const repsPerClassRef = useRef(repsPerClass);
  const statsRef = useRef<DatasetStats | null>(null);
  const lastAutoSalvageMsRef = useRef(0);
  const hydratedScopeRef = useRef('');

  useEffect(() => {
    mountedRef.current = true;
    document.documentElement.classList.add('studio-mode');
    document.body.classList.add('studio-mode');
    return () => {
      mountedRef.current = false;
      document.documentElement.classList.remove('studio-mode');
      document.body.classList.remove('studio-mode');
      if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
      if (rowFlashTimerRef.current !== null) window.clearTimeout(rowFlashTimerRef.current);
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
    currentTargetRef.current = currentTarget;
    liveProgressRef.current = evaluateLiveProgress(currentTarget, repFramesRef.current);
  }, [currentTarget]);

  useEffect(() => {
    activeRepIndexRef.current = activeRepIndex;
  }, [activeRepIndex]);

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
    directedQueueModeRef.current = directedQueueMode;
  }, [directedQueueMode]);

  useEffect(() => {
    autoRefreshEnabledRef.current = autoRefreshEnabled;
  }, [autoRefreshEnabled]);

  useEffect(() => {
    sonarMinConfRef.current = sonarMinConf;
  }, [sonarMinConf]);

  useEffect(() => {
    readinessRef.current = retrain.readiness || stats?.readiness || null;
  }, [retrain.readiness, stats?.readiness]);

  useEffect(() => {
    singleTargetRef.current = singleTarget;
  }, [singleTarget]);

  useEffect(() => {
    healthRef.current = health;
  }, [health]);

  // Auto-scroll active target row into view when capturing/recording
  useEffect(() => {
    if (sessionRunning || phase === 'capture' || phase === 'ready') {
      rowRefs.current[currentTarget]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }, [currentTarget, phase, sessionRunning]);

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

  const triggerRowSavedFlash = useCallback((target: StudioTargetKey) => {
    setFlashedRowKey(null);
    window.requestAnimationFrame(() => {
      if (!mountedRef.current) return;
      setFlashedRowKey(target);
      if (rowFlashTimerRef.current !== null) window.clearTimeout(rowFlashTimerRef.current);
      rowFlashTimerRef.current = window.setTimeout(() => {
        if (mountedRef.current) setFlashedRowKey(null);
      }, 920);
    });
  }, []);

  const prependRepLog = useCallback((entry: RepLogEntry) => {
    setRepLog((prev) => {
      if (entry.clipId && prev.some((p) => p.clipId === entry.clipId)) {
        return prev;
      }
      return [entry, ...prev].slice(0, MAX_REP_LOG);
    });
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
    setLastVisionConf(0);
    setDirectedBlockReason(null);
  }, [room, user]);

  const applyHydratedStats = useCallback((data: DatasetStats, scopeKey: string) => {
    if (scopeKey !== activeScope.current) return;
    setStats(data);
    if (data.recentClips && hydratedScopeRef.current !== scopeKey) {
      hydratedScopeRef.current = scopeKey;
      setRepLog(data.recentClips.slice(0, MAX_REP_LOG).map(clipToLogEntry));
    } else if (data.recentClips && data.recentClips.length > 0) {
      setRepLog((prev) => {
        if (prev.length > 0) return prev;
        return data.recentClips!.slice(0, MAX_REP_LOG).map(clipToLogEntry);
      });
    }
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
      if (sRes.ok) applyHydratedStats((await sRes.json()) as DatasetStats, scopeKey);
      if (rRes.ok) {
        const rs = (await rRes.json()) as RetrainStatus;
        setRetrain(rs);
        if (prevRetrainStatusRef.current === 'running' && rs.status === 'done') {
          void fetchDatasetStats();
        }
        prevRetrainStatusRef.current = rs.status;
      }
      if (nRes.ok) setRoomNoise((await nRes.json()) as RoomNoiseStatus);
    } catch {
      // Backend may be starting up
    }
  }, [apiBase, applyHydratedStats, fetchDatasetStats, room, user]);

  useEffect(() => {
    void refreshHealthAndStats();
    const id = window.setInterval(() => {
      void refreshHealthAndStats();
    }, 1500);
    return () => window.clearInterval(id);
  }, [refreshHealthAndStats]);

  // Auto-salvage genuine hostel noise spikes into hard_negative during idle gaps (no hand, 4s cooldown)
  // Paused strictly during active Shadow / Directed practice so gestures never flood Hard Neg!
  useEffect(() => {
    if (!autoSalvage || !roomNoise || !health?.calibrated) return;
    if (studioMode === 'shadow' && shadowActive) return;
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
          setStats((prev) =>
            prev
              ? { ...prev, counts: data.counts, totalClips: data.totalClips, canUndo: true }
              : prev,
          );
          if (data.savedClip) {
            prependRepLog(clipToLogEntry(data.savedClip as SavedClipSummary));
          }
          setSavedCounter((c) => c + 1);
          triggerRowSavedFlash('hard_negative');
          setSalvageNote(
            `Salvaged hostel noise → hard_negative (${data.counts?.hard_negative ?? currentHn + 1}/${repsPerClass})`,
          );
          window.setTimeout(() => {
            if (mountedRef.current) setSalvageNote(null);
          }, 3000);
        }
      } catch {
        // Ignore transient network errors
      }
    })();
  }, [
    apiBase,
    autoSalvage,
    cameraOff,
    health?.calibrated,
    mockMode,
    prependRepLog,
    repsPerClass,
    room,
    roomNoise,
    shadowActive,
    studioMode,
    triggerRowSavedFlash,
    user,
  ]);

  // Camera + MediaPipe HandLandmarker lifecycle (STRICTLY inside TrainingStudio, never mounted at /)
  useEffect(() => {
    if (mockMode || cameraOff) {
      stopCamera();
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
      setCameraError(`${msg} — use Camera Off (Manual Pace) to continue.`);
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

            if (capturingRef.current) {
              repFramesRef.current.push({ tsMs: nowMs, landmarks: lm });
              liveProgressRef.current = evaluateLiveProgress(
                currentTargetRef.current,
                repFramesRef.current,
              );
            } else {
              liveProgressRef.current = evaluateLiveProgress(
                currentTargetRef.current,
                [{ tsMs: nowMs, landmarks: lm }],
              );
            }

            if (studioModeRef.current === 'shadow' && shadowActiveRef.current) {
              shadowFramesRef.current.push({ tsMs: nowMs, landmarks: lm });
              if (shadowFramesRef.current.length > 42) shadowFramesRef.current.shift();
              const frames = shadowFramesRef.current;
              const directed = shadowSubModeRef.current === 'directed';
              const target = directedTargetRef.current;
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
          const tgt = currentTargetRef.current;
          drawStudioCanvasOverlay(ctx, c.width, c.height, {
            nowMs: performance.now(),
            phase: phaseRef.current,
            target: tgt,
            targetLabel: STUDIO_LABELS[tgt],
            repIndex: activeRepIndexRef.current,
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

  const streamSyntheticFrames = useCallback(
    async (target: StudioTargetKey, frames: LandmarkFrame[], totalMs = 520) => {
      mockStreamingRef.current = true;
      capturingRef.current = true;
      repFramesRef.current = [];
      trailRef.current = [];
      const stepMs = Math.max(12, Math.floor(totalMs / Math.max(1, frames.length)));
      for (let i = 0; i < frames.length; i++) {
        if (!mountedRef.current) break;
        const fr = frames[i]!;
        repFramesRef.current.push(fr);
        currentLandmarksRef.current = fr.landmarks;
        const metrics = computeFrameMetrics(fr.landmarks);
        setLiveZone(metrics.zone);
        if (metrics.handPresent) {
          trailRef.current.push({ x: 1 - metrics.palmX, y: metrics.palmY });
          if (trailRef.current.length > 26) trailRef.current.shift();
        }
        liveProgressRef.current = evaluateLiveProgress(target, repFramesRef.current);
        await new Promise((r) => setTimeout(r, stepMs));
      }
      capturingRef.current = false;
      mockStreamingRef.current = false;
    },
    [],
  );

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
      visionKinematics?: number[][],
      extraMeta?: { source?: string; predictedBefore?: string; wasCorrect?: number | null },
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
          visionKinematics: visionKinematics ?? null,
          source: extraMeta?.source ?? 'studio',
          predictedBefore: extraMeta?.predictedBefore ?? '',
          wasCorrect: extraMeta?.wasCorrect ?? null,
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
        const errMsg = String(data.error || 'Acoustic check rejected');
        setPhase('rejected');
        setFlaggedCounter((c) => c + 1);
        setBannerText(`Acoustic check rejected · ${STUDIO_LABELS[target]}`);
        setBannerSub(errMsg);
        triggerFlash('flagged', `✕ Flagged: ${STUDIO_LABELS[target]}`, errMsg);
        prependRepLog({
          id: `err-${Date.now()}`,
          kind: 'fail',
          text: `${STUDIO_LABELS[target]} · ${errMsg}`,
        });
        return { ok: false, disturbance: false };
      }

      // Instant right-side panel update directly from save-clip response (zero polling lag!)
      const savedClip = data.savedClip as SavedClipSummary | undefined;
      setStats((prev) => ({
        room: prev?.room ?? room,
        user: prev?.user ?? user,
        engineVersion: prev?.engineVersion ?? 'phase6_100hz',
        counts: (data.counts as Record<StudioTargetKey, number> | undefined) ?? prev?.counts ?? {
          idle: 0, hard_negative: 0, wave: 0, push: 0, pull: 0, hold: 0, double_tap: 0, orbit: 0, swipe: 0,
        },
        totalClips: typeof data.totalClips === 'number' ? data.totalClips : (prev?.totalClips ?? 0) + 1,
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
      setSavedCounter((c) => c + 1);
      triggerRowSavedFlash(target);
      if (savedClip) {
        prependRepLog(clipToLogEntry(savedClip));
      }
      const pct = Math.round(visionScore * 100);
      const snrText = `L ${data.leftSnrDb} / R ${data.rightSnrDb} dB`;
      setPhase('saved');
      setBannerText(`Verified & Saved ✓ · ${STUDIO_LABELS[target]}`);
      setBannerSub(
        `Tier ${formatTierName(data.envTier || 'balanced')} · Peak ${Number(data.peakRatio || 0).toFixed(1)}× · ${snrText}`,
      );
      triggerFlash('saved', `✓ Saved · ${pct}% · ${STUDIO_LABELS[target]}`, `${snrText} · ${formatTierName(data.envTier || 'balanced')}`);
      return { ok: true };
    },
    [apiBase, prependRepLog, room, triggerFlash, triggerRowSavedFlash, user],
  );

  const pickNextDirectedTarget = useCallback(
    (countsMap: Record<StudioTargetKey, number> | undefined, history: ShadowRecord[], current: StudioTargetKey): StudioTargetKey => {
      if (directedQueueModeRef.current === 'single') {
        setDirectedQueueReason('Single Gesture');
        return singleTargetRef.current;
      }
      const decision = selectNextConfusionQueueTarget({
        currentTarget: current,
        counts: countsMap,
        repsPerClass: repsPerClassRef.current,
        perClassReadiness: readinessRef.current?.perClass,
        liveHistory: history,
      });
      setDirectedQueueReason(decision.reason);
      return decision.target ?? current;
    },
    [],
  );

  // Re-evaluate on room changes and initial hydration, before the first rep.
  const queueFull = directedQueueMode === 'smart' && !!stats &&
    STUDIO_KEYS.every((g) => g === 'idle' || g === 'hard_negative' || stats.counts[g] >= repsPerClass);
  useEffect(() => {
    if (studioMode !== 'shadow' || shadowSubMode !== 'directed' || !stats) return;
    if (queueFull) {
      setShadowActive(false);
      setDirectedQueueReason('Smart Live-Focus');
    } else if (directedQueueMode === 'single') {
      setDirectedTarget(singleTarget);
    } else if (stats.counts[directedTarget] >= repsPerClass) {
      setDirectedTarget(pickNextDirectedTarget(stats.counts, shadowHistory, directedTarget));
    }
  }, [studioMode, shadowSubMode, stats, queueFull, directedQueueMode, singleTarget,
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

  const handleQuarantineAction = useCallback(
    async (action: 'quarantine' | 'restore', clipIds: string[] = []) => {
      if (quarantineBusy) return;
      setQuarantineBusy(true);
      try {
        const res = await fetch(`${apiBase}/api/studio/quarantine`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action, clipIds }),
        });
        if (res.ok) {
          await refreshHealthAndStats();
          setQuickRefreshNote(
            action === 'quarantine'
              ? `Quarantined ${clipIds.length} suspect clips (files untouched)`
              : 'Restored all quarantined clips',
          );
          window.setTimeout(() => {
            if (mountedRef.current) setQuickRefreshNote(null);
          }, 3600);
        }
      } finally {
        if (mountedRef.current) setQuarantineBusy(false);
      }
    },
    [apiBase, quarantineBusy, refreshHealthAndStats],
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
          setBannerSub(reasonMsg);
        }
        return false;
      }
      if (mountedRef.current) setDirectedBlockReason(null);

      const savedClip = data.savedClip as SavedClipSummary | undefined;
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
      setSavedCounter((c) => c + 1);
      setDirectedSavedCount((c) => c + 1);
      if (source === 'directed_live_90' || source === 'directed_sonar_match') {
        directedSinceRefreshRef.current += 1;
        if (autoRefreshEnabledRef.current && directedSinceRefreshRef.current >= 12) {
          directedSinceRefreshRef.current = 0;
          void handleQuickRefresh('+12 Gold');
        }
      }
      triggerRowSavedFlash(target);
      if (savedClip) prependRepLog(clipToLogEntry(savedClip));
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
      setBannerSub(
        `${data.usedLiveBurst ? 'Exact live burst' : 'Peak-aligned ring'} · L ${data.leftSnrDb} / R ${data.rightSnrDb} dB · ${formatTierName(data.envTier || 'balanced')}`,
      );
      triggerFlash('saved', `✓ Auto-Saved Gold (${badge})`, nextTargetPreview ? `Next: ${STUDIO_LABELS[nextTargetPreview]}` : fixLabel);
      return true;
    },
    [apiBase, handleQuickRefresh, prependRepLog, room, triggerFlash, triggerRowSavedFlash, user],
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
        setLastVisionConf(visionConfidence);
        if (sonarPick.gesture !== 'idle') {
          shadowHoldRef.current = { ev: sonarPick, untilMs: nowWall + 1200 };
          setShadowSonar(sonarPick);
        }
        setLastShadowVerdict({
          visionGesture,
          visionScore: visionConfidence,
          sonarGesture: sonarPick.gesture,
          sonarConf: sonarPick.confidence,
          matched,
        });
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
        if (evalFallback.valid && evalFallback.score > visionConfidence) setLastVisionConf(evalFallback.score);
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
          const nextTgt = pickNextDirectedTarget(nextCounts, nextHistory, tgt);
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
            setLastVisionConf(0);
            setDirectedTarget(nextTgt);
          }
        } else if (mountedRef.current) {
          const thPct = Math.round(directedThresholdRef.current * 100);
          let reasonLine = '';
          if (gate.reason === 'wrong_label') {
            reasonLine = `Vision saw ${STUDIO_LABELS[visionGesture]} (${Math.round(visionConfidence * 100)}%) instead of ${STUDIO_LABELS[tgt]}`;
            setBannerText(`Target ${STUDIO_LABELS[tgt]} — saw ${STUDIO_LABELS[visionGesture]} (${Math.round(visionConfidence * 100)}%)`);
            setBannerSub('Not saved — perform the directed gesture or wait for Sonar match.');
          } else if (gate.reason === 'low_confidence') {
            const sonarReason = sonarPick.gesture === 'idle'
              ? formatCompactGateReason(sonarPick.gateStatus)
              : `${STUDIO_LABELS[sonarPick.gesture]} ${Math.round(sonarPick.confidence * 100)}%`;
            reasonLine = `Camera ${Math.round(gate.effectiveScore * 100)}% < ${thPct}% · ${sonarReason}`;
            setBannerText(`${STUDIO_LABELS[tgt]} ${Math.round(gate.effectiveScore * 100)}% < ${thPct}% threshold`);
            setBannerSub('Not saved — repeat cleanly inside the sweet-spot box.');
          } else if (gate.reason === 'cap_reached') {
            reasonLine = `${STUDIO_LABELS[tgt]} full (${curCount}/${cap}) — advancing`;
            setBannerText(`${STUDIO_LABELS[tgt]} full (${curCount}/${cap}) — skipped auto-save`);
            setDirectedTarget(pickNextDirectedTarget(statsRef.current?.counts, nextHistory, tgt));
          } else if (gate.reason === 'low_snr') {
            reasonLine = `SNR too low (${Math.round(minSnr ?? 0)} dB < 38 dB) — raise speaker volume`;
            setBannerText(`Low SNR (${Math.round(minSnr ?? 0)} dB < 38 dB) — skipped auto-save`);
            setBannerSub('Raise speaker volume to ~70–80% or tilt laptop toward you.');
          }
          setDirectedBlockReason(reasonLine || null);
        }
        return;
      }

      // Sub-Mode B: Freeform Shadow (opt-in Gold >= 90% mismatches)
      const currentCount = statsRef.current?.counts[visionGesture] ?? 0;
      if (freeformSaveGold90 && !matched) {
        const gate = evaluateDirectedAutoSaveGate({
          directedTarget: visionGesture,
          visionGesture,
          visionConfidence,
          currentCount,
          repsPerClass: cap,
          minConfidence: Math.max(0.90, directedThresholdRef.current),
          minSnrDb: minSnr,
          snrFloorDb: 38.0,
        });
        if (gate.shouldSave) {
          await saveDirectedGoldClip(
            visionGesture,
            visionConfidence,
            sonarPick,
            false,
            frames,
            'shadow_gold_90',
          );
        }
        return;
      }

      const wantsMismatchSave = !matched && shadowSaveMismatches;
      const wantsMatchSave = matched && shadowSaveMatches && shadowAutoMatchesSavedRef.current < 15;
      if ((wantsMismatchSave || wantsMatchSave) && currentCount >= cap) {
        if (mountedRef.current) {
          setBannerText(
            `${STUDIO_LABELS[visionGesture]} full (${currentCount}/${cap}) — skipped auto-save`,
          );
          setBannerSub('Per-class cap protects dataset balance during Shadow Live Practice.');
        }
        return;
      }

      if (wantsMismatchSave || wantsMatchSave) {
        if (matched) shadowAutoMatchesSavedRef.current += 1;
        const vk = extractVisionKinematics(frames, 0, 40);
        await saveVerifiedClip(
          visionGesture,
          0,
          visionConfidence,
          0.20,
          true,
          vk,
          {
            source: 'shadow_practice',
            predictedBefore: sonarPick.gesture,
            wasCorrect: matched ? 1 : 0,
          },
        );
      }
    },
    [
      freeformSaveGold90,
      pickNextDirectedTarget,
      saveDirectedGoldClip,
      saveVerifiedClip,
      shadowHistory,
      shadowSaveMatches,
      shadowSaveMismatches,
    ],
  );

  useEffect(() => {
    gradeShadowTrialRef.current = gradeShadowTrial;
  }, [gradeShadowTrial]);

  // Trigger a single rep evaluation with live guide streaming, instant flagging & zero-loss disturbance retry
  const runSingleCapture = useCallback(
    async (target: StudioTargetKey, forcedFrames?: LandmarkFrame[]): Promise<boolean> => {
      const savedNow = statsRef.current?.counts[target] ?? 0;
      setCurrentTarget(target);
      setActiveRepIndex(Math.min(repsPerClassRef.current, savedNow + 1));

      for (let attempt = 0; attempt <= MAX_DISTURBANCE_RETRIES; attempt++) {
        if (!mountedRef.current) return false;
        setPhase('capture');
        const hnTip =
          target === 'hard_negative'
            ? ` (${HARD_NEG_PROMPTS[Math.floor(Math.random() * HARD_NEG_PROMPTS.length)]})`
            : '';
        setBannerText(`Perform ${STUDIO_LABELS[target].toUpperCase()}${hnTip}`);
        setBannerSub(STUDIO_TARGET_CUES[target]);

        let frames: LandmarkFrame[];
        if (forcedFrames) {
          await streamSyntheticFrames(target, forcedFrames, 480);
          frames = forcedFrames;
        } else if (cameraOff || mockMode) {
          if (mockMode) {
            const synth = generateSyntheticRep(target, 1400, 28, false);
            await streamSyntheticFrames(target, synth, 900);
            frames = synth;
          } else {
            await new Promise((r) => setTimeout(r, 1500));
            frames = [];
          }
        } else {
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
            setFlaggedCounter((c) => c + 1);
            setBannerText(`Flagged: ${STUDIO_LABELS[target]}`);
            setBannerSub(verdict.cue);
            triggerFlash('flagged', `✕ Flagged: ${verdict.cue}`, 'Rep not saved — adjust form & retry');
            prependRepLog({
              id: `flag-${Date.now()}-${attempt}`,
              kind: 'fail',
              text: `${STUDIO_LABELS[target]} · ${verdict.cue}`,
            });
            return false;
          }
          const vk = extractVisionKinematics(frames, verdict.peakOffsetMs, 40);
          outcome = await saveVerifiedClip(
            target,
            verdict.peakOffsetMs,
            verdict.score,
            verdict.metrics.maxHandScale,
            true,
            vk,
          );
        }

        if (outcome.ok) return true;
        if (!outcome.disturbance) return false;

        // Zero-loss single-rep pause: never touch prior saved reps, wait for 1.5s calm air, retry only this rep
        const deltaLabel = formatDeltaDb(outcome.deltaDb ?? 0);
        setPhase('waiting');
        setNoisePausedCounter((c) => c + 1);
        setBannerText(`Noise spike (${deltaLabel} dB) — waiting for room to settle...`);
        setBannerSub(outcome.detail || 'Prior reps kept safe. Auto-retrying this rep when calm.');
        triggerFlash('noise', `⚠ Noise spike (${deltaLabel} dB) — waiting to settle...`, 'Prior reps safe · auto-retrying');
        prependRepLog({
          id: `noise-${Date.now()}-${attempt}`,
          kind: 'noise',
          text: `${STUDIO_LABELS[target]} · Noise spike ${deltaLabel} dB — paused`,
        });

        const settled = await waitForRoomSettle(15000);
        if (!settled || !mountedRef.current) return false;
        if (forcedFrames) {
          await new Promise((r) => setTimeout(r, 450));
        }
        setBannerText(`Room calm ✓ — retrying ${STUDIO_LABELS[target]}`);
        setBannerSub('Re-recording only this affected rep.');
      }
      return false;
    },
    [cameraOff, mockMode, prependRepLog, saveVerifiedClip, streamSyntheticFrames, triggerFlash, waitForRoomSettle],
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
          setActiveRepIndex(r + 1);
          setPhase('ready');
          const resumeTag = alreadySaved > 0 && r === alreadySaved ? 'Resuming' : 'Get Ready';
          setBannerText(`${STUDIO_LABELS[tgt]} · Rep ${r + 1}/${needed} — ${resumeTag}`);
          setBannerSub(STUDIO_TARGET_CUES[tgt]);
          await new Promise((res) => setTimeout(res, 950));
          if (!active) break;
          const ok = await runSingleCapture(tgt);
          if (!ok && active) {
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

  const handleSimDisturbance = useCallback(async () => {
    await fetch(`${apiBase}/api/studio/simulate-disturbance`, { method: 'POST' });
    setPhase('waiting');
    setNoisePausedCounter((c) => c + 1);
    setBannerText('Injected simulated noise spike');
    setBannerSub('Click Sim Valid Wave to verify disturbance pause & single-rep retry.');
    triggerFlash('noise', '⚠ Noise spike (+14.0 dB) — waiting to settle...', 'Simulated hostel disturbance');
    prependRepLog({
      id: `sim-noise-${Date.now()}`,
      kind: 'noise',
      text: `${STUDIO_LABELS[currentTarget]} · Simulated disturbance injected`,
    });
    await refreshHealthAndStats();
  }, [apiBase, currentTarget, prependRepLog, refreshHealthAndStats, triggerFlash]);

  const handleUndo = useCallback(async () => {
    const res = await fetch(
      `${apiBase}/api/studio/last-clip?room=${encodeURIComponent(room)}&user=${encodeURIComponent(user)}`,
      { method: 'DELETE' },
    );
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
        if (Array.isArray(data.recentClips)) {
          setRepLog((data.recentClips as SavedClipSummary[]).slice(0, MAX_REP_LOG).map(clipToLogEntry));
        }
      }
      setSavedCounter((c) => Math.max(0, c - 1));
      setBannerText('Undid last saved clip.');
      setBannerSub(`Updated counts for ${user} in ${room}.`);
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
      setBannerText('Retrain could not start');
      setBannerSub(String(err.error || 'Need >= 6 clips/class first'));
    }
    await refreshHealthAndStats();
  }, [apiBase, deepOptimize, refreshHealthAndStats]);

  const handleCaptureClutter = useCallback(async () => {
    if (clutterBusy) return;
    setClutterBusy(true);
    setClutterNote('Saving 12 s fan / room clutter...');
    try {
      const res = await fetch(`${apiBase}/api/studio/capture-clutter`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room, durationSec: 12.0 }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.saved) {
        setClutterNote(`Clutter saved (${data.clutterClips} total)`);
        setStats((prev) => (prev ? { ...prev, clutterClips: data.clutterClips } : prev));
      } else {
        setClutterNote(String(data.error || 'Buffer warming up'));
      }
    } catch {
      setClutterNote('Backend offline');
    } finally {
      setClutterBusy(false);
      window.setTimeout(() => {
        if (mountedRef.current) setClutterNote(null);
      }, 2800);
    }
  }, [apiBase, clutterBusy, room]);

  const handleAdaptRoom = useCallback(async () => {
    if (adaptCountdown > 0) return;
    try {
      const res = await fetch(`${apiBase}/api/studio/calibrate?durationSec=5.0`, {
        method: 'POST',
      });
      if (!res.ok) return;
      setAdaptCountdown(5);
      setBannerText('Adapting room noise floor & fan shield…');
      setBannerSub('Stay still for 5 seconds so Ping locks background clutter & fan blade-pass frequency.');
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
              setBannerSub('Baseline noise floor & fan shield updated cleanly.');
              void refreshHealthAndStats();
            }
            return 0;
          }
          return prev - 1;
        });
      }, 1000);
    } catch {
      setBannerText('Adapt Room failed');
      setBannerSub('Check backend connection.');
    }
  }, [adaptCountdown, apiBase, refreshHealthAndStats]);

  const handleVolumeCheck = useCallback(async () => {
    try {
      const res = await fetch(`${apiBase}/api/studio/volume-check`, { method: 'POST' });
      const data = (await res.json().catch(() => ({}))) as { txHealth?: TxHealthInfo };
      if (res.ok && data.txHealth) {
        setRoomNoise((prev) => (prev ? { ...prev, txHealth: data.txHealth } : prev));
        setVolumeNote(data.txHealth.recommendation);
        window.setTimeout(() => {
          if (mountedRef.current) setVolumeNote(null);
        }, 3200);
      }
    } catch {
      // ignore
    }
  }, [apiBase]);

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
  const envShifted = Boolean(roomNoise && Math.abs(roomNoise.deltaDb) >= 5.0);
  const envPillClass = envDisturbed ? 'is-disturbed' : envShifted ? 'is-loud' : `is-${envTier}`;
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
  const txHealth = roomNoise?.txHealth;
  const fanHz = roomNoise?.fanDetectedHz ?? null;
  const svdDb = roomNoise?.clutterSuppressionDb ?? 0;
  const nfRatio = roomNoise?.nearFieldRatio ?? 1.0;
  const liveTotalClips = stats?.totalClips ?? 0;
  const liveClutterClips = stats?.clutterCount ?? stats?.clutterClips ?? 0;
  const liveKinClips = stats?.kinematicsCount ?? 0;
  const trainedScopes = activeReadiness?.goldByRoomUser;
  const legacyGold = Object.values(activeReadiness?.goldClipCounts ?? {}).reduce((a, b) => a + b, 0);
  const trainedTotalClips = trainedScopes && Object.keys(trainedScopes).length
    ? (trainedScopes[room]?.[user] ?? 0)
    : activeReadiness?.totalGoldClips ?? (legacyGold || activeReadiness?.totalClips || activeReadiness?.clipCount || 0);
  const trainedClutterClips = activeReadiness?.clutterCount ?? 0;
  const newClipsDelta = Math.max(0, liveTotalClips - trainedTotalClips);
  const newClutterDelta = Math.max(0, liveClutterClips - trainedClutterClips);
  const isModelStale = Boolean(activeReadiness && (newClipsDelta > 0 || newClutterDelta > 0));
  const shadowMatched = shadowHistory.filter((r) => r.matched).length;
  const shadowPerGesture = STUDIO_KEYS.filter((k) => k !== 'idle' && k !== 'hard_negative').map((g) => {
    const rows = shadowHistory.filter((r) => r.visionGesture === g);
    const hits = rows.filter((r) => r.matched).length;
    return { gesture: g, hits, total: rows.length };
  }).filter((x) => x.total > 0);

  return (
    <div className="studio-shell">
      <header className="studio-header">
        <div className="studio-brand">
          <span className="studio-title">Ping · Training Studio</span>
          <span className="studio-badge">Teacher-Student (Offline)</span>
          <div className="studio-mode-switch" role="tablist" aria-label="Studio mode">
            <button
              type="button"
              role="tab"
              aria-selected={studioMode === 'guided'}
              className={`studio-mode-btn ${studioMode === 'guided' ? 'is-active' : ''}`}
              onClick={() => setStudioMode('guided')}
            >
              Guided Recording
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={studioMode === 'shadow'}
              className={`studio-mode-btn ${studioMode === 'shadow' ? 'is-active' : ''}`}
              onClick={() => setStudioMode('shadow')}
            >
              Shadow Live Practice
            </button>
          </div>
        </div>
        <div className="studio-header-right">
          <button
            type="button"
            className="studio-btn"
            disabled={adaptCountdown > 0}
            onClick={() => void handleAdaptRoom()}
            data-testid="studio-adapt-btn"
          >
            {adaptCountdown > 0 ? `Adapting… ${adaptCountdown}s` : 'Adapt Room (5 s)'}
          </button>
          <div
            className={`studio-env-pill ${fanHz ? 'is-balanced' : 'is-quiet'}`}
            data-testid="fan-shield-pill"
            title="Live periodic fan blade-pass notch, Rank-2 SVD clutter suppression & near-field ratio"
          >
            <span>
              {fanHz ? `Fan: ${fanHz.toFixed(1)} Hz (-${svdDb.toFixed(1)} dB)` : 'Fan: Clean'} · NF {nfRatio.toFixed(1)}×
            </span>
          </div>
          <button
            type="button"
            className={`studio-env-pill studio-tx-pill ${
              txHealth?.status === 'clipping_or_limiter'
                ? 'is-disturbed'
                : txHealth?.status === 'too_quiet'
                  ? 'is-loud'
                  : 'is-quiet'
            }`}
            onClick={() => void handleVolumeCheck()}
            title={txHealth?.recommendation || 'Click to check speaker volume & clipping'}
            aria-label="Volume / Clipping Check"
            data-testid="studio-tx-pill"
          >
            <span>
              TX:{' '}
              {txHealth?.status === 'clipping_or_limiter'
                ? 'Clipping'
                : txHealth?.status === 'too_quiet'
                  ? `Too Quiet (L ${Math.round(txHealth.lSnrDb)} / R ${Math.round(txHealth.rSnrDb)} dB)`
                  : 'Optimal'}
              {txHealth && txHealth.status !== 'too_quiet' ? ` (${txHealth.peakAbs.toFixed(2)})` : ''}
            </span>
          </button>
          <div
            className={`studio-env-pill ${envPillClass}`}
            aria-label="Room acoustic tier"
            title={envShifted ? 'Room shifted — click Adapt Room (5 s)' : 'Current room acoustic tier'}
          >
            <span
              className={`studio-dot ${envDisturbed ? 'is-err' : envShifted ? 'is-cal' : health ? (health.calibrated ? 'is-live' : 'is-cal') : ''}`}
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
        {/* Left Column: Live Vision Coach Stage with Animated Ghost Gesture Guide */}
        <section className="studio-card" aria-label="Vision Coach Stage">
          <div className="coach-stage">
            {!cameraOff && !mockMode && (
              <video ref={videoRef} className="coach-video" playsInline muted />
            )}
            <canvas
              ref={canvasRef}
              width={640}
              height={400}
              className="coach-canvas"
              aria-label="Live gesture guide canvas"
            />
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
                {zoneLabel(liveZone)}
              </span>
            </div>
            {studioMode === 'shadow' && shadowSubMode === 'directed' && (
              <div className="directed-prompt-chip" data-testid="directed-prompt-chip">
                <span className="directed-prompt-title">
                  {queueFull ? 'All gesture caps reached' :
                    `DO: ${STUDIO_LABELS[directedTarget].toUpperCase()} · ${stats?.counts[directedTarget] ?? 0}/${repsPerClass}`}
                </span>
                <span className="directed-queue-chip" data-testid="directed-queue-reason">
                  {queueFull ? 'Increase reps or switch rooms to continue' : `Queue: ${directedQueueReason}`}
                </span>
                {!queueFull && (<>
                  <span className="directed-prompt-cue">{STUDIO_TARGET_CUES[directedTarget]}</span>
                  <div className="directed-conf-wrap">
                    <div className="directed-conf-track">
                      <div
                        className={`directed-conf-fill ${lastVisionConf >= directedThreshold ? 'is-gold' : ''}`}
                        style={{ width: `${Math.round(Math.min(1, Math.max(0, lastVisionConf)) * 100)}%` }}
                      />
                      <div
                        className="directed-conf-mark"
                        style={{ left: `${Math.round(directedThreshold * 100)}%` }}
                        title={`Auto-save threshold: ${Math.round(directedThreshold * 100)}%`}
                      />
                    </div>
                    <span className="directed-conf-val">{Math.round(lastVisionConf * 100)}%</span>
                  </div>
                  {directedBlockReason && (
                    <span role="status" className="directed-queue-chip" style={{ color: '#fcd34d' }} data-testid="directed-block-reason">
                      {directedBlockReason}
                    </span>
                  )}
                </>)}
              </div>
            )}
            {studioMode === 'shadow' && (
              <div className="shadow-inset" aria-label="Live Ping sonar prediction inset" data-testid="shadow-sonar-pill">
                <img
                  src={
                    EMOJI_ASSETS[
                      shadowSonar.gesture === 'hard_negative' ? 'idle' : shadowSonar.gesture
                    ].src
                  }
                  alt={STUDIO_LABELS[shadowSonar.gesture]}
                  className="shadow-inset-emoji"
                />
                <div className="shadow-inset-meta">
                  <span className="shadow-inset-label">Ping Sonar</span>
                  <span className="shadow-inset-pred" data-testid="shadow-sonar-pred">
                    {shadowSonar.gesture === 'idle'
                      ? `Idle · ${formatCompactGateReason(shadowSonar.gateStatus)}`
                      : `${STUDIO_LABELS[shadowSonar.gesture]} (${Math.round(shadowSonar.confidence * 100)}%)`}
                  </span>
                </div>
              </div>
            )}
          </div>

          {volumeNote && <div className="studio-muted">{volumeNote}</div>}

          {studioMode === 'shadow' && (
            <div className="shadow-panel" aria-label="Shadow Live Practice scorecard">
              <div className="studio-section-title">
                <div className="studio-mode-switch" role="tablist" aria-label="Live trainer sub-mode">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={shadowSubMode === 'directed'}
                    className={`studio-mode-btn ${shadowSubMode === 'directed' ? 'is-active' : ''}`}
                    onClick={() => setShadowSubMode('directed')}
                    data-testid="submode-directed-btn"
                  >
                    Directed Auto-Save
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={shadowSubMode === 'freeform'}
                    className={`studio-mode-btn ${shadowSubMode === 'freeform' ? 'is-active' : ''}`}
                    onClick={() => setShadowSubMode('freeform')}
                    data-testid="submode-freeform-btn"
                  >
                    Freeform Shadow
                  </button>
                </div>
                <div className="studio-controls-row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    className={`studio-btn ${shadowActive ? '' : 'studio-btn-primary'}`}
                    disabled={!shadowActive && (!stats || (shadowSubMode === 'directed' && queueFull))}
                    onClick={() => setShadowActive((a) => !a)}
                    data-testid="shadow-toggle-btn"
                  >
                    {shadowActive ? 'Pause' : 'Start'}
                  </button>
                  <button
                    type="button"
                    className="studio-btn"
                    onClick={() => void handleUndo()}
                    disabled={!stats?.canUndo && (stats?.totalClips ?? 0) === 0}
                  >
                    Undo Last
                  </button>
                </div>
              </div>

              <div className="studio-section-title">
                <span data-testid="shadow-agreement">
                  Live Agreement: {shadowMatched}/{shadowHistory.length}
                </span>
                {shadowSubMode === 'directed' && (
                  <div className="studio-controls-row" style={{ gap: 8 }}>
                    <select
                      aria-label="Directed queue mode"
                      className="studio-input"
                      style={{ width: 'auto', padding: '3px 7px', fontSize: 11.5 }}
                      value={directedQueueMode}
                      onChange={(e) => {
                        const qm = e.target.value as 'smart' | 'single';
                        setDirectedQueueMode(qm);
                        if (qm === 'single') setDirectedTarget(singleTarget);
                      }}
                    >
                      <option value="smart">Smart Live-Focus Queue</option>
                      <option value="single">Single Gesture</option>
                    </select>
                    <label className="studio-toggle-label" style={{ fontSize: 11.5, gap: 5 }}>
                      <span>Cam ≥ {Math.round(directedThreshold * 100)}%</span>
                      <input
                        type="range"
                        min={90}
                        max={98}
                        step={1}
                        value={Math.round(directedThreshold * 100)}
                        onChange={(e) => setDirectedThreshold(Number(e.target.value) / 100)}
                        aria-label="Directed auto-save Vision confidence threshold"
                        style={{ width: 64 }}
                      />
                    </label>
                    <label className="studio-toggle-label" style={{ fontSize: 11.5, gap: 5 }}>
                      <span>Sonar ≥ {Math.round(sonarMinConf * 100)}%</span>
                      <input
                        type="range"
                        min={45}
                        max={80}
                        step={5}
                        value={Math.round(sonarMinConf * 100)}
                        onChange={(e) => setSonarMinConf(Number(e.target.value) / 100)}
                        aria-label="Directed auto-save Sonar Match confidence threshold"
                        style={{ width: 58 }}
                        data-testid="sonar-min-conf-slider"
                      />
                    </label>
                  </div>
                )}
              </div>

              <div className="shadow-compare-strip" data-testid="shadow-compare-strip">
                <span>
                  Vision saw:{' '}
                  <strong>
                    {lastShadowVerdict
                      ? `${STUDIO_LABELS[lastShadowVerdict.visionGesture]} (${Math.round(lastShadowVerdict.visionScore * 100)}%)`
                      : '—'}
                  </strong>
                </span>
                <span className="studio-muted">|</span>
                <span>
                  Sonar saw:{' '}
                  <strong>
                    {(lastShadowVerdict?.sonarGesture ?? shadowSonar.gesture) === 'idle'
                      ? 'Idle'
                      : lastShadowVerdict
                      ? `${STUDIO_LABELS[lastShadowVerdict.sonarGesture]} (${Math.round(lastShadowVerdict.sonarConf * 100)}%)`
                      : `${STUDIO_LABELS[shadowSonar.gesture]} (${Math.round(shadowSonar.confidence * 100)}%)`}
                  </strong>
                </span>
                <span className="studio-muted">|</span>
                <span
                  className={
                    lastShadowVerdict
                      ? lastShadowVerdict.matched
                        ? 'shadow-res-ok'
                        : 'shadow-res-miss'
                      : 'studio-muted'
                  }
                >
                  Result:{' '}
                  {lastShadowVerdict
                    ? lastShadowVerdict.matched
                      ? 'Match ✓'
                      : 'Mismatch ✕'
                    : shadowActive
                      ? 'Listening…'
                      : 'Paused'}
                </span>
              </div>

              {shadowSubMode === 'directed' ? (
                <>
                  <label className="studio-toggle-label" style={{ fontSize: 11.5 }}>
                    <input
                      type="checkbox"
                      checked={autoRefreshEnabled}
                      onChange={(e) => setAutoRefreshEnabled(e.target.checked)}
                      data-testid="auto-refresh-toggle"
                    />
                    <span>Auto-Refresh Live Model Every +12 Gold Clips (~12 s)</span>
                  </label>
                  <div className="studio-muted" data-testid="directed-help-note">
                    {quickRefreshNote || (
                      <>
                        Hands-free dual trigger: saves exact live burst when <strong>Camera ≥ {Math.round(directedThreshold * 100)}%</strong> OR <strong>Sonar confirms {STUDIO_LABELS[directedTarget]} ≥ {Math.round(sonarMinConf * 100)}%</strong> (with hand active &amp; SNR ≥ 38 dB). Auto-salvage paused while active.
                      </>
                    )}
                  </div>
                </>
              ) : (
                <>
                  <div className="studio-controls-row" style={{ gap: 14, flexWrap: 'wrap' }}>
                    <label className="studio-toggle-label">
                      <input
                        type="checkbox"
                        checked={freeformSaveGold90}
                        onChange={(e) => setFreeformSaveGold90(e.target.checked)}
                        data-testid="freeform-gold90-checkbox"
                      />
                      <span>Auto-save ≥ 90% confident mismatches (Gold, capped)</span>
                    </label>
                    <label className="studio-toggle-label">
                      <input
                        type="checkbox"
                        checked={shadowSaveMismatches}
                        onChange={(e) => setShadowSaveMismatches(e.target.checked)}
                        data-testid="shadow-save-mismatches-checkbox"
                      />
                      <span>Save Mismatches Automatically</span>
                    </label>
                    <label className="studio-toggle-label">
                      <input
                        type="checkbox"
                        checked={shadowSaveMatches}
                        onChange={(e) => setShadowSaveMatches(e.target.checked)}
                        data-testid="shadow-save-matches-checkbox"
                      />
                      <span>Auto-save matches (cap 15)</span>
                    </label>
                  </div>
                  <div className="studio-muted" data-testid="shadow-autosave-note">
                    Off by default — use &apos;/&apos; (F key) or Directed Auto-Save for verified training data.
                  </div>
                </>
              )}

              {shadowPerGesture.length > 0 ? (
                <div className="scorecard-chips">
                  {shadowPerGesture.map((row) => (
                    <span
                      key={row.gesture}
                      className={`scorecard-chip ${row.hits === row.total ? 'is-ready' : 'is-amber'}`}
                    >
                      {STUDIO_LABELS[row.gesture]} {row.hits}/{row.total}
                    </span>
                  ))}
                </div>
              ) : null}

              {directedSavedCount >= 10 && (
                <button
                  type="button"
                  className="studio-btn studio-btn-accent directed-retrain-cta"
                  disabled={retrain.status === 'running'}
                  onClick={() => {
                    setDeepOptimize(true);
                    void handleRetrain();
                  }}
                >
                  Retrain Now (Deep M4) · {directedSavedCount} new Gold live clips
                </button>
              )}

              {mockMode && (
                <div className="studio-controls-row" style={{ flexWrap: 'wrap', gap: 6 }}>
                  <button
                    type="button"
                    className="studio-btn"
                    disabled={!shadowActive}
                    onClick={() =>
                      void gradeShadowTrial(
                        'wave',
                        0.85,
                        generateSyntheticRep('wave', 1500, 32, false),
                      )
                    }
                  >
                    Sim 85% Wave
                  </button>
                  <button
                    type="button"
                    className="studio-btn"
                    disabled={!shadowActive}
                    onClick={() =>
                      void gradeShadowTrial(
                        'push',
                        0.96,
                        generateSyntheticRep('push', 1500, 32, false),
                      )
                    }
                  >
                    Sim 96% Push
                  </button>
                  <button
                    type="button"
                    className="studio-btn"
                    disabled={!shadowActive}
                    onClick={() =>
                      void gradeShadowTrial(
                        'wave',
                        0.96,
                        generateSyntheticRep('wave', 1500, 32, false),
                      )
                    }
                  >
                    Sim 96% Wave
                  </button>
                  <button
                    type="button"
                    className="studio-btn"
                    disabled={!shadowActive}
                    data-testid="sim-sonar-match-btn"
                    onClick={() =>
                      void gradeShadowTrial(
                        'wave',
                        0.72,
                        generateSyntheticRep('wave', 1500, 32, false),
                        {
                          tsMs: Date.now(),
                          gesture: directedTargetRef.current,
                          confidence: 0.62,
                          gateStatus: 'Matched',
                          lastBurstId: 'mock_sonar_match',
                        },
                      )
                    }
                  >
                    Sim Sonar Match 62%
                  </button>
                </div>
              )}
            </div>
          )}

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
                  onClick={() => void handleSimDisturbance()}
                >
                  Sim Disturbance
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
            <button
              type="button"
              className="studio-btn"
              disabled={clutterBusy}
              onClick={() => void handleCaptureClutter()}
            >
              {clutterBusy ? 'Capturing Clutter…' : 'Record 12 s Fan / Room Clutter'}
            </button>
            <span className="studio-meta-chip" data-testid="clutter-count">
              {clutterNote || `Clutter clips: ${stats?.clutterClips ?? 0}`}
            </span>
          </div>
        </section>

        {/* Right Column: Instant Sync Counters, Per-Class Dots, Live Rep Log & Scorecard */}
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
            <label className="studio-field" style={{ width: 70 }}>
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
                onChange={(e) => {
                  const next = e.target.value as StudioTargetKey;
                  setSingleTarget(next);
                  if (!sessionRunning) setCurrentTarget(next);
                }}
              >
                {STUDIO_KEYS.map((k) => (
                  <option key={k} value={k}>
                    {STUDIO_LABELS[k]}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="studio-counters-strip" aria-label="Live session counters">
            <div className="studio-counter-card">
              <span>Saved</span>
              <span className="studio-counter-val is-ok" data-testid="counter-saved">
                {savedCounter}
              </span>
            </div>
            <div className="studio-counter-card">
              <span>Flagged</span>
              <span className="studio-counter-val is-err" data-testid="counter-flagged">
                {flaggedCounter}
              </span>
            </div>
            <div className="studio-counter-card">
              <span>Noise Paused</span>
              <span className="studio-counter-val is-warn" data-testid="counter-noise">
                {noisePausedCounter}
              </span>
            </div>
          </div>

          <div className="studio-section-title">
            <span>Phase 6.7 Gold Clips ({user})</span>
            <span>{stats?.totalClips ?? 0} verified</span>
          </div>

          {((stats?.excludedShadowCount ?? 0) + (stats?.excludedLowQualityCount ?? 0) > 0) && (
            <div className="studio-meta-chips" aria-label="Excluded clip notice">
              <span className="studio-meta-chip" data-testid="excluded-clips-pill">
                Excluded: {(stats?.excludedShadowCount ?? 0) + (stats?.excludedLowQualityCount ?? 0)} shadow/low-quality clips (untouched on disk)
              </span>
            </div>
          )}

          {(tierCountEntries.length > 0 || userCountEntries.length > 0) && (
            <div className="studio-meta-chips" aria-label="Dataset tier and user breakdown">
              {tierCountEntries.map(([t, c]) => (
                <span key={`tier-${t}`} className="studio-meta-chip">
                  {formatTierName(t)}: {c}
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
              const isRecording =
                currentTarget === k &&
                (sessionRunning || phase === 'capture' || phase === 'ready' || phase === 'waiting');
              const isFlashed = flashedRowKey === k;
              return (
                <div
                  key={k}
                  ref={(el) => {
                    rowRefs.current[k] = el;
                  }}
                  className={`progress-cell ${isRecording ? 'is-target' : ''} ${isFlashed ? 'is-saved-flash' : ''}`}
                  data-gesture={k}
                >
                  <div className="progress-cell-top">
                    <span>{STUDIO_LABELS[k]}</span>
                    {isRecording ? (
                      <span className="recording-chip">Recording</span>
                    ) : rRow ? (
                      <span className={`readiness-chip ${rRow.status}`}>
                        {Math.round(rRow.f1 * 100)}%
                      </span>
                    ) : null}
                  </div>
                  <div className="progress-cell-count">
                    {count}/{repsPerClass}
                  </div>
                  {repsPerClass <= 15 ? (
                    <div className="rep-dots" aria-hidden="true">
                      {Array.from({ length: repsPerClass }).map((_, idx) => (
                        <span
                          key={idx}
                          className={`rep-dot ${idx < count ? 'is-filled' : ''}`}
                        />
                      ))}
                    </div>
                  ) : (
                    <div className="progress-bar-track">
                      <div
                        className={`progress-bar-fill ${count >= repsPerClass ? 'is-ready' : ''}`}
                        style={{ width: `${pct.toFixed(0)}%` }}
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <div className="studio-section-title">
            <span>Live Rep Log</span>
            <span>Last {MAX_REP_LOG}</span>
          </div>
          <div className="rep-log" aria-label="Live rep log">
            {repLog.length === 0 ? (
              <div className="studio-muted">No attempts logged yet for {user}.</div>
            ) : (
              repLog.map((entry) => (
                <div
                  key={entry.id}
                  className={`rep-log-item ${
                    entry.kind === 'ok' ? 'is-ok' : entry.kind === 'noise' ? 'is-noise' : 'is-fail'
                  }`}
                >
                  <span className="rep-log-icon">
                    {entry.kind === 'ok' ? '✓' : entry.kind === 'noise' ? '⚠' : '✕'}
                  </span>
                  <span className="rep-log-text">{entry.text}</span>
                </div>
              ))
            )}
          </div>

          <div className="retrain-box" aria-label="Retrain and Readiness Scorecard">
            <div className="studio-section-title">
              <span>M4 MPS Retrain · Readiness Scorecard</span>
              <span>{retrain.status === 'running' ? `${retrain.elapsedSec.toFixed(0)}s` : retrain.stage}</span>
            </div>
            {isModelStale && (
              <div className="studio-stale-banner" data-testid="stale-model-banner">
                Model stale — retrain to include new clips &amp; fan clutter (
                {[
                  newClipsDelta > 0 ? `+${newClipsDelta} new clips` : '',
                  newClutterDelta > 0 ? `${newClutterDelta} clutter clips not yet trained` : '',
                ].filter(Boolean).join(', ')}
                )
              </div>
            )}
            <div className="studio-meta-chips">
              <span className="studio-meta-chip" data-testid="kinematics-count">
                3D Kinematics: {liveKinClips}/{liveTotalClips}
              </span>
              <span className="studio-meta-chip">
                Clutter Bank: {liveClutterClips}
              </span>
              {activeReadiness && ((activeReadiness.excludedShadowCount ?? 0) + (activeReadiness.excludedLowQualityCount ?? 0) > 0) && (
                <span className="studio-meta-chip" data-testid="scorecard-excluded-chip">
                  Excluded: {activeReadiness.excludedShadowCount ?? 0} shadow · {activeReadiness.excludedLowQualityCount ?? 0} low-q
                </span>
              )}
            </div>
            <div className="studio-mode-switch" role="radiogroup" aria-label="Retrain optimization mode">
              <button
                type="button"
                role="radio"
                aria-checked={!deepOptimize}
                className={`studio-mode-btn ${!deepOptimize ? 'is-active' : ''}`}
                onClick={() => setDeepOptimize(false)}
              >
                Fast Retrain (~45 s)
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={deepOptimize}
                className={`studio-mode-btn ${deepOptimize ? 'is-active' : ''}`}
                onClick={() => setDeepOptimize(true)}
              >
                Deep Optimize (M4 MPS, ~3–5 min)
              </button>
            </div>
            <div className="studio-controls-row">
              <button
                type="button"
                className="studio-btn studio-btn-accent"
                disabled={retrain.status === 'running'}
                onClick={() => void handleRetrain()}
              >
                {retrain.status === 'running'
                  ? 'Training…'
                  : deepOptimize
                    ? 'Deep Optimize Model (M4 MPS)'
                    : 'Train Model (M4 MPS)'}
              </button>
              <button
                type="button"
                className="studio-btn"
                disabled={quickRefreshBusy || retrain.status === 'running'}
                onClick={() => void handleQuickRefresh()}
                data-testid="quick-refresh-btn"
              >
                {quickRefreshBusy ? 'Refreshing…' : 'Quick Refresh (~12 s)'}
              </button>
              <button
                type="button"
                className="studio-btn"
                onClick={() => void handleSyncRoomLock()}
              >
                {syncMessage || 'Sync to Live Viva Lock'}
              </button>
            </div>
            {quickRefreshNote && (
              <div className="studio-muted" data-testid="quick-refresh-note">
                {quickRefreshNote}
              </div>
            )}

            {activeReadiness ? (
              <>
                <div className="scorecard-kpis">
                  <div className="scorecard-kpi">
                    <div className="scorecard-kpi-label">{activeReadiness.evaluationHeads?.length === 3 ? "Fast heads F1" : "5-Fold F1"}</div>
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
                <div className="scorecard-chips" aria-label="Per-gesture readiness breakdown">
                  {activeReadiness.perClass.map((row) => {
                    const confTag =
                      row.f1 < 0.85 && row.topConfusion && row.topConfusion !== 'none'
                        ? ` → ${formatClipLabel(row.topConfusion)}`
                        : '';
                    return (
                      <span
                        key={row.gesture}
                        className={`scorecard-chip is-${row.status}`}
                        title={`${formatClipLabel(row.gesture)}: ${(row.f1 * 100).toFixed(1)}% (${row.count} clips)${confTag}`}
                      >
                        {formatClipLabel(row.gesture)} {Math.round(row.f1 * 100)}%{confTag}
                      </span>
                    );
                  })}
                </div>
                <div className="studio-controls-row">
                  <button
                    type="button"
                    className="studio-btn"
                    onClick={() => {
                      setSessionMode('weak');
                      setSessionRunning(true);
                    }}
                    disabled={
                      sessionRunning ||
                      activeReadiness.perClass.every((r) => r.f1 >= 0.85)
                    }
                  >
                    Top Up Weak (&lt;85%)
                  </button>
                  {perTierFprEntries.map(([t, fpr]) => (
                    <span key={`fpr-${t}`} className="studio-meta-chip">
                      {formatTierName(t)} FPR: {fpr.toFixed(1)}%
                    </span>
                  ))}
                </div>
                {((activeReadiness.flaggedBadClips?.length ?? 0) > 0 || (stats?.quarantinedCount ?? activeReadiness.quarantinedCount ?? 0) > 0) && (
                  <div className="studio-suspect-box" data-testid="suspect-clips-box">
                    <div className="studio-section-title">
                      <span>{activeReadiness.flaggedBadClips?.length ?? 0} Suspect Clips Flagged</span>
                      <span>{stats?.quarantinedCount ?? activeReadiness.quarantinedCount ?? 0} quarantined</span>
                    </div>
                    {(activeReadiness.flaggedBadClips?.length ?? 0) > 0 && (
                      <div className="studio-suspect-list">
                        {(activeReadiness.flaggedBadClips ?? []).slice(0, 5).map((clip) => (
                          <div key={clip.clipId} className="studio-suspect-row">
                            <span className="studio-suspect-id">{clip.clipId}</span>
                            <span>
                              {formatClipLabel(clip.trueLabel)} → {formatClipLabel(clip.predLabel)} · {Math.round(clip.trueProb * 100)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="studio-controls-row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="studio-btn"
                        disabled={quarantineBusy || (activeReadiness.flaggedBadClips?.length ?? 0) === 0}
                        onClick={() =>
                          void handleQuarantineAction(
                            'quarantine',
                            (activeReadiness.flaggedBadClips ?? []).map((c) => c.clipId),
                          )
                        }
                        data-testid="quarantine-flagged-btn"
                      >
                        Quarantine Flagged (Non-Destructive)
                      </button>
                      <button
                        type="button"
                        className="studio-btn"
                        disabled={quarantineBusy || (stats?.quarantinedCount ?? activeReadiness.quarantinedCount ?? 0) === 0}
                        onClick={() => void handleQuarantineAction('restore')}
                        data-testid="restore-quarantine-btn"
                      >
                        Restore All
                      </button>
                    </div>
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
