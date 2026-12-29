import { useEffect, useRef, useState } from 'react';
import { ALL_EMOJI_ENTRIES, EMOJI_ASSETS } from '../constants/emojis';
import type { PingTelemetry, StageVisualState } from '../types/telemetry';
import { clamp, clampDt, createSpring, organicSway, stepSpring } from '../utils/springs';
import { CalibrationRing } from './CalibrationRing';

const POP_SPRING = { omega: 18.5, zeta: 0.62 };
const MOVE_SPRING = { omega: 11.5, zeta: 0.72 };
const SCALE_SPRING = { omega: 12.0, zeta: 0.74 };
const ROT_SPRING = { omega: 11.0, zeta: 0.66 };
const OPACITY_SPRING = { omega: 14.0, zeta: 1.0 };

interface EmojiStageProps {
  visualState: StageVisualState;
  calibrating: boolean;
  calibrationProgress: number;
  telemetryRef: React.MutableRefObject<PingTelemetry>;
  calibrationDonePulseRef: React.MutableRefObject<number>;
  hudHidden: boolean;
}

/**
 * Hero centerpiece rendering Microsoft Animated Fluent Emojis with
 * Telegram-smooth spring cross-fades, continuous breathing sync,
 * hand-depth parallax, and action-specific micro-choreography.
 *
 * Zero React `setState` inside `requestAnimationFrame`.
 */
export function EmojiStage({
  visualState,
  calibrating,
  calibrationProgress,
  telemetryRef,
  calibrationDonePulseRef,
  hudHidden,
}: EmojiStageProps) {
  const [prevVisualState, setPrevVisualState] = useState<StageVisualState | null>(null);
  const lastStateRef = useRef<StageVisualState>(visualState);
  const stateEnteredAtRef = useRef<number>(performance.now());
  const prevCalPulseRef = useRef<number>(calibrationDonePulseRef.current);
  const calPulseTimeRef = useRef<number>(99);

  const motionWrapRef = useRef<HTMLDivElement>(null);
  const activeImgRef = useRef<HTMLImageElement>(null);
  const prevImgRef = useRef<HTMLImageElement>(null);

  // Pre-allocated mutable spring bank
  const springsRef = useRef({
    popScale: createSpring(1),
    x: createSpring(0),
    y: createSpring(0),
    rot: createSpring(0),
    actionScale: createSpring(1),
    opacity: createSpring(1),
    activeAlpha: createSpring(1),
    prevAlpha: createSpring(0),
  });

  // Preload all 10 vendored Animated Fluent Emojis once so state swaps never flash
  useEffect(() => {
    for (const entry of ALL_EMOJI_ENTRIES) {
      const img = new Image();
      img.decoding = 'async';
      img.src = entry.src;
    }
  }, []);

  // Trigger Telegram-style elastic pop cross-fade on visualState change
  useEffect(() => {
    if (visualState === lastStateRef.current) return;
    const outgoing = lastStateRef.current;
    lastStateRef.current = visualState;
    stateEnteredAtRef.current = performance.now();
    setPrevVisualState(outgoing);

    const s = springsRef.current;
    s.popScale.value = 0.78;
    s.popScale.velocity = 1.9;
    s.activeAlpha.value = 0;
    s.activeAlpha.velocity = 0;
    s.prevAlpha.value = 1;
    s.prevAlpha.velocity = 0;

    if (visualState === 'swipe') {
      s.x.value = -42;
      s.x.velocity = 260;
    }

    const timer = window.setTimeout(() => {
      setPrevVisualState((curr) => (curr === outgoing ? null : curr));
    }, 300);
    return () => window.clearTimeout(timer);
  }, [visualState]);

  // 60 FPS spring transform driver — zero React re-renders
  useEffect(() => {
    let rafId = 0;
    let lastNow = performance.now();

    const frame = (now: number) => {
      const dt = clampDt((now - lastNow) / 1000);
      lastNow = now;
      const elapsed = now / 1000;
      const stateT = Math.max(0, (now - stateEnteredAtRef.current) / 1000);
      const t = telemetryRef.current;
      const s = springsRef.current;

      // Single crisp confirmation pulse when room calibration completes
      if (calibrationDonePulseRef.current !== prevCalPulseRef.current) {
        prevCalPulseRef.current = calibrationDonePulseRef.current;
        calPulseTimeRef.current = 0;
      }
      calPulseTimeRef.current += dt;

      // Continuous breathing scale (1.00 -> 1.035) while seated
      const breathWave = 0.5 + 0.5 * Math.sin(t.breathingPhase);
      const isAbsent = t.presenceState === 'absent' || t.presenceState === 'leaving';
      const breathScale = t.calibrating
        ? 1 + breathWave * 0.015
        : isAbsent
          ? 1 + breathWave * 0.02
          : 1 + breathWave * 0.035;

      // Continuous hand depth parallax (+6% near 15 cm, neutral at 50 cm)
      let depthScale = 1.0;
      if (!isAbsent && !t.calibrating && t.handCm !== null) {
        const delta = clamp((50 - t.handCm) / 35, -0.45, 1.0);
        depthScale = 1 + delta * 0.06;
      }

      const sway = organicSway(elapsed);

      let targetX = sway.x * 2.5;
      let targetY = sway.y * 3.5;
      let targetRot = sway.roll * 1.2;
      let targetActionScale = 1.0;
      let targetOpacity = 1.0;

      if (t.calibrating) {
        targetX = sway.x * 1.2;
        targetY = Math.sin(elapsed * 1.8) * 3.0;
        targetRot = -7.0 + Math.sin(elapsed * 1.2) * 1.4;
        targetActionScale = 0.96;
      } else if (isAbsent) {
        targetX = 0;
        targetY = Math.sin(elapsed * 0.9) * 5.0;
        targetRot = Math.sin(elapsed * 0.65) * 1.8;
        targetActionScale = 0.94;
        targetOpacity = 0.78;
      } else {
        switch (t.gesture) {
          case 'wave': {
            const buoy = Math.sin(stateT * 5.4) * 5.5;
            const tilt = Math.sin(stateT * 6.2) * 6.5 * Math.exp(-stateT * 0.35);
            targetY = -6 + buoy;
            targetRot = -7 + tilt;
            targetActionScale = 1.03;
            break;
          }
          case 'push': {
            const velFactor = clamp(Math.abs(t.handVelCms) / 60, 0.45, 1.25);
            const recoil = Math.exp(-stateT * 2.4);
            targetActionScale = 1 - 0.14 * velFactor * recoil;
            targetRot = -6.5 * recoil;
            targetY = 6 * recoil;
            break;
          }
          case 'pull': {
            const env = stateT < 0.25 ? stateT / 0.25 : Math.exp(-(stateT - 0.25) * 1.3);
            targetActionScale = 1 + 0.1 * env;
            targetY = -11 * env;
            targetRot = 3.5 * env;
            break;
          }
          case 'hold': {
            targetX = Math.cos(elapsed * 1.3) * 2.2;
            targetY = Math.sin(elapsed * 1.9) * 2.6;
            targetRot = Math.sin(elapsed * 0.9) * 1.1;
            targetActionScale = 1.02;
            break;
          }
          case 'double_tap': {
            const b1 = stateT < 0.22 ? Math.sin((stateT / 0.22) * Math.PI) : 0;
            const b2 =
              stateT >= 0.26 && stateT < 0.48
                ? Math.sin(((stateT - 0.26) / 0.22) * Math.PI)
                : 0;
            const pulse = b1 + b2 * 0.82;
            targetY = -22 * pulse;
            targetActionScale = 1 + 0.065 * pulse;
            targetRot = b1 * -4.0 + b2 * 3.5;
            break;
          }
          case 'orbit': {
            const angle = stateT * 2.7;
            targetX = Math.cos(angle) * 18;
            targetY = Math.sin(angle) * 14;
            targetRot = Math.cos(angle) * 6;
            targetActionScale = 1.03;
            break;
          }
          case 'swipe': {
            const glide = Math.exp(-stateT * 3.2);
            targetX = Math.sin(stateT * 6.5) * 14 * glide + 18 * (1 - Math.exp(-stateT * 5)) * glide;
            targetRot = 9.0 * glide;
            targetActionScale = 1.02;
            break;
          }
          case 'idle':
          default:
            break;
        }
      }

      // Confirmation pulse when calibration finishes
      if (calPulseTimeRef.current < 0.45) {
        const p = calPulseTimeRef.current / 0.45;
        targetActionScale *= 1 + Math.sin(p * Math.PI) * 0.09;
      }

      const popScale = stepSpring(s.popScale, 1.0, dt, POP_SPRING);
      const x = stepSpring(s.x, targetX, dt, MOVE_SPRING);
      const y = stepSpring(s.y, targetY, dt, MOVE_SPRING);
      const rot = stepSpring(s.rot, targetRot, dt, ROT_SPRING);
      const actionScale = stepSpring(s.actionScale, targetActionScale, dt, SCALE_SPRING);
      const baseOpacity = stepSpring(s.opacity, targetOpacity, dt, OPACITY_SPRING);
      const activeAlpha = clamp(stepSpring(s.activeAlpha, 1, dt, { omega: 20, zeta: 1 }), 0, 1);
      const prevAlpha = clamp(stepSpring(s.prevAlpha, 0, dt, { omega: 18, zeta: 1 }), 0, 1);

      const finalScale = popScale * actionScale * breathScale * depthScale;

      if (motionWrapRef.current) {
        motionWrapRef.current.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0) scale(${finalScale.toFixed(4)}) rotate(${rot.toFixed(2)}deg)`;
        motionWrapRef.current.style.opacity = baseOpacity.toFixed(3);
      }
      if (activeImgRef.current) {
        activeImgRef.current.style.opacity = activeAlpha.toFixed(3);
      }
      if (prevImgRef.current) {
        prevImgRef.current.style.opacity = prevAlpha.toFixed(3);
      }

      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [calibrationDonePulseRef, telemetryRef]);

  const currentAsset = EMOJI_ASSETS[visualState];
  const prevAsset = prevVisualState ? EMOJI_ASSETS[prevVisualState] : null;
  const showTitle = visualState !== 'absent' && !hudHidden;

  return (
    <section className="hero-stage" aria-live="polite" aria-label={`Ping state: ${currentAsset.stageTitle}`}>
      <div className="hero-center-anchor">
        <CalibrationRing visible={calibrating} progress={calibrationProgress} />

        <div ref={motionWrapRef} className="hero-emoji-motion">
          {prevAsset && prevAsset.state !== currentAsset.state && (
            <img
              ref={prevImgRef}
              key={`prev-${prevAsset.state}`}
              src={prevAsset.src}
              alt=""
              aria-hidden="true"
              className="hero-emoji-img hero-emoji-prev"
              draggable={false}
            />
          )}
          <img
            ref={activeImgRef}
            key={`active-${currentAsset.state}`}
            src={currentAsset.src}
            alt={currentAsset.alt}
            className="hero-emoji-img"
            draggable={false}
          />
        </div>
      </div>

      <p className={`hero-state-title ${showTitle ? '' : 'is-hidden'}`}>
        {currentAsset.stageTitle}
      </p>
    </section>
  );
}
