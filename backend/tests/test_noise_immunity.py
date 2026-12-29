"""Phase 2.5 stress tests: loud-room zero false positives, latch stability, auto-env, latency."""

from __future__ import annotations

import math

import numpy as np

from ping_backend.classifier import DSPKinematicClassifier, KinematicSample
from ping_backend.config import ENVIRONMENT_PROFILES, EnvironmentMode, EnvironmentName, SonarConfig
from ping_backend.server import PingPipelineRuntime
from ping_backend.sonar_engine import MockSonarSource, SonarEngine


def _run_idle_stress(env_mode: EnvironmentMode) -> tuple[list[str], int, int, list[float]]:
    cfg = SonarConfig(
        warmup_frames=6,
        lock_frames=6,
        startup_calibration_sec=1.2,
        environment_mode=env_mode,
        mock_audio=True,
    )
    rt = PingPipelineRuntime(cfg)
    assert rt.engine.mock_source is not None
    src = rt.engine.mock_source
    src.set_noise_profile("loud")
    src.set_target(None)
    rt.engine.start()

    # Run lock + startup calibration
    for i in range(60):
        rt._step_once(src.next_frame(), timestamp=i * 0.04)

    # 10 full seconds (250 frames) of loud speech/traffic + 5 sharp claps, NO hand present
    clap_frames = {25, 70, 120, 175, 220}
    gestures: list[str] = []
    gated_count = 0
    locked_count = 0
    latencies: list[float] = []

    for j in range(250):
        if j in clap_frames:
            src.inject_clap(0.95)
        tel = rt._step_once(src.next_frame(), timestamp=(60 + j) * 0.04)
        gestures.append(tel.gesture)
        if tel.noiseGated:
            gated_count += 1
        if tel.handLocked:
            locked_count += 1
        latencies.append(tel.latencyMs)

    rt.engine.stop()
    return gestures, gated_count, locked_count, latencies


def test_loud_room_idle_zero_false_positives() -> None:
    for mode in ("auto", "loud"):
        gestures, gated_count, locked_count, latencies = _run_idle_stress(mode)  # type: ignore[arg-type]
        non_idle = [g for g in gestures if g != "idle"]
        assert len(non_idle) == 0, f"mode={mode}: false gesture triggers: {set(non_idle)}"
        assert gated_count >= 3, f"mode={mode}: expected claps to trigger noiseGated, got {gated_count}"
        assert locked_count == 0, f"mode={mode}: expected 0 false hand locks, got {locked_count}"
        p95 = float(np.percentile(latencies, 95))
        assert p95 < 15.0, f"mode={mode}: expected p95 latency < 15 ms, got {p95:.2f} ms"


def test_gesture_accuracy_and_latch_stability_across_all_environments() -> None:
    dt = 0.04
    for env in ("quiet", "balanced", "loud"):
        prof = ENVIRONMENT_PROFILES[env]  # type: ignore[index]
        clf = DSPKinematicClassifier()

        # Verify wave triggers smoothly and stays latched without twitching
        transitions = 0
        prev = "idle"
        saw_wave = False
        for i in range(60):
            t = i * dt
            if i < 42:
                cm = 35.0 + 7.5 * math.sin(2.0 * math.pi * 2.1 * t)
                vel = -7.5 * 2.0 * math.pi * 2.1 * math.cos(2.0 * math.pi * 2.1 * t)
                sample = KinematicSample(t, cm, vel, prof.peak_z_thresh + 1.5, 0.08, hand_locked=True)
            else:
                sample = KinematicSample(t, None, 0.0, 0.5, 0.0, hand_locked=False)
            res = clf.update(sample, profile=prof)
            if res.gesture != prev:
                transitions += 1
                prev = res.gesture
            if res.gesture == "wave":
                saw_wave = True
        assert saw_wave, f"env={env}: expected wave"
        assert transitions <= 2, f"env={env}: expected zero flicker (<=2 transitions), got {transitions}"

        # Verify push latches cleanly and post-push return does NOT immediately false-fire pull
        clf.reset()
        fired: list[str] = []
        for i in range(60):
            t = i * dt
            if i < 20:
                sample = KinematicSample(t, 56.0 - i * 1.2, 30.0, prof.peak_z_thresh + 2.0, 0.07, hand_locked=True)
            elif 22 <= i < 36:
                # Hand pulls back right after push during latch/cooldown
                sample = KinematicSample(t, 32.0 + (i - 22) * 1.2, -30.0, prof.peak_z_thresh + 2.0, 0.07, hand_locked=True)
            else:
                sample = KinematicSample(t, None, 0.0, 0.4, 0.0, hand_locked=False)
            res = clf.update(sample, profile=prof)
            if res.gesture != "idle" and (not fired or fired[-1] != res.gesture):
                fired.append(res.gesture)
        assert fired == ["push"], f"env={env}: expected latched ['push'] only, got {fired}"

        # Verify hold & pull trigger cleanly under every profile
        for label in ("pull", "hold"):
            clf.reset()
            seen = set()
            for i in range(36):
                t = i * dt
                if label == "pull":
                    cm = 24.0 + i * 1.15
                    vel = -28.0
                else:
                    cm = 30.0 + 0.25 * math.sin(i * 0.2)
                    vel = 1.2 * math.cos(i * 0.2)
                res = clf.update(
                    KinematicSample(t, cm, vel, prof.peak_z_thresh + 2.0, 0.06, hand_locked=True),
                    profile=prof,
                )
                seen.add(res.gesture)
            assert label in seen, f"env={env}: expected {label}, saw {seen}"


def test_auto_environment_switches_quiet_loud_quiet_without_oscillation() -> None:
    cfg = SonarConfig(
        warmup_frames=4,
        lock_frames=4,
        startup_calibration_sec=0.0,
        environment_mode="auto",
        mock_audio=True,
    )
    engine = SonarEngine(cfg)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=123)
    src.set_target(None)

    # 4 s quiet -> should settle to quiet
    t = 0.0
    env_history: list[EnvironmentName] = []
    for _ in range(110):
        env_history.append(engine.process_frame(src.next_frame(), timestamp=t).active_environment)
        t += 0.04
    assert env_history[-1] == "quiet"

    # Brief 0.6 s loud burst must NOT prematurely flip mode (2.0 s hysteresis)
    src.set_noise_profile("loud")
    for _ in range(15):
        env = engine.process_frame(src.next_frame(), timestamp=t).active_environment
        t += 0.04
    assert env == "quiet"

    # Sustained 5.5 s loud noise -> must transition cleanly to loud
    for _ in range(140):
        env = engine.process_frame(src.next_frame(), timestamp=t).active_environment
        t += 0.04
    assert env == "loud"

    # Sustained 5.5 s quiet again -> must return calmly to quiet
    src.set_noise_profile("quiet")
    for _ in range(140):
        env = engine.process_frame(src.next_frame(), timestamp=t).active_environment
        t += 0.04
    assert env == "quiet"
