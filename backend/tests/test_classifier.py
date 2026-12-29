"""Tests for `DSPKinematicClassifier` (all 8 gestures) and calm `PresenceTracker` hysteresis."""

from __future__ import annotations

import math

from ping_backend.classifier import DSPKinematicClassifier, KinematicSample
from ping_backend.config import ENVIRONMENT_PROFILES, SonarConfig
from ping_backend.schemas import PING_GESTURES
from ping_backend.tracker import HandAndPresenceTracker


def _feed(clf: DSPKinematicClassifier, samples: list[KinematicSample]) -> tuple[str, dict[str, float]]:
    clf.reset()
    prof = ENVIRONMENT_PROFILES["balanced"]
    out = None
    for s in samples:
        out = clf.update(s, profile=prof)
    assert out is not None
    total = sum(out.class_probabilities[g] for g in PING_GESTURES)
    assert abs(total - 1.0) < 1e-4
    return out.gesture, out.class_probabilities


def test_classifier_distinguishes_all_8_gestures() -> None:
    dt = 0.04
    clf = DSPKinematicClassifier()

    # 1. Idle
    idle_seq = [KinematicSample(i * dt, None, 0.0, 0.6, 0.0, hand_locked=False) for i in range(25)]
    g, _ = _feed(clf, idle_seq)
    assert g == "idle"

    # 2. Wave (~2.1 Hz oscillating push/pull)
    wave_seq = []
    for i in range(44):
        t = i * dt
        cm = 35.0 + 7.5 * math.sin(2.0 * math.pi * 2.1 * t)
        vel = -7.5 * 2.0 * math.pi * 2.1 * math.cos(2.0 * math.pi * 2.1 * t)
        wave_seq.append(KinematicSample(t, cm, vel, 7.5, 0.08, hand_locked=True))
    g, _ = _feed(clf, wave_seq)
    assert g == "wave", f"expected wave, got {g}"

    # 3. Push (strong approach: cm decreases >= 10 cm, +vel)
    push_seq = [
        KinematicSample(i * dt, 56.0 - i * 1.1, 27.5, 8.2, 0.07, hand_locked=True) for i in range(24)
    ]
    g, _ = _feed(clf, push_seq)
    assert g == "push", f"expected push, got {g}"

    # 4. Pull (strong recede: cm increases >= 10 cm, -vel)
    pull_seq = [
        KinematicSample(i * dt, 24.0 + i * 1.1, -27.5, 8.2, 0.07, hand_locked=True) for i in range(24)
    ]
    g, _ = _feed(clf, pull_seq)
    assert g == "pull", f"expected pull, got {g}"

    # 5. Hold (steady near 30 cm > 450 ms)
    hold_seq = [
        KinematicSample(
            i * dt,
            30.0 + 0.3 * math.sin(i * 0.2),
            1.5 * math.cos(i * 0.2),
            7.2,
            0.06,
            hand_locked=True,
        )
        for i in range(28)
    ]
    g, _ = _feed(clf, hold_seq)
    assert g == "hold", f"expected hold, got {g}"

    # 6. Double tap (two brief spikes separated by ~320 ms)
    dtap_seq = []
    for i in range(30):
        t = i * dt
        if 0.20 <= t <= 0.34 or 0.64 <= t <= 0.78:
            dtap_seq.append(KinematicSample(t, 24.0, 22.0, 8.5, 0.05, hand_locked=True))
        else:
            dtap_seq.append(KinematicSample(t, None, 0.0, 0.5, 0.0, hand_locked=False))
    clf.reset()
    seen_dtap = set()
    for s in dtap_seq:
        seen_dtap.add(clf.update(s, profile=ENVIRONMENT_PROFILES["balanced"]).gesture)
    assert "double_tap" in seen_dtap, f"expected double_tap, saw {seen_dtap}"

    # 7. Orbit (smooth ~0.72 Hz periodic range + spread modulation)
    orbit_seq = []
    for i in range(44):
        t = i * dt
        cm = 38.0 + 5.5 * math.sin(2.0 * math.pi * 0.72 * t)
        vel = -5.5 * 2.0 * math.pi * 0.72 * math.cos(2.0 * math.pi * 0.72 * t)
        orbit_seq.append(KinematicSample(t, cm, vel, 7.2, 0.11, hand_locked=True))
    g, _ = _feed(clf, orbit_seq)
    assert g == "orbit", f"expected orbit, got {g}"

    # 8. Swipe (single fast transient spike < 300 ms, waits past double-tap window)
    swipe_seq = []
    for i in range(32):
        t = i * dt
        if 0.44 <= t <= 0.64:
            swipe_seq.append(KinematicSample(t, 32.0, 18.0, 8.8, 0.08, hand_locked=True))
        else:
            swipe_seq.append(KinematicSample(t, None, 0.0, 0.4, 0.0, hand_locked=False))
    clf.reset()
    seen_swipe = set()
    for s in swipe_seq:
        seen_swipe.add(clf.update(s, profile=ENVIRONMENT_PROFILES["balanced"]).gesture)
    assert "swipe" in seen_swipe, f"expected swipe, saw {seen_swipe}"


def test_presence_tracker_hysteresis_prevents_flicker() -> None:
    tracker = HandAndPresenceTracker(SonarConfig())
    tracker.reset(start_absent=True)

    # Single noisy frame must NOT wake
    assert tracker.update_presence_only(5.0, 0.04) == "absent"

    # Sustained presence >= 0.25 s -> approaching, then >= 0.60 s -> seated
    state = "absent"
    for _ in range(9):
        state = tracker.update_presence_only(4.5, 0.04)
    assert state == "approaching"
    for _ in range(18):
        state = tracker.update_presence_only(4.5, 0.04)
    assert state == "seated"

    # 2.5 s quiet pause MUST stay seated (calm >= 6.0 s hysteresis!)
    for _ in range(62):
        state = tracker.update_presence_only(0.4, 0.04)
    assert state == "seated"

    # >= 6.0 s total quiet -> leaving -> >= 1.5 s -> absent
    for _ in range(100):
        state = tracker.update_presence_only(0.2, 0.04)
    assert state == "leaving"
    for _ in range(42):
        state = tracker.update_presence_only(0.2, 0.04)
    assert state == "absent"
