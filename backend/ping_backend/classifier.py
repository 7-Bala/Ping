"""Abstract gesture classifier interface and calm, latched Phase 2.5 DSP kinematic baseline."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import ENVIRONMENT_PROFILES, EnvironmentProfile
from .schemas import PING_GESTURES, PingGesture

TRANSIENT_GESTURES: frozenset[PingGesture] = frozenset({"push", "pull", "double_tap", "swipe"})
SUSTAINED_GESTURES: frozenset[PingGesture] = frozenset({"wave", "hold", "orbit"})


@dataclass(slots=True)
class KinematicSample:
    """Single-frame kinematic feature vector consumed by gesture classifiers."""

    timestamp: float
    hand_cm: float | None
    hand_vel_cms: float  # + approaching, - receding
    energy_z: float
    spectral_spread: float
    present: bool = True
    calibrating: bool = False
    hand_locked: bool = True
    noise_gated: bool = False


@dataclass(slots=True)
class ClassificationResult:
    gesture: PingGesture
    confidence: float
    class_probabilities: dict[PingGesture, float]


def _softmax(scores: dict[PingGesture, float], temperature: float = 0.65) -> dict[PingGesture, float]:
    max_s = max(scores.values())
    exps = {g: math.exp((scores[g] - max_s) / max(0.05, temperature)) for g in PING_GESTURES}
    total = sum(exps.values()) or 1.0
    return {g: exps[g] / total for g in PING_GESTURES}


class BaseGestureClassifier(ABC):
    """Drop-in classifier interface for Phase 2 DSP baseline and Phase 3 PingNet ONNX."""

    @abstractmethod
    def update(
        self,
        sample: KinematicSample,
        profile: EnvironmentProfile | None = None,
    ) -> ClassificationResult:
        """Classifies the current frame using rolling temporal context."""

    @abstractmethod
    def reset(self) -> None:
        """Clears rolling state buffers, latches, and cooldowns."""


class DSPKinematicClassifier(BaseGestureClassifier):
    """Calm, latched, noise-immune kinematic gesture classifier (1.6 s rolling window)."""

    def __init__(
        self,
        window_sec: float = 1.6,
        sustained_release_sec: float = 0.40,
    ) -> None:
        self.window_sec = window_sec
        self.sustained_release_sec = sustained_release_sec
        self._history: deque[KinematicSample] = deque()
        self._active_gesture: PingGesture = "idle"
        self._latch_until: float = -10.0
        self._cooldown_until: float = -10.0
        self._pending_gesture: PingGesture = "idle"
        self._pending_count: int = 0
        self._sustained_missing_since: float | None = None
        self._last_probs: dict[PingGesture, float] = _softmax(
            {g: (3.2 if g == "idle" else 0.0) for g in PING_GESTURES}
        )

    def reset(self) -> None:
        self._history.clear()
        self._active_gesture = "idle"
        self._latch_until = -10.0
        self._cooldown_until = -10.0
        self._pending_gesture = "idle"
        self._pending_count = 0
        self._sustained_missing_since = None
        self._last_probs = _softmax({g: (3.2 if g == "idle" else 0.0) for g in PING_GESTURES})

    def _idle_result(self) -> ClassificationResult:
        probs = _softmax({g: (3.8 if g == "idle" else 0.0) for g in PING_GESTURES})
        self._last_probs = probs
        return ClassificationResult("idle", 1.0, probs)

    def update(
        self,
        sample: KinematicSample,
        profile: EnvironmentProfile | None = None,
    ) -> ClassificationResult:
        prof = profile or ENVIRONMENT_PROFILES["balanced"]
        now = sample.timestamp

        # Startup/manual calibration & absent state always output calm idle (confidence=1.0)
        if sample.calibrating or not sample.present:
            self.reset()
            return self._idle_result()

        # Loud transient / clap blanking: hold latched state cleanly, do not append poison frame
        if sample.noise_gated:
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(self._last_probs[self._active_gesture]),
                class_probabilities=dict(self._last_probs),
            )

        self._history.append(sample)
        cutoff = now - self.window_sec
        while self._history and self._history[0].timestamp < cutoff:
            self._history.popleft()

        scores = self._compute_scores(now, prof)
        probs = _softmax(scores)
        self._last_probs = probs

        best_gesture: PingGesture = max(PING_GESTURES, key=lambda g: scores[g])
        best_conf = float(probs[best_gesture])

        # 1. Visual gesture latch holds active emoji cleanly without mid-animation twitching
        if self._active_gesture != "idle" and now < self._latch_until:
            if best_gesture == self._active_gesture:
                self._sustained_missing_since = None
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=max(float(probs[self._active_gesture]), prof.min_confidence),
                class_probabilities=probs,
            )

        # 2. Active transient gesture finished latch -> enter calm return-to-idle cooldown
        if self._active_gesture in TRANSIENT_GESTURES and now >= self._latch_until:
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            self._cooldown_until = now + (prof.cooldown_ms / 1000.0)
            self._history.clear()
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 3. Sustained gesture stays active while motion continues, releases after ~400 ms stop
        if self._active_gesture in SUSTAINED_GESTURES:
            if best_gesture == self._active_gesture and sample.hand_locked:
                self._sustained_missing_since = None
                return ClassificationResult(
                    gesture=self._active_gesture,
                    confidence=float(probs[self._active_gesture]),
                    class_probabilities=probs,
                )
            if self._sustained_missing_since is None:
                self._sustained_missing_since = now
            elif now - self._sustained_missing_since >= self.sustained_release_sec:
                self._active_gesture = "idle"
                self._sustained_missing_since = None
                self._pending_gesture = "idle"
                self._pending_count = 0
                self._cooldown_until = now + 0.20
                return ClassificationResult("idle", float(probs["idle"]), probs)
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=float(probs[self._active_gesture]),
                class_probabilities=probs,
            )

        # 4. In refractory cooldown after transient gesture (prevents post-push return false pull)
        if now < self._cooldown_until:
            self._pending_gesture = "idle"
            self._pending_count = 0
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 5. Multi-frame confirmation + hand_locked + confidence gate before firing any gesture
        # Note: double_tap/swipe resolve right after their transient pulse ends, so they check
        # locked cluster evidence inside `_compute_scores` instead of requiring hand_locked on the
        # trailing empty confirmation frame.
        pulse_verified = best_gesture in ("double_tap", "swipe")
        if best_gesture != "idle" and (sample.hand_locked or pulse_verified) and best_conf >= prof.min_confidence:
            if best_gesture == self._pending_gesture:
                self._pending_count += 1
            else:
                self._pending_gesture = best_gesture
                self._pending_count = 1

            needed = max(2, prof.min_confirm_frames - 1) if pulse_verified else prof.min_confirm_frames
            if self._pending_count >= needed:
                self._active_gesture = best_gesture
                self._latch_until = now + (prof.latch_ms / 1000.0)
                self._sustained_missing_since = None
                self._pending_count = 0
                self._pending_gesture = "idle"
        else:
            self._pending_gesture = "idle"
            self._pending_count = 0

        return ClassificationResult(
            gesture=self._active_gesture,
            confidence=float(probs[self._active_gesture]),
            class_probabilities=probs,
        )

    def _compute_scores(self, now: float, prof: EnvironmentProfile) -> dict[PingGesture, float]:
        scores: dict[PingGesture, float] = {g: 0.0 for g in PING_GESTURES}
        scores["idle"] = 1.6

        hist = list(self._history)
        if len(hist) < 3:
            return scores

        z_gate = max(2.8, prof.peak_z_thresh * 0.65)
        active = [s for s in hist if s.hand_cm is not None and s.hand_locked and s.energy_z >= z_gate]
        if not active:
            return scores

        times = np.array([s.timestamp for s in active], dtype=np.float64)
        cms = np.array([s.hand_cm for s in active], dtype=np.float64)
        vels = np.array([s.hand_vel_cms for s in active], dtype=np.float64)
        spreads = np.array([s.spectral_spread for s in active], dtype=np.float64)

        dur = float(times[-1] - times[0])
        active_frac = len(active) / max(1, len(hist))
        cm_range = float(np.max(cms) - np.min(cms))
        cm_mean = float(np.mean(cms))
        cm_std = float(np.std(cms))
        vel_std = float(np.std(vels))
        vel_mean = float(np.mean(vels))
        net_delta = float(cms[0] - cms[-1])  # + approached closer, - moved farther

        recent_active = [s for s in active if s.timestamp >= now - 1.25]
        reversals = 0
        last_sign = 0
        for s in recent_active:
            if abs(s.hand_vel_cms) < 10.0:
                continue
            sign = 1 if s.hand_vel_cms > 0 else -1
            if last_sign != 0 and sign != last_sign:
                reversals += 1
            last_sign = sign

        dom_freq = 0.0
        if len(cms) >= 12 and dur >= 0.6:
            centered = cms - cm_mean
            if float(np.std(centered)) > 1.2:
                uni_n = min(64, max(16, len(cms)))
                uni_t = np.linspace(times[0], times[-1], uni_n)
                uni_y = np.interp(uni_t, times, centered)
                dt_u = max(1e-3, (times[-1] - times[0]) / max(1, uni_n - 1))
                freqs = np.fft.rfftfreq(uni_n, d=dt_u)
                spec = np.abs(np.fft.rfft(uni_y))
                spec[0] = 0.0
                dom_freq = float(freqs[int(np.argmax(spec))])

        # 1. WAVE: >= 2 rapid velocity sign reversals (oscillating push/pull within 1.25 s)
        if reversals >= 2 and cm_range >= 6.0 and dom_freq >= 1.25:
            scores["wave"] = 3.6 + min(1.8, (reversals - 1) * 0.45)
        elif reversals >= 3 and cm_range >= 5.0:
            scores["wave"] = 3.4 + min(1.5, reversals * 0.25)

        # 2. ORBIT: smooth continuous lower-frequency periodic range + spread envelope
        if (
            0.35 <= dom_freq <= 1.22
            and cm_range >= 5.0
            and dur >= 0.9
            and active_frac >= 0.55
            and (float(np.mean(spreads)) >= 0.05 or vel_std < 36.0)
        ):
            scores["orbit"] = 3.5 + min(1.2, dur * 0.5)

        # 3. DOUBLE TAP: two brief sharp impulse clusters separated by 180..550 ms
        clusters: list[tuple[float, float]] = []
        gap_start = 0
        for i in range(len(hist)):
            is_hit = hist[i].hand_cm is not None and hist[i].hand_locked and hist[i].energy_z >= z_gate
            if is_hit and (
                i == 0
                or hist[i - 1].hand_cm is None
                or not hist[i - 1].hand_locked
                or hist[i - 1].energy_z < z_gate
            ):
                gap_start = i
            if is_hit and (
                i == len(hist) - 1
                or hist[i + 1].hand_cm is None
                or not hist[i + 1].hand_locked
                or hist[i + 1].energy_z < z_gate
            ):
                clusters.append((hist[gap_start].timestamp, hist[i].timestamp))

        if len(clusters) == 2:
            d1 = clusters[0][1] - clusters[0][0]
            d2 = clusters[1][1] - clusters[1][0]
            sep = clusters[1][0] - clusters[0][1]
            if d1 <= 0.35 and d2 <= 0.35 and 0.14 <= sep <= 0.60:
                scores["double_tap"] = 4.0 + (0.6 - abs(sep - 0.32))

        # 4. SWIPE: single fast transient echo spike (< 300 ms); wait ~0.42 s so a second tap
        #    can cleanly resolve as `double_tap` instead of being swallowed by a swipe latch!
        if len(clusters) == 1:
            burst_dur = clusters[0][1] - clusters[0][0]
            ended_ago = now - clusters[0][1]
            peak_speed = float(np.max(np.abs(vels)))
            mean_z = float(np.mean([s.energy_z for s in active]))
            if (
                burst_dur <= 0.30
                and ended_ago >= 0.42
                and (peak_speed >= 10.0 or cm_range >= 2.0 or mean_z >= prof.peak_z_thresh + 2.0)
            ):
                if len(hist) >= 6 and (hist[0].hand_cm is None or hist[0].energy_z < z_gate):
                    scores["swipe"] = 3.55 + min(0.8, (0.32 - burst_dur) * 2.5)

        # 5. PUSH: strong sustained positive approach velocity (>= +9 cm closer)
        if net_delta >= 9.0 and vel_mean >= 12.0 and reversals <= 1:
            scores["push"] = 3.6 + min(1.5, (net_delta - 8.0) * 0.12)

        # 6. PULL: strong sustained negative recede velocity (<= -9 cm farther)
        if net_delta <= -9.0 and vel_mean <= -12.0 and reversals <= 1:
            scores["pull"] = 3.6 + min(1.5, (-net_delta - 8.0) * 0.12)

        # 7. HOLD: steady target in 15..55 cm with low velocity variance sustained > 450 ms
        if (
            15.0 <= cm_mean <= 55.0
            and dur >= 0.45
            and vel_std < 8.5
            and cm_std < 2.6
            and active_frac >= 0.6
        ):
            scores["hold"] = 3.5 + min(1.2, (dur - 0.45) * 0.9)

        return scores
