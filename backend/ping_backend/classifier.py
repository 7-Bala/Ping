"""Abstract gesture classifier interface and Phase 2 kinematic baseline."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

import numpy as np

from .schemas import PING_GESTURES, PingGesture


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


@dataclass(slots=True)
class ClassificationResult:
    gesture: PingGesture
    confidence: float
    class_probabilities: dict[PingGesture, float]


def _softmax(scores: dict[PingGesture, float], temperature: float = 0.65) -> dict[PingGesture, float]:
    max_s = max(scores.values())
    exps = {g: math.exp((scores[g] - max_s) / max(0.05, temperature)) for g in PING_GESTURES}
    total = sum(exps.values()) or 1.0
    probs = {g: exps[g] / total for g in PING_GESTURES}
    return probs


class BaseGestureClassifier(ABC):
    """Drop-in classifier interface for Phase 2 DSP baseline and Phase 3 PingNet ONNX."""

    @abstractmethod
    def update(self, sample: KinematicSample) -> ClassificationResult:
        """Classifies the current frame using rolling temporal context."""

    @abstractmethod
    def reset(self) -> None:
        """Clears rolling state buffers and cooldowns."""


class DSPKinematicClassifier(BaseGestureClassifier):
    """Physics-grounded rule-based kinematic gesture baseline (1.6 s rolling window)."""

    def __init__(self, window_sec: float = 1.6, refractory_sec: float = 0.42) -> None:
        self.window_sec = window_sec
        self.refractory_sec = refractory_sec
        self._history: deque[KinematicSample] = deque()
        self._active_gesture: PingGesture = "idle"
        self._last_switch_t: float = -10.0

    def reset(self) -> None:
        self._history.clear()
        self._active_gesture = "idle"
        self._last_switch_t = -10.0

    def update(self, sample: KinematicSample) -> ClassificationResult:
        now = sample.timestamp
        if sample.calibrating or not sample.present:
            self._history.clear()
            self._active_gesture = "idle"
            scores = {g: (3.2 if g == "idle" else 0.0) for g in PING_GESTURES}
            probs = _softmax(scores)
            return ClassificationResult("idle", probs["idle"], probs)

        self._history.append(sample)
        cutoff = now - self.window_sec
        while self._history and self._history[0].timestamp < cutoff:
            self._history.popleft()

        scores = self._compute_scores(now)
        best_gesture: PingGesture = max(PING_GESTURES, key=lambda g: scores[g])

        # Hysteresis + refractory cooldown prevents rapid flickering between gestures
        if best_gesture != self._active_gesture:
            elapsed_since_switch = now - self._last_switch_t
            margin = scores[best_gesture] - scores[self._active_gesture]
            allow_release = best_gesture == "idle" and elapsed_since_switch >= 0.35
            allow_switch = (
                best_gesture != "idle"
                and elapsed_since_switch >= self.refractory_sec
                and margin >= 0.45
            )
            if allow_release or allow_switch or self._active_gesture == "idle":
                if allow_release or margin >= 0.35:
                    self._active_gesture = best_gesture
                    self._last_switch_t = now

        probs = _softmax(scores)
        return ClassificationResult(
            gesture=self._active_gesture,
            confidence=float(probs[self._active_gesture]),
            class_probabilities=probs,
        )

    def _compute_scores(self, now: float) -> dict[PingGesture, float]:
        scores: dict[PingGesture, float] = {g: 0.0 for g in PING_GESTURES}
        scores["idle"] = 1.6

        hist = list(self._history)
        if len(hist) < 3:
            return scores

        active = [s for s in hist if s.hand_cm is not None and s.energy_z >= 2.8]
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

        # Count meaningful velocity sign reversals inside the last 1.2 s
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

        # Estimate dominant oscillation frequency from zero-centered cm signal
        dom_freq = 0.0
        if len(cms) >= 12 and dur >= 0.6:
            centered = cms - cm_mean
            if float(np.std(centered)) > 1.2:
                # Resample roughly uniformly across elapsed window
                uni_n = min(64, max(16, len(cms)))
                uni_t = np.linspace(times[0], times[-1], uni_n)
                uni_y = np.interp(uni_t, times, centered)
                dt_u = max(1e-3, (times[-1] - times[0]) / max(1, uni_n - 1))
                freqs = np.fft.rfftfreq(uni_n, d=dt_u)
                spec = np.abs(np.fft.rfft(uni_y))
                spec[0] = 0.0
                dom_freq = float(freqs[int(np.argmax(spec))])

        # 1. WAVE: >= 2 rapid velocity sign reversals (oscillating push/pull within 1.2 s)
        if reversals >= 2 and cm_range >= 6.0 and dom_freq >= 1.25:
            scores["wave"] = 3.2 + min(1.8, (reversals - 1) * 0.45)
        elif reversals >= 3 and cm_range >= 5.0:
            scores["wave"] = 3.0 + min(1.5, reversals * 0.25)

        # 2. ORBIT: smooth continuous lower-frequency periodic range + spread envelope
        if (
            0.35 <= dom_freq <= 1.22
            and cm_range >= 5.0
            and dur >= 0.9
            and active_frac >= 0.55
            and (float(np.mean(spreads)) >= 0.06 or vel_std < 36.0)
        ):
            scores["orbit"] = 3.1 + min(1.2, dur * 0.5)

        # 3. DOUBLE TAP: two brief sharp impulse clusters separated by 180..550 ms
        clusters: list[tuple[float, float]] = []
        gap_start = 0
        for i in range(len(hist)):
            is_hit = hist[i].hand_cm is not None and hist[i].energy_z >= 3.2
            if is_hit and (i == 0 or hist[i - 1].hand_cm is None or hist[i - 1].energy_z < 3.2):
                gap_start = i
            if is_hit and (
                i == len(hist) - 1 or hist[i + 1].hand_cm is None or hist[i + 1].energy_z < 3.2
            ):
                c_start = hist[gap_start].timestamp
                c_end = hist[i].timestamp
                clusters.append((c_start, c_end))

        if len(clusters) == 2:
            d1 = clusters[0][1] - clusters[0][0]
            d2 = clusters[1][1] - clusters[1][0]
            sep = clusters[1][0] - clusters[0][1]
            # Separation between peaks / bursts in 180..550 ms
            if d1 <= 0.35 and d2 <= 0.35 and 0.14 <= sep <= 0.60:
                scores["double_tap"] = 3.6 + (0.6 - abs(sep - 0.32))

        # 4. SWIPE: single fast transient echo spike (< 300 ms) with abrupt onset & exit
        if len(clusters) == 1:
            burst_dur = clusters[0][1] - clusters[0][0]
            ended_ago = now - clusters[0][1]
            started_ago = now - clusters[0][0]
            if burst_dur <= 0.30 and started_ago >= 0.04 and (ended_ago >= 0.04 or len(active) <= 7):
                # Do not fire swipe for the first pulse if a second tap is still plausible only wait briefly
                if len(hist) >= 6 and (hist[0].hand_cm is None or hist[0].energy_z < 2.8):
                    scores["swipe"] = 2.95 + min(0.8, (0.32 - burst_dur) * 2.5)

        # 5. PUSH: strong sustained positive approach velocity (>= +10 cm closer)
        if net_delta >= 9.0 and vel_mean >= 12.0 and reversals <= 1:
            scores["push"] = 3.1 + min(1.5, (net_delta - 8.0) * 0.12)

        # 6. PULL: strong sustained negative recede velocity (<= -10 cm farther)
        if net_delta <= -9.0 and vel_mean <= -12.0 and reversals <= 1:
            scores["pull"] = 3.1 + min(1.5, (-net_delta - 8.0) * 0.12)

        # 7. HOLD: steady target in 15..55 cm with low velocity variance sustained > 450 ms
        if (
            15.0 <= cm_mean <= 55.0
            and dur >= 0.45
            and vel_std < 8.5
            and cm_std < 2.6
            and active_frac >= 0.6
        ):
            scores["hold"] = 3.0 + min(1.2, (dur - 0.45) * 0.9)

        return scores
