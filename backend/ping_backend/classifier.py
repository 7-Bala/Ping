"""Abstract gesture classifier interface and Phase 2.6 Stereo CW-Doppler + FMCW baseline."""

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
    """Single-frame Stereo CW-Doppler + FMCW kinematic vector consumed by classifiers."""

    timestamp: float
    hand_cm: float | None
    hand_vel_cms: float  # + approaching, - receding
    energy_z: float
    spectral_spread: float
    present: bool = True
    calibrating: bool = False
    hand_locked: bool = True
    noise_gated: bool = False
    # Phase 2.6 Stereo CW-Doppler signals (defaulted for backward compatibility)
    e_l_pos: float = 0.0
    e_l_neg: float = 0.0
    e_r_pos: float = 0.0
    e_r_neg: float = 0.0
    vel_l_cms: float = 0.0
    vel_r_cms: float = 0.0
    lr_balance: float = 0.0
    doppler_ratio_l: float = 0.0
    doppler_ratio_r: float = 0.0
    doppler_ratio: float = 0.0
    fmcw_locked: bool = False
    # Phase 9 / 9.2 spatial near-field vs far-field clutter cues (+ calibrated idle baseline)
    near_field_ratio: float = 1.0
    far_field_clutter_db: float = -60.0
    idle_near_field_ratio: float = 1.0
    idle_far_field_db: float = -60.0


@dataclass(slots=True)
class ClassificationResult:
    gesture: PingGesture
    confidence: float
    class_probabilities: dict[PingGesture, float]


def _softmax(scores: dict[PingGesture, float], temperature: float = 0.62) -> dict[PingGesture, float]:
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
    """Physics-grounded Stereo CW-Doppler + FMCW latched gesture classifier (1.4 s window)."""

    def __init__(
        self,
        window_sec: float = 1.4,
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

        if sample.calibrating or not sample.present:
            self.reset()
            return self._idle_result()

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

        # 1. Visual gesture latch holds emoji calmly without mid-animation twitching
        if self._active_gesture != "idle" and now < self._latch_until:
            if best_gesture == self._active_gesture:
                self._sustained_missing_since = None
            return ClassificationResult(
                gesture=self._active_gesture,
                confidence=max(float(probs[self._active_gesture]), prof.min_confidence),
                class_probabilities=probs,
            )

        # 2. Transient gesture latch ended -> refractory return-to-idle cooldown
        if self._active_gesture in TRANSIENT_GESTURES and now >= self._latch_until:
            self._active_gesture = "idle"
            self._pending_gesture = "idle"
            self._pending_count = 0
            self._cooldown_until = now + (prof.cooldown_ms / 1000.0)
            self._history.clear()
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 3. Sustained gesture stays active while motion continues (~400 ms release)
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

        # 4. Refractory cooldown after transient gesture
        if now < self._cooldown_until:
            self._pending_gesture = "idle"
            self._pending_count = 0
            return ClassificationResult("idle", float(probs["idle"]), probs)

        # 5. Multi-frame confirmation + lock + confidence gate
        pulse_verified = best_gesture in ("double_tap", "swipe")
        if best_gesture != "idle" and (sample.hand_locked or pulse_verified) and best_conf >= prof.min_confidence:
            if best_gesture == self._pending_gesture:
                self._pending_count += 1
            else:
                self._pending_gesture = best_gesture
                self._pending_count = 1

            needed = (
                max(2, prof.min_confirm_frames - 1)
                if pulse_verified
                else max(3, prof.min_confirm_frames)
                if best_gesture in ("push", "pull")
                else prof.min_confirm_frames
            )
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

        # Detect whether Stereo CW-Doppler telemetry is present in this window
        has_doppler = any(s.doppler_ratio > 0.0 or (s.e_l_pos + s.e_l_neg + s.e_r_pos + s.e_r_neg) > 0.0 for s in hist)
        if has_doppler:
            return self._score_hybrid_stereo(hist, now, prof, scores)
        return self._score_kinematic_fallback(hist, now, prof, scores)

    def _score_hybrid_stereo(
        self,
        hist: list[KinematicSample],
        now: float,
        prof: EnvironmentProfile,
        scores: dict[PingGesture, float],
    ) -> dict[PingGesture, float]:
        d_thresh = prof.doppler_ratio_thresh
        motion = [s for s in hist if s.doppler_ratio >= d_thresh * 0.72 and not s.noise_gated]
        if motion:
            t_m = np.array([s.timestamp for s in motion], dtype=np.float64)
            v_m = np.array([0.5 * (s.vel_l_cms + s.vel_r_cms) for s in motion], dtype=np.float64)
            ep_m = np.array([s.e_l_pos + s.e_r_pos for s in motion], dtype=np.float64)
            en_m = np.array([s.e_l_neg + s.e_r_neg for s in motion], dtype=np.float64)
            lr_m = np.array([s.lr_balance for s in motion], dtype=np.float64)
            dl_m = np.array([s.doppler_ratio_l for s in motion], dtype=np.float64)
            dr_m = np.array([s.doppler_ratio_r for s in motion], dtype=np.float64)
            dur_m = float(t_m[-1] - t_m[0])

            e_pos = float(np.sum(ep_m))
            e_neg = float(np.sum(en_m))
            vel_mean = float(np.mean(v_m))
            lr_span = float(np.max(lr_m) - np.min(lr_m))

            # Count radial Doppler velocity sign reversals within last 1.2 s
            reversals = 0
            last_sign = 0
            for s in motion:
                if s.timestamp < now - 1.2:
                    continue
                v = 0.5 * (s.vel_l_cms + s.vel_r_cms)
                if abs(v) < 12.0:
                    continue
                sgn = 1 if v > 0 else -1
                if last_sign != 0 and sgn != last_sign:
                    reversals += 1
                last_sign = sgn

            # 1. SWIPE: Stereo L->R or R->L onset lag (50..380 ms), peak handoff, OR lr_balance flip
            # after a single pass so sustained `orbit` motion isn't prematurely latched as swipe.
            onset_l = next((s.timestamp for s in motion if s.doppler_ratio_l >= d_thresh * 0.8), None)
            onset_r = next((s.timestamp for s in motion if s.doppler_ratio_r >= d_thresh * 0.8), None)
            onset_lag = abs(onset_l - onset_r) if (onset_l is not None and onset_r is not None) else 0.0
            t_peak_l = float(t_m[int(np.argmax(dl_m))])
            t_peak_r = float(t_m[int(np.argmax(dr_m))])
            peak_lag = abs(t_peak_l - t_peak_r)
            lr_flip = float(np.min(lr_m)) <= -0.15 and float(np.max(lr_m)) >= 0.15
            channel_handoff = False
            if len(motion) >= 6:
                half = len(motion) // 2
                l_early, l_late = float(np.mean(dl_m[:half])), float(np.mean(dl_m[half:]))
                r_early, r_late = float(np.mean(dr_m[:half])), float(np.mean(dr_m[half:]))
                channel_handoff = (
                    (l_early > 1.35 * l_late and r_late > 1.35 * r_early)
                    or (r_early > 1.35 * r_late and l_late > 1.35 * l_early)
                )
            radial_oscillating = len(motion) >= 8 and float(np.std(v_m)) >= 14.0
            pass_done = (now - float(t_m[-1])) >= 0.08 or (hist[-1].doppler_ratio < d_thresh * 0.85)
            # Only fire while the pass actually spans <= 0.95 s (use recent pass window)
            if (
                dur_m <= 0.95
                and lr_span >= 0.35
                and reversals <= 1
                and (
                    (0.05 <= onset_lag <= 0.38)
                    or (lr_flip and channel_handoff and (pass_done or not radial_oscillating))
                    or (lr_flip and 0.06 <= peak_lag <= 0.45 and pass_done)
                )
            ):
                scores["swipe"] = 3.9 + min(0.9, lr_span * 0.6)

            # 2. ORBIT: Sustained smooth periodic modulation (>= 650 ms) with lr_balance & radial velocity out of phase
            if dur_m >= 0.65 and lr_span >= 0.36 and float(np.std(v_m)) >= 12.0:
                lr_c = lr_m - float(np.mean(lr_m))
                v_c = v_m - float(np.mean(v_m))
                denom = (float(np.linalg.norm(lr_c)) * float(np.linalg.norm(v_c))) + 1e-9
                corr = abs(float(np.dot(lr_c, v_c)) / denom)
                # Out-of-phase (quadrature) yields low instantaneous correlation
                if corr < 0.72 and len(motion) >= 14:
                    scores["orbit"] = 4.1 + min(1.0, (lr_span - 0.3) * 1.2)

            # 3. DOUBLE TAP: Two crisp short Doppler bursts (< 240 ms) separated by 160..520 ms quiet valley
            clusters: list[tuple[float, float]] = []
            c_start = 0
            for i, s in enumerate(hist):
                is_hit = s.doppler_ratio >= d_thresh and not s.noise_gated
                prev_hit = i > 0 and hist[i - 1].doppler_ratio >= d_thresh and not hist[i - 1].noise_gated
                next_hit = i + 1 < len(hist) and hist[i + 1].doppler_ratio >= d_thresh and not hist[i + 1].noise_gated
                if is_hit and not prev_hit:
                    c_start = i
                if is_hit and not next_hit:
                    clusters.append((hist[c_start].timestamp, s.timestamp))
            if len(clusters) == 2:
                d1 = clusters[0][1] - clusters[0][0]
                d2 = clusters[1][1] - clusters[1][0]
                sep = clusters[1][0] - clusters[0][1]
                if d1 <= 0.28 and d2 <= 0.28 and 0.16 <= sep <= 0.52:
                    scores["double_tap"] = 4.4 + (0.5 - abs(sep - 0.30))

            # 4. WAVE: Oscillating radial Doppler (>= 2 reversals in 1.2 s, balanced e_pos & e_neg)
            balance_ratio = min(e_pos, e_neg) / (max(e_pos, e_neg) + 1e-9)
            if reversals >= 2 and balance_ratio >= 0.28 and dur_m >= 0.32 and "orbit" not in [
                g for g, v in scores.items() if v > 4.0
            ]:
                scores["wave"] = 4.0 + min(1.6, (reversals - 1) * 0.45)

            # 5. PUSH: Coherent positive Doppler across both L & R, sustained >= 160 ms, 0 reversals
            if (
                dur_m >= 0.16
                and vel_mean > 14.0
                and e_pos > 2.2 * e_neg
                and reversals == 0
                and len(clusters) != 2
                and float(np.max(dl_m)) >= d_thresh * 0.6
                and float(np.max(dr_m)) >= d_thresh * 0.6
                and lr_span < 0.35
                and not lr_flip
            ):
                scores["push"] = 4.0 + min(1.4, (vel_mean - 14.0) * 0.04)

            # 6. PULL: Coherent negative Doppler across both L & R, sustained >= 160 ms, 0 reversals
            if (
                dur_m >= 0.16
                and vel_mean < -14.0
                and e_neg > 2.2 * e_pos
                and reversals == 0
                and len(clusters) != 2
                and float(np.max(dl_m)) >= d_thresh * 0.6
                and float(np.max(dr_m)) >= d_thresh * 0.6
                and lr_span < 0.35
                and not lr_flip
            ):
                scores["pull"] = 4.0 + min(1.4, (-vel_mean - 16.0) * 0.04)

        # 7. HOLD: Strong coherent FMCW range peak in 15–55 cm sustained >= 450 ms while Doppler stays calm
        fmcw_active = [s for s in hist if s.fmcw_locked and s.hand_cm is not None]
        if len(fmcw_active) >= 10:
            dur_h = fmcw_active[-1].timestamp - fmcw_active[0].timestamp
            cm_mean = float(np.mean([s.hand_cm for s in fmcw_active if s.hand_cm is not None]))
            vel_mean_all = float(np.mean([abs(s.hand_vel_cms) for s in fmcw_active]))
            dop_max = float(np.max([s.doppler_ratio for s in fmcw_active[-6:]]))
            if (
                15.0 <= cm_mean <= 55.0
                and dur_h >= 0.45
                and dop_max < d_thresh * 0.85
                and vel_mean_all < 8.0
            ):
                scores["hold"] = 3.8 + min(1.2, (dur_h - 0.45) * 0.8)

        return scores

    def _score_kinematic_fallback(
        self,
        hist: list[KinematicSample],
        now: float,
        prof: EnvironmentProfile,
        scores: dict[PingGesture, float],
    ) -> dict[PingGesture, float]:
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
        vel_mean = float(np.mean(vels))
        vel_std = float(np.std(vels))
        net_delta = float(cms[0] - cms[-1])

        reversals = 0
        last_sign = 0
        for s in active:
            if s.timestamp < now - 1.25 or abs(s.hand_vel_cms) < 10.0:
                continue
            sgn = 1 if s.hand_vel_cms > 0 else -1
            if last_sign != 0 and sgn != last_sign:
                reversals += 1
            last_sign = sgn

        dom_freq = 0.0
        if len(cms) >= 12 and dur >= 0.6 and float(np.std(cms - cm_mean)) > 1.2:
            uni_n = min(64, max(16, len(cms)))
            uni_t = np.linspace(times[0], times[-1], uni_n)
            uni_y = np.interp(uni_t, times, cms - cm_mean)
            dt_u = max(1e-3, (times[-1] - times[0]) / max(1, uni_n - 1))
            freqs = np.fft.rfftfreq(uni_n, d=dt_u)
            spec = np.abs(np.fft.rfft(uni_y))
            spec[0] = 0.0
            dom_freq = float(freqs[int(np.argmax(spec))])

        if reversals >= 2 and cm_range >= 6.0 and dom_freq >= 1.25:
            scores["wave"] = 3.8 + min(1.2, (reversals - 1) * 0.4)
        elif 0.35 <= dom_freq <= 1.22 and cm_range >= 5.0 and dur >= 0.9 and active_frac >= 0.55 and (
            float(np.mean(spreads)) >= 0.05 or vel_std < 36.0
        ):
            scores["orbit"] = 3.8

        clusters: list[tuple[float, float]] = []
        c_start = 0
        for i, s in enumerate(hist):
            is_hit = s.hand_cm is not None and s.hand_locked and s.energy_z >= z_gate
            prev_hit = i > 0 and hist[i - 1].hand_cm is not None and hist[i - 1].hand_locked and hist[i - 1].energy_z >= z_gate
            next_hit = i + 1 < len(hist) and hist[i + 1].hand_cm is not None and hist[i + 1].hand_locked and hist[i + 1].energy_z >= z_gate
            if is_hit and not prev_hit:
                c_start = i
            if is_hit and not next_hit:
                clusters.append((hist[c_start].timestamp, s.timestamp))
        if len(clusters) == 2:
            d1 = clusters[0][1] - clusters[0][0]
            d2 = clusters[1][1] - clusters[1][0]
            sep = clusters[1][0] - clusters[0][1]
            if d1 <= 0.35 and d2 <= 0.35 and 0.14 <= sep <= 0.60:
                scores["double_tap"] = 4.2
        elif len(clusters) == 1:
            burst_dur = clusters[0][1] - clusters[0][0]
            ended_ago = now - clusters[0][1]
            if burst_dur <= 0.30 and ended_ago >= 0.42 and (float(np.max(np.abs(vels))) >= 10.0 or cm_range >= 2.0):
                if len(hist) >= 6 and (hist[0].hand_cm is None or hist[0].energy_z < z_gate):
                    scores["swipe"] = 3.9

        if net_delta >= 9.0 and vel_mean >= 12.0 and reversals <= 1:
            scores["push"] = 3.8
        elif net_delta <= -9.0 and vel_mean <= -12.0 and reversals <= 1:
            scores["pull"] = 3.8
        elif 15.0 <= cm_mean <= 55.0 and dur >= 0.45 and abs(vel_mean) < 8.5 and vel_std < 8.5 and cm_std < 2.6:
            scores["hold"] = 3.6
        return scores
