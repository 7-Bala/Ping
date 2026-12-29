"""Phase 2.6 DSP Kinematic Baseline evaluator and LightGBM tabular baseline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

from . import PING_GESTURES  # ensures backend path is configured
from .features import GESTURE_TO_IDX, extract_tabular_features
from ping_backend.classifier import DSPKinematicClassifier, KinematicSample
from ping_backend.config import ENVIRONMENT_PROFILES, SPEED_OF_SOUND_CM_S, SonarConfig
from ping_backend.tracker import HandAndPresenceTracker


def _doppler_stats_from_spec(spec: np.ndarray, carrier_freq_hz: float, max_hz: float = 160.0) -> tuple[float, float, float]:
    """Computes `(e_pos, e_neg, vel_cms)` directly from a saved 32-bin Doppler spectrum."""
    bins = spec.shape[0]
    freqs = np.linspace(-max_hz, max_hz, bins, dtype=np.float64)
    pos_m = freqs >= 18.0
    neg_m = freqs <= -18.0
    s = np.maximum(0.0, np.asarray(spec, dtype=np.float64))
    e_pos = float(np.sum(s[pos_m]))
    e_neg = float(np.sum(s[neg_m]))
    band = pos_m | neg_m
    tot = float(np.sum(s[band]))
    vel = (
        float(np.sum(freqs[band] * s[band]) / tot) * (SPEED_OF_SOUND_CM_S / (2.0 * carrier_freq_hz))
        if tot > 1e-12
        else 0.0
    )
    return e_pos, e_neg, vel


class DSPBaselineEvaluator:
    """Replays saved Phase 2.6 `.npz` clips through the real `HandAndPresenceTracker` + `DSPKinematicClassifier`."""

    def __init__(self, cfg: SonarConfig | None = None) -> None:
        self.cfg = cfg or SonarConfig()

    def predict_clip(self, clip_path: str | Path) -> tuple[int, float | None]:
        """Returns `(predicted_class_idx, median_hand_cm_or_None)`."""
        data = np.load(Path(clip_path), allow_pickle=False)
        dop_l = np.asarray(data["doppler_l"], dtype=np.float32)
        dop_r = np.asarray(data["doppler_r"], dtype=np.float32)
        z_fast = np.asarray(data["complex_fast"], dtype=np.complex64)
        z_slow = np.asarray(data["complex_slow"], dtype=np.complex64)
        room_mu = np.asarray(data["room_mu"], dtype=np.float64)
        room_sigma = np.maximum(np.asarray(data["room_sigma"], dtype=np.float64), 1e-3)
        dl_mu = max(float(data["doppler_l_mu"]), 1e-4)
        dr_mu = max(float(data["doppler_r_mu"]), 1e-4)
        env_name = str(data["active_environment"]) if "active_environment" in data.files else "balanced"
        prof = ENVIRONMENT_PROFILES.get(env_name, ENVIRONMENT_PROFILES["balanced"])  # type: ignore[arg-type]

        tracker = HandAndPresenceTracker(self.cfg)
        clf = DSPKinematicClassifier()
        dt = self.cfg.chirp_dur

        seen_non_idle: list[str] = []
        hand_cms: list[float] = []
        best_non_idle: tuple[float, str] | None = None

        n_frames = dop_l.shape[0]
        for t in range(n_frames):
            ep_l, en_l, vl = _doppler_stats_from_spec(dop_l[t], self.cfg.f_left, self.cfg.cw_spec_max_hz)
            ep_r, en_r, vr = _doppler_stats_from_spec(dop_r[t], self.cfg.f_right, self.cfg.cw_spec_max_hz)
            el_tot = ep_l + en_l
            er_tot = ep_r + en_r
            dr_l = el_tot / dl_mu
            dr_r = er_tot / dr_mu
            dr = max(dr_l, dr_r)
            lr_bal = float((er_tot - el_tot) / (er_tot + el_tot + 1e-12))
            vel = (el_tot * vl + er_tot * vr) / (el_tot + er_tot + 1e-12)

            fast_mag = np.abs(z_fast[t]).astype(np.float64)
            if fast_mag.shape[0] != room_mu.shape[0]:
                fast_z = np.maximum(0.0, fast_mag / (np.median(fast_mag) + 1e-3))
            else:
                fast_z = np.maximum(0.0, (fast_mag - room_mu) / room_sigma)
            slow_mag = np.abs(z_slow[t]).astype(np.float64)

            tr = tracker.update(
                fast_z,
                slow_mag,
                dt,
                fast_mag=fast_mag,
                profile=prof,
                noise_gated=False,
                doppler_ratio=dr,
                doppler_vel_cms=vel,
            )
            if tr.hand_cm is not None:
                hand_cms.append(tr.hand_cm)

            res = clf.update(
                KinematicSample(
                    timestamp=t * dt,
                    hand_cm=tr.hand_cm,
                    hand_vel_cms=tr.hand_vel_cms,
                    energy_z=tr.peak_z,
                    spectral_spread=tr.spectral_spread,
                    present=True,
                    calibrating=False,
                    hand_locked=tr.hand_locked,
                    noise_gated=False,
                    e_l_pos=ep_l,
                    e_l_neg=en_l,
                    e_r_pos=ep_r,
                    e_r_neg=en_r,
                    vel_l_cms=vl,
                    vel_r_cms=vr,
                    lr_balance=lr_bal,
                    doppler_ratio_l=dr_l,
                    doppler_ratio_r=dr_r,
                    doppler_ratio=dr,
                    fmcw_locked=tr.fmcw_locked,
                ),
                profile=prof,
            )
            if res.gesture != "idle":
                seen_non_idle.append(res.gesture)
                if best_non_idle is None or res.confidence > best_non_idle[0]:
                    best_non_idle = (res.confidence, res.gesture)

        if seen_non_idle:
            # Return the most frequent latched gesture (ties broken by peak confidence)
            counts = {g: seen_non_idle.count(g) for g in set(seen_non_idle)}
            top_count = max(counts.values())
            winners = [g for g, c in counts.items() if c == top_count]
            chosen = winners[0] if len(winners) == 1 or best_non_idle is None else (
                best_non_idle[1] if best_non_idle[1] in winners else winners[0]
            )
        else:
            chosen = "idle"
        med_cm = float(np.median(hand_cms)) if hand_cms else None
        return GESTURE_TO_IDX[chosen], med_cm  # type: ignore[index]

    def predict_batch(self, clip_paths: Sequence[str | Path]) -> tuple[np.ndarray, np.ndarray]:
        preds: list[int] = []
        depths: list[float] = []
        for p in clip_paths:
            idx, cm = self.predict_clip(p)
            preds.append(idx)
            depths.append(np.nan if cm is None else cm)
        return np.asarray(preds, dtype=np.int64), np.asarray(depths, dtype=np.float32)


class LightGBMBaseline:
    """Compact LightGBM classifier over 56 physics-informed stereo Doppler + FMCW features."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = LGBMClassifier(
            objective="multiclass",
            num_class=len(PING_GESTURES),
            n_estimators=180,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=8,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbose=-1,
        )

    @staticmethod
    def featurize(tensors: np.ndarray) -> np.ndarray:
        return np.stack([extract_tabular_features(x) for x in tensors], axis=0)

    def fit(self, x_tensors: np.ndarray, y: np.ndarray) -> LightGBMBaseline:
        feats = self.featurize(x_tensors)
        self.model.fit(feats, np.asarray(y, dtype=np.int64))
        return self

    def predict_proba(self, x_tensors: np.ndarray) -> np.ndarray:
        feats = self.featurize(x_tensors)
        return np.asarray(self.model.predict_proba(feats), dtype=np.float32)

    def predict(self, x_tensors: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x_tensors), axis=1).astype(np.int64)
