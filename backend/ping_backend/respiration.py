"""Hybrid high-SNR CW + FMCW contactless breathing estimator powered by NeuroKit2."""

from __future__ import annotations

import math
import warnings
from collections import deque
from dataclasses import dataclass

import neurokit2 as nk
import numpy as np
from scipy.signal import detrend, find_peaks

from .config import SonarConfig

TWO_PI = 2.0 * math.pi


@dataclass(slots=True)
class RespirationEstimate:
    bpm: float
    phase: float  # Continuous 0..2*PI
    valid: bool
    selected_bin: int
    source: str = "fmcw"  # "cw" | "fmcw"


class RespirationEstimator:
    """Extracts breathing BPM and continuous phase from high-SNR 18.4 kHz CW or FMCW slow MTI."""

    def __init__(self, cfg: SonarConfig) -> None:
        self.cfg = cfg
        self._fs = cfg.fps
        self._max_frames = int(round(cfg.breath_window_sec * self._fs))
        self._n_bins = max(1, cfg.chest_max_bin - cfg.chest_min_bin)
        self._buffer: deque[np.ndarray] = deque(maxlen=self._max_frames)
        self._cw_buffer: deque[complex] = deque(maxlen=self._max_frames)
        self._frame_count = 0

        self._selected_bin = self._n_bins // 2
        self._source = "fmcw"
        self._bpm = 14.5
        self._target_bpm = 14.5
        self._phase = 0.0
        self._valid = False

    def reset(self) -> None:
        self._buffer.clear()
        self._cw_buffer.clear()
        self._frame_count = 0
        self._valid = False

    def _resp_snr_score(self, col: np.ndarray) -> tuple[float, np.ndarray | None]:
        n_frames = col.size
        if n_frames < 50:
            return -1.0, None
        amp_rms = float(np.sqrt(np.mean(np.abs(col) ** 2)))
        if amp_rms < 1e-6:
            return -1.0, None
        unwrapped = detrend(np.unwrap(np.angle(col)))
        if float(np.std(unwrapped)) < 1e-3:
            return -1.0, None

        freqs = np.fft.rfftfreq(n_frames, d=1.0 / self._fs)
        in_band = (freqs >= 0.10) & (freqs <= 0.50)
        out_band = (freqs > 0.55) & (freqs <= 3.0)
        if not np.any(in_band) or not np.any(out_band):
            return -1.0, None

        spec = np.abs(np.fft.rfft(unwrapped)) ** 2
        e_in = float(np.sum(spec[in_band]))
        e_out = float(np.sum(spec[out_band])) + 1e-9
        score = (e_in / e_out) * math.sqrt(min(amp_rms * 20.0, 2.0))
        return score, unwrapped

    def _select_best_signal(
        self,
        matrix: np.ndarray,
        cw_arr: np.ndarray | None,
    ) -> tuple[np.ndarray, int, str]:
        best_idx = self._selected_bin
        best_score = -1.0
        best_sig = np.zeros(matrix.shape[0], dtype=np.float64)
        best_src = "fmcw"

        for b in range(matrix.shape[1]):
            score, sig = self._resp_snr_score(matrix[:, b])
            if sig is not None and score > best_score:
                best_score = score
                best_idx = b
                best_sig = sig
                best_src = "fmcw"

        if cw_arr is not None and cw_arr.size == matrix.shape[0]:
            cw_score, cw_sig = self._resp_snr_score(cw_arr)
            # Small tie-break bonus for high-SNR 18.4 kHz CW baseband I/Q
            if cw_sig is not None and cw_score * 1.15 > best_score:
                best_sig = cw_sig
                best_src = "cw"

        return best_sig, best_idx, best_src

    def _run_neurokit(self, sig: np.ndarray) -> tuple[float | None, float | None, bool]:
        if sig.size < int(self._fs * 5):
            return None, None, False
        if not np.all(np.isfinite(sig)) or float(np.std(sig)) < 1e-3:
            return None, None, False

        sr = int(round(self._fs))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cleaned = nk.rsp_clean(sig, sampling_rate=sr, method="khodadad2018")
                cleaned = np.asarray(cleaned, dtype=np.float64)
                if not np.all(np.isfinite(cleaned)) or float(np.std(cleaned)) < 1e-4:
                    return None, None, False

                _, peaks_info = nk.rsp_peaks(cleaned, sampling_rate=sr)
                peak_idx = np.asarray(peaks_info.get("RSP_Peaks", []), dtype=int)
                trough_idx = np.asarray(peaks_info.get("RSP_Troughs", []), dtype=int)

                if peak_idx.size < 2 or trough_idx.size < 2:
                    min_dist = int(sr * 1.6)
                    prom = float(np.std(cleaned)) * 0.3
                    peak_idx, _ = find_peaks(cleaned, distance=min_dist, prominence=prom)
                    trough_idx, _ = find_peaks(-cleaned, distance=min_dist, prominence=prom)
                    peaks_info = {
                        "RSP_Peaks": peak_idx,
                        "RSP_Troughs": trough_idx,
                        "sampling_rate": sr,
                    }

                if peak_idx.size < 2 and trough_idx.size < 2:
                    return None, None, False

                rate = nk.rsp_rate(cleaned, troughs=peaks_info, sampling_rate=sr)
                rate_arr = np.asarray(rate, dtype=np.float64)
                tail = rate_arr[-min(rate_arr.size, sr * 10) :]
                finite_rates = tail[np.isfinite(tail)]
                if finite_rates.size == 0 and peak_idx.size >= 2:
                    intervals = np.diff(peak_idx) / float(sr)
                    finite_rates = 60.0 / intervals[intervals > 0]
                if finite_rates.size == 0:
                    return None, None, False
                bpm = float(np.median(finite_rates))
                if not (6.0 <= bpm <= 30.0):
                    return None, None, False

                phase_val: float | None = None
                try:
                    phase_df = nk.rsp_phase(peaks=peaks_info, desired_length=cleaned.size)
                    p_last = float(phase_df["RSP_Phase"].iloc[-1])
                    c_last = float(phase_df["RSP_Phase_Completion"].iloc[-1])
                    if math.isfinite(p_last) and math.isfinite(c_last):
                        c_clamped = max(0.0, min(1.0, c_last))
                        phase_val = (
                            c_clamped * math.pi if p_last >= 0.5 else math.pi + c_clamped * math.pi
                        ) % TWO_PI
                except Exception:
                    phase_val = None

                q_ok = True
                if peak_idx.size >= 3:
                    try:
                        qual = nk.rsp_quality(
                            cleaned,
                            peaks=peak_idx,
                            sampling_rate=sr,
                            method="templatematch",
                        )
                        qual_arr = np.asarray(qual, dtype=np.float64)
                        finite_q = qual_arr[np.isfinite(qual_arr)]
                        if finite_q.size > 0 and float(np.mean(finite_q)) < 0.25:
                            q_ok = False
                    except Exception:
                        q_ok = True

                return bpm, phase_val, q_ok
        except Exception:
            return None, None, False

    def update(
        self,
        z_slow: np.ndarray,
        dt: float,
        present: bool,
        gross_motion_z: float,
        calibrating: bool = False,
        cw_slow: complex | None = None,
    ) -> RespirationEstimate:
        """Updates respiration estimate with FMCW slow-MTI chest slice + optional 18.4 kHz CW I/Q."""
        safe_dt = max(0.0, min(0.1, float(dt) if math.isfinite(dt) else self.cfg.chirp_dur))
        self._frame_count += 1

        self._bpm += (self._target_bpm - self._bpm) * min(1.0, safe_dt * 1.5)
        self._bpm = max(6.0, min(30.0, self._bpm if math.isfinite(self._bpm) else 14.5))
        self._phase = (self._phase + TWO_PI * (self._bpm / 60.0) * safe_dt) % TWO_PI

        corrupted = (not present) or calibrating or gross_motion_z > 6.5
        if z_slow.size == self._n_bins and np.all(np.isfinite(z_slow)):
            if not corrupted:
                self._buffer.append(z_slow.copy())
                self._cw_buffer.append(
                    cw_slow if (cw_slow is not None and np.isfinite(cw_slow)) else 0j
                )

        if corrupted:
            self._valid = False
            return RespirationEstimate(
                bpm=round(self._bpm, 2),
                phase=self._phase,
                valid=False,
                selected_bin=self._selected_bin,
                source=self._source,
            )

        if (
            self._frame_count % max(1, self.cfg.breath_update_every_n) == 0
            and len(self._buffer) >= int(self._fs * 5)
        ):
            matrix = np.vstack(self._buffer)
            cw_arr = (
                np.asarray(self._cw_buffer, dtype=np.complex128)
                if len(self._cw_buffer) == len(self._buffer)
                else None
            )
            best_sig, best_idx, best_src = self._select_best_signal(matrix, cw_arr)
            self._selected_bin = best_idx
            self._source = best_src
            bpm_est, phase_est, q_ok = self._run_neurokit(best_sig)
            if bpm_est is not None:
                self._target_bpm = max(6.0, min(30.0, bpm_est))
                self._valid = q_ok
                if phase_est is not None and q_ok:
                    diff = ((phase_est - self._phase + math.pi) % TWO_PI) - math.pi
                    self._phase = (self._phase + diff * 0.18) % TWO_PI
            else:
                self._valid = False

        return RespirationEstimate(
            bpm=round(self._bpm, 2),
            phase=self._phase,
            valid=self._valid,
            selected_bin=self._selected_bin,
            source=self._source,
        )
