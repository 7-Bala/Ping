"""Live MacBook Air M4 multi-frequency ultrasonic idle sweep (16,800–19,400 Hz).

Emits exact integer-cycle CW tones (multiples of 25 Hz for 40 ms blocks -> zero click
discontinuities) independently on Left and Right speakers and measures carrier SNR,
idle Doppler floor (dop_mu across ±18..220 Hz), and p95/median stability.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.signal.windows import hann

FS = 48_000
BLOCK_N = 1920  # 40 ms exact -> 25 Hz fundamental periodicity
CANDIDATE_FREQS: list[float] = [float(f) for f in range(16_800, 19_401, 200)]


@dataclass(slots=True)
class ToneMetrics:
    channel: str
    freq_hz: float
    carrier_snr_db: float
    dop_mu: float
    dop_median: float
    dop_p95: float
    p95_over_median: float
    score: float


def measure_channel_tones(
    channel: str,
    freqs: list[float],
    dwell_blocks: int = 4,
    warmup_blocks: int = 2,
    amp: float = 0.34,
) -> list[ToneMetrics]:
    import sounddevice as sd

    ch_idx = 0 if channel == "left" else 1
    t = np.arange(BLOCK_N, dtype=np.float64) / FS
    rx_win = hann(BLOCK_N).astype(np.float64)
    rx_freqs = np.fft.rfftfreq(BLOCK_N, d=1.0 / FS)
    noise_mask = (rx_freqs >= 13_500.0) & (rx_freqs <= 15_800.0)

    lpf_sos = butter(6, 240.0, btype="lowpass", fs=FS, output="sos")
    cw_fft_len = 256
    cw_win = hann(cw_fft_len).astype(np.float64)
    cw_freqs = np.fft.fftshift(np.fft.fftfreq(cw_fft_len, d=1.0 / 1000.0))
    car_mask = np.abs(cw_freqs) <= 12.0
    dop_mask = (np.abs(cw_freqs) >= 18.0) & (np.abs(cw_freqs) <= 220.0)

    results: list[ToneMetrics] = []
    for f in freqs:
        tone = (amp * np.sin(2.0 * np.pi * f * t)).astype(np.float32)
        lo = np.exp(-1j * 2.0 * np.pi * f * t)
        zi = np.zeros((lpf_sos.shape[0], 2), dtype=np.complex128)
        ring = np.zeros(cw_fft_len, dtype=np.complex128)
        sig_mask = np.abs(rx_freqs - f) <= 35.0

        total_blocks = warmup_blocks + dwell_blocks
        snrs: list[float] = []
        dops: list[float] = []

        unit_tx = np.column_stack([tone, np.zeros_like(tone)]) if ch_idx == 0 else np.column_stack([np.zeros_like(tone), tone])
        rec = sd.playrec(
            np.tile(unit_tx, (total_blocks, 1)),
            samplerate=FS,
            channels=1,
            dtype="float32",
            blocking=True,
        )
        rx_all = rec[:, 0].astype(np.float64)
        for bi in range(total_blocks):
            blk = rx_all[bi * BLOCK_N : (bi + 1) * BLOCK_N]
            mix = blk * lo
            lp, zi = sosfilt(lpf_sos, mix, zi=zi)
            bb = lp[::48]
            ring = np.roll(ring, -bb.size)
            ring[-bb.size :] = bb

            if bi < warmup_blocks:
                continue

            pwr = np.abs(np.fft.rfft(blk * rx_win)) ** 2
            n_med = float(np.median(pwr[noise_mask])) + 1e-18
            pk = float(np.max(pwr[sig_mask])) + 1e-18
            snrs.append(10.0 * math.log10(pk / n_med))

            spec = np.abs(np.fft.fftshift(np.fft.fft(ring * cw_win))) ** 2
            car_p = float(np.sum(spec[car_mask])) + 1e-12
            dops.append(float(np.sum(spec[dop_mask])) / car_p)

        dop_med = float(np.median(dops))
        dop_p95 = float(np.percentile(dops, 95))
        dop_mu = max(dop_med, dop_p95 * 0.85, 1e-6)
        snr_med = float(np.median(snrs))
        stab = dop_p95 / max(dop_med, 1e-6)
        # Higher SNR, much lower idle Doppler floor, lower p95/median wobble -> higher score
        score = snr_med - 16.0 * math.log10(dop_mu + 1e-6) - 8.0 * max(0.0, stab - 1.0)
        results.append(
            ToneMetrics(
                channel=channel,
                freq_hz=f,
                carrier_snr_db=round(snr_med, 2),
                dop_mu=round(dop_mu, 6),
                dop_median=round(dop_med, 6),
                dop_p95=round(dop_p95, 6),
                p95_over_median=round(stab, 3),
                score=round(score, 2),
            )
        )
    return results


def select_orthogonal_pair(
    metrics: list[ToneMetrics],
    exclude: list[float],
    min_sep_hz: float = 400.0,
) -> tuple[ToneMetrics, ToneMetrics]:
    eligible = [m for m in metrics if all(abs(m.freq_hz - ex) >= min_sep_hz for ex in exclude)]
    eligible.sort(key=lambda m: m.score, reverse=True)
    if not eligible:
        raise RuntimeError("No eligible frequencies left for orthogonal selection")
    first = eligible[0]
    second_pool = [m for m in eligible[1:] if abs(m.freq_hz - first.freq_hz) >= min_sep_hz]
    second = second_pool[0] if second_pool else eligible[min(1, len(eligible) - 1)]
    return first, second


def main() -> None:
    t0 = time.monotonic()
    print(f"Running live idle sweep across {len(CANDIDATE_FREQS)} tones ({CANDIDATE_FREQS[0]:.0f}–{CANDIDATE_FREQS[-1]:.0f} Hz)...")
    left = measure_channel_tones("left", CANDIDATE_FREQS, dwell_blocks=8, warmup_blocks=8)
    right = measure_channel_tones("right", CANDIDATE_FREQS, dwell_blocks=8, warmup_blocks=8)

    print("\n=== LEFT SPEAKER ===")
    for m in left:
        print(f"  {m.freq_hz:7.0f} Hz | SNR={m.carrier_snr_db:5.1f} dB | dop_mu={m.dop_mu:.6f} | p95/med={m.p95_over_median:.2f} | score={m.score:6.1f}")
    print("\n=== RIGHT SPEAKER ===")
    for m in right:
        print(f"  {m.freq_hz:7.0f} Hz | SNR={m.carrier_snr_db:5.1f} dB | dop_mu={m.dop_mu:.6f} | p95/med={m.p95_over_median:.2f} | score={m.score:6.1f}")

    # Pick 4 mutually orthogonal tones (>= 400 Hz apart) greedily maximizing combined score
    best_combo = None
    best_score = -1e18
    top_l = sorted(left, key=lambda m: m.score, reverse=True)[:8]
    top_r = sorted(right, key=lambda m: m.score, reverse=True)[:8]
    for i in range(len(top_l)):
        for j in range(i + 1, len(top_l)):
            l1, l2 = top_l[i], top_l[j]
            if abs(l1.freq_hz - l2.freq_hz) < 400.0:
                continue
            for a in range(len(top_r)):
                for b in range(a + 1, len(top_r)):
                    r1, r2 = top_r[a], top_r[b]
                    fs = [l1.freq_hz, l2.freq_hz, r1.freq_hz, r2.freq_hz]
                    if min(abs(fs[p] - fs[q]) for p in range(4) for q in range(p + 1, 4)) < 400.0:
                        continue
                    tot = l1.score + l2.score + r1.score + r2.score
                    if tot > best_score:
                        best_score = tot
                        best_combo = (
                            sorted([l1, l2], key=lambda m: m.freq_hz),
                            sorted([r1, r2], key=lambda m: m.freq_hz),
                        )

    elapsed = time.monotonic() - t0
    print(f"\nSweep finished in {elapsed:.2f}s")
    if best_combo is not None:
        (l1, l2), (r1, r2) = best_combo
        print(f"SELECTED LEFT:  {l1.freq_hz:.0f} Hz, {l2.freq_hz:.0f} Hz")
        print(f"SELECTED RIGHT: {r1.freq_hz:.0f} Hz, {r2.freq_hz:.0f} Hz")
        old_l = next((m for m in left if m.freq_hz == 17_600.0), None)
        old_r = next((m for m in right if m.freq_hz == 18_400.0), None)
        summary = {
            "elapsed_sec": round(elapsed, 2),
            "baseline_17600_left": asdict(old_l) if old_l else None,
            "baseline_18400_right": asdict(old_r) if old_r else None,
            "selected_left": [asdict(l1), asdict(l2)],
            "selected_right": [asdict(r1), asdict(r2)],
            "left_all": [asdict(m) for m in left],
            "right_all": [asdict(m) for m in right],
        }
        print(json.dumps({k: v for k, v in summary.items() if "all" not in k}, indent=2))


if __name__ == "__main__":
    main()
