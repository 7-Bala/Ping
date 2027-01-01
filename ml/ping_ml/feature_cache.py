"""Versioned per-clip disk feature cache for Phase 10 fast retrains & 15 s quick-refresh.

Stores deterministic per-clip `(x5ch, tr12, tr6, phys, rock)` arrays in
`ml/artifacts/.feature_cache/` (gitignored), keyed by:
  `clip_relpath + mtime_ns + size + PHYSICS_FEATURE_VERSION + rocket_seed`

Strictly leak-free: only static clip-local feature extraction and seeded random
MiniROCKET kernel responses are cached. All scalers, weights, ridge/logistic heads,
augmentations, and conformal thresholds fit strictly inside each CV training fold.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

from ping_backend.features import build_5ch_tensor, center_burst_on_peak
from ping_backend.rocket_dtw import (
    PHYSICS_FEATURE_VERSION,
    MiniROCKETExtractor,
    extract_6ch_dtw_trajectory,
    extract_12ch_trajectory,
    extract_v2_physics_features,
)


class PerClipFeatureCache:
    """Deterministic versioned `.npz` cache keyed by file metadata & feature version."""

    def __init__(
        self,
        cache_dir: str | Path,
        rocket_seed: int = 2026,
        feature_version: str = PHYSICS_FEATURE_VERSION,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.rocket_seed = int(rocket_seed)
        self.feature_version = str(feature_version)
        self._rocket = MiniROCKETExtractor(seed=self.rocket_seed)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _key_path(self, rel_path: str, abs_path: Path) -> Path:
        st = abs_path.stat()
        raw = f"{rel_path}|{st.st_mtime_ns}|{st.st_size}|{self.feature_version}|{self.rocket_seed}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.npz"

    def load_or_compute(self, rel_path: str, abs_path: Path) -> dict[str, np.ndarray]:
        kp = self._key_path(rel_path, abs_path)
        if kp.is_file():
            try:
                with np.load(kp, allow_pickle=False) as d:
                    out = {
                        "x5": np.asarray(d["x5"], dtype=np.float32),
                        "tr12": np.asarray(d["tr12"], dtype=np.float32),
                        "tr6": np.asarray(d["tr6"], dtype=np.float32),
                        "phys": np.asarray(d["phys"], dtype=np.float32),
                        "rock": np.asarray(d["rock"], dtype=np.float32),
                    }
                self.hits += 1
                return out
            except Exception:
                pass

        with np.load(abs_path, allow_pickle=False) as clip:
            dop_l = np.asarray(clip["doppler_l"], dtype=np.float32)
            dop_r = np.asarray(clip["doppler_r"], dtype=np.float32)
            zf = np.asarray(clip["complex_fast"], dtype=np.complex64)
            rmu = np.asarray(clip["room_mu"], dtype=np.float32)
            rsig = np.asarray(clip["room_sigma"], dtype=np.float32)
            dl_mu = float(clip["doppler_l_mu"])
            dr_mu = float(clip["doppler_r_mu"])

        x5 = build_5ch_tensor(dop_l, dop_r, zf, rmu, rsig, dl_mu, dr_mu, align_motion=True)
        tr12 = extract_12ch_trajectory(dop_l, dop_r, zf, rmu, rsig, dl_mu, dr_mu, align_motion=True)
        tr6 = extract_6ch_dtw_trajectory(tr12)
        dl_a, dr_a, zf_a, _ = center_burst_on_peak(dop_l, dop_r, zf, dl_mu, dr_mu)
        phys = extract_v2_physics_features(dl_a, dr_a, zf_a, dl_mu, dr_mu, align_motion=False)
        rock = self._rocket.transform_one(tr12).astype(np.float32)

        out = {"x5": x5, "tr12": tr12, "tr6": tr6, "phys": phys, "rock": rock}
        try:
            np.savez_compressed(kp, **out)
        except OSError:
            pass
        self.misses += 1
        return out

    def load_batch(
        self,
        data_dir: str | Path,
        rel_paths: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        root = Path(data_dir)
        self.hits = 0
        self.misses = 0
        t0 = time.perf_counter()
        xs, t12s, t6s, phs, rks = [], [], [], [], []
        for rel in rel_paths:
            item = self.load_or_compute(str(rel), root / str(rel))
            xs.append(item["x5"])
            t12s.append(item["tr12"])
            t6s.append(item["tr6"])
            phs.append(item["phys"])
            rks.append(item["rock"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "hits": self.hits,
            "misses": self.misses,
            "elapsed_ms": round(elapsed_ms, 2),
            "feature_version": self.feature_version,
            "rocket_seed": self.rocket_seed,
        }
        return (
            np.stack(xs, axis=0).astype(np.float32),
            np.stack(t12s, axis=0).astype(np.float32),
            np.stack(t6s, axis=0).astype(np.float32),
            np.stack(phs, axis=0).astype(np.float32),
            np.stack(rks, axis=0).astype(np.float32),
            stats,
        )
