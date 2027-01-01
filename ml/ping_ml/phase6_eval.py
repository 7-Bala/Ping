"""Phase 6 Colab GPU Training & Zero-Leakage 5-Fold CV Evaluation Pipeline.

Compares all 5 methods strictly on out-of-fold real MacBook Air clips:
  1. DSP Kinematic Baseline (Phase 2.6)
  2. LightGBM Kinematic Baseline (Phase 6 72-d features)
  3. MiniROCKET + Ridge (RobuCIR Augmented)
  4. PingNet (Synthetic Pretrained + RobuCIR Real Fine-Tuned)
  5. PingNet Hybrid (MiniROCKET + Pretrained PingNet + DTW + Prototypes)

Exports `pingnet.onnx`, `prototypes.npz`, `hybrid_bundle.npz` (< 1 MB), and Swiss-minimal plots.
"""

from __future__ import annotations

import argparse
import hashlib
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ping_backend.features import WINDOW_FRAMES, build_5ch_tensor, center_burst_on_peak, clip_acoustic_quality
from ping_backend.rocket_dtw import (
    PHYSICS_FEATURE_VERSION,
    DTWTemplateBank,
    MiniROCKETExtractor,
    extract_6ch_dtw_trajectory,
    extract_12ch_trajectory,
    extract_rich_kinematics,
    extract_v2_physics_features,
)
from ping_backend.recording_store import read_quarantine
from ping_backend.schemas import PING_GESTURES

from .adapt import PrototypeHeadAdapter, TemperatureScaler, save_adaptation_bundle
from .augment_robucir import expand_robucir_dataset, load_clutter_bank
from .baselines import DSPBaselineEvaluator
from .feature_cache import PerClipFeatureCache
from .features import GESTURE_TO_IDX
from .pingnet import (
    PingNet,
    count_parameters,
    export_ensemble_onnx,
    export_onnx,
    select_device,
    supervised_contrastive_loss,
)
from .splits import _stratified_split, stratified_kfold_splits
from .train import infer_outputs

IDLE_IDX = GESTURE_TO_IDX["idle"]


def _np_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def _fuse_logprob_logits(
    lo_onnx: np.ndarray,
    lo_rock: np.ndarray,
    lo_dtw: np.ndarray,
    lo_proto: np.ndarray,
    lo_phys: np.ndarray,
    weights: tuple[float, float, float, float, float],
) -> np.ndarray:
    """Calibrated log-probability fusion (`sum_h w_h * log(softmax(lo_h) + eps)`)."""
    def _lp(z: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(_np_softmax(z.astype(np.float32)), 1e-6)).astype(np.float32)

    w_arr = np.asarray(weights, dtype=np.float32)
    w_sum = max(float(w_arr.sum()), 1e-6)
    wn = w_arr / w_sum
    return (
        wn[0] * _lp(lo_onnx)
        + wn[1] * _lp(lo_rock)
        + wn[2] * _lp(lo_dtw)
        + wn[3] * _lp(lo_proto)
        + wn[4] * _lp(lo_phys)
    ).astype(np.float32)


def _ece_score(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    preds = np.argmax(probs, axis=1)
    confs = probs[np.arange(probs.shape[0]), preds]
    accs = (preds == y_true).astype(np.float64)
    ece = 0.0
    n = float(max(1, y_true.size))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bi in range(n_bins):
        m = (confs >= edges[bi]) & (confs < (edges[bi + 1] if bi < n_bins - 1 else 1.01))
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return float(ece)


def _brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(y_true.size), y_true] = 1.0
    return float(np.mean(np.sum((probs.astype(np.float64) - oh) ** 2, axis=1)))


def _fit_fusion_temperature_brier_ece(
    logp_fused: np.ndarray,
    y_true: np.ndarray,
    t_min: float = 0.45,
    t_max: float = 1.50,
    active: np.ndarray | None = None,
) -> float:
    """Fits scalar `T_final` minimizing `Brier + 0.5 * ECE` on fused log-probabilities."""
    best_t = 0.72
    best_loss = float("inf")
    for t in np.linspace(t_min, t_max, 43):
        probs = _np_softmax((logp_fused / float(t)).astype(np.float32))
        if active is not None:
            probs = _apply_active_gate(probs, active)
        loss = _brier_score(probs, y_true) + 0.5 * _ece_score(probs, y_true)
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def _median_conf_on_correct(probs: np.ndarray, y_true: np.ndarray, active_only: bool = True) -> float:
    preds = np.argmax(probs, axis=1)
    ok = (preds == y_true) & ((y_true != IDLE_IDX) if active_only else np.ones_like(y_true, dtype=bool))
    if not np.any(ok):
        return 0.0
    return round(float(np.median(probs[np.arange(y_true.size), preds][ok]) * 100.0), 2)


def _idle_fpr(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    m = (y_true == IDLE_IDX) if mask is None else ((y_true == IDLE_IDX) & mask)
    if not np.any(m):
        return 0.0
    return float(100.0 * np.mean(y_pred[m] != IDLE_IDX))


def _per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    vals = f1_score(y_true, y_pred, labels=list(range(len(PING_GESTURES))), average=None, zero_division=0)
    return {g: round(float(vals[i]), 4) for i, g in enumerate(PING_GESTURES)}


def filter_gold_manifest(
    manifest: pd.DataFrame,
    data_dir: str | Path,
    exclude_shadow: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Non-destructively filters manifest rows down to Gold-tier verified training clips.

    Rules:
    - Excludes ALL `shadow_practice` rows when `exclude_shadow=True` (default ON).
    - Keeps human-verified `live_feedback` (`/` F key), `studio`/guided, and `hostel_ambient_auto`
      (strictly under `idle`/hard-negatives).
    - For active gestures (excluding `idle`/`hard_negative` and `live_feedback`):
      - Drops low-SNR clips (`0 < min(left_snr_db, right_snr_db) < 35 dB`).
      - Drops `vision_verified == 1` clips with `0 < vision_score < 0.70`.
      - Drops dead/missed-motion clips (excluding `hold`) where `max_dr < 0.80`, `sh_excess < 1.8`,
        AND `self_pk_med < 3.0` (protects valid clips recorded during elevated noise-floor cal).
    """
    root = Path(data_dir)
    quarantine_ids = read_quarantine(root / "quarantine.json")

    keep_idx: list[int] = []
    qual_scores: list[float] = []
    excluded_shadow = 0
    excluded_low_q = 0
    quarantined_count = 0
    gold_counts: dict[str, int] = {g: 0 for g in PING_GESTURES}

    for i in range(len(manifest)):
        row = manifest.iloc[i]
        lbl = str(row["label"]).strip()
        sub = str(row.get("sublabel") or lbl).strip()
        raw_src = row.get("source")
        src = "studio" if (raw_src is None or (isinstance(raw_src, float) and np.isnan(raw_src)) or str(raw_src).strip() == "") else str(raw_src).strip()

        clip_stem = Path(str(row["path"])).stem
        if clip_stem in quarantine_ids:
            quarantined_count += 1
            continue

        if exclude_shadow and src == "shadow_practice":
            excluded_shadow += 1
            continue
        if exclude_shadow and src == "shadow_gold_90":
            try:
                vs_sg = float(row.get("vision_score") if row.get("vision_score") is not None else 0.0)
                if np.isnan(vs_sg):
                    vs_sg = 0.0
            except (TypeError, ValueError):
                vs_sg = 0.0
            if vs_sg < 0.90:
                excluded_shadow += 1
                continue
        if sub == "hostel_ambient_auto" and lbl != "idle":
            excluded_low_q += 1
            continue

        fp = root / str(row["path"])
        if not fp.is_file():
            excluded_low_q += 1
            continue

        q_score = 1.0
        if lbl != "idle" and sub not in ("hard_negative", "hostel_ambient_auto") and src not in ("live_feedback", "directed_live_90", "directed_sonar_match", "shadow_gold_90"):
            l_s = row.get("left_snr_db")
            r_s = row.get("right_snr_db")
            try:
                if l_s is not None and r_s is not None and not (isinstance(l_s, float) and np.isnan(l_s)) and not (isinstance(r_s, float) and np.isnan(r_s)):
                    min_snr = min(float(l_s), float(r_s))
                    if 0.0 < min_snr < 35.0:
                        excluded_low_q += 1
                        continue
            except (TypeError, ValueError):
                pass
            vv_raw = str(row.get("vision_verified") or "").strip().lower()
            vv = vv_raw in ("1", "true", "1.0")
            try:
                vs = float(row.get("vision_score") if row.get("vision_score") is not None else 1.0)
                if np.isnan(vs):
                    vs = 1.0
            except (TypeError, ValueError):
                vs = 1.0
            if vv and 0.0 < vs < 0.70:
                excluded_low_q += 1
                continue

            max_dr, sh_excess, self_pk_med = clip_acoustic_quality(fp)
            if lbl != "hold" and max_dr < 0.80 and sh_excess < 1.8 and self_pk_med < 3.0:
                excluded_low_q += 1
                continue
            q_score = min(10.0, max_dr) + min(10.0, self_pk_med * 0.5) + vs * 2.0
        elif src == "live_feedback":
            # Human-verified `/` F-key bursts get highest priority
            q_score = 25.0
        elif src in ("directed_live_90", "directed_sonar_match", "shadow_gold_90"):
            try:
                vs_dg = float(row.get("vision_score") if row.get("vision_score") is not None else 0.90)
                if np.isnan(vs_dg):
                    vs_dg = 0.90
            except (TypeError, ValueError):
                vs_dg = 0.90
            q_score = 24.0 + vs_dg
        else:
            try:
                vs = float(row.get("vision_score") if row.get("vision_score") is not None else 1.0)
                q_score = 1.0 if np.isnan(vs) else vs
            except (TypeError, ValueError):
                q_score = 1.0

        keep_idx.append(i)
        qual_scores.append(q_score)
        if lbl in gold_counts:
            gold_counts[lbl] += 1

    filtered = manifest.iloc[keep_idx].reset_index(drop=True)
    filtered["_gold_quality"] = np.asarray(qual_scores, dtype=np.float32)
    stats = {
        "excluded_shadow_count": int(excluded_shadow),
        "excluded_low_quality_count": int(excluded_low_q),
        "quarantined_count": int(quarantined_count),
        "gold_clip_counts": gold_counts,
        "gold_by_room_user": {
            str(room): {str(user): int(n) for user, n in rows["user"].value_counts().items()}
            for room, rows in filtered.groupby("room")
        } if {"room", "user"} <= set(filtered.columns) else {},
    }
    return filtered, stats


def _compute_sample_weights(manifest: pd.DataFrame) -> np.ndarray:
    """Computes `2.0` hard-example weights for live/directed clips where Sonar originally missed."""
    weights = np.ones(len(manifest), dtype=np.float32)
    if "source" not in manifest.columns or "was_correct" not in manifest.columns:
        return weights
    sources = manifest["source"].fillna("").astype(str).to_numpy()
    wc_col = pd.to_numeric(manifest["was_correct"], errors="coerce").to_numpy()
    for i in range(len(manifest)):
        if sources[i] in ("directed_live_90", "directed_sonar_match", "shadow_gold_90", "live_feedback"):
            if np.isfinite(wc_col[i]) and float(wc_col[i]) == 0.0:
                weights[i] = 2.0
    return weights


def _detect_flagged_bad_clips(
    manifest: pd.DataFrame,
    y_true: np.ndarray,
    hybrid_probs: np.ndarray,
    oof_lo_onnx: np.ndarray,
    oof_lo_rock: np.ndarray,
    oof_lo_phys: np.ndarray,
    max_frac_per_class: float = 0.20,
) -> list[dict[str, Any]]:
    """Post-OOF diagnostic flagging likely mislabeled/corrupted Gold clips (non-destructive).

    Flags only when ensemble OOF `P(true) < 0.15` AND `>= 2` of 3 major heads
    (`PingNet`, `MiniROCKET`, `Physics v2`) vote for a class != `true_label`.
    Capped at `<= max_frac_per_class` (20%) per class.
    """
    candidates_by_cls: dict[int, list[dict[str, Any]]] = {}
    p_onnx = np.argmax(oof_lo_onnx, axis=1)
    p_rock = np.argmax(oof_lo_rock, axis=1)
    p_phys = np.argmax(oof_lo_phys, axis=1)
    p_hyb = np.argmax(hybrid_probs, axis=1)
    cls_totals = {c: int(np.sum(y_true == c)) for c in range(len(PING_GESTURES))}

    for i in range(len(y_true)):
        yt = int(y_true[i])
        true_prob = float(hybrid_probs[i, yt])
        if true_prob >= 0.15:
            continue
        disagree = int(p_onnx[i] != yt) + int(p_rock[i] != yt) + int(p_phys[i] != yt)
        if disagree < 2:
            continue
        row = manifest.iloc[i]
        rel = str(row["path"])
        pred_idx = int(p_hyb[i])
        src_raw = row.get("source")
        src = "studio" if (src_raw is None or (isinstance(src_raw, float) and np.isnan(src_raw)) or str(src_raw).strip() == "") else str(src_raw).strip()
        item = {
            "clipId": Path(rel).stem,
            "path": rel,
            "trueLabel": PING_GESTURES[yt],
            "predLabel": PING_GESTURES[pred_idx],
            "trueProb": round(true_prob, 4),
            "predProb": round(float(hybrid_probs[i, pred_idx]), 4),
            "headVotes": int(disagree),
            "source": src,
        }
        candidates_by_cls.setdefault(yt, []).append(item)

    flagged: list[dict[str, Any]] = []
    for yt, items in candidates_by_cls.items():
        cap = int(np.floor(cls_totals.get(yt, 0) * float(max_frac_per_class)))
        if cap <= 0:
            continue
        items_sorted = sorted(items, key=lambda d: (d["trueProb"], -d["headVotes"]))
        flagged.extend(items_sorted[:cap])
    flagged.sort(key=lambda d: d["trueProb"])
    return flagged


def unique_windows(manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Repeated feedback clicks can save one stereo burst under several paths."""
    seen = {}
    keep = []
    for i, row in enumerate(manifest.itertuples(index=False)):
        with np.load(root / row.path, allow_pickle=False) as clip:
            key = hashlib.sha256(clip["doppler_l"].tobytes() + clip["doppler_r"].tobytes()).digest()
        if key in seen:
            if seen[key] != row.label:
                raise ValueError(f"Conflicting labels for identical recording: {row.path}")
            continue
        seen[key] = row.label
        keep.append(i)
    return manifest.iloc[keep].reset_index(drop=True)


def load_real_phase6_arrays(
    data_dir: str | Path,
    engine_version: str | None = None,
    room_filter: str | None = None,
    env_tier_filter: str | None = None,
    exclude_shadow: bool = True,
    return_gold_stats: bool = False,
) -> Any:
    """Loads real `.npz` clips into aligned Doppler-first `(5, 40, 32)` tensors + `(12, 40)` trajectories."""
    root = Path(data_dir)
    manifest = pd.read_csv(root / "manifest.csv")
    manifest = manifest[manifest["label"].isin(PING_GESTURES)].reset_index(drop=True)
    if engine_version and engine_version != "all":
        # A missing tag identifies legacy data, never a match for the current engine.
        versions = manifest.get("engine_version", pd.Series(index=manifest.index, dtype=object))
        manifest = manifest[versions.fillna("phase5_legacy").astype(str) == engine_version].reset_index(drop=True)
    if room_filter:
        allowed = {r.strip() for r in room_filter.split(",") if r.strip()}
        if allowed:
            manifest = manifest[manifest["room"].astype(str).isin(allowed)].reset_index(drop=True)
    if env_tier_filter and env_tier_filter != "all":
        allowed_tiers = {t.strip().lower() for t in env_tier_filter.split(",") if t.strip()}
        if allowed_tiers:
            if "env_tier" in manifest.columns:
                tier_col = manifest["env_tier"].fillna(
                    manifest["active_environment"] if "active_environment" in manifest.columns else "balanced"
                ).astype(str).str.lower()
            elif "active_environment" in manifest.columns:
                tier_col = manifest["active_environment"].fillna("balanced").astype(str).str.lower()
            else:
                tier_col = pd.Series(["balanced"] * len(manifest), index=manifest.index)
            manifest = manifest[tier_col.isin(allowed_tiers)].reset_index(drop=True)

    manifest, gold_stats = filter_gold_manifest(manifest, root, exclude_shadow=exclude_shadow)
    # Keep pre-cap Studio counts intact, but never split duplicate windows across folds.
    manifest = unique_windows(manifest, root)
    if len(manifest) == 0:
        raise ValueError(
            f"No Gold clips found in {root} matching engine_version={engine_version!r}, "
            f"room_filter={room_filter!r}, env_tier_filter={env_tier_filter!r}, exclude_shadow={exclude_shadow}"
        )

    xs: list[np.ndarray] = []
    trajs: list[np.ndarray] = []
    trajs6: list[np.ndarray] = []
    ys: list[int] = []
    abs_paths: list[str] = []

    for row in manifest.itertuples(index=False):
        fp = root / str(row.path)
        clip = np.load(fp, allow_pickle=False)
        dop_l = clip["doppler_l"]
        dop_r = clip["doppler_r"]
        zf = clip["complex_fast"]
        rmu = clip["room_mu"]
        rsig = clip["room_sigma"]
        dl_mu = float(clip["doppler_l_mu"])
        dr_mu = float(clip["doppler_r_mu"])

        xs.append(build_5ch_tensor(dop_l, dop_r, zf, rmu, rsig, dl_mu, dr_mu, align_motion=True))
        tr12 = extract_12ch_trajectory(dop_l, dop_r, zf, rmu, rsig, dl_mu, dr_mu, align_motion=True)
        trajs.append(tr12)
        trajs6.append(extract_6ch_dtw_trajectory(tr12))
        ys.append(GESTURE_TO_IDX[str(row.label)])  # type: ignore[index]
        abs_paths.append(str(fp))

    out = (
        manifest,
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(trajs, axis=0).astype(np.float32),
        np.stack(trajs6, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(abs_paths),
    )
    if return_gold_stats:
        return (*out, gold_stats)
    return out


def generate_doppler_first_pretrain_tensors(
    n_samples: int = 2000,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates physics-varied synthetic Doppler-first `(5, 40, 32)` tensors on CPU in ~1 second.

    Used strictly to pretrain `PingNet`'s 2D convolutional & TCN representations before
    RobuCIR fine-tuning on real MacBook Air clips.
    """
    rng = np.random.default_rng(seed)
    n_cls = len(PING_GESTURES)
    per_cls = max(1, n_samples // n_cls)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    t_grid = np.linspace(0.0, 1.0, WINDOW_FRAMES, dtype=np.float32)
    f_grid = np.linspace(-1.0, 1.0, 32, dtype=np.float32)

    for ci, g in enumerate(PING_GESTURES):
        for _ in range(per_cls):
            dl = rng.uniform(0.0, 0.25, size=(WINDOW_FRAMES, 32)).astype(np.float32)
            dr = rng.uniform(0.0, 0.35, size=(WINDOW_FRAMES, 32)).astype(np.float32)
            fmcw = rng.uniform(0.0, 0.25, size=(WINDOW_FRAMES, 32)).astype(np.float32)
            # Mild carrier ridge near bin 16 (mimics real laptop speaker leakage)
            car = np.exp(-((f_grid) / 0.09) ** 2)[None, :]
            dl += float(rng.uniform(0.4, 1.8)) * car
            dr += float(rng.uniform(0.8, 3.2)) * car

            amp = float(rng.uniform(1.0, 3.4))
            l_scale = float(rng.uniform(0.65, 1.35))
            r_scale = float(rng.uniform(0.65, 1.35))
            c0 = float(rng.uniform(0.32, 0.68))

            def _blob(t_c: float, t_w: float, f_c: float, f_w: float = 0.20) -> np.ndarray:
                gt = np.exp(-((t_grid - t_c) / t_w) ** 2)[:, None]
                gf = np.exp(-((f_grid - f_c) / f_w) ** 2)[None, :]
                return (gt * gf).astype(np.float32)

            if g == "idle":
                if rng.random() < 0.45:
                    # Hard-negative broadband burst without coherent velocity shift
                    bt = float(rng.uniform(0.2, 0.8))
                    dl += float(rng.uniform(0.4, 1.4)) * np.exp(-((t_grid - bt) / 0.08) ** 2)[:, None]
                    dr += float(rng.uniform(0.4, 1.4)) * np.exp(-((t_grid - bt) / 0.08) ** 2)[:, None]
                    fmcw += float(rng.uniform(0.3, 1.1)) * np.exp(-((t_grid - bt) / 0.12) ** 2)[:, None]
            elif g == "wave":
                freq = float(rng.uniform(1.8, 3.2))
                for k in range(4):
                    tc = 0.20 + k * (0.60 / 3.0)
                    fc = (0.42 if k % 2 == 0 else -0.42) * float(rng.uniform(0.75, 1.2))
                    b = _blob(tc, 0.09, fc, 0.22)
                    dl += amp * l_scale * b
                    dr += amp * r_scale * b
                fmcw += amp * 0.4 * _blob(c0, 0.22, float(rng.uniform(-0.3, 0.2)), 0.25)
            elif g == "push":
                b = _blob(c0, float(rng.uniform(0.11, 0.20)), float(rng.uniform(0.32, 0.65)), 0.24)
                dl += amp * l_scale * b
                dr += amp * r_scale * b
                fmcw += amp * 0.6 * _blob(c0, 0.18, float(rng.uniform(-0.5, -0.1)), 0.22)
            elif g == "pull":
                b = _blob(c0, float(rng.uniform(0.11, 0.20)), float(rng.uniform(-0.65, -0.32)), 0.24)
                dl += amp * l_scale * b
                dr += amp * r_scale * b
                fmcw += amp * 0.6 * _blob(c0, 0.18, float(rng.uniform(0.1, 0.5)), 0.22)
            elif g == "hold":
                r_bin = float(rng.uniform(-0.5, 0.15))
                fmcw += amp * 1.1 * (np.ones((WINDOW_FRAMES, 1)) * np.exp(-((f_grid - r_bin) / 0.18) ** 2)[None, :])
            elif g == "double_tap":
                gap = float(rng.uniform(0.24, 0.36))
                fc = float(rng.uniform(0.25, 0.60))
                b1 = _blob(c0 - gap * 0.5, 0.055, fc, 0.22)
                b2 = _blob(c0 + gap * 0.5, 0.055, fc * float(rng.uniform(0.85, 1.15)), 0.22)
                dl += amp * l_scale * (b1 + b2)
                dr += amp * r_scale * (b1 + b2)
            elif g == "orbit":
                ang = 2.0 * np.pi * float(rng.uniform(0.7, 1.2)) * t_grid
                env_l = (0.5 + 0.5 * np.cos(ang))[:, None]
                env_r = (0.5 - 0.5 * np.cos(ang))[:, None]
                v_traj = 0.45 * np.sin(ang)[:, None]
                spec_v = np.exp(-((f_grid[None, :] - v_traj) / 0.22) ** 2)
                dl += amp * l_scale * env_l * spec_v
                dr += amp * r_scale * env_r * spec_v
                fmcw += amp * 0.8 * _blob(c0, 0.28, 0.0, 0.35)
            elif g == "swipe":
                ltr = rng.random() < 0.5
                dt_off = float(rng.uniform(0.08, 0.16))
                fc = float(rng.uniform(-0.35, 0.35))
                if ltr:
                    dl += amp * l_scale * _blob(c0 - dt_off, 0.09, fc, 0.24)
                    dr += amp * r_scale * _blob(c0 + dt_off, 0.09, fc, 0.24)
                else:
                    dr += amp * r_scale * _blob(c0 - dt_off, 0.09, fc, 0.24)
                    dl += amp * l_scale * _blob(c0 + dt_off, 0.09, fc, 0.24)

            ch0 = np.clip(dl, 0.0, 8.0)
            ch1 = np.clip(dr, 0.0, 8.0)
            ch2 = np.clip(ch1 - ch0, -6.0, 6.0)
            md = 0.5 * (ch0 + ch1)
            ch3 = np.zeros_like(md)
            ch3[1:] = np.clip(md[1:] - md[:-1], -4.0, 4.0)
            ch4 = np.clip(fmcw, -0.4, 4.0)
            xs.append(np.stack([ch0, ch1, ch2, ch3, ch4], axis=0))
            ys.append(ci)

    x_arr = np.stack(xs, axis=0).astype(np.float32)
    y_arr = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(y_arr.size)
    return x_arr[perm], y_arr[perm]


def pretrain_pingnet_synthetic(
    x_syn: np.ndarray,
    y_syn: np.ndarray,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 64,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = PingNet().to(device)
    ds = TensorDataset(torch.from_numpy(x_syn), torch.from_numpy(y_syn))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            lo, _, _ = model(xb)
            loss = F.cross_entropy(lo, yb, label_smoothing=0.04)
            loss.backward()
            opt.step()
        sched.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _select_balanced_subset(
    manifest: pd.DataFrame,
    has_vk: np.ndarray,
    max_per_class: int | None,
) -> np.ndarray:
    """Deterministically selects up to `max_per_class` Gold-tier clips per gesture label.

    Never deletes anything from disk. For `idle`, keeps human-verified `live_feedback` and
    hard-negative clips alongside clean quiet idle clips. For active gestures, prioritizes
    Gold-tier acoustic clarity (`_gold_quality`: `live_feedback` > high-SNR/high-contrast Guided
    clips) — never letting noisy Vision-only clips displace cleaner Guided clips.
    """
    if max_per_class is None or max_per_class <= 0:
        return np.arange(len(manifest), dtype=np.int64)
    qscore = (
        pd.to_numeric(manifest["_gold_quality"], errors="coerce").fillna(1.0).to_numpy()
        if "_gold_quality" in manifest.columns
        else np.full(len(manifest), 1.0, dtype=np.float64)
    )
    sublabels = (
        manifest["sublabel"].fillna("").astype(str).to_numpy()
        if "sublabel" in manifest.columns
        else np.full(len(manifest), "", dtype=object)
    )
    sources = (
        manifest["source"].fillna("studio").astype(str).to_numpy()
        if "source" in manifest.columns
        else np.full(len(manifest), "studio", dtype=object)
    )
    labels = manifest["label"].astype(str).to_numpy()
    keep_idx: list[int] = []
    for g in PING_GESTURES:
        idxs = np.where(labels == g)[0]
        if idxs.size <= max_per_class:
            keep_idx.extend(int(i) for i in idxs)
            continue
        if g == "idle":
            fb_list = [int(i) for i in idxs if sources[i] == "live_feedback"]
            hn_list = [
                int(i) for i in idxs
                if sources[i] != "live_feedback" and sublabels[i] in ("hard_negative", "hostel_ambient_auto")
            ]
            clean_list = [
                int(i) for i in idxs
                if sources[i] != "live_feedback" and sublabels[i] not in ("hard_negative", "hostel_ambient_auto")
            ]
            # Interleave rooms and prefer deliberate captures over incidental noise.
            def rotate(rows):
                buckets = {}
                for i in rows:
                    room = manifest.iloc[i].get("room", "")
                    buckets.setdefault(room, []).append(i)
                return [bucket[k] for k in range(len(rows)) for bucket in buckets.values() if k < len(bucket)]

            # Reserve one deliberate eight-window session across rooms, keeping
            # room for older quiet examples and challenging negatives.
            explicit = rotate([i for i in reversed(clean_list) if sources[i] == "studio_idle"])
            reserve = min(len(explicit), 8, max_per_class // 3)
            other = rotate([i for i in reversed(clean_list) if sources[i] != "studio_idle"])
            clean_list = explicit[:reserve] + other + explicit[reserve:]
            hn_list = rotate(sorted(hn_list, key=lambda i: sublabels[i] == "hostel_ambient_auto"))
            n_clean = min(len(clean_list), max(1, max_per_class // 3, reserve + max_per_class // 6))
            chosen = fb_list + hn_list + clean_list
            if len(chosen) > max_per_class:
                n_fb = min(len(fb_list), max_per_class - n_clean)
                n_hn = min(len(hn_list), max(0, max_per_class - n_clean - n_fb))
                chosen = fb_list[:n_fb] + hn_list[:n_hn] + clean_list[: max(0, max_per_class - n_fb - n_hn)]
            keep_idx.extend(chosen)
        else:
            # Sort strictly by Gold acoustic clarity & human-verified priority (NOT has_vk)
            order = sorted(
                (int(i) for i in idxs),
                key=lambda i: (-float(qscore[i]), -int(has_vk[i]), i),
            )
            keep_idx.extend(order[:max_per_class])
    return np.asarray(sorted(keep_idx), dtype=np.int64)


def load_real_phase6_with_kinematics(
    data_dir: str | Path,
    engine_version: str | None = None,
    room_filter: str | None = None,
    env_tier_filter: str | None = None,
    max_per_class: int | None = None,
    exclude_shadow: bool = True,
    return_gold_stats: bool = False,
) -> Any:
    """Loads Gold-filtered `.npz` clips plus optional `(40, 4)` MediaPipe `vision_kinematics` + mask."""
    manifest, x_arr, tr12_arr, tr6_arr, y_arr, abs_paths, gold_stats = load_real_phase6_arrays(
        data_dir,
        engine_version=engine_version,
        room_filter=room_filter,
        env_tier_filter=env_tier_filter,
        exclude_shadow=exclude_shadow,
        return_gold_stats=True,
    )
    vks: list[np.ndarray] = []
    masks: list[bool] = []
    for fp_s in abs_paths:
        clip = np.load(fp_s, allow_pickle=False)
        has_vk = False
        vk = np.zeros((WINDOW_FRAMES, 4), dtype=np.float32)
        if "vision_kinematics" in clip.files:
            raw_vk = np.asarray(clip["vision_kinematics"], dtype=np.float32)
            flag_ok = (
                bool(np.asarray(clip["has_vision_kinematics"]).reshape(-1)[0])
                if "has_vision_kinematics" in clip.files
                else True
            )
            if flag_ok and raw_vk.shape == (WINDOW_FRAMES, 4) and np.all(np.isfinite(raw_vk)):
                vk = raw_vk
                has_vk = True
        vks.append(vk)
        masks.append(has_vk)
    vk_arr = np.stack(vks, axis=0).astype(np.float32)
    mask_arr = np.asarray(masks, dtype=bool)
    sel = _select_balanced_subset(manifest, mask_arr, max_per_class)
    if sel.size < len(manifest):
        print(
            f"[0/5] Balanced Gold subset (--max-per-class={max_per_class}): kept {sel.size}/{len(manifest)} clips "
            f"(excluded shadow={gold_stats['excluded_shadow_count']}, low_q={gold_stats['excluded_low_quality_count']})"
        )
        manifest = manifest.iloc[sel].reset_index(drop=True)
        x_arr = x_arr[sel]
        tr12_arr = tr12_arr[sel]
        tr6_arr = tr6_arr[sel]
        y_arr = y_arr[sel]
        abs_paths = abs_paths[sel]
        vk_arr = vk_arr[sel]
        mask_arr = mask_arr[sel]
    out = (
        manifest,
        x_arr,
        tr12_arr,
        tr6_arr,
        y_arr,
        abs_paths,
        vk_arr,
        mask_arr,
    )
    if return_gold_stats:
        return (*out, gold_stats)
    return out


def calibrate_conformal_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    hn_mask: np.ndarray | None = None,
    alpha: float = 0.06,
    target_fpr: float = 0.04,
) -> tuple[np.ndarray, float]:
    """Calibrates per-class abstention probability thresholds targeting `Idle+HN FPR <= target_fpr`.

    Uses a blend of conformal nonconformity quantiles over true active examples and the empirical
    false-positive tail on `idle` (prioritizing `hn_mask` when present) so uncertain bursts
    abstain cleanly to `idle` rather than emitting wrong active gestures.
    """
    n_cls = len(PING_GESTURES)
    thresholds = np.zeros(n_cls, dtype=np.float32)
    idle_rows = y_true == IDLE_IDX
    for c in range(1, n_cls):
        # Finite-sample lower-tail rank. Small validation sets often have
        # only one positive per class. Its score is not a reliable quantile.
        positive = np.sort(probs[y_true == c, c])
        rank = int(np.floor((len(positive) + 1) * alpha))
        q_pos = positive[rank - 1] if 0 < rank <= len(positive) else 0.0
        thresholds[c] = max(0.40, q_pos)

    # Reject all observed hard-negative fires, then spend the idle budget
    # on the highest-scoring remaining fires. Equality passes at runtime.
    hard = idle_rows & hn_mask if hn_mask is not None else np.zeros_like(idle_rows)
    budget = int(np.floor(target_fpr * idle_rows.sum()))
    for rows, allowed in ((hard, 0), (idle_rows, budget)):
        predicted = apply_conformal_abstention(probs, thresholds)
        fires = np.flatnonzero(rows & (predicted != IDLE_IDX))
        order = np.argsort(probs[fires, predicted[fires]])[::-1]
        for i in fires[order[allowed:]]:
            c = predicted[i]
            thresholds[c] = max(thresholds[c], np.nextafter(np.float32(probs[i, c]), np.float32(np.inf)))
    return thresholds, round(_idle_fpr(y_true, apply_conformal_abstention(probs, thresholds)), 2)


def apply_conformal_abstention(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Applies per-class abstention thresholds; uncertain active predictions revert to `idle`."""
    preds = np.argmax(probs, axis=1).astype(np.int64)
    max_p = probs[np.arange(probs.shape[0]), preds]
    cut = thresholds[preds]
    abstain = (preds != IDLE_IDX) & (max_p < cut)
    preds[abstain] = IDLE_IDX
    return preds


def _on_device_contrastive_view(xb: torch.Tensor, max_shift: int = 3, noise_std: float = 0.025) -> torch.Tensor:
    """Fast vectorized on-device view generator (random temporal shift + mild Gaussian noise)."""
    bsz, ch, t_len, f_len = xb.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (bsz, 1), device=xb.device)
    base_t = torch.arange(t_len, device=xb.device).unsqueeze(0)
    idx = torch.clamp(base_t - shifts, 0, t_len - 1)  # (B, T)
    idx_exp = idx.unsqueeze(1).unsqueeze(-1).expand(bsz, ch, t_len, f_len)
    shifted = torch.gather(xb, dim=2, index=idx_exp)
    if noise_std > 0.0:
        shifted = shifted + torch.randn_like(shifted) * float(noise_std)
    return shifted


def finetune_pingnet_robucir(
    pretrained_state: dict[str, torch.Tensor],
    x_train_aug: np.ndarray,
    y_train_aug: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 28,
    batch_size: int = 64,
    seed: int = 42,
    freeze_early: bool = True,
    kin_train_aug: np.ndarray | None = None,
    kin_mask_aug: np.ndarray | None = None,
    sample_weight_aug: np.ndarray | None = None,
    distill_weight: float = 0.35,
    supcon_weight: float = 0.25,
    supcon_temp: float = 0.12,
    use_ema: bool = False,
) -> tuple[PingNet, TemperatureScaler]:
    torch.manual_seed(seed)
    model = PingNet().to(device)
    model.load_state_dict(pretrained_state, strict=True)

    if freeze_early:
        for name, p in model.named_parameters():
            if name.startswith("doppler_encoder.stem") or name.startswith("fmcw_encoder.stem"):
                p.requires_grad_(False)

    has_kin = (
        kin_train_aug is not None
        and kin_mask_aug is not None
        and kin_train_aug.shape[0] == x_train_aug.shape[0]
        and bool(np.any(kin_mask_aug))
    )
    # Preload entire training fold directly onto device (eliminates DataLoader Python overhead)
    x_dev = torch.from_numpy(x_train_aug.astype(np.float32, copy=False)).to(device)
    y_dev = torch.from_numpy(y_train_aug.astype(np.int64, copy=False)).to(device)
    if sample_weight_aug is not None and sample_weight_aug.shape[0] == x_train_aug.shape[0]:
        sw_dev = torch.from_numpy(sample_weight_aug.astype(np.float32, copy=False)).to(device)
    else:
        sw_dev = torch.ones(x_train_aug.shape[0], dtype=torch.float32, device=device)
    kb_dev = torch.from_numpy(kin_train_aug.astype(np.float32, copy=False)).to(device) if has_kin else None  # type: ignore[union-attr]
    mb_dev = torch.from_numpy(kin_mask_aug.astype(np.float32, copy=False)).to(device) if has_kin else None  # type: ignore[union-attr]
    xv_dev = torch.from_numpy(x_val.astype(np.float32, copy=False)).to(device)
    yv_cpu = torch.from_numpy(y_val.astype(np.int64, copy=False))
    n_train = int(x_dev.shape[0])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.2e-3, weight_decay=3.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

    # Inverse-frequency class weights prevent over-represented classes from dominating gradients
    cls_counts = np.bincount(y_train_aug, minlength=len(PING_GESTURES)).astype(np.float32)
    cls_counts = np.maximum(cls_counts, 1.0)
    cw = cls_counts.sum() / (float(len(PING_GESTURES)) * cls_counts)
    cw = np.clip(cw, 0.5, 2.5)
    ce_weight = torch.from_numpy(cw).to(device)

    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().clone() for k, v in model.state_dict().items()} if use_ema else None
    )
    eval_ema_model: PingNet | None = PingNet().to(device) if use_ema else None
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    ep_times_ms: list[float] = []

    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        # Unfreeze stems gently halfway for fine alignment
        if freeze_early and ep == max(8, epochs // 2):
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=3.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - ep + 1), eta_min=5e-5)

        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            bidx = perm[start : start + batch_size]
            xb = x_dev.index_select(0, bidx)
            yb = y_dev.index_select(0, bidx)
            swb = sw_dev.index_select(0, bidx)
            opt.zero_grad(set_to_none=True)

            lo, _, _, pred_kin, proj_z1 = model.forward_with_aux(xb)
            ce_vec = F.cross_entropy(lo, yb, weight=ce_weight, label_smoothing=0.05, reduction="none")
            loss_cls = (ce_vec * swb).sum() / torch.clamp(swb.sum(), min=1.0)
            loss = loss_cls

            if has_kin and kb_dev is not None and mb_dev is not None:
                kb = kb_dev.index_select(0, bidx)
                mb = mb_dev.index_select(0, bidx)
                denom = torch.clamp(mb.sum(), min=1.0)
                per_sample = F.smooth_l1_loss(pred_kin, kb, reduction="none").mean(dim=(1, 2))
                loss = loss + distill_weight * ((per_sample * mb).sum() / denom)

            if supcon_weight > 0.0 and xb.shape[0] >= 2:
                x_v2 = _on_device_contrastive_view(xb, max_shift=3, noise_std=0.025)
                _, _, _, _, proj_z2 = model.forward_with_aux(x_v2)
                loss_sc = supervised_contrastive_loss(proj_z1, proj_z2, yb, temperature=supcon_temp)
                loss = loss + supcon_weight * loss_sc

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if ema_state is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.985).add_(v.detach(), alpha=0.015)
                        else:
                            ema_state[k].copy_(v.detach())
        sched.step()
        ep_times_ms.append((time.perf_counter() - t_ep0) * 1000.0)

        eval_target = model
        if ema_state is not None and eval_ema_model is not None:
            eval_ema_model.load_state_dict(ema_state, strict=True)
            eval_target = eval_ema_model
        eval_target.eval()
        with torch.no_grad():
            v_lo_t, _, _ = eval_target(xv_dev)
            v_loss = float(F.cross_entropy(v_lo_t.detach().cpu(), yv_cpu).item())
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            best_state = copy.deepcopy(eval_target.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    v_lo, _, _ = infer_outputs(model, x_val, device)
    scaler = TemperatureScaler().fit(v_lo, y_val)
    scaler.temperature = float(max(0.45, min(5.0, scaler.temperature)))
    setattr(model, "_last_avg_epoch_ms", float(np.mean(ep_times_ms)) if ep_times_ms else 0.0)
    return model, scaler


def _fit_rocket_linear(
    feats_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float = 300.0,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = feats_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(feats_tr.std(axis=0), 1e-4).astype(np.float32)
    xn = (feats_tr - mean) / std
    clf = RidgeClassifier(alpha=float(alpha), class_weight="balanced")
    if sample_weight is not None and sample_weight.shape[0] == y_tr.shape[0]:
        clf.fit(xn, y_tr, sample_weight=sample_weight)
    else:
        clf.fit(xn, y_tr)
    coef = np.asarray(clf.coef_, dtype=np.float32)
    intercept = np.asarray(clf.intercept_, dtype=np.float32).reshape(-1)
    return mean, std, coef, intercept


def _tune_rocket_alpha(
    feats_tr: np.ndarray,
    y_tr: np.ndarray,
    feats_val: np.ndarray,
    y_val: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    best_a = 300.0
    best_f1 = -1.0
    for a in (100.0, 250.0, 450.0, 800.0):
        m, s, c, b = _fit_rocket_linear(feats_tr, y_tr, alpha=a, sample_weight=sample_weight)
        pred = np.argmax(_score_rocket_linear(feats_val, m, s, c, b), axis=1)
        f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_a = a
    return best_a


def _score_rocket_linear(
    feats: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    xn = (feats - mean) / std
    return (xn @ coef.T + intercept[None, :]).astype(np.float32)


def _fit_physics_head(
    feats_tr: np.ndarray,
    y_tr: np.ndarray,
    c_val: float = 0.45,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = feats_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(feats_tr.std(axis=0), 1e-4).astype(np.float32)
    xn = np.clip((feats_tr - mean) / std, -5.0, 5.0)
    clf = LogisticRegression(C=float(c_val), max_iter=1500, class_weight="balanced")
    if sample_weight is not None and sample_weight.shape[0] == y_tr.shape[0]:
        clf.fit(xn, y_tr, sample_weight=sample_weight)
    else:
        clf.fit(xn, y_tr)
    coef = np.asarray(clf.coef_, dtype=np.float32)
    intercept = np.asarray(clf.intercept_, dtype=np.float32).reshape(-1)
    return mean, std, coef, intercept


def _tune_physics_c(
    feats_tr: np.ndarray,
    y_tr: np.ndarray,
    feats_val: np.ndarray,
    y_val: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    best_c = 0.45
    best_f1 = -1.0
    for c_val in (0.15, 0.35, 0.65, 1.2):
        m, s, c, b = _fit_physics_head(feats_tr, y_tr, c_val=c_val, sample_weight=sample_weight)
        pred = np.argmax(_score_physics_head(feats_val, m, s, c, b), axis=1)
        f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_c = c_val
    return best_c


def _score_physics_head(
    feats: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    xn = np.clip((feats - mean) / std, -5.0, 5.0)
    return (xn @ coef.T + intercept[None, :]).astype(np.float32)


def _fit_active_gate(
    feats_tr: np.ndarray, y_tr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Binary Stage-1 Active-vs-Idle/Hard-Neg gate fit strictly inside training fold."""
    mean = feats_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(feats_tr.std(axis=0), 1e-4).astype(np.float32)
    xn = (feats_tr - mean) / std
    y_bin = (y_tr != IDLE_IDX).astype(np.int64)
    clf = LogisticRegression(C=0.4, max_iter=1500, class_weight="balanced")
    clf.fit(xn, y_bin)
    coef = np.asarray(clf.coef_, dtype=np.float32).reshape(-1)
    intercept = float(np.asarray(clf.intercept_, dtype=np.float32).reshape(-1)[0])
    return mean, std, coef, intercept


def _score_active_gate_probs(
    feats: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    intercept: float,
) -> np.ndarray:
    xn = (feats - mean) / std
    logits = np.clip(xn @ coef + intercept, -18.0, 18.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def _apply_active_gate(probs_raw: np.ndarray, p_active: np.ndarray, *, legacy: bool = False) -> np.ndarray:
    out = np.empty_like(probs_raw, dtype=np.float32)
    act_sum = np.maximum(probs_raw[:, 1:].sum(axis=1, keepdims=True), 1e-6)
    pa = np.clip(p_active.reshape(-1, 1), 0.0, 1.0)
    if not legacy:
        # A binary activity detector may veto an uncertain gesture, but it
        # must never turn a confident multiclass Idle into an active hit.
        pa = np.minimum(pa, act_sum)
    out[:, IDLE_IDX] = (1.0 - pa).reshape(-1)
    out[:, 1:] = pa * (probs_raw[:, 1:] / act_sum)
    return out


# Fixed prior from Phase 10. No outer test labels participate in head selection.
FUSION_WEIGHTS = (0.16, 0.22, 0.08, 0.08, 0.46)


def _split_signature(root: str | Path, manifest: pd.DataFrame, folds: list[Any]) -> str:
    """Include train membership, ordered predictions and labels in the cache key."""
    return json.dumps([
        [(str(row.path), str(row.label), (Path(root) / row.path).stat().st_mtime_ns)
         for row in manifest.itertuples()],
        [[s.train_idx.tolist(), s.val_idx.tolist(), s.test_idx.tolist()] for s in folds],
    ])


def _burst_thresholds(probs: np.ndarray, labels: np.ndarray, hard: np.ndarray, alpha: float) -> np.ndarray:
    """A single burst has no sustained FMCW proof of a stationary palm.

    Require high confidence for that path only. Continuous, physically
    verified Hold detection remains separate in the live tracker.
    """
    cuts, _ = calibrate_conformal_thresholds(probs, labels, hn_mask=hard, alpha=alpha)
    hold = GESTURE_TO_IDX["hold"]
    cuts[hold] = max(cuts[hold], 1.0 - alpha)
    return cuts


def _calibrate_fold(
    calibration_logits: np.ndarray, calibration_active: np.ndarray,
    labels: np.ndarray, hard: np.ndarray, alpha: float,
    test_logits: np.ndarray, test_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Only the inner validation partition supplies labels, even for abstention."""
    temp = _fit_fusion_temperature_brier_ece(calibration_logits, labels, active=calibration_active)
    cal = _apply_active_gate(_np_softmax(calibration_logits / temp), calibration_active)
    cuts = _burst_thresholds(cal, labels, hard, alpha)
    scores = _apply_active_gate(_np_softmax(test_logits / temp), test_active)
    return scores, apply_conformal_abstention(scores, cuts), temp


def _render_phase6_charts(
    results: list[dict[str, Any]],
    cm_true: np.ndarray,
    cm_pred: np.ndarray,
    latencies_ms: list[float],
    reports_dir: Path,
    n_clips: int,
    room_name: str,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Display", "Helvetica Neue", "DejaVu Sans"],
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "text.color": "#111827",
        "axes.labelcolor": "#374151",
        "xtick.color": "#374151",
        "ytick.color": "#374151",
    })

    labels = [
        "DSP\n(Ph 2.6)",
        "LightGBM\n(72-d Kin)",
        "Physics v2\n(72-d SNR-Inv)",
        "MiniROCKET\n+ Ridge",
        "PingNet\n(MS SupCon)",
        "PingNet\nHybrid (Ph10)",
        "Hybrid +\nConformal",
    ][: len(results)]
    f1_vals = [r["cv_macro_f1"] * 100.0 for r in results]
    hn_vals = [r["hard_neg_fpr_pct"] for r in results]

    fig, ax = plt.subplots(figsize=(10.8, 4.7), dpi=220)
    x = np.arange(len(results))
    w = 0.36
    colors = ["#9CA3AF", "#6B7280", "#059669", "#3B82F6", "#6366F1", "#1D4ED8", "#0F766E"][: len(results)]
    b1 = ax.bar(x - w / 2, f1_vals, width=w, color=colors, label="5-Fold CV Macro-F1 (%)")
    b2 = ax.bar(x + w / 2, hn_vals, width=w, color="#DC2626", alpha=0.82, label="Hard-Neg Idle FPR (%) [lower is better]")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="semibold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#991B1B")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_title(
        f"Ping Phase 10.1 — Real MacBook Air 5-Fold Stratified CV ({n_clips} clips, {room_name}, MS SupCon + SNR-Inv)",
        fontsize=10.3,
        fontweight="semibold",
        pad=12,
    )
    ax.yaxis.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(reports_dir / "cross_room_ablation.png", dpi=220)
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(cm_true, cm_pred, labels=list(range(len(PING_GESTURES))), normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=220)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    pretty = [g.replace("_", " ").title() for g in PING_GESTURES]
    ax.set_xticks(range(len(pretty)))
    ax.set_yticks(range(len(pretty)))
    ax.set_xticklabels(pretty, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticklabels(pretty, fontsize=8.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v >= 0.5 or i == j:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.8, color="#FFFFFF" if v >= 55 else "#111827")
    ax.set_xlabel("Predicted Gesture", fontsize=9.5)
    ax.set_ylabel("True Gesture", fontsize=9.5)
    ax.set_title("Real MacBook Air 8×8 Confusion Matrix — PingNet Hybrid (5-Fold CV, %)", fontsize=10.3, fontweight="semibold", pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=220)
    plt.close(fig)

    # 3. Latency CDF
    lats = np.sort(np.asarray(latencies_ms, dtype=np.float64))
    cdf = np.linspace(0.0, 100.0, lats.size)
    p50 = float(np.percentile(lats, 50))
    p95 = float(np.percentile(lats, 95))
    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220)
    ax.plot(lats, cdf, color="#111827", linewidth=1.9, label="Hybrid CPU (ONNX + MiniROCKET + DTW)")
    ax.axvline(p50, color="#2563EB", linestyle="--", linewidth=1.1, label=f"p50 = {p50:.2f} ms")
    ax.axvline(p95, color="#DC2626", linestyle="--", linewidth=1.1, label=f"p95 = {p95:.2f} ms")
    ax.axvline(5.0, color="#9CA3AF", linestyle=":", linewidth=1.1, label="Budget (5 ms)")
    ax.set_xlabel("Hybrid Inference Latency per Burst (ms)", fontsize=9.5)
    ax.set_ylabel("Cumulative Share (%)", fontsize=9.5)
    ax.set_title("PingNet Hybrid CPU Latency CDF", fontsize=11, fontweight="semibold", pad=10)
    ax.set_ylim(0, 102)
    ax.set_xlim(0, max(6.0, float(lats[-1]) * 1.15))
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "latency_cdf.png", dpi=220)
    plt.close(fig)


def write_studio_readiness(
    reports_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hn_mask: np.ndarray,
    rooms: list[str],
    engine_version: str | None,
    loro_macro_f1: float | None = None,
    env_tier_counts: dict[str, int] | None = None,
    user_counts: dict[str, int] | None = None,
    per_tier_idle_fpr: dict[str, float] | None = None,
    conformal_thresholds: list[float] | None = None,
    conformal_idle_fpr: float | None = None,
    deep_optimized: bool = False,
    clutter_count: int = 0,
    kinematics_count: int = 0,
    excluded_shadow_count: int = 0,
    excluded_low_quality_count: int = 0,
    quarantined_count: int = 0,
    flagged_bad_clips: list[dict[str, Any]] | None = None,
    gold_clip_counts: dict[str, int] | None = None,
    gold_by_room_user: dict[str, dict[str, int]] | None = None,
    fast_heads_only: bool = False,
    quick_refreshed: bool = False,
) -> dict[str, Any]:
    """Exports `studio_readiness.json` consumed by the Phase 7 / 7.5 Training Studio scorecard."""
    overall_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    hn_fpr = _idle_fpr(y_true, y_pred, mask=hn_mask) if np.any(hn_mask) else _idle_fpr(y_true, y_pred)
    pc_vals = f1_score(y_true, y_pred, labels=list(range(len(PING_GESTURES))), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(PING_GESTURES))))

    per_class: list[dict[str, Any]] = []
    for ci, g in enumerate(PING_GESTURES):
        f1_v = float(pc_vals[ci])
        cnt = int(np.sum(y_true == ci))
        status = "ready" if f1_v >= 0.85 else ("amber" if f1_v >= 0.70 else "needs_more")
        row = cm[ci].copy()
        row[ci] = 0
        top_conf = "none"
        if int(row.max()) > 0:
            top_conf = PING_GESTURES[int(np.argmax(row))]
        per_class.append({
            "gesture": g,
            "f1": round(f1_v, 4),
            "count": cnt,
            "status": status,
            "topConfusion": top_conf,
        })

    doc: dict[str, Any] = {
        "overallMacroF1": round(overall_f1, 4),
        "loroMacroF1": round(loro_macro_f1, 4) if loro_macro_f1 is not None else None,
        "hardNegIdleFpr": round(hn_fpr, 2),
        "clipCount": int(y_true.size),
        "totalClips": int(y_true.size),
        "goldByRoomUser": gold_by_room_user or {},
        "totalGoldClips": sum(gold_clip_counts.values()) if gold_clip_counts else int(y_true.size),
        "clutterCount": int(clutter_count),
        "kinematicsCount": int(kinematics_count),
        "excludedShadowCount": int(excluded_shadow_count),
        "excludedLowQualityCount": int(excluded_low_quality_count),
        "quarantinedCount": int(quarantined_count),
        "flaggedBadClips": list(flagged_bad_clips) if flagged_bad_clips is not None else [],
        "goldClipCounts": dict(gold_clip_counts) if gold_clip_counts is not None else {},
        "physicsFeatureVersion": PHYSICS_FEATURE_VERSION,
        "quickRefreshed": bool(quick_refreshed),
        "evaluationHeads": ["physics", "rocket", "dtw"] if fast_heads_only else ["physics", "rocket", "dtw", "pingnet", "prototype"],
        "rooms": rooms,
        "engineVersion": engine_version or "all",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "envTierCounts": dict(env_tier_counts) if env_tier_counts is not None else {},
        "userCounts": dict(user_counts) if user_counts is not None else {},
        "perTierIdleFpr": dict(per_tier_idle_fpr) if per_tier_idle_fpr is not None else {},
        "conformalThresholds": conformal_thresholds or [],
        "conformalIdleFpr": conformal_idle_fpr,
        "deepOptimized": bool(deep_optimized),
        "perClass": per_class,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "studio_readiness.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def run_phase6(
    data_dir: str | Path = "ml/recordings",
    artifacts_dir: str | Path = "ml/artifacts",
    reports_dir: str | Path = "ml/reports",
    aug_factor: int = 12,
    pretrain_samples: int = 2000,
    pretrain_epochs: int = 16,
    ft_epochs: int = 28,
    device_pref: str = "auto",
    seed: int = 42,
    engine_version: str | None = None,
    room_filter: str | None = None,
    env_tier_filter: str | None = None,
    deep_optimize: bool = False,
    conformal_alpha: float = 0.06,
    max_per_class: int | None = None,
    exclude_shadow: bool = True,
) -> dict[str, Any]:
    art = Path(artifacts_dir)
    rep = Path(reports_dir)
    art.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    dev = select_device(device_pref)

    eff_ft_epochs = max(ft_epochs, 60) if deep_optimize else ft_epochs
    n_seeds = 3 if deep_optimize else 1

    manifest, x_all, tr12_all, tr6_all, y_all, abs_paths, vis_kin_all, has_vk_all, gold_stats = load_real_phase6_with_kinematics(
        data_dir,
        engine_version=engine_version,
        room_filter=room_filter,
        env_tier_filter=env_tier_filter,
        max_per_class=max_per_class,
        exclude_shadow=exclude_shadow,
        return_gold_stats=True,
    )
    sublabels = manifest["sublabel"].astype(str).to_numpy() if "sublabel" in manifest.columns else manifest["label"].astype(str).to_numpy()
    hn_mask = np.isin(sublabels, ["hard_negative", "hostel_ambient_auto"])
    rooms = sorted(manifest["room"].astype(str).unique().tolist())
    loro_ready = len(rooms) >= 2 and all(
        set(y_all[manifest["room"].to_numpy() == room]) == set(range(len(PING_GESTURES))) for room in rooms
    )
    clutter_x, clutter_t = load_clutter_bank(data_dir, rooms=rooms)
    users = sorted(manifest["user"].astype(str).unique().tolist())
    if "env_tier" in manifest.columns:
        tier_series = manifest["env_tier"].fillna(
            manifest["active_environment"] if "active_environment" in manifest.columns else "balanced"
        ).astype(str).str.lower()
    elif "active_environment" in manifest.columns:
        tier_series = manifest["active_environment"].fillna("balanced").astype(str).str.lower()
    else:
        tier_series = pd.Series(["balanced"] * len(manifest), index=manifest.index)
    env_tiers = tier_series.to_numpy()
    env_tier_counts = {t: int(np.sum(env_tiers == t)) for t in ("quiet", "balanced", "loud")}
    user_counts = {u: int(np.sum(manifest["user"].astype(str).to_numpy() == u)) for u in users}

    clutter_n = 0 if clutter_x is None else int(clutter_x.shape[0])
    print(
        f"[0/5] Loaded {len(manifest)} GOLD real clips (excluded shadow={gold_stats['excluded_shadow_count']}, "
        f"low_q={gold_stats['excluded_low_quality_count']}, {int(np.sum(hn_mask))} hard negatives, "
        f"{int(np.sum(has_vk_all))} w/ vision kinematics, {clutter_n} clutter snippets) | "
        f"device={dev} | deep={deep_optimize} ({n_seeds} seeds × {eff_ft_epochs} ep)"
    )
    print(f"[1/5] Pretraining PingNet on {pretrain_samples} physics-varied Doppler-first synthetic clips...")
    x_syn, y_syn = generate_doppler_first_pretrain_tensors(n_samples=pretrain_samples, seed=seed)
    pre_state = pretrain_pingnet_synthetic(x_syn, y_syn, dev, epochs=pretrain_epochs, seed=seed)

    # 1. DSP Kinematic Baseline (Phase 2.6)
    print("[2/5] Evaluating Phase 2.6 DSP Baseline...")
    dsp_oof, _ = DSPBaselineEvaluator().predict_batch(abs_paths)

    cv = stratified_kfold_splits(manifest, n_splits=5, val_frac=0.16, seed=seed, stratify_col="label")
    rocket = MiniROCKETExtractor(seed=2026)

    # Precompute raw kinematics & load versioned per-clip disk feature cache
    fcache = PerClipFeatureCache(art / ".feature_cache", rocket_seed=2026)
    rel_paths_list = manifest["path"].astype(str).tolist()
    _, _, _, phys_raw_all, rock_raw_all, cache_stats = fcache.load_batch(data_dir, rel_paths_list)
    kin_raw_all = np.stack([extract_rich_kinematics(t) for t in tr12_all], axis=0)
    sample_weights_all = _compute_sample_weights(manifest)
    hard_ex_count = int(np.sum(sample_weights_all > 1.5))
    print(
        f"[0/5] Feature cache ({PHYSICS_FEATURE_VERSION}): hits={cache_stats['hits']} misses={cache_stats['misses']} "
        f"in {cache_stats['elapsed_ms']:.1f} ms | hard-example 2x weights={hard_ex_count}"
    )

    lgb_oof = np.zeros_like(y_all)
    rock_oof = np.zeros_like(y_all)
    phys_oof = np.zeros_like(y_all)
    pn_oof = np.zeros_like(y_all)
    hybrid_oof = np.zeros_like(y_all)

    oof_lo_onnx = np.zeros((len(y_all), len(PING_GESTURES)), dtype=np.float32)
    oof_lo_rock = np.zeros((len(y_all), len(PING_GESTURES)), dtype=np.float32)
    oof_lo_dtw = np.zeros((len(y_all), len(PING_GESTURES)), dtype=np.float32)
    oof_lo_proto = np.zeros((len(y_all), len(PING_GESTURES)), dtype=np.float32)
    oof_lo_phys = np.zeros((len(y_all), len(PING_GESTURES)), dtype=np.float32)
    oof_p_active = np.zeros(len(y_all), dtype=np.float32)

    tuned_phys_cs: list[float] = []
    tuned_rock_as: list[float] = []
    fold_epoch_ms: list[float] = []
    eff_oof_probs = np.zeros_like(oof_lo_onnx)
    conf_lofo_pred = np.zeros_like(y_all)
    fold_temps: list[float] = []

    # Cache only neural scores for disjoint validation and test rows. A
    # refresh may reuse these only for the exact same split and clip versions.
    neural_cache: dict[str, np.ndarray] = {}
    print(f"[3/5] Running zero-leakage 5-Fold Stratified CV (Class-aware RobuCIR {aug_factor}× inside train folds)...")
    for fi, s in enumerate(cv):
        # Strictly expand ONLY train_idx (val & test stay 100% untouched real clips!)
        x_tr_aug, t_tr_aug, y_tr_aug = expand_robucir_dataset(
            x_all[s.train_idx],
            tr12_all[s.train_idx],
            y_all[s.train_idx],
            factor=aug_factor,
            hn_mask=hn_mask[s.train_idx],
            seed=seed + 100 + fi,
            class_names=PING_GESTURES,
            clutter_x=clutter_x,
            clutter_t=clutter_t,
            include_clutter_as_hn=(clutter_x is not None),
            idle_idx=IDLE_IDX,
        )
        n_base_aug = int(s.train_idx.size) * max(1, int(aug_factor))
        sw_tr_aug = np.ones(x_tr_aug.shape[0], dtype=np.float32)
        sw_tr_aug[:n_base_aug] = np.tile(sample_weights_all[s.train_idx], max(1, int(aug_factor)))
        kin_tr_aug = np.zeros((x_tr_aug.shape[0], WINDOW_FRAMES, 4), dtype=np.float32)
        km_tr_aug = np.zeros(x_tr_aug.shape[0], dtype=bool)
        if bool(np.any(has_vk_all[s.train_idx])):
            kin_rep = np.tile(vis_kin_all[s.train_idx], (max(1, int(aug_factor)), 1, 1))
            km_rep = np.tile(has_vk_all[s.train_idx], max(1, int(aug_factor)))
            kin_tr_aug[:n_base_aug] = kin_rep
            km_tr_aug[:n_base_aug] = km_rep

        # (a0) Phase 10 SNR-Invariant Physics v2 Head + Stage-1 Active Gate
        sw_tr = sample_weights_all[s.train_idx]
        c_val = (
            _tune_physics_c(phys_raw_all[s.train_idx], y_all[s.train_idx], phys_raw_all[s.val_idx], y_all[s.val_idx], sample_weight=sw_tr)
            if deep_optimize
            else 0.45
        )
        tuned_phys_cs.append(c_val)
        pm, ps, pc, pi = _fit_physics_head(phys_raw_all[s.train_idx], y_all[s.train_idx], c_val=c_val, sample_weight=sw_tr)
        lo_ph_te = _score_physics_head(phys_raw_all[s.test_idx], pm, ps, pc, pi)
        phys_oof[s.test_idx] = np.argmax(lo_ph_te, axis=1)
        oof_lo_phys[s.test_idx] = lo_ph_te

        gm, gs, gc, gi = _fit_active_gate(phys_raw_all[s.train_idx], y_all[s.train_idx])
        oof_p_active[s.test_idx] = _score_active_gate_probs(phys_raw_all[s.test_idx], gm, gs, gc, gi)

        # (a) LightGBM Kinematic Baseline (Phase 6 72-d features)
        lgb_tr_k = np.stack([extract_rich_kinematics(t) for t in t_tr_aug], axis=0)
        lgb_clf = LGBMClassifier(
            objective="multiclass",
            num_class=len(PING_GESTURES),
            n_estimators=220 if deep_optimize else 180,
            learning_rate=0.045 if deep_optimize else 0.05,
            num_leaves=10 if deep_optimize else 12,
            min_child_samples=12 if deep_optimize else 10,
            subsample=0.85,
            colsample_bytree=0.80,
            random_state=seed + fi,
            n_jobs=1,
            verbose=-1,
        )
        lgb_clf.fit(pd.DataFrame(lgb_tr_k), y_tr_aug, sample_weight=sw_tr_aug)
        lgb_oof[s.test_idx] = np.argmax(lgb_clf.predict_proba(pd.DataFrame(kin_raw_all[s.test_idx])), axis=1)

        # (b) MiniROCKET + Ridge (RobuCIR Augmented, fold-internal alpha tuning in deep mode)
        r_tr = rocket.transform_batch(t_tr_aug)
        r_alpha = (
            _tune_rocket_alpha(r_tr, y_tr_aug, rock_raw_all[s.val_idx], y_all[s.val_idx], sample_weight=sw_tr_aug)
            if deep_optimize
            else 300.0
        )
        tuned_rock_as.append(r_alpha)
        rmean, rstd, rcoef, rint = _fit_rocket_linear(r_tr, y_tr_aug, alpha=r_alpha, sample_weight=sw_tr_aug)
        lo_r_te = _score_rocket_linear(rock_raw_all[s.test_idx], rmean, rstd, rcoef, rint)
        rock_oof[s.test_idx] = np.argmax(lo_r_te, axis=1)
        oof_lo_rock[s.test_idx] = lo_r_te

        # (c) Multi-Scale PingNet (1-seed fast OR 3-seed EMA ensemble + SupCon + kinematic distillation)
        tr_emb_seeds: list[np.ndarray] = []
        te_emb_seeds: list[np.ndarray] = []
        te_lo_seeds: list[np.ndarray] = []
        seed_temperatures: list[float] = []
        eval_idx = np.concatenate((s.test_idx, s.val_idx))
        n_test = len(s.test_idx)
        for sd_i in range(n_seeds):
            fm, fscaler = finetune_pingnet_robucir(
                pre_state,
                x_tr_aug,
                y_tr_aug,
                x_all[s.val_idx],
                y_all[s.val_idx],
                dev,
                epochs=eff_ft_epochs,
                seed=seed + 200 + fi * 10 + sd_i,
                kin_train_aug=kin_tr_aug if bool(np.any(km_tr_aug)) else None,
                kin_mask_aug=km_tr_aug if bool(np.any(km_tr_aug)) else None,
                sample_weight_aug=sw_tr_aug,
                use_ema=deep_optimize,
            )
            fold_epoch_ms.append(float(getattr(fm, "_last_avg_epoch_ms", 0.0)))
            tr_lo_s, tr_emb_s, _ = infer_outputs(fm, x_all[s.train_idx], dev)
            te_lo_s, te_emb_s, _ = infer_outputs(fm, x_all[eval_idx], dev)
            tr_emb_seeds.append(tr_emb_s)
            te_emb_seeds.append(te_emb_s)
            te_lo_seeds.append(te_lo_s)
            seed_temperatures.append(max(0.45, fscaler.temperature))
        tr_emb = np.mean(np.stack(tr_emb_seeds, axis=0), axis=0).astype(np.float32)
        tr_emb /= np.maximum(np.linalg.norm(tr_emb, axis=1, keepdims=True), 1e-8)
        te_emb = np.mean(np.stack(te_emb_seeds, axis=0), axis=0).astype(np.float32)
        te_emb /= np.maximum(np.linalg.norm(te_emb, axis=1, keepdims=True), 1e-8)
        lo_o_te = np.mean(np.stack(te_lo_seeds, axis=0), axis=0).astype(np.float32)
        # ONNX averages seed logits first and applies one mean temperature.
        lo_o_te /= float(np.mean(seed_temperatures))
        lo_o_val, te_emb_val = lo_o_te[n_test:], te_emb[n_test:]
        lo_o_te, te_emb = lo_o_te[:n_test], te_emb[:n_test]
        pn_oof[s.test_idx] = np.argmax(lo_o_te, axis=1)
        oof_lo_onnx[s.test_idx] = lo_o_te

        # (d) Prototypes + DTW Template Bank (strictly fit on fold's real train_idx!)
        pa = PrototypeHeadAdapter().fit(tr_emb, y_all[s.train_idx])
        lo_p_te = (te_emb @ (pa.prototypes.T if pa.prototypes is not None else np.zeros((128, 8)))) * 8.0
        oof_lo_proto[s.test_idx] = lo_p_te

        dtw_bank = DTWTemplateBank(band=4, temperature=0.45).fit_medoids(
            tr6_all[s.train_idx], y_all[s.train_idx], medoids_per_class=2
        )
        lo_d_te = np.stack([dtw_bank.predict_logits(tr6_all[k]) for k in s.test_idx], axis=0)
        oof_lo_dtw[s.test_idx] = lo_d_te

        v = s.val_idx
        neural_cache[f"onnx_{fi}"] = np.vstack((lo_o_val, lo_o_te))
        neural_cache[f"proto_{fi}"] = np.vstack(((te_emb_val @ pa.prototypes.T) * 8.0, lo_p_te))
        cal_logits = _fuse_logprob_logits(
            lo_o_val, _score_rocket_linear(rock_raw_all[v], rmean, rstd, rcoef, rint),
            np.stack([dtw_bank.predict_logits(tr6_all[k]) for k in v]),
            (te_emb_val @ pa.prototypes.T) * 8.0,
            _score_physics_head(phys_raw_all[v], pm, ps, pc, pi), FUSION_WEIGHTS,
        )
        test_logits = _fuse_logprob_logits(lo_o_te, lo_r_te, lo_d_te, lo_p_te, lo_ph_te, FUSION_WEIGHTS)
        eff_oof_probs[s.test_idx], conf_lofo_pred[s.test_idx], fold_temp = _calibrate_fold(
            cal_logits, _score_active_gate_probs(phys_raw_all[v], gm, gs, gc, gi),
            y_all[v], hn_mask[v], conformal_alpha, test_logits, oof_p_active[s.test_idx],
        )
        fold_temps.append(fold_temp)

        print(
            f"  Fold {fi + 1}/{len(cv)} | PHYS={f1_score(y_all[s.test_idx], phys_oof[s.test_idx], average='macro', zero_division=0)*100:.1f}% "
            f"| LGB={f1_score(y_all[s.test_idx], lgb_oof[s.test_idx], average='macro', zero_division=0)*100:.1f}% "
            f"| ROCKET={f1_score(y_all[s.test_idx], rock_oof[s.test_idx], average='macro', zero_division=0)*100:.1f}% "
            f"| PingNet={f1_score(y_all[s.test_idx], pn_oof[s.test_idx], average='macro', zero_division=0)*100:.1f}%"
        )

    np.savez_compressed(art / ".feature_cache" / "neural_cv.npz",
                        signature=_split_signature(data_dir, manifest, cv), **neural_cache)

    # Audit the same held-out clips with the original per-window scaling.
    heads = (oof_lo_onnx, oof_lo_rock, oof_lo_dtw, oof_lo_proto, oof_lo_phys)
    w_o, w_r, w_d, w_p, w_ph = FUSION_WEIGHTS
    legacy_logits = sum(w * z / (z.std(axis=1, keepdims=True) + 1e-6)
                        for w, z in zip(FUSION_WEIGHTS, heads))
    legacy_probs = _apply_active_gate(_np_softmax(legacy_logits * 2.4), oof_p_active, legacy=True)
    oof_med_conf_before = _median_conf_on_correct(legacy_probs, y_all)
    oof_med_conf_after = _median_conf_on_correct(eff_oof_probs, y_all)
    hybrid_oof = np.argmax(eff_oof_probs, axis=1)
    unanimous = (y_all != IDLE_IDX) & np.logical_and.reduce([z.argmax(1) == y_all for z in heads])
    use_gate = True
    # Deployment only. These estimates never feed back into the scored folds.
    fusion_temp = float(np.median(fold_temps))
    conformal_thresholds = _burst_thresholds(eff_oof_probs, y_all, hn_mask, conformal_alpha)
    conf_f1 = float(f1_score(y_all, conf_lofo_pred, average="macro", zero_division=0))
    conf_idle_fpr = _idle_fpr(y_all, conf_lofo_pred)
    conf_hn_fpr = _idle_fpr(y_all, conf_lofo_pred, mask=hn_mask) if np.any(hn_mask) else 0.0

    best_phys_c = float(np.median(tuned_phys_cs)) if tuned_phys_cs else 0.45
    best_rock_a = float(np.median(tuned_rock_as)) if tuned_rock_as else 300.0
    print(
        f"[4/5] LogProb Fusion (T_final={fusion_temp:.3f}, med_conf before={oof_med_conf_before:.1f}% -> after={oof_med_conf_after:.1f}%) | "
        f"weights={(w_o, w_r, w_d, w_p, w_ph)} | Stage-1 gate={use_gate} "
        f"Conformal fold-local={conf_f1*100:.1f}% / Idle FPR={conf_idle_fpr:.1f}% / HN FPR={conf_hn_fpr:.1f}% | "
        f"C={best_phys_c:.2f}, alpha={best_rock_a:.0f}"
    )
    rng_dep = np.random.default_rng(seed)
    dep_tr, dep_val = _stratified_split(np.arange(len(manifest), dtype=np.int64), sublabels, 0.14, rng_dep)
    x_dep_aug, t_dep_aug, y_dep_aug = expand_robucir_dataset(
        x_all[dep_tr], tr12_all[dep_tr], y_all[dep_tr],
        factor=aug_factor, hn_mask=hn_mask[dep_tr], seed=seed + 999, class_names=PING_GESTURES,
        clutter_x=clutter_x, clutter_t=clutter_t, include_clutter_as_hn=(clutter_x is not None), idle_idx=IDLE_IDX,
    )
    n_dep_base = int(dep_tr.size) * max(1, int(aug_factor))
    sw_dep_aug = np.ones(x_dep_aug.shape[0], dtype=np.float32)
    sw_dep_aug[:n_dep_base] = np.tile(sample_weights_all[dep_tr], max(1, int(aug_factor)))
    kin_dep_aug = np.zeros((x_dep_aug.shape[0], WINDOW_FRAMES, 4), dtype=np.float32)
    km_dep_aug = np.zeros(x_dep_aug.shape[0], dtype=bool)
    if bool(np.any(has_vk_all[dep_tr])):
        kin_dep_aug[:n_dep_base] = np.tile(vis_kin_all[dep_tr], (max(1, int(aug_factor)), 1, 1))
        km_dep_aug[:n_dep_base] = np.tile(has_vk_all[dep_tr], max(1, int(aug_factor)))

    dep_models: list[PingNet] = []
    dep_temps: list[float] = []
    dep_embs: list[np.ndarray] = []
    for sd_i in range(n_seeds):
        dm, dsc = finetune_pingnet_robucir(
            pre_state, x_dep_aug, y_dep_aug, x_all[dep_val], y_all[dep_val],
            dev, epochs=eff_ft_epochs, seed=seed + 999 + sd_i * 17,
            kin_train_aug=kin_dep_aug if bool(np.any(km_dep_aug)) else None,
            kin_mask_aug=km_dep_aug if bool(np.any(km_dep_aug)) else None,
            sample_weight_aug=sw_dep_aug,
            use_ema=deep_optimize,
        )
        dep_models.append(dm)
        dep_temps.append(float(max(0.45, dsc.temperature)))
        _, e_s, _ = infer_outputs(dm, x_all, dev)
        dep_embs.append(e_s)
    dep_model = dep_models[0]
    dep_temp_mean = float(np.mean(dep_temps))
    all_emb = np.mean(np.stack(dep_embs, axis=0), axis=0).astype(np.float32)
    all_emb /= np.maximum(np.linalg.norm(all_emb, axis=1, keepdims=True), 1e-8)
    params = count_parameters(dep_model) * len(dep_models)
    torch.save({"state_dict": dep_model.state_dict(), "temperature": dep_temp_mean, "params": params, "n_seeds": len(dep_models)}, art / "pingnet.pt")
    onnx_path = art / "pingnet.onnx"
    max_diff = (
        export_ensemble_onnx(dep_models, onnx_path, verify_parity=True)
        if len(dep_models) > 1
        else export_onnx(dep_model, onnx_path, verify_parity=True)
    )

    # Fit final MiniROCKET+Ridge on full RobuCIR-expanded dataset
    x_full_aug, t_full_aug, y_full_aug = expand_robucir_dataset(
        x_all, tr12_all, y_all, factor=aug_factor, hn_mask=hn_mask, seed=seed + 1234, class_names=PING_GESTURES,
        clutter_x=clutter_x, clutter_t=clutter_t, include_clutter_as_hn=(clutter_x is not None), idle_idx=IDLE_IDX,
    )
    sw_full_aug = np.ones(x_full_aug.shape[0], dtype=np.float32)
    n_full_base = int(len(y_all)) * max(1, int(aug_factor))
    sw_full_aug[:n_full_base] = np.tile(sample_weights_all, max(1, int(aug_factor)))
    r_full = rocket.transform_batch(t_full_aug)
    rmean_f, rstd_f, rcoef_f, rint_f = _fit_rocket_linear(r_full, y_full_aug, alpha=best_rock_a, sample_weight=sw_full_aug)

    # Fit final Physics v2 Head & Stage-1 Active Gate on ALL real clips
    pm_f, ps_f, pc_f, pi_f = _fit_physics_head(phys_raw_all, y_all, c_val=best_phys_c, sample_weight=sample_weights_all)
    gm_f, gs_f, gc_f, gi_f = _fit_active_gate(phys_raw_all, y_all)

    # Fit final DTW medoids & Prototype bundle on ALL real clips
    dtw_full = DTWTemplateBank(band=4, temperature=0.45).fit_medoids(tr6_all, y_all, medoids_per_class=2)
    pa_full = PrototypeHeadAdapter().fit(all_emb, y_all)
    c_mean = x_all.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    c_std = np.maximum(x_all.std(axis=(0, 2, 3), keepdims=True), 0.15).astype(np.float32)
    save_adaptation_bundle(
        art / "prototypes.npz",
        prototypes=pa_full.prototypes if pa_full.prototypes is not None else np.zeros((len(PING_GESTURES), 128), dtype=np.float32),
        temperature=dep_temp_mean,
        channel_mean=c_mean,
        channel_std=c_std,
        ridge_coef=pa_full.ridge.coef_ if pa_full.ridge is not None else None,
        ridge_intercept=pa_full.ridge.intercept_ if pa_full.ridge is not None else None,
    )

    # Save Phase 9 hybrid_bundle.npz (< 1 MB) with engine_version, trained_rooms & conformal_thresholds
    hb_payload: dict[str, np.ndarray] = {
        "engine_version": np.asarray([engine_version or "phase6_100hz"]),
        "physics_feature_version": np.asarray([PHYSICS_FEATURE_VERSION]),
        "trained_rooms": np.asarray(rooms),
        "rocket_seed": np.asarray([rocket.seed], dtype=np.int32),
        "rocket_mean": rmean_f,
        "rocket_std": rstd_f,
        "rocket_coef": rcoef_f,
        "rocket_intercept": rint_f,
        "phys_mean": pm_f,
        "phys_std": ps_f,
        "phys_coef": pc_f,
        "phys_intercept": pi_f,
        "fusion_weights": np.asarray([w_o, w_r, w_d, w_p, w_ph], dtype=np.float32),
        "fusion_mode": np.asarray(["logprob"]),
        "preserve_idle": np.asarray([True]),
        "fusion_temp": np.asarray([fusion_temp], dtype=np.float32),
        "temperature": np.asarray([dep_temp_mean], dtype=np.float32),
        "conformal_thresholds": conformal_thresholds.astype(np.float32),
        "conformal_alpha": np.asarray([float(conformal_alpha)], dtype=np.float32),
        "deep_optimized": np.asarray([1 if deep_optimize else 0], dtype=np.int32),
    }
    if use_gate:
        hb_payload.update({
            "gate_mean": gm_f,
            "gate_std": gs_f,
            "gate_coef": gc_f,
            "gate_intercept": np.asarray([gi_f], dtype=np.float32),
        })
    hb_payload.update(dtw_full.to_arrays(prefix="dtw"))
    hb_path = art / "hybrid_bundle.npz"
    np.savez_compressed(hb_path, **hb_payload)

    # Measure hybrid CPU latency (ONNX + MiniROCKET + DTW)
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp0 = x_all[:1].astype(np.float32)
    for _ in range(15):
        sess.run(None, {"sonar_tensor": inp0})
        _ = rocket.transform_one(tr12_all[0])
        _ = dtw_full.predict_logits(tr6_all[0])
    lats_ms: list[float] = []
    for k in range(200):
        idx_k = k % len(y_all)
        t0 = time.perf_counter()
        sess.run(None, {"sonar_tensor": x_all[idx_k : idx_k + 1]})
        rf = rocket.transform_one(tr12_all[idx_k])
        _ = (rf - rmean_f) / rstd_f @ rcoef_f.T + rint_f
        _ = dtw_full.predict_logits(tr6_all[idx_k])
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.percentile(lats_ms, 50))
    p95_ms = float(np.percentile(lats_ms, 95))

    def _row(method: str, oof_pred: np.ndarray, p95_val: float) -> dict[str, Any]:
        return {
            "method": method,
            "cv_macro_f1": round(float(f1_score(y_all, oof_pred, average="macro", zero_division=0)), 4),
            "per_class_f1": _per_class_f1(y_all, oof_pred),
            "idle_fpr_pct": round(_idle_fpr(y_all, oof_pred), 2),
            "hard_neg_fpr_pct": round(_idle_fpr(y_all, oof_pred, mask=hn_mask) if np.any(hn_mask) else 0.0, 2),
            "depth_mae_cm": None,
            "onnx_p95_ms": round(p95_val, 3),
        }

    results = [
        _row("DSP Kinematic Baseline (Phase 2.6)", dsp_oof, 0.0),
        _row("LightGBM Kinematic Baseline (72-d)", lgb_oof, 0.0),
        _row("Physics v2 (72-d SNR-Invariant)", phys_oof, 0.0),
        _row("MiniROCKET + Ridge (RobuCIR 12×)", rock_oof, 0.0),
        _row("PingNet (Multi-Scale SupCon)", pn_oof, p95_ms),
        _row("PingNet Hybrid (Phase 10: 5-Head + Gate)", hybrid_oof, p95_ms),
        _row("PingNet Hybrid + Conformal Abstention", conf_lofo_pred, p95_ms),
    ]

    avg_epoch_ms = float(np.mean(fold_epoch_ms)) if fold_epoch_ms else 0.0
    flagged_bad = _detect_flagged_bad_clips(
        manifest, y_all, eff_oof_probs, oof_lo_onnx, oof_lo_rock, oof_lo_phys, max_frac_per_class=0.20
    )

    payload: dict[str, Any] = {
        "mode": "phase10_deep_5fold_cv" if deep_optimize else "phase10_real_5fold_cv",
        "device": str(dev),
        "deep_optimized": bool(deep_optimize),
        "physics_feature_version": PHYSICS_FEATURE_VERSION,
        "feature_cache_stats": cache_stats,
        "mps_epoch_ms": round(avg_epoch_ms, 2),
        "hard_example_count": int(hard_ex_count),
        "quarantined_count": int(gold_stats.get("quarantined_count", 0)),
        "flagged_bad_clips_count": int(len(flagged_bad)),
        "n_seeds": int(n_seeds),
        "ft_epochs": int(eff_ft_epochs),
        "dataset_clips": int(len(manifest)),
        "excluded_shadow_count": int(gold_stats["excluded_shadow_count"]),
        "excluded_low_quality_count": int(gold_stats["excluded_low_quality_count"]),
        "gold_clip_counts": gold_stats["gold_clip_counts"],
        "hard_negative_clips": int(np.sum(hn_mask)),
        "vision_kinematic_clips": int(np.sum(has_vk_all)),
        "clutter_snippets": int(clutter_n),
        "aug_factor": int(aug_factor),
        "rooms": rooms,
        "users": users,
        "louo_status": "Pending User 2" if len(users) < 2 else "Computed",
        "loro_status": "Pending Room 2" if not loro_ready else "MiniROCKET only",
        "depth_mae_status": "N/A (real unmeasured)",
        "fusion_weights": [w_o, w_r, w_d, w_p, w_ph],
        "fusion_mode": "logprob",
        "fusion_temp": float(fusion_temp),
        "fold_temperatures": fold_temps,
        "head_correct_median_pct": {
            name: _median_conf_on_correct(_np_softmax(z), y_all)
            for name, z in zip(("pingnet", "rocket", "dtw", "prototype", "physics"), heads)
        },
        "unanimous_correct_active": int(unanimous.sum()),
        "unanimous_median_pct": _median_conf_on_correct(eff_oof_probs[unanimous], y_all[unanimous]),
        "oof_brier": _brier_score(eff_oof_probs, y_all),
        "oof_ece": _ece_score(eff_oof_probs, y_all),
        "oof_med_conf_before_pct": float(oof_med_conf_before),
        "oof_med_conf_after_pct": float(oof_med_conf_after),
        "use_active_gate": bool(use_gate),
        "conformal_alpha": float(conformal_alpha),
        "conformal_thresholds": [round(float(v), 4) for v in conformal_thresholds.tolist()],
        "conformal_idle_fpr_pct": round(float(conf_idle_fpr), 2),
        "conformal_hn_fpr_pct": round(float(conf_hn_fpr), 2),
        "physics_v2_c": round(best_phys_c, 3),
        "rocket_alpha": round(best_rock_a, 1),
        "physics_v2_f1": round(float(f1_score(y_all, phys_oof, average="macro", zero_division=0)), 4),
        "params": params,
        "onnx_max_abs_diff": max_diff,
        "hybrid_bundle_bytes": int(hb_path.stat().st_size),
        "hybrid_p50_ms": round(p50_ms, 3),
        "hybrid_p95_ms": round(p95_ms, 3),
        "results": results,
    }
    (rep / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    best_pc = results[-2]["per_class_f1"]
    lines = [
        "# Ping Phase 10.1 — Real MacBook Air Hybrid Evaluation Table",
        "",
        f"- **Dataset:** `{len(manifest)}` Gold-tier real clips (`{', '.join(rooms)}`, user `{', '.join(users)}`, excluded `{gold_stats['excluded_shadow_count']}` shadow + `{gold_stats['excluded_low_quality_count']}` low-quality + `{gold_stats.get('quarantined_count', 0)}` quarantined, `{int(np.sum(hn_mask))}` hard negatives under `idle`, `{int(np.sum(has_vk_all))}` w/ vision kinematics, `{clutter_n}` clutter snippets)",
        f"- **Mode:** `{'Deep Optimize (' + str(n_seeds) + '-seed Multi-Scale SupCon EMA + SNR-Inv Physics + Conformal)' if deep_optimize else 'Fast Retrain'}` (`{eff_ft_epochs}` ep, avg `{avg_epoch_ms:.1f} ms/ep` on `{dev}`, RobuCIR `{aug_factor}×` strictly inside train folds)",
        f"- **Hybrid:** `PingNet MS-SupCon` (`{params:,}` params, ONNX parity `max_abs_diff = {max_diff:.2e}`) + `MiniROCKET/Ridge (α={best_rock_a:.0f})` + `DTW (band=4)` + `Prototypes` + `Physics v2 ({PHYSICS_FEATURE_VERSION}, C={best_phys_c:.2f})` (`weights = {w_o:.2f}/{w_r:.2f}/{w_d:.2f}/{w_p:.2f}/{w_ph:.2f}`, Stage-1 gate `{use_gate}`)",
        f"- **Conformal Abstention (`α={conformal_alpha}`):** fold-local Macro-F1 `{conf_f1*100:.1f}%`, Idle FPR `{conf_idle_fpr:.1f}%`, Hard-Neg FPR `{conf_hn_fpr:.1f}%`",
        f"- **Diagnostics:** Feature cache `hits={cache_stats['hits']}/misses={cache_stats['misses']}` (`{cache_stats['elapsed_ms']:.1f} ms`), Suspect OOF clips flagged `{len(flagged_bad)}` (non-destructive)",
        f"- **Hybrid Bundle:** `{hb_path.stat().st_size:,}` bytes | **CPU Latency:** `p50 = {p50_ms:.2f} ms`, `p95 = {p95_ms:.2f} ms`",
        f"- **Cross-Room / Depth:** LORO = `{'Pending Room 2' if not loro_ready else 'MiniROCKET only'}` · LOUO = `{'Pending User 2' if len(users) < 2 else 'Computed'}` · Depth MAE = `N/A (real unmeasured)`",
        "",
        "| Method | 5-Fold CV Macro-F1 | Idle FPR (All) | Hard-Neg Idle FPR | LORO | Hybrid p95 |",
        "| --- | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in results:
        lat_s = f"{r['onnx_p95_ms']:.2f} ms" if r["onnx_p95_ms"] > 0 else "—"
        lines.append(
            f"| {r['method']} | {r['cv_macro_f1']*100:.1f}% | {r['idle_fpr_pct']:.1f}% | "
            f"{r['hard_neg_fpr_pct']:.1f}% | Pending Room 2 | {lat_s} |"
        )
    lines.extend([
        "",
        "### Per-Class Real Macro-F1 (`PingNet Hybrid` 5-Fold OOF)",
        "",
        "| Gesture | " + " | ".join(g.replace("_", " ").title() for g in PING_GESTURES) + " |",
        "| --- | " + " | ".join("---:" for _ in PING_GESTURES) + " |",
        "| F1 | " + " | ".join(f"{best_pc[g]*100:.1f}%" for g in PING_GESTURES) + " |",
    ])
    (rep / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Optional multi-room LORO auto-detection when >= 2 rooms exist
    loro_f1: float | None = None
    if loro_ready:
        room_col = manifest["room"].astype(str).to_numpy()
        loro_pred = np.zeros_like(y_all)
        for rm in rooms:
            te_mask = room_col == rm
            tr_mask = ~te_mask
            if not np.any(te_mask) or not np.any(tr_mask):
                continue
            r_m_tr, r_s_tr, r_c_tr, r_i_tr = _fit_rocket_linear(rock_raw_all[tr_mask], y_all[tr_mask])
            lo_te = _score_rocket_linear(rock_raw_all[te_mask], r_m_tr, r_s_tr, r_c_tr, r_i_tr)
            loro_pred[te_mask] = np.argmax(lo_te, axis=1)
        loro_f1 = float(f1_score(y_all, loro_pred, average="macro", zero_division=0))

    per_tier_idle_fpr: dict[str, float] = {}
    for tier_name in ("quiet", "balanced", "loud"):
        t_idle_mask = (env_tiers == tier_name) & (y_all == IDLE_IDX)
        if np.any(t_idle_mask):
            per_tier_idle_fpr[tier_name] = round(_idle_fpr(y_all, hybrid_oof, mask=(env_tiers == tier_name)), 2)

    readiness = write_studio_readiness(
        reports_dir=rep,
        y_true=y_all,
        y_pred=hybrid_oof,
        hn_mask=hn_mask,
        rooms=rooms,
        engine_version=engine_version,
        loro_macro_f1=loro_f1,
        env_tier_counts=env_tier_counts,
        user_counts=user_counts,
        per_tier_idle_fpr=per_tier_idle_fpr,
        conformal_thresholds=[round(float(v), 4) for v in conformal_thresholds.tolist()],
        conformal_idle_fpr=round(float(conf_idle_fpr), 2),
        deep_optimized=deep_optimize,
        clutter_count=clutter_n,
        kinematics_count=int(np.sum(has_vk_all)),
        excluded_shadow_count=int(gold_stats["excluded_shadow_count"]),
        excluded_low_quality_count=int(gold_stats["excluded_low_quality_count"]),
        quarantined_count=int(gold_stats.get("quarantined_count", 0)),
        flagged_bad_clips=flagged_bad,
        gold_clip_counts=gold_stats["gold_clip_counts"],
        gold_by_room_user=gold_stats["gold_by_room_user"],
    )

    _render_phase6_charts(results, y_all, hybrid_oof, lats_ms, rep, len(manifest), rooms[0])
    print("\n" + "\n".join(lines))
    payload["studio_readiness"] = readiness
    return payload


def run_quick_refresh(
    data_dir: str | Path = "ml/recordings",
    artifacts_dir: str | Path = "ml/artifacts",
    reports_dir: str | Path = "ml/reports",
    engine_version: str | None = "phase6_100hz",
    room_filter: str | None = None,
    env_tier_filter: str | None = None,
    exclude_shadow: bool = True,
    max_per_class: int | None = None,
    conformal_alpha: float = 0.06,
    seed: int = 42,
) -> dict[str, Any]:
    """<15 s mid-session head refresh reusing frozen `pingnet.onnx` + warm `PerClipFeatureCache`.

    Refits fast heads (`Physics v2`, `Stage-1 Active Gate`, `MiniROCKET+Ridge`, `Prototypes`,
    `DTW medoids`, conformal thresholds) with honest 5-fold CV readiness telemetry.
    """
    import onnxruntime as ort

    t_start = time.perf_counter()
    art = Path(artifacts_dir)
    rep = Path(reports_dir)
    onnx_path = art / "pingnet.onnx"
    hb_path = art / "hybrid_bundle.npz"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Quick refresh requires existing {onnx_path}; run full retrain first.")

    manifest, _, _, _, y_all, _, _, has_vk, gold_stats = load_real_phase6_with_kinematics(
        data_dir,
        engine_version=engine_version,
        room_filter=room_filter,
        env_tier_filter=env_tier_filter,
        max_per_class=max_per_class,
        exclude_shadow=exclude_shadow,
        return_gold_stats=True,
    )
    sublabels = manifest["sublabel"].astype(str).to_numpy() if "sublabel" in manifest.columns else manifest["label"].astype(str).to_numpy()
    hn_mask = np.isin(sublabels, ["hard_negative", "hostel_ambient_auto"])
    rooms = sorted(manifest["room"].astype(str).unique().tolist())
    users = sorted(manifest["user"].astype(str).unique().tolist())
    sample_weights_all = _compute_sample_weights(manifest)

    fcache = PerClipFeatureCache(art / ".feature_cache", rocket_seed=2026)
    x_all, _, tr6_all, phys_raw_all, rock_raw_all, cache_stats = fcache.load_batch(
        data_dir, manifest["path"].astype(str).tolist()
    )

    # Preserve existing fusion weights / temperature / hyperparams if bundle exists
    w_o, w_r, w_d, w_p, w_ph = 0.16, 0.22, 0.08, 0.08, 0.46
    temp = 1.0
    full_temp = None
    deep_optimized = False
    use_gate = True
    phys_c = 0.45
    rock_a = 300.0
    if hb_path.is_file():
        with np.load(hb_path, allow_pickle=False) as old_hb:
            deep_optimized = "deep_optimized" in old_hb.files and bool(old_hb["deep_optimized"].item())
            if "fusion_weights" in old_hb.files and old_hb["fusion_weights"].size == 5:
                fw = np.asarray(old_hb["fusion_weights"], dtype=np.float32)
                w_o, w_r, w_d, w_p, w_ph = (float(v) for v in fw.tolist())
            if "temperature" in old_hb.files:
                temp = float(max(0.45, old_hb["temperature"].reshape(-1)[0]))
            if "fusion_temp" in old_hb.files and "fusion_mode" in old_hb.files and old_hb["fusion_mode"].item() == "logprob":
                full_temp = float(old_hb["fusion_temp"].item())

    # Single batched CPU ONNX forward pass through frozen PingNet
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _, onnx_emb, _ = sess.run(None, {"sonar_tensor": x_all.astype(np.float32)})
    score_shape = (len(y_all), len(PING_GESTURES))
    onnx_emb = np.asarray(onnx_emb, dtype=np.float32)
    onnx_emb /= np.maximum(np.linalg.norm(onnx_emb, axis=1, keepdims=True), 1e-8)

    # A frozen ONNX may have seen any of these labels. Keep both its logits
    # and derived prototypes out of CV, calibration and suspect-clip voting.
    cv = stratified_kfold_splits(manifest, n_splits=5, val_frac=0.16, seed=seed, stratify_col="label")
    oof_lo_phys = np.zeros(score_shape, dtype=np.float32)
    oof_lo_rock = np.zeros(score_shape, dtype=np.float32)
    oof_lo_dtw = np.zeros(score_shape, dtype=np.float32)
    eff_probs = np.zeros(score_shape, dtype=np.float32)
    abstained = np.zeros_like(y_all)
    fold_temps: list[float] = []
    cached: dict[str, np.ndarray] = {}
    cache_path = art / ".feature_cache" / "neural_cv.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["signature"].item() == _split_signature(data_dir, manifest, cv):
                cached = {name: cache[name] for name in cache.files}
    oof_neural = np.zeros_like(eff_probs)
    for fi, s in enumerate(cv):
        tr = s.train_idx
        sw = sample_weights_all[tr]
        phys = _fit_physics_head(phys_raw_all[tr], y_all[tr], c_val=phys_c, sample_weight=sw)
        gate = _fit_active_gate(phys_raw_all[tr], y_all[tr])
        ridge = _fit_rocket_linear(rock_raw_all[tr], y_all[tr], alpha=rock_a, sample_weight=sw)
        dtw = DTWTemplateBank(band=4, temperature=0.45).fit_medoids(tr6_all[tr], y_all[tr], medoids_per_class=2)
        idx = np.concatenate((s.val_idx, s.test_idx))
        n = len(s.val_idx)
        ph = _score_physics_head(phys_raw_all[idx], *phys)
        rock = _score_rocket_linear(rock_raw_all[idx], *ridge)
        distances = np.stack([dtw.predict_logits(tr6_all[k]) for k in idx])
        active = _score_active_gate_probs(phys_raw_all[idx], *gate)
        oof_lo_phys[s.test_idx] = ph[n:]
        oof_lo_rock[s.test_idx] = rock[n:]
        oof_lo_dtw[s.test_idx] = distances[n:]
        if cached:
            neural = cached[f"onnx_{fi}"]
            oof_neural[s.test_idx] = neural[n:]
            logits = _fuse_logprob_logits(neural, rock, distances, cached[f"proto_{fi}"], ph, FUSION_WEIGHTS)
        else:
            zeros = np.zeros_like(ph)
            logits = _fuse_logprob_logits(zeros, rock, distances, zeros, ph, (0, 0.22, 0.08, 0, 0.46))
        eff_probs[s.test_idx], abstained[s.test_idx], fold_temp = _calibrate_fold(
            logits[:n], active[:n], y_all[s.val_idx], hn_mask[s.val_idx], conformal_alpha,
            logits[n:], active[n:],
        )
        fold_temps.append(fold_temp)
    hyb_pred = np.argmax(eff_probs, axis=1)
    conf_fpr = _idle_fpr(y_all, abstained)
    # Keep the five-head deployment temperature from the last full CV when
    # available. The three-head proxy has a different logit scale.
    fusion_temp_qr = float(np.median(fold_temps)) if cached or full_temp is None else full_temp
    conformal_thresholds = _burst_thresholds(eff_probs, y_all, hn_mask, conformal_alpha)

    # Fit full-dataset heads for deployment only.
    pm_f, ps_f, pc_f, pi_f = _fit_physics_head(phys_raw_all, y_all, c_val=phys_c, sample_weight=sample_weights_all)
    gm_f, gs_f, gc_f, gi_f = _fit_active_gate(phys_raw_all, y_all)
    rm_f, rs_f, rc_f, ri_f = _fit_rocket_linear(rock_raw_all, y_all, alpha=rock_a, sample_weight=sample_weights_all)
    dtw_full = DTWTemplateBank(band=4, temperature=0.45).fit_medoids(tr6_all, y_all, medoids_per_class=2)
    pa_full = PrototypeHeadAdapter().fit(onnx_emb, y_all)

    c_mean = x_all.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    c_std = np.maximum(x_all.std(axis=(0, 2, 3), keepdims=True), 0.15).astype(np.float32)
    save_adaptation_bundle(
        art / "prototypes.npz",
        prototypes=pa_full.prototypes if pa_full.prototypes is not None else np.zeros((len(PING_GESTURES), 128), dtype=np.float32),
        temperature=temp,
        channel_mean=c_mean,
        channel_std=c_std,
        ridge_coef=pa_full.ridge.coef_ if pa_full.ridge is not None else None,
        ridge_intercept=pa_full.ridge.intercept_ if pa_full.ridge is not None else None,
    )

    hb_payload: dict[str, np.ndarray] = {
        "engine_version": np.asarray([engine_version or "phase6_100hz"]),
        "physics_feature_version": np.asarray([PHYSICS_FEATURE_VERSION]),
        "trained_rooms": np.asarray(rooms),
        "rocket_seed": np.asarray([2026], dtype=np.int32),
        "rocket_mean": rm_f,
        "rocket_std": rs_f,
        "rocket_coef": rc_f,
        "rocket_intercept": ri_f,
        "phys_mean": pm_f,
        "phys_std": ps_f,
        "phys_coef": pc_f,
        "phys_intercept": pi_f,
        "fusion_weights": np.asarray([w_o, w_r, w_d, w_p, w_ph], dtype=np.float32),
        "fusion_mode": np.asarray(["logprob"]),
        "preserve_idle": np.asarray([True]),
        "fusion_temp": np.asarray([fusion_temp_qr], dtype=np.float32),
        "temperature": np.asarray([temp], dtype=np.float32),
        "conformal_thresholds": conformal_thresholds.astype(np.float32),
        "conformal_alpha": np.asarray([float(conformal_alpha)], dtype=np.float32),
        "deep_optimized": np.asarray([int(deep_optimized)], dtype=np.int32),
    }
    if use_gate:
        hb_payload.update({
            "gate_mean": gm_f,
            "gate_std": gs_f,
            "gate_coef": gc_f,
            "gate_intercept": np.asarray([gi_f], dtype=np.float32),
        })
    hb_payload.update(dtw_full.to_arrays(prefix="dtw"))
    np.savez_compressed(hb_path, **hb_payload)

    flagged_bad = _detect_flagged_bad_clips(
        manifest, y_all, eff_probs, oof_neural if cached else oof_lo_dtw, oof_lo_rock, oof_lo_phys, max_frac_per_class=0.20
    )
    if "env_tier" in manifest.columns:
        t_ser = manifest["env_tier"].fillna("balanced").astype(str).str.lower()
    else:
        t_ser = pd.Series(["balanced"] * len(manifest), index=manifest.index)
    env_tiers = t_ser.to_numpy()
    env_tier_counts = {t: int(np.sum(env_tiers == t)) for t in ("quiet", "balanced", "loud")}
    user_counts = {u: int(np.sum(manifest["user"].astype(str).to_numpy() == u)) for u in users}

    prev_clutter_n = 0
    prev_sr_path = rep / "studio_readiness.json"
    if prev_sr_path.is_file():
        try:
            prev_sr = json.loads(prev_sr_path.read_text(encoding="utf-8"))
            prev_clutter_n = int(prev_sr.get("clutterCount") or 0)
        except Exception:
            pass

    readiness = write_studio_readiness(
        reports_dir=rep,
        y_true=y_all,
        y_pred=hyb_pred,
        hn_mask=hn_mask,
        rooms=rooms,
        engine_version=engine_version,
        env_tier_counts=env_tier_counts,
        user_counts=user_counts,
        conformal_thresholds=[round(float(v), 4) for v in conformal_thresholds.tolist()],
        conformal_idle_fpr=round(float(conf_fpr), 2),
        deep_optimized=deep_optimized,
        clutter_count=prev_clutter_n,
        kinematics_count=int(has_vk.sum()),
        excluded_shadow_count=int(gold_stats["excluded_shadow_count"]),
        excluded_low_quality_count=int(gold_stats["excluded_low_quality_count"]),
        quarantined_count=int(gold_stats.get("quarantined_count", 0)),
        flagged_bad_clips=flagged_bad,
        gold_clip_counts=gold_stats["gold_clip_counts"],
        gold_by_room_user=gold_stats["gold_by_room_user"],
        fast_heads_only=not cached,
        quick_refreshed=True,
    )
    elapsed_s = time.perf_counter() - t_start
    print(
        f"[QUICK REFRESH] Done in {elapsed_s:.2f} s | clips={len(manifest)} "
        f"| Macro-F1={readiness['overallMacroF1']*100:.1f}% | cache hits={cache_stats['hits']} misses={cache_stats['misses']} "
        f"| flagged={len(flagged_bad)}"
    )
    return {
        "quick_refreshed": True,
        "elapsed_s": round(elapsed_s, 2),
        "dataset_clips": int(len(manifest)),
        "feature_cache_stats": cache_stats,
        "studio_readiness": readiness,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ping Phase 6 RobuCIR + MiniROCKET + DTW + PingNet Hybrid evaluation.")
    parser.add_argument("--data-dir", default="ml/recordings")
    parser.add_argument("--artifacts-dir", default="ml/artifacts")
    parser.add_argument("--reports-dir", default="ml/reports")
    parser.add_argument("--aug-factor", type=int, default=12)
    parser.add_argument("--pretrain-samples", type=int, default=2000)
    parser.add_argument("--pretrain-epochs", type=int, default=16)
    parser.add_argument("--ft-epochs", type=int, default=28)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--engine-version", default=None)
    parser.add_argument("--room-filter", default=None)
    parser.add_argument("--env-tier-filter", default="all", choices=["all", "quiet", "balanced", "loud"])
    parser.add_argument("--deep-optimize", action="store_true")
    parser.add_argument("--quick-refresh", action="store_true")
    parser.add_argument("--conformal-alpha", type=float, default=0.06)
    parser.add_argument("--max-per-class", type=int, default=25)
    parser.add_argument("--exclude-shadow", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.quick_refresh:
        run_quick_refresh(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
            engine_version=args.engine_version,
            room_filter=args.room_filter,
            env_tier_filter=args.env_tier_filter,
            exclude_shadow=bool(args.exclude_shadow),
            max_per_class=(args.max_per_class if args.max_per_class > 0 else None),
            conformal_alpha=float(args.conformal_alpha),
            seed=args.seed,
        )
        return
    run_phase6(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        aug_factor=args.aug_factor,
        pretrain_samples=args.pretrain_samples,
        pretrain_epochs=args.pretrain_epochs,
        ft_epochs=args.ft_epochs,
        device_pref=args.device,
        seed=args.seed,
        engine_version=args.engine_version,
        room_filter=args.room_filter,
        env_tier_filter=args.env_tier_filter,
        deep_optimize=bool(args.deep_optimize),
        conformal_alpha=float(args.conformal_alpha),
        max_per_class=(args.max_per_class if args.max_per_class > 0 else None),
        exclude_shadow=bool(args.exclude_shadow),
    )


if __name__ == "__main__":
    main()
