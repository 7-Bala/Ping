"""Phase 10 ML pipeline tests: SNR-invariant Physics v2, MS SupCon PingNet, cache, weights, quarantine & quick refresh."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch

from ping_backend.rocket_dtw import (
    PHYSICS_FEATURE_VERSION,
    PHYSICS_V2_DIM,
    extract_v2_physics_features,
)
from ping_backend.schemas import PING_GESTURES
from ping_ml.feature_cache import PerClipFeatureCache
from ping_ml.phase6_eval import (
    _compute_sample_weights,
    _detect_flagged_bad_clips,
    _fit_fusion_temperature_brier_ece,
    _fuse_logprob_logits,
    _median_conf_on_correct,
    _np_softmax,
    filter_gold_manifest,
)
from ping_ml.pingnet import (
    PingNet,
    count_parameters,
    export_ensemble_onnx,
    supervised_contrastive_loss,
)


def _synth_raw_clip(seed: int = 7, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, 40, dtype=np.float32)[:, None]
    f = np.linspace(-1.0, 1.0, 32, dtype=np.float32)[None, :]
    base_l = rng.uniform(0.05, 0.12, size=(40, 32)).astype(np.float32) * scale
    base_r = rng.uniform(0.05, 0.12, size=(40, 32)).astype(np.float32) * scale
    # Add carrier ridge at bin 16 and moving wave blob
    carrier = (2.5 * np.exp(-((f) / 0.08) ** 2)).astype(np.float32) * scale
    blob = (1.6 * np.exp(-((t - 0.5) / 0.14) ** 2) * np.exp(-((f - 0.4) / 0.16) ** 2)).astype(np.float32) * scale
    dop_l = base_l + carrier + blob
    dop_r = base_r + carrier + blob * 0.9
    zf = (rng.normal(0.0, 0.15, size=(40, 64)) + 1j * rng.normal(0.0, 0.15, size=(40, 64))).astype(np.complex64) * scale
    return dop_l, dop_r, zf, float(0.45 * scale), float(0.45 * scale)


def test_physics_v2_snr_gain_invariance() -> None:
    assert PHYSICS_FEATURE_VERSION == "v3_snr_inv_72"
    assert PHYSICS_V2_DIM == 72
    dl1, dr1, zf1, m1l, m1r = _synth_raw_clip(seed=11, scale=1.0)
    dl2, dr2, zf2, m2l, m2r = _synth_raw_clip(seed=11, scale=2.0)
    dl4, dr4, zf4, m4l, m4r = _synth_raw_clip(seed=11, scale=4.0)

    f1 = extract_v2_physics_features(dl1, dr1, zf1, m1l, m1r, align_motion=False)
    f2 = extract_v2_physics_features(dl2, dr2, zf2, m2l, m2r, align_motion=False)
    f4 = extract_v2_physics_features(dl4, dr4, zf4, m4l, m4r, align_motion=False)

    assert f1.shape == (PHYSICS_V2_DIM,)
    assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2)) and np.all(np.isfinite(f4))
    # Outer-shoulder log-normalized ratio dims [49:59] and dual-scale temporal dims [66:72]
    # must stay invariant under 2x and 4x linear gain scaling.
    inv_idx = list(range(49, 59)) + list(range(66, 72))
    diff_2x = float(np.max(np.abs(f2[inv_idx] - f1[inv_idx])))
    diff_4x = float(np.max(np.abs(f4[inv_idx] - f1[inv_idx])))
    assert diff_2x < 0.08, f"2x gain shift too large on invariant dims: {diff_2x:.4f}"
    assert diff_4x < 0.12, f"4x gain shift too large on invariant dims: {diff_4x:.4f}"


def test_multiscale_supcon_pingnet_onnx_parity_and_latency(tmp_path: Path) -> None:
    torch.manual_seed(42)
    models = [PingNet().eval() for _ in range(3)]
    assert count_parameters(models[0]) < 150_000

    x = torch.randn(8, 5, 40, 32)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    lo, emb, dp, pk, z1 = models[0].forward_with_aux(x)
    _, _, _, _, z2 = models[0].forward_with_aux(x + 0.02 * torch.randn_like(x))
    assert lo.shape == (8, len(PING_GESTURES))
    assert emb.shape == (8, 128)
    assert dp.shape == (8,)
    assert pk.shape == (8, 40, 4)
    assert z1.shape == (8, 64)
    sc = supervised_contrastive_loss(z1, z2, y, temperature=0.12)
    assert torch.isfinite(sc) and float(sc.item()) >= 0.0

    onnx_path = tmp_path / "pingnet_ms_ens.onnx"
    max_diff = export_ensemble_onnx(models, onnx_path, verify_parity=True, atol=1e-4)
    assert max_diff < 1e-4

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    # Training-only heads (kinematics_head / proj_head) must NOT appear in ONNX outputs
    out_names = [o.name for o in sess.get_outputs()]
    assert out_names == ["logits", "embedding", "depth_cm"]

    inp = np.random.default_rng(3).normal(0.0, 0.5, size=(1, 5, 40, 32)).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"sonar_tensor": inp})
    lats = []
    for _ in range(60):
        t0 = time.perf_counter()
        sess.run(None, {"sonar_tensor": inp})
        lats.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(lats, 95)) < 4.0


def test_feature_cache_hit_and_invalidation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    data_dir.mkdir()
    dl, dr, zf, ml, mr = _synth_raw_clip(seed=5, scale=1.0)
    fp = data_dir / "wave_001.npz"
    np.savez_compressed(
        fp,
        doppler_l=dl,
        doppler_r=dr,
        complex_fast=zf,
        room_mu=np.zeros(64, dtype=np.float32),
        room_sigma=np.ones(64, dtype=np.float32),
        doppler_l_mu=np.asarray(ml, dtype=np.float32),
        doppler_r_mu=np.asarray(mr, dtype=np.float32),
    )

    c1 = PerClipFeatureCache(cache_dir, rocket_seed=2026)
    _, _, _, ph1, _, st1 = c1.load_batch(data_dir, ["wave_001.npz"])
    assert st1["misses"] == 1 and st1["hits"] == 0
    assert ph1.shape == (1, PHYSICS_V2_DIM)

    # Warm hit
    _, _, _, ph2, _, st2 = c1.load_batch(data_dir, ["wave_001.npz"])
    assert st2["hits"] == 1 and st2["misses"] == 0
    np.testing.assert_allclose(ph1, ph2)

    # Feature version invalidation
    c_ver = PerClipFeatureCache(cache_dir, rocket_seed=2026, feature_version="v_future_test")
    _, _, _, _, _, st_ver = c_ver.load_batch(data_dir, ["wave_001.npz"])
    assert st_ver["misses"] == 1 and st_ver["hits"] == 0

    # mtime invalidation
    os.utime(fp, (time.time() + 10, time.time() + 10))
    _, _, _, _, _, st_mt = c1.load_batch(data_dir, ["wave_001.npz"])
    assert st_mt["misses"] == 1 and st_mt["hits"] == 0


def test_sample_weights_quarantine_and_flagged_bad_clips(tmp_path: Path) -> None:
    df = pd.DataFrame([
        {"path": "room/wave/w1.npz", "label": "wave", "sublabel": "wave", "source": "directed_live_90", "was_correct": 0},
        {"path": "room/wave/w2.npz", "label": "wave", "sublabel": "wave", "source": "directed_live_90", "was_correct": 1},
        {"path": "room/wave/w3.npz", "label": "wave", "sublabel": "wave", "source": "studio", "was_correct": 0},
        {"path": "room/wave/w4.npz", "label": "wave", "sublabel": "wave", "source": "live_feedback", "was_correct": 0},
        {"path": "room/wave/w5.npz", "label": "wave", "sublabel": "wave", "source": "studio", "was_correct": np.nan},
    ])
    sw = _compute_sample_weights(df)
    np.testing.assert_allclose(sw, [2.0, 1.0, 1.0, 2.0, 1.0])

    # Non-destructive quarantine filtering
    for rel in df["path"]:
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        dl, dr, zf, ml, mr = _synth_raw_clip(seed=9, scale=1.0)
        np.savez_compressed(
            fp, doppler_l=dl, doppler_r=dr, complex_fast=zf,
            room_mu=np.zeros(64, dtype=np.float32), room_sigma=np.ones(64, dtype=np.float32),
            doppler_l_mu=np.asarray(ml, dtype=np.float32), doppler_r_mu=np.asarray(mr, dtype=np.float32),
        )
    (tmp_path / "quarantine.json").write_text(json.dumps({"clipIds": ["w2", "w5"]}), encoding="utf-8")
    filt, stats = filter_gold_manifest(df, tmp_path, exclude_shadow=True)
    assert stats["quarantined_count"] == 2
    assert len(filt) == 3
    assert (tmp_path / "room/wave/w2.npz").is_file()  # untouched on disk!

    # Post-OOF suspect flagging capped at <= 20% per class (5 wave clips -> cap = 1)
    y_true = np.array([1, 1, 1, 1, 1], dtype=np.int64)
    probs = np.zeros((5, 8), dtype=np.float32)
    probs[:, 7] = 0.85
    probs[:, 1] = 0.05  # < 0.15
    probs[2, 1] = 0.02  # lowest -> should be picked first
    lo_bad = np.zeros((5, 8), dtype=np.float32)
    lo_bad[:, 7] = 5.0
    flagged = _detect_flagged_bad_clips(df, y_true, probs, lo_bad, lo_bad, lo_bad, max_frac_per_class=0.20)
    assert len(flagged) == 1
    assert flagged[0]["clipId"] == "w3"
    assert flagged[0]["trueLabel"] == "wave" and flagged[0]["predLabel"] == "swipe"


def test_phase101_logprob_fusion_sharpening_and_sonar_match_gold_filter(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, k = 80, len(PING_GESTURES)
    y = np.arange(n) % k
    # Simulate heads where MiniROCKET/DTW have accurate top-1 but low logit std (~0.6)
    def _mk(std_scale: float) -> np.ndarray:
        z = rng.normal(0.0, 0.25 * std_scale, size=(n, k)).astype(np.float32)
        z[np.arange(n), y] += 1.6 * std_scale
        return z

    lo_o, lo_r, lo_d, lo_p, lo_ph = _mk(1.2), _mk(0.55), _mk(0.50), _mk(1.8), _mk(1.4)
    w = (0.16, 0.22, 0.08, 0.08, 0.46)
    raw_flat = _np_softmax((lo_r * 1.0))  # flat MiniROCKET probabilities (~45-55%)
    lp = _fuse_logprob_logits(lo_o, lo_r, lo_d, lo_p, lo_ph, w)
    t_opt = _fit_fusion_temperature_brier_ece(lp, y)
    assert 0.45 <= t_opt <= 1.50
    probs_cal = _np_softmax((lp / t_opt).astype(np.float32))
    med_flat = _median_conf_on_correct(raw_flat, y, active_only=True)
    med_cal = _median_conf_on_correct(probs_cal, y, active_only=True)
    assert med_cal > med_flat + 20.0, f"Expected log-prob calibration lift: {med_flat:.1f}% -> {med_cal:.1f}%"

    # Verify directed_sonar_match is included in filter_gold_manifest (even when vision_score < 0.90)
    fp = tmp_path / "room_t" / "wave" / "dirsn_wave.npz"
    fp.parent.mkdir(parents=True, exist_ok=True)
    dl, dr, zf, ml, mr = _synth_raw_clip(seed=13, scale=1.0)
    np.savez_compressed(
        fp, doppler_l=dl, doppler_r=dr, complex_fast=zf,
        room_mu=np.zeros(64, dtype=np.float32), room_sigma=np.ones(64, dtype=np.float32),
        doppler_l_mu=np.asarray(ml, dtype=np.float32), doppler_r_mu=np.asarray(mr, dtype=np.float32),
    )
    mf = pd.DataFrame([
        {
            "path": "room_t/wave/dirsn_wave.npz",
            "label": "wave",
            "sublabel": "wave",
            "source": "directed_sonar_match",
            "vision_score": 0.62,
            "vision_verified": 1,
            "left_snr_db": 52.0,
            "right_snr_db": 56.0,
        }
    ])
    filt, stats = filter_gold_manifest(mf, tmp_path, exclude_shadow=True)
    assert len(filt) == 1
    assert stats["excluded_shadow_count"] == 0
    assert stats["excluded_low_quality_count"] == 0


def test_fold_calibration_is_independent_of_test_batch() -> None:
    from ping_ml.phase6_eval import _calibrate_fold

    rng = np.random.default_rng(72)
    y = np.tile(np.arange(8), 3)
    calibration = rng.normal(size=(24, 8)).astype(np.float32)
    test = rng.normal(size=(10, 8)).astype(np.float32)
    args = (calibration, rng.random(24), y, y == 0, 0.06)
    probs, labels, temp = _calibrate_fold(*args, test, np.ones(10))
    one, label, same_temp = _calibrate_fold(*args, test[:1], np.ones(1))
    np.testing.assert_allclose(probs[:1], one)
    assert labels[0] == label[0] and temp == same_temp


def test_hard_negative_is_rejected_even_with_remaining_idle_budget() -> None:
    from ping_ml.phase6_eval import calibrate_conformal_thresholds, apply_conformal_abstention

    y = np.zeros(30, dtype=int)
    probs = np.eye(8, dtype=np.float32)[y]
    probs[0, :2] = [0.06, 0.94]
    cuts, fpr = calibrate_conformal_thresholds(probs, y, hn_mask=np.arange(30) == 0)
    assert apply_conformal_abstention(probs, cuts)[0] == 0
    assert fpr == 0


def test_active_gate_never_promotes_idle_to_a_gesture() -> None:
    from ping_ml.phase6_eval import _apply_active_gate

    raw = np.array([[0.97, 0.03], [0.04, 0.96]], dtype=np.float32)
    gated = _apply_active_gate(raw, np.array([0.99, 0.91]))
    np.testing.assert_allclose(gated, [[0.97, 0.03], [0.09, 0.91]], atol=1e-6)
    np.testing.assert_allclose(gated.sum(axis=1), 1.0)


def test_cli_preserves_manifest_and_engine_selection(tmp_path):
    import csv
    from concurrent.futures import ThreadPoolExecutor
    from ping_ml.record_dataset import _append_manifest
    from ping_ml.phase6_eval import load_real_phase6_arrays
    from ping_backend.recording_store import ENGINE_VERSION, read_quarantine

    path = tmp_path / "manifest.csv"
    path.write_text("path,label,custom\nold.npz,idle,retain\n")
    def save(i):
        _append_manifest(path, {"path": f"{i}.npz", "label": "idle", "active_environment": "quiet"})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(save, range(10)))
    with path.open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 11 and rows[0]["custom"] == "retain"
    assert all(r["engine_version"] == ENGINE_VERSION for r in rows[1:])
    with pytest.raises(ValueError, match="No Gold clips"):
        load_real_phase6_arrays(tmp_path, engine_version="missing")
    q = tmp_path / "quarantine.json"
    q.write_text('["old"]')
    assert read_quarantine(q) == {"old"}
    q.write_text('{"clipIds":"old"}')
    with pytest.raises(ValueError, match="quarantine"):
        load_real_phase6_arrays(tmp_path, engine_version=ENGINE_VERSION)
