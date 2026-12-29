"""Tests for 5-channel tensor contract, 48 kHz noise mixing, and zero-leakage splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ping_backend.config import SonarConfig
from ping_backend.sonar_engine import MockSonarSource
from ping_ml.features import (
    FREQ_BINS,
    NUM_CHANNELS,
    WINDOW_FRAMES,
    augment_tensor,
    build_tensor_from_arrays,
    extract_tabular_features,
    mix_48k_noise_and_reprocess,
)
from ping_ml.splits import assert_disjoint_split, loro_splits, louo_splits, stratified_kfold_splits, within_room_split


def _make_manifest() -> pd.DataFrame:
    rows = []
    idx = 0
    for room in ("room_a", "room_b", "room_c"):
        for user in ("u1", "u2", "u3"):
            for label in ("idle", "wave", "push", "pull", "hold", "double_tap", "orbit", "swipe"):
                for rep in range(3):
                    rows.append({
                        "path": f"clips/{idx:04d}.npz",
                        "label": label,
                        "room": room,
                        "user": user,
                        "rep": rep,
                    })
                    idx += 1
    return pd.DataFrame(rows)


def test_tensor_shape_finite_tabular_and_augment() -> None:
    rng = np.random.default_rng(7)
    dop_l = np.abs(rng.normal(0.01, 0.02, size=(WINDOW_FRAMES, 32))).astype(np.float32)
    dop_r = np.abs(rng.normal(0.01, 0.02, size=(WINDOW_FRAMES, 32))).astype(np.float32)
    z_fast = (rng.normal(0, 0.05, size=(WINDOW_FRAMES, 224)) + 1j * rng.normal(0, 0.05, size=(WINDOW_FRAMES, 224))).astype(np.complex64)
    mu = np.zeros(224, dtype=np.float32)
    sig = np.full(224, 0.03, dtype=np.float32)

    t = build_tensor_from_arrays(dop_l, dop_r, z_fast, mu, sig, 0.005, 0.005)
    assert t.shape == (NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)
    assert t.dtype == np.float32
    assert np.all(np.isfinite(t))

    feats = extract_tabular_features(t)
    assert feats.shape == (56,)
    assert np.all(np.isfinite(feats))

    aug = augment_tensor(t, rng)
    assert aug.shape == t.shape
    assert np.all(np.isfinite(aug))


def test_mix_48k_noise_and_reprocess_runs_real_sonar_engine() -> None:
    cfg = SonarConfig(warmup_frames=6, lock_frames=6, startup_calibration_sec=0.0, mock_audio=True)
    src = MockSonarSource(cfg, scripted=False, noise_profile="quiet", seed=19)
    src.set_target(32.0, gain=0.40)
    raw = np.concatenate([src.next_frame() for _ in range(72)])
    rng = np.random.default_rng(20)
    noise = rng.normal(0.0, 0.08, size=48_000 * 2).astype(np.float32)

    tensor, amb_db, env = mix_48k_noise_and_reprocess(
        raw, cfg=cfg, noise_48k=noise, snr_db=6.0, clap_amp=0.75, add_rir=True, rng=rng, n_warmup_cal_frames=28
    )
    assert tensor.shape == (NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)
    assert np.all(np.isfinite(tensor))
    assert np.isfinite(amb_db)
    assert env in ("quiet", "balanced", "loud")


def test_splits_are_strictly_leakage_free() -> None:
    df = _make_manifest()
    w = within_room_split(df, seed=1)
    assert_disjoint_split(df, w)
    assert w.train_idx.size > 0 and w.val_idx.size > 0 and w.test_idx.size > 0

    u_folds = louo_splits(df, seed=2)
    assert len(u_folds) == 3
    for f in u_folds:
        assert_disjoint_split(df, f)
        assert set(df.iloc[f.train_idx]["user"]).isdisjoint(set(df.iloc[f.test_idx]["user"]))

    r_folds = loro_splits(df, support_shots_per_class=2, seed=3)
    assert len(r_folds) == 3
    for f in r_folds:
        assert_disjoint_split(df, f)
        train_rooms = set(df.iloc[f.train_idx]["room"])
        test_rooms = set(df.iloc[f.test_idx]["room"])
        sup_rooms = set(df.iloc[f.support_idx]["room"])
        assert train_rooms.isdisjoint(test_rooms)
        assert sup_rooms == test_rooms
        assert set(f.support_idx.tolist()).isdisjoint(set(f.test_idx.tolist()))


def test_single_room_single_user_kfold_and_empty_loro_louo() -> None:
    rows = []
    idx = 0
    for sublabel, label in [
        ("idle", "idle"),
        ("hard_negative", "idle"),
        ("wave", "wave"),
        ("push", "push"),
    ]:
        for rep in range(10):
            rows.append({
                "path": f"clips/{idx:04d}.npz",
                "label": label,
                "sublabel": sublabel,
                "room": "room_loud",
                "user": "bala",
                "rep": rep,
            })
            idx += 1
    df = pd.DataFrame(rows)
    assert loro_splits(df) == []
    assert louo_splits(df) == []
    folds = stratified_kfold_splits(df, n_splits=5, stratify_col="sublabel", seed=42)
    assert len(folds) == 5
    covered = []
    for f in folds:
        assert_disjoint_split(df, f)
        covered.extend(f.test_idx.tolist())
    assert sorted(covered) == list(range(len(df)))
