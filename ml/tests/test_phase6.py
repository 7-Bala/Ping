"""Phase 6 ML unit tests: RobuCIR augmentation & record_dataset --auto-pace --dry-run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from ping_ml.augment_robucir import augment_robucir_tensor, augment_robucir_trajectory, expand_robucir_dataset


def test_robucir_augmentation_shapes_bounds_and_expansion() -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 2.0, size=(6, 5, 40, 32)).astype(np.float32)
    t12 = rng.normal(0.0, 0.5, size=(6, 12, 40)).astype(np.float32)
    y = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    hn_mask = np.array([False, True, False, False, False, False])

    ax = augment_robucir_tensor(x[2], rng, hn_bg_pool=x[hn_mask])
    assert ax.shape == (5, 40, 32)
    assert np.all(np.isfinite(ax))
    assert float(ax[0].min()) >= 0.0 and float(ax[0].max()) <= 8.0

    at = augment_robucir_trajectory(t12[2], rng, hn_traj_pool=t12[hn_mask])
    assert at.shape == (12, 40)
    assert np.all(np.isfinite(at))

    ex, et, ey = expand_robucir_dataset(x, t12, y, factor=4, hn_mask=hn_mask, seed=7)
    assert ex.shape == (24, 5, 40, 32)
    assert et.shape == (24, 12, 40)
    assert ey.shape == (24,)


def test_record_dataset_auto_pace_dry_run() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ping_ml.record_dataset",
            "--mode",
            "gesture",
            "--room",
            "room_qa",
            "--user",
            "tester",
            "--reps",
            "2",
            "--auto-pace",
            "--classes",
            "wave,double_tap",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "wave" in proc.stdout and "double_tap" in proc.stdout
    assert "dry run" in proc.stdout.lower()


def test_write_studio_readiness_schema(tmp_path) -> None:
    import json
    from ping_ml.phase6_eval import write_studio_readiness

    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], dtype=np.int64)
    y_pred = y_true.copy()
    y_pred[2] = 0
    hn_mask = np.zeros_like(y_true, dtype=bool)
    hn_mask[1] = True

    doc = write_studio_readiness(
        reports_dir=tmp_path,
        y_true=y_true,
        y_pred=y_pred,
        hn_mask=hn_mask,
        rooms=["room_qa", "room_2"],
        engine_version="phase6_100hz",
        loro_macro_f1=0.84,
        env_tier_counts={"quiet": 6, "balanced": 6, "loud": 4},
        user_counts={"bala": 10, "friend": 6},
        per_tier_idle_fpr={"quiet": 0.0, "balanced": 0.0},
    )
    saved = json.loads((tmp_path / "studio_readiness.json").read_text(encoding="utf-8"))
    assert saved["engineVersion"] == "phase6_100hz"
    assert saved["loroMacroF1"] == 0.84
    assert saved["clipCount"] == 16
    assert saved["envTierCounts"] == {"quiet": 6, "balanced": 6, "loud": 4}
    assert saved["userCounts"] == {"bala": 10, "friend": 6}
    assert saved["perTierIdleFpr"] == {"quiet": 0.0, "balanced": 0.0}
    assert len(saved["perClass"]) == 8
    assert all(r["status"] in ("ready", "amber", "needs_more") for r in saved["perClass"])
    assert doc["overallMacroF1"] > 0.80


def test_load_real_phase6_arrays_env_tier_filter(tmp_path) -> None:
    import csv
    from ping_ml.phase6_eval import load_real_phase6_arrays

    for idx, (tier, user) in enumerate((("quiet", "bala"), ("loud", "friend"))):
        rel = f"r1/wave/w{idx}.npz"
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            fp,
            doppler_l=np.full((40, 32), 0.1 + idx * 0.2, dtype=np.float32),
            doppler_r=np.full((40, 32), 0.1 + idx * 0.2, dtype=np.float32),
            complex_fast=np.ones((40, 64), dtype=np.complex64),
            room_mu=np.zeros((64,), dtype=np.float32),
            room_sigma=np.ones((64,), dtype=np.float32),
            doppler_l_mu=np.float32(0.01),
            doppler_r_mu=np.float32(0.01),
        )
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "path", "label", "sublabel", "room", "user",
            "active_environment", "ambient_noise_db", "hand_cm",
            "rep", "left_snr_db", "right_snr_db",
            "engine_version", "vision_verified", "vision_score",
            "env_tier", "disturbance_auto",
        ])
        w.writerow(["r1/wave/w0.npz", "wave", "wave", "r1", "bala", "quiet", "-60.0", "-1", "0", "48.0", "47.0", "phase6_100hz", "1", "0.95", "quiet", "0"])
        w.writerow(["r1/wave/w1.npz", "wave", "wave", "r1", "friend", "loud", "-32.0", "-1", "0", "45.0", "44.0", "phase6_100hz", "1", "0.92", "loud", "0"])

    mf_q, x_q, _, _, _, _ = load_real_phase6_arrays(tmp_path, engine_version="phase6_100hz", env_tier_filter="quiet")
    assert len(mf_q) == 1
    assert mf_q.iloc[0]["user"] == "bala"
    assert x_q.shape == (1, 5, 40, 32)

    mf_all, _, _, _, _, _ = load_real_phase6_arrays(tmp_path, engine_version="phase6_100hz", env_tier_filter="all")
    assert len(mf_all) == 2


def test_class_aware_robucir_preserves_idle_hold_and_stereo_balance() -> None:
    rng = np.random.default_rng(123)
    # Idle tensor: zero Doppler, with a strong outlier hard-negative spike passed as bg_pool
    idle_x = np.zeros((5, 40, 32), dtype=np.float32)
    spike_bg = np.full((1, 5, 40, 32), 5.0, dtype=np.float32)
    aug_idle = augment_robucir_tensor(idle_x, rng, hn_bg_pool=spike_bg, label_name="idle")
    assert float(aug_idle[:2].max()) < 0.08, "idle must not receive injected Doppler spikes"

    # Hold tensor: static FMCW channel 4 must be preserved
    hold_x = np.zeros((5, 40, 32), dtype=np.float32)
    hold_x[4] = 2.5
    aug_hold = augment_robucir_tensor(hold_x, rng, hn_bg_pool=spike_bg, label_name="hold")
    assert float(aug_hold[4].mean()) > 2.2, "hold static FMCW must be preserved"

    # Swipe tensor: L/R energy ratio must stay tightly preserved
    swipe_x = np.zeros((5, 40, 32), dtype=np.float32)
    swipe_x[0] = 2.0
    swipe_x[1] = 0.5
    swipe_x[2] = swipe_x[1] - swipe_x[0]
    aug_swipe = augment_robucir_tensor(swipe_x, rng, hn_bg_pool=None, label_name="swipe")
    orig_ratio = 2.0 / 0.5
    new_ratio = float(aug_swipe[0].mean()) / max(0.05, float(aug_swipe[1].mean()))
    assert 3.0 <= new_ratio <= 5.2, f"swipe L/R ratio distorted: {new_ratio:.2f} vs {orig_ratio:.2f}"


def test_filter_gold_manifest_excludes_shadow_and_low_quality(tmp_path: Path) -> None:
    import pandas as pd
    from ping_ml.phase6_eval import filter_gold_manifest

    def _save_npz(rel: str, dl_val: float, spike_val: float, mu: float = 0.01) -> None:
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        dl = np.full((40, 32), dl_val, dtype=np.float32)
        dr = np.full((40, 32), dl_val, dtype=np.float32)
        dl[18:22, :8] += spike_val
        np.savez_compressed(
            fp,
            doppler_l=dl,
            doppler_r=dr,
            doppler_l_mu=np.float32(mu),
            doppler_r_mu=np.float32(mu),
        )

    _save_npz("r/wave/gold_wave.npz", 0.001, 0.02, mu=0.01)       # strong active -> KEEP
    _save_npz("r/orbit/elev_mu.npz", 0.0005, 0.01, mu=0.05)      # low dr but high self_pk/med -> KEEP
    _save_npz("r/wave/shadow_wave.npz", 0.001, 0.02, mu=0.01)    # shadow_practice -> DROP
    _save_npz("r/wave/low_snr.npz", 0.001, 0.02, mu=0.01)        # SNR 28 dB -> DROP
    _save_npz("r/wave/low_vscore.npz", 0.001, 0.02, mu=0.01)     # vision_score 0.5 -> DROP
    _save_npz("r/swipe/dead_swipe.npz", 0.001, 0.0002, mu=0.20)  # dead thermal floor -> DROP
    _save_npz("r/idle/live_fb.npz", 0.001, 0.05, mu=0.01)        # human live_feedback -> KEEP

    df = pd.DataFrame([
        {"path": "r/wave/gold_wave.npz", "label": "wave", "sublabel": "wave", "source": "studio", "left_snr_db": 50.0, "right_snr_db": 52.0, "vision_verified": 1, "vision_score": 0.90},
        {"path": "r/orbit/elev_mu.npz", "label": "orbit", "sublabel": "orbit", "source": "studio", "left_snr_db": 50.0, "right_snr_db": 52.0, "vision_verified": 1, "vision_score": 0.88},
        {"path": "r/wave/shadow_wave.npz", "label": "wave", "sublabel": "wave", "source": "shadow_practice", "left_snr_db": 55.0, "right_snr_db": 55.0, "vision_verified": 1, "vision_score": 0.95},
        {"path": "r/wave/low_snr.npz", "label": "wave", "sublabel": "wave", "source": "studio", "left_snr_db": 28.0, "right_snr_db": 45.0, "vision_verified": 1, "vision_score": 0.90},
        {"path": "r/wave/low_vscore.npz", "label": "wave", "sublabel": "wave", "source": "studio", "left_snr_db": 50.0, "right_snr_db": 50.0, "vision_verified": 1, "vision_score": 0.50},
        {"path": "r/swipe/dead_swipe.npz", "label": "swipe", "sublabel": "swipe", "source": "studio", "left_snr_db": 50.0, "right_snr_db": 50.0, "vision_verified": 1, "vision_score": 0.90},
        {"path": "r/idle/live_fb.npz", "label": "idle", "sublabel": "idle", "source": "live_feedback", "left_snr_db": 0.0, "right_snr_db": 0.0, "vision_verified": 0, "vision_score": 0.0},
    ])

    gold, stats = filter_gold_manifest(df, tmp_path, exclude_shadow=True)
    kept_paths = set(gold["path"].tolist())
    assert kept_paths == {"r/wave/gold_wave.npz", "r/orbit/elev_mu.npz", "r/idle/live_fb.npz"}
    assert stats["excluded_shadow_count"] == 1
    assert stats["excluded_low_quality_count"] == 3
    # Non-destructive: every file remains untouched on disk
    for rel in df["path"].tolist():
        assert (tmp_path / rel).is_file()

    # Phase 9.4: directed_live_90 and shadow_gold_90 (>= 0.90) are Gold; < 0.90 shadow_gold_90 is excluded
    _save_npz("r/wave/dir90.npz", 0.001, 0.02, mu=0.01)
    _save_npz("r/orbit/shg90_ok.npz", 0.001, 0.02, mu=0.01)
    _save_npz("r/orbit/shg90_low.npz", 0.001, 0.02, mu=0.01)
    df2 = pd.DataFrame([
        {"path": "r/wave/dir90.npz", "label": "wave", "sublabel": "wave", "source": "directed_live_90", "left_snr_db": 55.0, "right_snr_db": 58.0, "vision_verified": 1, "vision_score": 0.96},
        {"path": "r/orbit/shg90_ok.npz", "label": "orbit", "sublabel": "orbit", "source": "shadow_gold_90", "left_snr_db": 52.0, "right_snr_db": 55.0, "vision_verified": 1, "vision_score": 0.92},
        {"path": "r/orbit/shg90_low.npz", "label": "orbit", "sublabel": "orbit", "source": "shadow_gold_90", "left_snr_db": 52.0, "right_snr_db": 55.0, "vision_verified": 1, "vision_score": 0.88},
        {"path": "r/wave/shadow_wave.npz", "label": "wave", "sublabel": "wave", "source": "shadow_practice", "left_snr_db": 55.0, "right_snr_db": 55.0, "vision_verified": 1, "vision_score": 0.95},
    ])
    gold2, stats2 = filter_gold_manifest(df2, tmp_path, exclude_shadow=True)
    assert set(gold2["path"].tolist()) == {"r/wave/dir90.npz", "r/orbit/shg90_ok.npz"}
    assert stats2["excluded_shadow_count"] == 2
