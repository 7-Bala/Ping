"""Phase 6 ML unit tests: RobuCIR augmentation & record_dataset --auto-pace --dry-run."""

from __future__ import annotations

import subprocess
import sys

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
    )
    saved = json.loads((tmp_path / "studio_readiness.json").read_text(encoding="utf-8"))
    assert saved["engineVersion"] == "phase6_100hz"
    assert saved["loroMacroF1"] == 0.84
    assert saved["clipCount"] == 16
    assert len(saved["perClass"]) == 8
    assert all(r["status"] in ("ready", "amber", "needs_more") for r in saved["perClass"])
    assert doc["overallMacroF1"] > 0.80
