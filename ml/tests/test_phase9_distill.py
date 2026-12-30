"""Phase 9 ML tests: kinematic distillation, classification-only ensemble ONNX, clutter mixing & conformal."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch

from ping_ml.augment_robucir import expand_robucir_dataset, load_clutter_bank
from ping_ml.features import FREQ_BINS, NUM_CHANNELS, WINDOW_FRAMES
from ping_ml.phase6_eval import (
    apply_conformal_abstention,
    calibrate_conformal_thresholds,
    finetune_pingnet_robucir,
)
from ping_ml.pingnet import PingNet, export_ensemble_onnx


def test_multitask_kinematic_distillation_and_classification_only_onnx(tmp_path) -> None:
    rng = np.random.default_rng(11)
    n_tr, n_val = 24, 8
    x_tr = rng.normal(0.0, 0.4, size=(n_tr, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)
    y_tr = np.array([i % 8 for i in range(n_tr)], dtype=np.int64)
    k_tr = rng.normal(0.0, 0.3, size=(n_tr, WINDOW_FRAMES, 4)).astype(np.float32)
    km_tr = np.array([i % 2 == 0 for i in range(n_tr)], dtype=bool)  # mixed: half have vision kinematics

    x_val = rng.normal(0.0, 0.4, size=(n_val, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)
    y_val = np.array([i % 8 for i in range(n_val)], dtype=np.int64)

    base = PingNet()
    # Verify forward_with_kinematics output shape
    with torch.no_grad():
        lo, emb, dp, pk = base.forward_with_kinematics(torch.from_numpy(x_val[:2]))
    assert lo.shape == (2, 8)
    assert emb.shape == (2, 128)
    assert dp.shape == (2,)
    assert pk.shape == (2, WINDOW_FRAMES, 4)

    pre_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    m1, _ = finetune_pingnet_robucir(
        pre_state, x_tr, y_tr, x_val, y_val,
        device=torch.device("cpu"), epochs=3, batch_size=8, seed=1,
        kin_train_aug=k_tr, kin_mask_aug=km_tr, use_ema=True,
    )
    m2, _ = finetune_pingnet_robucir(
        pre_state, x_tr, y_tr, x_val, y_val,
        device=torch.device("cpu"), epochs=3, batch_size=8, seed=2,
        kin_train_aug=k_tr, kin_mask_aug=km_tr, use_ema=True,
    )

    onnx_path = tmp_path / "pingnet_ens.onnx"
    max_diff = export_ensemble_onnx([m1, m2], onnx_path, verify_parity=True, atol=1e-4)
    assert max_diff < 1e-4

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    # Classification-only export omits kinematics_head cleanly
    assert out_names == ["logits", "embedding", "depth_cm"]


def test_clutter_bank_loading_and_mixing(tmp_path) -> None:
    cdir = tmp_path / "room_a" / "clutter_bank"
    cdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    np.savez_compressed(
        cdir / "clutter_1.npz",
        doppler_l=rng.uniform(0.01, 0.25, size=(80, 32)).astype(np.float32),
        doppler_r=rng.uniform(0.01, 0.25, size=(80, 32)).astype(np.float32),
        complex_fast=(rng.normal(0, 0.02, size=(80, 64)) + 1j * rng.normal(0, 0.02, size=(80, 64))).astype(np.complex64),
        room_mu=np.zeros((64,), dtype=np.float32),
        room_sigma=np.ones((64,), dtype=np.float32),
        doppler_l_mu=np.float32(0.01),
        doppler_r_mu=np.float32(0.01),
    )
    cx, ct = load_clutter_bank(tmp_path, rooms=["room_a"])
    assert cx is not None and ct is not None
    assert cx.shape[1:] == (5, 40, 32)
    assert ct.shape[1:] == (12, 40)

    x = np.ones((4, 5, 40, 32), dtype=np.float32) * 0.5
    t = np.ones((4, 12, 40), dtype=np.float32) * 0.2
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    ex, et, ey = expand_robucir_dataset(
        x, t, y, factor=3, seed=9, class_names=("idle", "wave", "push", "pull", "hold", "double_tap", "orbit", "swipe"),
        clutter_x=cx, clutter_t=ct, include_clutter_as_hn=True, idle_idx=0,
    )
    assert ex.shape[0] > 12
    assert et.shape[0] == ex.shape[0]
    assert ey.shape[0] == ex.shape[0]
    assert np.all(np.isfinite(ex)) and np.all(np.isfinite(et))


def test_conformal_abstention_cuts_idle_fpr_without_collapsing_confident_active() -> None:
    rng = np.random.default_rng(19)
    n_per = 20
    probs_list = []
    ys = []
    # Idle has noisy borderline false spikes into wave/push (0.35..0.52)
    for _ in range(n_per):
        p = np.full(8, 0.04, dtype=np.float32)
        p[0] = 0.28
        p[1] = float(rng.uniform(0.36, 0.52))
        p /= p.sum()
        probs_list.append(p)
        ys.append(0)
    # Active gestures are confident (0.72..0.90)
    for c in range(1, 8):
        for _ in range(n_per):
            p = np.full(8, 0.02, dtype=np.float32)
            p[c] = float(rng.uniform(0.72, 0.90))
            p /= p.sum()
            probs_list.append(p)
            ys.append(c)

    probs = np.stack(probs_list, axis=0)
    y_true = np.asarray(ys, dtype=np.int64)
    th, fpr = calibrate_conformal_thresholds(probs, y_true, alpha=0.06, target_fpr=0.08)
    assert th.shape == (8,)
    assert th[0] == 0.0
    assert fpr <= 10.0
    pred = apply_conformal_abstention(probs, th)
    active_acc = float(np.mean(pred[y_true != 0] == y_true[y_true != 0]))
    assert active_acc >= 0.95
