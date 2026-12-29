"""Tests for PingNet architecture, ISAC-Gesture pretraining load, ONNX parity, and CPU latency."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from ping_ml.features import FREQ_BINS, NUM_CHANNELS, WINDOW_FRAMES
from ping_ml.pingnet import (
    PingNet,
    build_isac_pretrain_model,
    count_parameters,
    export_onnx,
)
from ping_ml.public_datasets import ISACGestureDataset


def test_pingnet_param_budget_and_shapes() -> None:
    model = PingNet()
    n_params = count_parameters(model)
    assert n_params < 150_000, f"PingNet exceeded 150K params: {n_params}"

    x = torch.randn(4, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)
    logits, emb, depth = model(x)
    assert logits.shape == (4, 8)
    assert emb.shape == (4, 128)
    assert depth.shape == (4,)
    norms = torch.linalg.norm(emb, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert bool(torch.all((depth >= 10.0) & (depth <= 90.0)))


def test_isac_pretrain_weight_loading_from_synthetic_pngs(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    for cls in ("push", "wave"):
        cdir = tmp_path / "isac" / cls
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            arr = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(cdir / f"s_{i}.png")

    ds = ISACGestureDataset.from_local_dir(tmp_path / "isac")
    assert len(ds) == 4
    wrap = build_isac_pretrain_model(num_classes=2)
    x = torch.from_numpy(np.stack([ds[i][0] for i in range(4)], axis=0))
    out = wrap(x)
    assert out.shape == (4, 2)

    ckpt_path = tmp_path / "doppler_pretrained.pt"
    torch.save({"state_dict": wrap.doppler_encoder.state_dict()}, ckpt_path)

    model = PingNet()
    unexpected = model.load_pretrained_doppler_encoder(ckpt_path)
    assert unexpected == []


def test_onnx_export_parity_and_cpu_latency(tmp_path: Path) -> None:
    model = PingNet().eval()
    onnx_path = tmp_path / "pingnet.onnx"
    max_diff = export_onnx(model, onnx_path, verify_parity=True, atol=1e-4)
    assert max_diff < 1e-4

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = np.random.default_rng(9).normal(0.0, 0.5, size=(1, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)
    for _ in range(15):
        sess.run(None, {"sonar_tensor": inp})
    times_ms = []
    for _ in range(120):
        t0 = time.perf_counter()
        sess.run(None, {"sonar_tensor": inp})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(times_ms, 95))
    assert p95 < 10.0, f"ONNX CPU p95 latency too high: {p95:.2f} ms"
