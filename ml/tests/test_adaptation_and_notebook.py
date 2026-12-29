"""Tests for Option B 5-second room adaptation suite and Colab notebook integrity."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ping_ml.adapt import (
    AdaBNAdapter,
    PrototypeHeadAdapter,
    RoomNormCalibrator,
    TemperatureScaler,
    TentAdapter,
    load_adaptation_bundle,
    save_adaptation_bundle,
)
from ping_ml.features import FREQ_BINS, NUM_CHANNELS, WINDOW_FRAMES
from ping_ml.pingnet import PingNet


def test_option_b_adaptation_modules_fast_and_valid(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    idle_x = rng.normal(0.2, 0.1, size=(6, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)
    sup_x = rng.normal(0.5, 0.4, size=(16, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)
    sup_y = np.arange(16, dtype=np.int64) % 8
    qry_x = rng.normal(0.5, 0.4, size=(8, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS)).astype(np.float32)

    model = PingNet().eval()
    t0 = time.perf_counter()

    rn = RoomNormCalibrator().fit(idle_x)
    sup_n = rn.transform(sup_x)
    qry_n = rn.transform(qry_x)
    assert np.all(np.isfinite(sup_n)) and np.all(np.isfinite(qry_n))

    m_ada = AdaBNAdapter().adapt(model, torch.from_numpy(sup_n))
    m_tent = TentAdapter(steps=2, lr=3e-3).adapt(model, torch.from_numpy(sup_n))
    with torch.no_grad():
        sup_lo, sup_emb, _ = m_ada(torch.from_numpy(sup_n))
        qry_lo, qry_emb, _ = m_tent(torch.from_numpy(qry_n))

    pa = PrototypeHeadAdapter().fit(sup_emb.numpy(), sup_y)
    adapted_logits = pa.predict_logits(qry_emb.numpy(), base_logits=qry_lo.numpy())
    assert adapted_logits.shape == (8, 8)
    assert np.all(np.isfinite(adapted_logits))

    scaler = TemperatureScaler().fit(sup_lo.numpy(), sup_y)
    probs = scaler.predict_proba(adapted_logits)
    assert probs.shape == (8, 8)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 5000.0
    # Assert Stage 1a + Stage 2 adaptation (no backprop) fits strictly < 200 ms on CPU
    t1 = time.perf_counter()
    RoomNormCalibrator().fit(idle_x)
    PrototypeHeadAdapter().fit(sup_emb.numpy(), sup_y)
    TemperatureScaler().fit(sup_lo.numpy(), sup_y)
    assert (time.perf_counter() - t1) * 1000.0 < 200.0

    bundle_path = save_adaptation_bundle(
        tmp_path / "prototypes.npz",
        prototypes=pa.prototypes if pa.prototypes is not None else np.zeros((8, 128), dtype=np.float32),
        temperature=scaler.temperature,
        channel_mean=rn.channel_mean,
        channel_std=rn.channel_std,
        ridge_coef=pa.ridge.coef_ if pa.ridge is not None else None,
        ridge_intercept=pa.ridge.intercept_ if pa.ridge is not None else None,
    )
    loaded = load_adaptation_bundle(bundle_path)
    assert loaded.prototypes.shape == (8, 128)
    assert len(loaded.class_names) == 8
    assert np.isfinite(loaded.temperature)


def test_colab_notebook_json_and_code_cells_compile() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "colab_train_pingnet.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for idx, cell in enumerate(code_cells):
        src_lines = cell["source"]
        cleaned = "\n".join(
            line.rstrip("\n")
            for line in src_lines
            if not line.lstrip().startswith(("!", "%"))
        )
        compile(cleaned, f"colab_train_pingnet.ipynb#cell_{idx}", "exec")
