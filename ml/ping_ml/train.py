"""End-to-end PingNet trainer with cosine LR, class balancing, early stopping, and ONNX export."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import PING_GESTURES
from .adapt import PrototypeHeadAdapter, TemperatureScaler, save_adaptation_bundle
from .features import GESTURE_TO_IDX, augment_tensor, build_tensor_from_clip
from .pingnet import PingNet, count_parameters, export_onnx, select_device
from .splits import within_room_split


class SonarTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        depths: np.ndarray,
        augment: bool = False,
        seed: int = 42,
        aug_kwargs: dict[str, float | int] | None = None,
    ) -> None:
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.depths = np.asarray(depths, dtype=np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.aug_kwargs: dict[str, float | int] = aug_kwargs or {}

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xi = augment_tensor(self.x[idx], self.rng, **self.aug_kwargs) if self.augment else self.x[idx]  # type: ignore[arg-type]
        return (
            torch.from_numpy(xi.copy()),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.depths[idx], dtype=torch.float32),
        )


def load_dataset_arrays(data_dir: str | Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Loads `manifest.csv` (filtering to the 8 gesture classes) into `(df, X, y, depths)`."""
    root = Path(data_dir)
    manifest = pd.read_csv(root / "manifest.csv")
    manifest = manifest[manifest["label"].isin(PING_GESTURES)].reset_index(drop=True)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    depths: list[float] = []
    for row in manifest.itertuples(index=False):
        clip = np.load(root / str(row.path), allow_pickle=False)
        xs.append(build_tensor_from_clip(clip))
        ys.append(GESTURE_TO_IDX[str(row.label)])  # type: ignore[index]
        d = float(row.hand_cm) if hasattr(row, "hand_cm") and np.isfinite(row.hand_cm) else -1.0
        depths.append(d)

    return (
        manifest,
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(depths, dtype=np.float32),
    )


def infer_outputs(
    model: PingNet,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs batched inference returning `(logits, embeddings, depth_cm)` as NumPy arrays."""
    model.eval()
    logits_all: list[np.ndarray] = []
    emb_all: list[np.ndarray] = []
    dep_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            lo, em, dp = model(xb)
            logits_all.append(lo.cpu().numpy())
            emb_all.append(em.cpu().numpy())
            dep_all.append(dp.cpu().numpy())
    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(emb_all, axis=0),
        np.concatenate(dep_all, axis=0),
    )


def train_pingnet(
    x_train: np.ndarray,
    y_train: np.ndarray,
    d_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    d_val: np.ndarray,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-2,
    patience: int = 10,
    label_smoothing: float = 0.05,
    depth_weight: float = 0.04,
    pretrained_doppler: str | Path | None = None,
    device: torch.device | None = None,
    seed: int = 42,
    verbose: bool = True,
    aug_kwargs: dict[str, float | int] | None = None,
    sample_weight_mult: np.ndarray | None = None,
    idle_fp_penalty: float = 0.0,
) -> tuple[PingNet, TemperatureScaler, float]:
    """Trains `PingNet` with class-balanced sampling, cosine LR, and early stopping on val macro-F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or select_device("auto")

    model = PingNet().to(dev)
    if pretrained_doppler is not None and Path(pretrained_doppler).is_file():
        model.load_pretrained_doppler_encoder(pretrained_doppler)

    # Class-balanced sampler (optionally boosted on hard-negative idle clips)
    counts = np.bincount(y_train, minlength=len(PING_GESTURES)).astype(np.float64)
    inv_w = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    sample_weights = inv_w[y_train]
    if sample_weight_mult is not None and sample_weight_mult.shape[0] == y_train.shape[0]:
        sample_weights = sample_weights * np.asarray(sample_weight_mult, dtype=np.float64)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(y_train),
        replacement=True,
    )

    train_ds = SonarTensorDataset(x_train, y_train, d_train, augment=True, seed=seed, aug_kwargs=aug_kwargs)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    idle_idx = GESTURE_TO_IDX["idle"]

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb, db in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            db = db.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits, _, depth_pred = model(xb)
            ce = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
            valid_d = db >= 10.0
            if torch.any(valid_d):
                d_loss = F.smooth_l1_loss(depth_pred[valid_d] / 10.0, db[valid_d] / 10.0)
            else:
                d_loss = torch.zeros((), device=dev)
            if idle_fp_penalty > 0.0:
                idle_mask = yb == idle_idx
                if torch.any(idle_mask):
                    probs_idle = torch.softmax(logits[idle_mask], dim=1)
                    fp_loss = (1.0 - probs_idle[:, idle_idx]).mean()
                else:
                    fp_loss = torch.zeros((), device=dev)
            else:
                fp_loss = torch.zeros((), device=dev)
            loss = ce + depth_weight * d_loss + idle_fp_penalty * fp_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        val_logits, _, _ = infer_outputs(model, x_val, dev)
        val_pred = np.argmax(val_logits, axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_loss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(y_val)).item())

        improved = (val_f1 > best_f1 + 1e-4) or (abs(val_f1 - best_f1) <= 1e-4 and val_loss < best_val_loss - 1e-4)
        if improved:
            best_f1 = val_f1
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or bad_epochs == 0):
            avg_l = total_loss / max(1, len(train_loader))
            print(f"  epoch {epoch:02d}/{epochs} | loss={avg_l:.4f} | val_f1={val_f1:.4f} | val_loss={val_loss:.4f} | best={best_f1:.4f}")

        if bad_epochs >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()

    # Post-hoc temperature calibration on validation logits
    val_logits, _, _ = infer_outputs(model, x_val, dev)
    scaler = TemperatureScaler().fit(val_logits, y_val)
    return model, scaler, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PingNet and export ONNX + adaptation bundle.")
    parser.add_argument("--data-dir", default="ml/data_synthetic")
    parser.add_argument("--out-dir", default="ml/artifacts")
    parser.add_argument("--pretrained-doppler", default=None)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = select_device(args.device)
    print(f"Training PingNet on device={dev} ...")

    manifest, x_all, y_all, d_all = load_dataset_arrays(args.data_dir)
    split = within_room_split(manifest, seed=args.seed)
    model, scaler, best_val_f1 = train_pingnet(
        x_all[split.train_idx],
        y_all[split.train_idx],
        d_all[split.train_idx],
        x_all[split.val_idx],
        y_all[split.val_idx],
        d_all[split.val_idx],
        epochs=args.epochs,
        batch_size=args.batch_size,
        pretrained_doppler=args.pretrained_doppler,
        device=dev,
        seed=args.seed,
    )

    test_logits, _, _ = infer_outputs(model, x_all[split.test_idx], dev)
    test_f1 = float(f1_score(y_all[split.test_idx], np.argmax(test_logits, axis=1), average="macro", zero_division=0))

    # Save checkpoint (.pt gitignored), ONNX + prototypes bundle (< 2 MB tracked!)
    ckpt_path = out_dir / "pingnet.pt"
    torch.save({"state_dict": model.state_dict(), "temperature": scaler.temperature, "params": count_parameters(model)}, ckpt_path)

    onnx_path = out_dir / "pingnet.onnx"
    max_diff = export_onnx(model, onnx_path, verify_parity=True)

    _, train_emb, _ = infer_outputs(model, x_all[split.train_idx], dev)
    proto_adapter = PrototypeHeadAdapter().fit(train_emb, y_all[split.train_idx])
    ch_mean = x_all[split.train_idx].mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    ch_std = np.maximum(x_all[split.train_idx].std(axis=(0, 2, 3), keepdims=True), 0.15).astype(np.float32)
    proto_path = save_adaptation_bundle(
        out_dir / "prototypes.npz",
        prototypes=proto_adapter.prototypes if proto_adapter.prototypes is not None else np.zeros((len(PING_GESTURES), 128), dtype=np.float32),
        temperature=scaler.temperature,
        channel_mean=ch_mean,
        channel_std=ch_std,
        ridge_coef=proto_adapter.ridge.coef_ if proto_adapter.ridge is not None else None,
        ridge_intercept=proto_adapter.ridge.intercept_ if proto_adapter.ridge is not None else None,
    )

    summary = {
        "device": str(dev),
        "params": count_parameters(model),
        "best_val_f1": round(best_val_f1, 4),
        "test_f1": round(test_f1, 4),
        "temperature": round(scaler.temperature, 4),
        "onnx_max_abs_diff": max_diff,
        "onnx_bytes": onnx_path.stat().st_size,
        "prototypes_bytes": proto_path.stat().st_size,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
