"""Option B: 5-Second Cross-Room Adaptation (Stage 1a/1b/1c + Stage 2 Prototype/Ridge Head)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifier

from . import PING_GESTURES
from .pingnet import PingNet


class RoomNormCalibrator:
    """Stage 1a: Re-centers channel statistics using 5 seconds of idle room tensors."""

    def __init__(self, blend: float = 1.0) -> None:
        self.blend = float(max(0.0, min(1.0, blend)))
        self.room_mu: np.ndarray | None = None
        self.room_sigma: np.ndarray | None = None
        self.doppler_l_mu: float | None = None
        self.doppler_r_mu: float | None = None
        self.channel_mean: np.ndarray | None = None
        self.channel_std: np.ndarray | None = None

    def fit(self, idle_tensors: np.ndarray) -> RoomNormCalibrator:
        """Fits per-channel idle baseline statistics on `(N, 5, T, F)` idle windows."""
        x = np.asarray(idle_tensors, dtype=np.float32)
        if x.ndim != 4 or x.shape[0] == 0:
            raise ValueError(f"Expected (N, C, T, F) idle tensors, got {x.shape}")
        self.channel_mean = x.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        self.channel_std = np.maximum(x.std(axis=(0, 2, 3), keepdims=True), 0.15).astype(np.float32)
        return self

    def fit_raw_floors(
        self,
        fast_mags: np.ndarray,
        doppler_l: np.ndarray,
        doppler_r: np.ndarray,
    ) -> RoomNormCalibrator:
        """Computes Phase 2.6-compatible robust `(room_mu, room_sigma, doppler_l_mu, doppler_r_mu)`."""
        stack = np.asarray(fast_mags, dtype=np.float64)
        mu = np.median(stack, axis=0)
        mad = 1.4826 * np.median(np.abs(stack - mu), axis=0)
        p95_spread = np.maximum(0.0, np.percentile(stack, 95, axis=0) - mu)
        floor = max(float(np.median(mad)) * 0.65, float(np.mean(np.std(stack, axis=0))) * 0.5, 0.022)
        self.room_mu = mu.astype(np.float32)
        self.room_sigma = np.maximum.reduce([mad, np.full_like(mad, floor), p95_spread * 0.9]).astype(np.float32)
        dl = np.asarray(doppler_l, dtype=np.float64)
        dr = np.asarray(doppler_r, dtype=np.float64)
        self.doppler_l_mu = max(float(np.median(dl)), float(np.percentile(dl, 95)) * 0.85, 1e-4)
        self.doppler_r_mu = max(float(np.median(dr)), float(np.percentile(dr, 95)) * 0.85, 1e-4)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Applies soft channel centering while preserving Doppler/phase polarity."""
        arr = np.asarray(x, dtype=np.float32)
        if self.channel_mean is None or self.channel_std is None:
            return arr
        out = arr.copy()
        # Shift & gently equalize Doppler + FMCW mag channels (0..2); leave phase cos/sin intact
        shift = self.channel_mean[:, :3]
        out[:, :3] = (arr[:, :3] - self.blend * shift * 0.5)
        return out


class AdaBNAdapter:
    """Stage 1b: Adapts BatchNorm running stats on unlabeled target-room tensors (zero backprop)."""

    def __init__(self, momentum: float = 0.5) -> None:
        self.momentum = float(max(0.05, min(1.0, momentum)))

    def adapt(self, model: PingNet, target_unlabeled: torch.Tensor) -> PingNet:
        adapted = copy.deepcopy(model).eval()
        bn_layers: list[nn.Module] = []
        for m in adapted.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.train()
                m.momentum = self.momentum
                bn_layers.append(m)
        if not bn_layers or target_unlabeled.shape[0] < 2:
            return adapted.eval()
        with torch.no_grad():
            _ = adapted(target_unlabeled)
        return adapted.eval()


class TentAdapter:
    """Stage 1c: Test-time entropy minimization on BN affine params + FiLM room layer."""

    def __init__(self, steps: int = 3, lr: float = 5e-3) -> None:
        self.steps = steps
        self.lr = lr

    def adapt(self, model: PingNet, target_unlabeled: torch.Tensor) -> PingNet:
        adapted = copy.deepcopy(model).eval()
        params: list[torch.nn.Parameter] = []
        for m in adapted.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.train()
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    params.append(m.bias)
            else:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(False)
        for p in adapted.film.parameters():
            p.requires_grad_(True)
            params.append(p)

        if not params or target_unlabeled.shape[0] < 2:
            return adapted.eval()

        opt = torch.optim.Adam(params, lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad(set_to_none=True)
            logits, _, _ = adapted(target_unlabeled)
            probs = torch.softmax(logits, dim=1)
            log_probs = torch.log_softmax(logits, dim=1)
            entropy = -(probs * log_probs).sum(dim=1).mean()
            # Gentle anchor so FiLM stays close to identity on small batches
            reg = 0.05 * ((adapted.film.gamma - 1.0) ** 2).mean() + 0.05 * (adapted.film.beta ** 2).mean()
            loss = entropy + reg
            loss.backward()
            opt.step()

        return adapted.eval()


class PrototypeHeadAdapter:
    """Stage 2: Fast (< 100 ms CPU) cosine-prototype + L2 Ridge/linear head adaptation."""

    def __init__(
        self,
        num_classes: int = len(PING_GESTURES),
        ridge_alpha: float = 1.5,
        proto_scale: float = 8.0,
        base_weight: float = 0.40,
        proto_weight: float = 0.35,
        ridge_weight: float = 0.25,
    ) -> None:
        self.num_classes = num_classes
        self.ridge_alpha = ridge_alpha
        self.proto_scale = proto_scale
        self.base_weight = base_weight
        self.proto_weight = proto_weight
        self.ridge_weight = ridge_weight

        self.prototypes: np.ndarray | None = None  # (C, D)
        self.class_present: np.ndarray | None = None  # (C,) bool
        self.ridge: RidgeClassifier | None = None
        self.ridge_classes: np.ndarray | None = None

    @staticmethod
    def _l2_norm(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8
        return x / norms

    def fit(self, support_embeddings: np.ndarray, support_labels: np.ndarray) -> PrototypeHeadAdapter:
        emb = self._l2_norm(np.asarray(support_embeddings, dtype=np.float32))
        y = np.asarray(support_labels, dtype=np.int64)
        dim = emb.shape[1]

        protos = np.zeros((self.num_classes, dim), dtype=np.float32)
        present = np.zeros(self.num_classes, dtype=bool)
        for c in range(self.num_classes):
            mask = y == c
            if np.any(mask):
                protos[c] = emb[mask].mean(axis=0)
                present[c] = True
        if np.any(present):
            protos[present] = self._l2_norm(protos[present])

        self.prototypes = protos
        self.class_present = present

        unique_cls = np.unique(y)
        if unique_cls.size >= 2:
            clf = RidgeClassifier(alpha=self.ridge_alpha)
            clf.fit(emb, y)
            self.ridge = clf
            self.ridge_classes = unique_cls
        else:
            self.ridge = None
            self.ridge_classes = None
        return self

    def predict_logits(self, query_embeddings: np.ndarray, base_logits: np.ndarray | None = None) -> np.ndarray:
        emb = self._l2_norm(np.asarray(query_embeddings, dtype=np.float32))
        n = emb.shape[0]
        if self.prototypes is None or self.class_present is None:
            if base_logits is None:
                return np.zeros((n, self.num_classes), dtype=np.float32)
            return np.asarray(base_logits, dtype=np.float32)

        # 1. Cosine prototype logits
        proto_logits = (emb @ self.prototypes.T) * self.proto_scale
        if not np.all(self.class_present):
            missing = ~self.class_present
            if base_logits is not None:
                proto_logits[:, missing] = base_logits[:, missing]

        # 2. L2-regularized Ridge decision scores
        ridge_logits = np.zeros((n, self.num_classes), dtype=np.float32)
        if self.ridge is not None and self.ridge_classes is not None:
            raw_dec = self.ridge.decision_function(emb)
            if raw_dec.ndim == 1:
                c0, c1 = int(self.ridge_classes[0]), int(self.ridge_classes[1])
                ridge_logits[:, c0] = -raw_dec * 2.5
                ridge_logits[:, c1] = raw_dec * 2.5
            else:
                for col, cls_idx in enumerate(self.ridge_classes):
                    ridge_logits[:, int(cls_idx)] = raw_dec[:, col] * 2.5

        if base_logits is None:
            return (0.60 * proto_logits + 0.40 * ridge_logits).astype(np.float32)

        return (
            self.base_weight * np.asarray(base_logits, dtype=np.float32)
            + self.proto_weight * proto_logits
            + self.ridge_weight * ridge_logits
        ).astype(np.float32)


class TemperatureScaler:
    """Post-hoc scalar temperature calibration minimizing NLL on validation logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(max(0.1, min(10.0, temperature)))

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> TemperatureScaler:
        z = torch.from_numpy(np.asarray(logits, dtype=np.float32))
        y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        log_t = nn.Parameter(torch.zeros(1))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(log_t).clamp(0.1, 10.0)
            loss = F.cross_entropy(z / t, y)
            loss.backward()
            return loss

        opt.step(_closure)
        self.temperature = float(torch.exp(log_t).clamp(0.1, 10.0).item())
        return self

    def apply(self, logits: np.ndarray) -> np.ndarray:
        return (np.asarray(logits, dtype=np.float32) / self.temperature).astype(np.float32)

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = self.apply(logits)
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / np.maximum(exps.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


@dataclass(slots=True)
class AdaptationBundle:
    prototypes: np.ndarray
    class_names: list[str]
    temperature: float
    channel_mean: np.ndarray
    channel_std: np.ndarray
    ridge_coef: np.ndarray | None = None
    ridge_intercept: np.ndarray | None = None


def save_adaptation_bundle(
    out_path: str | Path,
    prototypes: np.ndarray,
    temperature: float = 1.0,
    channel_mean: np.ndarray | None = None,
    channel_std: np.ndarray | None = None,
    ridge_coef: np.ndarray | None = None,
    ridge_intercept: np.ndarray | None = None,
) -> Path:
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    c_mean = np.zeros((1, 5, 1, 1), dtype=np.float32) if channel_mean is None else np.asarray(channel_mean, dtype=np.float32)
    c_std = np.ones((1, 5, 1, 1), dtype=np.float32) if channel_std is None else np.asarray(channel_std, dtype=np.float32)
    payload: dict[str, np.ndarray] = {
        "prototypes": np.asarray(prototypes, dtype=np.float32),
        "class_names": np.asarray(PING_GESTURES),
        "temperature": np.asarray([float(temperature)], dtype=np.float32),
        "channel_mean": c_mean,
        "channel_std": c_std,
    }
    if ridge_coef is not None and ridge_intercept is not None:
        payload["ridge_coef"] = np.asarray(ridge_coef, dtype=np.float32)
        payload["ridge_intercept"] = np.asarray(ridge_intercept, dtype=np.float32)
    np.savez_compressed(dst, **payload)
    return dst


def load_adaptation_bundle(path: str | Path) -> AdaptationBundle:
    data = np.load(Path(path), allow_pickle=False)
    ridge_coef = data["ridge_coef"] if "ridge_coef" in data.files else None
    ridge_intercept = data["ridge_intercept"] if "ridge_intercept" in data.files else None
    return AdaptationBundle(
        prototypes=data["prototypes"],
        class_names=[str(s) for s in data["class_names"].tolist()],
        temperature=float(data["temperature"][0]),
        channel_mean=data["channel_mean"],
        channel_std=data["channel_std"],
        ridge_coef=ridge_coef,
        ridge_intercept=ridge_intercept,
    )
