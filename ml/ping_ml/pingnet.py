"""Compact PreGesNet-inspired stereo CW-Doppler + FMCW PingNet (< 150K params) & ONNX exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FREQ_BINS, NUM_CHANNELS, WINDOW_FRAMES
from . import PING_GESTURES


class SEBlock2D(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1).unsqueeze(-1)
        return x * s


class DepthwiseSeparable2D(nn.Module):
    """Depthwise-separable 2D conv block with BatchNorm, SiLU, and SE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int] = (1, 1),
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock2D(out_ch) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn1(self.dw(x)))
        x = F.silu(self.bn2(self.pw(x)))
        return self.se(x)


class DopplerEncoder(nn.Module):
    """Shared 2D DS-CNN + SE encoder for L/R CW Doppler (also ISAC-Gesture pretrainable)."""

    def __init__(self, out_dim: int = 48) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.b1 = DepthwiseSeparable2D(16, 32, stride=(1, 2))
        self.b2 = DepthwiseSeparable2D(32, out_dim, stride=(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, 1, T, F) -> Output: (B, out_dim, T)
        h = self.b2(self.b1(self.stem(x)))
        return h.mean(dim=3)


class FMCWEncoder(nn.Module):
    """Lightweight 2D DS-CNN encoder for FMCW `(mag, cos_dphi, sin_dphi)` channels."""

    def __init__(self, in_ch: int = 3, out_dim: int = 48) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.b1 = DepthwiseSeparable2D(16, 32, stride=(1, 2))
        self.b2 = DepthwiseSeparable2D(32, out_dim, stride=(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b2(self.b1(self.stem(x)))
        return h.mean(dim=3)


class FiLMRoomLayer(nn.Module):
    """Room-conditioning affine modulation adapted during Option B Stage 1c (Tent/FiLM)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma + self.beta


class DilatedTCNBlock(nn.Module):
    """Residual dilated 1D depthwise-separable TCN block."""

    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.12) -> None:
        super().__init__()
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.dw(x)))
        h = self.drop(self.bn2(self.pw(h)))
        return F.silu(x + h)


class MultiScaleConv1DBlock(nn.Module):
    """Parallel multi-scale depthwise-separable Conv1D (`k=3, 7, 15`) residual block."""

    def __init__(self, channels: int, dropout: float = 0.14) -> None:
        super().__init__()
        self.b3 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.b7 = nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        self.b15 = nn.Conv1d(channels, channels, kernel_size=15, padding=7, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = (self.b3(x) + self.b7(x) + self.b15(x)) / 3.0
        h = F.silu(self.bn1(ms))
        h = self.drop(self.bn2(self.pw(h)))
        return F.silu(x + h)


def supervised_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Asymmetric SupCon loss pairing clean/base views `z1` with clutter/shift-jittered `z2`."""
    bsz = z1.shape[0]
    if bsz < 2:
        return z1.sum() * 0.0
    feats = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)  # (2B, D)
    lbls = torch.cat([labels, labels], dim=0)
    sim = torch.matmul(feats, feats.T) / max(0.02, float(temperature))
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(2 * bsz, dtype=torch.bool, device=feats.device)
    pos_mask = (lbls.unsqueeze(0) == lbls.unsqueeze(1)) & (~eye)
    exp_sim = torch.exp(sim) * (~eye).float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    pos_count = pos_mask.float().sum(dim=1)
    valid = pos_count > 0
    if not torch.any(valid):
        return z1.sum() * 0.0
    loss_per = -(log_prob * pos_mask.float()).sum(dim=1) / torch.clamp(pos_count, min=1.0)
    return loss_per[valid].mean()


class PingNet(nn.Module):
    """Phase 10 Multi-Scale Dual-Branch Stereo CW-Doppler + FMCW PingNet.

    Forward input: `(B, 5, 40, 32)` float32 tensor.
    Outputs tuple `(logits, embedding, depth_cm)`:
      - `logits`: `(B, 8)` unnormalized gesture logits
      - `embedding`: `(B, 128)` L2-normalized embedding for cosine prototype adaptation
      - `depth_cm`: `(B,)` auxiliary continuous hand depth prediction in `[10, 90]` cm
    Training-only heads (`kinematics_head` & `proj_head` for SupCon) are omitted on ONNX export.
    """

    def __init__(
        self,
        num_classes: int = len(PING_GESTURES),
        doppler_dim: int = 48,
        fmcw_dim: int = 48,
        embed_dim: int = 128,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self.doppler_encoder = DopplerEncoder(out_dim=doppler_dim)
        self.fmcw_encoder = FMCWEncoder(in_ch=3, out_dim=fmcw_dim)

        fused_dim = doppler_dim * 2 + fmcw_dim  # L + R + FMCW = 144
        self.fuse_proj = nn.Sequential(
            nn.Conv1d(fused_dim, 96, kernel_size=1, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
        )
        self.film = FiLMRoomLayer(96)
        self.tcn1 = MultiScaleConv1DBlock(96, dropout=dropout)
        self.tcn2 = DilatedTCNBlock(96, dilation=2, dropout=dropout)

        # Dual-scale temporal pooling: attention-weighted global + core-window max/avg
        self.attn = nn.Sequential(
            nn.Linear(96, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(96 * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.cls_head = nn.Linear(embed_dim, num_classes)
        self.depth_head = nn.Linear(embed_dim, 1)
        # Training-only auxiliary heads (omitted in ONNX export)
        self.kinematics_head = nn.Sequential(
            nn.Conv1d(96, 32, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(32, 4, kernel_size=1),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )

    def _encode_temporal(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dop_l = self.doppler_encoder(x[:, 0:1])
        dop_r = self.doppler_encoder(x[:, 1:2])
        fmcw = self.fmcw_encoder(x[:, 2:5])
        fused = torch.cat([dop_l, dop_r, fmcw], dim=1)
        h = self.film(self.fuse_proj(fused))
        h = self.tcn2(self.tcn1(h))  # (B, 96, T)
        ht = h.transpose(1, 2)  # (B, T, 96)
        w = torch.softmax(self.attn(ht), dim=1)  # (B, T, 1)
        global_pool = (ht * w).sum(dim=1)  # (B, 96)
        t_len = h.shape[2]
        c0 = max(0, t_len // 2 - 6)
        c1 = min(t_len, t_len // 2 + 6)
        core_pool = h[:, :, c0:c1].mean(dim=2) if c1 > c0 else global_pool
        pooled = torch.cat([global_pool, core_pool], dim=1)  # (B, 192)
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=1)
        return emb, h

    def forward_with_aux(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb, h = self._encode_temporal(x)
        logits = self.cls_head(emb)
        depth_cm = 10.0 + 80.0 * torch.sigmoid(self.depth_head(emb).squeeze(-1))
        pred_kin = self.kinematics_head(h).transpose(1, 2)
        proj_z = F.normalize(self.proj_head(emb), p=2, dim=1)
        return logits, emb, depth_cm, pred_kin, proj_z

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        emb, _ = self._encode_temporal(x)
        return emb

    def forward_with_kinematics(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb, h = self._encode_temporal(x)
        logits = self.cls_head(emb)
        depth_cm = 10.0 + 80.0 * torch.sigmoid(self.depth_head(emb).squeeze(-1))
        pred_kin = self.kinematics_head(h).transpose(1, 2)  # (B, T, 4)
        return logits, emb, depth_cm, pred_kin

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode_features(x)
        logits = self.cls_head(emb)
        # Bound depth prediction cleanly to [10, 90] cm
        depth_cm = 10.0 + 80.0 * torch.sigmoid(self.depth_head(emb).squeeze(-1))
        return logits, emb, depth_cm

    def load_pretrained_doppler_encoder(self, checkpoint_path: str | Path) -> list[str]:
        """Loads pretrained `DopplerEncoder` weights (e.g., from `ISAC-Gesture` pretraining)."""
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        cleaned = {
            (k.replace("doppler_encoder.", "") if k.startswith("doppler_encoder.") else k): v
            for k, v in state.items()
        }
        missing, unexpected = self.doppler_encoder.load_state_dict(cleaned, strict=False)
        if missing:
            raise RuntimeError(f"Missing keys loading DopplerEncoder checkpoint: {missing}")
        return list(unexpected)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class PingNetEnsemble(nn.Module):
    """Classification-only fused wrapper averaging K PingNet seeds inside a single ONNX graph."""

    def __init__(self, models: list[PingNet]) -> None:
        super().__init__()
        if not models:
            raise ValueError("PingNetEnsemble requires at least one model")
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_acc = 0.0
        emb_acc = 0.0
        depth_acc = 0.0
        for m in self.models:
            lo, em, dp = m(x)
            logits_acc = logits_acc + lo
            emb_acc = emb_acc + em
            depth_acc = depth_acc + dp
        inv = 1.0 / float(len(self.models))
        logits = logits_acc * inv  # type: ignore[operator]
        emb = F.normalize(emb_acc * inv, p=2, dim=1)  # type: ignore[operator]
        depth_cm = depth_acc * inv  # type: ignore[operator]
        return logits, emb, depth_cm


def export_ensemble_onnx(
    models: list[PingNet],
    out_path: str | Path,
    sample_shape: tuple[int, int, int, int] = (1, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS),
    verify_parity: bool = True,
    atol: float = 1e-4,
) -> float:
    """Exports a K-seed classification-only PingNet ensemble to a single ONNX graph."""
    wrapper = PingNetEnsemble([m.eval().cpu() for m in models]).eval()
    return export_onnx(wrapper, out_path, sample_shape=sample_shape, verify_parity=verify_parity, atol=atol)  # type: ignore[arg-type]


def export_onnx(
    model: nn.Module,
    out_path: str | Path,
    sample_shape: tuple[int, int, int, int] = (1, NUM_CHANNELS, WINDOW_FRAMES, FREQ_BINS),
    verify_parity: bool = True,
    atol: float = 1e-4,
) -> float:
    """Exports `PingNet` to ONNX (opset 17+) and verifies numerical parity vs ONNX Runtime.

    Returns `max_abs_diff` across `(logits, embedding, depth_cm)`.
    """
    import onnxruntime as ort

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model_cpu = model.eval().cpu()
    dummy = torch.randn(*sample_shape, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(dst),
        input_names=["sonar_tensor"],
        output_names=["logits", "embedding", "depth_cm"],
        dynamic_axes={
            "sonar_tensor": {0: "batch"},
            "logits": {0: "batch"},
            "embedding": {0: "batch"},
            "depth_cm": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    max_diff = 0.0
    if verify_parity:
        with torch.no_grad():
            pt_out = [t.numpy() for t in model_cpu(dummy)]
        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        # Test parity with both batch=1 and batch=4 inputs
        for b in (1, 4):
            inp = np.random.default_rng(7 + b).normal(0.0, 0.5, size=(b, *sample_shape[1:])).astype(np.float32)
            with torch.no_grad():
                pt_b = [t.numpy() for t in model_cpu(torch.from_numpy(inp))]
            ort_b = sess.run(None, {"sonar_tensor": inp})
            for pa, oa in zip(pt_b, ort_b):
                diff = float(np.max(np.abs(pa - np.asarray(oa))))
                max_diff = max(max_diff, diff)
        if max_diff >= atol:
            raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_diff:.6f} >= {atol}")

    if was_training:
        model.train()
    return max_diff


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_isac_pretrain_model(num_classes: int = 8, doppler_dim: int = 48) -> nn.Module:
    """Wrapper pairing `DopplerEncoder` with a throwaway linear classifier for ISAC-Gesture pretraining."""

    class _PretrainWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.doppler_encoder = DopplerEncoder(out_dim=doppler_dim)
            self.head = nn.Linear(doppler_dim, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.doppler_encoder(x)  # (B, D, T)
            return self.head(h.mean(dim=2))

    return _PretrainWrapper()


def load_pretrained_for_export(checkpoint_path: str | Path, device: str = "cpu") -> PingNet:
    model = PingNet().to(device)
    ckpt: dict[str, Any] = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.eval()
    return model
