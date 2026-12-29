"""Offline-safe public dataset loaders: ISAC-Gesture, DEMAND 48 kHz, and Zenodo Occupancy."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .features import FREQ_BINS, WINDOW_FRAMES


def load_doppler_png(path_or_image: str | Path | Image.Image, target_t: int = WINDOW_FRAMES, target_f: int = FREQ_BINS) -> np.ndarray:
    """Loads an ISAC-Gesture Doppler spectrogram PNG into `(1, T, F)` float32 tensor."""
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(Path(path_or_image))
    gray = img.convert("L").resize((target_f, target_t), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    # Log-range scale matching Ping's Doppler channel envelope
    return (arr * 4.0)[None, :, :]


class ISACGestureDataset(Dataset[tuple[np.ndarray, int]]):
    """Loader for `ISAC-GROUP/ISAC-Gesture` spectrogram PNGs (local folder or HF streaming subset)."""

    def __init__(self, samples: list[tuple[np.ndarray, int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        return self.samples[idx]

    @classmethod
    def from_local_dir(
        cls,
        root_dir: str | Path,
        target_t: int = WINDOW_FRAMES,
        target_f: int = FREQ_BINS,
        max_per_class: int | None = None,
    ) -> ISACGestureDataset:
        root = Path(root_dir)
        samples: list[tuple[np.ndarray, int]] = []
        class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        for label_idx, cdir in enumerate(class_dirs):
            files = sorted(list(cdir.glob("*.png")) + list(cdir.glob("*.jpg")))
            if max_per_class is not None:
                files = files[:max_per_class]
            for fp in files:
                samples.append((load_doppler_png(fp, target_t, target_f), label_idx))
        return cls(samples)

    @classmethod
    def from_github(
        cls,
        repo_url: str = "https://github.com/ISAC-GROUP/ISAC-Gesture.git",
        dest_dir: str | Path = "/tmp/ISAC-Gesture",
        max_per_class: int | None = 120,
        target_t: int = WINDOW_FRAMES,
        target_f: int = FREQ_BINS,
    ) -> tuple[ISACGestureDataset, int]:
        """Shallow-clones `ISAC-GROUP/ISAC-Gesture` from GitHub and loads spectrogram images."""
        import subprocess

        dest = Path(dest_dir)
        if not dest.is_dir():
            subprocess.check_call(["git", "clone", "--depth", "1", repo_url, str(dest)])

        # Walk folders containing spectrogram PNG/JPG files and infer class from parent directory
        img_files = sorted(list(dest.rglob("*.png")) + list(dest.rglob("*.jpg")))
        class_buckets: dict[str, list[Path]] = {}
        for fp in img_files:
            cls_name = fp.parent.name
            if cls_name.startswith("."):
                continue
            bucket = class_buckets.setdefault(cls_name, [])
            if max_per_class is None or len(bucket) < max_per_class:
                bucket.append(fp)

        samples: list[tuple[np.ndarray, int]] = []
        for label_idx, cls_name in enumerate(sorted(class_buckets)):
            for fp in class_buckets[cls_name]:
                try:
                    samples.append((load_doppler_png(fp, target_t, target_f), label_idx))
                except Exception:
                    continue
        return cls(samples), max(1, len(class_buckets))


class DemandNoisePool:
    """Streams or reads native 48 kHz real room noise segments from `philgzl/demand`."""

    def __init__(self, segments: list[np.ndarray], sample_rate: int = 48_000) -> None:
        self.segments = [np.asarray(s, dtype=np.float32).reshape(-1) for s in segments if len(s) > 0]
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.segments)

    def sample(self, length: int, rng: np.random.Generator) -> np.ndarray:
        if not self.segments:
            return np.zeros(length, dtype=np.float32)
        seg = self.segments[int(rng.integers(0, len(self.segments)))]
        if seg.size < length:
            seg = np.tile(seg, int(np.ceil(length / seg.size)))
        start = int(rng.integers(0, max(1, seg.size - length)))
        return seg[start : start + length].astype(np.float32, copy=True)

    @classmethod
    def from_huggingface(
        cls,
        repo_id: str = "philgzl/demand",
        split: str = "48k",
        max_segments: int = 24,
        max_sec_per_segment: float = 10.0,
    ) -> DemandNoisePool:
        from datasets import load_dataset

        ds = load_dataset(repo_id, split=split, streaming=True)
        segments: list[np.ndarray] = []
        max_len = int(round(48_000 * max_sec_per_segment))
        for row in ds:
            audio = row.get("audio")
            if isinstance(audio, dict) and "array" in audio:
                arr = np.asarray(audio["array"], dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
                if arr.size >= 4800:
                    segments.append(arr[:max_len])
            if len(segments) >= max_segments:
                break
        return cls(segments, sample_rate=48_000)


class ZenodoOccupancyBenchmark:
    """Reference loader metadata for Zenodo acoustic occupancy benchmark (`10.5281/zenodo.18096214`)."""

    DOI = "10.5281/zenodo.18096214"
    URL = "https://zenodo.org/records/18096214"

    @classmethod
    def iter_local_wavs(cls, root_dir: str | Path) -> Iterator[tuple[Path, str]]:
        root = Path(root_dir)
        if not root.is_dir():
            return
        for fp in sorted(root.rglob("*.wav")):
            yield fp, fp.parent.name
