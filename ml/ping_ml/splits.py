"""Leakage-free Within-Room, LOUO, and LORO splitters with runtime overlap assertions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class FoldSplit:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    support_idx: np.ndarray  # disjoint Stage-2 few-shot room adaptation set (empty for raw/within)
    test_idx: np.ndarray


def assert_disjoint_split(manifest: pd.DataFrame, split: FoldSplit) -> None:
    """Raises AssertionError if ANY clip path leaks across train/val/support/test."""
    sets = {
        "train": set(manifest.iloc[split.train_idx]["path"].astype(str)),
        "val": set(manifest.iloc[split.val_idx]["path"].astype(str)),
        "support": set(manifest.iloc[split.support_idx]["path"].astype(str)),
        "test": set(manifest.iloc[split.test_idx]["path"].astype(str)),
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            assert not overlap, (
                f"Data leakage detected in fold '{split.name}' between {names[i]} and {names[j]}: "
                f"{sorted(overlap)[:5]}"
            )


def _stratified_split(
    indices: np.ndarray,
    labels: np.ndarray,
    val_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    train_parts: list[int] = []
    val_parts: list[int] = []
    for cls in np.unique(labels[indices]):
        cls_idx = indices[labels[indices] == cls].copy()
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(cls_idx.size * val_frac))) if cls_idx.size >= 4 else (1 if cls_idx.size >= 2 else 0)
        val_parts.extend(cls_idx[:n_val].tolist())
        train_parts.extend(cls_idx[n_val:].tolist())
    return np.asarray(sorted(train_parts), dtype=np.int64), np.asarray(sorted(val_parts), dtype=np.int64)


def stratified_kfold_splits(
    manifest: pd.DataFrame,
    n_splits: int = 5,
    val_frac: float = 0.16,
    seed: int = 42,
    stratify_col: str | None = None,
) -> list[FoldSplit]:
    """Leakage-free stratified K-fold CV splits (handles 1-room / 1-user real datasets cleanly)."""
    rng = np.random.default_rng(seed)
    col = stratify_col if (stratify_col and stratify_col in manifest.columns) else "label"
    strata = manifest[col].astype(str).to_numpy()
    # Fall back to label if any stratum is too small for n_splits
    _, counts = np.unique(strata, return_counts=True)
    if counts.size == 0 or int(np.min(counts)) < 2:
        strata = manifest["label"].astype(str).to_numpy()
    k = max(2, min(int(n_splits), int(np.min(np.unique(strata, return_counts=True)[1]))))

    fold_buckets: list[list[int]] = [[] for _ in range(k)]
    for cls in sorted(np.unique(strata).tolist()):
        cls_idx = np.where(strata == cls)[0].astype(np.int64)
        rng.shuffle(cls_idx)
        for pos, idx in enumerate(cls_idx.tolist()):
            fold_buckets[pos % k].append(idx)

    all_idx = np.arange(len(manifest), dtype=np.int64)
    folds: list[FoldSplit] = []
    for fi in range(k):
        test_idx = np.asarray(sorted(fold_buckets[fi]), dtype=np.int64)
        pool_mask = np.ones(len(manifest), dtype=bool)
        pool_mask[test_idx] = False
        pool_idx = all_idx[pool_mask]
        train_idx, val_idx = _stratified_split(pool_idx, strata, val_frac, rng)
        split = FoldSplit(
            name=f"cv_fold_{fi + 1}",
            train_idx=train_idx,
            val_idx=val_idx,
            support_idx=np.empty(0, dtype=np.int64),
            test_idx=test_idx,
        )
        assert_disjoint_split(manifest, split)
        folds.append(split)
    return folds


def within_room_split(
    manifest: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    seed: int = 42,
) -> FoldSplit:
    """Stratified train/val/test across all rooms and users (zero clip overlap)."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(manifest), dtype=np.int64)
    col = "sublabel" if "sublabel" in manifest.columns else "label"
    labels = manifest[col].astype(str).to_numpy()

    train_val, test_idx = _stratified_split(all_idx, labels, test_frac, rng)
    rel_val = val_frac / max(0.05, 1.0 - test_frac)
    train_idx, val_idx = _stratified_split(train_val, labels, rel_val, rng)
    split = FoldSplit(
        name="within_room",
        train_idx=train_idx,
        val_idx=val_idx,
        support_idx=np.empty(0, dtype=np.int64),
        test_idx=test_idx,
    )
    assert_disjoint_split(manifest, split)
    return split


def louo_splits(
    manifest: pd.DataFrame,
    val_frac: float = 0.15,
    seed: int = 42,
) -> list[FoldSplit]:
    """Leave-One-User-Out cross-validation splits (returns [] when < 2 users exist)."""
    rng = np.random.default_rng(seed)
    users = sorted(manifest["user"].astype(str).unique().tolist())
    if len(users) < 2:
        return []
    labels = manifest["label"].astype(str).to_numpy()
    folds: list[FoldSplit] = []

    for u in users:
        test_mask = (manifest["user"].astype(str) == u).to_numpy()
        test_idx = np.where(test_mask)[0].astype(np.int64)
        pool_idx = np.where(~test_mask)[0].astype(np.int64)
        train_idx, val_idx = _stratified_split(pool_idx, labels, val_frac, rng)
        split = FoldSplit(
            name=f"louo_{u}",
            train_idx=train_idx,
            val_idx=val_idx,
            support_idx=np.empty(0, dtype=np.int64),
            test_idx=test_idx,
        )
        assert_disjoint_split(manifest, split)
        folds.append(split)
    return folds


def loro_splits(
    manifest: pd.DataFrame,
    support_shots_per_class: int = 2,
    val_frac: float = 0.15,
    seed: int = 42,
) -> list[FoldSplit]:
    """Leave-One-Room-Out splits with a STRICTLY DISJOINT few-shot Stage-2 support set (returns [] if < 2 rooms)."""
    rng = np.random.default_rng(seed)
    rooms = sorted(manifest["room"].astype(str).unique().tolist())
    if len(rooms) < 2:
        return []
    labels = manifest["label"].astype(str).to_numpy()
    folds: list[FoldSplit] = []

    for room in rooms:
        room_mask = (manifest["room"].astype(str) == room).to_numpy()
        room_idx = np.where(room_mask)[0].astype(np.int64)
        pool_idx = np.where(~room_mask)[0].astype(np.int64)

        support_parts: list[int] = []
        test_parts: list[int] = []
        for cls in sorted(np.unique(labels[room_idx]).tolist()):
            cls_idx = room_idx[labels[room_idx] == cls].copy()
            rng.shuffle(cls_idx)
            k = min(support_shots_per_class, max(0, cls_idx.size - 1))
            support_parts.extend(cls_idx[:k].tolist())
            test_parts.extend(cls_idx[k:].tolist())

        train_idx, val_idx = _stratified_split(pool_idx, labels, val_frac, rng)
        split = FoldSplit(
            name=f"loro_{room}",
            train_idx=train_idx,
            val_idx=val_idx,
            support_idx=np.asarray(sorted(support_parts), dtype=np.int64),
            test_idx=np.asarray(sorted(test_parts), dtype=np.int64),
        )
        assert_disjoint_split(manifest, split)
        folds.append(split)
    return folds
