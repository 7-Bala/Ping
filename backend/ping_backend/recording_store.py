"""Shared disk format for the Mac recorder and Studio."""
import csv
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ENGINE_VERSION = "phase6_100hz"

MANIFEST_FIELDS: tuple[str, ...] = (
    "path",
    "label",
    "sublabel",
    "room",
    "user",
    "active_environment",
    "ambient_noise_db",
    "hand_cm",
    "rep",
    "left_snr_db",
    "right_snr_db",
    "engine_version",
    "vision_verified",
    "vision_score",
    "env_tier",
    "disturbance_auto",
    "source",
    "predicted_before",
    "was_correct",
)


@contextmanager
def recording_lock(root: Path):
    # Lock a stable inode, since replacing the CSV changes its inode.
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".recording.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_text(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, newline="", encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_quarantine(path: Path) -> set[str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    # Legacy exports used a bare list. Never silently admit excluded data.
    items = raw.get("clipIds") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError(f"Invalid quarantine list in {path}")
    return {x.strip() for x in items}


def write_manifest(path: Path, rows: list[dict]):
    # Preserve extension columns when migrating older recorder formats.
    fields = dict.fromkeys(MANIFEST_FIELDS)
    for row in rows:
        if None in row:
            raise ValueError("Manifest row has more values than column names")
        fields.update(dict.fromkeys(row))
    with atomic_text(path) as out:
        writer = csv.DictWriter(out, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def append_locked(path: Path, row: dict):
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as src:
            rows = list(csv.DictReader(src, strict=True))
    for old in rows:
        if not old.get("env_tier"):
            tier = (old.get("active_environment") or "").strip().lower()
            old["env_tier"] = tier if tier in ("quiet", "balanced", "loud") else "balanced"
        old["disturbance_auto"] = old.get("disturbance_auto") or "0"
        old["source"] = old.get("source") or "studio"
    write_manifest(path, [*rows, row])


def recover_locked(root: Path):
    """Finish an interrupted save under recording_lock without guessing any labels."""
    journal = root / ".pending-save.json"
    if not journal.exists():
        return
    row = json.loads(journal.read_text())
    clip = root / row["path"]
    manifest = root / "manifest.csv"
    if clip.is_file():
        indexed = False
        if manifest.exists():
            with manifest.open(newline="", encoding="utf-8") as src:
                indexed = any(r["path"] == row["path"] for r in csv.DictReader(src, strict=True))
        if not indexed:
            append_locked(manifest, row)
    journal.unlink()


def save_locked(root: Path, arrays: dict, row: dict):
    """Journal metadata before publishing the complete NPZ, then index it."""
    import numpy as np
    recover_locked(root)
    clip = root / row["path"]
    if clip.exists():
        raise FileExistsError(clip)
    journal = root / ".pending-save.json"
    with atomic_text(journal) as out:
        json.dump(row, out, default=lambda value: value.item())
    with NamedTemporaryFile(dir=clip.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            np.savez_compressed(out, **arrays)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(clip)
        finally:
            tmp.unlink(missing_ok=True)
    append_locked(root / "manifest.csv", row)
    journal.unlink()
