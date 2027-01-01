"""Studio deployments. The original ML directory is the fallback version."""

import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4

from .recording_store import atomic_text, recording_lock

FILES = ("pingnet.onnx", "prototypes.npz", "hybrid_bundle.npz")


class Retained(Exception):
    """Evaluation finished without deployment."""


def fingerprint(data):
    digest = hashlib.sha256()
    for path in sorted(
        [data / "manifest.csv", data / "quarantine.json", *data.rglob("*.npz")]
    ):
        if path.is_file():
            digest.update(str(path.relative_to(data)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write(path, value):
    with atomic_text(path) as out:
        json.dump(value, out, indent=2)


def state(root):
    path = root / "runs/registry.json"
    return json.loads(path.read_text()) if path.exists() else {"active": None}


def active(root):
    version = state(root)["active"]
    return root / "runs" / version if version else root


def stage(root, data, quick):
    run = root / "runs" / uuid4().hex
    (run / "artifacts").mkdir(parents=True)
    (run / "reports").mkdir()
    write(run / "input.json", {"dataset": fingerprint(data), "quick": quick})
    if quick:
        base = active(root)
        cache = Path("artifacts/.feature_cache/neural_cv.npz")
        if (base / cache).exists():
            (run / cache).parent.mkdir()
            shutil.copy2(base / cache, run / cache)
        for name in FILES:
            shutil.copy2(base / "artifacts" / name, run / "artifacts" / name)
    return run


def scores(run):
    return json.loads((run / "reports/ablation_results.json").read_text())


def split_id(run):
    # The trainer records ordered paths, labels, clip mtimes and fold membership.
    import numpy as np

    cache = run / "artifacts/.feature_cache/neural_cv.npz"
    if not cache.is_file():
        return None
    with np.load(cache, allow_pickle=False) as data:
        return hashlib.sha256(data["signature"].item().encode()).hexdigest()


def gates(old, new):
    raw, gated = new["results"][-2:]
    prior_raw, prior = old["results"][-2:]
    return {
        "deep training": new["deep_optimized"] is True and new["n_seeds"] >= 3,
        "coverage": new["dataset_clips"] >= old["dataset_clips"]
        and new["hard_negative_clips"] > 0,
        "raw F1": max(0.85, prior_raw["cv_macro_f1"]) <= raw["cv_macro_f1"] <= 1,
        "gated F1": prior["cv_macro_f1"] < gated["cv_macro_f1"] <= 1,
        "Idle": 0
        <= new["conformal_idle_fpr_pct"]
        <= min(4, old["conformal_idle_fpr_pct"]),
        "hard negatives": new["conformal_hn_fpr_pct"] == 0,
        "latency": 0 < new["hybrid_p95_ms"] < 4,
        "export": 0 <= new["onnx_max_abs_diff"] < 0.001,
    }


def promote(root, run, data, reload):
    with recording_lock(root / "runs"), recording_lock(data):
        info = json.loads((run / "input.json").read_text())
        if info["quick"]:
            write(run / "decision.json", {"promoted": False, "reason": "preview"})
            report = json.loads((run / "reports/studio_readiness.json").read_text())
            raise Retained(
                f"Preview F1 {report['overallMacroF1']:.1%}. Use Deep train to update."
            )
        base = active(root)
        results = scores(run)
        checks = gates(scores(base), results)
        signature = split_id(run)
        checks["matched folds"] = bool(signature and signature == split_id(base))
        checks["unchanged recordings"] = info["dataset"] == fingerprint(data)
        checks["artifacts"] = all((run / "artifacts" / f).stat().st_size for f in FILES)
        report = json.loads((run / "reports/studio_readiness.json").read_text())
        checks["readiness"] = (
            report["deepOptimized"] is True
            and report["clipCount"] == results["dataset_clips"]
            and abs(report["overallMacroF1"] - results["results"][-2]["cv_macro_f1"])
            <= 0.0002
        )
        decision = {"checks": checks, "promoted": False}
        write(run / "decision.json", decision)
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise Retained("Failed checks — " + ", ".join(failed))
        # Load and validate before publishing a single pointer for all three files.
        if reload is None or not reload(run, validate_only=True):
            raise ValueError("Model kept. Candidate could not load.")
        old = state(root)
        pointer = root / "runs/registry.json"
        write(pointer, {"active": run.name, "previous": old["active"]})
        try:
            if not reload():
                raise ValueError("Reload failed. Restored previous model.")
        except Exception:
            write(pointer, old)
            raise
        write(run / "decision.json", dict(decision, promoted=True))


def rollback(root):
    # Offline operation. Restart the backend to load the restored version.
    with recording_lock(root / "runs"):
        previous = state(root)["previous"]
        write(root / "runs/registry.json", {"active": previous})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", required=True, action="store_true")
    parser.parse_args()
    rollback(Path(__file__).resolve().parents[2] / "ml")
