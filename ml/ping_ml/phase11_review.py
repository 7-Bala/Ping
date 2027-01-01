"""Read-only recording review and matched gesture-subset benchmarks.

Run from the project root with PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.phase11_review
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from . import phase6_eval as m
from ping_backend.features import clip_acoustic_quality

NAMES = m.PING_GESTURES
CORE = ("push", "double_tap", "wave", "pull")
SETS = [CORE, CORE + ("swipe",), CORE + ("swipe", "hold"), NAMES[1:]]
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "recordings"
REPORT = ROOT / "reports"


def ids(names):
    return sorted(NAMES.index(g) for g in ("idle", *names))


def expand(scores, classes):
    # sklearn returns compact columns ordered by class ID. Pull and Double Tap
    # must keep their global indices even if intermediate classes are absent.
    out = np.full((len(scores), len(NAMES)), -100.0, dtype=np.float32)
    out[:, classes] = scores
    return out


def predict(features, y, hn, train, val, test, classes):
    trajectory, physics, rocket = features
    train = train[np.isin(y[train], classes)]
    val = val[np.isin(y[val], classes)]
    if not np.array_equal(np.unique(y[train]), classes):
        raise ValueError("Missing training class")
    if np.intersect1d(np.r_[train, val], test).size or np.intersect1d(train, val).size:
        raise ValueError("Overlapping partitions")
    idx = np.r_[val, test]
    ph = m._fit_physics_head(physics[train], y[train], c_val=0.45)
    ridge = m._fit_rocket_linear(rocket[train], y[train], alpha=300)
    gate = m._fit_active_gate(physics[train], y[train])
    bank = m.DTWTemplateBank(band=4, temperature=0.45).fit_medoids(
        trajectory[train], y[train]
    )
    a = expand(m._score_physics_head(physics[idx], *ph), classes)
    b = expand(m._score_rocket_linear(rocket[idx], *ridge), classes)
    c = expand(
        np.stack([bank.predict_logits(trajectory[i])[classes] for i in idx]), classes
    )
    active = m._score_active_gate_probs(physics[idx], *gate)
    logits = m._fuse_logprob_logits(a, b, c, a, a, (0, 0.22, 0.08, 0, 0.46))
    logits[:, ~np.isin(np.arange(len(NAMES)), classes)] = -1000
    n = len(val)
    scores, pred, _ = m._calibrate_fold(
        logits[:n], active[:n], y[val], hn[val], 0.06, logits[n:], active[n:]
    )
    return scores.argmax(1), pred


def metrics(y, raw, pred, classes, hn):
    core = np.isin(y, ids(CORE))
    known = np.isin(y, classes)

    def rate(mask, hits):
        return f"{int((mask & hits).sum())}/{int(mask.sum())}" if mask.any() else "—"

    def f1(mask, labels):
        return f"{100 * f1_score(y[mask], pred[mask], labels=labels, average='macro', zero_division=0):.1f}%"

    return [
        f1(known, classes),
        f1(core, ids(CORE)),
        rate(y == 0, pred != 0),
        rate(hn & (y == 0), pred != 0),
        rate(~known, pred != 0),
        rate(known & (y != 0), (raw != 0) & (pred == 0)),
        *(rate(y == NAMES.index(g), pred == y) for g in CORE),
    ]


def review(manifest, flags):
    lines = [
        "## Review queue",
        "",
        "Flagged errors are model disagreements, not confirmed bad labels. "
        "SNR is the lower channel in dB. Scale change is the recorded ending minus starting palm scale. "
        "Positive suggests Push and negative suggests Pull. Flat tail counts trailing frames with zero stored velocity.",
        "",
        "| Clip | Label → prediction | Source | SNR | Scale change | Flat tail | Checks |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    seen = {}
    for row in manifest.itertuples():
        with np.load(DATA / row.path, allow_pickle=False) as clip:
            digest = hashlib.sha256(
                clip["doppler_l"].tobytes() + clip["doppler_r"].tobytes()
            ).digest()
            if digest in seen:
                raise ValueError(f"Duplicate sonar windows: {row.path}, {seen[digest]}")
            seen[digest] = row.path
    by_path = pd.read_csv(DATA / "manifest.csv").set_index("path")
    for flag in flags:
        row = by_path.loc[flag["path"]]
        checks = []
        snr = min(row.left_snr_db, row.right_snr_db)
        if snr <= 0:
            checks.append("SNR unavailable or zero")
        elif snr < 38:
            checks.append("low SNR")
        if row.source == "directed_sonar_match":
            checks.append("sonar-triggered")
        path = DATA / flag["path"]
        dr, excess, peak = clip_acoustic_quality(path)
        if row.label not in ("idle", "hold") and dr < 0.8 and excess < 1.8 and peak < 3:
            checks.append("weak motion")
        scale = tail = "—"
        with np.load(path, allow_pickle=False) as clip:
            if clip.get("has_vision_kinematics", False):
                v = clip["vision_kinematics"]
                change = v[-1, 3] - v[0, 3]
                scale = f"{change:+.3f}"
                motion = np.flatnonzero(np.any(v[:, :3], axis=1))
                tail = len(v) - 1 - motion[-1] if len(motion) else len(v)
                if (row.label == "pull" and change > 0.055) or (
                    row.label == "push" and change < -0.055
                ):
                    checks.append("opposite scale direction")
        lines.append(
            f"| {flag['clipId']} | {row.label} → {flag['predLabel']} | {row.source} | {snr:.1f} | {scale} | {tail} | {', '.join(checks) or 'review'} |"
        )
    return lines


def main():
    report = json.loads((REPORT / "studio_readiness.json").read_text())
    lines = [
        "# Phase 11 development comparison",
        "",
        f"Flag source: {report['timestamp']}. Run from the project root with "
        "`PYTHONPATH=backend:ml ml/.venv/bin/python -m ping_ml.phase11_review`.",
        "",
        "Three fast heads only (Physics, MiniROCKET and DTW). Fixed weights and hyperparameters. "
        "Each split fits its own activity gate, scaling, temperature and abstention thresholds. "
        "No deployed neural weights or report flags enter fitting. Scores are after abstention. "
        "Core F1 compares identical examples of the four practice gestures plus Idle. "
        "Unknown hits count excluded gestures accepted as any active gesture. "
        "Vetoes count known active clips switched from an active prediction to Idle. "
        "Last four columns are recalls. Hard negatives are a subset of Idle. "
        "The explicit Idle comparison keeps test and validation partitions identical, excludes deliberate Idle "
        "from validation and varies its inclusion in training only. Adjacent windows are correlated.",
        "",
    ]
    with TemporaryDirectory() as tmp:
        cache = m.PerClipFeatureCache(Path(tmp), rocket_seed=2026)
        for cap in [None, 25]:
            df, _, _, _, y, *_ = m.load_real_phase6_with_kinematics(
                DATA,
                engine_version="phase6_100hz",
                max_per_class=cap,
                return_gold_stats=True,
            )
            if cap is None:
                audit = review(df, report["flaggedBadClips"])
            _, _, traj, ph, rock, _ = cache.load_batch(DATA, df.path.tolist())
            hn = df.sublabel.isin(["hard_negative", "hostel_ambient_auto"]).to_numpy()
            folds = m.stratified_kfold_splits(
                df, n_splits=5, val_frac=0.16, seed=42, stratify_col="label"
            )
            assert len(folds) == 5
            lines += [
                f"## {len(y)} clips · {'capped' if cap else 'all eligible'}",
                "",
                "| Training | Known F1 | Core F1 | Idle hits | Hard hits | Unknown hits | Vetoes | Push | Double Tap | Wave | Pull |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]

            def run(label, names, splits):
                raw, pred, test = [], [], []
                for t, v, e in splits:
                    a, b = predict((traj, ph, rock), y, hn, t, v, e, ids(names))
                    raw.extend(a)
                    pred.extend(b)
                    test.extend(e)
                assert len(set(test)) == len(test)
                result = metrics(
                    y[test], np.array(raw), np.array(pred), ids(names), hn[test]
                )
                if "explicit Idle" in label:
                    quiet_test = df.source.eq("studio_idle").to_numpy()[test]
                    hits = int(np.count_nonzero(np.array(pred)[quiet_test]))
                    label += f" ({hits}/{quiet_test.sum()} quiet hits)"
                lines.append("| " + " | ".join([label, *result]) + " |")

            for names in SETS:
                run(
                    f"{len(names)} gestures",
                    names,
                    [(f.train_idx, f.val_idx, f.test_idx) for f in folds],
                )
            if not cap:
                # Keep every test and calibration clip identical between arms.
                # No deliberate Idle window enters calibration in either arm.
                quiet = df.source.eq("studio_idle").to_numpy()
                if quiet.any():
                    for include in (False, True):
                        run(
                            "7 gestures "
                            + ("with" if include else "without")
                            + " explicit Idle",
                            SETS[-1],
                            [
                                (
                                    f.train_idx
                                    if include
                                    else f.train_idx[~quiet[f.train_idx]],
                                    f.val_idx[~quiet[f.val_idx]],
                                    f.test_idx,
                                )
                                for f in folds
                            ],
                        )

                # Match test examples by withholding the support set in both arms.
                for room in ["room1", "room_viva"]:
                    source = np.flatnonzero(df.room.to_numpy() != room)
                    target = np.flatnonzero(df.room.to_numpy() == room)
                    t = m.stratified_kfold_splits(df.iloc[source], n_splits=5, seed=42)[
                        0
                    ].train_idx
                    train = source[t]
                    val = np.setdiff1d(source, train)
                    support = np.concatenate(
                        [target[y[target] == NAMES.index(g)][:2] for g in CORE]
                    )
                    assert len(support) == 8
                    test = np.setdiff1d(target, support)
                    for n in [0, 8]:
                        run(
                            f"Test {room}, +{n}",
                            CORE,
                            [(np.r_[train, support[:n]], val, test)],
                        )
                lines += [
                    "",
                    "Room rows use the other room for fitting and calibration. "
                    "Both arms reserve the first two target examples per core gesture. "
                    "+8 refits with those eight labels. This is a support experiment, not live Room Lock. "
                    "No target Idle labels enter fitting. Rooms differ in collection methods and negative coverage.",
                ]
            lines.append("")
    (REPORT / "phase11_review.md").write_text("\n".join(lines + audit) + "\n")


if __name__ == "__main__":
    main()
