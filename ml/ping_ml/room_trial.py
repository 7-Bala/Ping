"""Compare the actual Room Lock matcher against a source-only physics model."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ping_backend.rocket_dtw import (
    DTWTemplateBank,
    compute_room_match_logits,
    extract_room_signature,
)
from .phase11_review import CORE, DATA, REPORT, NAMES, ids, m
from tempfile import TemporaryDirectory
from pathlib import Path


def trial(df, y, x, tr6, ph, room, seed):
    rng = np.random.default_rng(seed)
    labels = np.array(ids(CORE))
    eligible = np.isin(y, labels)
    target = (df.room.to_numpy() == room) & eligible
    train = np.flatnonzero(~target & eligible)
    support = np.concatenate(
        [
            rng.choice(np.flatnonzero(target & (y == label)), 2, replace=False)
            for label in labels[1:]
        ]
    )
    test = np.setdiff1d(np.flatnonzero(target), support)
    assert len(np.unique(np.r_[train, support, test])) == eligible.sum()
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=500),
    )
    clf.fit(ph[train], y[train])
    assert np.array_equal(clf.classes_, labels)
    base = clf.predict_log_proba(ph[test])
    bank = DTWTemplateBank()
    kin = {g: [] for g in NAMES}
    for i in support:
        name = NAMES[y[i]]
        bank.add_live_template(name, tr6[i])
        kin[name].append(extract_room_signature(x[i]))
    locked = []
    for i, row in zip(test, base):
        logits, n = compute_room_match_logits(
            tr6[i], extract_room_signature(x[i]), bank, kin
        )
        w = min(0.35, 0.12 + 0.23 * n / 7)
        locked.append((1 - w) * row + w * logits[labels])
    metrics = []
    for scores in [base, np.array(locked)]:
        pred = labels[scores.argmax(1)]
        metrics.extend(
            [f1_score(y[test], pred, average="macro"), np.mean(pred[y[test] == 0] != 0)]
        )
    return len(test), metrics


def main():
    df, _, x, tr6, y, *_ = m.load_real_phase6_with_kinematics(
        DATA, engine_version="phase6_100hz"
    )
    with TemporaryDirectory() as tmp:
        cache = m.PerClipFeatureCache(Path(tmp), rocket_seed=2026)
        _, _, _, ph, _, _ = cache.load_batch(DATA, df.path.tolist())
    lines = [
        "# Room Lock development comparison",
        "",
        "Mean across ten deterministic support draws per room. Same test clips in each pair. The source-only physics classifier sees no target data. The adapted arm adds two examples per core gesture to the live DTW and kinematic matcher using the standard low-shift blend. This isolates the matcher and excludes neural prototype updates and continuous gating. Overlapping draws are not independent trials.",
        "",
        "| Target | Test per draw | Base F1 | Base Idle hits | Adapted F1 | Adapted Idle hits |",
        "|---|---|---|---|---|---|",
    ]
    for room in sorted(df.room.unique()):
        values = []
        for seed in range(10):
            n, scores = trial(df, y, x, tr6, ph, room, seed)
            values.append(scores)
        lines.append(
            f"| {room} | {n} | "
            + " | ".join(f"{v:.1%}" for v in np.mean(values, axis=0))
            + " |"
        )
    (REPORT / "room_trial.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
