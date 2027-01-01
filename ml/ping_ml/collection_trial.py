"""Replay small recording budgets. Select by uncertainty and novelty without pool labels."""

from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from .phase11_review import CORE, DATA, REPORT, NAMES, ids, m


def choose(x, model, known, pool, size):
    # Combine near-boundary examples with distance from already selected clips.
    probs = np.sort(model.predict_proba(x[pool]), axis=1)
    uncertainty = 1 - (probs[:, -1] - probs[:, -2])
    dist = np.linalg.norm(x[pool, None] - x[known], axis=2).min(axis=1)
    chosen = []
    for _ in range(min(size, len(pool))):
        priority = uncertainty + 0.5 * np.minimum(dist / np.sqrt(x.shape[1]), 1)
        priority[chosen] = -np.inf
        idx = int(priority.argmax())
        chosen.append(idx)
        dist = np.minimum(dist, np.linalg.norm(x[pool] - x[pool[idx]], axis=1))
    return pool[chosen]


def replay(df, x, y, target, seed, active):
    rng = np.random.default_rng(seed)
    known = np.flatnonzero(df.room.to_numpy() != target)
    # Hold out target examples before fitting any scaler or ranking the pool.
    splits = [
        rng.permutation(np.flatnonzero((df.room.to_numpy() == target) & (y == c)))
        for c in ids(CORE)
    ]
    if min(map(len, splits)) < 6:
        raise ValueError("Insufficient target examples")
    test = np.concatenate([v[::3] for v in splits])
    val = np.concatenate([v[1::6] for v in splits])
    pool = np.setdiff1d(np.concatenate(splits), np.r_[test, val])
    assert len(np.unique(np.r_[known, pool, val, test])) == len(y)
    best = -1
    since = 0
    history = []
    for step in range(7):
        scaled = StandardScaler().fit(x[known]).transform(x)
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(
            scaled[known], y[known]
        )
        score = f1_score(y[val], clf.predict(scaled[val]), average="macro")
        if score > best + 0.01:
            best = score
            since = 0
        else:
            since += 1
        pred = clf.predict(scaled[test])
        history.append(
            [
                step * 4,
                f1_score(y[test], pred, average="macro"),
                np.mean(pred[y[test] == 0] != 0),
            ]
        )
        if since >= 2 or len(pool) < 4 or step == 6:
            break
        batch = (
            choose(scaled, clf, known, pool, 4)
            if active
            else rng.choice(pool, 4, replace=False)
        )
        known = np.r_[known, batch]
        pool = np.setdiff1d(pool, batch)
    return np.array(history)[[0, -1]]


def main():
    df, _, _, _, y, *_ = m.load_real_phase6_with_kinematics(
        DATA, engine_version="phase6_100hz"
    )
    with TemporaryDirectory() as tmp:
        cache = m.PerClipFeatureCache(Path(tmp), rocket_seed=2026)
        _, _, _, ph, _, _ = cache.load_batch(DATA, df.path.tolist())
    core = np.isin(y, ids(CORE))
    df, ph, y = df[core], ph[core], y[core]
    lines = [
        "# Collection replay",
        "",
        "Core gestures and Idle. Start with the opposite room and reveal target labels in batches of four. Stop after two batches without a validation F1 gain above one percentage point or at 24 labels. Target validation and test samples never enter the pool. Mean of ten paired random splits, with overlapping recordings. This estimates label review cost, not live repetition counts.",
        "",
        "| Target | Selection | Mean labels | Initial F1 | Final F1 | Final Idle hit rate |",
        "|---|---|---|---|---|---|",
    ]
    for room in sorted(df.room.unique()):
        for mode in ["random", "uncertainty + novelty"]:
            start, end = np.mean(
                [replay(df, ph, y, room, s, mode != "random") for s in range(10)],
                axis=0,
            )
            lines.append(
                f"| {room} | {mode} | {end[0]:.1f} | {start[1]:.1%} | {end[1]:.1%} | {end[2]:.1%} |"
            )
    (REPORT / "collection_trial.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
