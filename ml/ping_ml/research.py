"""Offline development comparisons. No changes to deployed weights or recordings."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ping_backend.model_registry import fingerprint, write
from .phase11_review import m, DATA, ROOT, REPORT, CORE, NAMES, ids
from ping_backend.features import clip_acoustic_quality


def groups(df):
    # No session IDs in historical captures. Infer breaks of at least 10 minutes.
    stamp = pd.to_datetime(
        df.path.str.extract(r"_(\d{13})\.npz$")[0].astype("int64"), unit="ms", utc=True
    ).dt.tz_convert("Asia/Kolkata")
    ordered = stamp.sort_values()
    sessions = ordered.diff().dt.total_seconds().ge(600).cumsum().reindex(df.index)
    return dict(room=df.room, day=stamp.dt.date, session=sessions, user=df.user)


def grouped(df, x, y):
    lines = []
    core = np.isin(y, ids(CORE))
    for key, g in groups(df).items():
        values = g.to_numpy()
        if len(set(values)) < 2:
            lines.append(f"- {key} unavailable with one group")
            continue
        for name in sorted(set(values)):
            train = np.flatnonzero(core & (values != name))
            test = np.flatnonzero(core & (values == name))
            assert not set(values[train]) & set(values[test])
            if not len(test) or len(set(y[train])) != 5:
                lines.append(
                    f"- {key} {name} skipped, missing coverage ({len(train)} train, {len(test)} test)"
                )
                continue
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, class_weight="balanced", max_iter=500),
            )
            p = clf.fit(x[train], y[train]).predict(x[test])
            labels = np.unique(y[test])
            score = f1_score(
                y[test], p, labels=labels, average="macro", zero_division=0
            )
            lines.append(
                f"- {key} {name} · {len(train)} train, {len(test)} test, {len(labels)}/5 classes, F1 {score:.1%}"
            )
    return lines


def gate(prob, threshold):
    return np.where(prob.max(1) >= threshold, prob.argmax(1), 0)


def quality(df, vk, visible):
    queue = []
    for i, row in enumerate(df.itertuples()):
        reasons = []
        snr = min(row.left_snr_db, row.right_snr_db)
        if not np.isfinite(snr) or snr < 38:
            reasons.append("signal")
        if row.source == "directed_sonar_match":
            reasons.append("sonar label")
        if row.label != "idle":
            if not visible[i]:
                reasons.append("missing hand trace")
            elif np.ptp(vk[i], axis=0).max() < 1e-5:
                reasons.append("flat trace")
            if row.label != "hold":
                dr, excess, peak = clip_acoustic_quality(DATA / row.path)
                if dr < 0.8 and excess < 1.8 and peak < 3:
                    reasons.append("weak motion")
        if reasons:
            queue.append(dict(path=row.path, checks=reasons))
    return queue


class Temporal(nn.Module):
    def __init__(self, channels, dual):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(channels, 24, k, padding=k // 2),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.Conv1d(24, 24, 5, padding=2),
                nn.GELU(),
            )
            for k in ([3, 11] if dual else [5])
        )
        width = len(self.branches) * 24
        self.head = nn.Linear(width * 2, len(NAMES))
        self.reconstruct = nn.Conv1d(width, channels, 1)
        self.camera = nn.Conv1d(width, 4, 1)

    def forward(self, x):
        z = torch.cat([b(x) for b in self.branches], 1)
        return self.head(torch.cat([z.mean(2), z.amax(2)], 1)), z


def fit(x, y, train, val, test, mode, seed, vk, mask, teacher=None):
    from .augment_robucir import augment_robucir_trajectory

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    mean = x[train].mean((0, 2), keepdims=True)
    std = x[train].std((0, 2), keepdims=True).clip(1e-5)
    a = torch.tensor((x - mean) / std, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    model = Temporal(
        x.shape[1], mode in ("dual", "masked", "guided", "robucir", "camera")
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    if mode == "masked":
        for _ in range(12):
            clean = a[train]
            _, z = model(F.dropout(clean, 0.25))
            loss = F.mse_loss(model.reconstruct(z), clean)
            opt.zero_grad()
            loss.backward()
            opt.step()
    if mode == "robucir":
        # Never transform validation or test rows. One extra view per training row.
        views = np.stack(
            [
                augment_robucir_trajectory(x[i], rng, label_name=NAMES[y[i]])
                for i in train
            ]
        )
        augmented = a.clone()
        augmented[train] = torch.tensor((views - mean) / std, dtype=torch.float32)
    best = float("inf")
    for epoch in range(60):
        model.train()
        for batch in torch.randperm(len(train)).split(32):
            idx = train[batch.numpy()]
            inp = a[idx]
            n = x.shape[2]
            if mode == "robucir" and epoch % 2:
                inp = augmented[idx]
            if mode == "guided":
                # Small time stretch with fixed duration and replicated edges.
                n = int(torch.randint(36, 45, (1,)))
                inp = F.interpolate(inp, size=n, mode="linear", align_corners=False)
                inp = F.pad(inp, (0, 40 - n), mode="replicate")
            logits, z = model(inp)
            loss = F.cross_entropy(logits, labels[idx])
            if teacher is not None:
                loss = (
                    0.6 * loss
                    + 0.4
                    * F.kl_div(
                        F.log_softmax(logits / 2, 1),
                        teacher[idx],
                        reduction="batchmean",
                    )
                    * 4
                )
            if mode in ("guided", "camera") and mask[idx].any():
                good = mask[idx]
                target = torch.tensor(vk[idx][good], dtype=torch.float32).transpose(
                    1, 2
                )
                target = F.pad(
                    F.interpolate(target, size=n, mode="linear", align_corners=False),
                    (0, 40 - n),
                    mode="replicate",
                )
                loss = loss + 0.1 * F.smooth_l1_loss(model.camera(z[good]), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = F.cross_entropy(model(a[val])[0], labels[val]).item()
        if score < best:
            best = score
            last = epoch
            weights = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - last >= 8:
            break
    model.load_state_dict(weights)
    with torch.no_grad():
        logits = model(a)[0]
        prob = logits.softmax(1).numpy()
        timings = []
        for _ in range(100):
            start = perf_counter()
            model(a[:1])
            timings.append((perf_counter() - start) * 1000)
    return prob, (logits / 2).softmax(1), float(np.percentile(timings, 95))


def main():
    torch.set_num_threads(1)
    df, _, x, _, y, _, vk, mask = m.load_real_phase6_with_kinematics(
        DATA, engine_version="phase6_100hz"
    )
    digest = fingerprint(DATA)
    run = (
        ROOT
        / "runs"
        / "research"
        / (
            digest[:16]
            + hashlib.sha256(
                b"".join(
                    p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py"))
                )
            ).hexdigest()[:12]
        )
    )
    run.mkdir(parents=True, exist_ok=True)
    queue = quality(df, vk, mask)
    write(run / "review.json", queue)
    cache = m.PerClipFeatureCache(run, rocket_seed=2026)
    _, _, _, ph, _, _ = cache.load_batch(DATA, df.path.tolist())
    lines = [
        "# Offline development checks",
        "",
        f"{len(y)} unique eligible clips. {len(queue)} flagged for review. Local review list in `ml/{run.relative_to(ROOT)}/review.json`. No labels changed.",
        "",
        "## Group holdouts",
        "",
        "Core plus Idle, physics logistic baseline, F1 over represented test classes. Sessions inferred from ten-minute gaps. No sealed data.",
        "",
        *grouped(df, ph, y),
        "",
        "## Temporal experiments",
        "",
        "Five outer folds with inner validation for stopping and abstention. Mean probabilities across seeds 17, 42 and 73. Latency is worst single-network CPU p95, excluding preprocessing. RobuCIR alternates original and augmented trajectories. Camera adds an auxiliary loss on visible hands. Guided adds matched time stretch to sonar and camera. All three use the dual architecture. Masked uses reconstruction pretraining. Student uses dual teacher soft labels.",
        "",
        "| Model | Raw F1 | Gated F1 | Idle hits | Hard hits | Brier | ms |",
        "|---|---|---|---|---|---|---|",
    ]
    hn = df.sublabel.isin(["hard_negative", "hostel_ambient_auto"]).to_numpy()
    folds = list(
        m.stratified_kfold_splits(
            df, n_splits=5, val_frac=0.16, seed=42, stratify_col="label"
        )
    )
    assert np.array_equal(
        np.sort(np.concatenate([f.test_idx for f in folds])), np.arange(len(y))
    )
    for mode in ["single", "dual", "masked", "guided", "student", "robucir", "camera"]:
        probs = np.zeros((len(y), len(NAMES)))
        pred = np.zeros_like(y)
        times = []
        for j, f in enumerate(folds):
            train, val, test = f.train_idx, f.val_idx, f.test_idx
            assert len(np.unique(np.r_[train, val, test])) == len(train) + len(
                val
            ) + len(test)
            samples = []
            for seed in [17, 42, 73]:
                path = run / f"{mode}-{j}-{seed}.npz"
                if not path.exists():
                    teacher = None
                    if mode == "student":
                        with np.load(run / f"dual-{j}-{seed}.npz") as d:
                            teacher = torch.tensor(d["soft"])
                    prob, soft, t = fit(
                        x, y, train, val, test, mode, seed, vk, mask, teacher
                    )
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, prob=prob, soft=soft.numpy(), ms=t)
                    tmp.replace(path)
                with np.load(path) as d:
                    samples.append(d["prob"])
                    times.append(float(d["ms"]))
            p = np.mean(samples, 0)

            def objective(t):
                v = gate(p[val], t)
                return f1_score(y[val], v, average="macro") - 2 * np.mean(
                    (v != 0) & (y[val] == 0)
                )

            threshold = max([0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], key=objective)
            probs[test] = p[test]
            pred[test] = gate(p[test], threshold)
        raw = f1_score(y, probs.argmax(1), average="macro")
        score = f1_score(y, pred, average="macro")
        brier = np.mean(np.sum((probs - np.eye(len(NAMES))[y]) ** 2, 1))
        lines.append(
            f"| {mode} | {raw:.1%} | {score:.1%} | {sum(pred[y==0]!=0)}/{sum(y==0)} | {sum(pred[hn]!=0)}/{sum(hn)} | {brier:.3f} | {max(times):.3f} |"
        )
        print(lines[-1], flush=True)
        if mode == "single":
            errors = {
                name: float(np.mean(pred[y == NAMES.index(name)] != NAMES.index(name)))
                for name in CORE
            }
    lines += [
        "",
        "## Review order",
        "",
        "Single-network out-of-fold miss rate. Review existing uncertain clips before requesting repetitions.",
        "",
        *[
            f"- {k} · {v:.1%}"
            for k, v in sorted(errors.items(), key=lambda pair: -pair[1])
        ],
    ]
    if fingerprint(DATA) != digest:
        raise ValueError("Dataset changed")
    (REPORT / "research.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
