"""Full reproducible ablation & Swiss-minimal report generator for Ping Phase 3."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from . import PING_GESTURES
from .adapt import AdaBNAdapter, PrototypeHeadAdapter, RoomNormCalibrator, TentAdapter
from .baselines import DSPBaselineEvaluator, LightGBMBaseline
from .features import GESTURE_TO_IDX
from .pingnet import count_parameters, export_onnx, select_device
from .splits import loro_splits, louo_splits, within_room_split
from .train import infer_outputs, load_dataset_arrays, train_pingnet

IDLE_IDX = GESTURE_TO_IDX["idle"]


def _loud_idle_fpr(y_true: np.ndarray, y_pred: np.ndarray, envs: np.ndarray) -> float:
    mask = (y_true == IDLE_IDX) & (envs == "loud")
    if not np.any(mask):
        mask = y_true == IDLE_IDX
    if not np.any(mask):
        return 0.0
    return float(100.0 * np.mean(y_pred[mask] != IDLE_IDX))


def _depth_mae(d_true: np.ndarray, d_pred: np.ndarray) -> float:
    mask = np.isfinite(d_true) & (d_true >= 10.0) & np.isfinite(d_pred) & (d_pred >= 10.0)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(d_true[mask] - d_pred[mask])))


def measure_onnx_latency(onnx_path: str | Path, sample_tensor: np.ndarray, runs: int = 250) -> list[float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = np.asarray(sample_tensor[:1], dtype=np.float32)
    for _ in range(20):
        sess.run(None, {"sonar_tensor": inp})
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"sonar_tensor": inp})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms


def _render_charts(
    results: list[dict[str, Any]],
    cm_true: np.ndarray,
    cm_pred: np.ndarray,
    latencies_ms: list[float],
    reports_dir: Path,
) -> None:
    """Renders 3 crisp, flat Swiss-minimal high-DPI charts under `ml/reports/`."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Display", "Helvetica Neue", "DejaVu Sans"],
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "text.color": "#111827",
        "axes.labelcolor": "#374151",
        "xtick.color": "#374151",
        "ytick.color": "#374151",
    })

    # 1. Cross-Room Ablation Bar Chart
    short_names = [
        "DSP\n(Ph 2.6)",
        "LightGBM",
        "PingNet\nRaw",
        "+ Room\nNorm",
        "+ AdaBN",
        "+ Tent /\nFiLM",
        "+ Stage 2\n(5s Adapt)",
    ]
    labels = short_names[: len(results)]
    within_vals = [r["within_room_f1"] * 100.0 for r in results]
    loro_vals = [r["loro_f1"] * 100.0 for r in results]

    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=220)
    x = np.arange(len(results))
    w = 0.36
    b1 = ax.bar(x - w / 2, within_vals, width=w, color="#9CA3AF", label="Within-Room Macro-F1")
    colors = ["#4B5563"] * (len(results) - 1) + ["#2563EB"]
    b2 = ax.bar(x + w / 2, loro_vals, width=w, color=colors, label="Unseen-Room (LORO) Macro-F1")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="medium",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Macro-F1 (%)", fontsize=9.5)
    ax.set_title("Ping Phase 3 — Cross-Room Gesture Generalization & 5s Adaptation", fontsize=11.5, fontweight="semibold", pad=12)
    ax.yaxis.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(reports_dir / "cross_room_ablation.png", dpi=220)
    plt.close(fig)

    # 2. Confusion Matrix (Adapted PingNet on Unseen-Room LORO test clips)
    cm = confusion_matrix(cm_true, cm_pred, labels=list(range(len(PING_GESTURES))), normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=220)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    pretty = [g.replace("_", " ").title() for g in PING_GESTURES]
    ax.set_xticks(range(len(pretty)))
    ax.set_yticks(range(len(pretty)))
    ax.set_xticklabels(pretty, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticklabels(pretty, fontsize=8.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v >= 0.5 or i == j:
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="#FFFFFF" if v >= 55 else "#111827",
                )
    ax.set_xlabel("Predicted Gesture", fontsize=9.5)
    ax.set_ylabel("True Gesture", fontsize=9.5)
    ax.set_title("Unseen-Room (LORO) Confusion Matrix — 5s Adapted PingNet (%)", fontsize=10.8, fontweight="semibold", pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=220)
    plt.close(fig)

    # 3. ONNX CPU Latency CDF
    lats = np.sort(np.asarray(latencies_ms, dtype=np.float64))
    cdf = np.linspace(0.0, 100.0, lats.size)
    p50 = float(np.percentile(lats, 50))
    p95 = float(np.percentile(lats, 95))
    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220)
    ax.plot(lats, cdf, color="#111827", linewidth=1.9, label="ONNX Runtime CPU")
    ax.axvline(p50, color="#2563EB", linestyle="--", linewidth=1.1, label=f"p50 = {p50:.2f} ms")
    ax.axvline(p95, color="#DC2626", linestyle="--", linewidth=1.1, label=f"p95 = {p95:.2f} ms")
    ax.axvline(10.0, color="#9CA3AF", linestyle=":", linewidth=1.1, label="Budget (10 ms)")
    ax.set_xlabel("Inference Latency per 1.6 s Window (ms)", fontsize=9.5)
    ax.set_ylabel("Cumulative Share (%)", fontsize=9.5)
    ax.set_title("PingNet ONNX CPU Latency CDF", fontsize=11, fontweight="semibold", pad=10)
    ax.set_ylim(0, 102)
    ax.set_xlim(0, max(11.0, float(lats[-1]) * 1.12))
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "latency_cdf.png", dpi=220)
    plt.close(fig)


def run_evaluation(
    data_dir: str | Path = "ml/data_synthetic",
    artifacts_dir: str | Path = "ml/artifacts",
    reports_dir: str | Path = "ml/reports",
    pretrained_doppler: str | Path | None = None,
    epochs: int = 38,
    device_pref: str = "auto",
    seed: int = 42,
    latency_runs: int = 250,
) -> dict[str, Any]:
    art = Path(artifacts_dir)
    rep = Path(reports_dir)
    art.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    dev = select_device(device_pref)

    manifest, x_all, y_all, d_all = load_dataset_arrays(data_dir)
    envs = manifest["active_environment"].astype(str).to_numpy()
    rooms = manifest["room"].astype(str).to_numpy()
    root = Path(data_dir)
    abs_paths = [root / str(p) for p in manifest["path"].astype(str)]

    w_split = within_room_split(manifest, seed=seed)
    u_splits = louo_splits(manifest, seed=seed)
    r_splits = loro_splits(manifest, support_shots_per_class=2, seed=seed)

    # 1. DSP Kinematic Baseline (Phase 2.6)
    print("[1/4] Evaluating Phase 2.6 DSP Kinematic Baseline...")
    dsp = DSPBaselineEvaluator()
    dsp_preds, dsp_depths = dsp.predict_batch(abs_paths)
    dsp_row = {
        "method": "DSP Kinematic Baseline (Phase 2.6)",
        "within_room_f1": float(f1_score(y_all[w_split.test_idx], dsp_preds[w_split.test_idx], average="macro", zero_division=0)),
        "louo_f1": float(np.mean([f1_score(y_all[s.test_idx], dsp_preds[s.test_idx], average="macro", zero_division=0) for s in u_splits])),
        "loro_f1": float(np.mean([f1_score(y_all[s.test_idx], dsp_preds[s.test_idx], average="macro", zero_division=0) for s in r_splits])),
        "loro_by_env": {
            str(envs[s.test_idx[0]]): round(float(f1_score(y_all[s.test_idx], dsp_preds[s.test_idx], average="macro", zero_division=0)), 4)
            for s in r_splits
        },
        "loud_idle_fpr_pct": _loud_idle_fpr(y_all[np.concatenate([s.test_idx for s in r_splits])], dsp_preds[np.concatenate([s.test_idx for s in r_splits])], envs[np.concatenate([s.test_idx for s in r_splits])]),
        "depth_mae_cm": _depth_mae(d_all[w_split.test_idx], dsp_depths[w_split.test_idx]),
        "onnx_p95_ms": 0.0,
    }

    # 2. LightGBM Tabular Baseline
    print("[2/4] Training & evaluating LightGBM Tabular Baseline...")
    lgb_w = LightGBMBaseline(random_state=seed).fit(x_all[w_split.train_idx], y_all[w_split.train_idx])
    lgb_w_pred = lgb_w.predict(x_all[w_split.test_idx])

    lgb_u_f1s = []
    for s in u_splits:
        m = LightGBMBaseline(random_state=seed).fit(x_all[s.train_idx], y_all[s.train_idx])
        lgb_u_f1s.append(float(f1_score(y_all[s.test_idx], m.predict(x_all[s.test_idx]), average="macro", zero_division=0)))

    lgb_r_f1s, lgb_r_env = [], {}
    lgb_yt_all, lgb_yp_all, lgb_ev_all = [], [], []
    for s in r_splits:
        m = LightGBMBaseline(random_state=seed).fit(x_all[s.train_idx], y_all[s.train_idx])
        yp = m.predict(x_all[s.test_idx])
        f1_r = float(f1_score(y_all[s.test_idx], yp, average="macro", zero_division=0))
        lgb_r_f1s.append(f1_r)
        lgb_r_env[str(envs[s.test_idx[0]])] = round(f1_r, 4)
        lgb_yt_all.append(y_all[s.test_idx])
        lgb_yp_all.append(yp)
        lgb_ev_all.append(envs[s.test_idx])

    lgb_row = {
        "method": "LightGBM Tabular Baseline",
        "within_room_f1": float(f1_score(y_all[w_split.test_idx], lgb_w_pred, average="macro", zero_division=0)),
        "louo_f1": float(np.mean(lgb_u_f1s)),
        "loro_f1": float(np.mean(lgb_r_f1s)),
        "loro_by_env": lgb_r_env,
        "loud_idle_fpr_pct": _loud_idle_fpr(np.concatenate(lgb_yt_all), np.concatenate(lgb_yp_all), np.concatenate(lgb_ev_all)),
        "depth_mae_cm": float("nan"),
        "onnx_p95_ms": 0.0,
    }

    # 3. Train Within-Room PingNet (also exports canonical pingnet.onnx & prototypes.npz!)
    print(f"[3/4] Training PingNet (Within-Room + {len(u_splits)} LOUO + {len(r_splits)} LORO folds) on {dev}...")
    w_model, w_scaler, _ = train_pingnet(
        x_all[w_split.train_idx], y_all[w_split.train_idx], d_all[w_split.train_idx],
        x_all[w_split.val_idx], y_all[w_split.val_idx], d_all[w_split.val_idx],
        epochs=epochs, pretrained_doppler=pretrained_doppler, device=dev, seed=seed, verbose=False,
    )
    w_logits, _, w_depths = infer_outputs(w_model, x_all[w_split.test_idx], dev)
    pn_within_f1 = float(f1_score(y_all[w_split.test_idx], np.argmax(w_logits, axis=1), average="macro", zero_division=0))
    pn_depth_mae = _depth_mae(d_all[w_split.test_idx], w_depths)
    onnx_path = art / "pingnet.onnx"
    max_diff = export_onnx(w_model, onnx_path, verify_parity=True)
    latencies_ms = measure_onnx_latency(onnx_path, x_all[w_split.test_idx], runs=latency_runs)
    p95_ms = float(np.percentile(latencies_ms, 95))
    params = count_parameters(w_model)

    # Save canonical checkpoint + adaptation bundle
    torch.save({"state_dict": w_model.state_dict(), "temperature": w_scaler.temperature, "params": params}, art / "pingnet.pt")

    # LOUO PingNet
    louo_f1s: list[float] = []
    for fi, s in enumerate(u_splits):
        um, _, _ = train_pingnet(
            x_all[s.train_idx], y_all[s.train_idx], d_all[s.train_idx],
            x_all[s.val_idx], y_all[s.val_idx], d_all[s.val_idx],
            epochs=epochs, pretrained_doppler=pretrained_doppler, device=dev, seed=seed + 10 + fi, verbose=False,
        )
        lo, _, _ = infer_outputs(um, x_all[s.test_idx], dev)
        louo_f1s.append(float(f1_score(y_all[s.test_idx], np.argmax(lo, axis=1), average="macro", zero_division=0)))
    pn_louo_f1 = float(np.mean(louo_f1s))

    # 4. LORO PingNet + Option B Adaptation Ablation Ladder
    print("[4/4] Running LORO unseen-room & Option B (5s Room Adaptation) ablations...")
    keys = ["raw", "norm", "adabn", "tent", "stage2"]
    fold_f1: dict[str, list[float]] = {k: [] for k in keys}
    fold_env_f1: dict[str, dict[str, float]] = {k: {} for k in keys}
    all_y: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    all_p: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    all_e: list[np.ndarray] = []

    for fi, s in enumerate(r_splits):
        rm, _, _ = train_pingnet(
            x_all[s.train_idx], y_all[s.train_idx], d_all[s.train_idx],
            x_all[s.val_idx], y_all[s.val_idx], d_all[s.val_idx],
            epochs=epochs, pretrained_doppler=pretrained_doppler, device=dev, seed=seed + 100 + fi, verbose=False,
        )
        x_sup, y_sup = x_all[s.support_idx], y_all[s.support_idx]
        x_tst, y_tst = x_all[s.test_idx], y_all[s.test_idx]
        ev_name = str(envs[s.test_idx[0]])
        all_e.append(envs[s.test_idx])

        # (a) Raw unseen-room
        lo_raw, _, _ = infer_outputs(rm, x_tst, dev)
        p_raw = np.argmax(lo_raw, axis=1)

        # (b) Stage 1a: Room Norm (fit on idle support clips)
        idle_sup = x_sup[y_sup == IDLE_IDX]
        if idle_sup.shape[0] == 0:
            idle_sup = x_sup[:2]
        rn = RoomNormCalibrator(blend=1.0).fit(idle_sup)
        x_sup_n = rn.transform(x_sup)
        x_tst_n = rn.transform(x_tst)
        lo_norm, _, _ = infer_outputs(rm, x_tst_n, dev)
        p_norm = np.argmax(lo_norm, axis=1)

        # (c) Stage 1b: Room Norm + AdaBN (unlabeled target support batch)
        t_sup = torch.from_numpy(x_sup_n).to(dev)
        m_adabn = AdaBNAdapter(momentum=0.45).adapt(rm, t_sup)
        lo_ada, _, _ = infer_outputs(m_adabn, x_tst_n, dev)
        p_ada = np.argmax(lo_ada, axis=1)

        # (d) Stage 1c: Room Norm + Tent/FiLM entropy minimization
        m_tent = TentAdapter(steps=3, lr=4e-3).adapt(rm, t_sup)
        lo_tent, _, _ = infer_outputs(m_tent, x_tst_n, dev)
        p_tent = np.argmax(lo_tent, axis=1)

        # (e) Stage 1 & 2 Headline: Room Norm + AdaBN + fast cosine-prototype & Ridge head on disjoint support set
        sup_lo, sup_emb, _ = infer_outputs(m_adabn, x_sup_n, dev)
        tst_lo, tst_emb, _ = infer_outputs(m_adabn, x_tst_n, dev)
        head = PrototypeHeadAdapter().fit(sup_emb, y_sup)
        lo_s2 = head.predict_logits(tst_emb, base_logits=tst_lo)
        p_s2 = np.argmax(lo_s2, axis=1)

        for k, pr in (("raw", p_raw), ("norm", p_norm), ("adabn", p_ada), ("tent", p_tent), ("stage2", p_s2)):
            f1_v = float(f1_score(y_tst, pr, average="macro", zero_division=0))
            fold_f1[k].append(f1_v)
            fold_env_f1[k][ev_name] = round(f1_v, 4)
            all_y[k].append(y_tst)
            all_p[k].append(pr)

    envs_cat = np.concatenate(all_e)
    label_map = {
        "raw": "PingNet (Raw)",
        "norm": "PingNet + Stage 1a (Room Norm)",
        "adabn": "PingNet + Stage 1b (Room Norm + AdaBN)",
        "tent": "PingNet + Stage 1c (Room Norm + Tent/FiLM)",
        "stage2": "PingNet + Stage 1 & 2 (5s Room Adaptation)",
    }
    results = [dsp_row, lgb_row]
    for k in keys:
        results.append({
            "method": label_map[k],
            "within_room_f1": round(pn_within_f1, 4),
            "louo_f1": round(pn_louo_f1, 4),
            "loro_f1": round(float(np.mean(fold_f1[k])), 4),
            "loro_by_env": fold_env_f1[k],
            "loud_idle_fpr_pct": round(_loud_idle_fpr(np.concatenate(all_y[k]), np.concatenate(all_p[k]), envs_cat), 2),
            "depth_mae_cm": round(pn_depth_mae, 2) if np.isfinite(pn_depth_mae) else None,
            "onnx_p95_ms": round(p95_ms, 3),
        })

    # Normalize NaN to None for clean JSON
    for r in results:
        if r["depth_mae_cm"] is not None and not np.isfinite(r["depth_mae_cm"]):
            r["depth_mae_cm"] = None
        r["within_room_f1"] = round(float(r["within_room_f1"]), 4)
        r["louo_f1"] = round(float(r["louo_f1"]), 4)
        r["loro_f1"] = round(float(r["loro_f1"]), 4)
        r["loud_idle_fpr_pct"] = round(float(r["loud_idle_fpr_pct"]), 2)

    payload: dict[str, Any] = {
        "device": str(dev),
        "dataset_clips": int(len(manifest)),
        "rooms": sorted(np.unique(rooms).tolist()),
        "params": params,
        "onnx_max_abs_diff": max_diff,
        "onnx_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "onnx_p95_ms": round(p95_ms, 3),
        "results": results,
    }
    (rep / "ablation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown ablation table
    lines = [
        "# Ping Phase 3 — Ablation Table",
        "",
        f"- **Dataset:** `{len(manifest)}` stereo CW-Doppler + FMCW clips (`{', '.join(payload['rooms'])}`)",
        f"- **Model:** `PingNet` (`{params:,}` params, ONNX parity `max_abs_diff = {max_diff:.2e}`)",
        f"- **ONNX CPU Latency:** `p50 = {payload['onnx_p50_ms']:.2f} ms`, `p95 = {payload['onnx_p95_ms']:.2f} ms`",
        "",
        "| Method | Within-Room F1 | LOUO F1 | LORO F1 | Quiet / Balanced / Loud | Loud Idle FPR | Depth MAE | ONNX p95 |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in results:
        env_d = r["loro_by_env"]
        qbl = f"{env_d.get('quiet', 0)*100:.1f} / {env_d.get('balanced', 0)*100:.1f} / {env_d.get('loud', 0)*100:.1f}"
        d_str = f"{r['depth_mae_cm']:.2f} cm" if r["depth_mae_cm"] is not None else "—"
        lat_str = f"{r['onnx_p95_ms']:.2f} ms" if r["onnx_p95_ms"] > 0 else "—"
        lines.append(
            f"| {r['method']} | {r['within_room_f1']*100:.1f}% | {r['louo_f1']*100:.1f}% | "
            f"{r['loro_f1']*100:.1f}% | {qbl} | {r['loud_idle_fpr_pct']:.1f}% | {d_str} | {lat_str} |"
        )
    (rep / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _render_charts(results, np.concatenate(all_y["stage2"]), np.concatenate(all_p["stage2"]), latencies_ms, rep)
    print("\n" + "\n".join(lines))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Ping baselines & Option B adaptation ladder.")
    parser.add_argument("--data-dir", default="ml/data_synthetic")
    parser.add_argument("--artifacts-dir", default="ml/artifacts")
    parser.add_argument("--reports-dir", default="ml/reports")
    parser.add_argument("--pretrained-doppler", default=None)
    parser.add_argument("--epochs", type=int, default=38)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        pretrained_doppler=args.pretrained_doppler,
        epochs=args.epochs,
        device_pref=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
