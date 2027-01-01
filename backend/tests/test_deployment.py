import csv
import json
import numpy as np
import pytest
from ping_backend import model_registry as registry, recording_store as store
from ping_backend.classifier import KinematicSample
from ping_backend.onnx_classifier import PingNetONNXClassifier


def candidate(root):
    data = root / "recordings"
    data.mkdir()
    (data / "manifest.csv").write_text("path,label\n")
    baseline = dict(
        dataset_clips=100,
        conformal_idle_fpr_pct=0,
        results=[{"cv_macro_f1": 0.7}, {"cv_macro_f1": 0.65}],
    )
    registry.write(root / "reports/ablation_results.json", baseline)
    run = registry.stage(root, data, False)
    for name in registry.FILES:
        (run / "artifacts" / name).write_bytes(b"test")
    baseline.update(
        deep_optimized=True,
        n_seeds=3,
        hard_negative_clips=8,
        conformal_hn_fpr_pct=0,
        hybrid_p95_ms=1.5,
        onnx_max_abs_diff=1e-6,
        results=[{"cv_macro_f1": 0.9}, {"cv_macro_f1": 0.88}],
    )
    registry.write(run / "reports/ablation_results.json", baseline)
    registry.write(
        run / "reports/studio_readiness.json",
        {"overallMacroF1": 0.9, "deepOptimized": True, "clipCount": 100},
    )
    for version in [root, run]:
        cache = version / "artifacts/.feature_cache"
        cache.mkdir(parents=True)
        np.savez(cache / "neural_cv.npz", signature="same")
    return run, data


def test_restore(tmp_path):
    run, data = candidate(tmp_path)
    registry.promote(tmp_path, run, data, lambda *a, **k: True)
    assert registry.active(tmp_path) == run
    registry.rollback(tmp_path)
    assert registry.active(tmp_path) == tmp_path


@pytest.mark.parametrize(
    "reason", ["drift", "reload", "idle", "invalid", "different_folds"]
)
def test_reject(tmp_path, reason):
    run, data = candidate(tmp_path)
    if reason == "different_folds":
        np.savez(run / "artifacts/.feature_cache/neural_cv.npz", signature="changed")
    if reason == "drift":
        (data / "extra.npz").write_bytes(b"changed")
    if reason in ("idle", "invalid"):
        values = registry.scores(run)
        values["conformal_idle_fpr_pct"] = 1 if reason == "idle" else float("nan")
        registry.write(run / "reports/ablation_results.json", values)
    with pytest.raises(ValueError if reason == "reload" else registry.Retained):
        registry.promote(tmp_path, run, data, lambda *a, **k: bool(k))
    assert registry.active(tmp_path) == tmp_path


@pytest.mark.parametrize("indexed", [True, False])
def test_recover(tmp_path, monkeypatch, indexed):
    append = store.append_locked

    def interrupt(*args):
        if indexed:
            append(*args)
        raise IOError("interrupted")

    row = {"path": "saved.npz", "label": "wave", "user": "test"}
    with store.recording_lock(tmp_path):
        with monkeypatch.context() as patch:
            patch.setattr(store, "append_locked", interrupt)
            with pytest.raises(IOError):
                store.save_locked(tmp_path, dict(test=np.arange(3)), row)
        store.recover_locked(tmp_path)
        store.recover_locked(tmp_path)
    with (tmp_path / "manifest.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 1 and records[0]["label"] == "wave"
    with np.load(tmp_path / "saved.npz") as clip:
        assert np.array_equal(clip["test"], np.arange(3))


def test_shadow_and_static_object_are_not_a_hand(tmp_path):
    clf = PingNetONNXClassifier(
        model_path=tmp_path / "missing.onnx", proto_path=tmp_path / "missing.npz"
    )
    clf._available = True
    clf._dop_l_buf.extend([np.zeros(32)] * 40)
    for tick in range(100):
        sample = KinematicSample(tick * 0.04, 32, 0, 0, 0, fmcw_locked=True)
        assert clf.update(sample, als_hold_assist=True).gesture == "idle"


def test_prompted_trial_counts_repeats_and_wrong_actions():
    from ping_backend.live_trial import schedule, summarize

    assert len(schedule(3, 60, 42)) == 15
    result = summarize(
        [
            dict(expected="idle", seconds=60, events=["hold"]),
            dict(expected="push", seconds=4, events=["push", "push"]),
            dict(expected="push", seconds=4, events=["push"]),
            dict(expected="pull", seconds=4, events=[]),
        ]
    )
    assert result["events_per_hour"] == 60
    assert result["exact_trial_accuracy"] == {"push": 0.5, "pull": 0}


def test_steady_hold_requires_evidence_and_releases(tmp_path):
    from ping_backend.schemas import PING_GESTURES

    clf = PingNetONNXClassifier(tmp_path / "missing.onnx", tmp_path / "missing.npz")
    clf._available = True
    clf._dop_l_buf.extend([np.zeros(32)] * 40)
    clf._bundle_engine_version = "phase6_100hz"

    def step(i, cm, prob):
        clf._frame_tick = i
        clf._fused_probs = clf._idle_vec() * (1 - prob)
        clf._fused_probs[PING_GESTURES.index("hold")] = prob
        return clf.update(
            KinematicSample(i * 0.04, cm, 0, 0, 0, fmcw_locked=cm is not None),
            allow_idle_infer=False,
        ).gesture

    assert all(step(i, 25 + 10 * (i % 2), 0.95) == "idle" for i in range(40))
    assert "hold" in [step(i, 30, 0.95) for i in range(40, 100)]
    assert [step(i, None, 0) for i in range(100, 145)][-1] == "idle"


def test_idle_heartbeat_cannot_fire_stale_pull(tmp_path):
    from ping_backend.schemas import PING_GESTURES

    clf = PingNetONNXClassifier(tmp_path / "missing.onnx", tmp_path / "missing.npz")
    clf._available = True
    clf._dop_l_buf.extend([np.zeros(32)] * 40)
    clf._fused_probs = clf._idle_vec() * 0.01
    clf._fused_probs[PING_GESTURES.index("pull")] = 0.99
    for i in range(50):
        sample = KinematicSample(i * 0.04, 30, 0, 0, 0, fmcw_locked=True)
        assert clf.update(sample, allow_idle_infer=False).gesture == "idle"


def test_promoted_version_and_room_profile_load_together(tmp_path, monkeypatch):
    from ping_backend import server
    from ping_backend.config import SonarConfig

    runtime = object.__new__(server.PingPipelineRuntime)
    paths = [str(tmp_path / "artifacts" / name) for name in registry.FILES]
    runtime.cfg = SonarConfig(
        model_path=paths[0],
        proto_path=paths[1],
        hybrid_bundle_path=paths[2],
        readiness_path=str(tmp_path / "reports/studio_readiness.json"),
        live_room_profile_path=str(tmp_path / "artifacts/live_room_profile.npz"),
    )
    monkeypatch.setattr(server, "PingNetONNXClassifier", lambda **kwargs: kwargs)
    registry.write(
        tmp_path / "runs/registry.json", {"active": "next", "previous": None}
    )
    assert all(
        str(tmp_path / "runs/next/artifacts") in v
        for v in runtime._load_model().values()
    )
    registry.rollback(tmp_path)
    assert all(str(tmp_path / "artifacts") in v for v in runtime._load_model().values())
