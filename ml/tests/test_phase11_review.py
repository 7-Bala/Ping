import numpy as np
import pandas as pd
import pytest

from ping_ml.phase11_review import expand, ids, CORE
from ping_ml.phase6_eval import _select_balanced_subset, unique_windows


def test_duplicates_never_reach_splits(tmp_path):
    for path in ["a", "b"]:
        np.savez(tmp_path / path, doppler_l=np.ones(12), doppler_r=np.zeros(12))
    df = pd.DataFrame(dict(path=["a.npz", "b.npz"], label=["idle", "idle"]))
    assert unique_windows(df, tmp_path).path.tolist() == ["a.npz"]
    df.loc[1, "label"] = "wave"
    with pytest.raises(ValueError, match="Conflicting"):
        unique_windows(df, tmp_path)


def test_idle_cap_reserves_room_for_explicit_idle():
    df = pd.DataFrame(
        dict(
            label=["idle"] * 50,
            source=["studio"] * 22 + ["live_feedback"] * 20 + ["studio_idle"] * 8,
            room=["old"] * 42 + ["new"] * 8,
        )
    )
    chosen = _select_balanced_subset(df, np.zeros(50), 25)
    assert len(set(chosen)) == 25
    assert (df.iloc[chosen].source == "studio_idle").sum() == 8
    assert set(df.iloc[chosen].room) == {"old", "new"}


def test_subset_class_mapping():
    assert expand(np.eye(5), ids(CORE)).argmax(1).tolist() == [0, 1, 2, 3, 5]
