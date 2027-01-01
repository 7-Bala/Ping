import numpy as np
import pandas as pd
from ping_ml.research import groups, gate


def test_groups_keep_adjacent_clips_together():
    df = pd.DataFrame(
        dict(
            path=["a_1798804953679.npz", "b_1798803953679.npz", "c_1798804953689.npz"],
            room=["a"] * 3,
            user=["b"] * 3,
        )
    )
    result = groups(df)
    assert result["session"].tolist() == [1, 0, 1]
    assert result["user"].nunique() == 1


def test_low_confidence_abstains():
    assert gate(np.array([[0.45, 0.55], [0.03, 0.97]]), 0.7).tolist() == [0, 1]


def test_active_batch_skips_known_and_avoids_duplicate():
    from ping_ml.collection_trial import choose

    class Model:
        def predict_proba(self, x):
            return np.full((len(x), 2), 0.5)

    features = np.array([[0.0], [0.0], [2.0], [2.0], [-2.0]])
    batch = choose(features, Model(), np.array([0]), np.array([1, 2, 3, 4]), 2)
    assert set(features[batch, 0]) == {2.0, -2.0}
