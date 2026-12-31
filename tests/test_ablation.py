import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from airguard.features import ablation
from airguard.features.build import FEATURE_COLUMNS, target_columns


def test_ablation_preserves_samples_and_train_scaling(monkeypatch):
    samples = pd.DataFrame(
        np.arange(3 * 63).reshape(3, 63), columns=FEATURE_COLUMNS, index=[5, 8, 16]
    )
    samples["station"] = 1
    samples["issued_at"] = pd.date_range("2021-01-01", periods=3)
    samples["split"] = ["train", "validation", "test"]
    samples[target_columns()] = 1.
    sx = StandardScaler().set_output(transform="pandas").fit(samples.iloc[:1][FEATURE_COLUMNS])
    monkeypatch.setattr(ablation, "load_dataset", lambda _: (samples.copy(), sx, {}))
    for scaled in (False, True):
        rows, groups = ablation.load_ablation(None, scaled=scaled)
        pd.testing.assert_frame_equal(rows, samples)
        full = samples[FEATURE_COLUMNS]
        if scaled:
            full = sx.transform(full)
        previous = set()
        for group, size in zip(groups.values(), [3, 15, 24, 56, 63], strict=True):
            assert previous < set(group) and len(set(group)) == size
            pd.testing.assert_frame_equal(group, full[list(group)])
            previous = set(group)
        assert all(c.startswith(("pm25", "no2", "o3")) for c in groups["rolling"])
        pd.testing.assert_frame_equal(groups["full"], full)
