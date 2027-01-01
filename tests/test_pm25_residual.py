"""Issue #6: history, reference alignment, and target transforms must be causal."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airguard.models.experiment_pm25 import (
    _blend_trials,
    _old_predictions,
    _paired_day_gains,
)
from airguard.models.pm25_residual import (
    PM25Baseline,
    PM25FinalPredictor,
    history_for_samples,
    inverse_targets,
    long_history_baseline,
    training_targets,
)


def _hourly_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    time = pd.date_range("2021-04-01", periods=50, freq="h", tz="Asia/Ho_Chi_Minh")
    inputs = pd.DataFrame(
        {
            "station": 1,
            "time": time,
            "pm25": np.arange(50, dtype=float) + 1,
            "previous_pm25": np.arange(50, dtype=float),
        }
    )
    # At issue hour 30, the previous observation was flagged and replaced by
    # a value already known at issue time. The raw 999 must not enter history.
    inputs.loc[29, "pm25"] = 999.0
    inputs.loc[30, "previous_pm25"] = 7.0
    inputs.loc[31, "pm25"] = 1000.0  # a future value
    samples = pd.DataFrame(
        {
            "station": [1],
            "issued_at": [time[30]],
            "pm25": [31.0],
        }
    )
    return inputs, samples


def test_history_uses_cleaned_past_and_excludes_future():
    inputs, samples = _hourly_rows()
    history = history_for_samples(inputs, samples)
    assert history.shape == (1, 24)
    assert history[0, 0] == 31.0
    assert history[0, 1] == 7.0
    assert 999.0 not in history
    assert 1000.0 not in history
    with pytest.raises(ValueError, match="khớp"):
        history_for_samples(inputs, samples.assign(pm25=32.0))


def test_cycle_and_target_scaler_use_only_supplied_train():
    _, samples = _hourly_rows()
    samples = pd.concat([samples] * 4, ignore_index=True)
    samples["issued_at"] = pd.date_range(
        "2021-04-02 06:00", periods=4, freq="D", tz="Asia/Ho_Chi_Minh"
    )
    samples["y_pm25_6h"] = [20.0, 25.0, 30.0, 35.0]
    samples["y_no2_6h"] = [10.0, 11.0, 12.0, 13.0]
    samples["y_o3_6h"] = [40.0, 41.0, 42.0, 43.0]
    history = np.tile(np.arange(1, 25, dtype=float), (4, 1))
    baseline = PM25Baseline.fit(samples, history, use_cycle=True)
    first = baseline.predict(samples, history, 6)
    changed_labels = samples.copy()
    changed_labels[["y_pm25_6h", "y_no2_6h", "y_o3_6h"]] = 1e6
    np.testing.assert_array_equal(first, baseline.predict(changed_labels, history, 6))
    targets, scaler = training_targets(samples, 6, first)
    assert targets.shape == (4, 3)
    assert scaler.n_samples_seen_ == 4
    restored = inverse_targets(targets, scaler, first)
    np.testing.assert_allclose(restored[:, 0], samples.y_pm25_6h)
    np.testing.assert_allclose(restored[:, 1], samples.y_no2_6h)
    np.testing.assert_allclose(restored[:, 2], samples.y_o3_6h)
    with pytest.raises(ValueError, match="Nền chỉ hỗ trợ"):
        baseline.predict(samples, history, 1)


def test_long_history_uses_cleaned_past_and_excludes_future():
    inputs, samples = _hourly_rows()
    fallback = np.array([np.log1p(10.0)])
    original = long_history_baseline(inputs, samples, 24, fallback)
    changed = inputs.copy()
    changed.loc[6, "pm25"] = 9999.0  # cleaned by row 7's previous_pm25
    changed.loc[31:, "pm25"] = 9999.0  # all observations after issue time
    changed.loc[31:, "previous_pm25"] = 9999.0
    np.testing.assert_allclose(
        long_history_baseline(changed, samples, 24, fallback), original
    )
    changed.loc[7, "previous_pm25"] = 100.0  # known, cleaned past value
    assert long_history_baseline(changed, samples, 24, fallback)[0] > original[0]


def test_old_reference_rejects_missing_keys_and_wrong_truth(tmp_path: Path):
    issued = pd.Timestamp("2021-06-08", tz="Asia/Ho_Chi_Minh")
    selected = pd.DataFrame(
        {
            "station": [1],
            "issued_at": [issued],
            "split": ["test"],
            **{
                f"y_{pollutant}_{horizon}h": [10.0]
                for horizon in (6, 24)
                for pollutant in ("pm25", "no2", "o3")
            },
        }
    )
    rows = [
        {
            "station": 1,
            "issued_at": issued,
            "split": "test",
            "horizon": horizon,
            "pollutant": pollutant,
            "model": model,
            "y_true": 10.0,
            "y_pred": 9.0,
        }
        for horizon in (6, 24)
        for pollutant in ("pm25", "no2", "o3")
        for model in ("rf_blend", "persistence", "same_hour", "rf_multi", "rf_single")
    ]
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    path = processed / "tree_predictions.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    assert len(_old_predictions(tmp_path, selected)) == 30
    pd.DataFrame(rows[:-1]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="thiếu hoặc trùng"):
        _old_predictions(tmp_path, selected)
    rows[0]["y_true"] = 11.0
    pd.DataFrame(rows).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Nhãn đối chứng"):
        _old_predictions(tmp_path, selected)


def test_final_predictor_exposes_only_pm25_and_calibrated_interval():
    class ThreeOutputForest:
        def predict(self, samples, history):
            return np.array([[8.0, 50.0, 60.0], [2.0, 70.0, 80.0]])

    predictor = PM25FinalPredictor(ThreeOutputForest(), 3.0)
    point = predictor.predict(pd.DataFrame(index=[0, 1]), np.empty((2, 24)))
    low, high = predictor.predict_interval(
        pd.DataFrame(index=[0, 1]), np.empty((2, 24))
    )
    np.testing.assert_array_equal(point, [8.0, 2.0])
    np.testing.assert_array_equal(low, [5.0, 0.0])
    np.testing.assert_array_equal(high, [11.0, 5.0])


def test_blend_weight_is_chosen_before_test_labels_are_seen():
    rows = []
    for split, dates, truth in (
        ("selection", ("2021-05-08", "2021-05-09"), 10.0),
        ("test", ("2021-06-08", "2021-06-09"), 20.0),
    ):
        for date in dates:
            for model in (
                "rf_multi_residual",
                "persistence",
                "same_hour",
                "linear",
                "ridge_10",
            ):
                rows.append(
                    {
                        "station": 1,
                        "issued_at": pd.Timestamp(date, tz="Asia/Ho_Chi_Minh"),
                        "horizon": 6,
                        "pollutant": "pm25",
                        "split": split,
                        "model": model,
                        "y_true": truth,
                        "y_pred": 10.0 if model == "rf_multi_residual" else 20.0,
                    }
                )
    frame = pd.DataFrame(rows)
    result = _blend_trials(
        frame.loc[frame.split.eq("selection")],
        frame.loc[frame.split.eq("test")],
        [{"horizon": 6, "model": "rf_multi_residual"}],
    )
    assert len(result) == 8
    assert result.forest_weight.eq(1.0).all()
    assert result.test_mae.eq(10.0).all()


def test_paired_day_gain_keeps_reference_and_candidate_on_same_dates():
    rows = []
    for date in ("2021-06-08", "2021-06-09"):
        for model, prediction in (("rf_blend", 8.0), ("rf_multi_residual", 9.0)):
            rows.append(
                {
                    "station": 1,
                    "issued_at": pd.Timestamp(date, tz="Asia/Ho_Chi_Minh"),
                    "horizon": 6,
                    "pollutant": "pm25",
                    "split": "test",
                    "model": model,
                    "y_true": 10.0,
                    "y_pred": prediction,
                }
            )
    gain = _paired_day_gains(
        pd.DataFrame(rows), [{"horizon": 6, "model": "rf_multi_residual"}], draws=100
    )
    assert gain.iloc[0].n_days == 2
    assert gain.iloc[0].mae_gain == gain.iloc[0].rmse_gain == 1.0
    assert gain.iloc[0].mae_ci_low == gain.iloc[0].mae_ci_high == 1.0
