"""Các quy ước quan trọng của mô hình cây và dự báo thử tay."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from airguard.config import HORIZONS, POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.models.train_trees import validate_predictions
from airguard.models.trees import (
    fit_rf_multi,
    fit_rf_single,
    fit_tree_multi,
    predict_what_if,
    rf_interval_width,
)


def test_tree_models_fit_same_rows_and_reproduce_predictions():
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    Y = pd.DataFrame(rng.normal(size=(40, 3)), columns=list("xyz"))
    tree = fit_tree_multi(X, Y, {"max_depth": 4})
    multi = fit_rf_multi(X, Y, {"n_estimators": 12, "max_depth": 4})
    single = fit_rf_single(X, Y.x, "pm25", {"n_estimators": 12, "max_depth": 4})
    repeated = fit_rf_multi(X, Y, {"n_estimators": 12, "max_depth": 4})
    assert tree.predict(X).shape == multi.predict(X).shape == (40, 3)
    assert single.predict(X).shape == (40,)
    np.testing.assert_allclose(multi.predict(X), repeated.predict(X), atol=1e-12)
    with pytest.raises(ValueError):
        fit_rf_single(X, Y.x, "invalid")
    with pytest.raises(ValueError, match="cùng chỉ mục"):
        fit_rf_multi(X, Y.sample(frac=1, random_state=3))


def test_interval_uses_finite_sample_validation_rank():
    errors = pd.Series([1.0, -2.0, 3.0, -4.0])
    assert rf_interval_width(errors, 0.5) == 3.0  # ceil((4+1)*0.5) = 3
    assert rf_interval_width(errors, 0.8) == 4.0
    with pytest.raises(ValueError):
        rf_interval_width(pd.Series([1.0, np.nan]))


def test_what_if_updates_only_current_and_its_three_means():
    class RecordingModel:
        def __init__(self):
            self.rows = []

        def predict(self, X):
            self.rows.append(X.copy())
            return X[["pm25", "wind_speed", "temperature"]].to_numpy()

    row = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    row.loc[0, "pm25"] = 10.0
    scaler = StandardScaler().fit(
        pd.DataFrame([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], columns=target_columns((1,)))
    )
    model = RecordingModel()
    result = predict_what_if(model, row, scaler, {"pm25": 16.0})
    changed = model.rows[1]
    assert list(result.columns) == ["pollutant", "base", "value"]
    assert result.iloc[0]["value"] - result.iloc[0]["base"] == 6.0
    for hours in (3, 6, 24):
        assert changed.iloc[0][f"pm25_mean_{hours}h"] == 6.0 / hours
    assert changed.iloc[0]["pm25_lag_1h"] == row.iloc[0]["pm25_lag_1h"]
    assert row.iloc[0]["pm25"] == 10.0
    with pytest.raises(ValueError):
        predict_what_if(model, row, scaler, {"o3": 20.0})


def test_prediction_handoff_requires_every_model_on_same_keys():
    models = ("tree_multi", "rf_multi", "rf_single", "persistence", "same_hour")
    partitions = {
        "validation": pd.DataFrame(
            {"station": [1], "issued_at": [pd.Timestamp("2021-05-01")]}
        ),
        "test": pd.DataFrame(
            {"station": [1], "issued_at": [pd.Timestamp("2021-06-01")]}
        ),
    }
    rows = []
    for split in partitions:
        for model in models:
            for horizon in HORIZONS:
                for pollutant in POLLUTANTS:
                    rows.append(
                        {
                            "station": 1,
                            "issued_at": pd.Timestamp("2021-05-01")
                            if split == "validation"
                            else pd.Timestamp("2021-06-01"),
                            "horizon": horizon,
                            "pollutant": pollutant,
                            "model": model,
                            "split": split,
                            "y_true": 1.0,
                            "y_pred": 1.0,
                            "low": 0.0 if model == "rf_multi" else np.nan,
                            "high": 2.0 if model == "rf_multi" else np.nan,
                        }
                    )
    frame = pd.DataFrame(rows)
    validate_predictions(frame, partitions)
    with pytest.raises(ValueError, match="Thiếu dự báo"):
        validate_predictions(frame.iloc[:-1], partitions)
    wrong_key = frame.copy()
    wrong_key.loc[0, "station"] = 2
    with pytest.raises(ValueError, match="Khóa dự báo"):
        validate_predictions(wrong_key, partitions)
