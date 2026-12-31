"""Các quy ước quan trọng của mô hình cây và dự báo thử tay."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from airguard.config import HORIZONS, PERIODS, POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.models.train_trees import (
    BLEND_NAME,
    daily_bootstrap_gain,
    select_blends,
    validate_predictions,
)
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
    models = (
        "tree_multi",
        "rf_multi",
        "rf_single",
        "persistence",
        "same_hour",
        BLEND_NAME,
    )
    partitions = {
        "validation": pd.DataFrame(
            {"station": [1], "issued_at": [pd.Timestamp(PERIODS[1])]}
        ),
        "test": pd.DataFrame(
            {"station": [1], "issued_at": [pd.Timestamp(PERIODS[2])]}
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
                            "issued_at": pd.Timestamp(PERIODS[1])
                            if split == "validation"
                            else pd.Timestamp(PERIODS[2]),
                            "horizon": horizon,
                            "pollutant": pollutant,
                            "model": model,
                            "split": split,
                            "y_true": 1.0,
                            "y_pred": 1.0,
                            "low": 0.0 if model in {"rf_multi", BLEND_NAME} else np.nan,
                            "high": 2.0
                            if model in {"rf_multi", BLEND_NAME}
                            else np.nan,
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


def test_blend_selection_uses_only_early_validation():
    """Nhãn Test và nửa sau Validation không được ảnh hưởng trọng số."""
    rows = []
    for horizon in HORIZONS:
        for pollutant in POLLUTANTS:
            for split, time, truth in (
                ("validation", "2021-05-08", 10.0),
                ("validation", "2021-05-25", 100.0),
                ("test", "2021-06-05", 1000.0),
            ):
                for model, prediction in (
                    ("rf_multi", 10.0),
                    ("rf_single", 20.0),
                    ("persistence", 30.0),
                    ("same_hour", 40.0),
                ):
                    rows.append(
                        {
                            "station": 1,
                            "issued_at": pd.Timestamp(time, tz="Asia/Ho_Chi_Minh"),
                            "horizon": horizon,
                            "pollutant": pollutant,
                            "model": model,
                            "split": split,
                            "y_true": truth,
                            "y_pred": prediction,
                        }
                    )
    frame = pd.DataFrame(rows)
    predictions, choices = select_blends(frame)
    assert len(predictions) == len(HORIZONS) * len(POLLUTANTS) * 3
    assert choices.forest.eq("rf_multi").all()
    assert choices.forest_weight.eq(1.0).all()
    assert predictions.y_pred.eq(10.0).all()
    altered = frame.copy()
    altered.loc[
        altered.split.eq("test") | altered.issued_at.dt.day.eq(25), "y_true"
    ] = -1000.0
    _, altered_choices = select_blends(altered)
    selection_columns = ["horizon", "pollutant", "forest", "baseline", "forest_weight", "selection_mae"]
    pd.testing.assert_frame_equal(choices[selection_columns], altered_choices[selection_columns])


def test_daily_bootstrap_gain_keeps_paired_days():
    rows = []
    for day in ("2021-06-01", "2021-06-02"):
        for model, prediction in ((BLEND_NAME, 9.0), ("persistence", 8.0)):
            rows.append(
                {
                    "split": "test",
                    "station": 1,
                    "issued_at": pd.Timestamp(day, tz="Asia/Ho_Chi_Minh"),
                    "horizon": 1,
                    "pollutant": "pm25",
                    "model": model,
                    "y_true": 10.0,
                    "y_pred": prediction,
                }
            )
    result = daily_bootstrap_gain(pd.DataFrame(rows), draws=100)
    assert result.iloc[0].mae_gain == 1.0
    assert result.iloc[0].ci_low == result.iloc[0].ci_high == 1.0
    assert result.iloc[0].n_days == 2
