"""Kiểm tra chấm điểm và khoảng bằng các bảng nhỏ tự tạo."""

import numpy as np
import pandas as pd
import pytest

from airguard.evaluation.combine import check_same_keys
from airguard.evaluation.intervals import (
    add_intervals,
    apply_interval,
    fit_interval_width,
    interval_coverage,
)
from airguard.evaluation.metrics import regression_metrics


def test_regression_metrics_known_values():
    scores = regression_metrics(pd.Series([1, 2, 3]), pd.Series([1, 2, 5]))
    assert scores["mae"] == pytest.approx(2 / 3)
    assert scores["rmse"] == pytest.approx(np.sqrt(4 / 3))
    assert scores["r2"] == pytest.approx(-1)


def test_interval_width_uses_conformal_rank():
    assert fit_interval_width(pd.Series(range(1, 10)), 0.8) == 8


def test_interval_never_below_zero_and_contains_prediction():
    low, high = apply_interval(pd.Series([0.5, 4.0]), 2.0)
    assert low.tolist() == [0.0, 2.0]
    assert (low <= pd.Series([0.5, 4.0])).all()
    assert (pd.Series([0.5, 4.0]) <= high).all()


def test_coverage_counts_edges():
    assert interval_coverage(
        pd.Series([0, 1, 2, 3]), pd.Series([0, 1, 0, 4]),
        pd.Series([0, 1, 2, 5]),
    ) == 0.75


def _tiny_tables():
    keys = pd.DataFrame({
        "station": [1, 1],
        "issued_at": pd.to_datetime(["2021-05-17 00:00", "2021-06-02 00:00"], utc=True),
        "horizon": [1, 1], "pollutant": ["pm25", "pm25"],
        "split": ["validation", "test"],
    })
    truth = keys.assign(y_true=[10.0, 20.0])
    predictions = keys.assign(
        model="rf_blend", y_true=[10.0, 20.0], y_pred=[9.0, 19.0]
    )
    return predictions, truth


def test_missing_key_names_model():
    predictions, truth = _tiny_tables()
    with pytest.raises(ValueError, match="rf_blend.*thiếu"):
        check_same_keys(predictions.iloc[:1], truth)


def test_duplicate_key_names_model():
    predictions, truth = _tiny_tables()
    duplicate = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="rf_blend.*trùng"):
        check_same_keys(duplicate, truth)


def test_wrong_truth_is_rejected():
    predictions, truth = _tiny_tables()
    predictions.loc[0, "y_true"] = -5
    with pytest.raises(ValueError, match="rf_blend.*y_true"):
        check_same_keys(predictions, truth)


def test_width_ignores_test_errors():
    predictions, _ = _tiny_tables()
    first, first_widths = add_intervals(predictions)
    predictions.loc[predictions.split.eq("test"), "y_true"] = 9000
    second, second_widths = add_intervals(predictions)
    assert first_widths.width.tolist() == second_widths.width.tolist()
    assert first.loc[1, "low"] == second.loc[1, "low"]
