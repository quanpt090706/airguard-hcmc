"""Kiểm tra chọn cấu hình và ghép dự báo hồi quy."""

from types import SimpleNamespace

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler

from airguard.models.linear import (
    choose_best,
    fit_lasso,
    fit_ridge,
    fit_svr,
    predict_concentration,
)
from airguard.models.train_regression import append_trials


def test_choose_best_uses_validation_mae():
    X_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([0.0, 1.0, 2.0])
    X_val = np.array([[0.0], [1.0]])
    y_val = np.array([0.0, 0.0])
    model, trials = choose_best(
        DummyRegressor, X_train, y_train, X_val, y_val,
        [{"strategy": "mean"}, {"strategy": "constant", "constant": 0.25}],
    )
    assert model.constant == 0.25
    assert len(trials) == 2
    assert trials[1]["val_mae_scaled"] < trials[0]["val_mae_scaled"]


def test_three_fits_have_same_shape():
    X_train = np.array([[0.0], [1.0], [2.0], [3.0]])
    Y_train = np.column_stack([X_train[:, 0], X_train[:, 0] * 2, X_train[:, 0] * 3])
    X_val = np.array([[0.5], [2.5]])
    Y_val = np.column_stack([X_val[:, 0], X_val[:, 0] * 2, X_val[:, 0] * 3])
    ridge, ridge_trials = fit_ridge(X_train, Y_train, X_val, Y_val, [{"alpha": 1}])
    lasso, lasso_trials = fit_lasso(X_train, Y_train, X_val, Y_val, [{"alpha": 0.01, "max_iter": 10000}])
    svr, svr_trials = fit_svr(X_train, Y_train[:, 0], X_val, Y_val[:, 0], [{"kernel": "rbf", "C": 1, "epsilon": 0.1}])
    assert ridge.predict(X_val).shape == (2, 3)
    assert lasso.predict(X_val).shape == (2, 3)
    assert svr.predict(X_val).shape == (2,)
    assert len(ridge_trials) == len(lasso_trials) == len(svr_trials) == 1


def test_predict_concentration_restores_units_and_order():
    scaler = StandardScaler().fit(np.array([[10.0, 100.0, 1000.0], [20.0, 200.0, 2000.0]]))

    scaled = np.array([[0.0, -10.0, 0.5], [1.0, 0.0, -0.5]])
    models = [SimpleNamespace(predict=lambda X: scaled)]
    actual = predict_concentration(models, np.zeros((2, 1)), scaler)
    expected = np.maximum(scaler.inverse_transform(scaled), 0)
    np.testing.assert_allclose(actual, expected)
    assert actual.shape == (2, 3)
    assert np.all(actual >= 0)


def test_predict_concentration_joins_three_single_column_models_in_order():
    scaler = StandardScaler().fit(np.array([[10.0, 100.0, 1000.0], [20.0, 200.0, 2000.0]]))
    columns = [np.array([0.0, 1.0]), np.array([-10.0, 0.0]), np.array([0.5, -0.5])]
    models = [SimpleNamespace(predict=lambda X, values=values: values) for values in columns]
    scaled = np.column_stack(columns)
    actual = predict_concentration(models, np.zeros((2, 1)), scaler)
    np.testing.assert_allclose(actual, np.maximum(scaler.inverse_transform(scaled), 0))


def test_selected_marks_one_row_on_ties():
    rows = []
    trials = [
        {"params": {"alpha": 1}, "val_mae_scaled": 0.5, "fit_seconds": 0.1},
        {"params": {"alpha": 2}, "val_mae_scaled": 0.5, "fit_seconds": 0.1},
    ]
    append_trials(rows, "ridge", 24, "all", trials)
    assert [row["selected"] for row in rows] == [True, False]
