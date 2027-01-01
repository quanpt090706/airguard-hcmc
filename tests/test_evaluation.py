"""Kiểm tra chấm điểm và khoảng bằng các bảng nhỏ tự tạo."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airguard.config import MODELS
from airguard.evaluation import run as evaluation_run
from airguard.evaluation.combine import PREDICTION_COLUMNS, check_same_keys, load_predictions
from airguard.evaluation.intervals import (
    add_intervals,
    apply_interval,
    fit_interval_width,
    interval_coverage,
)
from airguard.evaluation.metrics import regression_metrics

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["samples", "tree_predictions", "regression_predictions", "linear_predictions"]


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
    predictions = pd.concat([
        keys.assign(model=model, y_true=[10.0, 20.0], y_pred=[9.0, 19.0])
        for model in MODELS
    ], ignore_index=True)
    return predictions, truth


def test_missing_key_names_model():
    predictions, truth = _tiny_tables()
    first = predictions.index[predictions.model.eq("rf_blend")][0]
    with pytest.raises(ValueError, match="rf_blend.*thiếu"):
        check_same_keys(predictions.drop(first), truth)


def test_duplicate_key_names_model():
    predictions, truth = _tiny_tables()
    repeated = predictions.loc[predictions.model.eq("rf_blend")].iloc[[0]]
    duplicate = pd.concat([predictions, repeated], ignore_index=True)
    with pytest.raises(ValueError, match="rf_blend.*trùng"):
        check_same_keys(duplicate, truth)


def test_wrong_truth_is_rejected():
    predictions, truth = _tiny_tables()
    index = predictions.index[predictions.model.eq("rf_blend")][0]
    predictions.loc[index, "y_true"] = -5
    with pytest.raises(ValueError, match="rf_blend.*y_true"):
        check_same_keys(predictions, truth)


def test_width_ignores_test_errors():
    predictions, _ = _tiny_tables()
    first, first_widths = add_intervals(predictions)
    predictions.loc[predictions.split.eq("test"), "y_true"] = 9000
    second, second_widths = add_intervals(predictions)
    assert first_widths.width.tolist() == second_widths.width.tolist()
    assert first.loc[1, "low"] == second.loc[1, "low"]


def test_dropped_model_is_named():
    predictions, truth = _tiny_tables()
    with pytest.raises(ValueError, match="thiếu svr$"):
        check_same_keys(predictions[predictions.model.ne("svr")], truth)


def test_renamed_model_is_missing_and_unknown():
    predictions, truth = _tiny_tables()
    with pytest.raises(ValueError, match="thiếu svr; lạ svm$"):
        check_same_keys(predictions.replace({"model": {"svr": "svm"}}), truth)


@pytest.mark.parametrize("blank", [None, np.nan, "", "  "])
def test_blank_model_name_is_counted(blank):
    predictions, truth = _tiny_tables()
    predictions["model"] = [blank if m == "svr" else m for m in predictions.model]
    with pytest.raises(ValueError, match="thiếu svr; trống 2 dòng$"):
        check_same_keys(predictions, truth)


def test_non_finite_prediction_is_rejected():
    predictions, truth = _tiny_tables()
    predictions.loc[0, "y_pred"] = np.inf
    with pytest.raises(ValueError, match="không hữu hạn"):
        check_same_keys(predictions, truth)


def test_missing_linear_file_stops(tmp_path):
    for name in ("tree_predictions.parquet", "regression_predictions.parquet"):
        pd.DataFrame(columns=PREDICTION_COLUMNS).to_parquet(tmp_path / name)
    with pytest.raises(FileNotFoundError, match="linear_baseline --test"):
        load_predictions(tmp_path)


def _copy_inputs(root):
    """Chép đầu vào thật sang thư mục tạm để không đụng báo cáo của nhóm."""
    processed = root / "data" / "processed"
    processed.mkdir(parents=True)
    for name in INPUTS:
        source = ROOT / "data" / "processed" / f"{name}.parquet"
        if not source.is_file():
            pytest.skip(f"Thiếu {source.name}")
        shutil.copy(source, processed)


def test_run_without_svr_keeps_old_reports(tmp_path):
    _copy_inputs(tmp_path)
    path = tmp_path / "data" / "processed" / "regression_predictions.parquet"
    rows = pd.read_parquet(path)
    rows[rows.model.ne("svr")].to_parquet(path, index=False)
    reports = tmp_path / "reports"
    reports.mkdir()
    names = {"predictions.parquet", "metrics.csv", "intervals.csv", "error_by_hour.csv"}
    for name in names:
        (reports / name).write_text("báo cáo cũ", encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu svr"):
        evaluation_run.run(tmp_path)
    assert {p.name for p in reports.iterdir()} == names
    assert all((reports / name).read_text(encoding="utf-8") == "báo cáo cũ" for name in names)


def test_full_run_matches_committed_metrics(tmp_path):
    _copy_inputs(tmp_path)
    evaluation_run.run(tmp_path)
    keys = ["station", "model", "horizon", "pollutant"]
    actual = pd.read_csv(tmp_path / "reports" / "metrics.csv")
    assert len(actual) == 630  # 10 phương pháp x 3 chất x 3 mốc x 7 nhóm trạm
    assert not actual.duplicated(keys).any()
    assert set(actual.model) == set(MODELS)
    assert set(actual.station) == set(range(7))
    saved = pd.read_csv(ROOT / "reports" / "metrics.csv")
    joined = actual.merge(saved, on=keys, suffixes=("", "_saved"), validate="one_to_one")
    assert len(joined) == 630
    for name in ("mae", "rmse", "r2"):
        np.testing.assert_allclose(joined[name], joined[f"{name}_saved"], rtol=1e-9)
