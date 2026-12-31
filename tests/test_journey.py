"""Đối chiếu hành trình với các artifact nhóm đã bàn giao."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, POLLUTANTS
from airguard.models.linear import regression_path
from airguard.models.trees import model_path
from airguard.models.trees import what_if_blend_at
from airguard.journey import (
    _dataset,
    cleaned_day,
    feature_rows,
    final_result,
    find_fault_example,
    model_guesses,
    raw_day,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REQUIRED = [
    PROCESSED / name
    for name in (
        "observations.parquet", "inputs.parquet", "samples.parquet",
        "baselines.parquet", "tree_predictions.parquet",
        "regression_predictions.parquet",
    )
]
REQUIRED += [ROOT / "models" / "tree_manifest.json", ROOT / "reports" / "predictions.parquet", ROOT / "reports" / "intervals.csv"]
for horizon in HORIZONS:
    REQUIRED.extend([
        model_path(ROOT, "tree_multi", horizon),
        model_path(ROOT, "rf_multi", horizon),
        *(model_path(ROOT, "rf_single", horizon, pollutant) for pollutant in POLLUTANTS),
        regression_path(ROOT, "ridge", horizon),
        regression_path(ROOT, "lasso", horizon),
        *(regression_path(ROOT, "svr", horizon, pollutant) for pollutant in POLLUTANTS),
    ])
pytestmark = pytest.mark.skipif(
    any(not path.exists() for path in REQUIRED),
    reason="Thiếu artifact dữ liệu hoặc model đã bàn giao",
)


@pytest.fixture(scope="module")
def samples():
    """Đọc bảng mẫu nặng một lần cho cả module."""
    return _dataset(str(PROCESSED))[0]


@pytest.fixture(scope="module")
def examples(samples):
    """Chọn giờ Test ở ba trạm, trong đó có trạm 1."""
    result = []
    for station in (1, 2, 3):
        row = samples.loc[samples.split.eq("test") & samples.station.eq(station)].iloc[0]
        result.append((station, row.issued_at))
    return result


@pytest.fixture(scope="module")
def saved_predictions():
    """Đọc các bảng dự báo lớn một lần để so sánh model."""
    return {
        "blend": pd.read_parquet(ROOT / "reports" / "predictions.parquet"),
        "tree": pd.read_parquet(PROCESSED / "tree_predictions.parquet"),
        "regression": pd.read_parquet(PROCESSED / "regression_predictions.parquet"),
    }


def _journey(station, time, horizon, conditions):
    base, changed = feature_rows(ROOT, station, time, conditions)
    guesses = model_guesses(ROOT, station, time, horizon, base, changed, conditions)
    return base, changed, guesses, final_result(ROOT, station, time, horizon, guesses)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_final_matches_team_blend(examples, horizon):
    station, time = examples[0]
    for conditions in ({}, {"pm25": 20.0, "wind_speed": 3.0}):
        _, _, _, result = _journey(station, time, horizon, conditions)
        expected = what_if_blend_at(station, time, horizon, conditions, ROOT)
        actual = result.set_index("pollutant").loc[list(POLLUTANTS), ["base", "value"]]
        target = expected.set_index("pollutant").loc[list(POLLUTANTS), ["base", "value"]]
        np.testing.assert_allclose(actual, target, atol=1e-6, rtol=0)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_final_base_matches_predictions_file(examples, saved_predictions, horizon):
    predictions = saved_predictions["blend"]
    for station, time in (examples[0], examples[1]):
        _, _, _, result = _journey(station, time, horizon, {})
        saved = predictions.loc[
            predictions.station.eq(station) & predictions.issued_at.eq(time)
            & predictions.horizon.eq(horizon)
        ].set_index("pollutant")
        actual = result.set_index("pollutant")
        np.testing.assert_allclose(actual.loc[list(POLLUTANTS), "base"], saved.loc[list(POLLUTANTS), "value"])
        np.testing.assert_allclose(actual.loc[list(POLLUTANTS), "low"], saved.loc[list(POLLUTANTS), "low"])
        np.testing.assert_allclose(actual.loc[list(POLLUTANTS), "high"], saved.loc[list(POLLUTANTS), "high"])


def test_guesses_match_saved_predictions(examples, saved_predictions):
    station, time = examples[1]
    tree = saved_predictions["tree"]
    regression = saved_predictions["regression"]
    for horizon in HORIZONS:
        _, _, guesses, _ = _journey(station, time, horizon, {})
        saved = pd.concat([tree, regression], ignore_index=True)
        saved = saved.loc[
            saved.station.eq(station) & saved.issued_at.eq(time)
            & saved.horizon.eq(horizon) & saved.model.isin(["rf_multi", "ridge", "lasso", "svr"])
        ]
        actual = guesses.loc[guesses.model.isin(saved.model.unique())]
        joined = actual.merge(saved, on=["model", "pollutant"], suffixes=("", "_saved"))
        np.testing.assert_allclose(joined.base, joined.y_pred, atol=1e-6, rtol=0)


def test_cleaned_day_agrees_with_features(examples, samples):
    station, time = examples[2]
    row = samples.loc[samples.station.eq(station) & samples.issued_at.eq(time)].iloc[0]
    cleaned = cleaned_day(ROOT, station, time)
    assert len(cleaned) == 24
    assert cleaned.pm25.mean() == pytest.approx(row.pm25_mean_24h)


def test_no_condition_changes_nothing(examples):
    station, time = examples[1]
    base, changed, guesses, result = _journey(station, time, 1, {})
    pd.testing.assert_frame_equal(base, changed)
    np.testing.assert_allclose(guesses.base, guesses.value)
    np.testing.assert_allclose(result.base, result.value)


def test_fault_example_shows_a_fix():
    """Ví dụ phải có ít nhất một ô bị gắn cờ và ô đó đã được thay."""
    station, time = find_fault_example(ROOT)
    raw = raw_day(ROOT, station, time).set_index("time")
    cleaned = cleaned_day(ROOT, station, time).set_index("time")
    faults = raw.loc[(raw.index < time) & raw.anomaly.ne("")]
    assert not faults.empty
    hour, pollutant = faults.index[0], faults.anomaly.iloc[0]
    assert np.isfinite(cleaned.loc[hour, pollutant])
    assert cleaned.loc[hour, pollutant] != raw.loc[hour, pollutant]
